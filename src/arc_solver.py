"""ARC benchmark orchestration."""

import json
import logging
import random
from pathlib import Path

from .models import ModelClient
from .refinement import RefinementConfig, RefinementEngine, RefinementResult
from .sandbox import execute_transform
from .scoring import is_arc_perfect, score_arc_grid
from .strategy import StrategyStore
from .utils import ensure_dir, save_json, timer

logger = logging.getLogger("refinement.arc")


def load_arc_tasks(data_dir: str | Path) -> dict[str, dict]:
    """Load ARC tasks from individual JSON files.

    Looks for ARC-AGI format: data/arc/ARC-AGI/data/training/ and data/arc/ARC-AGI/data/evaluation/
    Falls back to flat directory structure.
    """
    data_path = Path(data_dir)
    tasks = {}

    # Try standard ARC-AGI repo layout
    search_dirs = [
        data_path / "ARC-AGI" / "data" / "training",
        data_path / "ARC-AGI" / "data" / "evaluation",
        data_path / "training",
        data_path / "evaluation",
        data_path,
    ]

    for search_dir in search_dirs:
        if not search_dir.exists():
            continue
        for json_file in sorted(search_dir.glob("*.json")):
            task_id = json_file.stem
            try:
                with open(json_file) as f:
                    task = json.load(f)
                # Validate task has train and test
                if "train" in task and "test" in task:
                    tasks[task_id] = task
            except (json.JSONDecodeError, KeyError) as e:
                logger.warning(f"Skipping {json_file}: {e}")

    logger.info(f"Loaded {len(tasks)} ARC tasks from {data_dir}")
    return tasks


def select_tasks(tasks: dict[str, dict], n: int = 50, seed: int = 42) -> list[tuple[str, dict]]:
    """Select a reproducible subset of tasks."""
    task_ids = sorted(tasks.keys())
    rng = random.Random(seed)
    selected_ids = rng.sample(task_ids, min(n, len(task_ids)))
    return [(tid, tasks[tid]) for tid in selected_ids]


def solve_arc_benchmark(
    client: ModelClient,
    data_dir: str | Path,
    output_dir: str | Path,
    n_tasks: int = 50,
    config: RefinementConfig | None = None,
    seed: int = 42,
) -> dict:
    """Run the full ARC benchmark with refinement.

    Returns:
        Results dict with metrics and per-task data.
    """
    config = config or RefinementConfig()
    output_path = ensure_dir(Path(output_dir) / "arc_solutions")
    strategy_path = Path(output_dir) / "arc_strategies.json"
    strategy_store = StrategyStore(path=strategy_path)
    engine = RefinementEngine(client, config, strategy_store)

    # Load and select tasks
    tasks = load_arc_tasks(data_dir)
    if not tasks:
        logger.error(f"No ARC tasks found in {data_dir}")
        return {"error": "No tasks found"}

    selected = select_tasks(tasks, n_tasks, seed)
    logger.info(f"Selected {len(selected)} ARC tasks")

    # Process tasks sequentially (strategy accumulation requires order)
    results = []
    solved_count = 0
    baseline_solved = 0
    accuracy_over_tasks = []  # (task_index, cumulative_accuracy, strategy_count)
    test_results = []  # Track test set performance

    for idx, (task_id, task) in enumerate(selected):
        with timer(f"ARC task {idx + 1}/{len(selected)} [{task_id}]", logger):
            result = engine.refine_arc_task(task, task_id)

        # Check if iteration 1 alone solved it (baseline)
        baseline_pass = False
        if result.all_attempts:
            first = result.all_attempts[0]
            if first.all_train_pass:
                baseline_pass = True

        if baseline_pass:
            baseline_solved += 1

        # Evaluate best solution on test set
        test_score = 0.0
        test_perfect = False
        if result.best_attempt and task.get("test"):
            test_scores = []
            for test_ex in task["test"]:
                exec_result = execute_transform(
                    result.best_attempt.code, test_ex["input"], config.timeout
                )
                if exec_result["success"]:
                    ts = score_arc_grid(exec_result["output"], test_ex["output"])
                    tp = is_arc_perfect(exec_result["output"], test_ex["output"])
                    test_scores.append(ts)
                    if not tp:
                        test_perfect = False
                else:
                    test_scores.append(0.0)
            if test_scores:
                test_score = sum(test_scores) / len(test_scores)
                test_perfect = all(
                    is_arc_perfect(
                        execute_transform(result.best_attempt.code, te["input"], config.timeout).get("output"),
                        te["output"]
                    )
                    for te in task["test"]
                )

        if result.solved:
            solved_count += 1

        task_result = {
            "task_id": task_id,
            "solved_train": result.solved,
            "solved_test": test_perfect,
            "iterations_used": result.iterations_used,
            "best_train_score": result.best_score,
            "test_score": test_score,
            "baseline_solved": baseline_pass,
            "strategy_count": strategy_store.count,
        }
        results.append(task_result)
        test_results.append(test_perfect)

        # Track accuracy over tasks for chart
        cumulative_accuracy = sum(1 for r in results if r["solved_train"]) / len(results)
        accuracy_over_tasks.append({
            "task_index": idx + 1,
            "cumulative_accuracy": cumulative_accuracy,
            "strategy_count": strategy_store.count,
            "task_id": task_id,
        })

        # Save per-task solution
        solution_data = {
            "task_id": task_id,
            "solved": result.solved,
            "test_perfect": test_perfect,
            "iterations_used": result.iterations_used,
            "best_score": result.best_score,
            "test_score": test_score,
            "code": result.best_attempt.code if result.best_attempt else None,
            "all_scores": [a.mean_score for a in result.all_attempts],
        }
        save_json(solution_data, output_path / f"{task_id}.json")

    # Compute iteration-by-iteration solve rates
    iteration_solve_counts = [0] * config.max_iterations
    for task_result_detail in results:
        # Find which iteration solved it
        # We need to check the original result — track this
        pass

    # Recompute from saved solutions
    solve_by_iteration = _compute_solve_by_iteration(results, selected, config, client, output_path)

    summary = {
        "total_tasks": len(selected),
        "train_solved": solved_count,
        "train_accuracy": solved_count / len(selected) if selected else 0,
        "test_solved": sum(1 for t in test_results if t),
        "test_accuracy": sum(1 for t in test_results if t) / len(selected) if selected else 0,
        "baseline_solved": baseline_solved,
        "baseline_accuracy": baseline_solved / len(selected) if selected else 0,
        "strategies_extracted": strategy_store.count,
        "per_task": results,
        "accuracy_over_tasks": accuracy_over_tasks,
        "solve_by_iteration": solve_by_iteration,
    }

    logger.info(
        f"ARC Results: {solved_count}/{len(selected)} train solved "
        f"({summary['train_accuracy']:.1%}), "
        f"baseline={baseline_solved} ({summary['baseline_accuracy']:.1%}), "
        f"strategies={strategy_store.count}"
    )

    return summary


def _compute_solve_by_iteration(results, selected, config, client, output_path):
    """Compute cumulative solve rate by iteration number."""
    solve_by_iter = {}
    for i in range(1, config.max_iterations + 1):
        # Count tasks solved by iteration i
        count = 0
        for task_result in results:
            # A task solved by iteration i means it was solved in <= i iterations
            if task_result["solved_train"] and task_result["iterations_used"] <= i:
                count += 1
        solve_by_iter[str(i)] = count

    return solve_by_iter
