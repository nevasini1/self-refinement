"""GSM8K benchmark orchestration."""

import json
import logging
import random
from pathlib import Path

from .models import ModelClient
from .refinement import RefinementConfig, RefinementEngine, RefinementResult
from .utils import ensure_dir, save_json, timer

logger = logging.getLogger("refinement.gsm")


def load_gsm8k_problems(path: str | Path) -> list[dict]:
    """Load GSM8K problems from JSONL file.

    Each line: {"question": "...", "answer": "..."}
    """
    problems = []
    p = Path(path)
    if not p.exists():
        logger.error(f"GSM8K file not found: {path}")
        return problems

    with open(p) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    item = json.loads(line)
                    problems.append(item)
                except json.JSONDecodeError:
                    continue

    logger.info(f"Loaded {len(problems)} GSM8K problems from {path}")
    return problems


def select_problems(problems: list[dict], n: int = 100, seed: int = 42) -> list[dict]:
    """Select a reproducible subset of problems."""
    rng = random.Random(seed)
    return rng.sample(problems, min(n, len(problems)))


def solve_gsm_benchmark(
    client: ModelClient,
    data_path: str | Path,
    output_dir: str | Path,
    n_problems: int = 100,
    config: RefinementConfig | None = None,
    seed: int = 42,
) -> dict:
    """Run the full GSM8K benchmark with refinement.

    Returns:
        Results dict with metrics and per-problem data.
    """
    config = config or RefinementConfig()
    output_path = ensure_dir(Path(output_dir) / "gsm_solutions")
    engine = RefinementEngine(client, config)

    # Load and select problems
    problems = load_gsm8k_problems(data_path)
    if not problems:
        logger.error(f"No GSM8K problems found at {data_path}")
        return {"error": "No problems found"}

    selected = select_problems(problems, n_problems, seed)
    logger.info(f"Selected {len(selected)} GSM8K problems")

    # Process problems
    results = []
    solved_count = 0
    baseline_solved = 0

    for idx, problem in enumerate(selected):
        problem_id = f"gsm_{idx:04d}"
        question = problem.get("question", "")
        answer = problem.get("answer", "")

        with timer(f"GSM problem {idx + 1}/{len(selected)}", logger):
            result = engine.refine_gsm_task(question, answer, problem_id)

        # Check baseline (iteration 1 only)
        baseline_pass = False
        if result.all_attempts:
            first = result.all_attempts[0]
            if first.all_train_pass:
                baseline_pass = True

        if baseline_pass:
            baseline_solved += 1

        if result.solved:
            solved_count += 1

        problem_result = {
            "problem_id": problem_id,
            "solved": result.solved,
            "iterations_used": result.iterations_used,
            "best_score": result.best_score,
            "baseline_solved": baseline_pass,
        }
        results.append(problem_result)

        # Save per-problem solution
        solution_data = {
            "problem_id": problem_id,
            "question": question,
            "expected_answer": answer,
            "solved": result.solved,
            "iterations_used": result.iterations_used,
            "best_score": result.best_score,
            "solution": result.best_attempt.code if result.best_attempt else None,
            "all_scores": [a.mean_score for a in result.all_attempts],
            "method": result.best_attempt.train_results[0].get("method") if result.best_attempt else None,
        }
        save_json(solution_data, output_path / f"{problem_id}.json")

    # Compute solve by iteration
    solve_by_iteration = {}
    for i in range(1, config.max_iterations + 1):
        count = sum(
            1 for r in results
            if r["solved"] and r["iterations_used"] <= i
        )
        solve_by_iteration[str(i)] = count

    summary = {
        "total_problems": len(selected),
        "solved": solved_count,
        "accuracy": solved_count / len(selected) if selected else 0,
        "baseline_solved": baseline_solved,
        "baseline_accuracy": baseline_solved / len(selected) if selected else 0,
        "per_problem": results,
        "solve_by_iteration": solve_by_iteration,
    }

    logger.info(
        f"GSM Results: {solved_count}/{len(selected)} solved "
        f"({summary['accuracy']:.1%}), "
        f"baseline={baseline_solved} ({summary['baseline_accuracy']:.1%})"
    )

    return summary
