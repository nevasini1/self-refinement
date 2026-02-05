"""CLI entry point for Self-Refinement Loop benchmarks."""

import argparse
import sys
import time
from pathlib import Path

from src.models import ModelClient
from src.refinement import RefinementConfig
from src.utils import ensure_dir, save_json, setup_logging


def parse_args():
    parser = argparse.ArgumentParser(
        description="Self-Refinement Loop: ARC-AGI + GSM8K benchmarks"
    )
    parser.add_argument(
        "--benchmark", choices=["arc", "gsm", "both"], default="both",
        help="Which benchmark to run (default: both)"
    )
    parser.add_argument(
        "--arc-tasks", type=int, default=50,
        help="Number of ARC tasks to evaluate (default: 50)"
    )
    parser.add_argument(
        "--gsm-problems", type=int, default=100,
        help="Number of GSM8K problems to evaluate (default: 100)"
    )
    parser.add_argument(
        "--max-iterations", type=int, default=5,
        help="Maximum refinement iterations per task (default: 5)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    parser.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)"
    )
    return parser.parse_args()


def check_prerequisites(client: ModelClient, args) -> bool:
    """Check that models and data are available."""
    logger = setup_logging(args.log_level)

    # Check models
    available, missing = client.check_models_available()
    if not available:
        logger.error(f"Missing models: {missing}")
        logger.error("Run: ./setup.sh  or  ollama pull <model>")
        return False

    # Check data
    base = Path(__file__).parent
    if args.benchmark in ("arc", "both"):
        arc_dir = base / "data" / "arc"
        if not any(arc_dir.rglob("*.json")):
            logger.error(f"No ARC data found in {arc_dir}")
            logger.error("Run: ./setup.sh")
            return False

    if args.benchmark in ("gsm", "both"):
        gsm_path = base / "data" / "gsm8k" / "test.jsonl"
        if not gsm_path.exists():
            logger.error(f"GSM8K data not found at {gsm_path}")
            logger.error("Run: ./setup.sh")
            return False

    return True


def generate_charts(arc_results: dict | None, gsm_results: dict | None,
                    charts_dir: Path, max_iterations: int):
    """Generate matplotlib charts from results."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ensure_dir(charts_dir)

    # --- Chart 1: Baseline vs Refined (bar chart) ---
    fig, ax = plt.subplots(figsize=(8, 5))
    benchmarks = []
    baseline_accs = []
    refined_accs = []

    if arc_results and "error" not in arc_results:
        benchmarks.append("ARC-AGI\n(train)")
        baseline_accs.append(arc_results["baseline_accuracy"] * 100)
        refined_accs.append(arc_results["train_accuracy"] * 100)

        if arc_results.get("test_accuracy") is not None:
            benchmarks.append("ARC-AGI\n(test)")
            baseline_accs.append(arc_results["baseline_accuracy"] * 100)
            refined_accs.append(arc_results["test_accuracy"] * 100)

    if gsm_results and "error" not in gsm_results:
        benchmarks.append("GSM8K")
        baseline_accs.append(gsm_results["baseline_accuracy"] * 100)
        refined_accs.append(gsm_results["accuracy"] * 100)

    if benchmarks:
        x = range(len(benchmarks))
        width = 0.35
        bars1 = ax.bar([i - width / 2 for i in x], baseline_accs, width,
                       label="Baseline (pass@1)", color="#5B9BD5", alpha=0.85)
        bars2 = ax.bar([i + width / 2 for i in x], refined_accs, width,
                       label=f"Refined ({max_iterations} iter)", color="#ED7D31", alpha=0.85)

        ax.set_ylabel("Accuracy (%)")
        ax.set_title("Baseline vs Refined Accuracy")
        ax.set_xticks(list(x))
        ax.set_xticklabels(benchmarks)
        ax.legend()
        ax.set_ylim(0, max(max(baseline_accs + refined_accs) * 1.3, 10))

        for bar_group in [bars1, bars2]:
            for bar in bar_group:
                height = bar.get_height()
                ax.annotate(f"{height:.1f}%",
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3), textcoords="offset points",
                           ha="center", va="bottom", fontsize=9)

        plt.tight_layout()
        plt.savefig(charts_dir / "baseline_vs_refined.png", dpi=150)
        plt.close()

    # --- Chart 2: Accuracy over iterations (line chart) ---
    fig, ax = plt.subplots(figsize=(8, 5))
    has_data = False

    if arc_results and "solve_by_iteration" in arc_results:
        iters = sorted(arc_results["solve_by_iteration"].keys(), key=int)
        total = arc_results["total_tasks"]
        cumulative = [arc_results["solve_by_iteration"][i] / total * 100 for i in iters]
        ax.plot([int(i) for i in iters], cumulative, "o-", label="ARC-AGI",
                color="#5B9BD5", linewidth=2, markersize=8)
        has_data = True

    if gsm_results and "solve_by_iteration" in gsm_results:
        iters = sorted(gsm_results["solve_by_iteration"].keys(), key=int)
        total = gsm_results["total_problems"]
        cumulative = [gsm_results["solve_by_iteration"][i] / total * 100 for i in iters]
        ax.plot([int(i) for i in iters], cumulative, "s-", label="GSM8K",
                color="#ED7D31", linewidth=2, markersize=8)
        has_data = True

    if has_data:
        ax.set_xlabel("Refinement Iteration")
        ax.set_ylabel("Cumulative Solve Rate (%)")
        ax.set_title("Accuracy Over Refinement Iterations")
        ax.legend()
        ax.set_xticks(range(1, max_iterations + 1))
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(charts_dir / "accuracy_over_iterations.png", dpi=150)
        plt.close()

    # --- Chart 3: Strategy accumulation (dual-axis, ARC only) ---
    if arc_results and "accuracy_over_tasks" in arc_results:
        data = arc_results["accuracy_over_tasks"]
        if data:
            fig, ax1 = plt.subplots(figsize=(10, 5))

            task_indices = [d["task_index"] for d in data]
            accuracies = [d["cumulative_accuracy"] * 100 for d in data]
            strategies = [d["strategy_count"] for d in data]

            color1 = "#5B9BD5"
            ax1.set_xlabel("Tasks Processed")
            ax1.set_ylabel("Cumulative Accuracy (%)", color=color1)
            ax1.plot(task_indices, accuracies, "-", color=color1, linewidth=2,
                    label="Accuracy")
            ax1.tick_params(axis="y", labelcolor=color1)
            ax1.set_ylim(0, max(max(accuracies) * 1.3, 10))

            ax2 = ax1.twinx()
            color2 = "#70AD47"
            ax2.set_ylabel("Accumulated Strategies", color=color2)
            ax2.fill_between(task_indices, strategies, alpha=0.3, color=color2)
            ax2.plot(task_indices, strategies, "-", color=color2, linewidth=1.5,
                    label="Strategies")
            ax2.tick_params(axis="y", labelcolor=color2)

            ax1.set_title("Strategy Accumulation Effect on Accuracy")
            fig.legend(loc="upper left", bbox_to_anchor=(0.12, 0.88))
            ax1.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(charts_dir / "strategy_accumulation.png", dpi=150)
            plt.close()


def write_results_summary(arc_results: dict | None, gsm_results: dict | None,
                          results_dir: Path, output_dir: Path, elapsed: float,
                          max_iterations: int):
    """Write human-readable results summary."""
    lines = []
    lines.append("=" * 60)
    lines.append("POETIQ-STYLE REFINEMENT LOOP — RESULTS SUMMARY")
    lines.append("=" * 60)
    lines.append(f"Total time: {elapsed:.1f}s ({elapsed / 60:.1f} min)")
    lines.append(f"Max iterations: {max_iterations}")
    lines.append("")

    if arc_results and "error" not in arc_results:
        lines.append("--- ARC-AGI ---")
        lines.append(f"Tasks evaluated:    {arc_results['total_tasks']}")
        lines.append(f"Baseline (pass@1):  {arc_results['baseline_solved']}/{arc_results['total_tasks']} "
                     f"({arc_results['baseline_accuracy']:.1%})")
        lines.append(f"Refined (train):    {arc_results['train_solved']}/{arc_results['total_tasks']} "
                     f"({arc_results['train_accuracy']:.1%})")
        lines.append(f"Refined (test):     {arc_results['test_solved']}/{arc_results['total_tasks']} "
                     f"({arc_results['test_accuracy']:.1%})")
        lines.append(f"Strategies found:   {arc_results['strategies_extracted']}")
        improvement = arc_results['train_accuracy'] - arc_results['baseline_accuracy']
        lines.append(f"Improvement:        +{improvement:.1%} (train)")
        lines.append("")

    if gsm_results and "error" not in gsm_results:
        lines.append("--- GSM8K ---")
        lines.append(f"Problems evaluated: {gsm_results['total_problems']}")
        lines.append(f"Baseline (pass@1):  {gsm_results['baseline_solved']}/{gsm_results['total_problems']} "
                     f"({gsm_results['baseline_accuracy']:.1%})")
        lines.append(f"Refined:            {gsm_results['solved']}/{gsm_results['total_problems']} "
                     f"({gsm_results['accuracy']:.1%})")
        improvement = gsm_results['accuracy'] - gsm_results['baseline_accuracy']
        lines.append(f"Improvement:        +{improvement:.1%}")
        lines.append("")

    lines.append("=" * 60)

    summary_text = "\n".join(lines)

    # Write to results/results.txt
    with open(results_dir / "results.txt", "w") as f:
        f.write(summary_text)

    # Write detailed quantitative results
    detailed_lines = list(lines)  # copy
    detailed_lines.append("")
    detailed_lines.append("DETAILED BREAKDOWN")
    detailed_lines.append("-" * 40)

    if arc_results and "error" not in arc_results:
        detailed_lines.append("\nARC Per-Task Results:")
        detailed_lines.append(f"{'Task ID':<20} {'Solved':<8} {'Iters':<6} {'Score':<8} {'Test':<6}")
        detailed_lines.append("-" * 48)
        for r in arc_results.get("per_task", []):
            detailed_lines.append(
                f"{r['task_id']:<20} {'Yes' if r['solved_train'] else 'No':<8} "
                f"{r['iterations_used']:<6} {r['best_train_score']:.2f}    "
                f"{'Yes' if r.get('solved_test') else 'No':<6}"
            )

        detailed_lines.append(f"\nSolve by iteration:")
        for iter_num, count in sorted(arc_results.get("solve_by_iteration", {}).items(), key=lambda x: int(x[0])):
            detailed_lines.append(f"  By iteration {iter_num}: {count}/{arc_results['total_tasks']}")

    if gsm_results and "error" not in gsm_results:
        detailed_lines.append("\nGSM8K Per-Problem Results:")
        detailed_lines.append(f"{'Problem ID':<15} {'Solved':<8} {'Iters':<6} {'Score':<8}")
        detailed_lines.append("-" * 37)
        for r in gsm_results.get("per_problem", []):
            detailed_lines.append(
                f"{r['problem_id']:<15} {'Yes' if r['solved'] else 'No':<8} "
                f"{r['iterations_used']:<6} {r['best_score']:.2f}"
            )

        detailed_lines.append(f"\nSolve by iteration:")
        for iter_num, count in sorted(gsm_results.get("solve_by_iteration", {}).items(), key=lambda x: int(x[0])):
            detailed_lines.append(f"  By iteration {iter_num}: {count}/{gsm_results['total_problems']}")

    with open(output_dir / "quantitative_results.txt", "w") as f:
        f.write("\n".join(detailed_lines))

    print(summary_text)


def main():
    args = parse_args()
    logger = setup_logging(args.log_level)
    base = Path(__file__).parent

    # Initialize client
    try:
        client = ModelClient()
    except ImportError as e:
        logger.error(str(e))
        sys.exit(1)

    # Check prerequisites
    if not check_prerequisites(client, args):
        sys.exit(1)

    logger.info("All prerequisites satisfied. Starting benchmarks.")

    # Config
    config = RefinementConfig(max_iterations=args.max_iterations)
    results_dir = ensure_dir(base / "results")
    charts_dir = ensure_dir(base / "results" / "charts")
    output_dir = ensure_dir(base / "output")

    arc_results = None
    gsm_results = None
    start_time = time.time()

    # Run ARC benchmark
    if args.benchmark in ("arc", "both"):
        from src.arc_solver import solve_arc_benchmark
        logger.info(f"Starting ARC-AGI benchmark ({args.arc_tasks} tasks)...")
        arc_results = solve_arc_benchmark(
            client=client,
            data_dir=base / "data" / "arc",
            output_dir=output_dir,
            n_tasks=args.arc_tasks,
            config=config,
            seed=args.seed,
        )
        save_json(arc_results, results_dir / "arc_results.json")

    # Run GSM8K benchmark
    if args.benchmark in ("gsm", "both"):
        from src.gsm_solver import solve_gsm_benchmark
        logger.info(f"Starting GSM8K benchmark ({args.gsm_problems} problems)...")
        gsm_results = solve_gsm_benchmark(
            client=client,
            data_path=base / "data" / "gsm8k" / "test.jsonl",
            output_dir=output_dir,
            n_problems=args.gsm_problems,
            config=config,
            seed=args.seed,
        )
        save_json(gsm_results, results_dir / "gsm_results.json")

    elapsed = time.time() - start_time

    # Generate charts
    logger.info("Generating charts...")
    generate_charts(arc_results, gsm_results, charts_dir, args.max_iterations)

    # Write summary
    write_results_summary(arc_results, gsm_results, results_dir, output_dir,
                         elapsed, args.max_iterations)

    logger.info(f"Done! Results in results/ and output/")


if __name__ == "__main__":
    main()
