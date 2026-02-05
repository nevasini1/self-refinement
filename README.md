# Self-Refinement Loops on a Tiny Model

Iterative refinement system (generate → execute → verify → feedback → refine) applied to 3B local models, targeting ARC-AGI and GSM8K benchmarks.

**Novel feature: Progressive Strategy Distillation** — successful solution patterns are extracted and injected as few-shot hints for subsequent tasks.

## Quick Start

```bash
# One-click setup (installs ollama, pulls models, downloads data)
./setup.sh

# Run both benchmarks (50 ARC tasks + 100 GSM8K problems)
python main.py

# Run specific benchmark with custom settings
python main.py --benchmark arc --arc-tasks 10 --max-iterations 3
python main.py --benchmark gsm --gsm-problems 20
```

## Architecture

### Two-Model Pipeline
- **qwen2.5-coder:3b-instruct** — all code generation (ARC transforms, GSM computations)
- **qwen2.5:3b-instruct** — analysis, feedback interpretation, strategy extraction

### Refinement Loop (per task)
```
Iteration 1 (temp=0.2): Solver prompt + strategy hints → code → sandbox → score
Iteration 2 (temp=0.3): Feedback (prev code, PASS/FAIL, diffs) → code → sandbox → score
Iteration 3 (temp=0.4): Feedback with ranked solution history (top 3) → code → score
...
Iteration 5 (temp=0.6): Maximum diversity attempt
```

### Progressive Strategy Distillation
1. When a task is solved, the analysis model extracts CATEGORY, PATTERN, STRATEGY
2. Strategies are persisted to JSON and loaded on subsequent tasks
3. Most recent 3 strategies injected as hints in solver prompts
4. Tasks processed sequentially to allow accumulation

### Sandbox Execution
- Transform code executed in isolated subprocess
- `PYTHONHASHSEED=0` for determinism
- 2-second timeout, automatic cleanup
- Input/output via JSON stdin/stdout

## Project Structure

```
poe/
├── main.py              # CLI entry point + chart generation
├── setup.sh             # One-click install
├── requirements.txt
├── src/
│   ├── utils.py         # Grid formatting, code extraction, logging
│   ├── sandbox.py       # Subprocess code execution with timeout
│   ├── scoring.py       # Soft scoring (ARC cell-by-cell, GSM numeric)
│   ├── models.py        # Ollama client (2-model routing)
│   ├── prompts.py       # All prompt templates
│   ├── strategy.py      # Strategy Distillation store
│   ├── refinement.py    # Core refinement loop engine
│   ├── arc_solver.py    # ARC benchmark orchestration
│   └── gsm_solver.py    # GSM8K benchmark orchestration
├── data/                # Populated by setup.sh
├── results/             # Summary + charts
└── output/              # Detailed logs + per-task solutions
```

## CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| `--benchmark` | `both` | `arc`, `gsm`, or `both` |
| `--arc-tasks` | `50` | Number of ARC tasks |
| `--gsm-problems` | `100` | Number of GSM8K problems |
| `--max-iterations` | `5` | Max refinement iterations |
| `--seed` | `42` | Random seed |
| `--log-level` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` |

## Output

- `results/results.txt` — human-readable summary
- `results/arc_results.json` / `gsm_results.json` — full metrics
- `results/charts/` — baseline_vs_refined, accuracy_over_iterations, strategy_accumulation
- `output/quantitative_results.txt` — detailed per-task breakdown
- `output/arc_solutions/` — per-task solution JSONs
- `output/gsm_solutions/` — per-problem solution JSONs
- `output/arc_strategies.json` — extracted strategies

## Expected Results (approximate)

| Metric | Baseline (pass@1) | Refined (5 iter) |
|--------|-------------------|-------------------|
| ARC-AGI | ~3-8% | ~10-25% |
| GSM8K | ~30-45% | ~45-60% |
