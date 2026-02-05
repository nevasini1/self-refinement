"""All prompt templates for the refinement system."""

# =============================================================================
# ARC Prompts
# =============================================================================

ARC_SOLVER_PROMPT = """\
You are solving an ARC-AGI puzzle. Analyze the training examples to find the transformation pattern, then write a Python function to implement it.

{task_examples}

{strategy_hints}

Write a Python function `def transform(grid: np.ndarray) -> np.ndarray` that takes a 2D numpy array of integers and returns the transformed grid.

Rules:
- Import numpy as np is already available
- The function must work for ANY valid input following the pattern, not just the examples
- Return a numpy array or list of lists
- Focus on the GENERAL pattern, not hardcoding example outputs
- Common ARC patterns: color mapping, symmetry, rotation, flood fill, object detection, scaling, tiling, border operations

Think step by step about what transformation maps each input to its output, then write the code.

```python
def transform(grid: np.ndarray) -> np.ndarray:
```"""

ARC_FEEDBACK_PROMPT = """\
Your previous transform function did not produce correct outputs for all examples. Here is what happened:

Previous code:
```python
{previous_code}
```

Results per example:
{per_example_results}

Overall score: {score:.1%}

{error_details}

Analyze what went wrong and write an improved `def transform(grid: np.ndarray) -> np.ndarray` function.

{strategy_hints}

Think about:
1. What pattern did you miss or get wrong?
2. Are there edge cases you didn't handle?
3. Is the transformation rule actually different from what you assumed?

```python
def transform(grid: np.ndarray) -> np.ndarray:
```"""

ARC_FEEDBACK_WITH_HISTORY_PROMPT = """\
You are solving an ARC-AGI puzzle. Multiple previous attempts have been tried. Here are the best solutions so far, ranked by score:

{task_examples}

Previous attempts (ranked by score):
{solution_history}

The best score so far is {best_score:.1%}. Try a DIFFERENT approach.

{strategy_hints}

Think about what ALL previous attempts got wrong. Consider completely different transformation rules. Write an improved function.

```python
def transform(grid: np.ndarray) -> np.ndarray:
```"""

# =============================================================================
# GSM Prompts
# =============================================================================

GSM_SOLVER_PROMPT = """\
Solve this math problem step by step. Show your reasoning clearly, then give the final numeric answer after ####.

Problem: {problem}

Solve step by step, then end with:
#### <your numeric answer>"""

GSM_CODE_SOLVER_PROMPT = """\
Solve this math problem by writing Python code. The code should compute and print the final numeric answer.

Problem: {problem}

{previous_attempt}

Write Python code that computes the answer and prints it. Use only standard library and math module.

```python
"""

GSM_CODE_FEEDBACK_PROMPT = """\
Your previous code produced the wrong answer for this math problem.

Problem: {problem}

Previous code:
```python
{previous_code}
```

Output: {output}
Expected answer: {expected}

Fix the code to produce the correct answer. Think carefully about the math.

```python
"""

# =============================================================================
# Strategy Prompts
# =============================================================================

STRATEGY_EXTRACTION_PROMPT = """\
A transform function successfully solved an ARC-AGI puzzle. Analyze the code and extract the strategy used.

Task training examples:
{task_examples}

Successful code:
```python
{code}
```

It took {iterations} iteration(s) to solve this task.

Extract the strategy in this exact format:
CATEGORY: <one of: symmetry, color_mapping, object_detection, geometric_transform, pattern_completion, scaling, tiling, border_ops, counting, conditional, other>
PATTERN: <brief description of the input-output pattern, 1 sentence>
STRATEGY: <brief description of the code approach that worked, 1-2 sentences>"""

STRATEGY_HINT_PROMPT = """\
Previously successful strategies that may be relevant:
{strategies}

Consider if any of these patterns apply to the current task."""


def format_strategy_hints(strategies: list[dict]) -> str:
    """Format strategy hints for prompt injection."""
    if not strategies:
        return ""
    parts = []
    for i, s in enumerate(strategies, 1):
        parts.append(f"{i}. [{s['category']}] {s['pattern']} → {s['strategy']}")
    hints = "\n".join(parts)
    return STRATEGY_HINT_PROMPT.format(strategies=hints)


def format_per_example_results(results: list[dict]) -> str:
    """Format per-example results for feedback prompt."""
    parts = []
    for i, r in enumerate(results, 1):
        status = "PASS" if r["perfect"] else "FAIL"
        parts.append(f"Example {i}: {status} (score: {r['score']:.1%})")
        if not r["perfect"] and r.get("diff"):
            parts.append(f"  Diff:\n  {r['diff']}")
        if r.get("error"):
            parts.append(f"  Error: {r['error']}")
    return "\n".join(parts)


def format_solution_history(attempts: list) -> str:
    """Format ranked solution history for feedback prompt."""
    parts = []
    for i, attempt in enumerate(attempts, 1):
        parts.append(f"Attempt {i} (score: {attempt.mean_score:.1%}, iteration {attempt.iteration}):")
        parts.append(f"```python\n{attempt.code}\n```")
        for j, r in enumerate(attempt.train_results, 1):
            status = "PASS" if r["perfect"] else "FAIL"
            parts.append(f"  Example {j}: {status}")
        parts.append("")
    return "\n".join(parts)
