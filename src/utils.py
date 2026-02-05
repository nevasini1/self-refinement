"""Utility functions for grid formatting, code extraction, logging, and timers."""

import json
import logging
import os
import re
import time
from contextlib import contextmanager
from pathlib import Path


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure and return the root logger."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger("refinement")


@contextmanager
def timer(label: str, logger: logging.Logger | None = None):
    """Context manager that logs elapsed time."""
    start = time.time()
    yield
    elapsed = time.time() - start
    msg = f"{label}: {elapsed:.2f}s"
    if logger:
        logger.info(msg)
    else:
        print(msg)


def ensure_dir(path: str | Path) -> Path:
    """Create directory if it doesn't exist, return Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(data: dict | list, path: str | Path) -> None:
    """Save data as JSON."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(data, f, indent=2)


def load_json(path: str | Path) -> dict | list:
    """Load JSON from file."""
    with open(path) as f:
        return json.load(f)


# --- Grid formatting ---

def grid_to_text(grid: list[list[int]]) -> str:
    """Convert a 2D grid to a compact text representation."""
    return "\n".join(" ".join(str(c) for c in row) for row in grid)


def grid_to_diagram(grid: list[list[int]]) -> str:
    """Convert a grid to a visual diagram with borders."""
    if not grid or not grid[0]:
        return "(empty grid)"
    rows = len(grid)
    cols = len(grid[0])
    lines = []
    header = "+" + "-" * (cols * 2 + 1) + "+"
    lines.append(header)
    for row in grid:
        line = "| " + " ".join(str(c) for c in row) + " |"
        lines.append(line)
    lines.append(header)
    lines.append(f"({rows}x{cols})")
    return "\n".join(lines)


def format_arc_task(task: dict) -> str:
    """Format an ARC task's training examples for prompt inclusion."""
    parts = []
    for i, example in enumerate(task["train"]):
        parts.append(f"Example {i + 1}:")
        parts.append(f"  Input ({len(example['input'])}x{len(example['input'][0])}):")
        parts.append("  " + grid_to_text(example["input"]).replace("\n", "\n  "))
        parts.append(f"  Output ({len(example['output'])}x{len(example['output'][0])}):")
        parts.append("  " + grid_to_text(example["output"]).replace("\n", "\n  "))
        parts.append("")
    return "\n".join(parts)


def grid_diff(predicted: list[list[int]], expected: list[list[int]]) -> str:
    """Show visual diff between predicted and expected grids."""
    lines = []
    pred_rows = len(predicted) if predicted else 0
    exp_rows = len(expected)
    pred_cols = len(predicted[0]) if predicted and predicted[0] else 0
    exp_cols = len(expected[0]) if expected[0] else 0

    if pred_rows != exp_rows or pred_cols != exp_cols:
        lines.append(f"Size mismatch: predicted {pred_rows}x{pred_cols} vs expected {exp_rows}x{exp_cols}")
        lines.append(f"Expected:\n{grid_to_text(expected)}")
        if predicted:
            lines.append(f"Got:\n{grid_to_text(predicted)}")
        return "\n".join(lines)

    diff_count = 0
    for r in range(exp_rows):
        row_parts = []
        for c in range(exp_cols):
            if predicted[r][c] != expected[r][c]:
                row_parts.append(f"[{predicted[r][c]}!={expected[r][c]}]")
                diff_count += 1
            else:
                row_parts.append(f" {expected[r][c]} ")
        lines.append(" ".join(row_parts))
    lines.append(f"({diff_count} cells differ)")
    return "\n".join(lines)


# --- Code extraction ---

def extract_code_block(text: str) -> str | None:
    """Extract the first Python code block from LLM output."""
    # Try ```python ... ``` first
    match = re.search(r"```python\s*\n(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    # Try ``` ... ```
    match = re.search(r"```\s*\n(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return None


def extract_gsm_answer(text: str) -> str | None:
    """Extract the answer after #### from GSM-style output."""
    match = re.search(r"####\s*(.+?)(?:\n|$)", text)
    if match:
        return match.group(1).strip()
    return None


def extract_number_from_text(text: str) -> float | None:
    """Extract the last number from a text string."""
    # Remove commas in numbers
    cleaned = text.replace(",", "")
    numbers = re.findall(r"-?\d+\.?\d*", cleaned)
    if numbers:
        try:
            return float(numbers[-1])
        except ValueError:
            return None
    return None
