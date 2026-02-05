"""Soft scoring for ARC grids and GSM8K answers."""

import re


def score_arc_grid(predicted: list[list[int]] | None, expected: list[list[int]]) -> float:
    """Cell-by-cell soft score for ARC grids.

    Returns:
        Float between 0.0 and 1.0. 1.0 = perfect match.
    """
    if predicted is None:
        return 0.0

    exp_rows = len(expected)
    exp_cols = len(expected[0]) if expected else 0
    pred_rows = len(predicted) if predicted else 0
    pred_cols = len(predicted[0]) if predicted and predicted[0] else 0

    if pred_rows == 0 or pred_cols == 0:
        return 0.0

    # Size mismatch penalty
    if pred_rows != exp_rows or pred_cols != exp_cols:
        # Give partial credit based on overlap
        max_rows = max(pred_rows, exp_rows)
        max_cols = max(pred_cols, exp_cols)
        total_cells = max_rows * max_cols
        matching = 0
        for r in range(min(pred_rows, exp_rows)):
            for c in range(min(pred_cols, exp_cols)):
                if predicted[r][c] == expected[r][c]:
                    matching += 1
        return matching / total_cells

    # Same size: cell-by-cell comparison
    total_cells = exp_rows * exp_cols
    if total_cells == 0:
        return 1.0

    matching = sum(
        1 for r in range(exp_rows) for c in range(exp_cols)
        if predicted[r][c] == expected[r][c]
    )
    return matching / total_cells


def is_arc_perfect(predicted: list[list[int]] | None, expected: list[list[int]]) -> bool:
    """Check if predicted grid perfectly matches expected."""
    return predicted is not None and predicted == expected


def extract_and_score_gsm(output: str | None, answer: str) -> tuple[float, float | None]:
    """Score a GSM8K answer.

    Args:
        output: Model output (text or code stdout)
        answer: Expected answer string (may contain #### format)

    Returns:
        Tuple of (score, extracted_number).
        score: 1.0 if correct, 0.0 otherwise.
        extracted_number: The number extracted from output, or None.
    """
    if output is None:
        return 0.0, None

    # Extract expected number from answer
    expected_num = _extract_answer_number(answer)
    if expected_num is None:
        return 0.0, None

    # Extract predicted number from output
    predicted_num = _extract_last_number(output)
    if predicted_num is None:
        return 0.0, None

    # Compare (with tolerance for floating point)
    if abs(predicted_num - expected_num) < 0.01:
        return 1.0, predicted_num

    # Check integer comparison
    if predicted_num == int(predicted_num) and expected_num == int(expected_num):
        if int(predicted_num) == int(expected_num):
            return 1.0, predicted_num

    return 0.0, predicted_num


def _extract_answer_number(answer: str) -> float | None:
    """Extract number from GSM8K answer field."""
    # Look for #### pattern first
    match = re.search(r"####\s*(.+?)(?:\n|$)", answer)
    if match:
        return _parse_number(match.group(1).strip())
    # Otherwise try to find a number
    return _extract_last_number(answer)


def _extract_last_number(text: str) -> float | None:
    """Extract the last number from text."""
    cleaned = text.replace(",", "").replace("$", "")
    numbers = re.findall(r"-?\d+\.?\d*", cleaned)
    if numbers:
        return _parse_number(numbers[-1])
    return None


def _parse_number(s: str) -> float | None:
    """Parse a number string, removing formatting."""
    cleaned = s.replace(",", "").replace("$", "").strip()
    try:
        return float(cleaned)
    except ValueError:
        return None
