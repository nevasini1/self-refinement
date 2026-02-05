"""Progressive Strategy Distillation — extract and reuse successful patterns."""

import json
import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

logger = logging.getLogger("refinement.strategy")


@dataclass
class Strategy:
    """A distilled strategy from a successfully solved task."""
    category: str
    pattern: str
    strategy: str
    task_id: str
    iterations_needed: int
    score: float

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Strategy":
        return cls(**d)


class StrategyStore:
    """Persistent store for extracted strategies."""

    def __init__(self, path: str | Path | None = None):
        self.strategies: list[Strategy] = []
        self.path = Path(path) if path else None
        if self.path and self.path.exists():
            self._load()

    def add(self, strategy: Strategy) -> None:
        """Add a strategy and persist."""
        self.strategies.append(strategy)
        logger.info(f"Strategy added: [{strategy.category}] {strategy.pattern[:60]}")
        if self.path:
            self._save()

    def get_hints(self, max_hints: int = 3) -> list[dict]:
        """Get most recent strategies as hint dicts."""
        recent = self.strategies[-max_hints:]
        return [s.to_dict() for s in recent]

    def get_by_category(self, category: str) -> list[Strategy]:
        """Get strategies by category."""
        return [s for s in self.strategies if s.category == category]

    @property
    def count(self) -> int:
        return len(self.strategies)

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w") as f:
            json.dump([s.to_dict() for s in self.strategies], f, indent=2)

    def _load(self) -> None:
        try:
            with open(self.path) as f:
                data = json.load(f)
            self.strategies = [Strategy.from_dict(d) for d in data]
            logger.info(f"Loaded {len(self.strategies)} strategies from {self.path}")
        except Exception as e:
            logger.warning(f"Failed to load strategies: {e}")
            self.strategies = []


def extract_strategy_from_response(response: str, task_id: str,
                                    iterations: int, score: float) -> Strategy | None:
    """Parse strategy extraction response into a Strategy object."""
    category_match = re.search(r"CATEGORY:\s*(.+?)(?:\n|$)", response)
    pattern_match = re.search(r"PATTERN:\s*(.+?)(?:\n|$)", response)
    strategy_match = re.search(r"STRATEGY:\s*(.+?)(?:\n|$)", response, re.DOTALL)

    if not all([category_match, pattern_match, strategy_match]):
        logger.warning(f"Failed to parse strategy from response for {task_id}")
        return None

    category = category_match.group(1).strip().lower()
    valid_categories = {
        "symmetry", "color_mapping", "object_detection", "geometric_transform",
        "pattern_completion", "scaling", "tiling", "border_ops", "counting",
        "conditional", "other"
    }
    if category not in valid_categories:
        category = "other"

    return Strategy(
        category=category,
        pattern=pattern_match.group(1).strip(),
        strategy=strategy_match.group(1).strip(),
        task_id=task_id,
        iterations_needed=iterations,
        score=score,
    )
