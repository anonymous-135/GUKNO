from __future__ import annotations

from dataclasses import asdict, dataclass
import math


@dataclass
class EarlyStoppingTracker:
    """Two-track early stopping with exact-best and patience references."""

    start_step: int
    patience_steps: int
    min_relative_delta: float
    best_value: float | None = None
    best_step: int | None = None
    reference_value: float | None = None
    last_qualifying_step: int | None = None

    def observe(self, value: float, step: int) -> tuple[bool, bool]:
        """Return ``(is_exact_best, should_stop)`` after an observation."""
        if not math.isfinite(value):
            return False, False
        # The best model is tracked from the first observation; only patience
        # waits for ``start_step``.
        is_exact_best = self.best_value is None or value < self.best_value
        if is_exact_best:
            self.best_value = value
            self.best_step = step
        if step < self.start_step:
            return is_exact_best, False

        if self.reference_value is None:
            self.reference_value = value
            self.last_qualifying_step = step
        elif value <= self.reference_value * (1.0 - self.min_relative_delta):
            self.reference_value = value
            self.last_qualifying_step = step

        assert self.last_qualifying_step is not None
        return is_exact_best, step - self.last_qualifying_step >= self.patience_steps

    def state_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_state_dict(cls, state: dict) -> "EarlyStoppingTracker":
        return cls(
            start_step=int(state["start_step"]),
            patience_steps=int(state["patience_steps"]),
            min_relative_delta=float(state["min_relative_delta"]),
            best_value=(
                None if state.get("best_value") is None else float(state["best_value"])
            ),
            best_step=(
                None if state.get("best_step") is None else int(state["best_step"])
            ),
            reference_value=(
                None
                if state.get("reference_value") is None
                else float(state["reference_value"])
            ),
            last_qualifying_step=(
                None
                if state.get("last_qualifying_step") is None
                else int(state["last_qualifying_step"])
            ),
        )
