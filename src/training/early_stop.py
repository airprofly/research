"""Early-stopping helper."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from src.config import MonitorMode


@dataclass
class EarlyStopping:
    """Track the best monitored metric and signal when training should stop.

    Attributes:
        patience (int): Number of epochs without improvement before stopping.
        mode (MonitorMode): Whether lower or higher metric is better.
        best (float | None): Best metric value seen so far.
        best_epoch (int): Epoch index of the best metric.
        num_bad_epochs (int): Consecutive epochs without improvement.
    """

    patience: int
    mode: MonitorMode = MonitorMode.MIN
    best: float | None = None
    best_epoch: int = 0
    num_bad_epochs: int = 0

    def __post_init__(self) -> None:
        self.mode = MonitorMode(self.mode)
        if self.patience < 0:
            raise ValueError(f"patience must be >= 0, got {self.patience}")

    def state_dict(self) -> dict[str, Any]:
        """Serialize early-stopping state for checkpoint resume.

        Returns:
            dict[str, Any]: Serializable early-stopping state.
        """
        return {
            "patience": self.patience,
            "mode": self.mode.value,
            "best": self.best,
            "best_epoch": self.best_epoch,
            "num_bad_epochs": self.num_bad_epochs,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore early-stopping state from a checkpoint.

        Args:
            state (Mapping[str, Any]): Serialized early-stopping state.

        Raises:
            ValueError: If required fields are missing or invalid.
        """
        required = ("patience", "mode", "best", "best_epoch", "num_bad_epochs")
        missing = [key for key in required if key not in state]
        if missing:
            raise ValueError(f"EarlyStopping state missing fields: {missing}")
        self.patience = int(state["patience"])
        if self.patience < 0:
            raise ValueError(f"patience must be >= 0, got {self.patience}")
        self.mode = MonitorMode(str(state["mode"]))
        best_raw = state["best"]
        self.best = None if best_raw is None else float(best_raw)
        self.best_epoch = int(state["best_epoch"])
        self.num_bad_epochs = int(state["num_bad_epochs"])

    def update(self, value: float, epoch: int) -> bool:
        """Update state with a new metric value.

        Args:
            value (float): New monitored metric value.
            epoch (int): Current epoch index.

        Returns:
            bool: Whether the value improved on the best so far.
        """
        if self.is_better(value):
            self.best = value
            self.best_epoch = epoch
            self.num_bad_epochs = 0
            return True
        self.num_bad_epochs += 1
        return False

    def is_better(self, value: float) -> bool:
        """Check whether ``value`` improves on the current best.

        Args:
            value (float): Metric value to compare.

        Returns:
            bool: True if the value is better according to ``mode``.
        """
        if self.best is None:
            return True
        if self.mode == MonitorMode.MIN:
            return value < self.best
        return value > self.best

    @property
    def should_stop(self) -> bool:
        """Whether the patience budget is exhausted.

        Returns:
            bool: True once consecutive non-improving epochs reach ``patience``.
        """
        return self.num_bad_epochs >= self.patience
