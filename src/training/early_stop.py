"""Early-stopping helper."""

from dataclasses import dataclass


@dataclass
class EarlyStopping:
    """Track the best monitored metric and signal when training should stop.

    Attributes:
        patience (int): Number of epochs without improvement before stopping.
        mode (str): ``min`` or ``max``.
        best (float | None): Best metric value seen so far.
        best_epoch (int): Epoch index of the best metric.
        num_bad_epochs (int): Consecutive epochs without improvement.
    """

    patience: int
    mode: str = "min"
    best: float | None = None
    best_epoch: int = 0
    num_bad_epochs: int = 0

    def __post_init__(self) -> None:
        if self.mode not in ("min", "max"):
            raise ValueError(f"monitor_mode must be 'min' or 'max', got {self.mode!r}")
        if self.patience < 0:
            raise ValueError(f"patience must be >= 0, got {self.patience}")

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
        if self.mode == "min":
            return value < self.best
        return value > self.best

    @property
    def should_stop(self) -> bool:
        """Whether the patience budget is exhausted.

        Returns:
            bool: True once consecutive non-improving epochs reach ``patience``.
        """
        return self.num_bad_epochs >= self.patience
