"""Split specifications and resolution into valid decision-window positions."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray


@dataclass(frozen=True, kw_only=True)
class RatioSplitSpec:
    """Split a series by training and validation ratios.

    Attributes:
        train_ratio (float): Fraction of timeline used for training.
        val_ratio (float): Fraction of timeline used for validation.
    """

    train_ratio: float = 0.7
    val_ratio: float = 0.1

    def __post_init__(self) -> None:
        if not 0 < self.train_ratio < 1:
            raise ValueError(f"train_ratio must be in (0, 1), got {self.train_ratio}")
        if not 0 <= self.val_ratio < 1:
            raise ValueError(f"val_ratio must be in [0, 1), got {self.val_ratio}")
        if self.train_ratio + self.val_ratio >= 1:
            raise ValueError(
                "train_ratio + val_ratio must be less than 1, got "
                + f"{self.train_ratio + self.val_ratio}"
            )


@dataclass(frozen=True, kw_only=True)
class FixedSplitSpec:
    """Split a series at fixed timestep borders.

    Attributes:
        train_end (int): Exclusive end index for training.
        val_end (int): Exclusive end index for validation.
        test_end (int): Exclusive end index for test.
    """

    train_end: int
    val_end: int
    test_end: int

    def __post_init__(self) -> None:
        if not 0 < self.train_end < self.val_end < self.test_end:
            raise ValueError(
                "FixedSplitSpec requires 0 < train_end < val_end < test_end, got "
                + f"{self.train_end}, {self.val_end}, {self.test_end}"
            )


@dataclass(frozen=True, kw_only=True)
class ExplicitSplitSpec:
    """Resolve split labels from an explicit timestamp/split file.

    Attributes:
        split_file (str): Path to split file relative to raw root.
        timestamp_column (str): Timestamp column name, default ``timestamp``.
        split_column (str): Split label column name, default ``split``.
    """

    split_file: str
    timestamp_column: str = "timestamp"
    split_column: str = "split"

    def __post_init__(self) -> None:
        if not self.split_file:
            raise ValueError("ExplicitSplitSpec requires split_file")


SplitSpec = RatioSplitSpec | FixedSplitSpec | ExplicitSplitSpec


@dataclass(frozen=True)
class SplitPositions:
    """Valid decision-window positions for train/validation/test splits.

    Attributes:
        train (NDArray[np.int64]): Training decision positions.
        valid (NDArray[np.int64]): Validation decision positions.
        test (NDArray[np.int64]): Test decision positions.
    """

    train: NDArray[np.int64]
    valid: NDArray[np.int64]
    test: NDArray[np.int64]


SPLIT_ALIASES = {
    "training": "train",
    "train": "train",
    "validation": "valid",
    "val": "valid",
    "valid": "valid",
    "dev": "valid",
    "testing": "test",
    "test": "test",
}


def _range_positions(start: int, end: int, stride: int) -> NDArray[np.int64]:
    """Return decision positions from ``start`` to ``end`` inclusive.

    Args:
        start (int): Minimum decision position.
        end (int): Maximum decision position.
        stride (int): Step between positions.

    Returns:
        NDArray[np.int64]: Decision positions, empty when ``end < start``.
    """
    if end < start:
        return np.empty((0,), dtype=np.int64)
    return np.arange(start, end + 1, stride, dtype=np.int64)


def _contiguous_splits(
    train_end: int,
    val_end: int,
    test_end: int,
    *,
    seq_len: int,
    pred_len: int,
    stride: int,
) -> SplitPositions:
    """Convert split borders into per-split decision positions.

    Args:
        train_end (int): Exclusive training end index.
        val_end (int): Exclusive validation end index.
        test_end (int): Exclusive test end index.
        seq_len (int): Lookback window length.
        pred_len (int): Forecast horizon length.
        stride (int): Step between positions.

    Returns:
        SplitPositions: Valid positions per split.
    """
    min_pos = seq_len - 1
    train = _range_positions(min_pos, train_end - pred_len - 1, stride)
    val = _range_positions(
        max(min_pos, train_end - 1),
        val_end - pred_len - 1,
        stride,
    )
    test = _range_positions(
        max(min_pos, val_end - 1),
        test_end - pred_len - 1,
        stride,
    )
    return SplitPositions(train=train, valid=val, test=test)


def _explicit_split_positions(
    split: ExplicitSplitSpec,
    timestamps: NDArray[np.datetime64],
    raw_root: Path,
    *,
    seq_len: int,
    pred_len: int,
    stride: int,
) -> SplitPositions:
    """Resolve positions from an explicit timestamp/split file.

    Args:
        split (ExplicitSplitSpec): Explicit split configuration.
        timestamps (NDArray[np.datetime64]): Sorted dataset timestamps.
        raw_root (Path): Base directory for resolving the split file.
        seq_len (int): Lookback window length.
        pred_len (int): Forecast horizon length.
        stride (int): Step between kept positions within each split.

    Returns:
        SplitPositions: Valid positions per split.
    """
    split_path = raw_root.joinpath(split.split_file)
    if not split_path.exists():
        raise FileNotFoundError(f"Explicit split file not found: {split_path}")
    frame = pd.read_csv(split_path)
    missing = [
        column
        for column in (split.timestamp_column, split.split_column)
        if column not in frame.columns
    ]
    if missing:
        raise ValueError(f"Split file {split_path} missing columns: {missing}")
    # Map explicit split-file timestamps to dataset indices
    split_times = pd.to_datetime(frame[split.timestamp_column])
    positions = pd.DatetimeIndex(timestamps).get_indexer(split_times)
    n_times = len(timestamps)
    result: dict[str, list[int]] = {"train": [], "valid": [], "test": []}
    # Keep known labels that have a full lookback and forecast horizon in bounds
    for raw_label, raw_pos in zip(frame[split.split_column], positions, strict=False):
        label = SPLIT_ALIASES.get(str(raw_label).strip().lower())
        if label is None:
            continue
        pos = int(raw_pos)
        if pos < 0:
            continue
        if pos - seq_len + 1 < 0:
            continue
        if pos + pred_len >= n_times:
            continue
        result[label].append(pos)
    resolved = {
        name: np.unique(np.asarray(positions, dtype=np.int64))[::stride]
        for name, positions in result.items()
    }
    return SplitPositions(
        train=resolved["train"],
        valid=resolved["valid"],
        test=resolved["test"],
    )


def resolve_split_positions(
    split: SplitSpec,
    timestamps: NDArray[np.datetime64],
    raw_root: Path,
    *,
    seq_len: int,
    pred_len: int,
    stride: int = 1,
) -> SplitPositions:
    """Resolve a split spec into valid decision positions per split.

    Args:
        split (SplitSpec): Split configuration.
        timestamps (NDArray[np.datetime64]): Sorted unique timestamps.
        raw_root (Path): Base directory for explicit split files.
        seq_len (int): Lookback window length.
        pred_len (int): Forecast horizon length.
        stride (int): Step between kept positions within each split.

    Returns:
        SplitPositions: Positions for train/valid/test.

    Raises:
        ValueError: If a fixed split has invalid borders or split kind is unknown.
    """
    n_times = len(timestamps)
    # Convert each split specification into valid decision-window positions
    if isinstance(split, RatioSplitSpec):
        train_end = int(n_times * split.train_ratio)
        val_end = int(n_times * (split.train_ratio + split.val_ratio))
        return _contiguous_splits(
            train_end,
            val_end,
            n_times,
            seq_len=seq_len,
            pred_len=pred_len,
            stride=stride,
        )
    if isinstance(split, FixedSplitSpec):
        train_end = min(split.train_end, n_times)
        val_end = min(split.val_end, n_times)
        test_end = min(split.test_end, n_times)
        if not 0 < train_end < val_end < test_end:
            raise ValueError(
                "Fixed split borders become invalid for series length "
                + f"{n_times}: {train_end}, {val_end}, {test_end}"
            )
        return _contiguous_splits(
            train_end,
            val_end,
            test_end,
            seq_len=seq_len,
            pred_len=pred_len,
            stride=stride,
        )
    if isinstance(split, ExplicitSplitSpec):
        return _explicit_split_positions(
            split,
            timestamps,
            raw_root,
            seq_len=seq_len,
            pred_len=pred_len,
            stride=stride,
        )
    raise ValueError(f"Unknown split specification type: {type(split).__name__}")
