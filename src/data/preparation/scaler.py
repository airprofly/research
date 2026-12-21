"""Train-only scaler fitting and application helpers."""

from collections.abc import Iterator

import numpy as np
from numpy.typing import NDArray

from src.config.data import NormalizationScope
from src.data.preparation.artifact import ScalerStats

_CHUNK_ELEMENTS = 4_000_000


def _masked_chunks(
    values: NDArray[np.floating],
    train_mask: NDArray[np.bool_],
    block_rows: int,
) -> Iterator[NDArray[np.floating]]:
    """Yield masked training rows in bounded-size blocks.

    Args:
        values (NDArray[np.floating]): Values of shape ``[T, N]``.
        train_mask (NDArray[np.bool_]): Boolean mask of shape ``[T]``.
        block_rows (int): Maximum timesteps materialized per block.

    Yields:
        NDArray[np.floating]: Selected training rows for one block.
    """
    for start in range(0, values.shape[0], block_rows):
        mask = train_mask[start : start + block_rows]
        if np.any(mask):
            yield values[start : start + block_rows][mask]


def fit_scaler(
    values: NDArray[np.floating],
    *,
    train_mask: NDArray[np.bool_],
    enabled: bool,
    scope: NormalizationScope,
) -> ScalerStats:
    """Fit normalization statistics on masked training timesteps.

    Args:
        values (NDArray[np.floating]): Full values with shape ``[T, N]``.
        train_mask (NDArray[np.bool_]): Boolean mask of shape ``[T]`` selecting
            training timestamps.
        enabled (bool): Whether scaling is enabled.
        scope (NormalizationScope): Per-channel or global statistic scope.

    Returns:
        ScalerStats: Fitted statistics.

    Raises:
        ValueError: If shapes do not match or per-channel training data is empty.
    """
    if not enabled:
        return ScalerStats(
            mean=np.zeros((1,), dtype=np.float32),
            std=np.ones((1,), dtype=np.float32),
            scale_enabled=False,
        )
    if values.ndim != 2 or train_mask.shape != (values.shape[0],):
        raise ValueError("fit_scaler requires values [T, N] and train_mask [T]")
    if scope is NormalizationScope.PER_CHANNEL and not np.any(train_mask):
        raise ValueError("Cannot fit per-channel scaler on empty training data")

    # Accumulate count and sum in bounded blocks to avoid copying all training rows
    axis = None if scope is NormalizationScope.GLOBAL else 0
    shape = () if axis is None else (values.shape[1],)
    block_rows = max(1, _CHUNK_ELEMENTS // max(1, values.shape[1]))
    count = np.zeros(shape, dtype=np.int64)
    total = np.zeros(shape, dtype=np.float64)
    for chunk in _masked_chunks(values, train_mask, block_rows):
        finite = np.isfinite(chunk)
        count += np.sum(finite, axis=axis, dtype=np.int64)
        total += np.sum(np.where(finite, chunk, 0.0), axis=axis, dtype=np.float64)
    safe_count = np.where(count > 0, count, 1)
    mean = total / safe_count
    square_total = np.zeros(shape, dtype=np.float64)
    for chunk in _masked_chunks(values, train_mask, block_rows):
        finite = np.isfinite(chunk)
        centered = np.where(finite, chunk - mean, 0.0)
        square_total += np.sum(centered * centered, axis=axis, dtype=np.float64)
    std = np.sqrt(square_total / safe_count)
    mean = np.where(count > 0, mean, 0.0)
    std = np.where((count > 0) & (std != 0.0), std, 1.0)
    if axis is None:
        return ScalerStats(
            mean=np.array([float(mean)], dtype=np.float32),
            std=np.array([float(std)], dtype=np.float32),
            scale_enabled=True,
        )
    return ScalerStats(
        mean=np.asarray(mean, dtype=np.float32),
        std=np.asarray(std, dtype=np.float32),
        scale_enabled=True,
    )


def apply_scaler(values: NDArray[np.floating], stats: ScalerStats) -> NDArray[np.float32]:
    """Apply normalization statistics in place on a copy and zero non-finite values.

    Args:
        values (NDArray[np.floating]): Raw values with channels last.
        stats (ScalerStats): Fitted normalization statistics.

    Returns:
        NDArray[np.float32]: Normalized values.
    """
    normalized = np.array(values, dtype=np.float32, copy=True)
    if stats.scale_enabled:
        normalized -= stats.mean
        normalized /= stats.std
    np.nan_to_num(normalized, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return np.ascontiguousarray(normalized, dtype=np.float32)


def inverse_scaler(values: NDArray[np.floating], stats: ScalerStats) -> NDArray[np.floating]:
    """Invert normalization statistics.

    Args:
        values (NDArray[np.floating]): Normalized values with channels last.
        stats (ScalerStats): Fitted normalization statistics.

    Returns:
        NDArray[np.floating]: Values in original scale.
    """
    if not stats.scale_enabled:
        return values
    return values * stats.std + stats.mean
