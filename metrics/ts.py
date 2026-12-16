"""Time-series forecasting metrics."""

from collections.abc import Callable, Iterable

import numpy as np
from numpy.typing import NDArray

_METRIC_FUNCS: dict[
    str, Callable[[NDArray[np.floating], NDArray[np.floating]], float]
] = {
    "mse": lambda pred, target: float(np.mean((pred - target) ** 2)),
    "mae": lambda pred, target: float(np.mean(np.abs(pred - target))),
}


def mse(pred: NDArray[np.floating], target: NDArray[np.floating]) -> float:
    """Compute mean squared error.

    Args:
        pred (NDArray[np.floating]): Predictions array.
        target (NDArray[np.floating]): Ground-truth array.

    Returns:
        float: Mean squared error.
    """
    return float(np.mean((pred - target) ** 2))


def mae(pred: NDArray[np.floating], target: NDArray[np.floating]) -> float:
    """Compute mean absolute error.

    Args:
        pred (NDArray[np.floating]): Predictions array.
        target (NDArray[np.floating]): Ground-truth array.

    Returns:
        float: Mean absolute error.
    """
    return float(np.mean(np.abs(pred - target)))


def compute_metrics(
    pred: NDArray[np.floating],
    target: NDArray[np.floating],
    names: Iterable[str],
) -> dict[str, float]:
    """Compute the listed metrics on numpy arrays.

    Args:
        pred (NDArray[np.floating]): Predictions array.
        target (NDArray[np.floating]): Ground-truth array with the same shape.
        names (Iterable[str]): Metric names, supported: ``mse``, ``mae``.

    Returns:
        dict[str, float]: Metric name to value.

    Raises:
        ValueError: If an unknown metric name is requested.
    """
    results: dict[str, float] = {}
    for name in names:
        func = _METRIC_FUNCS.get(name)
        if func is None:
            available = ", ".join(sorted(_METRIC_FUNCS))
            raise ValueError(f"Unknown metric {name!r}; available: {available}")
        results[name] = func(pred, target)
    return results
