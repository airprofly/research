"""Metric registry and batch metric computation."""

from collections.abc import Callable, Iterable

import torch

from src.config.common import MetricType

MetricFunc = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]

_METRIC_FUNCS: dict[MetricType, MetricFunc] = {}


def register_metric(name: MetricType) -> Callable[[MetricFunc], MetricFunc]:
    """Create a decorator registering a metric function under ``name``.

    Args:
        name (MetricType): Metric name to register.

    Returns:
        Callable[[MetricFunc], MetricFunc]: Function decorator.
    """

    def decorator(func: MetricFunc) -> MetricFunc:
        if name in _METRIC_FUNCS:
            raise ValueError(f"Duplicate metric registration: {name!r}")
        _METRIC_FUNCS[name] = func
        return func

    return decorator


def compute_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    names: Iterable[MetricType],
) -> dict[str, torch.Tensor]:
    """Compute the listed metrics as scalar tensors on the input device.

    Args:
        pred (torch.Tensor): Predictions tensor.
        target (torch.Tensor): Ground-truth tensor with the same shape.
        names (Iterable[MetricType]): Metric names to compute.

    Returns:
        dict[str, torch.Tensor]: Metric name to scalar metric tensor.

    Raises:
        ValueError: If an unknown metric name is requested.
    """
    results: dict[str, torch.Tensor] = {}
    for metric in names:
        func = _METRIC_FUNCS.get(metric)
        if func is None:
            available = ", ".join(item.value for item in _METRIC_FUNCS)
            raise ValueError(f"Unknown metric {metric!r}; available: {available}")
        results[str(metric)] = func(pred, target)
    return results
