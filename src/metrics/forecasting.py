"""Time-series forecasting metrics operating on torch tensors."""

import torch

from src.config.common import MetricType
from src.metrics.registry import register_metric


@register_metric(MetricType.MSE)
def mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Compute mean squared error without host synchronization.

    Args:
        pred (torch.Tensor): Predictions tensor.
        target (torch.Tensor): Ground-truth tensor.

    Returns:
        torch.Tensor: Scalar mean squared error tensor.
    """
    return torch.mean((pred - target) ** 2)


@register_metric(MetricType.MAE)
def mae(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Compute mean absolute error without host synchronization.

    Args:
        pred (torch.Tensor): Predictions tensor.
        target (torch.Tensor): Ground-truth tensor.

    Returns:
        torch.Tensor: Scalar mean absolute error tensor.
    """
    return torch.mean(torch.abs(pred - target))
