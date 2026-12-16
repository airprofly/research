"""Reversible Instance Normalization (RevIN)."""

import torch
from torch import nn


class RevIN(nn.Module):
    """Normalize each instance per channel and restore the statistics later."""

    def __init__(self, n_vars: int, eps: float = 1e-5, affine: bool = True) -> None:
        """Initialize RevIN.

        Args:
            n_vars (int): Number of channels.
            eps (float): Numerical stability epsilon.
            affine (bool): Whether to learn per-channel scale and shift.
        """
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(n_vars))
            self.bias = nn.Parameter(torch.zeros(n_vars))

    def norm(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Normalize a tensor per instance and channel.

        Args:
            x (torch.Tensor): Input tensor of shape ``[Batch, Length, Channels]``.

        Returns:
            tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]: Normalized
            tensor and the ``(mean, stdev)`` statistics for denormalization.
        """
        mean = x.mean(dim=1, keepdim=True)  # [Batch, 1, Channels]
        stdev = torch.sqrt(
            x.var(dim=1, keepdim=True, unbiased=False) + self.eps
        )  # [Batch, 1, Channels]
        x_norm = (x - mean) / stdev  # [Batch, Length, Channels]
        if self.affine:
            x_norm = x_norm * self.weight + self.bias
        return x_norm, (mean, stdev)

    def denorm(
        self, y: torch.Tensor, stats: tuple[torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        """Invert ``norm`` on predictions.

        Args:
            y (torch.Tensor): Predictions of shape ``[Batch, PredLen, Channels]``.
            stats (tuple[torch.Tensor, torch.Tensor]): ``(mean, stdev)`` from ``norm``.

        Returns:
            torch.Tensor: Denormalized predictions, shape ``[Batch, PredLen, Channels]``.
        """
        mean, stdev = stats
        if self.affine:
            y = (y - self.bias) / (self.weight + self.eps)
        return y * stdev + mean  # [Batch, PredLen, Channels]
