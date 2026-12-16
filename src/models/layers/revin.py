"""Reversible Instance Normalization (RevIN) matching official PatchTST."""

import torch
from torch import nn


class RevIN(nn.Module):
    """Normalize each instance per channel and restore the statistics later."""

    def __init__(
        self, num_features: int, eps: float = 1e-5, affine: bool = False
    ) -> None:
        """Initialize RevIN.

        Args:
            num_features (int): Number of channels.
            eps (float): Numerical stability epsilon.
            affine (bool): Whether to learn per-channel scale and shift (default False).
        """
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))

    def norm(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Normalize a tensor per instance and channel.

        Args:
            x (torch.Tensor): Input tensor of shape ``[Batch, Length, Channels]``.

        Returns:
            tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]: Normalized
            tensor and detached ``(mean, stdev)`` statistics.
        """
        mean = x.mean(dim=1, keepdim=True)  # [Batch, 1, Channels]
        stdev = torch.sqrt(
            x.var(dim=1, keepdim=True, unbiased=False) + self.eps
        )  # [Batch, 1, Channels]
        mean = mean.detach()
        stdev = stdev.detach()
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
            torch.Tensor: Denormalized predictions, same shape.
        """
        mean, stdev = stats
        if self.affine:
            y = (y - self.bias) / (self.weight + self.eps * self.eps)
        return y * stdev + mean  # [Batch, PredLen, Channels]
