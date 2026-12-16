"""Prediction heads shared by forecasting models."""

import torch
from torch import nn


class FlattenHead(nn.Module):
    """Flatten patch tokens and linearly project them to the forecast horizon."""

    def __init__(
        self,
        num_patches: int,
        d_model: int,
        pred_len: int,
        dropout: float = 0.0,
    ) -> None:
        """Initialize the flatten prediction head.

        Args:
            num_patches (int): Number of patch tokens.
            d_model (int): Token embedding dimension.
            pred_len (int): Forecast horizon.
            dropout (float): Output dropout probability.
        """
        super().__init__()
        self.head = nn.Sequential(
            nn.Flatten(start_dim=-2),
            nn.Linear(num_patches * d_model, pred_len),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project patch tokens to the forecast horizon.

        Args:
            x (torch.Tensor): Tokens of shape ``[Batch, NumPatches, DModel]``.

        Returns:
            torch.Tensor: Forecasts of shape ``[Batch, PredLen]``.
        """
        return self.head(x)  # [Batch, NumPatches, DModel] -> [Batch, PredLen]
