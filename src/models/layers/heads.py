"""Prediction heads shared by forecasting models."""

import torch
from torch import nn


class FlattenHead(nn.Module):
    """Flatten token embeddings and linearly project them to the forecast horizon."""

    def __init__(
        self,
        num_tokens: int,
        d_model: int,
        pred_len: int,
        dropout: float = 0.0,
    ) -> None:
        """Initialize the flatten prediction head.

        Args:
            num_tokens (int): Number of input tokens.
            d_model (int): Token embedding dimension.
            pred_len (int): Forecast horizon.
            dropout (float): Output dropout probability.
        """
        super().__init__()
        self.head = nn.Sequential(
            nn.Flatten(start_dim=-2),
            nn.Linear(num_tokens * d_model, pred_len),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project flattened token embeddings to the forecast horizon.

        Args:
            x (torch.Tensor): Token embeddings of shape ``[Batch, NumTokens, EmbeddingDim]``.

        Returns:
            torch.Tensor: Forecasts of shape ``[Batch, PredLen]``.
        """
        # [Batch, NumTokens, EmbeddingDim] -> [Batch, NumTokens * EmbeddingDim] -> [Batch, PredLen]
        return self.head(x)
