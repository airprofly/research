"""Transformer encoder and sinusoidal positional encoding."""

import math
from typing import cast

import torch
from torch import nn


class PositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding added to token embeddings."""

    def __init__(self, d_model: int, max_len: int = 5000) -> None:
        """Precompute sinusoidal table.

        Args:
            d_model (int): Embedding dimension.
            max_len (int): Maximum supported sequence length.
        """
        super().__init__()
        positional_table = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        positional_table[:, 0::2] = torch.sin(position * div_term)
        positional_table[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer(
            "positional_table", positional_table.unsqueeze(0), persistent=False
        )  # [1, MaxLen, DModel]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to token embeddings.

        Args:
            x (torch.Tensor): Token embeddings of shape ``[Batch, NumTokens, DModel]``.

        Returns:
            torch.Tensor: Embeddings with positional encoding added, same shape.
        """
        positional_table = cast(torch.Tensor, self.positional_table)
        return x + positional_table[:, : x.size(1), :]  # [Batch, NumTokens, DModel]


def build_transformer_encoder(
    d_model: int,
    n_heads: int,
    d_ff: int,
    n_layers: int,
    dropout: float,
) -> nn.TransformerEncoder:
    """Build a batch-first Transformer encoder with GELU activation.

    Args:
        d_model (int): Hidden dimension.
        n_heads (int): Number of attention heads.
        d_ff (int): Feed-forward hidden dimension.
        n_layers (int): Number of encoder layers.
        dropout (float): Dropout probability.

    Returns:
        nn.TransformerEncoder: Configured encoder module.
    """
    layer = nn.TransformerEncoderLayer(
        d_model=d_model,
        nhead=n_heads,
        dim_feedforward=d_ff,
        dropout=dropout,
        activation="gelu",
        batch_first=True,
    )
    return nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
