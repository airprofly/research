"""Transformer encoder and positional encoding matching official PatchTST."""

import torch
import torch.nn.functional as F
from torch import nn


class Transpose(nn.Module):
    """Swap two tensor dimensions."""

    def __init__(self, dim1: int, dim2: int) -> None:
        """Initialize transpose module.

        Args:
            dim1 (int): First dimension to swap.
            dim2 (int): Second dimension to swap.
        """
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return ``x`` with ``dim1`` and ``dim2`` swapped.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Transposed tensor.
        """
        return x.transpose(self.dim1, self.dim2)


class PositionalEncoding(nn.Module):
    """Learnable positional encoding initialized with uniform(-0.02, 0.02)."""

    def __init__(self, d_model: int, max_len: int = 5000) -> None:
        """Initialize learnable positional encoding table.

        Args:
            d_model (int): Embedding dimension.
            max_len (int): Maximum supported sequence length.
        """
        super().__init__()
        table = torch.empty(max_len, d_model)
        nn.init.uniform_(table, -0.02, 0.02)
        self.weight = nn.Parameter(table)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to token embeddings.

        Args:
            x (torch.Tensor): Token embeddings of shape ``[Batch, NumTokens, DModel]``.

        Returns:
            torch.Tensor: Embeddings with positional encoding added, same shape.
        """
        tokens = x.size(1)
        return x + self.weight[:tokens, :]  # [Batch, NumTokens, DModel]


class _ScaledDotProductAttention(nn.Module):
    """Scaled dot-product attention with optional residual attention scores."""

    def __init__(
        self, head_dim: int, attn_dropout: float = 0.0, res_attention: bool = False
    ) -> None:
        """Initialize attention module.

        Args:
            head_dim (int): Per-head dimension.
            attn_dropout (float): Dropout on attention weights.
            res_attention (bool): Whether to add previous layers' pre-softmax scores.
        """
        super().__init__()
        self.attn_dropout = nn.Dropout(attn_dropout)
        self.res_attention = res_attention
        self.scale = head_dim**-0.5

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        prev: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute attention output and pre-softmax scores.

        Args:
            q (torch.Tensor): Queries of shape ``[Batch, Heads, NumTokens, HeadDim]``.
            k (torch.Tensor): Keys of shape ``[Batch, Heads, HeadDim, NumTokens]``.
            v (torch.Tensor): Values of shape ``[Batch, Heads, NumTokens, HeadDim]``.
            prev (torch.Tensor | None): Previous layer's scores for residual attention.

        Returns:
            tuple[torch.Tensor, torch.Tensor | None]: Attention output and scores.
        """
        scores = torch.matmul(q, k) * self.scale  # [Batch, Heads, NumTokens, NumTokens]
        if prev is not None:
            scores = scores + prev
        weights = F.softmax(scores, dim=-1)
        weights = self.attn_dropout(weights)
        output = torch.matmul(weights, v)  # [Batch, Heads, NumTokens, HeadDim]
        if self.res_attention:
            return output, scores
        return output, None


class _MultiheadAttention(nn.Module):
    """Multi-head attention with residual attention support."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        attn_dropout: float = 0.0,
        proj_dropout: float = 0.0,
        res_attention: bool = False,
    ) -> None:
        """Initialize multi-head attention.

        Args:
            d_model (int): Hidden dimension.
            num_heads (int): Number of attention heads.
            attn_dropout (float): Dropout on attention weights.
            proj_dropout (float): Dropout on output projection.
            res_attention (bool): Whether to enable residual attention scores.
        """
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
            )
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.res_attention = res_attention
        self.query = nn.Linear(d_model, self.head_dim * num_heads)
        self.key = nn.Linear(d_model, self.head_dim * num_heads)
        self.value = nn.Linear(d_model, self.head_dim * num_heads)
        self.attention = _ScaledDotProductAttention(
            self.head_dim, attn_dropout=attn_dropout, res_attention=res_attention
        )
        self.to_out = nn.Sequential(
            nn.Linear(num_heads * self.head_dim, d_model), nn.Dropout(proj_dropout)
        )

    def forward(
        self, query: torch.Tensor, prev: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Apply self-attention.

        Args:
            query (torch.Tensor): Input of shape ``[Batch, NumTokens, DModel]``.
            prev (torch.Tensor | None): Previous layer's attention scores.

        Returns:
            tuple[torch.Tensor, torch.Tensor | None]: Output and scores.
        """
        batch_size = query.size(0)
        q = (
            self.query(query)
            .view(batch_size, -1, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )  # [Batch, NumTokens, DModel] -> [Batch, Heads, NumTokens, HeadDim]
        k = (
            self.key(query)
            .view(batch_size, -1, self.num_heads, self.head_dim)
            .permute(0, 2, 3, 1)
        )  # [Batch, Heads, HeadDim, NumTokens]
        v = (
            self.value(query)
            .view(batch_size, -1, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )  # [Batch, Heads, NumTokens, HeadDim]
        output, scores = self.attention(q, k, v, prev=prev)
        output = (
            output.transpose(1, 2)
            .contiguous()
            .view(batch_size, -1, self.num_heads * self.head_dim)
        )  # [Batch, NumTokens, Heads * HeadDim]
        output = self.to_out(output)
        return output, scores


class TSTEncoderLayer(nn.Module):
    """Transformer encoder layer with BatchNorm option and residual attention."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int = 256,
        dropout: float = 0.0,
        activation: nn.Module | None = None,
        res_attention: bool = True,
        pre_norm: bool = False,
        norm: str = "BatchNorm",
    ) -> None:
        """Initialize encoder layer.

        Args:
            d_model (int): Hidden dimension.
            num_heads (int): Number of attention heads.
            d_ff (int): Feed-forward hidden dimension.
            dropout (float): Residual and projection dropout.
            activation (nn.Module | None): Activation module for the FFN; GELU if None.
            res_attention (bool): Whether to enable residual attention scores.
            pre_norm (bool): Whether to apply normalization before sublayers.
            norm (str): Normalization type, ``BatchNorm`` or ``LayerNorm``.
        """
        super().__init__()
        self.pre_norm = pre_norm
        self.res_attention = res_attention
        self.self_attn = _MultiheadAttention(
            d_model,
            num_heads,
            attn_dropout=0.0,
            proj_dropout=dropout,
            res_attention=res_attention,
        )
        self.dropout_attn = nn.Dropout(dropout)
        self.dropout_ffn = nn.Dropout(dropout)
        self.activation = activation if activation is not None else nn.GELU()
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            self.activation,
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.norm_attn = self._build_norm(norm, d_model)
        self.norm_ffn = self._build_norm(norm, d_model)

    @staticmethod
    def _build_norm(norm: str, d_model: int) -> nn.Module:
        """Build the configured normalization layer.

        Args:
            norm (str): Normalization type.
            d_model (int): Hidden dimension.

        Returns:
            nn.Module: Normalization module.
        """
        if "batch" in norm.lower():
            return nn.Sequential(
                Transpose(1, 2), nn.BatchNorm1d(d_model), Transpose(1, 2)
            )
        return nn.LayerNorm(d_model)

    def forward(
        self, src: torch.Tensor, prev: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run one encoder layer.

        Args:
            src (torch.Tensor): Input of shape ``[Batch, NumTokens, DModel]``.
            prev (torch.Tensor | None): Previous layer's pre-softmax scores.

        Returns:
            tuple[torch.Tensor, torch.Tensor | None]: Output tensor and scores.
        """
        if self.pre_norm:
            src = self.norm_attn(src)
        attn_output, scores = self.self_attn(src, prev=prev)
        src = src + self.dropout_attn(attn_output)
        if not self.pre_norm:
            src = self.norm_attn(src)
        if self.pre_norm:
            src = self.norm_ffn(src)
        ffn_output = self.ff(src)
        src = src + self.dropout_ffn(ffn_output)
        if not self.pre_norm:
            src = self.norm_ffn(src)
        return src, scores


class TSTEncoder(nn.Module):
    """Stack of PatchTST encoder layers with optional residual attention."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        num_layers: int,
        dropout: float,
        res_attention: bool = True,
        pre_norm: bool = False,
        norm: str = "BatchNorm",
    ) -> None:
        """Initialize encoder stack.

        Args:
            d_model (int): Hidden dimension.
            num_heads (int): Number of attention heads.
            d_ff (int): Feed-forward hidden dimension.
            num_layers (int): Number of encoder layers.
            dropout (float): Dropout probability.
            res_attention (bool): Whether to enable residual attention scores.
            pre_norm (bool): Whether to apply normalization before sublayers.
            norm (str): Normalization type.
        """
        super().__init__()
        self.res_attention = res_attention
        self.layers = nn.ModuleList(
            [
                TSTEncoderLayer(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                    res_attention=res_attention,
                    pre_norm=pre_norm,
                    norm=norm,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        """Run all encoder layers.

        Args:
            src (torch.Tensor): Input tokens of shape ``[Batch, NumTokens, DModel]``.

        Returns:
            torch.Tensor: Encoded tokens, same shape.
        """
        output = src
        scores: torch.Tensor | None = None
        for layer in self.layers:
            output, scores = layer(output, prev=scores)
        return output


def build_transformer_encoder(
    d_model: int,
    n_heads: int,
    d_ff: int,
    n_layers: int,
    dropout: float,
) -> TSTEncoder:
    """Build a PatchTST-compatible encoder with official defaults.

    Args:
        d_model (int): Hidden dimension.
        n_heads (int): Number of attention heads.
        d_ff (int): Feed-forward hidden dimension.
        n_layers (int): Number of encoder layers.
        dropout (float): Dropout probability.

    Returns:
        TSTEncoder: Configured encoder module.
    """
    return TSTEncoder(
        d_model=d_model,
        num_heads=n_heads,
        d_ff=d_ff,
        num_layers=n_layers,
        dropout=dropout,
        res_attention=True,
        pre_norm=False,
        norm="BatchNorm",
    )
