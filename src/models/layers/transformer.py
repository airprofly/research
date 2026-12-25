"""Transformer encoder layers and positional encoding."""

from enum import StrEnum

import torch
import torch.nn.functional as F
from torch import nn


class NormType(StrEnum):
    """Normalization layer type.

    Values:
        - ``BATCH_NORM`` (``BatchNorm``): batch normalization over sequence positions;
        - ``LAYER_NORM`` (``LayerNorm``): layer normalization over embedding dim.
    """

    BATCH_NORM = "BatchNorm"
    LAYER_NORM = "LayerNorm"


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
    """Learnable positional encoding table shared across batch and channels."""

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
        """Add position-dependent encoding to input embeddings.

        The shared table ``[max_len, EmbeddingDim]`` is sliced to ``SeqLen`` and
        added elementwise; it depends only on token position.

        Args:
            x (torch.Tensor): Input embeddings of shape ``[Batch, SeqLen, EmbeddingDim]``.

        Returns:
            torch.Tensor: Embeddings with positional encoding added, same shape.
        """
        seq_len = x.size(1)
        return x + self.weight[:seq_len, :]  # [Batch, SeqLen, EmbeddingDim]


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
            q (torch.Tensor): Queries of shape ``[Batch, Heads, SeqLen, HeadDim]``.
            k (torch.Tensor): Keys of shape ``[Batch, Heads, HeadDim, SeqLen]``.
            v (torch.Tensor): Values of shape ``[Batch, Heads, SeqLen, HeadDim]``.
            prev (torch.Tensor | None): Previous layer's pre-softmax scores of shape
                ``[Batch, Heads, SeqLen, SeqLen]``, or None.

        Returns:
            tuple[torch.Tensor, torch.Tensor | None]: Attention output of shape
            ``[Batch, Heads, SeqLen, HeadDim]`` and pre-softmax scores of shape
            ``[Batch, Heads, SeqLen, SeqLen]`` (None when ``res_attention`` is False).
        """
        scores = (
            torch.matmul(q, k) * self.scale
        )  # [Batch, Heads, SeqLen, HeadDim] * [Batch, Heads, HeadDim, SeqLen] -> [Batch, Heads, SeqLen, SeqLen]
        if prev is not None:
            scores = scores + prev
        weights = F.softmax(scores, dim=-1)
        weights = self.attn_dropout(weights)
        output = torch.matmul(
            weights, v
        )  # [Batch, Heads, SeqLen, SeqLen] * [Batch, Heads, SeqLen, HeadDim] -> [Batch, Heads, SeqLen, HeadDim]
        if self.res_attention:
            return output, scores
        return output, None


class _MultiheadAttention(nn.Module):
    """Multi-head attention with optional SDPA and residual attention support."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        attn_dropout: float = 0.0,
        proj_dropout: float = 0.0,
        res_attention: bool = False,
        use_sdpa: bool = False,
    ) -> None:
        """Initialize multi-head attention.

        Args:
            d_model (int): Hidden dimension.
            num_heads (int): Number of attention heads.
            attn_dropout (float): Dropout on attention weights.
            proj_dropout (float): Dropout on output projection.
            res_attention (bool): Whether to enable residual attention scores.
            use_sdpa (bool): Whether to use ``scaled_dot_product_attention``;
                requires ``res_attention=False``.

        Raises:
            ValueError: If ``d_model`` is not divisible by ``num_heads``, or if
                ``use_sdpa`` and ``res_attention`` are both enabled.
        """
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        if use_sdpa and res_attention:
            raise ValueError("use_sdpa requires res_attention=False")
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.res_attention = res_attention
        self.use_sdpa = use_sdpa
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
            query (torch.Tensor): Input of shape ``[Batch, SeqLen, EmbeddingDim]``.
            prev (torch.Tensor | None): Previous layer's pre-softmax scores of shape
                ``[Batch, Heads, SeqLen, SeqLen]``, or None.

        Returns:
            tuple[torch.Tensor, torch.Tensor | None]: Output of shape
            ``[Batch, SeqLen, EmbeddingDim]`` and pre-softmax scores of shape
            ``[Batch, Heads, SeqLen, SeqLen]`` (None when ``res_attention`` is False).
        """
        batch_size = query.size(0)
        q = (
            self.query(query).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        )  # [Batch, SeqLen, EmbeddingDim] -> [Batch, SeqLen, Heads, HeadDim] -> [Batch, Heads, SeqLen, HeadDim]
        k = (
            self.key(query).view(batch_size, -1, self.num_heads, self.head_dim).permute(0, 2, 3, 1)
        )  # [Batch, SeqLen, EmbeddingDim] -> [Batch, SeqLen, Heads, HeadDim] -> [Batch, Heads, HeadDim, SeqLen]
        v = (
            self.value(query).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        )  # [Batch, SeqLen, EmbeddingDim] -> [Batch, SeqLen, Heads, HeadDim] -> [Batch, Heads, SeqLen, HeadDim]
        if self.use_sdpa:
            dropout_p = self.attention.attn_dropout.p if self.training else 0.0
            output = F.scaled_dot_product_attention(
                q,
                k.transpose(-2, -1),
                v,
                dropout_p=dropout_p,
                is_causal=False,
            )
            scores = None
        else:
            output, scores = self.attention(q, k, v, prev=prev)
        output = (
            output.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.head_dim)
        )  # [Batch, Heads, SeqLen, HeadDim] -> [Batch, SeqLen, Heads, HeadDim] -> [Batch, SeqLen, EmbeddingDim]
        output = self.to_out(output)
        return output, scores


class TransformerEncoderLayer(nn.Module):
    """Transformer encoder layer with pre/post normalization and residual attention."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int = 256,
        dropout: float = 0.0,
        activation: nn.Module | None = None,
        res_attention: bool = False,
        pre_norm: bool = False,
        norm: NormType = NormType.LAYER_NORM,
        use_sdpa: bool = False,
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
            norm (NormType): Normalization type, ``NormType.BATCH_NORM`` or ``NormType.LAYER_NORM``.
            use_sdpa (bool): Whether to use ``scaled_dot_product_attention`` in self-attention.
        """
        super().__init__()
        self.pre_norm = pre_norm
        self.self_attn = _MultiheadAttention(
            d_model,
            num_heads,
            attn_dropout=0.0,
            proj_dropout=dropout,
            res_attention=res_attention,
            use_sdpa=use_sdpa,
        )
        self.dropout_attn = nn.Dropout(dropout)
        self.dropout_ffn = nn.Dropout(dropout)
        act = activation if activation is not None else nn.GELU()
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            act,
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.norm_attn = self._build_norm(norm, d_model)
        self.norm_ffn = self._build_norm(norm, d_model)

    @staticmethod
    def _build_norm(norm: NormType, d_model: int) -> nn.Module:
        """Build the configured normalization layer.

        Args:
            norm (NormType): Normalization type, ``NormType.BATCH_NORM`` or ``NormType.LAYER_NORM``.
            d_model (int): Hidden dimension.

        Returns:
            nn.Module: Normalization module.

        Raises:
            ValueError: If ``norm`` is not ``NormType.BATCH_NORM`` or
                ``NormType.LAYER_NORM``.
        """
        if norm == NormType.BATCH_NORM:
            # [Batch, SeqLen, EmbeddingDim] -> [Batch, EmbeddingDim, SeqLen] -> [Batch, SeqLen, EmbeddingDim]
            return nn.Sequential(
                Transpose(1, 2),
                nn.BatchNorm1d(d_model),
                Transpose(1, 2),
            )
        if norm == NormType.LAYER_NORM:
            return nn.LayerNorm(d_model)
        raise ValueError(
            f"Unknown norm {norm!r}; available: NormType.BATCH_NORM, " + "NormType.LAYER_NORM"
        )

    def forward(
        self, src: torch.Tensor, prev: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run one encoder layer.

        Args:
            src (torch.Tensor): Input of shape ``[Batch, SeqLen, EmbeddingDim]``.
            prev (torch.Tensor | None): Previous layer's pre-softmax scores of shape
                ``[Batch, Heads, SeqLen, SeqLen]``, or None.

        Returns:
            tuple[torch.Tensor, torch.Tensor | None]: Output of shape
            ``[Batch, SeqLen, EmbeddingDim]`` and pre-softmax scores of shape
            ``[Batch, Heads, SeqLen, SeqLen]`` (None when ``res_attention`` is False).
        """
        if self.pre_norm:
            src = self.norm_attn(src)
        attn_output, scores = self.self_attn(src, prev=prev)
        src = src + self.dropout_attn(attn_output)
        if not self.pre_norm:
            src = self.norm_attn(src)
        if self.pre_norm:
            src = self.norm_ffn(src)
        ffn_output = self.ff(
            src
        )  # [Batch, SeqLen, EmbeddingDim] -> [Batch, SeqLen, d_ff] -> [Batch, SeqLen, EmbeddingDim]
        src = src + self.dropout_ffn(ffn_output)
        if not self.pre_norm:
            src = self.norm_ffn(src)
        return src, scores


class TransformerEncoder(nn.Module):
    """Stack of transformer encoder layers with optional residual attention."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        num_layers: int,
        dropout: float,
        res_attention: bool = False,
        pre_norm: bool = False,
        norm: NormType = NormType.LAYER_NORM,
        use_sdpa: bool = False,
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
            norm (NormType): Normalization type, ``NormType.BATCH_NORM`` or ``NormType.LAYER_NORM``.
            use_sdpa (bool): Whether to use ``scaled_dot_product_attention`` in
                self-attention; requires ``res_attention=False``.

        Raises:
            ValueError: If ``use_sdpa`` and ``res_attention`` are both enabled.
        """
        super().__init__()
        if use_sdpa and res_attention:
            raise ValueError("use_sdpa requires res_attention=False")
        self.layers = nn.ModuleList(
            [
                TransformerEncoderLayer(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                    res_attention=res_attention,
                    pre_norm=pre_norm,
                    norm=norm,
                    use_sdpa=use_sdpa,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        """Run all encoder layers, passing pre-softmax scores to the next layer.

        Args:
            src (torch.Tensor): Input embeddings of shape ``[Batch, SeqLen, EmbeddingDim]``.

        Returns:
            torch.Tensor: Encoded embeddings of shape ``[Batch, SeqLen, EmbeddingDim]``.
        """
        output = src
        scores: torch.Tensor | None = None
        for layer in self.layers:
            output, scores = layer(output, prev=scores)
        return output
