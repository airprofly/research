"""PatchTST model implementation."""

import torch
from torch import nn

from configs.config import PatchTSTConfig
from src.core.registry import register_model
from src.datasets.base import DataMeta
from src.models.base import BaseModel
from src.models.layers import (
    FlattenHead,
    Patchify,
    PositionalEncoding,
    RevIN,
    build_transformer_encoder,
)


@register_model("patchtst")
class PatchTST(BaseModel):
    """Patch Time Series Transformer with channel independence and optional RevIN."""

    def __init__(self, model_cfg: PatchTSTConfig, meta: DataMeta) -> None:
        """Build the PatchTST network from model config and data meta.

        Args:
            model_cfg (PatchTSTConfig): PatchTST model configuration.
            meta (DataMeta): Dataset metadata with channel count and window lengths.

        Raises:
            ValueError: If ``channel_independent`` is disabled (unsupported).
        """
        super().__init__()
        if not model_cfg.channel_independent:
            raise ValueError(
                "PatchTST currently supports channel_independent=true only"
            )
        self.model_cfg = model_cfg
        self.n_vars = meta.n_vars
        self.seq_len = meta.seq_len
        self.pred_len = meta.pred_len
        self.patchify = Patchify(
            patch_len=model_cfg.patch_len, stride=model_cfg.patch_stride
        )
        num_patches = self.patchify.num_patches(self.seq_len)
        self.patch_embedding = nn.Linear(model_cfg.patch_len, model_cfg.hidden_dim)
        self.positional_encoding = PositionalEncoding(model_cfg.hidden_dim)
        self.embedding_dropout = nn.Dropout(model_cfg.dropout)
        self.encoder = build_transformer_encoder(
            d_model=model_cfg.hidden_dim,
            n_heads=model_cfg.num_heads,
            d_ff=model_cfg.ff_hidden_dim,
            n_layers=model_cfg.num_layers,
            dropout=model_cfg.dropout,
        )
        self.head = FlattenHead(
            num_patches=num_patches,
            d_model=model_cfg.hidden_dim,
            pred_len=self.pred_len,
            dropout=model_cfg.head_dropout,
        )
        self.revin: RevIN | None = (
            RevIN(meta.n_vars, affine=model_cfg.revin_affine)
            if model_cfg.use_revin
            else None
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Forecast future values from a batch containing ``x``.

        Args:
            batch (dict[str, torch.Tensor]): Batch dict with ``x`` of shape
                ``[Batch, SeqLen, Channels]``.

        Returns:
            dict[str, torch.Tensor]: ``{"pred": Tensor[Batch, PredLen, Channels]}``.

        Raises:
            KeyError: If ``x`` is missing from the batch.
            ValueError: If sequence length or channel count does not match meta.
        """
        if "x" not in batch:
            raise KeyError("PatchTST expects key 'x' in batch")
        x = batch["x"]  # [Batch, SeqLen, Channels]
        batch_size, seq_len, n_vars = x.shape
        if seq_len != self.seq_len:
            raise ValueError(
                f"Expected seq_len={self.seq_len}, got {seq_len} from input batch"
            )
        if n_vars != self.n_vars:
            raise ValueError(
                f"Expected n_vars={self.n_vars}, got {n_vars} from input batch"
            )
        stats: tuple[torch.Tensor, torch.Tensor] | None = None
        if self.revin is not None:
            x, stats = self.revin.norm(x)
        flattened = x.permute(0, 2, 1).reshape(
            batch_size * n_vars, seq_len
        )  # [Batch, SeqLen, Channels] -> [Batch * Channels, SeqLen]
        patches = self.patchify(flattened)  # [Batch * Channels, NumPatches, PatchLen]
        tokens = self.patch_embedding(
            patches
        )  # [Batch * Channels, NumPatches, HiddenDim]
        tokens = self.positional_encoding(tokens)
        tokens = self.embedding_dropout(tokens)
        encoded = self.encoder(tokens)  # [Batch * Channels, NumPatches, HiddenDim]
        encoded = encoded.reshape(
            batch_size, n_vars, encoded.size(1), encoded.size(2)
        ).permute(
            0, 1, 3, 2
        )  # [Batch * Channels, NumPatches, HiddenDim] -> [Batch, Channels, HiddenDim, NumPatches]
        pred = self.head(encoded)  # [Batch, Channels, PredLen]
        pred = pred.permute(0, 2, 1)  # [Batch, PredLen, Channels]
        if self.revin is not None and stats is not None:
            pred = self.revin.denorm(pred, stats)
        return {"pred": pred}
