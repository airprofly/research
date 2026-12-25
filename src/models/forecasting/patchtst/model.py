"""PatchTST model implementation."""

import torch
from torch import nn

from src.config.model import PatchTSTConfig
from src.data.samples import MultimodalBatch
from src.data.specs import TIME_SERIES_INPUT_X, TIME_SERIES_MODALITY, DataSpec, TimeSeriesSpec
from src.models.base import BaseModel
from src.models.forecasting.contracts import ForecastOutput
from src.models.layers import (
    FlattenHead,
    NormType,
    Patchify,
    PositionalEncoding,
    RevIN,
    TransformerEncoder,
)
from src.models.registry import MODEL_REGISTRY


@MODEL_REGISTRY.register("patchtst")
class PatchTST(BaseModel):
    """Patch Time Series Transformer with channel independence and optional RevIN."""

    def __init__(self, model_cfg: PatchTSTConfig, spec: DataSpec) -> None:
        """Build the PatchTST network from model config and modality spec.

        Args:
            model_cfg (PatchTSTConfig): PatchTST model configuration.
            spec (DataSpec): Dataset modality descriptors.

        Raises:
            ValueError: If ``time_series`` modality is missing or
                ``channel_independent`` is disabled (unsupported).
        """
        modality_spec = spec.modalities.get(TIME_SERIES_MODALITY)
        if not isinstance(modality_spec, TimeSeriesSpec):
            raise TypeError("PatchTST requires a 'time_series' modality spec")
        if not model_cfg.channel_independent:
            raise ValueError("PatchTST currently supports channel_independent=true only")
        super().__init__()
        self.n_vars = modality_spec.n_vars
        self.seq_len = modality_spec.seq_len
        self.pred_len = modality_spec.pred_len
        self.patchify = Patchify(patch_len=model_cfg.patch_len, stride=model_cfg.patch_stride)
        num_patches = self.patchify.num_patches(self.seq_len)
        self.patch_embedding = nn.Linear(model_cfg.patch_len, model_cfg.hidden_dim)
        self.positional_encoding = PositionalEncoding(model_cfg.hidden_dim)
        self.embedding_dropout = nn.Dropout(model_cfg.encoder_dropout)
        self.encoder = TransformerEncoder(
            d_model=model_cfg.hidden_dim,
            num_heads=model_cfg.num_heads,
            d_ff=model_cfg.ff_hidden_dim,
            num_layers=model_cfg.num_layers,
            dropout=model_cfg.encoder_dropout,
            res_attention=model_cfg.res_attention,
            pre_norm=False,
            norm=NormType.BATCH_NORM,
            use_sdpa=model_cfg.use_sdpa,
        )
        self.head = FlattenHead(
            num_tokens=num_patches,
            d_model=model_cfg.hidden_dim,
            pred_len=self.pred_len,
            dropout=model_cfg.prediction_head_dropout,
        )
        self.revin: RevIN | None = (
            RevIN(self.n_vars, affine=model_cfg.revin_affine) if model_cfg.use_revin else None
        )

    def forward(self, batch: MultimodalBatch) -> ForecastOutput:
        """Forecast future values from a multimodal forecasting batch.

        Args:
            batch (MultimodalBatch): Batch with ``time_series`` inputs ``x`` of
                shape ``[Batch, SeqLen, Channels]``.

        Returns:
            ForecastOutput: Predictions of shape ``[Batch, PredLen, Channels]``.

        Raises:
            ValueError: If the time-series modality is missing or sequence
                length/channel count does not match the model spec.
        """
        # Validate the time-series modality and tensor shape
        modality_inputs = batch.inputs.get(TIME_SERIES_MODALITY)
        if modality_inputs is None or TIME_SERIES_INPUT_X not in modality_inputs:
            raise ValueError(
                "PatchTST requires "
                + f"inputs[{TIME_SERIES_MODALITY.value!r}][{TIME_SERIES_INPUT_X!r}] in the batch"
            )
        x = modality_inputs[TIME_SERIES_INPUT_X]  # [Batch, SeqLen, Channels]
        batch_size, seq_len, n_vars = x.shape
        if seq_len != self.seq_len:
            raise ValueError(f"Expected seq_len={self.seq_len}, got {seq_len} from input batch")
        if n_vars != self.n_vars:
            raise ValueError(f"Expected n_vars={self.n_vars}, got {n_vars} from input batch")
        # Apply reversible instance normalization when enabled
        stats: tuple[torch.Tensor, torch.Tensor] | None = None
        if self.revin is not None:
            x, stats = self.revin.norm(x)
        # Treat channels as independent sequences and encode patches
        flattened = x.permute(0, 2, 1).reshape(
            batch_size * n_vars, seq_len
        )  # [Batch, SeqLen, Channels] -> [Batch, Channels, SeqLen] -> [Batch * Channels, SeqLen]
        patches = self.patchify(
            flattened
        )  # [Batch * Channels, SeqLen] -> [Batch * Channels, NumPatches, PatchLen]
        tokens = self.patch_embedding(
            patches
        )  # [Batch * Channels, NumPatches, PatchLen] -> [Batch * Channels, NumPatches, HiddenDim]
        tokens = self.positional_encoding(tokens)
        tokens = self.embedding_dropout(tokens)
        encoded = self.encoder(tokens)  # [Batch * Channels, NumPatches, HiddenDim]
        # Restore channel layout and project patches to the forecast horizon
        encoded = encoded.reshape(
            batch_size, n_vars, encoded.size(1), encoded.size(2)
        ).permute(
            0, 1, 3, 2
        )  # [Batch * Channels, NumPatches, HiddenDim] -> [Batch, Channels, NumPatches, HiddenDim] -> [Batch, Channels, HiddenDim, NumPatches]
        pred = self.head(
            encoded
        )  # [Batch, Channels, HiddenDim, NumPatches] -> [Batch, Channels, PredLen]
        pred = pred.permute(0, 2, 1)  # [Batch, Channels, PredLen] -> [Batch, PredLen, Channels]
        # Restore original value scale
        if self.revin is not None and stats is not None:
            pred = self.revin.denorm(pred, stats)
        return ForecastOutput(pred=pred)
