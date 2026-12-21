"""Prepared time-series cache artifacts and metadata."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.data.preparation.splits import SplitPositions
from src.data.sources.base import SourceManifest
from src.data.specs import TimeSeriesSpec


@dataclass(frozen=True)
class ScalerStats:
    """Normalization statistics fitted on the training split.

    Attributes:
        mean (NDArray[np.float32]): Mean for each channel or a single global value.
        std (NDArray[np.float32]): Std for each channel or a single global value.
        scale_enabled (bool): Whether normalization was applied.
    """

    mean: NDArray[np.float32]
    std: NDArray[np.float32]
    scale_enabled: bool = True


@dataclass(frozen=True)
class PreparedManifest:
    """Version and provenance metadata for a prepared cache.

    Attributes:
        schema_version (int): Cache schema version.
        source_manifest (SourceManifest): Source provenance.
        config_digest (str): Digest of preprocessing and reader configuration.
    """

    schema_version: int
    source_manifest: SourceManifest
    config_digest: str


@dataclass(frozen=True)
class PreparedTimeSeries:
    """Normalized, split-resolved time-series artifact consumed by datasets.

    Attributes:
        values (NDArray[np.float32]): Normalized values, shape ``[T, N]``.
        time_features (NDArray[np.float32]): Time features, shape ``[T, F]``.
        split_positions (SplitPositions): Valid decision positions per split.
        spec (TimeSeriesSpec): Model-facing shape contract.
        stats (ScalerStats): Normalization statistics.
        manifest (PreparedManifest): Cache provenance metadata.
    """

    values: NDArray[np.float32]
    time_features: NDArray[np.float32]
    split_positions: SplitPositions
    spec: TimeSeriesSpec
    stats: ScalerStats
    manifest: PreparedManifest
