"""Data-layer specifications shared by datasets, preprocessors, and models."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from src.config.data import ModalityKind, WindowConfig

TIME_SERIES_MODALITY = ModalityKind.TIME_SERIES
TIME_SERIES_INPUT_X = "x"
TIME_SERIES_TARGET_Y = "y"
TIME_SERIES_HISTORY_TIME_FEATURES = "history_time_features"
TIME_SERIES_FUTURE_TIME_FEATURES = "future_time_features"


class TimeFeatureFreq(StrEnum):
    """Dataset-fixed time-feature frequency.

    Values:
        - ``HOURLY`` (``hourly``): hourly timestamps;
        - ``MINUTE`` (``minute``): minute-level/sub-hourly timestamps.
    """

    HOURLY = "hourly"
    MINUTE = "minute"


class ChannelMode(StrEnum):
    """Dataset-fixed channel exposure mode.

    Values:
        - ``ALL`` (``all``): one window sample spans all channels;
        - ``SINGLE`` (``single``): each channel forms its own single-channel window sample.
    """

    ALL = "all"
    SINGLE = "single"


@dataclass(frozen=True, kw_only=True)
class ModalitySpec:
    """Base descriptor for one modality's model-facing shape contract.

    Attributes:
        kind (ModalityKind): Modality family.
    """

    kind: ModalityKind


@dataclass(frozen=True, kw_only=True)
class TimeSeriesSpec(ModalitySpec):
    """Immutable shape contract for a time-series modality.

    Attributes:
        kind (ModalityKind): Modality family, fixed to ``time_series``.
        n_vars (int): Number of channels exposed to the model.
        seq_len (int): Lookback window length.
        pred_len (int): Forecast horizon.
        freq (TimeFeatureFreq): Time-feature frequency.
        n_history_time_features (int): Historical time-feature dimension.
        n_future_time_features (int): Future time-feature dimension.
    """

    kind: ModalityKind = ModalityKind.TIME_SERIES
    n_vars: int
    seq_len: int
    pred_len: int
    freq: TimeFeatureFreq
    n_history_time_features: int
    n_future_time_features: int


@dataclass(frozen=True)
class DataSpec:
    """Collection of modality descriptors describing a dataset.

    Attributes:
        modalities (Mapping[ModalityKind, ModalitySpec]): Modality kind to shape spec.
        target_modalities (tuple[ModalityKind, ...]): Modality kinds that carry targets.
    """

    modalities: Mapping[ModalityKind, ModalitySpec]
    target_modalities: tuple[ModalityKind, ...]

    def __post_init__(self) -> None:
        if not self.modalities:
            raise ValueError("DataSpec requires at least one modality")
        missing = [name for name in self.target_modalities if name not in self.modalities]
        if missing:
            raise ValueError(f"Target modalities not present in modalities: {missing}")


@dataclass(frozen=True, kw_only=True)
class WindowSpec:
    """Resolved window settings combining experiment and dataset-fixed values.

    Attributes:
        seq_len (int): Lookback window length.
        pred_len (int): Forecast horizon.
        freq (TimeFeatureFreq): Dataset-fixed time-feature frequency.
        channel_mode (ChannelMode): Dataset-fixed channel exposure mode.
        stride (int): Step between consecutive positions.
        max_train_samples (int): Training sampling limit.
        max_samples (int): Validation fixed-subset limit.
    """

    seq_len: int
    pred_len: int
    freq: TimeFeatureFreq
    channel_mode: ChannelMode = ChannelMode.ALL
    stride: int = 1
    max_train_samples: int = 0
    max_samples: int = 0

    @classmethod
    def from_config(
        cls,
        window: WindowConfig,
        *,
        freq: TimeFeatureFreq,
        channel_mode: ChannelMode,
    ) -> "WindowSpec":
        """Resolve experiment window settings with dataset-fixed fields.

        Args:
            window (WindowConfig): Experiment-side window config.
            freq (TimeFeatureFreq): Dataset-fixed time-feature frequency.
            channel_mode (ChannelMode): Dataset-fixed channel mode.

        Returns:
            WindowSpec: Resolved window specification.
        """
        return cls(
            seq_len=window.seq_len,
            pred_len=window.pred_len,
            freq=freq,
            channel_mode=channel_mode,
            stride=window.stride,
            max_train_samples=window.max_train_samples,
            max_samples=window.max_samples,
        )
