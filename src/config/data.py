"""Experiment-side data configuration dataclasses and their parser."""

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from dacite import Config as DaciteConfig
from dacite import from_dict


class ModalityKind(StrEnum):
    """Supported modality families.

    Values:
        - ``TIME_SERIES`` (``time_series``): numeric time-series inputs/targets;
        - ``IMAGE`` (``image``): image inputs;
        - ``TEXT`` (``text``): token/text inputs;
        - ``TABULAR`` (``tabular``): tabular feature inputs.
    """

    TIME_SERIES = "time_series"
    IMAGE = "image"
    TEXT = "text"
    TABULAR = "tabular"


class NormalizationScope(StrEnum):
    """Whether scaler statistics are computed per channel or globally.

    Values:
        - ``PER_CHANNEL`` (``per_channel``): one mean/std per channel;
        - ``GLOBAL`` (``global``): one scalar mean/std across all values.
    """

    PER_CHANNEL = "per_channel"
    GLOBAL = "global"


@dataclass(frozen=True, kw_only=True)
class DataConfig:
    """Base configuration shared by all dataset adapters.

    Attributes:
        modality (ModalityKind): Data modality kind.
        name (str): Registered dataset adapter name.
        cache_dir (str | Path): Complete preprocessing cache directory path.
        batch_size (int): Samples per batch, default 128.
        num_workers (int): DataLoader worker processes, default 0.
    """

    modality: ModalityKind
    name: str = ""
    cache_dir: str | Path = ""
    batch_size: int = 128
    num_workers: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "modality", ModalityKind(self.modality))
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.num_workers < 0:
            raise ValueError(f"num_workers must be >= 0, got {self.num_workers}")
        if isinstance(self.cache_dir, str) and self.cache_dir:
            object.__setattr__(self, "cache_dir", Path(self.cache_dir))

    def checkpoint_tags(self) -> list[str]:
        """Return self-describing tags included in checkpoint filenames.

        Returns:
            list[str]: Registered adapter name, or empty when unset.
        """
        return [self.name] if self.name else []


@dataclass(frozen=True, kw_only=True)
class WindowConfig:
    """Experiment-side window length and sampling configuration.

    Frequency and channel exposure are dataset-fixed facts owned by adapters.

    Attributes:
        seq_len (int): Lookback window length.
        pred_len (int): Forecast horizon.
        stride (int): Step between consecutive positions, default 1.
        max_train_samples (int): Positive value samples this many training
            windows with replacement per epoch; 0 enumerates all.
        max_samples (int): Positive value caps a fixed validation subset;
            0 uses the full validation split.
    """

    seq_len: int
    pred_len: int
    stride: int = 1
    max_train_samples: int = 0
    max_samples: int = 0

    def __post_init__(self) -> None:
        if self.seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {self.seq_len}")
        if self.pred_len < 1:
            raise ValueError(f"pred_len must be >= 1, got {self.pred_len}")
        if self.stride < 1:
            raise ValueError(f"stride must be >= 1, got {self.stride}")
        if self.max_train_samples < 0:
            raise ValueError(f"max_train_samples must be >= 0, got {self.max_train_samples}")
        if self.max_samples < 0:
            raise ValueError(f"max_samples must be >= 0, got {self.max_samples}")


@dataclass(frozen=True, kw_only=True)
class NormalizationConfig:
    """Experiment-side normalization settings fitted on the training split.

    Attributes:
        enabled (bool): Whether to standardize values, default True.
        scope (NormalizationScope): Statistic scope:
            - ``NormalizationScope.PER_CHANNEL`` (``per_channel``): per-channel stats;
            - ``NormalizationScope.GLOBAL`` (``global``): one global scalar stat.
    """

    enabled: bool = True
    scope: NormalizationScope = NormalizationScope.PER_CHANNEL

    def __post_init__(self) -> None:
        object.__setattr__(self, "scope", NormalizationScope(self.scope))


@dataclass(frozen=True, kw_only=True)
class TimeSeriesDataConfig(DataConfig):
    """Experiment-side configuration for generic time-series datasets.

    Dataset-fixed acquisition, parsing, mapping, and official splitting belong
    to the dataset adapter; this config only carries experiment knobs.

    Attributes:
        window (WindowConfig): Window and sampling configuration.
        normalization (NormalizationConfig): Normalization configuration.
    """

    window: WindowConfig
    normalization: NormalizationConfig

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.name:
            raise ValueError("TimeSeriesDataConfig requires name")
        if not str(self.cache_dir):
            raise ValueError("TimeSeriesDataConfig requires cache_dir")

    def checkpoint_tags(self) -> list[str]:
        """Return dataset and window tags included in checkpoint filenames.

        Returns:
            list[str]: Adapter name, sequence length, and horizon tags.
        """
        return [
            self.name,
            f"seq{self.window.seq_len}",
            f"pred{self.window.pred_len}",
        ]


def parse_data_config(data_dict: dict[str, Any]) -> DataConfig:
    """Resolve a data configuration dict into its modality configuration.

    Dispatches by the required ``modality`` field; currently only the
    ``time_series`` modality is implemented.

    Args:
        data_dict (dict[str, Any]): Raw data section mapping.

    Returns:
        DataConfig: Concrete modality data configuration.

    Raises:
        ValueError: If ``modality`` is missing/unknown or config values are invalid.
        DaciteError: If required fields are missing or values have wrong types.
    """
    raw_modality = data_dict.get("modality")
    if not raw_modality:
        raise ValueError("Data config missing required 'modality' field")
    modality = ModalityKind(str(raw_modality))
    if modality is not ModalityKind.TIME_SERIES:
        raise ValueError(f"Unsupported data modality {modality.value!r}; supported: time_series")
    return from_dict(
        TimeSeriesDataConfig,
        data_dict,
        DaciteConfig(cast=[NormalizationScope, ModalityKind]),
    )
