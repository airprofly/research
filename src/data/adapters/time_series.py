"""Generic prepared time-series data source and pipeline wiring."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from src.config.data import NormalizationScope, TimeSeriesDataConfig
from src.data.base import DataMeta, DatasetSplits, DataSource
from src.data.datasets import WindowDataset, WindowTensors
from src.data.preparation import (
    TimeSeriesPreparedStore,
    TimeSeriesPreprocessor,
    inverse_scaler,
)
from src.data.preparation.artifact import PreparedTimeSeries
from src.data.preparation.splits import SplitSpec
from src.data.preparation.store import compute_config_digest
from src.data.readers import build_reader
from src.data.readers.base import FieldMapping, ReaderConfig
from src.data.samples import ModalitySample, collate_samples
from src.data.sources import build_source
from src.data.sources.base import SourceConfig
from src.data.specs import (
    TIME_SERIES_MODALITY,
    ChannelMode,
    DataSpec,
    ModalityKind,
    TimeFeatureFreq,
    WindowSpec,
)


@dataclass(frozen=True, kw_only=True)
class TimeSeriesPipelineSpec:
    """Dataset-fixed acquisition, parsing, and column mapping specification.

    Attributes:
        source (SourceConfig): Raw data acquisition configuration.
        reader (ReaderConfig): Raw format reader configuration.
        mapping (FieldMapping): Raw table to canonical series field mapping.
        split (SplitSpec): Dataset-fixed official split strategy.
        freq (TimeFeatureFreq): Dataset-fixed time-feature frequency.
        channel_mode (ChannelMode): Dataset-fixed channel exposure mode.
    """

    source: SourceConfig
    reader: ReaderConfig
    mapping: FieldMapping
    split: SplitSpec
    freq: TimeFeatureFreq
    channel_mode: ChannelMode = ChannelMode.ALL


class TimeSeriesDataSource(DataSource[TimeSeriesDataConfig, ModalitySample]):
    """Generic time-series adapter driven by experiment config and dataset pipeline."""

    def __init__(
        self,
        data_cfg: TimeSeriesDataConfig,
        pipeline: TimeSeriesPipelineSpec,
    ) -> None:
        """Ensure the prepared cache and initialize the data source.

        Args:
            data_cfg (TimeSeriesDataConfig): Experiment-side dataset configuration.
            pipeline (TimeSeriesPipelineSpec): Dataset-fixed pipeline specification.
        """
        super().__init__(data_cfg)
        # Compute the cache digest and resolve the effective window spec
        cache_dir = Path(str(data_cfg.cache_dir))
        digest = compute_config_digest(
            {
                "adapter": data_cfg.name,
                "pipeline": pipeline,
                "window": {
                    "seq_len": data_cfg.window.seq_len,
                    "pred_len": data_cfg.window.pred_len,
                    "stride": data_cfg.window.stride,
                },
                "normalization": data_cfg.normalization,
            }
        )
        window = WindowSpec.from_config(
            data_cfg.window,
            freq=pipeline.freq,
            channel_mode=pipeline.channel_mode,
        )
        if (
            pipeline.channel_mode is ChannelMode.SINGLE
            and data_cfg.normalization.enabled
            and data_cfg.normalization.scope is NormalizationScope.PER_CHANNEL
        ):
            raise ValueError(
                "ChannelMode.SINGLE requires normalization.scope='global': "
                + "single-channel samples carry no channel identity for inverse scaling"
            )
        # Load the prepared cache or build and persist it
        store = TimeSeriesPreparedStore(cache_dir)
        prepared = store.ensure(
            config_digest=digest,
            build=lambda: self._build_prepared(data_cfg, pipeline, window, cache_dir),
        )
        # Expose the prepared artifact as the time-series modality spec
        self.meta = DataMeta(name=data_cfg.name)
        self._prepared = prepared
        self._window = window
        self._spec = DataSpec(
            modalities={TIME_SERIES_MODALITY: prepared.spec},
            target_modalities=(TIME_SERIES_MODALITY,),
        )

    @property
    def spec(self) -> DataSpec:
        """Return modality descriptors for this dataset.

        Returns:
            DataSpec: Time-series modality descriptor.
        """
        return self._spec

    def build_splits(self) -> DatasetSplits[ModalitySample]:
        """Create train/validation/test window datasets over the prepared artifact.

        Returns:
            DatasetSplits[ModalitySample]: Split datasets and multimodal collator.
        """
        # Build one shared tensor view across all split datasets
        tensors = WindowTensors.from_prepared(self._prepared, self._window.channel_mode)

        def make_split(
            split_label: str,
            positions: NDArray[np.int64],
            *,
            max_train_samples: int = 0,
            max_samples: int = 0,
        ) -> WindowDataset:
            return WindowDataset(
                self._prepared,
                positions=positions,
                split_label=split_label,
                window=self._window,
                modality_kind=TIME_SERIES_MODALITY,
                tensors=tensors,
                max_train_samples=max_train_samples,
                max_samples=max_samples,
            )

        train = make_split(
            "train",
            self._prepared.split_positions.train,
            max_train_samples=self._window.max_train_samples,
        )
        valid = make_split(
            "valid",
            self._prepared.split_positions.valid,
            max_samples=self._window.max_samples,
        )
        test = make_split("test", self._prepared.split_positions.test)
        return DatasetSplits(
            train=train,
            val=valid,
            test=test,
            collate_fn=collate_samples,
        )

    def inverse_transform(
        self, modality: ModalityKind, arr: NDArray[np.floating]
    ) -> NDArray[np.floating]:
        """Invert normalization for the time-series modality.

        Args:
            modality (ModalityKind): Modality kind.
            arr (NDArray[np.floating]): Array in normalized space.

        Returns:
            NDArray[np.floating]: Array in original scale.
        """
        if modality != TIME_SERIES_MODALITY:
            return super().inverse_transform(modality, arr)
        return np.asarray(
            inverse_scaler(arr, self._prepared.stats),
            dtype=arr.dtype,
        )

    @staticmethod
    def _build_prepared(
        data_cfg: TimeSeriesDataConfig,
        pipeline: TimeSeriesPipelineSpec,
        window: WindowSpec,
        cache_dir: Path,
    ) -> PreparedTimeSeries:
        """Run source -> reader -> preprocessor when cache is missing/invalid.

        Args:
            data_cfg (TimeSeriesDataConfig): Experiment-side dataset configuration.
            pipeline (TimeSeriesPipelineSpec): Dataset-fixed pipeline specification.
            window (WindowSpec): Resolved window configuration.
            cache_dir (Path): Cache directory whose ``raw/`` child stores downloads.

        Returns:
            PreparedTimeSeries: Freshly prepared artifact.
        """
        raw_dir = cache_dir.joinpath("raw")
        source = build_source(pipeline.source)
        raw = source.ensure(raw_dir)
        reader = build_reader(pipeline.reader.kind)
        panel = reader.read(raw, pipeline.reader, pipeline.mapping)
        preprocessor = TimeSeriesPreprocessor(
            split=pipeline.split,
            window=window,
            normalization=data_cfg.normalization,
        )
        return preprocessor.prepare(panel, raw)
