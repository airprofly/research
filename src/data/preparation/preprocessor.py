"""Time-series preprocessing: split positions, normalization, and time features."""

import numpy as np
import pandas as pd

from src.config.data import NormalizationConfig
from src.data.preparation.artifact import PreparedManifest, PreparedTimeSeries
from src.data.readers.base import RawSeriesPanel
from src.data.sources.base import RawSourceResult
from src.data.specs import ChannelMode, TimeSeriesSpec, WindowSpec

from .scaler import apply_scaler, fit_scaler
from .splits import SplitSpec, resolve_split_positions
from .store import SCHEMA_VERSION
from .time_features import make_time_features


class TimeSeriesPreprocessor:
    """Build a ``PreparedTimeSeries`` from a canonical panel."""

    def __init__(
        self,
        *,
        split: SplitSpec,
        window: WindowSpec,
        normalization: NormalizationConfig,
    ) -> None:
        """Store preprocessing configuration.

        Args:
            split (SplitSpec): Split configuration.
            window (WindowSpec): Resolved window specification.
            normalization (NormalizationConfig): Normalization configuration.
        """
        self.split = split
        self.window = window
        self.normalization = normalization

    def prepare(self, panel: RawSeriesPanel, raw: RawSourceResult) -> PreparedTimeSeries:
        """Resolve splits, fit train-only scaler, and build time features.

        Args:
            panel (RawSeriesPanel): Canonical raw time-series panel.
            raw (RawSourceResult): Resolved source result (for explicit split files).

        Returns:
            PreparedTimeSeries: Prepared artifact with normalized values and positions.

        Raises:
            ValueError: If timestamps are not strictly increasing or no valid
                training windows exist.
        """
        # Validate panel dimensions and timestamp ordering
        timestamps = np.asarray(panel.timestamps)
        values = np.asarray(panel.values)
        if timestamps.ndim != 1:
            raise ValueError("Panel timestamps must be one-dimensional")
        if values.ndim != 2 or values.shape[0] != len(timestamps):
            raise ValueError("Panel values must have shape [T, N] matching timestamps length")
        if len(timestamps) > 1 and not np.all(timestamps[1:] > timestamps[:-1]):
            raise ValueError("Panel timestamps must be strictly increasing and unique")

        # Resolve split decision positions
        split_positions = resolve_split_positions(
            self.split,
            timestamps,
            raw.root,
            seq_len=self.window.seq_len,
            pred_len=self.window.pred_len,
            stride=self.window.stride,
        )
        train_positions = split_positions.train
        if len(train_positions) == 0:
            raise ValueError(
                "Split produced no valid training windows for "
                + f"seq_len={self.window.seq_len}, pred_len={self.window.pred_len}"
            )

        # Fit the scaler on training-window timestamps only, then normalize all values
        train_mask = self._train_mask(
            train_positions,
            len(timestamps),
            self.window.seq_len,
            self.window.pred_len,
        )
        stats = fit_scaler(
            values,
            train_mask=train_mask,
            enabled=self.normalization.enabled,
            scope=self.normalization.scope,
        )
        normalized = apply_scaler(values, stats)

        # Build calendar features and declare the prepared data specification
        time_features = make_time_features(pd.DatetimeIndex(timestamps), self.window.freq)
        n_vars = 1 if self.window.channel_mode is ChannelMode.SINGLE else values.shape[1]
        spec = TimeSeriesSpec(
            n_vars=n_vars,
            seq_len=self.window.seq_len,
            pred_len=self.window.pred_len,
            freq=self.window.freq,
            n_history_time_features=int(time_features.shape[1]),
            n_future_time_features=int(time_features.shape[1]),
        )

        # Assemble the cacheable prepared artifact
        manifest = PreparedManifest(
            schema_version=SCHEMA_VERSION,
            source_manifest=raw.manifest,
            config_digest="",
        )
        return PreparedTimeSeries(
            values=normalized,
            time_features=np.ascontiguousarray(time_features, dtype=np.float32),
            split_positions=split_positions,
            spec=spec,
            stats=stats,
            manifest=manifest,
        )

    @staticmethod
    def _train_mask(
        positions: np.ndarray,
        n_times: int,
        seq_len: int,
        pred_len: int,
    ) -> np.ndarray:
        """Build a boolean mask of timestamps covered by training windows.

        Args:
            positions (np.ndarray): Valid decision positions for the train split.
            n_times (int): Total number of timestamps.
            seq_len (int): Lookback window length.
            pred_len (int): Forecast horizon length.

        Returns:
            np.ndarray: Boolean mask of shape ``[T]``.
        """
        diff = np.zeros(n_times + 1, dtype=np.int32)
        starts = positions - seq_len + 1
        ends = positions + pred_len + 1
        np.add.at(diff, starts.astype(np.int64), 1)
        np.add.at(diff, ends.astype(np.int64), -1)
        return np.cumsum(diff[:-1]) > 0
