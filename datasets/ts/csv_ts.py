"""Base data source for CSV files with a leading timestamp column."""

from pathlib import Path

import numpy as np
import pandas as pd

from configs.config import PathsConfig, TimeSeriesDataConfig
from datasets.base import DataMeta, DataSource, SplitData
from datasets.scaler import StandardScaler
from datasets.ts.dataset import WindowDataset
from datasets.ts.time_features import make_time_features

TRAIN_RATIO = 0.6
VAL_RATIO = 0.2


class CSVTimeSeriesDataSource(DataSource):
    """Generic CSV time-series source with 60/20/20 chronological splits.

    The first CSV column is parsed as timestamps; all remaining numeric columns
    are treated as channels. Standardization is fitted on the training split.
    """

    def __init__(self, data_cfg: TimeSeriesDataConfig, paths_cfg: PathsConfig) -> None:
        """Load the CSV file, validate its length, and prepare meta.

        Args:
            data_cfg (TimeSeriesDataConfig): Concrete time-series data config.
            paths_cfg (PathsConfig): Paths configuration dataclass.

        Raises:
            FileNotFoundError: If the dataset CSV does not exist.
            ValueError: If the CSV has fewer than two columns or is too short.
        """
        self.data_cfg = data_cfg
        raw_data_path = Path(paths_cfg.data_dir).joinpath(Path(str(data_cfg.data_path)))
        if not raw_data_path.exists():
            raise FileNotFoundError(
                f"Dataset file not found: {raw_data_path}. "
                "Run scripts/download_data.py or place the CSV under data/."
            )
        frame = pd.read_csv(raw_data_path)
        if frame.shape[1] < 2:
            raise ValueError(
                f"Expected timestamp plus numeric columns in {raw_data_path}"
            )
        dates = pd.to_datetime(frame.iloc[:, 0])
        values = frame.iloc[:, 1:].to_numpy(dtype=np.float32)
        self.dates = dates
        self.values = values
        self.time_features = make_time_features(pd.DatetimeIndex(dates), data_cfg.freq)
        self.seq_len = int(data_cfg.seq_len)
        self.pred_len = int(data_cfg.pred_len)
        min_length = self.seq_len + self.pred_len
        if len(values) < min_length:
            raise ValueError(
                f"Series length {len(values)} is shorter than seq_len + pred_len = {min_length}"
            )
        self.scaler: StandardScaler | None = None
        self.meta = DataMeta(
            n_vars=values.shape[1],
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            freq=str(data_cfg.freq),
            n_x_mark=self.time_features.shape[1],
            n_y_mark=self.time_features.shape[1],
            scaler=None,
        )

    def build_splits(self) -> SplitData:
        """Split chronologically, fit scaler on train, and build window datasets.

        Returns:
            SplitData: Train, validation, and test window datasets.
        """
        num_timesteps = len(self.values)
        train_end = int(num_timesteps * TRAIN_RATIO)
        val_end = int(num_timesteps * (TRAIN_RATIO + VAL_RATIO))
        train_raw = self.values[:train_end]
        if self.data_cfg.scale:
            self.scaler = StandardScaler().fit(train_raw)
            scaled = self.scaler.transform(self.values)
        else:
            self.scaler = None
            scaled = self.values
        self.meta = DataMeta(
            n_vars=self.meta.n_vars,
            seq_len=self.meta.seq_len,
            pred_len=self.meta.pred_len,
            freq=self.meta.freq,
            n_x_mark=self.meta.n_x_mark,
            n_y_mark=self.meta.n_y_mark,
            scaler=self.scaler,
        )
        train_ds = WindowDataset(
            scaled[:train_end],
            self.time_features[:train_end],
            self.seq_len,
            self.pred_len,
        )
        val_ds = WindowDataset(
            scaled[train_end:val_end],
            self.time_features[train_end:val_end],
            self.seq_len,
            self.pred_len,
        )
        test_ds = WindowDataset(
            scaled[val_end:], self.time_features[val_end:], self.seq_len, self.pred_len
        )
        return SplitData(train=train_ds, val=val_ds, test=test_ds)

    def inverse_transform(self, arr: np.ndarray) -> np.ndarray:
        """Invert standardization on an array with channel dimension last.

        Args:
            arr (np.ndarray): Scaled array.

        Returns:
            np.ndarray: Array in original scale.
        """
        if self.scaler is None:
            return arr
        return self.scaler.inverse_transform(arr)
