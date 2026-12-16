"""TSDBench forecasting data source backed by prepared per-task caches."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger
from torch.utils.data import Dataset

from configs.config import PathsConfig, TSDBenchConfig
from src.core.registry import register_data
from src.datasets.base import DataMeta, DataSource, SplitData
from src.datasets.scaler import StandardScaler


@dataclass
class TSDBenchWindowDataset(Dataset):
    """Dataset of per-node sliding windows over normalized TSDBench series.

    Attributes:
        values (torch.Tensor): Normalized series matrix of shape ``[nodes, time]``.
        positions (torch.Tensor): Valid decision-timestamp positions for the split.
        seq_len (int): Lookback window length.
        pred_len (int): Forecast horizon length.
        n_nodes (int): Number of nodes (channels in TSDBench terminology).
        max_train_samples (int): When positive, sample this many random windows
            with replacement per epoch instead of enumerating all windows.
        max_samples (int): When positive (and ``max_train_samples`` is zero),
            evaluate a fixed random subset of this many windows.
        sample_seed (int): Seed used to draw the fixed validation subset.
    """

    def __init__(
        self,
        values: torch.Tensor,
        positions: list[int],
        seq_len: int,
        pred_len: int,
        *,
        max_train_samples: int = 0,
        max_samples: int = 0,
        sample_seed: int = 0,
    ) -> None:
        """Initialize a split dataset.

        Args:
            values (torch.Tensor): Normalized series matrix ``[nodes, time]``.
            positions (list[int]): Valid decision-timestamp indices.
            seq_len (int): Lookback window length.
            pred_len (int): Forecast horizon length.
            max_train_samples (int): Positive value enables random sampling.
            max_samples (int): Positive value caps a fixed subset of windows.
            sample_seed (int): Seed for drawing the fixed subset.
        """
        self.values = values
        self.positions = torch.tensor(positions, dtype=torch.long)
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.n_nodes = int(values.shape[0])
        self.max_train_samples = int(max_train_samples)
        self.full_length = len(positions) * self.n_nodes
        self.fixed_indices: torch.Tensor | None = None
        if self.max_train_samples == 0 and 0 < max_samples < self.full_length:
            rng = np.random.default_rng(sample_seed)
            drawn = rng.choice(self.full_length, size=max_samples, replace=False)
            self.fixed_indices = torch.from_numpy(drawn.astype(np.int64))
        self._empty_mark = torch.empty(0, dtype=torch.float32)

    def __len__(self) -> int:
        """Return the number of windows exposed per epoch.

        Returns:
            int: Sampled size when ``max_train_samples`` is positive, otherwise
            the full number of (timestamp, node) windows.
        """
        if self.max_train_samples > 0:
            return self.max_train_samples
        if self.fixed_indices is not None:
            return int(self.fixed_indices.numel())
        return self.full_length

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Return one node's lookback and target windows.

        Args:
            idx (int): Sample index.

        Returns:
            dict[str, torch.Tensor]: ``x`` of shape ``[seq_len, 1]``, ``y`` of
            shape ``[pred_len, 1]``, and empty time-feature tensors.
        """
        if self.max_train_samples > 0:
            sample_idx = np.random.randint(0, self.full_length)
        elif self.fixed_indices is not None:
            sample_idx = int(self.fixed_indices[idx])
        else:
            sample_idx = idx
        t_idx = sample_idx // self.n_nodes
        node_idx = sample_idx % self.n_nodes
        pos = int(self.positions[t_idx])
        start = pos - self.seq_len + 1
        end = pos + 1
        x = self.values[node_idx, start:end].unsqueeze(-1)
        y = self.values[node_idx, end : end + self.pred_len].unsqueeze(-1)
        return {
            "x": x,
            "x_mark": self._empty_mark,
            "y": y,
            "y_mark": self._empty_mark,
        }


@register_data("tsdbench")
class TSDBenchDataSource(DataSource):
    """Data source for TSDBench time-series forecasting tasks."""

    def __init__(self, data_cfg: TSDBenchConfig, paths_cfg: PathsConfig) -> None:
        """Load prepared cache metadata and normalized series matrix.

        Args:
            data_cfg (TSDBenchConfig): TSDBench dataset configuration.
            paths_cfg (PathsConfig): Paths configuration.

        Raises:
            FileNotFoundError: If the task cache has not been prepared.
        """
        cache_dir = Path(paths_cfg.data_dir).joinpath(
            "TSDBench", "cache", data_cfg.dataset, data_cfg.task
        )
        meta_path = cache_dir.joinpath("meta.json")
        values_path = cache_dir.joinpath("values.npy")
        if not meta_path.exists() or not values_path.exists():
            raise FileNotFoundError(
                f"TSDBench cache not found at {cache_dir}; run "
                f"`uv run python -m src.datasets.tsdbench.prepare "
                f"--tasks {data_cfg.dataset}` first"
            )
        self.data_cfg = data_cfg
        self.meta_raw: dict[str, Any] = json.loads(
            meta_path.read_text(encoding="utf-8")
        )
        self.seq_len = int(self.meta_raw["seq_len"])
        self.pred_len = int(self.meta_raw["pred_len"])
        self.n_nodes = int(self.meta_raw["n_nodes"])
        self.n_times = int(self.meta_raw["n_times"])
        self.mean = float(self.meta_raw["mean"])
        self.std = float(self.meta_raw["std"])
        values_np = np.load(values_path)
        self.values = torch.from_numpy(values_np)
        self.positions: dict[str, list[int]] = self.meta_raw["positions"]
        self.scaler = StandardScaler(
            mean=np.array([self.mean], dtype=np.float32),
            std=np.array([self.std], dtype=np.float32),
        )
        self.meta = DataMeta(
            n_vars=1,
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            freq="h",
            n_x_mark=0,
            n_y_mark=0,
            scaler=self.scaler,
        )
        logger.info(
            f"[tsdbench] dataset={data_cfg.dataset}/{data_cfg.task} "
            f"nodes={self.n_nodes} times={self.n_times} "
            f"seq_len={self.seq_len} pred_len={self.pred_len} "
            f"samples(train/valid/test)={len(self.positions['train'])}/"
            f"{len(self.positions['valid'])}/{len(self.positions['test'])} "
            f"max_train_samples={data_cfg.max_train_samples} "
            f"max_val_samples={data_cfg.max_val_samples}"
        )

    def build_splits(self) -> SplitData:
        """Create train, validation, and test window datasets.

        Returns:
            SplitData: Split datasets using default collation.
        """
        train = TSDBenchWindowDataset(
            self.values,
            self.positions["train"],
            self.seq_len,
            self.pred_len,
            max_train_samples=self.data_cfg.max_train_samples,
        )
        valid = TSDBenchWindowDataset(
            self.values,
            self.positions["valid"],
            self.seq_len,
            self.pred_len,
            max_samples=self.data_cfg.max_val_samples,
        )
        test = TSDBenchWindowDataset(
            self.values, self.positions["test"], self.seq_len, self.pred_len
        )
        return SplitData(train=train, val=valid, test=test)

    def inverse_transform(self, arr: np.ndarray) -> np.ndarray:
        """Invert global z-score normalization.

        Args:
            arr (np.ndarray): Array in normalized space with channel last.

        Returns:
            np.ndarray: Array in original scale.
        """
        return self.scaler.inverse_transform(arr)
