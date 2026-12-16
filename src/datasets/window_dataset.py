"""Sliding-window time-series dataset."""

import numpy as np
import torch
from torch.utils.data import Dataset


class WindowDataset(Dataset):
    """Dataset of sliding windows over a univariate/multivariate series.

    Each sample returns a dict with ``x``, ``x_mark``, ``y``, and ``y_mark``.
    """

    def __init__(
        self,
        data: np.ndarray,
        time_features: np.ndarray,
        seq_len: int,
        pred_len: int,
    ) -> None:
        """Initialize the window dataset.

        Args:
            data (np.ndarray): Scaled series of shape ``[T, n_vars]``.
            time_features (np.ndarray): Time features of shape ``[T, n_mark]``.
            seq_len (int): Lookback window length.
            pred_len (int): Forecast horizon.

        Raises:
            ValueError: If the series is shorter than ``seq_len + pred_len``.
        """
        min_length = seq_len + pred_len
        if len(data) < min_length:
            raise ValueError(
                f"Series length {len(data)} is shorter than seq_len + pred_len = {min_length}"
            )
        self.data = torch.from_numpy(np.ascontiguousarray(data)).float()
        self.time_features = torch.from_numpy(
            np.ascontiguousarray(time_features)
        ).float()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_samples = len(data) - seq_len - pred_len + 1

    def __len__(self) -> int:
        """Return the number of sliding windows.

        Returns:
            int: Number of window samples.
        """
        return self.num_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Return one sample window.

        Args:
            idx (int): Window start index.

        Returns:
            dict[str, torch.Tensor]: Sample dict with ``x``, ``x_mark``, ``y``,
            and ``y_mark``.
        """
        seq_start = idx
        seq_end = idx + self.seq_len
        pred_end = seq_end + self.pred_len
        return {
            "x": self.data[seq_start:seq_end],
            "x_mark": self.time_features[seq_start:seq_end],
            "y": self.data[seq_end:pred_end],
            "y_mark": self.time_features[seq_end:pred_end],
        }
