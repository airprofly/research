"""Unified position-based sliding-window dataset."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import Dataset

from src.data.preparation.artifact import PreparedTimeSeries
from src.data.samples import ModalitySample
from src.data.specs import (
    TIME_SERIES_FUTURE_TIME_FEATURES,
    TIME_SERIES_HISTORY_TIME_FEATURES,
    TIME_SERIES_INPUT_X,
    TIME_SERIES_TARGET_Y,
    ChannelMode,
    ModalityKind,
    WindowSpec,
)


@dataclass(frozen=True)
class WindowTensors:
    """Shared tensor views over a prepared time-series artifact.

    Attributes:
        values (torch.Tensor): Prepared values, shaped ``[T, N]`` for all-channel
            mode or ``[N, T]`` contiguous for single-channel mode.
        time_features (torch.Tensor): Time features shaped ``[T, F]``.
        channel_first (bool): Whether ``values`` uses the ``[N, T]`` layout.
    """

    values: torch.Tensor
    time_features: torch.Tensor
    channel_first: bool

    @classmethod
    def from_prepared(
        cls, prepared: PreparedTimeSeries, channel_mode: ChannelMode
    ) -> "WindowTensors":
        """Build shared tensors for a channel mode.

        Args:
            prepared (PreparedTimeSeries): Prepared time-series artifact.
            channel_mode (ChannelMode): Channel exposure mode.

        Returns:
            WindowTensors: Shared tensor views.
        """
        values_np = np.ascontiguousarray(prepared.values, dtype=np.float32)
        channel_first = channel_mode is ChannelMode.SINGLE
        if channel_first:
            # Transpose once so single-channel rows are contiguous slices
            values = torch.from_numpy(np.ascontiguousarray(values_np.T))
        else:
            values = torch.from_numpy(values_np)
        time_features = torch.from_numpy(
            np.ascontiguousarray(prepared.time_features, dtype=np.float32)
        )
        return cls(
            values=values,
            time_features=time_features,
            channel_first=channel_first,
        )


class WindowDataset(Dataset[ModalitySample]):
    """Create modality samples from prepared series and explicit positions.

    Supports all-channel windows and per-series (single-channel) windows for
    panel-shaped datasets such as TSDBench.
    """

    def __init__(
        self,
        prepared: PreparedTimeSeries,
        *,
        positions: NDArray[np.int64],
        split_label: str,
        window: WindowSpec,
        modality_kind: ModalityKind = ModalityKind.TIME_SERIES,
        max_train_samples: int = 0,
        max_samples: int = 0,
        sample_seed: int = 0,
        transform: Callable[[ModalitySample], ModalitySample] | None = None,
        tensors: WindowTensors | None = None,
    ) -> None:
        """Initialize a split dataset.

        Args:
            prepared (PreparedTimeSeries): Prepared time-series artifact.
            positions (NDArray[np.int64]): Valid decision positions for the split.
            split_label (str): Split label used in sample ids.
            window (WindowSpec): Resolved window specification.
            modality_kind (ModalityKind): Modality kind for produced samples.
            max_train_samples (int): Positive value enables training sampling.
            max_samples (int): Positive value caps a fixed random subset.
            sample_seed (int): Seed for drawing the fixed subset.
            transform (Callable[[ModalitySample], ModalitySample] | None):
                Optional lightweight sample transform, default None.
            tensors (WindowTensors | None): Optional shared tensor views for all
                split datasets, default None (build locally).
        """
        # Keep prepared tensors on the dataset and resolve channel expansion
        self.split_label = split_label
        self.modality_kind = modality_kind
        self.transform = transform
        self.channel_mode = ChannelMode(window.channel_mode)
        self.n_series = int(prepared.values.shape[1])
        shared = tensors or WindowTensors.from_prepared(prepared, self.channel_mode)
        expected_channel_first = self.channel_mode is ChannelMode.SINGLE
        if shared.channel_first != expected_channel_first:
            raise ValueError("WindowTensors layout does not match the configured channel mode")
        self.values = shared.values
        self.time_features = shared.time_features
        self.positions = torch.from_numpy(np.asarray(positions, dtype=np.int64))
        self.seq_len = window.seq_len
        self.pred_len = window.pred_len
        if self.channel_mode is ChannelMode.SINGLE:
            self.full_length = int(self.positions.numel()) * self.n_series
        else:
            self.full_length = int(self.positions.numel())
        # Configure training sampling or a fixed evaluation subset
        self.max_train_samples = max_train_samples
        if self.max_train_samples > 0 and self.full_length == 0:
            raise ValueError(
                f"Cannot sample {self.max_train_samples} training windows from an empty split"
            )
        self.fixed_indices: torch.Tensor | None = None
        if self.max_train_samples == 0 and 0 < max_samples < self.full_length:
            rng = np.random.default_rng(sample_seed)
            drawn = rng.choice(self.full_length, size=max_samples, replace=False)
            self.fixed_indices = torch.from_numpy(drawn.astype(np.int64))

    def __len__(self) -> int:
        """Return the number of samples exposed per epoch.

        Returns:
            int: Sample count.
        """
        if self.max_train_samples > 0:
            return self.max_train_samples
        if self.fixed_indices is not None:
            return int(self.fixed_indices.numel())
        return self.full_length

    def _sample_position(self, idx: int) -> tuple[int, int | None]:
        """Resolve a dataset index to decision position and optional series index.

        Args:
            idx (int): Dataset index.

        Returns:
            tuple[int, int | None]: Decision position and node index in
            single-channel mode (None for all-channel mode).
        """
        if self.max_train_samples > 0:
            sample_idx = int(np.random.randint(0, self.full_length))
        elif self.fixed_indices is not None:
            sample_idx = int(self.fixed_indices[idx])
        else:
            sample_idx = idx
        if self.channel_mode is ChannelMode.SINGLE:
            t_idx = sample_idx // self.n_series
            node_idx = sample_idx % self.n_series
            return int(self.positions[t_idx]), node_idx
        return int(self.positions[sample_idx]), None

    def __getitem__(self, idx: int) -> ModalitySample:
        """Return one ``ModalitySample`` for the requested index.

        Args:
            idx (int): Dataset index.

        Returns:
            ModalitySample: Time-series sample with input windows and targets.
        """
        # Slice input and target windows for the resolved position
        pos, node_idx = self._sample_position(idx)
        start = pos - self.seq_len + 1
        end = pos + 1
        pred_end = end + self.pred_len
        if node_idx is None:
            x = self.values[start:end]
            y = self.values[end:pred_end]
        else:
            x = self.values[node_idx, start:end].unsqueeze(-1)
            y = self.values[node_idx, end:pred_end].unsqueeze(-1)
        # Attach identifiers and optional transform to the sample
        sample_id = f"{self.split_label}:{pos}"
        if node_idx is not None:
            sample_id = f"{sample_id}:{node_idx}"
        sample = ModalitySample(
            inputs={
                self.modality_kind: {
                    TIME_SERIES_INPUT_X: x,
                    TIME_SERIES_HISTORY_TIME_FEATURES: self.time_features[start:end],
                    TIME_SERIES_FUTURE_TIME_FEATURES: self.time_features[end:pred_end],
                }
            },
            targets={self.modality_kind: {TIME_SERIES_TARGET_Y: y}},
            sample_id=sample_id,
        )
        return self.transform(sample) if self.transform is not None else sample
