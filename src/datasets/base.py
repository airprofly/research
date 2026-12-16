"""Data source contract shared by all modalities."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from torch.utils.data import Dataset, default_collate

from src.datasets.scaler import StandardScaler


@dataclass(frozen=True)
class DataMeta:
    """Metadata describing the shape and feature layout of a dataset.

    Attributes:
        n_vars (int): Number of channels / variables.
        seq_len (int): Lookback window length.
        pred_len (int): Forecast horizon.
        freq (str): Time-feature frequency.
        n_x_mark (int): Number of time features for historical windows.
        n_y_mark (int): Number of time features for future windows.
        scaler (StandardScaler | None): Fitted scaler for inverse transformation.
    """

    n_vars: int
    seq_len: int
    pred_len: int
    freq: str
    n_x_mark: int
    n_y_mark: int
    scaler: StandardScaler | None = None


@dataclass
class SplitData:
    """Train/validation/test datasets plus their collate function.

    Attributes:
        train (Dataset): Training split.
        val (Dataset): Validation split.
        test (Dataset): Test split.
        collate_fn (Callable[[list[dict[str, Any]]], Any]): Collate function passed
            to DataLoader.
    """

    train: Dataset
    val: Dataset
    test: Dataset
    collate_fn: Callable[[list[dict[str, Any]]], Any] = field(default=default_collate)


class DataSource(ABC):
    """Abstract base for all data sources.

    Attributes:
        meta (DataMeta): Dataset metadata used by models and tasks.
    """

    meta: DataMeta

    @abstractmethod
    def build_splits(self) -> SplitData:
        """Build train, validation, and test splits.

        Returns:
            SplitData: Splits with their collate function.
        """

    @abstractmethod
    def inverse_transform(self, arr: np.ndarray) -> np.ndarray:
        """Invert scaling on an array with channel dimension last.

        Args:
            arr (np.ndarray): Scaled array.

        Returns:
            np.ndarray: Array in original scale.
        """
