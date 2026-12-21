"""Dataset and data-source base contracts."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

import numpy as np
from numpy.typing import NDArray
from torch.utils.data import Dataset, default_collate

from src.data.specs import DataSpec, ModalityKind

C = TypeVar("C")
S = TypeVar("S")


@dataclass(frozen=True)
class DataMeta:
    """Intrinsic metadata shared by all dataset modalities.

    Attributes:
        name (str): Registered data-source name.
    """

    name: str


@dataclass
class DatasetSplits(Generic[S]):
    """Train/validation/test datasets plus their collate function.

    Attributes:
        train (Dataset[S]): Training split.
        val (Dataset[S]): Validation split.
        test (Dataset[S]): Test split.
        collate_fn (Callable[[list[S]], Any]): Collate function for DataLoader.
    """

    train: Dataset[S]
    val: Dataset[S]
    test: Dataset[S]
    collate_fn: Callable[[list[S]], Any] = field(default=default_collate)


class DataSource(ABC, Generic[C, S]):
    """Abstract base for all dataset adapters.

    Attributes:
        meta (DataMeta): Dataset metadata shared by models and tasks.
        data_cfg (C): Dataset configuration for this run.
        spec (DataSpec): Modality descriptors consumed by models.
    """

    meta: DataMeta
    data_cfg: C

    def __init__(self, data_cfg: C) -> None:
        """Store the run data configuration.

        Args:
            data_cfg (C): Dataset configuration dataclass.
        """
        self.data_cfg = data_cfg

    @property
    @abstractmethod
    def spec(self) -> DataSpec:
        """Return the modality descriptors for this dataset.

        Returns:
            DataSpec: Modality shapes and target modalities.
        """

    @abstractmethod
    def build_splits(self) -> DatasetSplits[S]:
        """Build train, validation, and test splits.

        Returns:
            DatasetSplits[S]: Splits with their collate function.
        """

    def inverse_transform(
        self, modality: ModalityKind, arr: NDArray[np.floating]
    ) -> NDArray[np.floating]:
        """Invert scaling for one modality with channels last.

        Args:
            modality (ModalityKind): Modality kind.
            arr (NDArray[np.floating]): Scaled array.

        Returns:
            NDArray[np.floating]: Array in original scale; unchanged by default.
        """
        return arr
