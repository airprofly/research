"""Per-channel standardization fitted on the training split only."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass
class StandardScaler:
    """Standardize each channel with train-set mean and standard deviation.

    Attributes:
        mean (NDArray[np.floating] | None): Per-channel mean, shape ``[n_vars]``.
        std (NDArray[np.floating] | None): Per-channel std, shape ``[n_vars]``.
    """

    mean: NDArray[np.floating] | None = None
    std: NDArray[np.floating] | None = None

    def fit(self, data: NDArray[np.floating]) -> "StandardScaler":
        """Fit mean and std on ``data`` of shape ``[T, n_vars]``.

        Args:
            data (NDArray[np.floating]): Series array with channels last.

        Returns:
            StandardScaler: Fitted scaler instance (``self``).
        """
        self.mean = data.mean(axis=0)
        std = data.std(axis=0)
        std[std == 0] = 1.0
        self.std = std
        return self

    def transform(self, data: NDArray[np.floating]) -> NDArray[np.floating]:
        """Standardize ``data`` with channel dimension last.

        Args:
            data (NDArray[np.floating]): Array to standardize.

        Returns:
            NDArray[np.floating]: Standardized array.

        Raises:
            RuntimeError: If called before ``fit``.
        """
        if self.mean is None or self.std is None:
            raise RuntimeError("Scaler is not fitted; call fit() first")
        return (data - self.mean) / self.std

    def inverse_transform(self, data: NDArray[np.floating]) -> NDArray[np.floating]:
        """Invert standardization on an array with channel dimension last.

        Args:
            data (NDArray[np.floating]): Standardized array.

        Returns:
            NDArray[np.floating]: Array in original scale.

        Raises:
            RuntimeError: If called before ``fit``.
        """
        if self.mean is None or self.std is None:
            raise RuntimeError("Scaler is not fitted; call fit() first")
        return data * self.std + self.mean
