"""Typed output contract for forecasting models."""

from typing import NamedTuple

from torch import Tensor


class ForecastOutput(NamedTuple):
    """Model prediction output for one forecasting batch.

    Attributes:
        pred (Tensor): Predictions of shape ``[Batch, PredLen, Channels]``.
    """

    pred: Tensor
