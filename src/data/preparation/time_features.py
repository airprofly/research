"""Calendar time features similar to the TSLib ``time_features`` utility."""

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.data.specs import TimeFeatureFreq


def make_time_features(dates: pd.DatetimeIndex, freq: TimeFeatureFreq) -> NDArray[np.float32]:
    """Build 5-dimensional normalized time features from timestamps.

    Features are ``[minute, hour, day_of_week, day_of_month, day_of_year]``,
    each normalized to ``[0, 1]``. Minute and hour features are zero when the
    frequency is coarser than hourly.

    Args:
        dates (pd.DatetimeIndex): Datetime index of the series.
        freq (TimeFeatureFreq): Time-feature frequency option:
            - ``TimeFeatureFreq.HOURLY`` (``hourly``): hourly;
            - ``TimeFeatureFreq.MINUTE`` (``minute``): minute-level.

    Returns:
        NDArray[np.float32]: Array of shape ``[T, 5]``.
    """
    idx = pd.DatetimeIndex(dates)
    sub_hourly = freq in (TimeFeatureFreq.HOURLY, TimeFeatureFreq.MINUTE)
    minute = (
        idx.minute.to_numpy(dtype=np.float32)
        if sub_hourly
        else np.zeros(len(idx), dtype=np.float32)
    )
    hour = (
        idx.hour.to_numpy(dtype=np.float32) if sub_hourly else np.zeros(len(idx), dtype=np.float32)
    )
    day_of_week = idx.dayofweek.to_numpy(dtype=np.float32)
    day_of_month = (idx.day.to_numpy(dtype=np.float32) - 1.0) / 30.0
    day_of_year = (idx.dayofyear.to_numpy(dtype=np.float32) - 1.0) / 365.0
    features = np.stack(
        [
            minute / 60.0,
            hour / 23.0,
            day_of_week / 6.0,
            day_of_month,
            day_of_year,
        ],
        axis=-1,
    )
    return features.astype(np.float32)
