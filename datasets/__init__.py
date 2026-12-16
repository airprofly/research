"""Dataset package: DataSource contract and registered implementations."""

from . import ts  # noqa: F401  # trigger registration of time-series data sources
from .base import DataMeta, DataSource, SplitData
from .scaler import StandardScaler

__all__ = ["DataMeta", "DataSource", "SplitData", "StandardScaler"]
