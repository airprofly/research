"""Dataset package: DataSource contract and registered implementations."""

from . import ett, tsdbench, weather  # noqa: F401  # register data sources
from .base import DataMeta, DataSource, SplitData
from .scaler import StandardScaler

__all__ = ["DataMeta", "DataSource", "SplitData", "StandardScaler"]
