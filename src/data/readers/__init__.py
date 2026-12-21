"""Raw data reader implementations and factory."""

from .base import (
    FieldMapping,
    RawSeriesPanel,
    ReaderConfig,
    ReaderKind,
    SeriesReader,
    resolve_reader_file,
)
from .reader_factory import build_reader
from .tabular import (
    CSVSeriesReader,
    HDF5WideSeriesReader,
    HFDatasetSeriesReader,
    ParquetSeriesReader,
)

__all__ = [
    "CSVSeriesReader",
    "FieldMapping",
    "HDF5WideSeriesReader",
    "HFDatasetSeriesReader",
    "ParquetSeriesReader",
    "RawSeriesPanel",
    "ReaderConfig",
    "ReaderKind",
    "SeriesReader",
    "build_reader",
    "resolve_reader_file",
]
