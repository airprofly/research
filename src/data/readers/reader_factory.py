"""Factory for raw data reader implementations."""

from .base import ReaderKind, SeriesReader
from .tabular import (
    CSVSeriesReader,
    HDF5WideSeriesReader,
    HFDatasetSeriesReader,
    ParquetSeriesReader,
)

_READER_CLASSES: dict[ReaderKind, type[SeriesReader]] = {
    ReaderKind.CSV: CSVSeriesReader,
    ReaderKind.PARQUET: ParquetSeriesReader,
    ReaderKind.HDF5_WIDE: HDF5WideSeriesReader,
    ReaderKind.HF_DATASET: HFDatasetSeriesReader,
}


def build_reader(kind: ReaderKind) -> SeriesReader:
    """Build a reader implementation for ``kind``.

    Args:
        kind (ReaderKind): Reader kind.

    Returns:
        SeriesReader: Reader implementation.

    Raises:
        ValueError: If ``kind`` is unsupported.
    """
    reader_cls = _READER_CLASSES.get(kind)
    if reader_cls is None:
        available = ", ".join(item.value for item in _READER_CLASSES)
        raise ValueError(f"Unknown reader kind {kind!r}; available: {available}")
    return reader_cls()


__all__ = ["build_reader"]
