"""Reader protocol, canonical panel type, and file selection helpers."""

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from src.data.sources.base import RawSourceResult


class ReaderKind(StrEnum):
    """Supported raw data readers.

    Values:
        - ``CSV`` (``csv``): delimited CSV table;
        - ``PARQUET`` (``parquet``): Parquet table;
        - ``HDF5_WIDE`` (``hdf5_wide``): wide HDF5 table with timestamp index;
        - ``HF_DATASET`` (``hf_dataset``): locally materialized Hugging Face dataset.
    """

    CSV = "csv"
    PARQUET = "parquet"
    HDF5_WIDE = "hdf5_wide"
    HF_DATASET = "hf_dataset"


@dataclass(frozen=True, kw_only=True)
class FieldMapping:
    """Dataset-fixed mapping from raw table columns to canonical fields.

    Attributes:
        time_column (str | None): Timestamp column; None uses the table index.
        series_id_column (str | None): Series/node identifier for long tables.
        value_columns (tuple[str, ...] | None): Value columns for wide tables;
            None with no ``value_column`` uses all non-time columns.
        value_column (str | None): Value column for long tables.
        time_format (str | None): Optional timestamp parsing format.
        field_aliases (Mapping[str, str]): Raw-to-canonical column aliases.
    """

    time_column: str | None = None
    series_id_column: str | None = None
    value_columns: tuple[str, ...] | None = None
    value_column: str | None = None
    time_format: str | None = None
    field_aliases: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.value_columns is not None:
            object.__setattr__(
                self, "value_columns", tuple(str(item) for item in self.value_columns)
            )
        if self.value_column is not None and self.value_columns is not None:
            raise ValueError("Specify either value_column or value_columns, not both")
        if self.value_column is not None:
            if self.time_column is None:
                raise ValueError("Long-table mapping requires time_column")
            if self.series_id_column is None:
                raise ValueError("Long-table mapping requires series_id_column")


@dataclass(frozen=True, kw_only=True)
class ReaderConfig:
    """Dataset-fixed reader selection.

    Attributes:
        kind (ReaderKind): Reader implementation kind.
        file (str | None): Primary data file relative to raw root; None uses
            the single resolved raw file.
    """

    kind: ReaderKind
    file: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", ReaderKind(self.kind))


@dataclass(frozen=True)
class RawSeriesPanel:
    """Canonical time-series panel produced by readers.

    Attributes:
        timestamps (NDArray[np.datetime64]): Ascending unique timestamps, shape ``[T]``.
        values (NDArray[np.float32]): Values with channels last, shape ``[T, N]``.
        static_features (NDArray[np.floating] | None): Optional channel static features.
        known_covariates (NDArray[np.floating] | None): Optional future-known covariates.
    """

    timestamps: NDArray[np.datetime64]
    values: NDArray[np.float32]
    static_features: NDArray[np.floating] | None = None
    known_covariates: NDArray[np.floating] | None = None


class SeriesReader(Protocol):
    """Read a raw source into a canonical time-series panel."""

    def read(
        self,
        raw: RawSourceResult,
        reader_cfg: ReaderConfig,
        mapping: FieldMapping,
    ) -> RawSeriesPanel:
        """Read a canonical panel from resolved raw files.

        Args:
            raw (RawSourceResult): Resolved source files and root directory.
            reader_cfg (ReaderConfig): Reader configuration.
            mapping (FieldMapping): Column mapping configuration.

        Returns:
            RawSeriesPanel: Canonical time-series panel.
        """
        ...


def resolve_reader_file(raw: RawSourceResult, reader_cfg: ReaderConfig) -> Path:
    """Resolve the primary raw file selected by ``reader_cfg``.

    Args:
        raw (RawSourceResult): Resolved source result.
        reader_cfg (ReaderConfig): Reader configuration.

    Returns:
        Path: Selected raw file path.

    Raises:
        FileNotFoundError: If the configured relative file does not exist.
        ValueError: If no file is configured and several files are ambiguous.
    """
    if reader_cfg.file is not None:
        candidate = raw.root.joinpath(reader_cfg.file)
        if not candidate.exists():
            raise FileNotFoundError(f"Reader file not found: {candidate} (raw root: {raw.root})")
        return candidate
    if len(raw.files) == 1:
        return raw.files[0]
    if not raw.files:
        raise ValueError("Raw source produced no files for reader")
    available = ", ".join(path.name for path in raw.files)
    raise ValueError(
        "ReaderConfig.file is required when multiple raw files are present "
        + f"(available: {available})"
    )
