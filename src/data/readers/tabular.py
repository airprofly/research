"""Tabular time-series readers and shared panel normalization."""

import importlib
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from loguru import logger

from src.data.readers.base import (
    FieldMapping,
    RawSeriesPanel,
    ReaderConfig,
    resolve_reader_file,
)
from src.data.sources.base import RawSourceResult


class TabularSeriesReader(ABC):
    """Read one tabular raw file into a canonical panel using a format loader."""

    def read(
        self,
        raw: RawSourceResult,
        reader_cfg: ReaderConfig,
        mapping: FieldMapping,
    ) -> RawSeriesPanel:
        """Resolve the selected file, load its table, and normalize it.

        Args:
            raw (RawSourceResult): Resolved source files and root directory.
            reader_cfg (ReaderConfig): Reader configuration.
            mapping (FieldMapping): Column mapping configuration.

        Returns:
            RawSeriesPanel: Canonical time-series panel.
        """
        path = resolve_reader_file(raw, reader_cfg)
        frame = self._load_frame(path, reader_cfg, mapping)
        return read_tabular_panel(frame, mapping)

    @abstractmethod
    def _load_frame(
        self, path: Path, reader_cfg: ReaderConfig, mapping: FieldMapping
    ) -> pd.DataFrame:
        """Load the resolved raw file into a DataFrame.

        Args:
            path (Path): Resolved raw file path.
            reader_cfg (ReaderConfig): Reader configuration.
            mapping (FieldMapping): Column mapping used to prune unused columns.

        Returns:
            pd.DataFrame: Loaded table.
        """
        ...


def _raw_column_name(canonical: str, mapping: FieldMapping) -> str:
    """Map a canonical column name back to its raw column name.

    Args:
        canonical (str): Canonical column name after alias renaming.
        mapping (FieldMapping): Column mapping configuration.

    Returns:
        str: Raw column name in the source file.
    """
    for raw_name, canonical_name in mapping.field_aliases.items():
        if canonical_name == canonical:
            return raw_name
    return canonical


def _selected_columns(mapping: FieldMapping) -> tuple[str, ...] | None:
    """Return raw columns needed by the mapping, or None to keep all columns.

    Args:
        mapping (FieldMapping): Column mapping configuration.

    Returns:
        tuple[str, ...] | None: Raw column names to read.
    """
    if mapping.value_column is not None:
        canonical = [
            mapping.time_column,
            mapping.series_id_column,
            mapping.value_column,
        ]
    elif mapping.value_columns is not None:
        canonical = [mapping.time_column, *mapping.value_columns]
    else:
        return None
    return tuple(_raw_column_name(column, mapping) for column in canonical if column is not None)


class CSVSeriesReader(TabularSeriesReader):
    """Read a CSV table into a canonical time-series panel."""

    def _load_frame(
        self, path: Path, reader_cfg: ReaderConfig, mapping: FieldMapping
    ) -> pd.DataFrame:
        """Load a CSV file with pandas, pruning unused columns.

        Args:
            path (Path): Resolved CSV file path.
            reader_cfg (ReaderConfig): Reader configuration.
            mapping (FieldMapping): Column mapping configuration.

        Returns:
            pd.DataFrame: Loaded CSV table.
        """
        del reader_cfg
        columns = _selected_columns(mapping)
        if columns is None:
            return pd.read_csv(path)
        if mapping.value_column is not None:
            raw_value = _raw_column_name(mapping.value_column, mapping)
            return pd.read_csv(path, usecols=list(columns), dtype={raw_value: np.float32})
        return pd.read_csv(path, usecols=list(columns))


class ParquetSeriesReader(TabularSeriesReader):
    """Read a Parquet table into a canonical time-series panel."""

    def _load_frame(
        self, path: Path, reader_cfg: ReaderConfig, mapping: FieldMapping
    ) -> pd.DataFrame:
        """Load a Parquet file with pandas, pruning unused columns.

        Args:
            path (Path): Resolved Parquet file path.
            reader_cfg (ReaderConfig): Reader configuration.
            mapping (FieldMapping): Column mapping configuration.

        Returns:
            pd.DataFrame: Loaded Parquet table.
        """
        del reader_cfg
        columns = _selected_columns(mapping)
        return pd.read_parquet(path, columns=list(columns) if columns else None)


class HDF5WideSeriesReader(TabularSeriesReader):
    """Read a wide HDF5 table into a canonical time-series panel."""

    def _load_frame(
        self, path: Path, reader_cfg: ReaderConfig, mapping: FieldMapping
    ) -> pd.DataFrame:
        """Load a wide HDF5 table with pandas.

        Args:
            path (Path): Resolved HDF5 file path.
            reader_cfg (ReaderConfig): Reader configuration.
            mapping (FieldMapping): Column mapping configuration.

        Returns:
            pd.DataFrame: Loaded HDF5 table.
        """
        del reader_cfg, mapping
        return cast(pd.DataFrame, pd.read_hdf(path))


class HFDatasetSeriesReader(TabularSeriesReader):
    """Read a locally materialized Hugging Face dataset into a panel."""

    def _load_frame(
        self, path: Path, reader_cfg: ReaderConfig, mapping: FieldMapping
    ) -> pd.DataFrame:
        """Load a saved HF dataset, selecting a split folder when required.

        Args:
            path (Path): Resolved saved dataset path.
            reader_cfg (ReaderConfig): Reader configuration.
            mapping (FieldMapping): Column mapping configuration.

        Returns:
            pd.DataFrame: Loaded dataset table.

        Raises:
            RuntimeError: If the optional datasets package is unavailable.
            ValueError: If the dataset contains multiple splits and no file selects one.
        """
        del mapping
        try:
            datasets: Any = importlib.import_module("datasets")
        except ImportError as exc:
            raise RuntimeError("datasets package is required for hf_dataset reader") from exc
        loaded = datasets.load_from_disk(str(path))
        if isinstance(loaded, dict) or not hasattr(loaded, "to_pandas"):
            if reader_cfg.file is None:
                raise ValueError("Folder contains multiple dataset splits; set ReaderConfig.file")
            loaded = datasets.load_from_disk(str(path.joinpath(reader_cfg.file)))
        return loaded.to_pandas()


def read_tabular_panel(frame: pd.DataFrame, mapping: FieldMapping) -> RawSeriesPanel:
    """Convert a wide or long table into a canonical ``RawSeriesPanel``.

    Args:
        frame (pd.DataFrame): Raw tabular data.
        mapping (FieldMapping): Column mapping configuration.

    Returns:
        RawSeriesPanel: Panels with timestamps sorted ascending and values
        shaped ``[T, N]``.

    Raises:
        ValueError: If required columns are missing or timestamps cannot be parsed.
    """
    if mapping.field_aliases:
        frame = frame.rename(columns=dict(mapping.field_aliases))

    if mapping.value_column is not None:
        return _read_long_panel(frame, mapping)
    return _read_wide_panel(frame, mapping)


def _parse_timestamps(values: pd.Series, time_format: str | None) -> pd.DatetimeIndex:
    """Parse a timestamp series into a ``DatetimeIndex``.

    Args:
        values (pd.Series): Raw timestamp column.
        time_format (str | None): Optional explicit format.

    Returns:
        pd.DatetimeIndex: Parsed timestamps.

    Raises:
        ValueError: If timestamps cannot be parsed.
    """
    try:
        parsed = pd.to_datetime(values, format=time_format)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Failed to parse timestamps: {exc}") from exc
    return pd.DatetimeIndex(parsed)


def _read_long_panel(frame: pd.DataFrame, mapping: FieldMapping) -> RawSeriesPanel:
    """Pivot a long table into a time-by-series panel.

    Args:
        frame (pd.DataFrame): Long table with time, series id, and value columns.
        mapping (FieldMapping): Long-table mapping.

    Returns:
        RawSeriesPanel: Canonical panel.

    Raises:
        ValueError: If required columns are missing.
    """
    assert mapping.time_column is not None
    assert mapping.series_id_column is not None
    assert mapping.value_column is not None
    required = [
        mapping.time_column,
        mapping.series_id_column,
        mapping.value_column,
    ]
    # Validate required long-table columns
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Long table missing columns: {missing}")
    # Assemble normalized records and drop unparsable timestamps
    work = pd.DataFrame(
        {
            "_node": frame[mapping.series_id_column].astype(str),
            "_time": _parse_timestamps(
                cast(pd.Series, frame[mapping.time_column]),
                mapping.time_format,
            ),
            "_value": frame[mapping.value_column].to_numpy(dtype=np.float32),
        }
    )
    work = work.dropna(subset=["_time"])
    # Pivot into a time-by-series panel with sorted axes
    if work.duplicated(subset=["_time", "_node"]).any():
        pivot = work.pivot_table(
            index="_time",
            columns="_node",
            values="_value",
            aggfunc="last",
        )
    else:
        pivot = work.pivot(
            index="_time",
            columns="_node",
            values="_value",
        )
    pivot = pivot.sort_index(axis=0).sort_index(axis=1)
    timestamps = pd.DatetimeIndex(pivot.index)
    values = np.ascontiguousarray(pivot.to_numpy(dtype=np.float32))
    return RawSeriesPanel(
        timestamps=timestamps.to_numpy(dtype="datetime64[ns]"),
        values=values,
    )


def _read_wide_panel(frame: pd.DataFrame, mapping: FieldMapping) -> RawSeriesPanel:
    """Read a wide table where rows are timestamps and columns are channels.

    Args:
        frame (pd.DataFrame): Wide table.
        mapping (FieldMapping): Wide-table mapping.

    Returns:
        RawSeriesPanel: Canonical panel sorted by timestamp.

    Raises:
        ValueError: If configured columns are missing or values are non-numeric.
    """
    # Resolve timestamps and selected value columns
    if mapping.time_column is not None:
        if mapping.time_column not in frame.columns:
            raise ValueError(f"Wide table missing time column {mapping.time_column!r}")
        timestamps = _parse_timestamps(
            cast(pd.Series, frame[mapping.time_column]),
            mapping.time_format,
        )
    else:
        timestamps = pd.DatetimeIndex(pd.to_datetime(frame.index))
    if mapping.value_columns is not None:
        missing = [column for column in mapping.value_columns if column not in frame.columns]
        if missing:
            raise ValueError(f"Wide table missing value columns: {missing}")
        value_frame = frame.loc[:, list(mapping.value_columns)]
    else:
        value_frame = frame.drop(columns=[mapping.time_column]) if mapping.time_column else frame
    # Convert values to a dense float32 matrix
    try:
        values = value_frame.to_numpy(dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Wide table contains non-numeric values: {exc}") from exc
    if values.ndim != 2 or values.shape[1] < 1:
        raise ValueError("Wide table must contain at least one value column")
    # Sort by timestamp and keep the last row for duplicate timestamps
    order = np.argsort(timestamps.values, kind="stable")
    sorted_timestamps = pd.DatetimeIndex(timestamps[order])
    sorted_values = values[order]
    if sorted_timestamps.has_duplicates:
        duplicate_count = int(sorted_timestamps.duplicated(keep="last").sum())
        logger.warning(
            f"Wide table contains {duplicate_count} duplicate timestamp(s); "
            + "keeping the last row per timestamp"
        )
        keep = ~sorted_timestamps.duplicated(keep="last")
        sorted_timestamps = sorted_timestamps[keep]
        sorted_values = sorted_values[keep]
    return RawSeriesPanel(
        timestamps=sorted_timestamps.to_numpy(dtype="datetime64[ns]"),
        values=np.ascontiguousarray(sorted_values, dtype=np.float32),
    )
