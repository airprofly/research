"""TSDBench task catalog and per-dataset adapters."""

from dataclasses import dataclass
from pathlib import Path

from src.config.data import TimeSeriesDataConfig
from src.data.adapters.registry import DATA_REGISTRY
from src.data.adapters.time_series import (
    TimeSeriesDataSource,
    TimeSeriesPipelineSpec,
)
from src.data.preparation.splits import ExplicitSplitSpec
from src.data.readers.base import FieldMapping, ReaderConfig, ReaderKind
from src.data.sources.base import HuggingFaceMode, HuggingFaceSourceConfig
from src.data.specs import ChannelMode, TimeFeatureFreq

TSDBENCH_REPO_ID = "stable-ai/TSDBench"
TSDBENCH_ENDPOINT = "https://hf-mirror.com"
TSDBENCH_REVISION = "main"
TSDBENCH_WINDOW_FREQ = TimeFeatureFreq.HOURLY
TSDBENCH_CHANNEL_MODE = ChannelMode.SINGLE


@dataclass(frozen=True, kw_only=True)
class TaskSpec:
    """Fixed file and column facts for one TSDBench forecasting task.

    Wide tables (HDF5) leave ``id_col`` and ``time_col`` as None; long tables
    (CSV/Parquet) set both.

    Attributes:
        data_file (str): Relative path of the target time-series file on HF.
        split_file (str): Relative path of the official splits CSV on HF.
        field (str): Target field name.
        id_col (str | None): Node id column for long files, default None.
        time_col (str | None): Timestamp column for long files, default None.
    """

    data_file: str
    split_file: str
    field: str
    id_col: str | None = None
    time_col: str | None = None

    def __post_init__(self) -> None:
        if (self.id_col is None) != (self.time_col is None):
            raise ValueError(
                "TaskSpec requires both id_col and time_col for long format, "
                + "or neither for wide format"
            )


def _reader_kind(spec: TaskSpec) -> ReaderKind:
    """Select a reader kind from a TSDBench task specification.

    Args:
        spec (TaskSpec): TSDBench task specification.

    Returns:
        ReaderKind: Reader implementation to use.
    """
    suffix = Path(spec.data_file).suffix.lower()
    if suffix in (".h5", ".hdf5"):
        return ReaderKind.HDF5_WIDE
    if suffix in (".parquet", ".pq"):
        return ReaderKind.PARQUET
    return ReaderKind.CSV


def _field_mapping(spec: TaskSpec) -> FieldMapping:
    """Build a column mapping for one TSDBench task specification.

    Args:
        spec (TaskSpec): TSDBench task specification.

    Returns:
        FieldMapping: Wide or long table column mapping.
    """
    if spec.id_col is None:
        return FieldMapping()
    return FieldMapping(
        time_column=spec.time_col,
        series_id_column=spec.id_col,
        value_column=spec.field,
    )


def _pipeline_for_task(name: str) -> TimeSeriesPipelineSpec:
    """Build the fixed pipeline specification for one TSDBench dataset.

    Args:
        name (str): Registered TSDBench dataset name.

    Returns:
        TimeSeriesPipelineSpec: Fixed acquisition, reader, mapping, split, and
        window facts for this task.
    """
    spec = TASK_SPECS[name]
    return TimeSeriesPipelineSpec(
        source=HuggingFaceSourceConfig(
            repo_id=TSDBENCH_REPO_ID,
            revision=TSDBENCH_REVISION,
            mode=HuggingFaceMode.FILES,
            files=(spec.split_file, spec.data_file),
            endpoint=TSDBENCH_ENDPOINT,
        ),
        reader=ReaderConfig(kind=_reader_kind(spec), file=spec.data_file),
        mapping=_field_mapping(spec),
        split=ExplicitSplitSpec(split_file=spec.split_file),
        freq=TSDBENCH_WINDOW_FREQ,
        channel_mode=TSDBENCH_CHANNEL_MODE,
    )


class TSDBenchDataSource(TimeSeriesDataSource):
    """Data source for one TSDBench forecasting task dataset."""

    def __init__(self, data_cfg: TimeSeriesDataConfig) -> None:
        """Initialize the TSDBench data source with its fixed task pipeline.

        Args:
            data_cfg (TimeSeriesDataConfig): Experiment-side dataset configuration.
        """
        super().__init__(data_cfg, _pipeline_for_task(data_cfg.name))


TASK_SPECS: dict[str, TaskSpec] = {
    "tsdbench_climateset_500km": TaskSpec(
        data_file="Climateset_500km/input_multimodal/time_series/climate_monthly/values.csv",
        split_file="Climateset_500km/tasks/climate_response_forecasting/splits.csv",
        field="pr",
        id_col="episode_id",
        time_col="timestamp",
    ),
    "tsdbench_largest": TaskSpec(
        data_file="LargeST/input_multimodal/time_series/traffic_flow/ca_his_2019.h5",
        split_file="LargeST/tasks/traffic_flow_forecasting/splits.csv",
        field="traffic_flow",
    ),
    "tsdbench_m5": TaskSpec(
        data_file="M5/input_multimodal/time_series/unit_sales/unit_sales.h5",
        split_file="M5/tasks/episode_unit_sales_forecasting/splits.csv",
        field="unit_sales",
    ),
    "tsdbench_metr_la": TaskSpec(
        data_file="METR-LA/input_multimodal/time_series/traffic_speed/METR-LA.h5",
        split_file="METR-LA/tasks/traffic_speed_forecasting/splits.csv",
        field="traffic_speed",
    ),
    "tsdbench_mosqlimate_dengue": TaskSpec(
        data_file="Mosqlimate_Dengue/input_multimodal/time_series/raw_cases/raw_cases.parquet",
        split_file="Mosqlimate_Dengue/tasks/cases_log_forecasting/splits.csv",
        field="raw_cases",
        id_col="node_id",
        time_col="timestamp",
    ),
    "tsdbench_sdwpf": TaskSpec(
        data_file="SDWPF/input_multimodal/time_series/sdwpf_scada/values.csv",
        split_file="SDWPF/tasks/sdwpf_power_forecasting/splits.csv",
        field="Patv",
        id_col="episode_id",
        time_col="timestamp",
    ),
    "tsdbench_store_sales": TaskSpec(
        data_file="Store_Sales/input_multimodal/time_series/sales/sales.h5",
        split_file="Store_Sales/tasks/sales_flow_forecasting/splits.csv",
        field="sales",
    ),
    "tsdbench_taxibj": TaskSpec(
        data_file="TaxiBJ/input_multimodal/time_series/inflow/inflow.h5",
        split_file="TaxiBJ/tasks/multi_step_traffic_forecasting/splits.csv",
        field="inflow",
    ),
    "tsdbench_terra": TaskSpec(
        data_file="Terra/input_multimodal/time_series/precipitation/precipitation.h5",
        split_file="Terra/tasks/precipitation_forecasting/splits.csv",
        field="precipitation",
    ),
    "tsdbench_us_covid_google": TaskSpec(
        data_file="US_Covid_Google/input_multimodal/time_series/weekly_cases_raw/weekly_cases_raw.csv",
        split_file="US_Covid_Google/tasks/weekly_cases_forecasting/splits.csv",
        field="weekly_cases_raw",
        id_col="node_id",
        time_col="week_start",
    ),
}


for _task_name in TASK_SPECS:
    DATA_REGISTRY.register(_task_name)(TSDBenchDataSource)


__all__ = [
    "TASK_SPECS",
    "TSDBenchDataSource",
]
