"""ETT family data source."""

from core.registry import register_data
from datasets.ts.csv_ts import CSVTimeSeriesDataSource


@register_data("ett")
class ETTDataSource(CSVTimeSeriesDataSource):
    """Data source for ETT family benchmarks (ETTh1/ETTh2/ETTm1/ETTm2)."""
