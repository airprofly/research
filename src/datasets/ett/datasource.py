"""ETT family data source."""

from typing import ClassVar

from src.core.registry import register_data
from src.datasets.csv_source import CSVTimeSeriesDataSource

ETT_BASE_URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/"
ETT_FILES = ("ETTh1.csv", "ETTh2.csv", "ETTm1.csv", "ETTm2.csv")


@register_data("ett")
class ETTDataSource(CSVTimeSeriesDataSource):
    """Data source for ETT family benchmarks (ETTh1/ETTh2/ETTm1/ETTm2)."""

    DOWNLOAD_URLS: ClassVar[dict[str, str]] = {
        name: ETT_BASE_URL + name for name in ETT_FILES
    }
