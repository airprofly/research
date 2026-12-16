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

    def _split_borders(self, num_timesteps: int) -> tuple[int, int, int]:
        """Use official ETT 12/4/4-month split borders.

        Args:
            num_timesteps (int): Total number of timesteps in the series.

        Returns:
            tuple[int, int, int]: Exclusive slice end indices for train, val, test.
        """
        points_per_day = 24 if self.data_cfg.freq == "h" else 24 * 6
        month = 30 * points_per_day
        return 12 * month, 16 * month, 20 * month
