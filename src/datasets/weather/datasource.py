"""Weather benchmark data source."""

from src.core.registry import register_data
from src.datasets.csv_source import CSVTimeSeriesDataSource


@register_data("weather")
class WeatherDataSource(CSVTimeSeriesDataSource):
    """Data source for the Weather benchmark dataset."""

    def _split_borders(self, num_timesteps: int) -> tuple[int, int, int]:
        """Use official Weather 70/10/20 split borders.

        Args:
            num_timesteps (int): Total number of timesteps in the series.

        Returns:
            tuple[int, int, int]: Exclusive slice end indices for train, val, test.
        """
        return int(num_timesteps * 0.7), int(num_timesteps * 0.8), num_timesteps
