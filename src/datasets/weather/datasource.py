"""Weather benchmark data source."""

from src.core.registry import register_data
from src.datasets.csv_source import CSVTimeSeriesDataSource


@register_data("weather")
class WeatherDataSource(CSVTimeSeriesDataSource):
    """Data source for the Weather benchmark dataset."""
