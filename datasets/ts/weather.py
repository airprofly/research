"""Weather benchmark data source."""

from core.registry import register_data
from datasets.ts.csv_ts import CSVTimeSeriesDataSource


@register_data("weather")
class WeatherDataSource(CSVTimeSeriesDataSource):
    """Data source for the Weather benchmark dataset."""
