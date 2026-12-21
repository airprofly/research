"""Weather benchmark dataset adapter."""

from src.config.data import TimeSeriesDataConfig
from src.data.adapters.registry import DATA_REGISTRY
from src.data.adapters.time_series import (
    TimeSeriesDataSource,
    TimeSeriesPipelineSpec,
)
from src.data.preparation.splits import RatioSplitSpec
from src.data.readers.base import FieldMapping, ReaderConfig, ReaderKind
from src.data.sources.base import HuggingFaceMode, HuggingFaceSourceConfig
from src.data.specs import ChannelMode, TimeFeatureFreq

_WEATHER_PIPELINE = TimeSeriesPipelineSpec(
    source=HuggingFaceSourceConfig(
        repo_id="thuml/Time-Series-Library",
        revision="main",
        mode=HuggingFaceMode.FILES,
        files=("weather/weather.csv",),
    ),
    reader=ReaderConfig(kind=ReaderKind.CSV, file="weather/weather.csv"),
    mapping=FieldMapping(time_column="date"),
    split=RatioSplitSpec(train_ratio=0.7, val_ratio=0.1),
    freq=TimeFeatureFreq.MINUTE,
    channel_mode=ChannelMode.ALL,
)


@DATA_REGISTRY.register("weather")
class WeatherDataSource(TimeSeriesDataSource):
    """Data source for the Weather benchmark dataset."""

    def __init__(self, data_cfg: TimeSeriesDataConfig) -> None:
        """Initialize the Weather data source from experiment configuration.

        Args:
            data_cfg (TimeSeriesDataConfig): Weather experiment configuration.
        """
        super().__init__(data_cfg, _WEATHER_PIPELINE)
