"""ETT dataset adapter."""

from src.config.data import TimeSeriesDataConfig
from src.data.adapters.registry import DATA_REGISTRY
from src.data.adapters.time_series import (
    TimeSeriesDataSource,
    TimeSeriesPipelineSpec,
)
from src.data.preparation.splits import FixedSplitSpec
from src.data.readers.base import FieldMapping, ReaderConfig, ReaderKind
from src.data.sources.base import HuggingFaceMode, HuggingFaceSourceConfig
from src.data.specs import ChannelMode, TimeFeatureFreq

_ETT_PIPELINE = TimeSeriesPipelineSpec(
    source=HuggingFaceSourceConfig(
        repo_id="thuml/Time-Series-Library",
        revision="main",
        mode=HuggingFaceMode.FILES,
        files=("ETT-small/ETTh1.csv",),
        endpoint="https://hf-mirror.com",
    ),
    reader=ReaderConfig(kind=ReaderKind.CSV, file="ETT-small/ETTh1.csv"),
    mapping=FieldMapping(
        time_column="date",
        value_columns=("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"),
    ),
    split=FixedSplitSpec(train_end=8640, val_end=11520, test_end=14400),
    freq=TimeFeatureFreq.HOURLY,
    channel_mode=ChannelMode.ALL,
)


@DATA_REGISTRY.register("ett")
class ETTDataSource(TimeSeriesDataSource):
    """Data source for ETT family benchmarks."""

    def __init__(self, data_cfg: TimeSeriesDataConfig) -> None:
        """Initialize the ETT data source from experiment configuration.

        Args:
            data_cfg (TimeSeriesDataConfig): ETT experiment configuration.
        """
        super().__init__(data_cfg, _ETT_PIPELINE)
