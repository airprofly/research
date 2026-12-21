"""Dataset adapter registry and builder."""

from src.config.data import DataConfig
from src.core.registry import Registry
from src.data.base import DataSource

DATA_REGISTRY: Registry[DataSource] = Registry("data source", missing_error=ValueError)


def build_data(data_cfg: DataConfig) -> DataSource:
    """Instantiate the configured dataset adapter.

    Args:
        data_cfg (DataConfig): Dataset configuration.

    Returns:
        DataSource: Instantiated dataset adapter.

    Raises:
        ValueError: If the adapter name is not registered.
    """
    adapter_cls = DATA_REGISTRY.get(data_cfg.name)
    return adapter_cls(data_cfg)
