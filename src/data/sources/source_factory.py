"""Factory for raw data source implementations."""

from .base import (
    HttpSourceConfig,
    HuggingFaceSourceConfig,
    SourceConfig,
)
from .http import HttpSource
from .huggingface import HuggingFaceSource

RawSource = HttpSource | HuggingFaceSource


def build_source(cfg: SourceConfig) -> RawSource:
    """Build a raw source implementation from configuration.

    Args:
        cfg (SourceConfig): Concrete source configuration.

    Returns:
        RawSource: Source implementation.

    Raises:
        ValueError: If the source configuration type is unsupported.
    """
    if isinstance(cfg, HttpSourceConfig):
        return HttpSource(cfg)
    if isinstance(cfg, HuggingFaceSourceConfig):
        return HuggingFaceSource(cfg)
    raise ValueError(f"Unsupported source config: {type(cfg).__name__}")


__all__ = ["RawSource", "build_source"]
