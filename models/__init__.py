"""Model package: BaseModel contract, shared layers, registered models."""

from . import layers  # noqa: F401
from .base import BaseModel
from .forecasting import patchtst as _patchtst  # noqa: F401  # register models

__all__ = ["BaseModel"]
