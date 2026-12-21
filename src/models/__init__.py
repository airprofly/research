"""Model package: BaseModel contract, shared layers, registered models."""

from .base import BaseModel
from .forecasting.patchtst.model import PatchTST
from .registry import MODEL_REGISTRY, build_model

__all__ = ["MODEL_REGISTRY", "BaseModel", "PatchTST", "build_model"]
