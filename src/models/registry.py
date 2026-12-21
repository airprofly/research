"""Registry and builder for model implementations."""

from typing import TYPE_CHECKING

from src.core.registry import Registry

if TYPE_CHECKING:
    from src.config.model import ModelConfig
    from src.data.specs import DataSpec
    from src.models.base import BaseModel

MODEL_REGISTRY: Registry["BaseModel"] = Registry("model")


def build_model(model_cfg: "ModelConfig", data_spec: "DataSpec") -> "BaseModel":
    """Instantiate the configured model.

    Args:
        model_cfg (ModelConfig): Model configuration.
        data_spec (DataSpec): Dataset modality descriptors.

    Returns:
        BaseModel: Instantiated model.
    """
    cls = MODEL_REGISTRY.get(model_cfg.name)
    return cls(model_cfg, data_spec)
