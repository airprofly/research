"""Model configurations and their config parser."""

from dataclasses import dataclass
from typing import Any, Literal

from dacite import from_dict

from src.core.registry import Registry


@dataclass(frozen=True, kw_only=True)
class ModelConfig:
    """Base class for model configurations.

    Attributes:
        name (str): Registered model name.
    """

    name: str = ""

    def checkpoint_tags(self) -> list[str]:
        """Return self-describing tags included in checkpoint filenames.

        Returns:
            list[str]: Model-specific identifier tags, empty by default.
        """
        return []


MODEL_CONFIG_REGISTRY: Registry[ModelConfig] = Registry("model", missing_error=ValueError)


@MODEL_CONFIG_REGISTRY.register("patchtst")
@dataclass(frozen=True, kw_only=True)
class PatchTSTConfig(ModelConfig):
    """Configuration for the PatchTST model.

    Attributes:
        name (str): Registered model name, fixed to ``patchtst``.
        patch_len (int): Patch length, default 16.
        patch_stride (int): Patch stride, default 8.
        hidden_dim (int): Transformer hidden dimension, default 128.
        num_heads (int): Number of attention heads, default 16.
        num_layers (int): Number of encoder layers, default 3.
        ff_hidden_dim (int): Feed-forward hidden dimension, default 256.
        encoder_dropout (float): Dropout probability for the patch embedding and
            transformer encoder layers, default 0.2.
        prediction_head_dropout (float): Dropout probability inside the prediction
            head, default 0.0.
        use_revin (bool): Whether to apply RevIN instance normalization, default True.
        revin_affine (bool): Whether RevIN learns affine weight and bias, default False;
            effective only when ``use_revin`` is True.
        channel_independent (bool): Whether channels share weights independently, default True.
    """

    name: Literal["patchtst"] = "patchtst"
    patch_len: int = 16
    patch_stride: int = 8
    hidden_dim: int = 128
    num_heads: int = 16
    num_layers: int = 3
    ff_hidden_dim: int = 256
    encoder_dropout: float = 0.2
    prediction_head_dropout: float = 0.0
    use_revin: bool = True
    revin_affine: bool = False
    channel_independent: bool = True

    def checkpoint_tags(self) -> list[str]:
        """Return size tags included in checkpoint filenames.

        Returns:
            list[str]: Hidden dimension, layer count, and head count tags.
        """
        return [
            f"hidden{self.hidden_dim}",
            f"layers{self.num_layers}",
            f"heads{self.num_heads}",
        ]


def parse_model_config(model_dict: dict[str, Any]) -> ModelConfig:
    """Resolve a model configuration dict into its concrete dataclass.

    Args:
        model_dict (dict[str, Any]): Raw model section mapping.

    Returns:
        ModelConfig: Concrete model configuration instance.

    Raises:
        ValueError: If the model name is missing or not registered.
    """
    raw_name = model_dict.get("name")
    if not raw_name:
        raise ValueError("Model config missing required 'name' field")
    config_cls = MODEL_CONFIG_REGISTRY.get(str(raw_name))
    return from_dict(config_cls, model_dict)
