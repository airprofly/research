"""Task configurations and their config parser."""

from dataclasses import dataclass, field
from typing import Any, Literal

from dacite import Config as DaciteConfig
from dacite import from_dict

from src.core.registry import Registry

from .common import MetricType


@dataclass(frozen=True, kw_only=True)
class TaskConfig:
    """Base class for task configurations.

    Attributes:
        name (str): Registered task name.
    """

    name: str = ""


TASK_CONFIG_REGISTRY: Registry[TaskConfig] = Registry("task", missing_error=ValueError)


@TASK_CONFIG_REGISTRY.register("forecasting")
@dataclass(frozen=True, kw_only=True)
class ForecastingTaskConfig(TaskConfig):
    """Configuration for the supervised forecasting task.

    Attributes:
        name (str): Registered task name, fixed to ``forecasting``.
        loss (MetricType): Training loss name, default ``MetricType.MSE``:
            - ``MetricType.MSE`` (``mse``): mean squared error;
            - ``MetricType.MAE`` (``mae``): mean absolute error.
        metrics (list[MetricType]): Metrics computed in standardized space:
            - ``MetricType.MSE`` (``mse``): mean squared error;
            - ``MetricType.MAE`` (``mae``): mean absolute error.
    """

    name: Literal["forecasting"] = "forecasting"
    loss: MetricType = MetricType.MSE
    metrics: list[MetricType] = field(default_factory=lambda: [MetricType.MSE, MetricType.MAE])


def parse_task_config(task_dict: dict[str, Any]) -> TaskConfig:
    """Resolve a task configuration dict into its concrete dataclass.

    Args:
        task_dict (dict[str, Any]): Raw task section mapping.

    Returns:
        TaskConfig: Concrete task configuration instance.

    Raises:
        ValueError: If the task name is missing or not registered.
    """
    raw_name = task_dict.get("name")
    if not raw_name:
        raise ValueError("Task config missing required 'name' field")
    config_cls = TASK_CONFIG_REGISTRY.get(str(raw_name))
    return from_dict(config_cls, task_dict, DaciteConfig(cast=[MetricType]))
