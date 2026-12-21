"""Task package: Task contract and registered task implementations."""

from .base import StepOutput, Task
from .forecasting import ForecastingTask
from .registry import TASK_REGISTRY, build_task

__all__ = ["TASK_REGISTRY", "ForecastingTask", "StepOutput", "Task", "build_task"]
