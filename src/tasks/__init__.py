"""Task package: Task contract and registered task implementations."""

from . import forecasting as _forecasting  # noqa: F401  # register tasks
from .base import StepOutput, Task

__all__ = ["StepOutput", "Task"]
