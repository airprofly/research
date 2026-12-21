"""Registry and builder for task implementations."""

from typing import TYPE_CHECKING

from src.core.registry import Registry

if TYPE_CHECKING:
    from src.config.task import TaskConfig
    from src.data.base import DataSource
    from src.tasks.base import Task

TASK_REGISTRY: Registry["Task"] = Registry("task")


def build_task(task_cfg: "TaskConfig", data_source: "DataSource") -> "Task":
    """Instantiate the configured task.

    Args:
        task_cfg (TaskConfig): Task configuration.
        data_source (DataSource): Instantiated data source.

    Returns:
        Task: Instantiated task.
    """
    cls = TASK_REGISTRY.get(task_cfg.name)
    return cls(task_cfg, data_source)
