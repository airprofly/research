"""Registries and builders for data sources, models, and tasks."""

from collections.abc import Callable
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from torch import nn

    from configs.config import Config
    from src.datasets.base import DataMeta, DataSource
    from src.tasks.base import Task

T = TypeVar("T")

_DATA_REGISTRY: dict[str, type] = {}
_MODEL_REGISTRY: dict[str, type] = {}
_TASK_REGISTRY: dict[str, type] = {}


def _register(
    registry: dict[str, type], kind: str, name: str
) -> Callable[[type[T]], type[T]]:
    """Create a decorator registering a class under ``name``.

    Args:
        registry (dict[str, type]): Target registry dictionary.
        kind (str): Human-readable registry kind for error messages.
        name (str): Unique registration name.

    Returns:
        Callable[[type[T]], type[T]]: Class decorator that registers the class.
    """

    def decorator(cls: type[T]) -> type[T]:
        if name in registry:
            raise ValueError(f"Duplicate {kind} registration: {name!r}")
        registry[name] = cls
        return cls

    return decorator


def register_data(name: str) -> Callable[[type[T]], type[T]]:
    """Register a data-source class under ``name``.

    Args:
        name (str): Registration name matching ``data.name`` in config.

    Returns:
        Callable[[type[T]], type[T]]: Class decorator.
    """
    return _register(_DATA_REGISTRY, "data", name)


def register_model(name: str) -> Callable[[type[T]], type[T]]:
    """Register a model class under ``name``.

    Args:
        name (str): Registration name matching ``model.name`` in config.

    Returns:
        Callable[[type[T]], type[T]]: Class decorator.
    """
    return _register(_MODEL_REGISTRY, "model", name)


def register_task(name: str) -> Callable[[type[T]], type[T]]:
    """Register a task class under ``name``.

    Args:
        name (str): Registration name matching ``task.name`` in config.

    Returns:
        Callable[[type[T]], type[T]]: Class decorator.
    """
    return _register(_TASK_REGISTRY, "task", name)


def _lookup(registry: dict[str, type], kind: str, name: str) -> type:
    """Fetch a registered class or raise KeyError listing available names.

    Args:
        registry (dict[str, type]): Registry dictionary to search.
        kind (str): Human-readable registry kind for error messages.
        name (str): Registered name to look up.

    Returns:
        type: Registered class.

    Raises:
        KeyError: If ``name`` is not registered.
    """
    if name not in registry:
        available = ", ".join(sorted(registry)) or "<none>"
        raise KeyError(f"Unregistered {kind} {name!r}; available: {available}")
    return registry[name]


def build_data(cfg: "Config") -> "DataSource":
    """Instantiate the configured data source.

    Args:
        cfg (Config): Global configuration.

    Returns:
        DataSource: Instantiated data source.
    """
    cls = _lookup(_DATA_REGISTRY, "data", cfg.data.name)
    return cls(cfg.data, cfg.paths)


def build_model(cfg: "Config", meta: "DataMeta") -> "nn.Module":
    """Instantiate the configured model with model config and data meta.

    Args:
        cfg (Config): Global configuration.
        meta (DataMeta): Dataset metadata.

    Returns:
        nn.Module: Instantiated model.
    """
    cls = _lookup(_MODEL_REGISTRY, "model", cfg.model.name)
    return cls(cfg.model, meta)


def build_task(cfg: "Config", data_source: "DataSource") -> "Task":
    """Instantiate the configured task with task config and data source.

    Args:
        cfg (Config): Global configuration.
        data_source (DataSource): Instantiated data source.

    Returns:
        Task: Instantiated task.
    """
    cls = _lookup(_TASK_REGISTRY, "task", cfg.task.name)
    return cls(cfg.task, data_source)
