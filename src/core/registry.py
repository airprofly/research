"""Generic name-to-class registry."""

from collections.abc import Callable
from typing import Generic, TypeVar, cast

T = TypeVar("T")
U = TypeVar("U")


class Registry(Generic[T]):
    """Name-to-class registry with decorator registration and lookup.

    Attributes:
        kind (str): Human-readable registry kind for error messages.
    """

    def __init__(
        self,
        kind: str,
        *,
        missing_error: type[Exception] = KeyError,
    ) -> None:
        """Initialize an empty registry.

        Args:
            kind (str): Human-readable registry kind for error messages.
            missing_error (type[Exception]): Exception type raised on lookup miss,
                default KeyError.
        """
        self.kind = kind
        self._missing_error = missing_error
        self._items: dict[str, type[T]] = {}

    def register(self, name: str) -> Callable[[type[U]], type[U]]:
        """Create a class decorator registering the class under ``name``.

        Args:
            name (str): Unique registration name.

        Returns:
            Callable[[type[U]], type[U]]: Class decorator registering the class.

        Raises:
            ValueError: If ``name`` is already registered when decorating.
        """

        def decorator(cls: type[U]) -> type[U]:
            if name in self._items:
                raise ValueError(f"Duplicate {self.kind} registration: {name!r}")
            self._items[name] = cast(type[T], cls)
            return cls

        return decorator

    def get(self, name: str) -> type[T]:
        """Fetch the class registered under ``name``.

        Args:
            name (str): Registered name to look up.

        Returns:
            type[T]: Registered class.

        Raises:
            Exception: ``missing_error`` exception type if ``name`` is unknown.
        """
        if name not in self._items:
            available = ", ".join(sorted(self._items)) or "<none>"
            raise self._missing_error(f"Unknown {self.kind} {name!r}; available: {available}")
        return self._items[name]
