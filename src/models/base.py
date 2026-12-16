"""Base class for all models; forward signatures are task-defined."""

from abc import ABC

from torch import nn


class BaseModel(nn.Module, ABC):
    """Base class for all models in the framework."""
