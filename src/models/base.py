"""Base class for all models consuming multimodal batches."""

from abc import ABC, abstractmethod

from torch import nn

from src.data.samples import MultimodalBatch


class BaseModel(nn.Module, ABC):
    """Base class for models that consume a ``MultimodalBatch``."""

    @abstractmethod
    def forward(self, batch: MultimodalBatch) -> object:
        """Compute model outputs for one multimodal batch.

        Args:
            batch (MultimodalBatch): Input batch.

        Returns:
            object: Task-specific model output.
        """
