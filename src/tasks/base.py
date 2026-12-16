"""Task contract binding data, model, loss, metrics, and inference."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, TypeAlias

import torch
from torch import nn

from configs.config import TaskConfig
from src.datasets.base import DataSource

Batch: TypeAlias = dict[str, torch.Tensor]


@dataclass
class StepOutput:
    """Loss and scalar metrics produced by one training or evaluation step.

    Attributes:
        loss (torch.Tensor): Scalar loss tensor used for backpropagation.
        metrics (dict[str, float]): Scalar metric values for this batch.
    """

    loss: torch.Tensor
    metrics: dict[str, float]


class Task(ABC):
    """Abstract base for tasks such as forecasting, diffusion, or VLM generation."""

    def __init__(self, task_cfg: TaskConfig, data_source: DataSource) -> None:
        """Store task configuration and the data source used for transforms.

        Args:
            task_cfg (TaskConfig): Concrete task configuration dataclass.
            data_source (DataSource): Data source providing inverse transforms.
        """
        self.task_cfg = task_cfg
        self.data_source = data_source

    @abstractmethod
    def training_step(self, model: nn.Module, batch: Batch) -> StepOutput:
        """Compute loss and metrics for one training batch.

        Args:
            model (nn.Module): Model being trained.
            batch (Batch): Batch dictionary from the data loader.

        Returns:
            StepOutput: Loss tensor and scalar metrics.
        """

    @abstractmethod
    def evaluation_step(self, model: nn.Module, batch: Batch) -> StepOutput:
        """Compute loss and metrics for one evaluation batch.

        Args:
            model (nn.Module): Model being evaluated.
            batch (Batch): Batch dictionary from the data loader.

        Returns:
            StepOutput: Loss tensor and scalar metrics.
        """

    @abstractmethod
    def predict(self, model: nn.Module, batch: Batch) -> Mapping[str, Any]:
        """Run inference on one batch and return predictions with metrics.

        Args:
            model (nn.Module): Model used for inference.
            batch (Batch): Batch dictionary from the data loader.

        Returns:
            Mapping[str, Any]: Prediction outputs and metrics.
        """
