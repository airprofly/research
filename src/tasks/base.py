"""Task contract binding data, model, loss, metrics, and inference."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Generic, TypeVar

import torch
from torch import nn

if TYPE_CHECKING:
    from src.config.task import TaskConfig
    from src.data.base import DataSource

BatchT = TypeVar("BatchT")
PredictionT = TypeVar("PredictionT")


@dataclass
class StepOutput:
    """Loss and scalar metrics produced by one training or evaluation step.

    Attributes:
        loss (torch.Tensor): Scalar loss tensor used for backpropagation.
        metrics (Mapping[str, torch.Tensor]): Scalar metric tensors for this batch.
    """

    loss: torch.Tensor
    metrics: Mapping[str, torch.Tensor]


class Task(ABC, Generic[BatchT, PredictionT]):
    """Abstract base for tasks such as forecasting, diffusion, or VLM generation."""

    def __init__(self, task_cfg: TaskConfig, data_source: DataSource) -> None:
        """Store task configuration and the data source used for inverse transforms.

        Args:
            task_cfg (TaskConfig): Concrete task configuration dataclass.
            data_source (DataSource): Data source providing inverse transforms.
        """
        self.task_cfg = task_cfg
        self.data_source = data_source

    @abstractmethod
    def metric_names(self) -> tuple[str, ...]:
        """Return the scalar metric names emitted by this task.

        Returns:
            tuple[str, ...]: Metric names matching keys in ``StepOutput.metrics``.
        """

    @abstractmethod
    def batch_size(self, batch: BatchT) -> int:
        """Return the number of samples in a batch.

        Args:
            batch (BatchT): Batch produced by the data loader.

        Returns:
            int: Number of samples in the batch.
        """

    @abstractmethod
    def training_step(self, model: nn.Module, batch: BatchT) -> StepOutput:
        """Compute loss and metrics for one training batch.

        Args:
            model (nn.Module): Model being trained.
            batch (BatchT): Batch from the data loader.

        Returns:
            StepOutput: Loss tensor and scalar metrics.
        """

    @abstractmethod
    def evaluation_step(self, model: nn.Module, batch: BatchT) -> StepOutput:
        """Compute loss and metrics for one evaluation batch.

        Args:
            model (nn.Module): Model being evaluated.
            batch (BatchT): Batch from the data loader.

        Returns:
            StepOutput: Loss tensor and scalar metrics.
        """

    @abstractmethod
    def predict(self, model: nn.Module, batch: BatchT) -> PredictionT:
        """Run inference on one batch and return predictions with metrics.

        Args:
            model (nn.Module): Model used for inference.
            batch (BatchT): Batch from the data loader.

        Returns:
            PredictionT: Prediction outputs and metrics.
        """
