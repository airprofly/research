"""Supervised forecasting task."""

from collections.abc import Mapping
from typing import NamedTuple, cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from src.config.task import ForecastingTaskConfig
from src.data.base import DataSource
from src.data.samples import MultimodalBatch
from src.data.specs import TIME_SERIES_MODALITY, TIME_SERIES_TARGET_Y
from src.metrics import compute_metrics
from src.models.forecasting.contracts import ForecastOutput
from src.tasks.base import StepOutput, Task
from src.tasks.registry import TASK_REGISTRY


class ForecastPrediction(NamedTuple):
    """Forecasting task inference output for one batch.

    Attributes:
        pred (NDArray[np.floating]): Inverse-transformed predictions for export.
        metrics (Mapping[str, torch.Tensor]): Scalar metric tensors on device.
    """

    pred: NDArray[np.floating]
    metrics: Mapping[str, torch.Tensor]


@TASK_REGISTRY.register("forecasting")
class ForecastingTask(Task[MultimodalBatch, ForecastPrediction]):
    """Forecast task computing loss and metrics in the standardized space."""

    def __init__(self, task_cfg: ForecastingTaskConfig, data_source: DataSource) -> None:
        """Initialize the forecasting task.

        Args:
            task_cfg (ForecastingTaskConfig): Forecasting task configuration.
            data_source (DataSource): Data source providing inverse transforms.
        """
        super().__init__(task_cfg, data_source)
        self.task_cfg: ForecastingTaskConfig = task_cfg

    def metric_names(self) -> tuple[str, ...]:
        """Return metric names configured for this forecasting task.

        Returns:
            tuple[str, ...]: Configured metrics as plain strings.
        """
        return tuple(str(metric) for metric in self.task_cfg.metrics)

    def batch_size(self, batch: MultimodalBatch) -> int:
        """Return the number of samples in a forecasting batch.

        Args:
            batch (MultimodalBatch): Batch from the data loader.

        Returns:
            int: Batch size.
        """
        return batch.batch_size

    def training_step(self, model: nn.Module, batch: MultimodalBatch) -> StepOutput:
        """Compute loss and metrics for one training batch.

        Args:
            model (nn.Module): Model being trained.
            batch (MultimodalBatch): Multimodal forecasting batch.

        Returns:
            StepOutput: Loss tensor with empty metrics for the training step.
        """
        pred, target = self._forward(model, batch)
        return StepOutput(loss=self._compute_loss(pred, target), metrics={})

    def evaluation_step(self, model: nn.Module, batch: MultimodalBatch) -> StepOutput:
        """Compute loss and metrics for one evaluation batch.

        Args:
            model (nn.Module): Model being evaluated.
            batch (MultimodalBatch): Multimodal forecasting batch.

        Returns:
            StepOutput: Loss tensor and scalar metric tensors.
        """
        pred, target = self._forward(model, batch)
        pred = pred.detach()
        target = target.detach()
        names = list(dict.fromkeys([self.task_cfg.loss, *self.task_cfg.metrics]))
        values = compute_metrics(pred, target, names)
        metrics = {str(metric): values[str(metric)] for metric in self.task_cfg.metrics}
        return StepOutput(loss=values[str(self.task_cfg.loss)], metrics=metrics)

    def predict(self, model: nn.Module, batch: MultimodalBatch) -> ForecastPrediction:
        """Run inference and return inverse-transformed predictions and metrics.

        Args:
            model (nn.Module): Model used for inference.
            batch (MultimodalBatch): Multimodal forecasting batch.

        Returns:
            ForecastPrediction: Predictions and metric tensors for this batch.
        """
        pred, target = self._forward(model, batch)
        metrics = compute_metrics(pred.detach(), target.detach(), self.task_cfg.metrics)
        pred_np = self._to_numpy(pred)
        return ForecastPrediction(
            pred=self.data_source.inverse_transform(TIME_SERIES_MODALITY, pred_np),
            metrics=metrics,
        )

    def _compute_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute the configured loss tensor.

        Args:
            pred (torch.Tensor): Predictions of shape ``[Batch, PredLen, Channels]``.
            target (torch.Tensor): Ground truth with the same shape.

        Returns:
            torch.Tensor: Scalar loss tensor.
        """
        return compute_metrics(pred, target, [self.task_cfg.loss])[str(self.task_cfg.loss)]

    @staticmethod
    def _to_numpy(tensor: torch.Tensor) -> NDArray[np.floating]:
        """Convert a tensor to a float numpy array without scaling changes.

        Args:
            tensor (torch.Tensor): Tensor to convert.

        Returns:
            NDArray[np.floating]: Numpy array on CPU.
        """
        return tensor.detach().float().cpu().numpy()

    @staticmethod
    def _target_from_batch(batch: MultimodalBatch) -> torch.Tensor:
        """Extract time-series targets from a multimodal batch.

        Args:
            batch (MultimodalBatch): Multimodal batch.

        Returns:
            torch.Tensor: Target tensor ``y``.

        Raises:
            ValueError: If the target modality or field is missing.
        """
        modality_targets = batch.targets.get(TIME_SERIES_MODALITY)
        if modality_targets is None or TIME_SERIES_TARGET_Y not in modality_targets:
            raise ValueError(
                "ForecastingTask requires "
                + f"targets[{TIME_SERIES_MODALITY.value!r}][{TIME_SERIES_TARGET_Y!r}] in the batch"
            )
        return modality_targets[TIME_SERIES_TARGET_Y]

    def _forward(
        self, model: nn.Module, batch: MultimodalBatch
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the forward pass for one batch.

        Args:
            model (nn.Module): Model to run.
            batch (MultimodalBatch): Multimodal forecasting batch.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Predictions and target tensors.
        """
        output = cast(ForecastOutput, model(batch))
        return output.pred, self._target_from_batch(batch)
