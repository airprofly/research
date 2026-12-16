"""Supervised forecasting task."""

from typing import TypedDict

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from configs.config import ForecastingTaskConfig
from src.core.registry import register_task
from src.datasets.base import DataSource
from src.metrics.ts import compute_metrics
from src.tasks.base import Batch, StepOutput, Task

REQUIRED_KEYS = ("x", "x_mark", "y")


class ForecastPrediction(TypedDict):
    """Prediction output of the forecasting task on one batch.

    Attributes:
        pred (NDArray[np.floating]): Inverse-transformed predictions for export.
        target (NDArray[np.floating]): Inverse-transformed ground truth for export.
        metrics (dict[str, float]): Metric values on this batch.
    """

    pred: NDArray[np.floating]
    target: NDArray[np.floating]
    metrics: dict[str, float]


@register_task("forecasting")
class ForecastingTask(Task):
    """Forecast task computing loss and metrics in the standardized space."""

    def __init__(
        self, task_cfg: ForecastingTaskConfig, data_source: DataSource
    ) -> None:
        """Initialize the forecasting task.

        Args:
            task_cfg (ForecastingTaskConfig): Forecasting task configuration.
            data_source (DataSource): Data source providing inverse transforms.
        """
        super().__init__(task_cfg, data_source)
        self.task_cfg: ForecastingTaskConfig = task_cfg

    def training_step(self, model: nn.Module, batch: Batch) -> StepOutput:
        """Compute loss and metrics for one training batch.

        Args:
            model (nn.Module): Model being trained.
            batch (Batch): Batch with ``x``, ``x_mark``, and ``y``.

        Returns:
            StepOutput: Loss tensor and scalar metrics.
        """
        step_output, _, _ = self._forward_and_score(model, batch)
        return step_output

    def evaluation_step(self, model: nn.Module, batch: Batch) -> StepOutput:
        """Compute loss and metrics for one evaluation batch.

        Args:
            model (nn.Module): Model being evaluated.
            batch (Batch): Batch with ``x``, ``x_mark``, and ``y``.

        Returns:
            StepOutput: Loss tensor and scalar metrics.
        """
        step_output, _, _ = self._forward_and_score(model, batch)
        return step_output

    def predict(self, model: nn.Module, batch: Batch) -> ForecastPrediction:
        """Run inference and return inverse-transformed predictions and metrics.

        Args:
            model (nn.Module): Model used for inference.
            batch (Batch): Batch with ``x``, ``x_mark``, and ``y``.

        Returns:
            ForecastPrediction: Predictions, targets, and metrics for this batch.
        """
        step_output, pred_np, target_np = self._forward_and_score(model, batch)
        return {"pred": pred_np, "target": target_np, "metrics": step_output.metrics}

    def _compute_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute the configured loss tensor.

        Args:
            pred (torch.Tensor): Predictions of shape ``[Batch, PredLen, Channels]``.
            target (torch.Tensor): Ground truth with the same shape.

        Returns:
            torch.Tensor: Scalar loss tensor.

        Raises:
            ValueError: If the configured loss name is unsupported.
        """
        loss_name = self.task_cfg.loss
        if loss_name == "mse":
            return torch.mean((pred - target) ** 2)
        if loss_name == "mae":
            return torch.mean(torch.abs(pred - target))
        raise ValueError(f"Unknown loss {loss_name!r}; available: mse, mae")

    def _check_keys(self, batch: Batch) -> None:
        """Raise KeyError when the batch misses keys required by this task.

        Args:
            batch (Batch): Batch dictionary to validate.

        Raises:
            KeyError: If any required key is missing.
        """
        missing = [key for key in REQUIRED_KEYS if key not in batch]
        if missing:
            raise KeyError(
                f"ForecastingTask requires keys {REQUIRED_KEYS}; missing: {missing}"
            )

    @staticmethod
    def _to_numpy(tensor: torch.Tensor) -> NDArray[np.floating]:
        """Convert a tensor to a float numpy array without scaling changes.

        Args:
            tensor (torch.Tensor): Tensor to convert.

        Returns:
            NDArray[np.floating]: Numpy array on CPU.
        """
        return tensor.detach().float().cpu().numpy()

    def _inverse(self, array: NDArray[np.floating]) -> NDArray[np.floating]:
        """Invert dataset scaling for exported predictions.

        Args:
            array (NDArray[np.floating]): Array in standardized space.

        Returns:
            NDArray[np.floating]: Array in original scale.
        """
        return self.data_source.inverse_transform(array)

    def _forward_and_score(
        self, model: nn.Module, batch: Batch
    ) -> tuple[StepOutput, NDArray[np.floating], NDArray[np.floating]]:
        """Run forward pass, loss, and standardized-space metrics for one batch.

        Args:
            model (nn.Module): Model to run.
            batch (Batch): Batch dictionary.

        Returns:
            tuple[StepOutput, NDArray[np.floating], NDArray[np.floating]]: Step
            output, standardized predictions, and standardized targets.

        Raises:
            KeyError: If required batch keys or model output ``pred`` are missing.
        """
        self._check_keys(batch)
        output = model(batch)
        if "pred" not in output:
            raise KeyError("Model output must contain key 'pred'")
        pred = output["pred"]
        target = batch["y"]
        loss = self._compute_loss(pred, target)
        pred_np = self._to_numpy(pred)
        target_np = self._to_numpy(target)
        metrics = compute_metrics(pred_np, target_np, self.task_cfg.metrics)
        return StepOutput(loss=loss, metrics=metrics), pred_np, target_np
