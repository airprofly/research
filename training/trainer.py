"""Generic training loop backed by Accelerate."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from accelerate import Accelerator
from loguru import logger
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from configs.config import Config
from datasets.base import DataSource
from tasks.base import Batch, StepOutput, Task
from training.checkpoint import save_checkpoint
from training.early_stop import EarlyStopping
from training.optim import build_optimizer, build_scheduler


@dataclass
class TrainHistory:
    """Metrics recorded per epoch.

    Attributes:
        train (list[dict[str, float]]): Aggregated training metrics per epoch.
        val (list[dict[str, float]]): Aggregated validation metrics per epoch.
    """

    train: list[dict[str, float]]
    val: list[dict[str, float]]


class BaseTrainer:
    """Drive train / validate / test loops and delegate step logic to a Task."""

    def __init__(
        self,
        cfg: Config,
        model: torch.nn.Module,
        data_source: DataSource,
        task: Task,
        output_dir: Path,
    ) -> None:
        """Set up accelerator, data loaders, optimizer, and scheduler.

        Args:
            cfg (Config): Global configuration.
            model (torch.nn.Module): Model instance.
            data_source (DataSource): Data source instance.
            task (Task): Task instance computing loss, metrics, and predictions.
            output_dir (Path): Run output directory.
        """
        self.cfg = cfg
        self.data_source = data_source
        self.task = task
        self.output_dir = Path(output_dir)
        self.checkpoint_dir = Path(cfg.paths.output.checkpoint_dir)
        self.accelerator = Accelerator(mixed_precision=self._mixed_precision(cfg))
        splits = data_source.build_splits()
        common: dict[str, object] = {
            "batch_size": cfg.data.batch_size,
            "num_workers": cfg.data.num_workers,
            "collate_fn": splits.collate_fn,
        }
        train_loader = DataLoader(splits.train, shuffle=True, **common)  # type: ignore[arg-type]
        val_loader = DataLoader(splits.val, shuffle=False, **common)  # type: ignore[arg-type]
        test_loader = DataLoader(splits.test, shuffle=False, **common)  # type: ignore[arg-type]
        optimizer = build_optimizer(model, cfg.optimizer)
        scheduler = build_scheduler(optimizer, cfg.scheduler)
        (
            self.model,
            self.optimizer,
            self.lr_scheduler,
            self.train_loader,
            self.val_loader,
            self.test_loader,
        ) = self.accelerator.prepare(
            model, optimizer, scheduler, train_loader, val_loader, test_loader
        )

    def fit(self) -> TrainHistory:
        """Run the configured number of epochs with validation and early stopping.

        Returns:
            TrainHistory: Per-epoch training and validation metrics.

        Raises:
            KeyError: If ``eval_metric`` is absent from validation metrics.
        """
        cfg = self.cfg
        stopper = EarlyStopping(
            patience=cfg.trainer.patience, mode=cfg.trainer.monitor_mode
        )
        eval_metric = cfg.trainer.eval_metric
        history = TrainHistory(train=[], val=[])
        logger.info("\n[START] Training started\n")
        for epoch in range(1, cfg.trainer.epochs + 1):
            train_metrics = self._run_train_epoch(epoch)
            val_metrics = self._run_eval_epoch(self.val_loader, "Validation")
            learning_rate = float(self.optimizer.param_groups[0]["lr"])  # type: ignore[union-attr]
            self._log_metrics("train", epoch, train_metrics, learning_rate)
            self._log_metrics("val", epoch, val_metrics, learning_rate)
            history.train.append(train_metrics)
            history.val.append(val_metrics)
            if eval_metric not in val_metrics:
                raise KeyError(
                    f"eval_metric {eval_metric!r} not in validation metrics "
                    f"{list(val_metrics)}"
                )
            self.lr_scheduler.step()
            improved = stopper.update(val_metrics[eval_metric], epoch)
            unwrapped_model = self.accelerator.unwrap_model(self.model)
            save_checkpoint(
                self.checkpoint_dir.joinpath("last.pt"),
                unwrapped_model,
                cfg,
                self.data_source.meta,
                epoch,
                stopper.best if stopper.best is not None else val_metrics[eval_metric],
            )
            if improved:
                save_checkpoint(
                    self.checkpoint_dir.joinpath("best.pt"),
                    unwrapped_model,
                    cfg,
                    self.data_source.meta,
                    epoch,
                    val_metrics[eval_metric],
                )
                logger.success(
                    f"New best {eval_metric}={val_metrics[eval_metric]:.6f} at epoch {epoch}"
                )
            if stopper.should_stop:
                logger.info(
                    f"Early stopping at epoch {epoch}; best {eval_metric}="
                    f"{stopper.best:.6f} at epoch {stopper.best_epoch}"
                )
                break
        logger.success("\n[SUCCESS] Training finished\n")
        return history

    def evaluate(self) -> dict[str, float]:
        """Evaluate the model on the test split.

        Returns:
            dict[str, float]: Aggregated test metrics.
        """
        metrics = self._run_eval_epoch(self.test_loader, "Test")
        learning_rate = float(self.optimizer.param_groups[0]["lr"])  # type: ignore[union-attr]
        self._log_metrics("test", 0, metrics, learning_rate)
        return metrics

    def _run_train_epoch(self, epoch: int) -> dict[str, float]:
        """Run one training epoch.

        Args:
            epoch (int): Current epoch index for progress display.

        Returns:
            dict[str, float]: Sample-weighted average metrics.
        """
        self.model.train()
        totals: dict[str, float] = {}
        count = 0
        progress = tqdm(self.train_loader, desc=f"Train epoch {epoch}", unit="batch")
        for batch in progress:
            with self.accelerator.accumulate(self.model):
                step_output: StepOutput = self.task.training_step(self.model, batch)
                self.accelerator.backward(step_output.loss)
                if self.cfg.trainer.grad_clip_norm > 0:
                    self.accelerator.clip_grad_norm_(
                        self.model.parameters(), self.cfg.trainer.grad_clip_norm
                    )
                self.optimizer.step()
                self.optimizer.zero_grad()
            batch_size = self._batch_size(batch)
            self._accumulate(totals, step_output, batch_size)
            count += batch_size
            progress.set_postfix(loss=f"{float(step_output.loss.detach().item()):.4f}")
        return {key: value / max(count, 1) for key, value in totals.items()}

    def _run_eval_epoch(
        self, loader: DataLoader[Dataset], description: str
    ) -> dict[str, float]:
        """Run one evaluation epoch.

        Args:
            loader (DataLoader[Dataset]): Evaluation data loader.
            description (str): Progress-bar description.

        Returns:
            dict[str, float]: Sample-weighted average metrics.
        """
        self.model.eval()
        totals: dict[str, float] = {}
        count = 0
        with torch.no_grad():
            for batch in tqdm(loader, desc=description, unit="batch"):
                step_output: StepOutput = self.task.evaluation_step(self.model, batch)
                batch_size = self._batch_size(batch)
                self._accumulate(totals, step_output, batch_size)
                count += batch_size
        return {key: value / max(count, 1) for key, value in totals.items()}

    @staticmethod
    def _mixed_precision(cfg: Config) -> Literal["fp16", "no"]:
        """Choose mixed-precision mode for the accelerate backend.

        Args:
            cfg (Config): Global configuration.

        Returns:
            Literal["fp16", "no"]: Accelerate mixed-precision setting.
        """
        if cfg.trainer.use_amp and torch.cuda.is_available():
            return "fp16"
        return "no"

    @staticmethod
    def _batch_size(batch: Batch) -> int:
        """Infer batch size from the ``x`` tensor in a batch dict.

        Args:
            batch (Batch): Batch dictionary.

        Returns:
            int: Number of samples in the batch.
        """
        return int(batch["x"].shape[0])

    @staticmethod
    def _accumulate(
        totals: dict[str, float], step_output: StepOutput, batch_size: int
    ) -> None:
        """Accumulate weighted loss and metrics into ``totals``.

        Args:
            totals (dict[str, float]): Running weighted sums keyed by metric name.
            step_output (StepOutput): Output of the current step.
            batch_size (int): Number of samples in the current batch.
        """
        loss_value = float(step_output.loss.detach().item())
        totals["loss"] = totals.get("loss", 0.0) + loss_value * batch_size
        for key, value in step_output.metrics.items():
            totals[key] = totals.get(key, 0.0) + float(value) * batch_size

    @staticmethod
    def _log_metrics(
        prefix: str, epoch: int, metrics: dict[str, float], learning_rate: float
    ) -> None:
        """Log epoch metrics via loguru.

        Args:
            prefix (str): Split label such as ``train`` or ``val``.
            epoch (int): Epoch index.
            metrics (dict[str, float]): Aggregated metrics.
            learning_rate (float): Current learning rate.
        """
        parts = " ".join(f"{key}={value:.6f}" for key, value in metrics.items())
        logger.info(
            f"[{prefix}] epoch {epoch}: {parts} learning_rate={learning_rate:.6g}"
        )
