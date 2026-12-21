"""Generic training loop backed by Accelerate."""

import time
from collections.abc import Callable, Sized
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Generic, Literal, cast

import torch
from accelerate import Accelerator
from accelerate.utils import DataLoaderConfiguration, send_to_device
from loguru import logger
from torch.utils.data import DataLoader, Dataset, IterableDataset, Subset
from tqdm import tqdm

from src.config import Config
from src.core.seed import capture_rng_state, restore_rng_state
from src.data.base import DataSource
from src.tasks.base import BatchT, PredictionT, StepOutput, Task
from src.training.checkpoint import (
    CheckpointMetadata,
    LoadedCheckpoint,
    TrainingState,
    checkpoint_filename,
    save_checkpoint,
)
from src.training.early_stop import EarlyStopping
from src.training.metric_accumulator import MetricAccumulator
from src.training.optim import build_optimizer, build_scheduler


@dataclass
class TrainHistory:
    """Metrics recorded per epoch.

    Attributes:
        train (list[dict[str, float]]): Aggregated training metrics per epoch.
        val (list[dict[str, float]]): Aggregated validation metrics per epoch.
    """

    train: list[dict[str, float]]
    val: list[dict[str, float]]


class BaseTrainer(Generic[BatchT, PredictionT]):
    """Drive train / validate / test loops and delegate step logic to a Task."""

    _PROGRESS_POSTFIX_INTERVAL: ClassVar[int] = 50

    def __init__(
        self,
        cfg: Config,
        model: torch.nn.Module,
        data_source: DataSource[Any, Any],
        task: Task[BatchT, PredictionT],
        output_dir: Path,
        resume_checkpoint: LoadedCheckpoint | None = None,
    ) -> None:
        """Set up accelerator, data loaders, optimizer, and scheduler.

        Args:
            cfg (Config): Global configuration.
            model (torch.nn.Module): Model instance.
            data_source (DataSource[DataConfig, BatchT]): Data source instance.
            task (Task[BatchT, PredictionT]): Task instance computing loss, metrics,
                and predictions.
            output_dir (Path): Run output directory.
            resume_checkpoint (LoadedCheckpoint | None): Optional checkpoint
                carrying full training state for resume.
        """
        self.cfg = cfg
        self.data_source = data_source
        self.task = task
        self.output_dir = Path(output_dir)
        self.checkpoint_dir = Path(cfg.paths.output.checkpoint_dir)
        self._resume_checkpoint = resume_checkpoint
        self.accelerator = Accelerator(
            mixed_precision=self._mixed_precision(cfg),
            gradient_accumulation_steps=cfg.trainer.gradient_accumulation_steps,
            dataloader_config=DataLoaderConfiguration(non_blocking=True),
        )
        splits = data_source.build_splits()
        self.collate_fn: Callable[[list[Any]], Any] = splits.collate_fn
        if self.accelerator.num_processes > 1 and self.accelerator.device.type == "cuda":
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        train_loader = self._build_loader(splits.train, shuffle=True)
        optimizer = build_optimizer(model, cfg.optimizer)
        scheduler = build_scheduler(optimizer, cfg.scheduler)
        (
            self.model,
            self.optimizer,
            self.lr_scheduler,
            self.train_loader,
        ) = self.accelerator.prepare(model, optimizer, scheduler, train_loader)
        if resume_checkpoint is not None:
            self._restore_training_state(resume_checkpoint)
        self.val_loader = self._build_eval_loader(splits.val)
        self.test_loader = self._build_eval_loader(splits.test)

    def _build_loader(self, dataset: Dataset[Any], *, shuffle: bool) -> DataLoader[Any]:
        """Build a DataLoader sharing common dataset loading settings.

        Args:
            dataset (Dataset[Any]): Dataset to iterate.
            shuffle (bool): Whether to shuffle samples each epoch.

        Returns:
            DataLoader[Any]: Configured data loader.
        """
        return DataLoader(
            dataset,
            shuffle=shuffle,
            batch_size=self.cfg.data.batch_size,
            num_workers=self.cfg.data.num_workers,
            collate_fn=self.collate_fn,
            persistent_workers=self.cfg.data.num_workers > 0
            and not isinstance(dataset, IterableDataset),
            pin_memory=torch.cuda.is_available(),
        )

    def _restore_training_state(self, checkpoint: LoadedCheckpoint) -> None:
        """Restore model, optimizer, scheduler, and AMP state from a checkpoint.

        Args:
            checkpoint (LoadedCheckpoint): Loaded checkpoint containing full
                training state.
        """
        training_state = checkpoint.training_state
        assert training_state is not None
        unwrapped_model = self.accelerator.unwrap_model(self.model)
        unwrapped_model.load_state_dict(checkpoint.model_state_dict)
        self.optimizer.load_state_dict(training_state.optimizer_state_dict)
        self.lr_scheduler.load_state_dict(training_state.scheduler_state_dict)
        scaler: Any = getattr(self.accelerator, "scaler", None)
        if training_state.scaler_state_dict is not None:
            if scaler is None:
                logger.warning(
                    "Checkpoint has AMP scaler state but current training is not "
                    + "using mixed precision; scaler state skipped"
                )
            else:
                scaler.load_state_dict(training_state.scaler_state_dict)

    def _build_eval_loader(self, dataset: Dataset[Any]) -> DataLoader[Any]:
        """Build a validation/test loader sharded without duplicated padding.

        Args:
            dataset (Dataset[Any]): Evaluation split dataset.

        Returns:
            DataLoader[Any]: Loader over the local contiguous rank shard.
        """
        loader_dataset = dataset
        if (
            isinstance(dataset, Sized)
            and not isinstance(dataset, IterableDataset)
            and self.accelerator.num_processes > 1
        ):
            total = len(dataset)
            per_rank = (
                total + self.accelerator.num_processes - 1
            ) // self.accelerator.num_processes
            start = self.accelerator.process_index * per_rank
            end = min(total, start + per_rank)
            loader_dataset = Subset(dataset, range(start, end))
        eval_loader = self._build_loader(loader_dataset, shuffle=False)
        if isinstance(dataset, IterableDataset):
            return self.accelerator.prepare(eval_loader)
        return eval_loader

    def should_log(self) -> bool:
        """Return whether the current process should emit training logs.

        Returns:
            bool: True on the main process or when per-rank logging is enabled.
        """
        return self.accelerator.is_main_process or self.cfg.logging.write_per_rank_log

    def _save_checkpoint(
        self,
        kind: str,
        epoch: int,
        metric: float,
        *,
        stopper: EarlyStopping | None = None,
        history: TrainHistory | None = None,
    ) -> None:
        """Save the current model state with the configured checkpoint metadata.

        Args:
            kind (str): Checkpoint filename tag such as ``last`` or ``best``.
            epoch (int): Current epoch index.
            metric (float): Monitored metric value stored with the checkpoint.
            stopper (EarlyStopping | None): Early-stopping state for resume
                checkpoints, default None.
            history (TrainHistory | None): Epoch history for resume checkpoints,
                default None.
        """
        metadata = CheckpointMetadata.from_config(self.cfg, self.data_source.meta, epoch, metric)
        unwrapped_model = self.accelerator.unwrap_model(self.model)
        training_state: TrainingState | None = None
        if kind == "last":
            if stopper is None or history is None:
                raise ValueError("Saving a resume checkpoint requires stopper and history state")
            scaler: Any = getattr(self.accelerator, "scaler", None)
            training_state = TrainingState(
                optimizer_state_dict=self.optimizer.state_dict(),
                scheduler_state_dict=self.lr_scheduler.state_dict(),
                early_stopping=stopper.state_dict(),
                history={
                    "train": [dict(entry) for entry in history.train],
                    "val": [dict(entry) for entry in history.val],
                },
                scaler_state_dict=(scaler.state_dict() if scaler is not None else None),
                rng_state=capture_rng_state(),
            )
        save_checkpoint(
            self.checkpoint_dir.joinpath(checkpoint_filename(self.cfg, kind)),
            metadata,
            unwrapped_model.state_dict(),
            training_state=training_state,
        )

    def fit(self) -> TrainHistory:
        """Run the configured number of epochs with validation and optional early stopping.

        Returns:
            TrainHistory: Per-epoch training and validation metrics.

        Raises:
            KeyError: If ``eval_metric`` is absent from validation metrics.
        """
        # Set up early stopping and training history
        cfg = self.cfg
        stopper = EarlyStopping(patience=cfg.trainer.patience, mode=cfg.trainer.monitor_mode)
        eval_metric = cfg.trainer.eval_metric
        history = TrainHistory(train=[], val=[])
        start_epoch = 1
        if self._resume_checkpoint is not None:
            resume_state = self._resume_checkpoint.training_state
            assert resume_state is not None
            stopper.load_state_dict(resume_state.early_stopping)
            history = TrainHistory(
                train=[dict(entry) for entry in resume_state.history.get("train", [])],
                val=[dict(entry) for entry in resume_state.history.get("val", [])],
            )
            start_epoch = self._resume_checkpoint.metadata.epoch + 1
            if resume_state.rng_state is not None:
                restore_rng_state(resume_state.rng_state)
            if self.should_log():
                logger.info(
                    "\n[RESUME] Resuming from epoch "
                    + f"{self._resume_checkpoint.metadata.epoch}; "
                    + f"starting at epoch {start_epoch}\n"
                )
        if start_epoch > cfg.trainer.epochs:
            if self.should_log():
                logger.info(
                    f"Training already reached epoch {cfg.trainer.epochs}; " + "nothing to run"
                )
            return history
        if self.should_log():
            logger.info("\n[START] Training started\n")
        for epoch in range(start_epoch, cfg.trainer.epochs + 1):
            # Run training and validation epochs
            train_metrics = self._run_train_epoch(epoch)
            val_metrics = self._run_eval_epoch(self.val_loader, "Validation")

            # Log and record metrics
            lr = float(self.optimizer.param_groups[0]["lr"])
            self._log_metrics("train", epoch, train_metrics, lr)
            self._log_metrics("val", epoch, val_metrics, lr)
            history.train.append(train_metrics)
            history.val.append(val_metrics)
            if eval_metric not in val_metrics:
                raise KeyError(
                    f"eval_metric {eval_metric} not in validation metrics " + f"{list(val_metrics)}"
                )

            # Update scheduler and best-metric tracking
            self.lr_scheduler.step()
            improved = stopper.update(val_metrics[eval_metric], epoch)

            # Save checkpoints on the main process
            if self.accelerator.is_main_process:
                assert stopper.best is not None
                self._save_checkpoint(
                    "last",
                    epoch,
                    stopper.best,
                    stopper=stopper,
                    history=history,
                )
                if improved:
                    self._save_checkpoint("best", epoch, val_metrics[eval_metric])
            self.accelerator.wait_for_everyone()

            # Log improvement and check early stopping
            if improved and self.should_log():
                logger.success(
                    f"New best {eval_metric}={val_metrics[eval_metric]:.6f} at epoch {epoch}"
                )
            if cfg.trainer.use_early_stopping and stopper.should_stop:
                if self.should_log():
                    logger.info(
                        f"Early stopping at epoch {epoch}; best {eval_metric}="
                        + f"{stopper.best:.6f} at epoch {stopper.best_epoch}"
                    )
                break
        if self.should_log():
            logger.success("\n[SUCCESS] Training finished\n")
        return history

    def evaluate(self) -> dict[str, float]:
        """Evaluate the model on the test split.

        Returns:
            dict[str, float]: Aggregated test metrics.
        """
        metrics = self._run_eval_epoch(self.test_loader, "Test")
        lr = float(self.optimizer.param_groups[0]["lr"])
        self._log_metrics("test", 0, metrics, lr)
        return metrics

    def _run_train_epoch(self, epoch: int) -> dict[str, float]:
        """Run one training epoch.

        Args:
            epoch (int): Current epoch index for progress display.

        Returns:
            dict[str, float]: Sample-weighted average metrics.
        """
        self.model.train()
        metric_accumulator = MetricAccumulator((), device=self.accelerator.device)
        progress = tqdm(
            self.train_loader,
            desc=f"Train epoch {epoch}",
            unit="batch",
            mininterval=1.0,
            disable=not self.accelerator.is_local_main_process,
        )
        last_progress_update = 0.0
        for batch_index, batch in enumerate(progress):
            with self.accelerator.accumulate(self.model):
                step_output: StepOutput = self.task.training_step(self.model, batch)
                self.accelerator.backward(step_output.loss)
                if self.accelerator.sync_gradients and self.cfg.trainer.grad_clip_norm > 0:
                    self.accelerator.clip_grad_norm_(
                        self.model.parameters(), self.cfg.trainer.grad_clip_norm
                    )
                self.optimizer.step()
                self.optimizer.zero_grad()
            batch_size = self.task.batch_size(batch)
            metric_accumulator.update(
                batch_size,
                loss=step_output.loss.detach(),
                metrics=step_output.metrics,
            )
            if batch_index % self._PROGRESS_POSTFIX_INTERVAL == 0 and not progress.disable:
                now = time.monotonic()
                if now - last_progress_update >= 1.0:
                    last_progress_update = now
                    loss_value = float(step_output.loss.detach().item())
                    progress.set_postfix(loss=f"{loss_value:.4f}", refresh=False)
        return metric_accumulator.reduce(self.accelerator)

    def _run_eval_epoch(self, loader: DataLoader[Any], description: str) -> dict[str, float]:
        """Run one evaluation epoch.

        Args:
            loader (DataLoader[BatchT]): Evaluation data loader.
            description (str): Progress-bar description.

        Returns:
            dict[str, float]: Sample-weighted average metrics.
        """
        self.model.eval()
        metric_accumulator = MetricAccumulator(
            self.task.metric_names(), device=self.accelerator.device
        )
        with torch.no_grad():
            for batch in tqdm(
                loader,
                desc=description,
                unit="batch",
                mininterval=1.0,
                disable=not self.accelerator.is_local_main_process,
            ):
                batch = cast(
                    BatchT,
                    send_to_device(batch, self.accelerator.device, non_blocking=True),
                )
                step_output: StepOutput = self.task.evaluation_step(self.model, batch)
                batch_size = self.task.batch_size(batch)
                metric_accumulator.update(
                    batch_size,
                    loss=step_output.loss.detach(),
                    metrics=step_output.metrics,
                )
        return metric_accumulator.reduce(self.accelerator)

    @staticmethod
    def _mixed_precision(cfg: Config) -> Literal["bf16", "fp16", "no"]:
        """Choose mixed-precision mode for the accelerate backend.

        Prefers bf16 on supported CUDA devices, falls back to fp16 otherwise.

        Args:
            cfg (Config): Global configuration.

        Returns:
            Literal["bf16", "fp16", "no"]: Accelerate mixed-precision setting.
        """
        if cfg.trainer.use_amp and torch.cuda.is_available():
            return "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        return "no"

    def _log_metrics(self, prefix: str, epoch: int, metrics: dict[str, float], lr: float) -> None:
        """Log epoch metrics via loguru.

        Args:
            prefix (str): Split label such as ``train`` or ``val``.
            epoch (int): Epoch index.
            metrics (dict[str, float]): Aggregated metrics.
            lr (float): Current learning rate.
        """
        if not self.should_log():
            return
        parts = " ".join(f"{key}={value:.6f}" for key, value in metrics.items())
        logger.info(f"[{prefix}] epoch {epoch}: {parts} lr={lr:.6g}")
