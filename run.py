"""Unified entry point: train, evaluate, or predict based on ``cfg.mode``."""

from pathlib import Path
from typing import cast

import numpy as np
import torch
from accelerate.utils import gather_object, send_to_device
from loguru import logger

from src.config import Config, RunMode, setup_config
from src.core.seed import set_seed
from src.data.adapters import build_data
from src.data.samples import MultimodalBatch
from src.models import build_model
from src.tasks import build_task
from src.tasks.forecasting import ForecastPrediction
from src.training.checkpoint import LoadedCheckpoint, load_checkpoint
from src.training.metric_accumulator import MetricAccumulator
from src.training.trainer import BaseTrainer

CONFIG_PATH = Path(__file__).resolve().parent.joinpath("configs", "config.yaml")


def _validate_checkpoint(checkpoint: LoadedCheckpoint, cfg: Config) -> None:
    """Validate checkpoint model/task names against configuration.

    Args:
        checkpoint (LoadedCheckpoint): Loaded checkpoint.
        cfg (Config): Global configuration.

    Raises:
        ValueError: If model or task name does not match configuration.
    """
    if checkpoint.metadata.model_name != cfg.model.name:
        raise ValueError(
            f"Checkpoint model_name {checkpoint.metadata.model_name!r} "
            + f"!= config model {cfg.model.name!r}"
        )
    if checkpoint.metadata.task_name != cfg.task.name:
        raise ValueError(
            f"Checkpoint task_name {checkpoint.metadata.task_name!r} "
            + f"!= config task {cfg.task.name!r}"
        )


def _load_validated_checkpoint(cfg: Config) -> LoadedCheckpoint:
    """Load the configured checkpoint and validate its model/task names.

    Args:
        cfg (Config): Global configuration containing the checkpoint path.

    Returns:
        LoadedCheckpoint: Loaded and validated checkpoint.
    """
    assert cfg.load_checkpoint_path is not None
    checkpoint = load_checkpoint(cfg.load_checkpoint_path)
    _validate_checkpoint(checkpoint, cfg)
    return checkpoint


def _load_checkpoint_into_model(model: torch.nn.Module, cfg: Config) -> None:
    """Load checkpoint weights into ``model`` after validating names match.

    Args:
        model (torch.nn.Module): Model instance rebuilt from current configuration.
        cfg (Config): Global configuration containing the checkpoint path.

    Raises:
        ValueError: If the path is unset or names do not match the model/task.
    """
    checkpoint = _load_validated_checkpoint(cfg)
    model.load_state_dict(checkpoint.model_state_dict)
    logger.info(
        f"Loaded checkpoint {cfg.load_checkpoint_path} " + f"(epoch {checkpoint.metadata.epoch})"
    )


def _load_resume_checkpoint(cfg: Config) -> LoadedCheckpoint:
    """Load and validate a checkpoint for training resume.

    Args:
        cfg (Config): Global configuration containing the checkpoint path.

    Returns:
        LoadedCheckpoint: Checkpoint with full training state.

    Raises:
        ValueError: If the checkpoint lacks resume state.
    """
    checkpoint = _load_validated_checkpoint(cfg)
    if checkpoint.training_state is None:
        raise ValueError(
            "mode='train' with load_checkpoint_path requires a resume checkpoint "
            + "containing optimizer/scheduler/early-stopping state (use last.pt)"
        )
    logger.info(
        f"Resuming training from {cfg.load_checkpoint_path} "
        + f"(epoch {checkpoint.metadata.epoch})"
    )
    return checkpoint


def _run_predict(
    trainer: BaseTrainer[MultimodalBatch, ForecastPrediction], cfg: Config
) -> dict[str, float]:
    """Run predict over the test loader, save predictions, and return metrics.

    Args:
        trainer (BaseTrainer[MultimodalBatch, ForecastPrediction]): Prepared trainer
            containing model, task, and loader.
        cfg (Config): Global configuration.

    Returns:
        dict[str, float]: Sample-weighted average metrics.
    """
    trainer.model.eval()
    predictions: list[np.ndarray] = []
    metric_accumulator = MetricAccumulator(
        trainer.task.metric_names(),
        include_loss=False,
        device=trainer.accelerator.device,
    )
    with torch.no_grad():
        for batch in trainer.test_loader:
            batch = cast(
                MultimodalBatch,
                send_to_device(batch, trainer.accelerator.device, non_blocking=True),
            )
            output = trainer.task.predict(trainer.model, batch)
            predictions.append(output.pred)
            metric_accumulator.update(trainer.task.batch_size(batch), metrics=output.metrics)
    gathered_predictions = gather_object(predictions)
    metrics = metric_accumulator.reduce(trainer.accelerator)
    if trainer.accelerator.is_main_process:
        prediction_dir = Path(cfg.paths.output.prediction_dir)
        prediction_dir.mkdir(parents=True, exist_ok=True)
        prediction_path = prediction_dir.joinpath("predictions.npy")
        if gathered_predictions:
            np.save(prediction_path, np.concatenate(gathered_predictions, axis=0))
        else:
            np.save(prediction_path, np.empty((0,), dtype=np.float32))
        if trainer.should_log():
            parts = " ".join(f"{key}={value:.6f}" for key, value in metrics.items())
            logger.success(f"[predict] {parts}; saved {prediction_path}")
    return metrics


def main() -> None:
    """Run the pipeline in the mode specified by configuration."""
    cfg = setup_config(CONFIG_PATH)
    set_seed(cfg.runtime.seed, cfg.runtime.deterministic)
    data_source = build_data(cfg.data)
    model = build_model(cfg.model, data_source.spec)
    task = build_task(cfg.task, data_source)
    resume_checkpoint: LoadedCheckpoint | None = None
    if cfg.mode == RunMode.TRAIN and cfg.load_checkpoint_path is not None:
        resume_checkpoint = _load_resume_checkpoint(cfg)
    elif cfg.mode in (RunMode.EVAL, RunMode.PREDICT):
        _load_checkpoint_into_model(model, cfg)
    output_dir = Path(cfg.paths.output.output_dir)
    trainer = BaseTrainer(
        cfg,
        model,
        data_source,
        task,
        output_dir,
        resume_checkpoint=resume_checkpoint,
    )
    if cfg.mode == RunMode.TRAIN:
        trainer.fit()
    elif cfg.mode == RunMode.EVAL:
        trainer.evaluate()
    elif cfg.mode == RunMode.PREDICT:
        _run_predict(trainer, cfg)
    else:
        raise ValueError(f"Unknown mode {cfg.mode!r}; available: train, eval, predict")


if __name__ == "__main__":
    main()
