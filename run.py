"""Unified entry point: train, evaluate, or predict based on ``cfg.mode``."""

from pathlib import Path

import numpy as np
import torch
from loguru import logger

import src.datasets  # register data sources
import src.models  # register models
import src.tasks  # noqa: F401  # register tasks
from configs import Config, setup_config
from src.core.registry import build_data, build_model, build_task
from src.core.seed import set_seed
from src.training.checkpoint import load_checkpoint
from src.training.trainer import BaseTrainer

CONFIG_PATH = Path(__file__).resolve().parent.joinpath("configs", "config.yaml")


def _load_into_model(model: torch.nn.Module, cfg: Config) -> None:
    """Load checkpoint weights into ``model`` after validating names match.

    Args:
        model (torch.nn.Module): Model instance rebuilt from current configuration.
        cfg (Config): Global configuration containing the ``ckpt`` path.

    Raises:
        ValueError: If ``ckpt`` is not set or does not match the model/task.
    """
    if not cfg.load_checkpoint_path:
        raise ValueError(f"mode={cfg.mode!r} requires load_checkpoint_path=<path>")
    payload = load_checkpoint(cfg.load_checkpoint_path)
    if payload["model_name"] != cfg.model.name:
        raise ValueError(
            f"Checkpoint model_name {payload['model_name']!r} != config model "
            f"{cfg.model.name!r}"
        )
    if payload["task_name"] != cfg.task.name:
        raise ValueError(
            f"Checkpoint task_name {payload['task_name']!r} != config task "
            f"{cfg.task.name!r}"
        )
    model.load_state_dict(payload["model_state_dict"])
    logger.info(
        f"Loaded checkpoint {cfg.load_checkpoint_path} (epoch {payload['epoch']})"
    )


def _run_predict(trainer: BaseTrainer, cfg: Config) -> dict[str, float]:
    """Run predict over the test loader, save predictions, and return metrics.

    Args:
        trainer (BaseTrainer): Prepared trainer containing model, task, and loader.
        cfg (Config): Global configuration.

    Returns:
        dict[str, float]: Sample-weighted average metrics.
    """
    trainer.model.eval()
    predictions: list[np.ndarray] = []
    totals: dict[str, float] = {}
    count = 0
    with torch.no_grad():
        for batch in trainer.test_loader:
            output = trainer.task.predict(trainer.model, batch)
            predictions.append(output["pred"])
            batch_size = int(batch["x"].shape[0])
            for key, value in output["metrics"].items():
                totals[key] = totals.get(key, 0.0) + float(value) * batch_size
            count += batch_size
    prediction_dir = Path(cfg.paths.output.prediction_dir)
    prediction_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = prediction_dir.joinpath("predictions.npy")
    np.save(prediction_path, np.concatenate(predictions, axis=0))
    metrics = {key: value / max(count, 1) for key, value in totals.items()}
    parts = " ".join(f"{key}={value:.6f}" for key, value in metrics.items())
    logger.success(f"[predict] {parts}; saved {prediction_path}")
    return metrics


def main() -> None:
    """Run the pipeline in the mode specified by configuration."""
    cfg = setup_config(CONFIG_PATH)
    set_seed(cfg.runtime.seed)
    data_source = build_data(cfg)
    model = build_model(cfg, data_source.meta)
    task = build_task(cfg, data_source)
    if cfg.mode in ("eval", "predict"):
        _load_into_model(model, cfg)
    output_dir = Path(cfg.paths.output.output_dir)
    trainer = BaseTrainer(cfg, model, data_source, task, output_dir)
    if cfg.mode == "train":
        trainer.fit()
    elif cfg.mode == "eval":
        trainer.evaluate()
    elif cfg.mode == "predict":
        _run_predict(trainer, cfg)
    else:
        raise ValueError(f"Unknown mode {cfg.mode!r}; available: train, eval, predict")


if __name__ == "__main__":
    main()
