"""Checkpoint saving and loading."""

from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from configs.config import Config
from src.datasets.base import DataMeta

CHECKPOINT_FIELDS = (
    "model_state_dict",
    "model_name",
    "model_cfg",
    "task_name",
    "task_cfg",
    "trainer_cfg",
    "data_meta",
    "epoch",
    "best_metric",
)


def checkpoint_filename(cfg: Config, checkpoint_kind: str) -> str:
    """Build a self-describing checkpoint filename from configuration.

    Pattern: ``<model>_<dataset>_seq<seq_len>_pred<pred_len>_hidden<d>_layers<l>_heads<h>_<kind>.pt``
    where optional model fields are omitted when absent.

    Args:
        cfg (Config): Global configuration.
        checkpoint_kind (str): Checkpoint tag such as ``best`` or ``last``.

    Returns:
        str: Checkpoint filename.
    """
    parts: list[str] = [cfg.model.name]
    data_path = getattr(cfg.data, "data_path", None)
    dataset_tag = getattr(cfg.data, "dataset", None) or (
        Path(str(data_path)).stem if data_path else cfg.data.name
    )
    task_tag = getattr(cfg.data, "task", None)
    if task_tag:
        dataset_tag = f"{dataset_tag}_{task_tag}"
    if dataset_tag:
        parts.append(dataset_tag)
    for field_name, label in (
        ("seq_len", "seq"),
        ("pred_len", "pred"),
    ):
        value = getattr(cfg.data, field_name, None)
        if value is not None:
            parts.append(f"{label}{value}")
    for field_name, label in (
        ("hidden_dim", "hidden"),
        ("num_layers", "layers"),
        ("num_heads", "heads"),
    ):
        value = getattr(cfg.model, field_name, None)
        if value is not None:
            parts.append(f"{label}{value}")
    parts.append(checkpoint_kind)
    return "_".join(parts) + ".pt"


def save_checkpoint(
    path: Path,
    model: nn.Module,
    cfg: Config,
    data_meta: DataMeta,
    epoch: int,
    best_metric: float,
) -> None:
    """Save model weights and configuration metadata to ``path``.

    Args:
        path (Path): Target checkpoint file path.
        model (nn.Module): Model to save.
        cfg (Config): Global configuration.
        data_meta (DataMeta): Dataset metadata.
        epoch (int): Current epoch number.
        best_metric (float): Best monitored metric value so far.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    meta_payload = asdict(data_meta) if is_dataclass(data_meta) else data_meta
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "model_name": cfg.model.name,
        "model_cfg": asdict(cfg.model),
        "task_name": cfg.task.name,
        "task_cfg": asdict(cfg.task),
        "trainer_cfg": asdict(cfg.trainer),
        "data_meta": meta_payload,
        "epoch": epoch,
        "best_metric": best_metric,
    }
    torch.save(payload, path)


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> dict[str, Any]:
    """Load a checkpoint dictionary from ``path``.

    Args:
        path (str | Path): Checkpoint file path.
        map_location (str): Torch map_location argument.

    Returns:
        dict[str, Any]: Checkpoint payload.

    Raises:
        FileNotFoundError: If the checkpoint does not exist.
        ValueError: If required fields are missing.
    """
    checkpoint_path = Path(path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    payload: dict[str, Any] = torch.load(
        checkpoint_path, map_location=map_location, weights_only=False
    )
    missing = [field for field in CHECKPOINT_FIELDS if field not in payload]
    if missing:
        raise ValueError(f"Checkpoint missing required fields: {missing}")
    return payload
