"""Checkpoint saving, loading, and resume state contracts."""

from collections.abc import Mapping
from dataclasses import MISSING, asdict, dataclass, fields
from pathlib import Path
from typing import Any

import torch

from src.config import Config
from src.data.base import DataMeta

CHECKPOINT_FORMAT_VERSION = 2


@dataclass(frozen=True)
class CheckpointMetadata:
    """Configuration and progress metadata shared by all checkpoints.

    Attributes:
        model_name (str): Registered model name.
        model_cfg (dict[str, Any]): Serialized model configuration.
        task_name (str): Registered task name.
        task_cfg (dict[str, Any]): Serialized task configuration.
        trainer_cfg (dict[str, Any]): Serialized trainer configuration.
        data_meta (dict[str, Any]): Serialized dataset metadata.
        epoch (int): Last completed epoch.
        best_metric (float): Best monitored metric value so far.
    """

    model_name: str
    model_cfg: dict[str, Any]
    task_name: str
    task_cfg: dict[str, Any]
    trainer_cfg: dict[str, Any]
    data_meta: dict[str, Any]
    epoch: int
    best_metric: float

    @classmethod
    def from_config(
        cls,
        cfg: Config,
        data_meta: DataMeta,
        epoch: int,
        best_metric: float,
    ) -> "CheckpointMetadata":
        """Build metadata from the runtime configuration.

        Args:
            cfg (Config): Global configuration.
            data_meta (DataMeta): Dataset metadata.
            epoch (int): Last completed epoch.
            best_metric (float): Best monitored metric value so far.

        Returns:
            CheckpointMetadata: Serialized metadata.
        """
        return cls(
            model_name=cfg.model.name,
            model_cfg=asdict(cfg.model),
            task_name=cfg.task.name,
            task_cfg=asdict(cfg.task),
            trainer_cfg=asdict(cfg.trainer),
            data_meta=asdict(data_meta),
            epoch=epoch,
            best_metric=best_metric,
        )


@dataclass
class TrainingState:
    """Mutable training state required for exact resume.

    Attributes:
        optimizer_state_dict (Mapping[str, Any]): Optimizer state.
        scheduler_state_dict (Mapping[str, Any]): Scheduler state.
        early_stopping (dict[str, Any]): Serialized ``EarlyStopping`` state.
        history (dict[str, list[dict[str, float]]]): Recorded epoch metrics.
        scaler_state_dict (dict[str, Any] | None): Optional AMP scaler state.
        rng_state (dict[str, Any] | None): Optional captured RNG states.
    """

    optimizer_state_dict: Mapping[str, Any]
    scheduler_state_dict: Mapping[str, Any]
    early_stopping: dict[str, Any]
    history: dict[str, list[dict[str, float]]]
    scaler_state_dict: dict[str, Any] | None = None
    rng_state: dict[str, Any] | None = None


@dataclass(frozen=True)
class LoadedCheckpoint:
    """Typed checkpoint payload returned by ``load_checkpoint``.

    Attributes:
        metadata (CheckpointMetadata): Configuration and progress metadata.
        model_state_dict (Mapping[str, Any]): Model weights.
        training_state (TrainingState | None): Resume state when present.
    """

    metadata: CheckpointMetadata
    model_state_dict: Mapping[str, Any]
    training_state: TrainingState | None = None


def checkpoint_filename(cfg: Config, checkpoint_kind: str) -> str:
    """Build a self-describing checkpoint filename from configuration.

    Pattern: ``<model>_<data tags>_<model tags>_<kind>.pt`` where each config
    supplies its own tags via ``checkpoint_tags()``.

    Args:
        cfg (Config): Global configuration.
        checkpoint_kind (str): Checkpoint tag such as ``best`` or ``last``.

    Returns:
        str: Checkpoint filename.
    """
    parts = [
        cfg.model.name,
        *cfg.data.checkpoint_tags(),
        *cfg.model.checkpoint_tags(),
        checkpoint_kind,
    ]
    return "_".join(parts) + ".pt"


def save_checkpoint(
    path: Path,
    metadata: CheckpointMetadata,
    model_state_dict: Mapping[str, Any],
    training_state: TrainingState | None = None,
) -> None:
    """Save model weights, metadata, and optional resume state to ``path``.

    Args:
        path (Path): Target checkpoint file path.
        metadata (CheckpointMetadata): Configuration and progress metadata.
        model_state_dict (Mapping[str, Any]): Model weights.
        training_state (TrainingState | None): Full resume state; omitted for
            inference-only checkpoints such as ``best``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "model_state_dict": model_state_dict,
        **{field.name: getattr(metadata, field.name) for field in fields(metadata)},
    }
    if training_state is not None:
        payload.update(
            {field.name: getattr(training_state, field.name) for field in fields(training_state)}
        )
    torch.save(payload, path)


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> LoadedCheckpoint:
    """Load a checkpoint from ``path`` into a typed payload.

    Args:
        path (str | Path): Checkpoint file path.
        map_location (str): Torch map_location argument.

    Returns:
        LoadedCheckpoint: Typed checkpoint payload.

    Raises:
        FileNotFoundError: If the checkpoint does not exist.
        ValueError: If required fields are missing, the format version is
            unsupported, or resume state is incomplete.
    """
    checkpoint_path = Path(path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    payload: Any = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError(f"Checkpoint payload must be a mapping: {checkpoint_path}")
    metadata_fields = tuple(field.name for field in fields(CheckpointMetadata))
    missing = [name for name in ("model_state_dict", *metadata_fields) if name not in payload]
    if missing:
        raise ValueError(f"Checkpoint missing required fields: {missing}")
    version = int(payload.get("format_version", 1))
    if version > CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported checkpoint format version {version} "
            + f"(max supported {CHECKPOINT_FORMAT_VERSION})"
        )
    resume_fields = tuple(field.name for field in fields(TrainingState))
    required_resume = tuple(
        field.name
        for field in fields(TrainingState)
        if field.default is MISSING and field.default_factory is MISSING
    )
    present_resume = [name for name in resume_fields if name in payload]
    training_state: TrainingState | None = None
    if present_resume:
        missing_resume = [name for name in required_resume if name not in payload]
        if missing_resume:
            raise ValueError(f"Checkpoint has incomplete resume state; missing: {missing_resume}")
        resume_values = {name: payload[name] for name in resume_fields if name in payload}
        resume_values["early_stopping"] = dict(resume_values["early_stopping"])
        resume_values["history"] = {
            "train": list(resume_values["history"].get("train", [])),
            "val": list(resume_values["history"].get("val", [])),
        }
        training_state = TrainingState(**resume_values)
    metadata = CheckpointMetadata(**{name: payload[name] for name in metadata_fields})
    return LoadedCheckpoint(
        metadata=metadata,
        model_state_dict=payload["model_state_dict"],
        training_state=training_state,
    )
