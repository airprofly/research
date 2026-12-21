"""Aggregate configuration and loading pipeline."""

from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from dacite import Config as DaciteConfig
from dacite import from_dict

from .common import (
    LoggingConfig,
    LogLevel,
    MetricType,
    MonitorMode,
    OptimizerConfig,
    OptimizerType,
    OutputConfig,
    PathsConfig,
    RuntimeConfig,
    SchedulerConfig,
    SchedulerType,
    TrainerConfig,
)
from .data import DataConfig, parse_data_config
from .model import ModelConfig, parse_model_config
from .task import TaskConfig, parse_task_config


class RunMode(StrEnum):
    """Execution mode of the entry point.

    Values:
        - ``TRAIN`` (``train``): train and validate, save best checkpoint;
        - ``EVAL`` (``eval``): load checkpoint and evaluate on test split;
        - ``PREDICT`` (``predict``): load checkpoint, run inference, save predictions.
    """

    TRAIN = "train"
    EVAL = "eval"
    PREDICT = "predict"


@dataclass(frozen=True, kw_only=True)
class Config:
    """Aggregate global configuration entry point.

    Attributes:
        exp_name (str): Experiment name used as output subdirectory.
        mode (RunMode): Entry mode, default ``RunMode.TRAIN``:
            - ``RunMode.TRAIN`` (``train``): train and validate, save best checkpoint;
            - ``RunMode.EVAL`` (``eval``): load checkpoint and evaluate on test split;
            - ``RunMode.PREDICT`` (``predict``): load checkpoint, run inference, and
              save predictions.npy.
        load_checkpoint_path (str | None): Checkpoint file path; required when
            ``mode`` is ``eval`` or ``predict``, and used by ``mode=train`` as a
            resume checkpoint (for example a ``last.pt`` with full training state).
        runtime (RuntimeConfig): Runtime settings.
        paths (PathsConfig): Data and output paths.
        logging (LoggingConfig): Logging settings.
        optimizer (OptimizerConfig): Optimizer settings.
        scheduler (SchedulerConfig): Scheduler settings.
        trainer (TrainerConfig): Generic trainer settings.
        data (DataConfig): Dataset configuration.
        model (ModelConfig): Model configuration.
        task (TaskConfig): Task configuration.
    """

    exp_name: str = "expname"
    mode: RunMode = RunMode.TRAIN
    load_checkpoint_path: str | None = None
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    paths: PathsConfig
    logging: LoggingConfig
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    data: DataConfig
    model: ModelConfig = field(default_factory=ModelConfig)
    task: TaskConfig = field(default_factory=TaskConfig)

    @classmethod
    def from_dict(cls, config_dict: dict[str, Any]) -> "Config":
        """Build a configuration from a composed plain dictionary.

        Applies a single run timestamp to both ``paths.output.output_dir`` and
        ``logging.log_dir``.

        Args:
            config_dict (dict[str, Any]): Composed configuration mapping.

        Returns:
            Config: Parsed configuration instance.

        Raises:
            ValueError: If ``eval`` / ``predict`` lacks a checkpoint path or a
                section has an unknown ``name``.
        """
        # Resolve run identifiers
        exp_name = str(config_dict.get("exp_name", "expname"))
        mode = RunMode(str(config_dict.get("mode", RunMode.TRAIN)))
        load_checkpoint_path = config_dict.get("load_checkpoint_path")

        if mode in (RunMode.EVAL, RunMode.PREDICT) and not load_checkpoint_path:
            raise ValueError(f"mode={mode!r} requires load_checkpoint_path=<checkpoint path>")
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

        # Resolve path templates, with dataclass fields supplying omitted defaults
        paths_dict = dict(config_dict.get("paths", {}) or {})
        output = from_dict(OutputConfig, dict(paths_dict.get("output", {}) or {}))
        paths = PathsConfig(
            output=replace(
                output,
                output_dir=_format_path(output.output_dir, exp_name, timestamp, mode),
                checkpoint_dir=_format_path(output.checkpoint_dir, exp_name, timestamp, mode),
                prediction_dir=_format_path(output.prediction_dir, exp_name, timestamp, mode),
            )
        )
        logging_config = from_dict(
            LoggingConfig,
            dict(config_dict.get("logging", {}) or {}),
            DaciteConfig(cast=[LogLevel]),
        )
        logging_config = replace(
            logging_config,
            log_dir=_format_path(logging_config.log_dir, exp_name, timestamp, mode),
            per_rank_log_path=_format_path(
                logging_config.per_rank_log_path, exp_name, timestamp, mode
            ),
        )

        # Parse and assemble config
        data_dict = dict(config_dict.get("data", {}) or {})
        model_dict = dict(config_dict.get("model", {}) or {})
        task_dict = dict(config_dict.get("task", {}) or {})

        return cls(
            exp_name=exp_name,
            mode=mode,
            load_checkpoint_path=load_checkpoint_path,
            runtime=from_dict(RuntimeConfig, config_dict.get("runtime", {}) or {}),
            paths=paths,
            logging=logging_config,
            optimizer=from_dict(
                OptimizerConfig,
                config_dict.get("optimizer", {}) or {},
                DaciteConfig(cast=[OptimizerType]),
            ),
            scheduler=from_dict(
                SchedulerConfig,
                config_dict.get("scheduler", {}) or {},
                DaciteConfig(cast=[SchedulerType]),
            ),
            trainer=from_dict(
                TrainerConfig,
                config_dict.get("trainer", {}) or {},
                DaciteConfig(cast=[MetricType, MonitorMode]),
            ),
            data=parse_data_config(data_dict),
            model=parse_model_config(model_dict),
            task=parse_task_config(task_dict),
        )


def _format_path(value: str | Path, exp_name: str, timestamp: str, mode: str) -> str:
    """Format placeholders in a configured path string.

    Args:
        value (str | Path): Path string with optional placeholders.
        exp_name (str): Experiment name.
        timestamp (str): Run timestamp directory name.
        mode (str): Run mode.

    Returns:
        str: Formatted path string.
    """
    text = str(value)
    for placeholder, replacement in (
        ("{exp_name}", exp_name),
        ("{timestamp}", timestamp),
        ("{mode}", mode),
    ):
        text = text.replace(placeholder, replacement)
    return text
