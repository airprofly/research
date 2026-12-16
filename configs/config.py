"""Typed configuration dataclasses for the research framework.

Each section of ``configs/config.yaml`` maps one-to-one to a frozen dataclass
below. Model, data, and task configurations are discriminated by their ``name``
field so that Hydra config groups can select concrete implementations.
"""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from dacite import Config as DaciteConfig
from dacite import from_dict


@dataclass(frozen=True, kw_only=True)
class OutputConfig:
    """Manage output directories for checkpoints and predictions.

    Attributes:
        output_dir (str | Path): Root output directory, default ``./outputs``;
            timestamp is appended in ``Config.load_from_yaml``.
        checkpoint_dir (str | Path): Checkpoint subdirectory, resolved against
            ``output_dir`` in ``__post_init__``.
        prediction_dir (str | Path): Prediction subdirectory, resolved against
            ``output_dir`` in ``__post_init__``.
    """

    output_dir: str | Path = Path("./outputs")
    checkpoint_dir: str | Path = "checkpoints"
    prediction_dir: str | Path = "predictions"

    def __post_init__(self) -> None:
        output_dir_path = Path(self.output_dir)
        object.__setattr__(self, "output_dir", output_dir_path)
        object.__setattr__(
            self, "checkpoint_dir", output_dir_path.joinpath(Path(self.checkpoint_dir))
        )
        object.__setattr__(
            self, "prediction_dir", output_dir_path.joinpath(Path(self.prediction_dir))
        )


@dataclass(frozen=True, kw_only=True)
class PathsConfig:
    """Manage project data and output paths.

    Attributes:
        data_dir (str | Path): Root directory of raw datasets, default ``./data``.
        output (OutputConfig): Output directory structure.
    """

    data_dir: str | Path = Path("./data")
    output: OutputConfig = field(default_factory=OutputConfig)

    def __post_init__(self) -> None:
        if isinstance(self.data_dir, str):
            object.__setattr__(self, "data_dir", Path(self.data_dir))


@dataclass(frozen=True, kw_only=True)
class RuntimeConfig:
    """Manage runtime settings shared across runs.

    Attributes:
        seed (int): Global random seed, default 42.
    """

    seed: int = 42


@dataclass(frozen=True, kw_only=True)
class LoggingConfig:
    """Manage loguru logging behavior.

    Attributes:
        log_dir (str | Path): Log output directory, default ``./outputs``;
            timestamp is appended in ``Config.load_from_yaml``.
        level (str): Log level, default ``INFO``.
        retention (str): Log retention window, default ``30 days``.
        file_pattern (str): Log file name pattern with hour-minute-second to
            avoid conflicts between runs on the same day.
    """

    log_dir: str | Path = Path("./outputs")
    level: str = "INFO"
    retention: str = "30 days"
    file_pattern: str = "{time:YYYY-MM-DD_HH-mm-ss}.log"

    def __post_init__(self) -> None:
        if isinstance(self.log_dir, str):
            object.__setattr__(self, "log_dir", Path(self.log_dir))


@dataclass(frozen=True, kw_only=True)
class OptimizerConfig:
    """Manage optimizer settings.

    Attributes:
        optimizer_type (str): Optimizer algorithm, one of ``adam`` / ``adamw`` / ``sgd``.
        lr (float): Learning rate, default 0.0001.
        weight_decay (float): L2 regularization coefficient, default 0.0.
    """

    optimizer_type: Literal["adam", "adamw", "sgd"] = "adam"
    lr: float = 1e-4
    weight_decay: float = 0.0


@dataclass(frozen=True, kw_only=True)
class SchedulerConfig:
    """Manage learning-rate scheduler settings.

    Attributes:
        scheduler_type (str): Scheduler algorithm, one of ``step`` / ``none``.
        step_size (int): Epoch interval for StepLR, default 50.
        gamma (float): Multiplicative decay factor for StepLR, default 0.5.
    """

    scheduler_type: Literal["type3", "step", "none"] = "type3"
    step_size: int = 50
    decay_gamma: float = 0.5


@dataclass(frozen=True, kw_only=True)
class TrainerConfig:
    """Manage generic training-loop settings.

    Attributes:
        epochs (int): Maximum number of training epochs, default 100.
        patience (int): Early-stopping patience in epochs, default 10.
        grad_clip_norm (float): Gradient norm clipping threshold, default 1.0.
        use_amp (bool): Whether to enable mixed precision, default True.
        eval_metric (str): Metric key monitored for early stopping, default ``mse``.
        monitor_mode (str): ``min`` or ``max``, default ``min``.
    """

    epochs: int = 100
    patience: int = 10
    grad_clip_norm: float = 1.0
    use_amp: bool = True
    eval_metric: str = "mse"
    monitor_mode: Literal["min", "max"] = "min"


@dataclass(frozen=True, kw_only=True)
class DataConfig:
    """Base class for dataset configurations.

    Attributes:
        name (str): Registered data-source name.
        batch_size (int): Samples per batch, default 128.
        num_workers (int): DataLoader worker processes, default 0.
    """

    name: str = ""
    batch_size: int = 128
    num_workers: int = 0


@dataclass(frozen=True, kw_only=True)
class TimeSeriesDataConfig(DataConfig):
    """Shared configuration for sliding-window time-series datasets.

    Attributes:
        name (str): Registered data-source name.
        data_path (str | Path): CSV path relative to ``paths.data_dir``.
        seq_len (int): Lookback window length, default 512.
        pred_len (int): Forecast horizon, default 96.
        freq (str): Time-feature frequency, ``h`` or ``t``.
        scale (bool): Whether to apply per-channel standardization.
    """

    data_path: str | Path = ""
    seq_len: int = 512
    pred_len: int = 96
    freq: str = "h"
    scale: bool = True


@dataclass(frozen=True, kw_only=True)
class ETTConfig(TimeSeriesDataConfig):
    """Configuration for the ETT family datasets.

    Attributes:
        name (str): Registered data-source name, fixed to ``ett``.
        data_path (str | Path): CSV path relative to ``paths.data_dir``.
        seq_len (int): Lookback window length, default 512.
        pred_len (int): Forecast horizon, default 96.
        freq (str): Time-feature frequency, ``h`` or ``t``.
        scale (bool): Whether to apply per-channel standardization.
    """

    name: Literal["ett"] = "ett"
    data_path: str | Path = "ETT/ETTh1.csv"
    freq: str = "h"


@dataclass(frozen=True, kw_only=True)
class WeatherConfig(TimeSeriesDataConfig):
    """Configuration for the Weather benchmark dataset.

    Attributes:
        name (str): Registered data-source name, fixed to ``weather``.
        data_path (str | Path): CSV path relative to ``paths.data_dir``.
        seq_len (int): Lookback window length, default 512.
        pred_len (int): Forecast horizon, default 96.
        freq (str): Time-feature frequency, default ``t``.
        scale (bool): Whether to apply per-channel standardization.
    """

    name: Literal["weather"] = "weather"
    data_path: str | Path = "weather/weather.csv"
    freq: str = "t"


@dataclass(frozen=True, kw_only=True)
class TSDBenchConfig(DataConfig):
    """Configuration for TSDBench forecasting tasks.

    Attributes:
        name (str): Registered data-source name, fixed to ``tsdbench``.
        dataset (str): TSDBench dataset directory name.
        task (str): TSDBench task id.
        max_train_samples (int): Positive value samples this many windows with
            replacement per epoch; zero enumerates all training windows.
        max_val_samples (int): Positive value evaluates early stopping on a
            fixed random subset of validation windows; zero uses the full split.
    """

    name: Literal["tsdbench"] = "tsdbench"
    dataset: str = "Mosqlimate_Dengue"
    task: str = "cases_log_forecasting"
    max_train_samples: int = 0
    max_val_samples: int = 0


@dataclass(frozen=True, kw_only=True)
class ModelConfig:
    """Base class for model configurations.

    Attributes:
        name (str): Registered model name.
    """

    name: str = ""


@dataclass(frozen=True, kw_only=True)
class PatchTSTConfig(ModelConfig):
    """Configuration for the PatchTST model.

    Attributes:
        name (str): Registered model name, fixed to ``patchtst``.
        patch_len (int): Patch length, default 16.
        patch_stride (int): Patch stride, default 8.
        hidden_dim (int): Transformer hidden dimension, default 128.
        num_heads (int): Number of attention heads, default 16.
        num_layers (int): Number of encoder layers, default 3.
        ff_hidden_dim (int): Feed-forward hidden dimension, default 256.
        dropout (float): Encoder dropout, default 0.2.
        head_dropout (float): Prediction head dropout, default 0.0.
        use_revin (bool): Whether to apply RevIN instance normalization, default True.
        revin_affine (bool): Whether RevIN learns affine weight and bias, default False.
        channel_independent (bool): Whether channels share weights independently, default True.
    """

    name: Literal["patchtst"] = "patchtst"
    patch_len: int = 16
    patch_stride: int = 8
    hidden_dim: int = 128
    num_heads: int = 16
    num_layers: int = 3
    ff_hidden_dim: int = 256
    dropout: float = 0.2
    head_dropout: float = 0.0
    use_revin: bool = True
    revin_affine: bool = False
    channel_independent: bool = True


@dataclass(frozen=True, kw_only=True)
class TaskConfig:
    """Base class for task configurations.

    Attributes:
        name (str): Registered task name.
    """

    name: str = ""


@dataclass(frozen=True, kw_only=True)
class ForecastingTaskConfig(TaskConfig):
    """Configuration for the supervised forecasting task.

    Attributes:
        name (str): Registered task name, fixed to ``forecasting``.
        loss (str): Loss name, ``mse`` or ``mae``, default ``mse``.
        metrics (list[str]): Metrics computed on inverse-transformed arrays.
    """

    name: Literal["forecasting"] = "forecasting"
    loss: Literal["mse", "mae"] = "mse"
    metrics: list[Literal["mse", "mae"]] = field(default_factory=lambda: ["mse", "mae"])


@dataclass(frozen=True, kw_only=True)
class Config:
    """Aggregate global configuration entry point.

    Attributes:
        exp_name (str): Experiment name used as output subdirectory.
        mode (str): Entry mode, one of ``train`` / ``eval`` / ``predict``.
        load_checkpoint_path (str | None): Input checkpoint file path loaded by ``eval`` and ``predict`` modes.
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
    mode: Literal["train", "eval", "predict"] = "train"
    load_checkpoint_path: str | None = None
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    task: TaskConfig = field(default_factory=TaskConfig)

    @classmethod
    def load_from_yaml(cls, yaml_path: str | Path) -> "Config":
        """Load configuration from a plain YAML file without Hydra composition.

        Args:
            yaml_path (str | Path): Path to the YAML configuration file.

        Returns:
            Config: Parsed configuration with timestamp-applied output paths.

        Raises:
            ValueError: If the file is missing or contains invalid YAML.
        """
        try:
            with open(yaml_path, "r", encoding="utf-8") as f:
                config_dict = yaml.safe_load(f) or {}
        except yaml.YAMLError as e:
            raise ValueError(f"Invalid YAML format in {yaml_path}: {e}") from e
        except FileNotFoundError as e:
            raise ValueError(f"Configuration file not found: {yaml_path}") from e
        return cls.from_dict(dict(config_dict))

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
            ValueError: If a section has an unknown ``name``.
        """
        exp_name = str(config_dict.get("exp_name", "expname"))
        mode = str(config_dict.get("mode", "train"))
        load_checkpoint_path = config_dict.get("load_checkpoint_path")
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

        paths_dict = dict(config_dict.get("paths", {}) or {})
        output_dict = dict(paths_dict.get("output", {}) or {})
        output_root = Path(output_dict.get("output_dir", "./outputs"))
        run_output_dir = output_root.joinpath(exp_name, timestamp)

        logging_dict = dict(config_dict.get("logging", {}) or {})
        log_root = Path(logging_dict.get("log_dir", "./outputs"))
        run_log_dir = log_root.joinpath(exp_name, timestamp)

        if mode in ("eval", "predict") and load_checkpoint_path:
            checkpoint_path = Path(str(load_checkpoint_path))
            run_dir = checkpoint_path.parent.parent
            mode_dir = run_dir.joinpath(mode)
            run_output_dir = mode_dir
            run_log_dir = mode_dir
            if mode == "predict":
                output_dict["prediction_dir"] = "."

        output_dict["output_dir"] = str(run_output_dir)
        paths_dict["output"] = output_dict
        logging_dict["log_dir"] = str(run_log_dir)

        data_dict = dict(config_dict.get("data", {}) or {})
        model_dict = dict(config_dict.get("model", {}) or {})
        task_dict = dict(config_dict.get("task", {}) or {})

        return cls(
            exp_name=exp_name,
            mode=config_dict.get("mode", "train"),
            load_checkpoint_path=config_dict.get("load_checkpoint_path"),
            runtime=from_dict(RuntimeConfig, config_dict.get("runtime", {}) or {}),
            paths=from_dict(PathsConfig, paths_dict, DaciteConfig(cast=[tuple])),
            logging=from_dict(LoggingConfig, logging_dict),
            optimizer=from_dict(
                OptimizerConfig, config_dict.get("optimizer", {}) or {}
            ),
            scheduler=from_dict(
                SchedulerConfig, config_dict.get("scheduler", {}) or {}
            ),
            trainer=from_dict(TrainerConfig, config_dict.get("trainer", {}) or {}),
            data=_parse_data_config(data_dict),
            model=_parse_model_config(model_dict),
            task=_parse_task_config(task_dict),
        )


_DATA_CONFIGS: dict[str, type[DataConfig]] = {
    "ett": ETTConfig,
    "weather": WeatherConfig,
    "tsdbench": TSDBenchConfig,
}
_MODEL_CONFIGS: dict[str, type[ModelConfig]] = {
    "patchtst": PatchTSTConfig,
}
_TASK_CONFIGS: dict[str, type[TaskConfig]] = {
    "forecasting": ForecastingTaskConfig,
}


def _parse_data_config(data_dict: dict[str, Any]) -> DataConfig:
    """Resolve a data configuration dict into its concrete dataclass.

    Args:
        data_dict (dict[str, Any]): Raw data section mapping.

    Returns:
        DataConfig: Concrete data configuration instance.

    Raises:
        ValueError: If the data-source name is not registered.
    """
    name = str(data_dict.get("name", "ett"))
    config_cls = _DATA_CONFIGS.get(name)
    if config_cls is None:
        available = ", ".join(sorted(_DATA_CONFIGS))
        raise ValueError(f"Unknown data source {name!r}; available: {available}")
    return from_dict(config_cls, data_dict, DaciteConfig(cast=[tuple]))


def _parse_model_config(model_dict: dict[str, Any]) -> ModelConfig:
    """Resolve a model configuration dict into its concrete dataclass.

    Args:
        model_dict (dict[str, Any]): Raw model section mapping.

    Returns:
        ModelConfig: Concrete model configuration instance.

    Raises:
        ValueError: If the model name is not registered.
    """
    name = str(model_dict.get("name", "patchtst"))
    config_cls = _MODEL_CONFIGS.get(name)
    if config_cls is None:
        available = ", ".join(sorted(_MODEL_CONFIGS))
        raise ValueError(f"Unknown model {name!r}; available: {available}")
    return from_dict(config_cls, model_dict)


def _parse_task_config(task_dict: dict[str, Any]) -> TaskConfig:
    """Resolve a task configuration dict into its concrete dataclass.

    Args:
        task_dict (dict[str, Any]): Raw task section mapping.

    Returns:
        TaskConfig: Concrete task configuration instance.

    Raises:
        ValueError: If the task name is not registered.
    """
    name = str(task_dict.get("name", "forecasting"))
    config_cls = _TASK_CONFIGS.get(name)
    if config_cls is None:
        available = ", ".join(sorted(_TASK_CONFIGS))
        raise ValueError(f"Unknown task {name!r}; available: {available}")
    return from_dict(config_cls, task_dict)
