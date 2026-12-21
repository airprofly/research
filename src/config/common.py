"""Common runtime, path, logging, optimizer, scheduler, and trainer configs."""

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

DEFAULT_OUTPUT_DIR = "./outputs/{exp_name}/{timestamp}/{mode}"
DEFAULT_CHECKPOINT_DIR = "./outputs/{exp_name}/{timestamp}/train/checkpoints"
DEFAULT_PREDICTION_DIR = "./outputs/{exp_name}/{timestamp}/predict"
DEFAULT_LOG_DIR = "./outputs/{exp_name}/{timestamp}/{mode}"
DEFAULT_PER_RANK_LOG_PATH = (
    "./outputs/{exp_name}/{timestamp}/{mode}/logs/{hostname}_rank_{rank}.log"
)


@dataclass(frozen=True, kw_only=True)
class OutputConfig:
    """Manage output directories for checkpoints and predictions.

    Attributes:
        output_dir (str | Path): Complete output directory path; supports
            ``{exp_name}``, ``{timestamp}``, ``{mode}`` placeholders.
        checkpoint_dir (str | Path): Complete checkpoint directory path; no
            internal joining with ``output_dir``.
        prediction_dir (str | Path): Complete prediction directory path; no
            internal joining with ``output_dir``.
    """

    output_dir: str | Path = DEFAULT_OUTPUT_DIR
    checkpoint_dir: str | Path = DEFAULT_CHECKPOINT_DIR
    prediction_dir: str | Path = DEFAULT_PREDICTION_DIR

    def __post_init__(self) -> None:
        if isinstance(self.output_dir, str):
            object.__setattr__(self, "output_dir", Path(self.output_dir))
        if isinstance(self.checkpoint_dir, str):
            object.__setattr__(self, "checkpoint_dir", Path(self.checkpoint_dir))
        if isinstance(self.prediction_dir, str):
            object.__setattr__(self, "prediction_dir", Path(self.prediction_dir))


@dataclass(frozen=True, kw_only=True)
class PathsConfig:
    """Manage project output paths.

    Attributes:
        output (OutputConfig): Output directory structure.
    """

    output: OutputConfig


@dataclass(frozen=True, kw_only=True)
class RuntimeConfig:
    """Manage runtime settings shared across runs.

    Attributes:
        seed (int): Global random seed, default 42.
        deterministic (bool): Whether to prefer deterministic CUDA kernels, default False.
    """

    seed: int = 42
    deterministic: bool = False


class LogLevel(StrEnum):
    """Supported loguru log levels.

    Values:
        - ``DEBUG``: verbose debugging logs;
        - ``INFO``: normal progress logs;
        - ``WARNING``: warnings and errors only;
        - ``ERROR``: errors only;
        - ``CRITICAL``: fatal errors only.
    """

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


@dataclass(frozen=True, kw_only=True)
class LoggingConfig:
    """Manage loguru logging behavior.

    Attributes:
        log_dir (str | Path): Complete log output directory path; supports
            ``{exp_name}``, ``{timestamp}``, ``{mode}`` placeholders.
        level (LogLevel): Minimum log level, default ``LogLevel.INFO``:
            - ``LogLevel.DEBUG`` (``DEBUG``): verbose debugging logs;
            - ``LogLevel.INFO`` (``INFO``): normal progress logs;
            - ``LogLevel.WARNING`` (``WARNING``): warnings and errors only;
            - ``LogLevel.ERROR`` (``ERROR``): errors only;
            - ``LogLevel.CRITICAL`` (``CRITICAL``): fatal errors only.
        file_pattern (str): Log file name pattern with hour-minute-second to
            avoid conflicts between runs on the same day.
        write_per_rank_log (bool): Whether every rank writes its own log file, default False.
        per_rank_log_path (str): Complete per-rank log path template with
            ``{exp_name}``, ``{timestamp}``, ``{mode}``, ``{hostname}``, ``{rank}`` placeholders;
            only used when ``write_per_rank_log`` is True.
    """

    log_dir: str | Path = DEFAULT_LOG_DIR
    level: LogLevel = LogLevel.INFO
    file_pattern: str = "{time:YYYY-MM-DD_HH-mm-ss}.log"
    write_per_rank_log: bool = False
    per_rank_log_path: str = DEFAULT_PER_RANK_LOG_PATH

    def __post_init__(self) -> None:
        if isinstance(self.log_dir, str):
            object.__setattr__(self, "log_dir", Path(self.log_dir))


class OptimizerType(StrEnum):
    """Supported optimizer algorithms.

    Values:
        - ``ADAM`` (``adam``): Adam optimizer;
        - ``ADAMW`` (``adamw``): AdamW with decoupled weight decay;
        - ``SGD`` (``sgd``): SGD optimizer.
    """

    ADAM = "adam"
    ADAMW = "adamw"
    SGD = "sgd"


@dataclass(frozen=True, kw_only=True)
class OptimizerConfig:
    """Manage optimizer settings.

    Attributes:
        optimizer_type (OptimizerType): Optimizer algorithm, default
            ``OptimizerType.ADAM``:
            - ``OptimizerType.ADAM`` (``adam``): Adam optimizer;
            - ``OptimizerType.ADAMW`` (``adamw``): AdamW with decoupled weight decay;
            - ``OptimizerType.SGD`` (``sgd``): SGD optimizer.
        lr (float): Learning rate, default 0.0001.
        weight_decay (float): L2 regularization coefficient, default 0.0.
    """

    optimizer_type: OptimizerType = OptimizerType.ADAM
    lr: float = 1e-4
    weight_decay: float = 0.0


class SchedulerType(StrEnum):
    """Supported learning-rate scheduler algorithms.

    Values:
        - ``TYPE3`` (``type3``): constant lr for 3 epochs, then 0.9 decay per epoch;
        - ``STEP`` (``step``): StepLR using step_size and decay_gamma;
        - ``NONE`` (``none``): constant learning rate.
    """

    TYPE3 = "type3"
    STEP = "step"
    NONE = "none"


@dataclass(frozen=True, kw_only=True)
class SchedulerConfig:
    """Manage learning-rate scheduler settings.

    Attributes:
        scheduler_type (SchedulerType): Scheduler algorithm, default
            ``SchedulerType.TYPE3``:
            - ``SchedulerType.TYPE3`` (``type3``): constant lr for the first 3 epochs,
              then ``0.9`` decay per epoch;
            - ``SchedulerType.STEP`` (``step``): StepLR using ``step_size`` and
              ``decay_gamma``;
            - ``SchedulerType.NONE`` (``none``): constant learning rate.
        step_size (int): Epoch interval for StepLR, default 50; effective only when
            ``scheduler_type`` is ``SchedulerType.STEP``.
        decay_gamma (float): Multiplicative decay factor for StepLR, default 0.5; effective
            only when ``scheduler_type`` is ``SchedulerType.STEP``.
    """

    scheduler_type: SchedulerType = SchedulerType.TYPE3
    step_size: int = 50
    decay_gamma: float = 0.5


class MonitorMode(StrEnum):
    """Direction of metric improvement for early stopping.

    Values:
        - ``MIN`` (``min``): lower metric is better;
        - ``MAX`` (``max``): higher metric is better.
    """

    MIN = "min"
    MAX = "max"


class MetricType(StrEnum):
    """Supported evaluation metric names.

    Values:
        - ``MSE`` (``mse``): mean squared error;
        - ``MAE`` (``mae``): mean absolute error.
    """

    MSE = "mse"
    MAE = "mae"


@dataclass(frozen=True, kw_only=True)
class TrainerConfig:
    """Manage generic training-loop settings.

    Attributes:
        epochs (int): Maximum number of training epochs, default 100.
        patience (int): Early-stopping patience in epochs, default 10.
        use_early_stopping (bool): Whether to stop early when patience is exhausted,
            default True.
        grad_clip_norm (float): Gradient norm clipping threshold, default 1.0.
        gradient_accumulation_steps (int): Number of micro-batches accumulated
            per optimizer update, default 1.
        use_amp (bool): Whether to enable mixed precision, default True.
        eval_metric (MetricType): Metric key monitored for early stopping, default
            ``MetricType.MSE``; must be included in task ``metrics``:
            - ``MetricType.MSE`` (``mse``): mean squared error;
            - ``MetricType.MAE`` (``mae``): mean absolute error.
        monitor_mode (MonitorMode): Direction of metric improvement for early stopping,
            default ``MonitorMode.MIN``:
            - ``MonitorMode.MIN`` (``min``): lower is better;
            - ``MonitorMode.MAX`` (``max``): higher is better.
    """

    epochs: int = 100
    patience: int = 10
    use_early_stopping: bool = True
    grad_clip_norm: float = 1.0
    gradient_accumulation_steps: int = 1
    use_amp: bool = True
    eval_metric: MetricType = MetricType.MSE
    monitor_mode: MonitorMode = MonitorMode.MIN

    def __post_init__(self) -> None:
        if self.gradient_accumulation_steps < 1:
            raise ValueError(
                "gradient_accumulation_steps must be >= 1, got "
                + f"{self.gradient_accumulation_steps}"
            )
