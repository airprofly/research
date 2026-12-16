"""Configuration package: immutable dataclasses and explicit subsystem setup.

Importing this package has no side effects. The application entry point calls
``setup_config()`` exactly once to load ``.env``, compose Hydra config groups
with CLI overrides, and initialize logging.
"""

import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import hydra
import yaml
from dotenv import load_dotenv
from loguru import logger
from omegaconf import OmegaConf

from .config import (
    Config,
    DataConfig,
    ETTConfig,
    ForecastingTaskConfig,
    LoggingConfig,
    ModelConfig,
    OptimizerConfig,
    OutputConfig,
    PatchTSTConfig,
    PathsConfig,
    RuntimeConfig,
    SchedulerConfig,
    TaskConfig,
    TSDBenchConfig,
    TimeSeriesDataConfig,
    TrainerConfig,
    WeatherConfig,
)
from .logger_config import LoggerConfig


def setup_config(config_path: str | Path) -> Config:
    """Load .env, compose Hydra configuration with CLI overrides, and init subsystems.

    Call this exactly once from the application entry point; never at import time.

    Args:
        config_path (str | Path): Path to the root Hydra configuration file.

    Returns:
        Config: Final configuration with CLI overrides and run timestamp applied.

    Raises:
        ValueError: If the Hydra composition or dataclass conversion fails.
    """
    dotenv_loaded = load_dotenv(override=True)
    config_file = Path(config_path).resolve()
    config_dir = config_file.parent
    with hydra.initialize_config_dir(config_dir=str(config_dir), version_base=None):
        composed = hydra.compose(
            config_name=config_file.stem,
            overrides=sys.argv[1:],
        )
    raw_dict = OmegaConf.to_container(composed, resolve=True)
    if not isinstance(raw_dict, dict):
        raise TypeError("Hydra composition did not produce a mapping")
    plain_dict = cast(dict[str, Any], raw_dict)
    cfg = Config.from_dict(plain_dict)
    _save_config_snapshot(cfg, plain_dict)
    init_subsystems(cfg)
    if dotenv_loaded:
        logger.info(".env loaded successfully")
    else:
        logger.info(".env not found or empty; using process environment variables")
    return cfg


def init_subsystems(cfg: Config) -> None:
    """Initialize logging from the final configuration and log resolved config.

    Args:
        cfg (Config): Final configuration with CLI overrides applied.
    """
    LoggerConfig(cfg.logging)
    _log_config(cfg)


def _log_config(cfg: Config) -> None:
    """Log the resolved configuration dictionary.

    Args:
        cfg (Config): Final configuration with CLI overrides applied.
    """
    logger.info(f"Config resolved:\n{asdict(cfg)}")


def _save_config_snapshot(cfg: Config, plain_dict: dict[str, Any]) -> None:
    """Write the resolved configuration snapshot into the run output directory.

    Args:
        cfg (Config): Final configuration.
        plain_dict (dict[str, Any]): Composed plain configuration dictionary.
    """
    output_dir = Path(cfg.paths.output.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = output_dir.joinpath("config.yaml")
    with open(snapshot_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(plain_dict, f, sort_keys=False, allow_unicode=True)


__all__ = [
    "Config",
    "DataConfig",
    "ETTConfig",
    "ForecastingTaskConfig",
    "LoggerConfig",
    "LoggingConfig",
    "ModelConfig",
    "OptimizerConfig",
    "OutputConfig",
    "PatchTSTConfig",
    "PathsConfig",
    "RuntimeConfig",
    "SchedulerConfig",
    "TSDBenchConfig",
    "TaskConfig",
    "TimeSeriesDataConfig",
    "TrainerConfig",
    "WeatherConfig",
    "init_subsystems",
    "setup_config",
]
