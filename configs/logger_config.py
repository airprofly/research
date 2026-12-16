"""Loguru logging setup with tqdm-compatible and file handlers."""

import sys
from pathlib import Path
from types import TracebackType
from typing import cast

from loguru import logger
from tqdm import tqdm

from .config import LoggingConfig


class LoggerConfig:
    """Configure loguru with a tqdm-compatible handler and a file handler."""

    def __init__(self, logging_config: LoggingConfig) -> None:
        """Initialize the logging system with two handlers.

        1. tqdm handler: outputs logs via tqdm.write to avoid progress-bar conflicts
        2. file handler: writes logs to log_dir using file_pattern with retention cleanup
        """
        logger.remove()
        logger.add(lambda msg: tqdm.write(msg, end=""), colorize=True)
        log_file_path = cast(Path, logging_config.log_dir).joinpath(
            logging_config.file_pattern
        )
        log_file_path.parent.mkdir(parents=True, exist_ok=True)
        logger.add(
            str(log_file_path),
            retention=logging_config.retention,
            level=logging_config.level,
            colorize=True,
        )
        sys.excepthook = self.handle_exception
        logger.info(
            f"\nLogging system initialized, output directory: {logging_config.log_dir}\n"
        )

    @staticmethod
    def handle_exception(
        exc_type: type[BaseException],
        exc_value: BaseException,
        exc_traceback: TracebackType | None,
    ) -> None:
        """Log uncaught exceptions with stack trace."""
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_traceback)
            return
        logger.opt(exception=(exc_type, exc_value, exc_traceback)).critical(
            "Uncaught exception occurred:"
        )
