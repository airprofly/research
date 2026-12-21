"""Loguru logging setup with tqdm-compatible and rank-aware file handlers."""

import socket
import sys
from pathlib import Path
from types import TracebackType
from typing import cast

from loguru import logger
from tqdm import tqdm

from src.core.distributed import current_rank, is_main_process

from .common import LoggingConfig


class LoggerConfig:
    """Configure loguru with a tqdm handler and a main-process file handler."""

    def __init__(self, logging_config: LoggingConfig) -> None:
        """Initialize the logging system.

        Every process gets a tqdm-compatible console handler; the file handler is
        installed only on the main process (rank 0) to avoid concurrent writes.

        1. tqdm handler: outputs logs via tqdm.write to avoid progress-bar conflicts
        2. file handler: main process writes logs to log_dir using file_pattern
        """
        rank = current_rank()
        logger.remove()
        logger.add(
            lambda msg: tqdm.write(msg, end=""),
            colorize=sys.stdout.isatty(),
        )
        if is_main_process():
            log_file_path = cast(Path, logging_config.log_dir).joinpath(logging_config.file_pattern)
            self._add_file_handler(log_file_path, logging_config)
            output_dir = logging_config.log_dir
            logger.info(f"\nLogging system initialized, output directory: {output_dir}\n")
        if logging_config.write_per_rank_log:
            per_rank_path = Path(
                logging_config.per_rank_log_path.format(hostname=socket.gethostname(), rank=rank)
            )
            self._add_file_handler(per_rank_path, logging_config)
        sys.excepthook = self.handle_exception

    @staticmethod
    def _add_file_handler(log_file_path: Path, logging_config: LoggingConfig) -> None:
        """Attach a loguru file handler.

        Args:
            log_file_path (Path): Target log file path.
            logging_config (LoggingConfig): Logging configuration.
        """
        log_file_path.parent.mkdir(parents=True, exist_ok=True)
        logger.add(
            str(log_file_path),
            level=logging_config.level,
            colorize=False,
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
