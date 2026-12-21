"""HTTP raw source with resumable streaming download."""

import time
from pathlib import Path
from urllib.parse import urlparse

import httpx
from loguru import logger
from tqdm import tqdm

from src.data.sources.base import (
    HttpSourceConfig,
    RawSourceResult,
    SourceFile,
    SourceKind,
    SourceManifest,
)

DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_CHUNK_SIZE = 1024 * 1024
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_BACKOFF_SECONDS = 1.0
DEFAULT_MAX_RETRY_BACKOFF_SECONDS = 15.0


def download_file(
    url: str,
    target_path: Path,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_backoff: float = DEFAULT_RETRY_BACKOFF_SECONDS,
    max_retry_backoff: float = DEFAULT_MAX_RETRY_BACKOFF_SECONDS,
    resume: bool = True,
    expected_size: int | None = None,
) -> Path:
    """Download ``url`` to ``target_path`` atomically through a ``.part`` file.

    When ``resume`` is True, an existing ``.part`` file is continued with an HTTP
    ``Range`` request (falling back to a full overwrite if the server ignores the
    range). Failed attempts keep ``.part`` so the next attempt can resume.

    Args:
        url (str): Source URL.
        target_path (Path): Destination file path.
        timeout (float): HTTP timeout in seconds, default 30.0.
        chunk_size (int): Streaming chunk size in bytes, default 1 MiB.
        max_retries (int): Total attempts including the first, default 3.
        retry_backoff (float): Initial exponential backoff base in seconds, default 1.0.
        max_retry_backoff (float): Upper bound for exponential backoff in seconds,
            default 15.0.
        resume (bool): Whether to resume from an existing ``.part`` file, default True.
        expected_size (int | None): Expected total file size in bytes; verified
            before atomic replacement when set, default None.

    Returns:
        Path: Downloaded file path.

    Raises:
        RuntimeError: If all download attempts fail.
    """
    target_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = target_path.with_name(target_path.name + ".part")
    if not resume:
        temporary_path.unlink(missing_ok=True)
    attempts = max(1, max_retries)
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        # Resume from the existing .part file when present
        offset = temporary_path.stat().st_size if temporary_path.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset > 0 else {}
        try:
            with (
                httpx.Client(timeout=timeout, follow_redirects=True) as client,
                client.stream("GET", url, headers=headers) as response,
            ):
                if response.status_code == 416 and offset > 0:
                    temporary_path.unlink(missing_ok=True)
                    raise OSError(
                        "Range not satisfiable for existing .part file " + f"(offset={offset})"
                    )
                response.raise_for_status()
                mode = "ab" if response.status_code == 206 and offset > 0 else "wb"
                expected_bytes = _parse_content_length(response)
                if expected_size is not None:
                    total_bytes = expected_size
                elif expected_bytes is not None and mode == "ab":
                    total_bytes = offset + expected_bytes
                else:
                    total_bytes = expected_bytes
                initial_bytes = offset if mode == "ab" else 0
                written = 0
                # Stream response chunks into the .part file with progress
                with (
                    temporary_path.open(mode) as file,
                    tqdm(
                        total=total_bytes,
                        initial=initial_bytes,
                        unit="B",
                        unit_scale=True,
                        desc=target_path.name,
                    ) as progress,
                ):
                    for chunk in response.iter_bytes(chunk_size=chunk_size):
                        if chunk:
                            file.write(chunk)
                            written += len(chunk)
                            progress.update(len(chunk))
                # Validate byte counts before atomically replacing the target
                if expected_bytes is not None and written != expected_bytes:
                    raise OSError(
                        f"Incomplete download: received {written} of " + f"{expected_bytes} bytes"
                    )
                actual_size = temporary_path.stat().st_size
                if expected_size is not None and actual_size != expected_size:
                    raise OSError(
                        f"Size mismatch for {target_path}: got {actual_size}, "
                        + f"expected {expected_size}"
                    )
            temporary_path.replace(target_path)
            logger.success(f"Downloaded file: {target_path}")
            return target_path
        except (httpx.HTTPError, OSError) as error:
            # Retry transient failures with capped exponential backoff
            last_error = error
            logger.warning(f"Download attempt {attempt}/{attempts} failed for {url}: {error}")
            if attempt < attempts:
                delay = retry_backoff * 2 ** (attempt - 1)
                time.sleep(min(delay, max_retry_backoff))
    raise RuntimeError(f"Failed to download {url} to {target_path}: {last_error}") from last_error


def _parse_content_length(response: httpx.Response) -> int | None:
    """Parse the ``Content-Length`` header as a non-negative integer.

    Args:
        response (httpx.Response): Streaming HTTP response.

    Returns:
        int | None: Content length in bytes, or None when absent or invalid.
    """
    raw_value = response.headers.get("content-length")
    if raw_value is None or not raw_value.isdigit():
        return None
    return int(raw_value)


class HttpSource:
    """Download a single configured URL into the raw directory."""

    def __init__(self, cfg: HttpSourceConfig) -> None:
        """Store source configuration.

        Args:
            cfg (HttpSourceConfig): HTTP source configuration.
        """
        self.cfg = cfg

    def _filename(self) -> str:
        """Resolve the target filename from config or URL.

        Returns:
            str: Target filename.

        Raises:
            ValueError: If no filename can be derived.
        """
        if self.cfg.filename:
            return self.cfg.filename
        name = Path(urlparse(self.cfg.url).path).name
        if not name:
            raise ValueError(f"Cannot infer filename from URL {self.cfg.url!r}; set filename")
        return name

    def ensure(self, target_dir: Path) -> RawSourceResult:
        """Download the configured URL when absent and return its path.

        Args:
            target_dir (Path): Directory where downloaded raw files are stored.

        Returns:
            RawSourceResult: Downloaded file result and manifest.

        Raises:
            RuntimeError: If the download fails.
        """
        target_dir.mkdir(parents=True, exist_ok=True)
        filename = self._filename()
        target = target_dir.joinpath(filename)
        if not target.exists() or target.stat().st_size == 0:
            try:
                download_file(self.cfg.url, target)
            except Exception as exc:
                raise RuntimeError(f"Failed to download {self.cfg.url} -> {target}: {exc}") from exc
        source_file = SourceFile(
            path=target,
            relative_path=filename,
            size=target.stat().st_size,
        )
        return RawSourceResult(
            root=target_dir,
            files=(target,),
            manifest=SourceManifest(
                kind=SourceKind.HTTP,
                files=(source_file,),
            ),
        )
