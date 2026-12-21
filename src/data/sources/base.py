"""Raw source contracts shared by source implementations and readers."""

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path


class SourceKind(StrEnum):
    """Supported raw data source types.

    Values:
        - ``HTTP`` (``http``): single-file HTTP download;
        - ``HUGGINGFACE`` (``huggingface``): Hugging Face repository source.
    """

    HTTP = "http"
    HUGGINGFACE = "huggingface"


class HuggingFaceMode(StrEnum):
    """How Hugging Face repositories are accessed.

    Values:
        - ``FILES`` (``files``): download configured repo-relative files;
        - ``DATASETS`` (``datasets``): load datasets via the optional datasets backend.
    """

    FILES = "files"
    DATASETS = "datasets"


@dataclass(frozen=True)
class SourceFile:
    """One resolved local raw file produced by a source.

    Attributes:
        path (Path): Local file path.
        relative_path (str): Path relative to the raw root.
        size (int): File size in bytes.
    """

    path: Path
    relative_path: str
    size: int


@dataclass(frozen=True)
class SourceManifest:
    """Provenance metadata for resolved raw files.

    Attributes:
        kind (SourceKind): Source kind that produced the files.
        files (tuple[SourceFile, ...]): Resolved source files.
        repo_id (str | None): Hugging Face repository id when applicable.
        revision (str | None): Hugging Face revision when applicable.
    """

    kind: SourceKind
    files: tuple[SourceFile, ...]
    repo_id: str | None = None
    revision: str | None = None


@dataclass(frozen=True)
class RawSourceResult:
    """Raw source resolution result consumed by readers.

    Attributes:
        root (Path): Base directory for resolving relative paths.
        files (tuple[Path, ...]): Resolved raw file paths.
        manifest (SourceManifest): Source provenance metadata.
    """

    root: Path
    files: tuple[Path, ...]
    manifest: SourceManifest


@dataclass(frozen=True, kw_only=True)
class HttpSourceConfig:
    """Configuration for a single-file HTTP source.

    Attributes:
        kind (SourceKind): Source kind, fixed to ``http``.
        url (str): Download URL.
        filename (str | None): Target filename; defaults to the URL basename.
    """

    kind: SourceKind = SourceKind.HTTP
    url: str
    filename: str | None = None

    def __post_init__(self) -> None:
        if not self.url:
            raise ValueError("HttpSourceConfig requires a non-empty url")


@dataclass(frozen=True, kw_only=True)
class HuggingFaceSourceConfig:
    """Configuration for a Hugging Face repository source.

    Attributes:
        kind (SourceKind): Source kind, fixed to ``huggingface``.
        repo_id (str): Repository id, for example ``stable-ai/TSDBench``.
        revision (str): Repository revision, branch, or commit, default ``main``.
        mode (HuggingFaceMode): Access mode:
            - ``HuggingFaceMode.FILES`` (``files``): download ``files`` directly;
            - ``HuggingFaceMode.DATASETS`` (``datasets``): load via HF datasets.
        files (tuple[str, ...]): Repository-relative file paths for files mode.
        subset (str | None): Dataset subset/config name for datasets mode.
        split (str | None): Dataset split name for datasets mode.
        endpoint (str | None): Optional Hugging Face endpoint or mirror.
    """

    kind: SourceKind = SourceKind.HUGGINGFACE
    repo_id: str
    revision: str = "main"
    mode: HuggingFaceMode = HuggingFaceMode.FILES
    files: tuple[str, ...] = ()
    subset: str | None = None
    split: str | None = None
    endpoint: str | None = None

    def __post_init__(self) -> None:
        if not self.repo_id:
            raise ValueError("HuggingFaceSourceConfig requires a non-empty repo_id")
        object.__setattr__(self, "files", tuple(str(item) for item in self.files))
        object.__setattr__(self, "mode", HuggingFaceMode(self.mode))
        if self.mode is HuggingFaceMode.FILES and not self.files:
            raise ValueError("HuggingFace files mode requires non-empty files")


SourceConfig = HttpSourceConfig | HuggingFaceSourceConfig
