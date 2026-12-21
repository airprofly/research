"""Hugging Face raw source using huggingface_hub and optional datasets."""

import importlib
from pathlib import Path
from typing import Any

from src.data.sources.base import (
    HuggingFaceMode,
    HuggingFaceSourceConfig,
    RawSourceResult,
    SourceFile,
    SourceKind,
    SourceManifest,
)


class HuggingFaceSource:
    """Download HF repository files or materialize an HF dataset locally."""

    def __init__(self, cfg: HuggingFaceSourceConfig) -> None:
        """Store source configuration.

        Args:
            cfg (HuggingFaceSourceConfig): Hugging Face source configuration.
        """
        self.cfg = cfg

    def _ensure_files(self, target_dir: Path) -> RawSourceResult:
        """Download configured repository files using huggingface_hub.

        Args:
            target_dir (Path): Directory receiving files at repo-relative paths.

        Returns:
            RawSourceResult: Downloaded files and manifest.

        Raises:
            RuntimeError: If huggingface_hub is unavailable or download fails.
        """
        try:
            hub: Any = importlib.import_module("huggingface_hub")
        except ImportError as exc:
            raise RuntimeError("huggingface_hub is required for HuggingFace files mode") from exc
        target_dir.mkdir(parents=True, exist_ok=True)
        # Download each configured file while preserving its repository path
        source_files: list[SourceFile] = []
        for rel_path in self.cfg.files:
            try:
                returned = hub.hf_hub_download(
                    repo_id=self.cfg.repo_id,
                    filename=rel_path,
                    repo_type="dataset",
                    revision=self.cfg.revision,
                    local_dir=str(target_dir),
                    endpoint=self.cfg.endpoint,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to download {self.cfg.repo_id}/{rel_path}: {exc}"
                ) from exc
            expected = target_dir.joinpath(rel_path)
            path = expected if expected.exists() else Path(str(returned))
            if not path.exists():
                raise RuntimeError(f"Downloaded file not found for {self.cfg.repo_id}/{rel_path}")
            source_files.append(
                SourceFile(
                    path=path,
                    relative_path=rel_path,
                    size=path.stat().st_size,
                )
            )
        # Record downloaded files in the source manifest
        return RawSourceResult(
            root=target_dir,
            files=tuple(item.path for item in source_files),
            manifest=SourceManifest(
                kind=SourceKind.HUGGINGFACE,
                files=tuple(source_files),
                repo_id=self.cfg.repo_id,
                revision=self.cfg.revision,
            ),
        )

    def _ensure_dataset(self, target_dir: Path) -> RawSourceResult:
        """Materialize an HF dataset to local Arrow storage when datasets is available.

        Args:
            target_dir (Path): Directory receiving the saved dataset.

        Returns:
            RawSourceResult: Raw result pointing at the saved dataset directory.

        Raises:
            RuntimeError: If the optional datasets package is unavailable or loading fails.
        """
        try:
            datasets: Any = importlib.import_module("datasets")
        except ImportError as exc:
            raise RuntimeError(
                "datasets package is required for HuggingFace datasets mode"
            ) from exc
        target_dir.mkdir(parents=True, exist_ok=True)
        dataset_dir = target_dir.joinpath("dataset")
        # Materialize the requested dataset split into local Arrow storage
        try:
            loaded = datasets.load_dataset(
                self.cfg.repo_id,
                self.cfg.subset,
                split=self.cfg.split,
                cache_dir=str(target_dir.joinpath("datasets_cache")),
            )
            if hasattr(loaded, "save_to_disk"):
                loaded.save_to_disk(str(dataset_dir))
            else:
                for split_name, split_data in loaded.items():
                    split_data.save_to_disk(str(dataset_dir.joinpath(str(split_name))))
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load Hugging Face dataset {self.cfg.repo_id}: {exc}"
            ) from exc
        source_file = SourceFile(
            path=dataset_dir,
            relative_path="dataset",
            size=0,
        )
        return RawSourceResult(
            root=target_dir,
            files=(dataset_dir,),
            manifest=SourceManifest(
                kind=SourceKind.HUGGINGFACE,
                files=(source_file,),
                repo_id=self.cfg.repo_id,
                revision=self.cfg.revision,
            ),
        )

    def ensure(self, target_dir: Path) -> RawSourceResult:
        """Ensure the configured Hugging Face source is available locally.

        Args:
            target_dir (Path): Directory for downloaded raw files/datasets.

        Returns:
            RawSourceResult: Resolved raw files and manifest.
        """
        if self.cfg.mode is HuggingFaceMode.FILES:
            return self._ensure_files(target_dir)
        return self._ensure_dataset(target_dir)
