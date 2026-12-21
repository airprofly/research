"""Persistent prepared-cache storage with manifest validation."""

import hashlib
import json
import shutil
import tempfile
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import asdict, is_dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any, ClassVar, Generic, Protocol, TypeVar, cast

import numpy as np
from loguru import logger

from src.data.preparation.artifact import (
    PreparedManifest,
    PreparedTimeSeries,
    ScalerStats,
)
from src.data.preparation.splits import SplitPositions
from src.data.sources.base import SourceFile, SourceKind, SourceManifest
from src.data.specs import ModalityKind, TimeFeatureFreq, TimeSeriesSpec

SCHEMA_VERSION = 1
VALUES_FILE = "values.npy"
TIME_FEATURES_FILE = "time_features.npy"
SCALER_FILE = "scaler.json"
POSITIONS_DIR = "positions"
SPLIT_NAMES = ("train", "valid", "test")


def _split_position_file(split_name: str) -> str:
    """Return the relative cache path for one split's positions.

    Args:
        split_name (str): Split field name such as ``train``.

    Returns:
        str: Relative path under the cache directory.
    """
    return f"{POSITIONS_DIR}/{split_name}.npy"


class PreparedArtifact(Protocol):
    """Any prepared artifact carrying cache provenance metadata."""

    @property
    def manifest(self) -> PreparedManifest:
        """Return cache provenance metadata."""
        ...


T = TypeVar("T", bound=PreparedArtifact)


def _json_default(value: object) -> object:
    """Convert config values into JSON-safe primitives.

    Args:
        value (object): Value to convert.

    Returns:
        object: JSON-serializable value.
    """
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(cast(Any, value))
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


def compute_config_digest(payload: object) -> str:
    """Compute a deterministic digest for preprocessing configuration.

    Args:
        payload (object): Config values or mapping to hash.

    Returns:
        str: SHA-256 hex digest.
    """
    encoded = json.dumps(
        payload,
        sort_keys=True,
        default=_json_default,
        ensure_ascii=False,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _source_manifest_to_dict(manifest: SourceManifest) -> dict[str, Any]:
    """Serialize ``SourceManifest`` to JSON-compatible data.

    Args:
        manifest (SourceManifest): Source provenance.

    Returns:
        dict[str, Any]: Serialized manifest.
    """
    return {
        "kind": manifest.kind.value,
        "repo_id": manifest.repo_id,
        "revision": manifest.revision,
        "files": [
            {
                "path": str(item.path),
                "relative_path": item.relative_path,
                "size": item.size,
            }
            for item in manifest.files
        ],
    }


def _source_manifest_from_dict(data: dict[str, Any]) -> SourceManifest:
    """Deserialize ``SourceManifest`` from JSON data.

    Args:
        data (dict[str, Any]): Serialized manifest.

    Returns:
        SourceManifest: Parsed source manifest.
    """
    files = tuple(
        SourceFile(
            path=Path(str(item["path"])),
            relative_path=str(item["relative_path"]),
            size=int(item["size"]),
        )
        for item in data["files"]
    )
    return SourceManifest(
        kind=SourceKind(str(data["kind"])),
        files=files,
        repo_id=str(data["repo_id"]) if data.get("repo_id") is not None else None,
        revision=(str(data["revision"]) if data.get("revision") is not None else None),
    )


def _spec_to_dict(spec: TimeSeriesSpec) -> dict[str, Any]:
    """Serialize ``TimeSeriesSpec`` to JSON-compatible data.

    Args:
        spec (TimeSeriesSpec): Time-series spec.

    Returns:
        dict[str, Any]: Serialized spec.
    """
    return {
        "kind": spec.kind.value,
        "n_vars": spec.n_vars,
        "seq_len": spec.seq_len,
        "pred_len": spec.pred_len,
        "freq": spec.freq.value,
        "n_history_time_features": spec.n_history_time_features,
        "n_future_time_features": spec.n_future_time_features,
    }


def _spec_from_dict(data: dict[str, Any]) -> TimeSeriesSpec:
    """Deserialize ``TimeSeriesSpec`` from JSON data.

    Args:
        data (dict[str, Any]): Serialized spec.

    Returns:
        TimeSeriesSpec: Parsed spec.
    """
    return TimeSeriesSpec(
        kind=ModalityKind(str(data["kind"])),
        n_vars=int(data["n_vars"]),
        seq_len=int(data["seq_len"]),
        pred_len=int(data["pred_len"]),
        freq=TimeFeatureFreq(str(data["freq"])),
        n_history_time_features=int(data["n_history_time_features"]),
        n_future_time_features=int(data["n_future_time_features"]),
    )


class PreparedStore(ABC, Generic[T]):
    """Persist and load prepared artifacts atomically on disk."""

    schema_version: ClassVar[int]

    def __init__(self, cache_dir: Path) -> None:
        """Initialize a store rooted at ``cache_dir``.

        Args:
            cache_dir (Path): Target preprocessing cache directory.
        """
        self.cache_dir = Path(cache_dir)

    def load(self, *, config_digest: str) -> T | None:
        """Load a valid prepared artifact for ``config_digest``.

        Args:
            config_digest (str): Digest of the current preprocessing config.

        Returns:
            T | None: Loaded artifact, or None when missing, stale, incomplete,
            or corrupt.
        """
        # Check that the manifest and modality-specific cache files exist
        manifest_path = self.cache_dir.joinpath("manifest.json")
        required = (
            manifest_path,
            *(self.cache_dir.joinpath(item) for item in self._required_relative_paths()),
        )
        if any(not path.exists() for path in required):
            return None
        try:
            # Validate schema version and config digest before trusting the cache
            manifest_raw: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
            if int(manifest_raw.get("schema_version", -1)) != self.schema_version:
                logger.warning(f"[cache] schema mismatch at {self.cache_dir}; rebuilding")
                return None
            if str(manifest_raw.get("config_digest")) != config_digest:
                logger.warning(f"[cache] config digest mismatch at {self.cache_dir}; rebuilding")
                return None
            # Delegate artifact deserialization to the modality implementation
            return self._read_artifact(manifest_raw, config_digest)
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            logger.warning(f"[cache] failed to load {self.cache_dir} ({exc}); rebuilding")
            return None

    def save(self, prepared: T) -> None:
        """Atomically persist a prepared artifact to ``cache_dir``.

        Args:
            prepared (T): Prepared artifact to persist.

        Raises:
            RuntimeError: If writing or atomically replacing the cache fails.
        """
        self.cache_dir.parent.mkdir(parents=True, exist_ok=True)
        temp_dir = Path(
            tempfile.mkdtemp(
                prefix=f".{self.cache_dir.name}.tmp-",
                dir=self.cache_dir.parent,
            )
        )
        raw_dir = self.cache_dir.joinpath("raw")
        raw_backup: Path | None = None
        try:
            # Write modality arrays, metadata, and the shared manifest
            self._write_artifact(temp_dir, prepared)
            manifest_payload = {
                "schema_version": self.schema_version,
                "config_digest": prepared.manifest.config_digest,
                **self._serialize_manifest(prepared),
            }
            temp_dir.joinpath("manifest.json").write_text(
                json.dumps(manifest_payload, indent=2),
                encoding="utf-8",
            )
            # Preserve raw files while atomically swapping the cache directory
            if raw_dir.exists():
                raw_backup = self.cache_dir.parent.joinpath(
                    f".{self.cache_dir.name}.raw-{uuid.uuid4().hex}"
                )
                raw_dir.replace(raw_backup)
            if self.cache_dir.exists():
                shutil.rmtree(self.cache_dir)
            temp_dir.replace(self.cache_dir)
            if raw_backup is not None:
                raw_backup.replace(self.cache_dir.joinpath("raw"))
        except Exception as exc:
            # Clean up staging output and restore the preserved raw directory
            shutil.rmtree(temp_dir, ignore_errors=True)
            if raw_backup is not None and raw_backup.exists():
                target = self.cache_dir.joinpath("raw")
                try:
                    if target.exists():
                        shutil.rmtree(target, ignore_errors=True)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    raw_backup.replace(target)
                except OSError:
                    pass
            if isinstance(exc, RuntimeError):
                raise
            raise RuntimeError(f"Failed to save prepared cache at {self.cache_dir}: {exc}") from exc

    def ensure(
        self,
        *,
        config_digest: str,
        build: Callable[[], T],
    ) -> T:
        """Return a cached artifact or build and persist a fresh one.

        Args:
            config_digest (str): Digest of the current preprocessing config.
            build (Callable[[], T]): Builder invoked on cache miss.

        Returns:
            T: Loaded or newly built artifact.
        """
        loaded = self.load(config_digest=config_digest)
        if loaded is not None:
            return loaded
        built = build()
        manifest = replace(built.manifest, config_digest=config_digest)
        prepared = self._replace_manifest(built, manifest)
        self.save(prepared)
        return prepared

    @abstractmethod
    def _required_relative_paths(self) -> tuple[str, ...]:
        """Return artifact files required for a cache hit.

        Returns:
            tuple[str, ...]: Relative paths under ``cache_dir``.
        """
        ...

    @abstractmethod
    def _read_artifact(self, manifest_raw: dict[str, Any], config_digest: str) -> T:
        """Deserialize an artifact from validated manifest data.

        Args:
            manifest_raw (dict[str, Any]): Parsed ``manifest.json``.
            config_digest (str): Validated configuration digest.

        Returns:
            T: Deserialized prepared artifact.
        """
        ...

    @abstractmethod
    def _write_artifact(self, target_dir: Path, prepared: T) -> None:
        """Write modality-specific arrays and metadata into ``target_dir``.

        Args:
            target_dir (Path): Staging directory receiving cache files.
            prepared (T): Prepared artifact to serialize.
        """
        ...

    @abstractmethod
    def _serialize_manifest(self, prepared: T) -> dict[str, Any]:
        """Serialize modality-specific manifest fields.

        Args:
            prepared (T): Prepared artifact to serialize.

        Returns:
            dict[str, Any]: Additional ``manifest.json`` fields.
        """
        ...

    @abstractmethod
    def _replace_manifest(self, prepared: T, manifest: PreparedManifest) -> T:
        """Return a copy of ``prepared`` carrying ``manifest``.

        Args:
            prepared (T): Prepared artifact to copy.
            manifest (PreparedManifest): Updated manifest.

        Returns:
            T: Artifact with the updated manifest.
        """
        ...


class TimeSeriesPreparedStore(PreparedStore[PreparedTimeSeries]):
    """Persist and load time-series prepared artifacts on disk."""

    schema_version = SCHEMA_VERSION

    def _required_relative_paths(self) -> tuple[str, ...]:
        """Return required time-series cache files.

        Returns:
            tuple[str, ...]: Relative cache file paths.
        """
        return (
            VALUES_FILE,
            TIME_FEATURES_FILE,
            SCALER_FILE,
            *(_split_position_file(name) for name in SPLIT_NAMES),
        )

    def _read_artifact(
        self, manifest_raw: dict[str, Any], config_digest: str
    ) -> PreparedTimeSeries:
        """Deserialize a time-series artifact from cache files.

        Args:
            manifest_raw (dict[str, Any]): Parsed ``manifest.json``.
            config_digest (str): Validated configuration digest.

        Returns:
            PreparedTimeSeries: Deserialized time-series artifact.
        """
        # Deserialize metadata, scaler statistics, values, and time features
        manifest = PreparedManifest(
            schema_version=self.schema_version,
            source_manifest=_source_manifest_from_dict(manifest_raw["source_manifest"]),
            config_digest=config_digest,
        )
        spec = _spec_from_dict(manifest_raw["spec"])
        scaler_raw: dict[str, Any] = json.loads(
            self.cache_dir.joinpath(SCALER_FILE).read_text(encoding="utf-8")
        )
        stats = ScalerStats(
            mean=np.asarray(scaler_raw["mean"], dtype=np.float32),
            std=np.asarray(scaler_raw["std"], dtype=np.float32),
            scale_enabled=bool(scaler_raw["scale_enabled"]),
        )
        values = np.load(self.cache_dir.joinpath(VALUES_FILE))
        time_features = np.load(self.cache_dir.joinpath(TIME_FEATURES_FILE))
        # Load split positions and assemble the prepared artifact
        split_positions = SplitPositions(
            **{
                name: np.load(self.cache_dir.joinpath(_split_position_file(name)))
                for name in SPLIT_NAMES
            }
        )
        return PreparedTimeSeries(
            values=values,
            time_features=time_features,
            split_positions=split_positions,
            spec=spec,
            stats=stats,
            manifest=manifest,
        )

    def _write_artifact(self, target_dir: Path, prepared: PreparedTimeSeries) -> None:
        """Write time-series arrays and scaler metadata into ``target_dir``.

        Args:
            target_dir (Path): Staging directory receiving cache files.
            prepared (PreparedTimeSeries): Prepared artifact to serialize.
        """
        # Write arrays and scaler metadata into the staging directory
        np.save(target_dir.joinpath(VALUES_FILE), prepared.values)
        np.save(target_dir.joinpath(TIME_FEATURES_FILE), prepared.time_features)
        positions_dir = target_dir.joinpath(POSITIONS_DIR)
        positions_dir.mkdir(parents=True, exist_ok=True)
        for name in SPLIT_NAMES:
            np.save(positions_dir.joinpath(f"{name}.npy"), getattr(prepared.split_positions, name))
        scaler_payload = {
            "mean": prepared.stats.mean.tolist(),
            "std": prepared.stats.std.tolist(),
            "scale_enabled": prepared.stats.scale_enabled,
        }
        target_dir.joinpath(SCALER_FILE).write_text(
            json.dumps(scaler_payload, indent=2),
            encoding="utf-8",
        )

    def _serialize_manifest(self, prepared: PreparedTimeSeries) -> dict[str, Any]:
        """Serialize time-series manifest fields.

        Args:
            prepared (PreparedTimeSeries): Prepared artifact to serialize.

        Returns:
            dict[str, Any]: Time-series manifest fields.
        """
        return {
            "source_manifest": _source_manifest_to_dict(prepared.manifest.source_manifest),
            "spec": _spec_to_dict(prepared.spec),
        }

    def _replace_manifest(
        self, prepared: PreparedTimeSeries, manifest: PreparedManifest
    ) -> PreparedTimeSeries:
        """Return a copy of ``prepared`` carrying ``manifest``.

        Args:
            prepared (PreparedTimeSeries): Prepared artifact to copy.
            manifest (PreparedManifest): Updated manifest.

        Returns:
            PreparedTimeSeries: Artifact with the updated manifest.
        """
        return replace(prepared, manifest=manifest)
