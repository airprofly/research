"""Download TSDBench forecasting tasks and build normalized per-task caches."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import yaml
from loguru import logger

REPO_ID = "stable-ai/TSDBench"
DEFAULT_ENDPOINT = "https://hf-mirror.com"
SPLIT_ALIASES = {
    "training": "train",
    "validation": "valid",
    "val": "valid",
    "valid": "valid",
    "dev": "valid",
    "testing": "test",
    "test": "test",
}


@dataclass(frozen=True)
class TaskSpec:
    """Description of one TSDBench forecasting task.

    Attributes:
        paper_name (str): Dataset name as used in the paper (output/report key).
        dataset (str): TSDBench directory name on Hugging Face.
        task (str): TSDBench task id.
        data_file (str): Relative path of the target time-series file on HF.
        mode (str): File layout, ``wide`` (time x node HDF5) or ``long``.
        id_col (str | None): Node id column for long files.
        time_col (str | None): Timestamp column for long files.
        field (str): Target field name.
    """

    paper_name: str
    dataset: str
    task: str
    data_file: str
    mode: Literal["wide", "long"]
    id_col: str | None
    time_col: str | None
    field: str


TASK_SPECS: tuple[TaskSpec, ...] = (
    TaskSpec(
        paper_name="ClimateSet_500km",
        dataset="Climateset_500km",
        task="climate_response_forecasting",
        data_file=(
            "Climateset_500km/input_multimodal/time_series/climate_monthly/values.csv"
        ),
        mode="long",
        id_col="episode_id",
        time_col="timestamp",
        field="pr",
    ),
    TaskSpec(
        paper_name="LargeST",
        dataset="LargeST",
        task="traffic_flow_forecasting",
        data_file=("LargeST/input_multimodal/time_series/traffic_flow/ca_his_2019.h5"),
        mode="wide",
        id_col=None,
        time_col=None,
        field="traffic_flow",
    ),
    TaskSpec(
        paper_name="M5",
        dataset="M5",
        task="episode_unit_sales_forecasting",
        data_file="M5/input_multimodal/time_series/unit_sales/unit_sales.h5",
        mode="wide",
        id_col=None,
        time_col=None,
        field="unit_sales",
    ),
    TaskSpec(
        paper_name="METR-LA",
        dataset="METR-LA",
        task="traffic_speed_forecasting",
        data_file=("METR-LA/input_multimodal/time_series/traffic_speed/METR-LA.h5"),
        mode="wide",
        id_col=None,
        time_col=None,
        field="traffic_speed",
    ),
    TaskSpec(
        paper_name="Mosqlimate_Dengue",
        dataset="Mosqlimate_Dengue",
        task="cases_log_forecasting",
        data_file=(
            "Mosqlimate_Dengue/input_multimodal/time_series/raw_cases/raw_cases.parquet"
        ),
        mode="long",
        id_col="node_id",
        time_col="timestamp",
        field="raw_cases",
    ),
    TaskSpec(
        paper_name="SDWPF",
        dataset="SDWPF",
        task="sdwpf_power_forecasting",
        data_file=("SDWPF/input_multimodal/time_series/sdwpf_scada/values.csv"),
        mode="long",
        id_col="episode_id",
        time_col="timestamp",
        field="Patv",
    ),
    TaskSpec(
        paper_name="Store_Sales",
        dataset="Store_Sales",
        task="sales_flow_forecasting",
        data_file="Store_Sales/input_multimodal/time_series/sales/sales.h5",
        mode="wide",
        id_col=None,
        time_col=None,
        field="sales",
    ),
    TaskSpec(
        paper_name="TaxiBJ",
        dataset="TaxiBJ",
        task="multi_step_traffic_forecasting",
        data_file="TaxiBJ/input_multimodal/time_series/inflow/inflow.h5",
        mode="wide",
        id_col=None,
        time_col=None,
        field="inflow",
    ),
    TaskSpec(
        paper_name="Terra",
        dataset="Terra",
        task="precipitation_forecasting",
        data_file=("Terra/input_multimodal/time_series/precipitation/precipitation.h5"),
        mode="wide",
        id_col=None,
        time_col=None,
        field="precipitation",
    ),
    TaskSpec(
        paper_name="US_Covid_Google",
        dataset="US_Covid_Google",
        task="weekly_cases_forecasting",
        data_file=(
            "US_Covid_Google/input_multimodal/time_series/"
            "weekly_cases_raw/weekly_cases_raw.csv"
        ),
        mode="long",
        id_col="node_id",
        time_col="week_start",
        field="weekly_cases_raw",
    ),
)


def cache_dir_for(data_dir: Path, spec: TaskSpec) -> Path:
    """Return the cache directory for one task.

    Args:
        data_dir (Path): Root data directory.
        spec (TaskSpec): Task specification.

    Returns:
        Path: Directory holding ``values.npy`` and ``meta.json``.
    """
    return data_dir.joinpath("TSDBench", "cache", spec.dataset, spec.task)


def _remote_size(url: str) -> int | None:
    """Read Content-Length of a remote file using curl.

    Args:
        url (str): Remote URL.

    Returns:
        int | None: File size in bytes when reported.
    """
    result = subprocess.run(
        ["curl", "-sSIL", "--max-time", "30", url],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return None
    sizes = re.findall(r"content-length:\s*(\d+)", result.stdout, re.IGNORECASE)
    return int(sizes[-1]) if sizes else None


def download_file(
    rel_path: str,
    raw_dir: Path,
    endpoint: str,
    *,
    force: bool = False,
) -> Path:
    """Download one file from the TSDBench Hugging Face repository.

    Args:
        rel_path (str): Path relative to the repository root.
        raw_dir (Path): Local directory mirroring the repository layout.
        endpoint (str): Hugging Face endpoint or mirror base URL.
        force (bool): Re-download even when a complete local file exists.

    Returns:
        Path: Local path of the downloaded file.

    Raises:
        RuntimeError: If curl fails to download the file.
    """
    target = raw_dir.joinpath(rel_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"{endpoint.rstrip('/')}/datasets/{REPO_ID}/resolve/main/{rel_path}"
    expected = _remote_size(url)
    if (
        not force
        and target.exists()
        and expected is not None
        and target.stat().st_size == expected
    ):
        logger.info(f"[download] reuse {rel_path} ({expected} bytes)")
        return target
    command = [
        "curl",
        "-sS",
        "-L",
        "--fail",
        "--retry",
        "3",
        "--retry-delay",
        "3",
        "--connect-timeout",
        "30",
        "-C",
        "-",
        "-o",
        str(target),
        url,
    ]
    logger.info(f"[download] {rel_path} -> {target}")
    attempts = 8
    for attempt in range(1, attempts + 1):
        result = subprocess.run(command, check=False)
        if result.returncode == 0:
            break
        logger.warning(
            f"[download] attempt {attempt}/{attempts} failed for {rel_path} "
            f"(curl exit {result.returncode})"
        )
        if attempt == attempts:
            raise RuntimeError(
                f"Failed to download {url} (curl exit {result.returncode})"
            )
        time.sleep(min(3 * attempt, 15))
    if expected is not None and target.stat().st_size != expected:
        raise RuntimeError(
            f"Size mismatch for {rel_path}: got {target.stat().st_size}, "
            f"expected {expected}"
        )
    return target


def _parse_task_config(task_yaml: Path, expected_field: str) -> tuple[int, int]:
    """Parse lookback length and forecast horizon from ``task.yaml``.

    Args:
        task_yaml (Path): Path to the task YAML file.
        expected_field (str): Target field expected by the task spec.

    Returns:
        tuple[int, int]: Lookback length and forecast horizon.

    Raises:
        ValueError: If the target field or window lengths are missing.
    """
    config = yaml.safe_load(task_yaml.read_text(encoding="utf-8"))
    prediction = config.get("prediction") or {}
    target_field = str(prediction.get("field"))
    if target_field != expected_field:
        raise ValueError(
            f"Target field mismatch in {task_yaml}: "
            f"expected {expected_field!r}, got {target_field!r}"
        )
    lookback: int | None = None
    for item in (config.get("inputs") or {}).get("time_series", []):
        fields = item.get("fields")
        field_list = fields if isinstance(fields, list) else [fields]
        if target_field in field_list:
            lookback = int((item.get("window") or {})["length"])
            break
    if lookback is None:
        raise ValueError(f"Target field {target_field!r} not found in {task_yaml}")
    horizon = int((prediction.get("horizon") or {})["length"])
    return lookback, horizon


def _read_wide_hdf(path: Path) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Read a wide time x node HDF5 table.

    Args:
        path (Path): HDF5 file path.

    Returns:
        tuple[np.ndarray, pd.DatetimeIndex]: Values of shape ``[nodes, time]``
        and sorted timestamps.
    """
    frame = pd.read_hdf(path)
    timestamps = pd.to_datetime(frame.index)
    order = np.argsort(timestamps.values)
    timestamps = timestamps[order]
    values = frame.to_numpy(dtype=np.float32)[order].T.copy()
    del frame
    return values, pd.DatetimeIndex(timestamps)


def _read_long_file(
    path: Path,
    id_col: str,
    time_col: str,
    field: str,
) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Read a long-format time-series file (CSV or Parquet) into a matrix.

    Args:
        path (Path): Data file path.
        id_col (str): Node id column name.
        time_col (str): Timestamp column name.
        field (str): Target field column name.

    Returns:
        tuple[np.ndarray, pd.DatetimeIndex]: Values of shape ``[nodes, time]``
        and sorted timestamps.
    """
    suffix = path.suffix.lower()
    if suffix in (".parquet", ".pq"):
        frame = pd.read_parquet(path, columns=[id_col, time_col, field])
    else:
        frame = pd.read_csv(
            path,
            usecols=[id_col, time_col, field],
            dtype={field: np.float32},
        )
    frame = frame.rename(columns={id_col: "_node", time_col: "_time", field: "_value"})
    frame["_time"] = pd.to_datetime(frame["_time"])
    if not frame.duplicated(["_node", "_time"]).any():
        pivot = frame.pivot(index="_node", columns="_time", values="_value")
    else:
        pivot = frame.pivot_table(
            index="_node",
            columns="_time",
            values="_value",
            aggfunc="last",
        )
    del frame
    pivot = pivot.sort_index(axis=0).sort_index(axis=1)
    values = np.ascontiguousarray(pivot.to_numpy(dtype=np.float32))
    timestamps = pd.DatetimeIndex(pivot.columns)
    del pivot
    return values, timestamps


def _normalize_split_name(value: object) -> str:
    """Map a split label from ``splits.csv`` to train/valid/test.

    Args:
        value (object): Raw split label.

    Returns:
        str: Normalized split name.
    """
    text = str(value).strip().lower()
    return SPLIT_ALIASES.get(text, text)


def _split_positions(
    splits_csv: Path,
    timestamps: pd.DatetimeIndex,
    lookback: int,
    horizon: int,
) -> tuple[dict[str, list[int]], dict[str, int]]:
    """Resolve valid sample positions for each split.

    Args:
        splits_csv (Path): TSDBench splits file.
        timestamps (pd.DatetimeIndex): Sorted timestamps of the target series.
        lookback (int): Historical window length.
        horizon (int): Forecast horizon length.

    Returns:
        tuple[dict[str, list[int]], dict[str, int]]: Valid positions per split
        and raw row counts per split.
    """
    frame = pd.read_csv(splits_csv)
    split_times = pd.to_datetime(frame["timestamp"])
    positions = timestamps.get_indexer(split_times)
    n_times = len(timestamps)
    result: dict[str, list[int]] = {"train": [], "valid": [], "test": []}
    raw_counts: dict[str, int] = {"train": 0, "valid": 0, "test": 0}
    for raw_split, pos in zip(frame["split"], positions):
        split = _normalize_split_name(raw_split)
        if split not in result:
            continue
        raw_counts[split] += 1
        pos_int = int(pos)
        if pos_int < 0:
            continue
        if pos_int - lookback + 1 < 0:
            continue
        if pos_int + 1 + horizon > n_times:
            continue
        result[split].append(pos_int)
    return result, raw_counts


def prepare_task(
    spec: TaskSpec,
    *,
    data_dir: Path,
    raw_dir: Path,
    endpoint: str,
    force: bool = False,
) -> dict[str, object]:
    """Download one task and write its normalized cache.

    Args:
        spec (TaskSpec): Task specification.
        data_dir (Path): Root data directory.
        raw_dir (Path): Raw download directory.
        endpoint (str): Hugging Face endpoint or mirror.
        force (bool): Rebuild the cache even if it already exists.

    Returns:
        dict[str, object]: Cache metadata written to ``meta.json``.
    """
    cache_dir = cache_dir_for(data_dir, spec)
    meta_path = cache_dir.joinpath("meta.json")
    values_path = cache_dir.joinpath("values.npy")
    if not force and meta_path.exists() and values_path.exists():
        logger.info(
            f"[prepare] reuse cache {spec.paper_name}/{spec.task} at {cache_dir}"
        )
        return json.loads(meta_path.read_text(encoding="utf-8"))

    task_yaml = download_file(
        f"{spec.dataset}/tasks/{spec.task}/task.yaml",
        raw_dir,
        endpoint,
        force=force,
    )
    splits_csv = download_file(
        f"{spec.dataset}/tasks/{spec.task}/splits.csv",
        raw_dir,
        endpoint,
        force=force,
    )
    lookback, horizon = _parse_task_config(task_yaml, spec.field)
    data_path = download_file(
        spec.data_file,
        raw_dir,
        endpoint,
        force=force,
    )
    logger.info(f"[prepare] reading {spec.paper_name}/{spec.task} from {data_path}")
    if spec.mode == "wide":
        raw_values, timestamps = _read_wide_hdf(data_path)
    else:
        if spec.id_col is None or spec.time_col is None:
            raise ValueError(f"Long-format task {spec.paper_name} needs id/time cols")
        raw_values, timestamps = _read_long_file(
            data_path, spec.id_col, spec.time_col, spec.field
        )
    if not timestamps.is_unique or not timestamps.is_monotonic_increasing:
        raise ValueError(f"Timestamps for {spec.paper_name} are not sorted/unique")
    positions, raw_counts = _split_positions(splits_csv, timestamps, lookback, horizon)
    if not positions["train"]:
        raise ValueError(f"No valid training samples for {spec.paper_name}")
    if len(positions["train"]) != raw_counts["train"]:
        logger.warning(
            f"[prepare] {spec.paper_name}: filtered train rows "
            f"{raw_counts['train']} -> {len(positions['train'])}"
        )
    train_positions = np.asarray(positions["train"], dtype=np.int64)
    columns = np.unique(
        np.concatenate(
            [
                np.arange(pos - lookback + 1, pos + 1, dtype=np.int64)
                for pos in train_positions
            ]
        )
    )
    train_subset = raw_values[:, columns]
    nan_fraction = float(np.isnan(train_subset).mean())
    mean = float(np.nanmean(train_subset, dtype=np.float64))
    std = float(np.nanstd(train_subset, dtype=np.float64))
    if not np.isfinite(std) or std == 0.0:
        std = 1.0
    del train_subset
    normalized = (raw_values - np.float32(mean)) / np.float32(std)
    del raw_values
    np.nan_to_num(normalized, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(values_path, normalized.astype(np.float32, copy=False))
    meta: dict[str, object] = {
        "paper_name": spec.paper_name,
        "dataset": spec.dataset,
        "task": spec.task,
        "field": spec.field,
        "seq_len": lookback,
        "pred_len": horizon,
        "n_nodes": int(normalized.shape[0]),
        "n_times": int(normalized.shape[1]),
        "mean": mean,
        "std": std,
        "nan_fraction_train_input": nan_fraction,
        "positions": positions,
        "raw_counts": raw_counts,
    }
    meta_path.write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.success(
        f"[prepare] {spec.paper_name}/{spec.task}: "
        f"nodes={meta['n_nodes']} times={meta['n_times']} "
        f"L={lookback} H={horizon} "
        f"samples(train/valid/test)={len(positions['train'])}/"
        f"{len(positions['valid'])}/{len(positions['test'])} "
        f"mean={mean:.6g} std={std:.6g} nan={nan_fraction:.4%}"
    )
    return meta


def _select_specs(tasks: str) -> list[TaskSpec]:
    """Select task specs from a comma-separated string.

    Args:
        tasks (str): ``all`` or comma-separated paper/dataset names.

    Returns:
        list[TaskSpec]: Matching task specs.

    Raises:
        ValueError: If a requested task name is unknown.
    """
    if tasks.strip().lower() == "all":
        return list(TASK_SPECS)
    requested = [item.strip() for item in tasks.split(",") if item.strip()]
    selected: list[TaskSpec] = []
    for name in requested:
        matches = [
            spec
            for spec in TASK_SPECS
            if name.lower()
            in {
                spec.paper_name.lower(),
                spec.dataset.lower(),
                f"{spec.dataset}/{spec.task}".lower(),
                f"{spec.paper_name}/{spec.task}".lower(),
            }
        ]
        if not matches:
            available = ", ".join(spec.paper_name for spec in TASK_SPECS)
            raise ValueError(f"Unknown task {name!r}; available: {available}")
        selected.extend(matches)
    return selected


def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", default="all", help="all or comma-separated names")
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Run download and cache preparation for the selected tasks."""
    args = _parse_args()
    specs = _select_specs(args.tasks)
    data_dir = args.data_dir.resolve()
    raw_dir = data_dir.joinpath("TSDBench", "raw")
    logger.info(
        f"[prepare] tasks={[s.paper_name for s in specs]} "
        f"data_dir={data_dir} workers={args.workers} endpoint={args.endpoint}"
    )
    with ThreadPoolExecutor(max_workers=max(args.workers, 1)) as pool:
        futures = [
            pool.submit(
                prepare_task,
                spec,
                data_dir=data_dir,
                raw_dir=raw_dir,
                endpoint=args.endpoint,
                force=args.force,
            )
            for spec in specs
        ]
        for future in futures:
            future.result()
    logger.success(f"[prepare] finished {len(specs)} task(s)")


if __name__ == "__main__":
    main()
