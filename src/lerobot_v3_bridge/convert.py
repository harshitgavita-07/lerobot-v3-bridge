"""Convert a LeRobot v2.0/v2.1 dataset directory to the v3.0 layout.

The transformation mirrors lerobot's own
``src/lerobot/scripts/convert_dataset_v21_to_v30.py``:

- ``data/chunk-XXX/episode_XXXXXX.parquet``  -> ``data/chunk-XXX/file-XXX.parquet``
  (many episodes per file, split at ~100 MB of uncompressed data)
- ``videos/chunk-XXX/<cam>/episode_XXXXXX.mp4`` -> ``videos/<cam>/chunk-XXX/file-XXX.mp4``
  (many episodes per file, split at ~200 MB on disk, stream copy)
- ``meta/tasks.jsonl`` -> ``meta/tasks.parquet``
- ``meta/episodes.jsonl`` + ``meta/episodes_stats.jsonl`` ->
  ``meta/episodes/chunk-000/file-000.parquet`` (episode rows with data/video
  locations, tasks, lengths and flattened per-episode stats)
- ``meta/info.json`` -> codebase_version ``v3.0`` with v3 path templates
- per-episode stats aggregated into ``meta/stats.json``

Differences from the official script: no lerobot/torch dependency, and v2.0
inputs are accepted (their missing per-episode stats are computed here).
"""

from __future__ import annotations

import json
import logging
import re
import shutil
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .constants import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_DATA_FILE_SIZE_IN_MB,
    DEFAULT_DATA_PATH,
    DEFAULT_EPISODES_PATH,
    DEFAULT_TASKS_PATH,
    DEFAULT_VIDEO_FILE_SIZE_IN_MB,
    DEFAULT_VIDEO_PATH,
    INFO_PATH,
    STATS_PATH,
    SUPPORTED_INPUT_VERSIONS,
    V30,
)
from .legacy import (
    legacy_has_episodes_stats,
    legacy_load_episodes,
    legacy_load_episodes_stats,
    legacy_load_tasks,
)
from .stats import aggregate_stats, compute_episode_stats, serialize_stats
from .video import concatenate_video_files, get_video_duration_in_s

logger = logging.getLogger(__name__)

EPISODE_DATA_RE = re.compile(r"episode_(\d+)\.parquet$")
EPISODE_VIDEO_RE = re.compile(r"episode_(\d+)\.mp4$")


def _episode_index_from_name(path: Path, pattern: re.Pattern, fallback: int) -> int:
    m = pattern.search(path.name)
    return int(m.group(1)) if m else fallback


def update_chunk_file_indices(chunk_idx: int, file_idx: int, chunks_size: int = DEFAULT_CHUNK_SIZE):
    if file_idx == chunks_size - 1:
        return chunk_idx + 1, 0
    return chunk_idx, file_idx + 1


def get_parquet_file_size_in_mb(parquet_path: str | Path) -> float:
    """Uncompressed size of a parquet file in MB (matches lerobot's heuristic)."""
    metadata = pq.read_metadata(parquet_path)
    total_uncompressed_size = 0
    for row_group in range(metadata.num_row_groups):
        rg_metadata = metadata.row_group(row_group)
        for column in range(rg_metadata.num_columns):
            total_uncompressed_size += rg_metadata.column(column).total_uncompressed_size
    return total_uncompressed_size / (1024**2)


def get_parquet_num_frames(parquet_path: str | Path) -> int:
    return pq.read_metadata(parquet_path).num_rows


def get_file_size_in_mb(file_path: str | Path) -> float:
    return Path(file_path).stat().st_size / (1024**2)


def flatten_stats(prefix: str, stats: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """{"action": {"min": ...}} -> {"stats/action/min": [...]} with lists, not arrays."""
    flat: dict[str, Any] = {}
    for feature, feature_stats in stats.items():
        for stat_key, value in feature_stats.items():
            if isinstance(value, np.ndarray):
                value = value.tolist()
            flat[f"{prefix}/{feature}/{stat_key}"] = value
    return flat


def load_info_dict(root: Path) -> dict:
    with open(root / INFO_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def validate_input_version(root: Path) -> str:
    info = load_info_dict(root)
    version = info.get("codebase_version", "unknown")
    if version not in SUPPORTED_INPUT_VERSIONS:
        raise ValueError(
            f"Dataset has codebase_version '{version}', expected one of {SUPPORTED_INPUT_VERSIONS}. "
            "Only LeRobot v2.0/v2.1 inputs are supported."
        )
    return version


def convert_info(root: Path, out_root: Path, data_mb: int, video_mb: int) -> dict:
    info = load_info_dict(root)
    info["codebase_version"] = V30
    info.pop("total_chunks", None)
    info.pop("total_videos", None)
    info["chunks_size"] = int(info.get("chunks_size", DEFAULT_CHUNK_SIZE))
    info["data_files_size_in_mb"] = data_mb
    info["video_files_size_in_mb"] = video_mb
    info["data_path"] = DEFAULT_DATA_PATH
    info["video_path"] = DEFAULT_VIDEO_PATH if info.get("video_path") is not None else None
    info["fps"] = int(info["fps"])
    for ft in info["features"].values():
        if ft["dtype"] == "video":
            continue  # video features carry fps inside their own info block
        ft["fps"] = info["fps"]
    out_path = out_root / INFO_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=4)
    return info


def convert_tasks(root: Path, out_root: Path) -> None:
    tasks, _ = legacy_load_tasks(root)
    df_tasks = pd.DataFrame({"task_index": list(tasks.keys())}, index=pd.Index(list(tasks.values()), name="task"))
    out_path = out_root / DEFAULT_TASKS_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_tasks.to_parquet(out_path)


def _concat_parquet_files(paths: list[Path], out_path: Path) -> None:
    tables = [pq.read_table(p) for p in paths]
    combined = pa.concat_tables(tables, promote_options="default")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(combined, out_path)


def convert_data(root: Path, out_root: Path, data_mb: int) -> list[dict[str, Any]]:
    data_dir = root / "data"
    ep_paths = sorted(data_dir.glob("*/*.parquet"))
    if not ep_paths:
        raise FileNotFoundError(f"No episode parquets found under {data_dir}")

    chunk_idx = file_idx = 0
    size_in_mb = 0.0
    num_frames = 0
    to_concat: list[Path] = []
    episodes_metadata: list[dict[str, Any]] = []

    for position, ep_path in enumerate(ep_paths):
        ep_idx = _episode_index_from_name(ep_path, EPISODE_DATA_RE, position)
        ep_size = get_parquet_file_size_in_mb(ep_path)
        ep_frames = get_parquet_num_frames(ep_path)

        if size_in_mb + ep_size >= data_mb and to_concat:
            out_path = out_root / DEFAULT_DATA_PATH.format(chunk_index=chunk_idx, file_index=file_idx)
            _concat_parquet_files(to_concat, out_path)
            chunk_idx, file_idx = update_chunk_file_indices(chunk_idx, file_idx)
            size_in_mb = 0.0
            to_concat = []

        episodes_metadata.append(
            {
                "episode_index": ep_idx,
                "data/chunk_index": chunk_idx,
                "data/file_index": file_idx,
                "dataset_from_index": num_frames,
                "dataset_to_index": num_frames + ep_frames,
            }
        )
        size_in_mb += ep_size
        num_frames += ep_frames
        to_concat.append(ep_path)

    if to_concat:
        out_path = out_root / DEFAULT_DATA_PATH.format(chunk_index=chunk_idx, file_index=file_idx)
        _concat_parquet_files(to_concat, out_path)

    return episodes_metadata


def _convert_videos_of_camera(
    root: Path, out_root: Path, video_key: str, video_mb: int
) -> list[dict[str, Any]]:
    ep_paths = sorted((root / "videos").glob(f"*/{video_key}/*.mp4"))

    chunk_idx = file_idx = 0
    size_in_mb = 0.0
    duration_in_s = 0.0
    to_concat: list[Path] = []
    episodes_metadata: list[dict[str, Any]] = []

    def flush():
        out_path = out_root / DEFAULT_VIDEO_PATH.format(
            video_key=video_key, chunk_index=chunk_idx, file_index=file_idx
        )
        concatenate_video_files(to_concat, out_path)
        for meta in episodes_metadata[-len(to_concat):]:
            meta[f"videos/{video_key}/chunk_index"] = chunk_idx
            meta[f"videos/{video_key}/file_index"] = file_idx

    for position, ep_path in enumerate(ep_paths):
        ep_idx = _episode_index_from_name(ep_path, EPISODE_VIDEO_RE, position)
        ep_size = get_file_size_in_mb(ep_path)
        ep_duration = get_video_duration_in_s(ep_path)

        if size_in_mb + ep_size >= video_mb and to_concat:
            flush()
            chunk_idx, file_idx = update_chunk_file_indices(chunk_idx, file_idx)
            size_in_mb = 0.0
            duration_in_s = 0.0
            to_concat = []

        episodes_metadata.append(
            {
                "episode_index": ep_idx,
                f"videos/{video_key}/from_timestamp": duration_in_s,
                f"videos/{video_key}/to_timestamp": duration_in_s + ep_duration,
            }
        )
        to_concat.append(ep_path)
        size_in_mb += ep_size
        duration_in_s += ep_duration

    if to_concat:
        flush()

    return episodes_metadata


def convert_videos(root: Path, out_root: Path, info: dict, video_mb: int) -> list[dict[str, Any]] | None:
    video_keys = sorted(k for k, ft in info["features"].items() if ft["dtype"] == "video")
    if not video_keys:
        return None

    per_cam = [_convert_videos_of_camera(root, out_root, key, video_mb) for key in video_keys]
    counts = {len(metas) for metas in per_cam}
    if len(counts) != 1:
        raise ValueError(f"All cameras must have the same number of episodes, got {counts}")

    merged: list[dict[str, Any]] = []
    for i in range(counts.pop()):
        ep_dict: dict[str, Any] = {}
        ep_ids = set()
        for metas in per_cam:
            ep_ids.add(metas[i]["episode_index"])
            ep_dict.update(metas[i])
        if len(ep_ids) != 1:
            raise ValueError(f"Episode indices differ across cameras at position {i}: {ep_ids}")
        merged.append(ep_dict)
    return merged


def convert_episodes_metadata(
    root: Path,
    out_root: Path,
    info: dict,
    episodes_data_metadata: list[dict[str, Any]],
    episodes_video_metadata: list[dict[str, Any]] | None,
) -> None:
    legacy_episodes = legacy_load_episodes(root)

    if legacy_has_episodes_stats(root):
        episodes_stats = legacy_load_episodes_stats(root)
    else:
        logger.info("No episodes_stats.jsonl (v2.0 input) - computing per-episode stats from data")
        video_keys = [k for k, ft in info["features"].items() if ft["dtype"] == "video"]
        episodes_stats = {}
        data_dir = root / "data"
        for meta in episodes_data_metadata:
            ep_idx = meta["episode_index"]
            ep_parquet = next(data_dir.glob(f"*/episode_{ep_idx:06d}.parquet"))
            video_paths = {
                key: next((root / "videos").glob(f"*/{key}/episode_{ep_idx:06d}.mp4"))
                for key in video_keys
            }
            episodes_stats[ep_idx] = compute_episode_stats(ep_parquet, info["features"], video_paths)

    n = len(episodes_data_metadata)
    if len(legacy_episodes) != n or len(episodes_stats) != n:
        raise ValueError(
            f"Episode counts differ: data={n}, episodes.jsonl={len(legacy_episodes)}, "
            f"stats={len(episodes_stats)}"
        )
    if episodes_video_metadata is not None and len(episodes_video_metadata) != n:
        raise ValueError(
            f"Episode counts differ: data={n}, videos={len(episodes_video_metadata)}"
        )

    rows: list[dict[str, Any]] = []
    for i in range(n):
        ep_data = episodes_data_metadata[i]
        ep_idx = ep_data["episode_index"]
        if ep_idx not in legacy_episodes or ep_idx not in episodes_stats:
            raise ValueError(f"episode_index {ep_idx} missing from episodes.jsonl or stats")
        ep_dict = dict(ep_data)
        if episodes_video_metadata is not None:
            ep_video = episodes_video_metadata[i]
            if ep_video["episode_index"] != ep_idx:
                raise ValueError(
                    f"Video episode order mismatch: data has {ep_idx}, video has {ep_video['episode_index']}"
                )
            ep_dict.update(ep_video)
        ep_dict.update(legacy_episodes[ep_idx])  # episode_index, tasks, length
        ep_dict.update(flatten_stats("stats", episodes_stats[ep_idx]))
        ep_dict["meta/episodes/chunk_index"] = 0
        ep_dict["meta/episodes/file_index"] = 0
        rows.append(ep_dict)

    df = pd.DataFrame(rows)
    out_path = out_root / DEFAULT_EPISODES_PATH.format(chunk_index=0, file_index=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)

    ordered_stats = [episodes_stats[episodes_data_metadata[i]["episode_index"]] for i in range(n)]
    stats = aggregate_stats(ordered_stats)
    out_stats_path = out_root / STATS_PATH
    with open(out_stats_path, "w", encoding="utf-8") as f:
        json.dump(serialize_stats(stats), f)


def convert_dataset(
    root: str | Path,
    out_root: str | Path,
    data_file_size_in_mb: int = DEFAULT_DATA_FILE_SIZE_IN_MB,
    video_file_size_in_mb: int = DEFAULT_VIDEO_FILE_SIZE_IN_MB,
) -> dict[str, Any]:
    """Convert a v2.0/v2.1 dataset at ``root`` into a v3.0 dataset at ``out_root``.

    Returns a summary dict. The input directory is never modified.
    """
    root = Path(root)
    out_root = Path(out_root)
    if root.resolve() == out_root.resolve():
        raise ValueError("Output directory must differ from the input directory.")
    if out_root.exists() and any(out_root.iterdir()):
        raise FileExistsError(f"Output directory {out_root} already exists and is not empty.")

    version = validate_input_version(root)
    logger.info("Converting %s (%s) -> %s", root, version, out_root)

    info = convert_info(root, out_root, data_file_size_in_mb, video_file_size_in_mb)
    convert_tasks(root, out_root)
    episodes_data_metadata = convert_data(root, out_root, data_file_size_in_mb)
    episodes_video_metadata = convert_videos(root, out_root, info, video_file_size_in_mb)
    convert_episodes_metadata(root, out_root, info, episodes_data_metadata, episodes_video_metadata)

    return {
        "input": str(root),
        "output": str(out_root),
        "from_version": version,
        "to_version": V30,
        "total_episodes": len(episodes_data_metadata),
        "total_frames": int(episodes_data_metadata[-1]["dataset_to_index"]) if episodes_data_metadata else 0,
        "has_videos": episodes_video_metadata is not None,
    }


def move_into_place(staging: str | Path, final: str | Path) -> None:
    staging, final = Path(staging), Path(final)
    if final.exists():
        shutil.rmtree(final)
    shutil.move(str(staging), str(final))
