"""Structural validation for a LeRobot v3.0 dataset directory.

Checks that the metadata is internally consistent and that every file the
metadata points at actually exists with the expected size/content. This does
not replace loading the dataset with ``lerobot``, but it catches broken
conversions without needing a lerobot install.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from .constants import (
    DEFAULT_EPISODES_PATH,
    DEFAULT_TASKS_PATH,
    INFO_PATH,
    STATS_PATH,
    V30,
)
from .video import get_video_duration_in_s


def validate_v3(root: str | Path) -> list[str]:
    """Return a list of problems found (empty list means the dataset is valid)."""
    root = Path(root)
    issues: list[str] = []

    info_path = root / INFO_PATH
    if not info_path.exists():
        return [f"missing {INFO_PATH}"]
    with open(info_path, encoding="utf-8") as f:
        info = json.load(f)

    if info.get("codebase_version") != V30:
        issues.append(f"codebase_version is {info.get('codebase_version')!r}, expected {V30!r}")
    if "total_chunks" in info or "total_videos" in info:
        issues.append("info.json still carries v2 fields (total_chunks/total_videos)")

    features = info.get("features", {})
    video_keys = sorted(k for k, ft in features.items() if ft.get("dtype") == "video")

    # --- episodes metadata -------------------------------------------------
    ep_path = root / DEFAULT_EPISODES_PATH.format(chunk_index=0, file_index=0)
    if not ep_path.exists():
        issues.append(f"missing episodes metadata {ep_path.relative_to(root)}")
        return issues
    episodes = pd.read_parquet(ep_path)

    total_episodes = info.get("total_episodes")
    if total_episodes is not None and len(episodes) != total_episodes:
        issues.append(f"info.json says {total_episodes} episodes, metadata has {len(episodes)}")

    if "length" in episodes.columns:
        total_frames_meta = int(episodes["length"].sum())
        if info.get("total_frames") is not None and total_frames_meta != info["total_frames"]:
            issues.append(
                f"info.json says {info['total_frames']} frames, episode lengths sum to {total_frames_meta}"
            )

    # --- data shards --------------------------------------------------------
    if {"data/chunk_index", "data/file_index"} <= set(episodes.columns):
        data_refs = episodes[["data/chunk_index", "data/file_index"]].drop_duplicates()
        total_rows = 0
        for _, ref in data_refs.iterrows():
            shard = root / info["data_path"].format(
                chunk_index=int(ref["data/chunk_index"]), file_index=int(ref["data/file_index"])
            )
            if not shard.exists():
                issues.append(f"missing data shard {shard.relative_to(root)}")
                continue
            total_rows += pq.read_metadata(shard).num_rows
        if info.get("total_frames") is not None and total_rows != info["total_frames"]:
            issues.append(f"data shards hold {total_rows} rows, info.json says {info['total_frames']}")

    if {"dataset_from_index", "dataset_to_index", "length"} <= set(episodes.columns):
        cursor = 0
        for _, ep in episodes.sort_values("episode_index").iterrows():
            span = int(ep["dataset_to_index"]) - int(ep["dataset_from_index"])
            if span != int(ep["length"]):
                issues.append(
                    f"episode {int(ep['episode_index'])}: data span {span} != length {int(ep['length'])}"
                )
            if int(ep["dataset_from_index"]) != cursor:
                issues.append(
                    f"episode {int(ep['episode_index'])}: data indices not contiguous "
                    f"(starts at {int(ep['dataset_from_index'])}, expected {cursor})"
                )
            cursor = int(ep["dataset_to_index"])

    # --- video shards -------------------------------------------------------
    for key in video_keys:
        chunk_col, file_col = f"videos/{key}/chunk_index", f"videos/{key}/file_index"
        from_col, to_col = f"videos/{key}/from_timestamp", f"videos/{key}/to_timestamp"
        if {chunk_col, file_col, from_col, to_col} - set(episodes.columns):
            issues.append(f"episodes metadata is missing video columns for {key}")
            continue
        refs = episodes[[chunk_col, file_col]].drop_duplicates()
        for _, ref in refs.iterrows():
            shard = root / info["video_path"].format(
                video_key=key, chunk_index=int(ref[chunk_col]), file_index=int(ref[file_col])
            )
            if not shard.exists():
                issues.append(f"missing video shard {shard.relative_to(root)}")
                continue
            in_shard = episodes[(episodes[chunk_col] == ref[chunk_col]) & (episodes[file_col] == ref[file_col])]
            cursor = 0.0
            for _, ep in in_shard.sort_values("episode_index").iterrows():
                if abs(float(ep[from_col]) - cursor) > 1e-6:
                    issues.append(
                        f"{key} episode {int(ep['episode_index'])}: video timestamps not contiguous "
                        f"(starts at {float(ep[from_col]):.6f}, expected {cursor:.6f})"
                    )
                cursor = float(ep[to_col])
            duration = get_video_duration_in_s(shard)
            if duration + 0.15 < cursor:
                issues.append(
                    f"{key} shard {shard.relative_to(root)}: metadata expects {cursor:.3f}s "
                    f"but the file is {duration:.3f}s"
                )

    # --- tasks / stats -------------------------------------------------------
    if info.get("total_tasks", 0) > 0 and not (root / DEFAULT_TASKS_PATH).exists():
        issues.append(f"missing {DEFAULT_TASKS_PATH}")
    if not (root / STATS_PATH).exists():
        issues.append(f"missing {STATS_PATH}")

    return issues
