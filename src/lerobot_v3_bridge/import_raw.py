"""Raw teleoperation import adapters for JSONL/CSV episode tables plus MP4.

The table reader is isolated so an HDF5 adapter can be added independently.
"""
from __future__ import annotations

import json
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

import av
import numpy as np
import pandas as pd

from .convert import convert_dataset

_EPISODE_RE = re.compile(r"episode[_-]?(\d+)", re.IGNORECASE)


def _episode_index(path: Path, fallback: int) -> int:
    match = _EPISODE_RE.search(path.stem)
    return int(match.group(1)) if match else fallback


def _read_episode_table(path: Path) -> pd.DataFrame:
    """Format adapter boundary: JSONL/CSV now; HDF5 can implement this contract later."""
    if path.suffix.lower() == ".jsonl":
        frame = pd.read_json(path, lines=True, convert_dates=False)
    elif path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
    else:
        raise ValueError(f"unsupported episode table format: {path.suffix}")
    required = {"timestamp", "state", "action"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path.name}: missing required columns: {', '.join(sorted(missing))}")
    if frame.empty:
        raise ValueError(f"{path.name}: episode contains no rows")
    return frame


def _vector(value: Any, field: str, row: int) -> np.ndarray:
    if isinstance(value, str):
        try:
            value = json.loads(value.strip())
        except json.JSONDecodeError:
            value = [part.strip() for part in value.split(",")]
    if np.isscalar(value) or value is None:
        raise ValueError(f"row {row}: {field} must be a numeric vector")
    try:
        result = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"row {row}: {field} must be a numeric vector") from exc
    if result.ndim != 1 or not result.size or not np.isfinite(result).all():
        raise ValueError(f"row {row}: {field} must be a non-empty finite 1D vector")
    return result


def _normalise(frame: pd.DataFrame, path: Path):
    timestamps = pd.to_numeric(frame["timestamp"], errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(timestamps).all() or (len(timestamps) > 1 and np.any(np.diff(timestamps) <= 0)):
        raise ValueError(f"{path.name}: timestamps must be finite and strictly increasing")
    states = np.stack([_vector(v, "state", i + 1) for i, v in enumerate(frame["state"])])
    actions = np.stack([_vector(v, "action", i + 1) for i, v in enumerate(frame["action"])])
    return timestamps, states, actions


def _video_info(path: Path):
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError(f"{path.name}: no video stream found")
        stream = container.streams.video[0]
        facts = {
            "video.width": int(stream.codec_context.width),
            "video.height": int(stream.codec_context.height),
            "video.codec": stream.codec_context.name,
            "video.pix_fmt": stream.codec_context.pix_fmt,
            "video.fps": float(stream.average_rate or stream.base_rate),
        }
        count = sum(1 for _ in container.decode(video=0))
    if count <= 0:
        raise ValueError(f"{path.name}: video contains no decodable frames")
    return facts, count


def import_raw_dataset(
    source: str | Path,
    output: str | Path,
    *,
    task: str = "teleoperation",
    video_key: str = "observation.images.top",
    data_file_size_in_mb: int = 100,
    video_file_size_in_mb: int = 200,
) -> dict[str, Any]:
    """Convert episode_N.{jsonl,csv} + episode_N.mp4 pairs into LeRobot v3.0."""
    source, output = Path(source), Path(output)
    if not source.is_dir():
        raise FileNotFoundError(f"No such raw recording directory: {source}")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory {output} already exists and is not empty.")
    if not task.strip() or not video_key.strip():
        raise ValueError("task and video_key must not be empty")

    tables = sorted(
        [p for p in source.iterdir() if p.is_file() and p.suffix.lower() in {".jsonl", ".csv"}],
        key=lambda p: (_episode_index(p, 0), p.name.lower()),
    )
    if not tables:
        raise FileNotFoundError(f"No .jsonl or .csv episode tables found directly under {source}")

    with tempfile.TemporaryDirectory(prefix="lerobot_raw_bridge_") as tmp:
        staging = Path(tmp)
        (staging / "meta").mkdir()
        (staging / "data" / "chunk-000").mkdir(parents=True)
        (staging / "videos" / "chunk-000" / video_key).mkdir(parents=True)

        episodes = []
        state_dim = action_dim = None
        video_reference = None
        total_frames = 0
        seen = set()

        for position, table_path in enumerate(tables):
            ep = _episode_index(table_path, position)
            if ep in seen:
                raise ValueError(f"duplicate episode index {ep}")
            seen.add(ep)
            video_path = table_path.with_suffix(".mp4")
            if not video_path.is_file():
                raise FileNotFoundError(f"{table_path.name}: matching video not found: {video_path.name}")

            frame = _read_episode_table(table_path)
            timestamps, states, actions = _normalise(frame, table_path)
            if states.shape[0] != actions.shape[0] or states.shape[0] != len(timestamps):
                raise ValueError(f"{table_path.name}: timestamp/state/action row counts differ")
            if state_dim is None:
                state_dim, action_dim = states.shape[1], actions.shape[1]
            if states.shape[1] != state_dim or actions.shape[1] != action_dim:
                raise ValueError(f"{table_path.name}: state/action dimensions differ between episodes")

            video_facts, video_frames = _video_info(video_path)
            if video_frames != len(frame):
                raise ValueError(f"{table_path.name}: {len(frame)} rows but video has {video_frames} frames")
            if video_reference is None:
                video_reference = video_facts
            else:
                for key in ("video.width", "video.height", "video.codec", "video.pix_fmt", "video.fps"):
                    if video_facts[key] != video_reference[key]:
                        raise ValueError(f"{video_path.name}: incompatible {key} across episodes")

            start = total_frames
            rows = pd.DataFrame({
                "episode_index": np.full(len(frame), ep, dtype=np.int64),
                "frame_index": np.arange(len(frame), dtype=np.int64),
                "timestamp": timestamps,
                "observation.state": list(states),
                "action": list(actions),
                "index": np.arange(start, start + len(frame), dtype=np.int64),
                "task_index": np.zeros(len(frame), dtype=np.int64),
            })
            rows.to_parquet(staging / "data" / "chunk-000" / f"episode_{ep:06d}.parquet", index=False)
            shutil.copy2(video_path, staging / "videos" / "chunk-000" / video_key / f"episode_{ep:06d}.mp4")
            episodes.append({"episode_index": ep, "tasks": [task], "length": len(frame)})
            total_frames += len(frame)

        def write_jsonl(path: Path, records):
            with path.open("w", encoding="utf-8", newline="\n") as handle:
                for record in records:
                    handle.write(json.dumps(record, separators=(",", ":")) + "\n")

        write_jsonl(staging / "meta" / "episodes.jsonl", episodes)
        write_jsonl(staging / "meta" / "tasks.jsonl", [{"task_index": 0, "task": task}])

        info = {
            "codebase_version": "v2.0",
            "robot_type": "unknown",
            "total_episodes": len(episodes),
            "total_frames": total_frames,
            "total_tasks": 1,
            "total_videos": len(episodes),
            "total_chunks": 1,
            "chunks_size": 1000,
            "fps": int(round(video_reference["video.fps"])),
            "splits": {"train": f"{min(e['episode_index'] for e in episodes)}:{max(e['episode_index'] for e in episodes) + 1}"},
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": f"videos/chunk-{{episode_chunk:03d}}/{video_key}/episode_{{episode_index:06d}}.mp4",
            "features": {
                "observation.state": {"dtype": "float32", "shape": [state_dim], "names": [f"dim_{i}" for i in range(state_dim)]},
                "action": {"dtype": "float32", "shape": [action_dim], "names": [f"dim_{i}" for i in range(action_dim)]},
                video_key: {
                    "dtype": "video",
                    "shape": [video_reference["video.height"], video_reference["video.width"], 3],
                    "names": ["height", "width", "channels"],
                    "info": {
                        **video_reference, "video.is_depth_map": False,
                        "video.channels": 3, "has_audio": False,
                    },
                },
                "timestamp": {"dtype": "float64", "shape": [1], "names": None},
                "frame_index": {"dtype": "int64", "shape": [1], "names": None},
                "episode_index": {"dtype": "int64", "shape": [1], "names": None},
                "index": {"dtype": "int64", "shape": [1], "names": None},
                "task_index": {"dtype": "int64", "shape": [1], "names": None},
            },
        }
        with (staging / "meta" / "info.json").open("w", encoding="utf-8") as handle:
            json.dump(info, handle, indent=2)

        return convert_dataset(
            staging, output,
            data_file_size_in_mb=data_file_size_in_mb,
            video_file_size_in_mb=video_file_size_in_mb,
        )
