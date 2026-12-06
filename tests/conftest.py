"""Fixtures: build tiny synthetic v2.x LeRobot datasets on disk."""

from __future__ import annotations

import json
from pathlib import Path

import av
import numpy as np
import pandas as pd
import pytest

FPS = 10
CAM_KEY = "observation.images.top"
TASK = "do the thing"
EP_LENGTHS = [7, 5]


def _codec() -> str:
    for name in ("libx264", "mpeg4"):
        try:
            av.codec.Codec(name, "w")
            return name
        except av.error.UnknownCodecError:
            continue
    raise RuntimeError("no usable video encoder in this PyAV build")


def _frames_for_episode(ep_idx: int, length: int) -> np.ndarray:
    """Deterministic (length, 32, 32, 3) uint8 frames that differ per episode."""
    rng = np.random.default_rng(seed=ep_idx)
    base = rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8)
    frames = np.repeat(base[None, ...], length, axis=0)
    for i in range(length):
        frames[i, :, :, 0] = (frames[i, :, :, 0].astype(int) + i) % 256
    return frames


def _write_mp4(path: Path, frames: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream(_codec(), rate=FPS)
        stream.width, stream.height = 32, 32
        stream.pix_fmt = "yuv420p"
        for arr in frames:
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def _episode_frame_values(ep_idx: int, length: int) -> pd.DataFrame:
    """One episode's tabular data (2-dim state/action)."""
    rng = np.random.default_rng(seed=1000 + ep_idx)
    state = rng.random((length, 2)).astype(np.float32) * 10
    action = rng.random((length, 2)).astype(np.float32)
    start = sum(EP_LENGTHS[:ep_idx])
    return pd.DataFrame(
        {
            "episode_index": [ep_idx] * length,
            "frame_index": list(range(length)),
            "timestamp": [i / FPS for i in range(length)],
            "observation.state": list(state),
            "action": list(action),
            "index": list(range(start, start + length)),
            "task_index": [0] * length,
        }
    )


def _numeric_stats(values: np.ndarray) -> dict:
    return {
        "min": np.min(values, axis=0).tolist(),
        "max": np.max(values, axis=0).tolist(),
        "mean": np.mean(values, axis=0).tolist(),
        "std": np.std(values, axis=0).tolist(),
        "count": [int(values.shape[0])],
    }


def _video_stats_from_frames(frames: np.ndarray) -> dict:
    vals = frames.astype(np.float64) / 255.0  # (N, H, W, C)
    per_channel = vals.transpose(3, 0, 1, 2).reshape(3, -1)
    return {
        "min": per_channel.min(axis=1).reshape(3, 1, 1).tolist(),
        "max": per_channel.max(axis=1).reshape(3, 1, 1).tolist(),
        "mean": per_channel.mean(axis=1).reshape(3, 1, 1).tolist(),
        "std": per_channel.std(axis=1).reshape(3, 1, 1).tolist(),
        "count": [int(frames.shape[0])],
    }


def make_v2_dataset(root: Path, version: str = "v2.1") -> Path:
    """Create a 2-episode synthetic dataset in the v2.x layout."""
    root = Path(root)
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)

    all_frames: list[np.ndarray] = []
    episode_rows: list[dict] = []
    stats_rows: list[dict] = []

    for ep_idx, length in enumerate(EP_LENGTHS):
        df = _episode_frame_values(ep_idx, length)
        df.to_parquet(root / "data" / "chunk-000" / f"episode_{ep_idx:06d}.parquet", index=False)

        frames = _frames_for_episode(ep_idx, length)
        all_frames.append(frames)
        _write_mp4(root / "videos" / "chunk-000" / CAM_KEY / f"episode_{ep_idx:06d}.mp4", frames)

        episode_rows.append({"episode_index": ep_idx, "tasks": [TASK], "length": length})

        state = np.stack(df["observation.state"].to_numpy())
        action = np.stack(df["action"].to_numpy())
        stats = {
            "observation.state": _numeric_stats(state),
            "action": _numeric_stats(action),
            CAM_KEY: _video_stats_from_frames(frames),
            "timestamp": _numeric_stats(df["timestamp"].to_numpy()),
            "frame_index": _numeric_stats(df["frame_index"].to_numpy(dtype=np.float64)),
            "episode_index": _numeric_stats(df["episode_index"].to_numpy(dtype=np.float64)),
            "index": _numeric_stats(df["index"].to_numpy(dtype=np.float64)),
            "task_index": _numeric_stats(df["task_index"].to_numpy(dtype=np.float64)),
        }
        stats_rows.append({"episode_index": ep_idx, "stats": stats})

    def write_jsonl(path: Path, rows: list[dict]) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")

    write_jsonl(root / "meta" / "episodes.jsonl", episode_rows)
    write_jsonl(root / "meta" / "tasks.jsonl", [{"task_index": 0, "task": TASK}])
    if version == "v2.1":
        write_jsonl(root / "meta" / "episodes_stats.jsonl", stats_rows)

    info = {
        "codebase_version": version,
        "robot_type": "synthetic",
        "total_episodes": len(EP_LENGTHS),
        "total_frames": sum(EP_LENGTHS),
        "total_tasks": 1,
        "total_videos": len(EP_LENGTHS),
        "total_chunks": 1,
        "chunks_size": 1000,
        "fps": FPS,
        "splits": {"train": f"0:{len(EP_LENGTHS)}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            "observation.state": {"dtype": "float32", "shape": [2], "names": ["s0", "s1"]},
            "action": {"dtype": "float32", "shape": [2], "names": ["a0", "a1"]},
            CAM_KEY: {
                "dtype": "video",
                "shape": [32, 32, 3],
                "names": ["height", "width", "channels"],
                "info": {
                    "video.height": 32,
                    "video.width": 32,
                    "video.codec": "h264",
                    "video.pix_fmt": "yuv420p",
                    "video.is_depth_map": False,
                    "video.fps": FPS,
                    "video.channels": 3,
                    "has_audio": False,
                },
            },
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
        },
    }
    with open(root / "meta" / "info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=4)
    return root


@pytest.fixture()
def v21_dataset(tmp_path):
    return make_v2_dataset(tmp_path / "synthetic_v21", "v2.1")


@pytest.fixture()
def v20_dataset(tmp_path):
    return make_v2_dataset(tmp_path / "synthetic_v20", "v2.0")
