"""Feature statistics: per-episode computation and cross-episode aggregation.

The aggregation math mirrors lerobot's ``aggregate_feature_stats`` so the
resulting ``meta/stats.json`` matches what lerobot computes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import av
import numpy as np
import pyarrow.parquet as pq

STAT_KEYS = ("min", "max", "mean", "std", "count")


def cast_stats_to_numpy(stats: dict) -> dict[str, dict[str, np.ndarray]]:
    """Recursively cast loaded JSON stats values to numpy arrays."""
    cast: dict[str, dict[str, np.ndarray]] = {}
    for feature, feature_stats in stats.items():
        cast[feature] = {k: np.asarray(v) for k, v in feature_stats.items()}
    return cast


def serialize_stats(stats: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Convert numpy arrays/scalars back to JSON-serializable lists."""
    out: dict[str, dict[str, Any]] = {}
    for feature, feature_stats in stats.items():
        out[feature] = {}
        for k, v in feature_stats.items():
            if isinstance(v, np.ndarray):
                out[feature][k] = v.tolist()
            elif isinstance(v, (np.integer, np.floating)):
                out[feature][k] = v.item()
            else:
                out[feature][k] = v
    return out


def aggregate_feature_stats(stats_ft_list: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Aggregate stats for a single feature (weighted mean, pooled variance)."""
    means = np.stack([s["mean"] for s in stats_ft_list])
    variances = np.stack([s["std"] ** 2 for s in stats_ft_list])
    counts = np.stack([s["count"] for s in stats_ft_list])
    total_count = counts.sum(axis=0)

    while counts.ndim < means.ndim:
        counts = np.expand_dims(counts, axis=-1)

    total_mean = (means * counts).sum(axis=0) / total_count
    delta_means = means - total_mean
    total_variance = ((variances + delta_means**2) * counts).sum(axis=0) / total_count

    return {
        "min": np.min(np.stack([s["min"] for s in stats_ft_list]), axis=0),
        "max": np.max(np.stack([s["max"] for s in stats_ft_list]), axis=0),
        "mean": total_mean,
        "std": np.sqrt(total_variance),
        "count": total_count,
    }


def aggregate_stats(stats_list: list[dict[str, dict[str, np.ndarray]]]) -> dict[str, dict[str, np.ndarray]]:
    """Aggregate per-episode stats into one dataset-level stats dict."""
    data_keys = {key for stats in stats_list for key in stats}
    aggregated: dict[str, dict[str, np.ndarray]] = {}
    for key in sorted(data_keys):
        stats_with_key = [stats[key] for stats in stats_list if key in stats]
        aggregated[key] = aggregate_feature_stats(stats_with_key)
    return aggregated


def _numeric_stats(values: np.ndarray) -> dict[str, np.ndarray]:
    """min/max/mean/std over axis 0 for an (n, ...) array."""
    # atleast_1d: a scalar column (e.g. timestamp) must give shape (1,), as in lerobot,
    # otherwise aggregation broadcasts per-episode values against the counts.
    return {
        "min": np.atleast_1d(np.min(values, axis=0)),
        "max": np.atleast_1d(np.max(values, axis=0)),
        "mean": np.atleast_1d(np.mean(values, axis=0)),
        "std": np.atleast_1d(np.std(values, axis=0)),
        "count": np.array([values.shape[0]]),
    }


def _video_stats(video_path: Path) -> dict[str, np.ndarray]:
    """Per-channel pixel stats over every frame, normalized to [0, 1].

    Produces the same shape lerobot uses for video features: (3, 1, 1) per
    stat and ``count == [num_frames]``.
    """
    n_frames = 0
    sum_c = None
    sumsq_c = None
    min_c = None
    max_c = None
    height = width = None
    with av.open(str(video_path)) as container:
        for frame in container.decode(video=0):
            arr = frame.to_ndarray(format="rgb24").astype(np.float64) / 255.0  # (H, W, 3)
            height, width = arr.shape[0], arr.shape[1]
            flat = arr.reshape(-1, arr.shape[-1])  # (H*W, C)
            if sum_c is None:
                sum_c = flat.sum(axis=0)
                sumsq_c = (flat**2).sum(axis=0)
                min_c = flat.min(axis=0)
                max_c = flat.max(axis=0)
            else:
                sum_c += flat.sum(axis=0)
                sumsq_c += (flat**2).sum(axis=0)
                min_c = np.minimum(min_c, flat.min(axis=0))
                max_c = np.maximum(max_c, flat.max(axis=0))
            n_frames += 1
    if n_frames == 0:
        raise ValueError(f"No frames decoded from {video_path}")
    total_px = n_frames * height * width
    mean = sum_c / total_px
    var = sumsq_c / total_px - mean**2
    shape = (len(mean), 1, 1)
    return {
        "min": min_c.reshape(shape),
        "max": max_c.reshape(shape),
        "mean": mean.reshape(shape),
        "std": np.sqrt(np.maximum(var, 0.0)).reshape(shape),
        "count": np.array([n_frames]),
    }


def compute_episode_stats(
    data_parquet: Path,
    features: dict[str, dict],
    video_paths: dict[str, Path] | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Compute per-episode stats for a v2.0 episode (which has no episodes_stats.jsonl).

    Numeric features come from the episode's parquet; ``dtype == "video"``
    features are decoded from the episode's mp4 files. ``dtype == "image"``
    (PNG-in-parquet) features are not supported.
    """
    table = pq.read_table(data_parquet)
    stats: dict[str, dict[str, np.ndarray]] = {}
    for key, ft in features.items():
        dtype = ft["dtype"]
        if dtype == "video":
            if video_paths is None or key not in video_paths:
                raise ValueError(
                    f"Feature '{key}' is a video feature but no episode video was found for it; "
                    "cannot compute stats for this v2.0 episode."
                )
            stats[key] = _video_stats(video_paths[key])
        elif dtype == "image":
            raise NotImplementedError(
                f"Feature '{key}' uses dtype 'image' (frames stored as PNG rows). Computing image "
                "stats is not supported; re-encode the dataset to video first, or supply "
                "episodes_stats.jsonl."
            )
        else:
            col = table.column(key)
            values = np.stack([np.asarray(v, dtype=np.float64) for v in col.to_pylist()])
            stats[key] = _numeric_stats(values)
    return stats
