"""Conversion tests against real public v2.1 datasets from the HF hub.

Marked ``network``: skipped by default offline. Run with ``pytest -m network``.
"""

from __future__ import annotations

import pandas as pd
import pytest

from lerobot_v3_bridge import convert_dataset, validate_v3
from lerobot_v3_bridge.hub import download_dataset
from lerobot_v3_bridge.video import get_video_duration_in_s

pytestmark = pytest.mark.network

DATASETS = {
    # v2.1, 1 episode, 41 frames, ~0.2 MB
    "ncavallo/so100_test_lerobot2_3": {"episodes": 1, "frames": 41, "revision": None},
    # v2.1, 4 episodes, 1037 frames, ~3.2 MB
    "ncavallo/so100_test_lerobot2_4": {"episodes": 4, "frames": 1037, "revision": None},
    # v2.0 (no episodes_stats.jsonl - stats are computed from the videos), 206 episodes,
    # 25650 frames; the lerobot team's own v2.0 branch of PushT
    "lerobot/pusht": {"episodes": 206, "frames": 25650, "revision": "v2.0"},
}


@pytest.mark.parametrize("repo_id", sorted(DATASETS))
def test_convert_public_dataset(repo_id, tmp_path):
    expected = DATASETS[repo_id]
    src = download_dataset(repo_id, expected["revision"], tmp_path / "src")

    out = tmp_path / "out"
    summary = convert_dataset(src, out)
    assert summary["from_version"] in {"v2.0", "v2.1"}
    assert summary["total_episodes"] == expected["episodes"]
    assert summary["total_frames"] == expected["frames"]
    assert validate_v3(out) == []

    # every source row survives, in order
    inputs = sorted((src / "data").glob("*/*.parquet"))
    expected_rows = pd.concat([pd.read_parquet(p) for p in inputs], ignore_index=True)
    actual_rows = pd.read_parquet(out / "data" / "chunk-000" / "file-000.parquet")
    assert len(actual_rows) == len(expected_rows)
    assert actual_rows["index"].tolist() == expected_rows["index"].tolist()

    # video duration survives concatenation
    video_key = next(
        k for k, ft in __import__("json").load(open(src / "meta" / "info.json"))["features"].items()
        if ft["dtype"] == "video"
    )
    src_duration = sum(
        get_video_duration_in_s(p) for p in sorted((src / "videos").glob(f"*/{video_key}/*.mp4"))
    )
    out_duration = get_video_duration_in_s(out / "videos" / video_key / "chunk-000" / "file-000.mp4")
    assert out_duration == pytest.approx(src_duration, abs=0.15)
