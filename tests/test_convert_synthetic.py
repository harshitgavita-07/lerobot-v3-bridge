"""End-to-end conversion tests on synthetic v2.0/v2.1 datasets."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from lerobot_v3_bridge import convert_dataset, validate_v3
from lerobot_v3_bridge.video import get_video_duration_in_s

from conftest import CAM_KEY, EP_LENGTHS, FPS, TASK


def _read_info(out):
    with open(out / "meta" / "info.json", encoding="utf-8") as f:
        return json.load(f)


def _check_layout(out, has_video=True):
    assert (out / "meta" / "info.json").exists()
    assert (out / "meta" / "tasks.parquet").exists()
    assert (out / "meta" / "stats.json").exists()
    assert (out / "meta" / "episodes" / "chunk-000" / "file-000.parquet").exists()
    assert (out / "data" / "chunk-000" / "file-000.parquet").exists()
    if has_video:
        assert (out / "videos" / CAM_KEY / "chunk-000" / "file-000.mp4").exists()


def _check_info(out):
    info = _read_info(out)
    assert info["codebase_version"] == "v3.0"
    assert "total_chunks" not in info and "total_videos" not in info
    assert info["data_path"] == "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
    assert info["video_path"] == "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
    assert info["total_episodes"] == len(EP_LENGTHS)
    assert info["total_frames"] == sum(EP_LENGTHS)
    # non-video features carry fps in v3
    assert info["features"]["action"]["fps"] == FPS
    assert "fps" not in info["features"][CAM_KEY]
    assert info["robot_type"] == "synthetic"
    assert info["splits"] == {"train": "0:2"}
    return info


def _check_episodes_metadata(out):
    eps = pd.read_parquet(out / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    assert len(eps) == 2
    eps = eps.sort_values("episode_index").reset_index(drop=True)

    assert eps.loc[0, "dataset_from_index"] == 0
    assert eps.loc[0, "dataset_to_index"] == EP_LENGTHS[0]
    assert eps.loc[1, "dataset_from_index"] == EP_LENGTHS[0]
    assert eps.loc[1, "dataset_to_index"] == sum(EP_LENGTHS)
    assert list(eps["length"]) == EP_LENGTHS
    assert list(eps["tasks"].iloc[0]) == [TASK]
    assert (eps["data/chunk_index"] == 0).all() and (eps["data/file_index"] == 0).all()
    assert (eps["meta/episodes/chunk_index"] == 0).all()

    # video offsets tile the concatenated file
    d0 = EP_LENGTHS[0] / FPS
    d1 = EP_LENGTHS[1] / FPS
    assert eps.loc[0, f"videos/{CAM_KEY}/from_timestamp"] == pytest.approx(0.0, abs=1e-6)
    assert eps.loc[0, f"videos/{CAM_KEY}/to_timestamp"] == pytest.approx(d0, abs=0.05)
    assert eps.loc[1, f"videos/{CAM_KEY}/from_timestamp"] == pytest.approx(d0, abs=0.05)
    assert eps.loc[1, f"videos/{CAM_KEY}/to_timestamp"] == pytest.approx(d0 + d1, abs=0.05)

    # flattened per-episode stats columns exist
    assert "stats/action/mean" in eps.columns
    assert f"stats/{CAM_KEY}/count" in eps.columns
    assert list(eps.loc[0, "stats/action/count"]) == [EP_LENGTHS[0]]
    return eps


def _check_data_preserved(src, out):
    inputs = [
        pd.read_parquet(src / "data" / "chunk-000" / f"episode_{i:06d}.parquet")
        for i in range(len(EP_LENGTHS))
    ]
    expected = pd.concat(inputs, ignore_index=True)
    actual = pd.read_parquet(out / "data" / "chunk-000" / "file-000.parquet")
    assert len(actual) == len(expected) == sum(EP_LENGTHS)
    assert list(actual.columns) == list(expected.columns)
    for col in ("episode_index", "frame_index", "index", "task_index"):
        assert actual[col].tolist() == expected[col].tolist()
    np.testing.assert_allclose(np.stack(actual["action"]), np.stack(expected["action"]), rtol=1e-6)
    np.testing.assert_allclose(actual["timestamp"], expected["timestamp"], rtol=1e-6)


def _check_video_preserved(out):
    duration = get_video_duration_in_s(out / "videos" / CAM_KEY / "chunk-000" / "file-000.mp4")
    assert duration == pytest.approx(sum(EP_LENGTHS) / FPS, abs=0.1)


def _check_tasks(out):
    tasks = pd.read_parquet(out / "meta" / "tasks.parquet")
    assert list(tasks.columns) == ["task_index"]
    assert tasks.index.name == "task"
    assert list(tasks.index) == [TASK]
    assert tasks.loc[TASK, "task_index"] == 0


def test_convert_v21_end_to_end(v21_dataset, tmp_path):
    out = tmp_path / "out_v21"
    summary = convert_dataset(v21_dataset, out)
    assert summary["from_version"] == "v2.1"
    assert summary["total_episodes"] == 2
    assert summary["total_frames"] == sum(EP_LENGTHS)

    _check_layout(out)
    _check_info(out)
    _check_episodes_metadata(out)
    _check_data_preserved(v21_dataset, out)
    _check_video_preserved(out)
    _check_tasks(out)
    assert validate_v3(out) == []

    # global stats: aggregated from the two episodes, matching source values
    with open(out / "meta" / "stats.json", encoding="utf-8") as f:
        stats = json.load(f)
    assert stats["action"]["count"] == [sum(EP_LENGTHS)]
    src = pd.concat(
        [
            pd.read_parquet(v21_dataset / "data" / "chunk-000" / f"episode_{i:06d}.parquet")
            for i in range(2)
        ],
        ignore_index=True,
    )
    np.testing.assert_allclose(
        stats["action"]["mean"], np.stack(src["action"]).mean(axis=0), rtol=1e-5
    )
    np.testing.assert_allclose(
        stats["observation.state"]["min"], np.stack(src["observation.state"]).min(axis=0), rtol=1e-5
    )


def test_convert_v20_computes_stats(v20_dataset, tmp_path):
    out = tmp_path / "out_v20"
    summary = convert_dataset(v20_dataset, out)
    assert summary["from_version"] == "v2.0"

    _check_layout(out)
    _check_info(out)
    eps = _check_episodes_metadata(out)
    _check_data_preserved(v20_dataset, out)
    _check_video_preserved(out)
    assert validate_v3(out) == []

    # stats were computed (no episodes_stats.jsonl existed): shapes and sanity
    with open(out / "meta" / "stats.json", encoding="utf-8") as f:
        stats = json.load(f)
    assert stats["action"]["count"] == [sum(EP_LENGTHS)]
    cam_mean = np.array(stats[CAM_KEY]["mean"])
    assert cam_mean.shape == (3, 1, 1)
    assert (cam_mean >= 0).all() and (cam_mean <= 1).all()
    assert stats[CAM_KEY]["count"] == [sum(EP_LENGTHS)]

    # single-number columns must give one value, not one per episode
    all_ts = np.concatenate(
        [
            pd.read_parquet(v20_dataset / "data" / "chunk-000" / f"episode_{i:06d}.parquet")["timestamp"].to_numpy()
            for i in range(len(EP_LENGTHS))
        ]
    )
    assert len(stats["timestamp"]["mean"]) == 1
    np.testing.assert_allclose(stats["timestamp"]["mean"], [all_ts.mean()], rtol=1e-5)
    np.testing.assert_allclose(stats["timestamp"]["std"], [all_ts.std()], rtol=1e-4)

    # per-episode computed stats match a direct numpy computation on the data
    src0 = pd.read_parquet(v20_dataset / "data" / "chunk-000" / "episode_000000.parquet")
    np.testing.assert_allclose(
        list(eps.loc[0, "stats/action/mean"]), np.stack(src0["action"]).mean(axis=0), rtol=1e-5
    )


def test_data_file_splitting(v21_dataset, tmp_path):
    """A zero size budget forces one output data file per episode."""
    out = tmp_path / "out_split"
    convert_dataset(v21_dataset, out, data_file_size_in_mb=0, video_file_size_in_mb=0)
    assert (out / "data" / "chunk-000" / "file-000.parquet").exists()
    assert (out / "data" / "chunk-000" / "file-001.parquet").exists()
    assert (out / "videos" / CAM_KEY / "chunk-000" / "file-000.mp4").exists()
    assert (out / "videos" / CAM_KEY / "chunk-000" / "file-001.mp4").exists()

    eps = pd.read_parquet(out / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    eps = eps.sort_values("episode_index").reset_index(drop=True)
    assert list(eps["data/file_index"]) == [0, 1]
    assert list(eps[f"videos/{CAM_KEY}/file_index"]) == [0, 1]
    # each video shard holds exactly one episode starting at t=0
    assert eps.loc[0, f"videos/{CAM_KEY}/from_timestamp"] == pytest.approx(0.0, abs=1e-6)
    assert eps.loc[1, f"videos/{CAM_KEY}/from_timestamp"] == pytest.approx(0.0, abs=1e-6)
    assert validate_v3(out) == []


def test_rejects_wrong_version(v21_dataset, tmp_path):
    info_path = v21_dataset / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["codebase_version"] = "v3.0"
    info_path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="codebase_version"):
        convert_dataset(v21_dataset, tmp_path / "out_bad")


def test_rejects_nonempty_output(v21_dataset, tmp_path):
    out = tmp_path / "out_nonempty"
    out.mkdir()
    (out / "stub").write_text("x")
    with pytest.raises(FileExistsError):
        convert_dataset(v21_dataset, out)
