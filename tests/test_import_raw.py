from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import av
import numpy as np
import pandas as pd
import pytest

from lerobot_v3_bridge.import_raw import import_raw_dataset
from lerobot_v3_bridge.validate import validate_v3


def _write_h264(path: Path, frame_count: int = 3) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        av.codec.Codec("libx264", "w")
    except av.error.UnknownCodecError:
        pytest.fail("The test PyAV build must provide the H.264 libx264 encoder")
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=10)
        stream.width = stream.height = 32
        stream.pix_fmt = "yuv420p"
        for i in range(frame_count):
            pixels = np.full((32, 32, 3), i * 50, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def _rows(offset: float = 0.0):
    return [
        {"timestamp": i / 10, "state": [offset + i, offset + i + 1],
         "action": [i / 10, -i / 10]}
        for i in range(3)
    ]


def test_import_raw_jsonl_and_csv_with_h264_and_validate(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    jsonl_rows = _rows()
    (raw / "episode_000000.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in jsonl_rows), encoding="utf-8"
    )
    pd.DataFrame(_rows(10)).assign(
        state=[json.dumps(row["state"]) for row in _rows(10)],
        action=[json.dumps(row["action"]) for row in _rows(10)],
    ).to_csv(raw / "episode_000001.csv", index=False)
    _write_h264(raw / "episode_000000.mp4")
    _write_h264(raw / "episode_000001.mp4")

    output = tmp_path / "v3"
    summary = import_raw_dataset(raw, output, task="move object")

    assert summary["to_version"] == "v3.0"
    assert summary["total_episodes"] == 2
    assert summary["total_frames"] == 6
    assert validate_v3(output) == []
    episodes = pd.read_parquet(output / "meta/episodes/chunk-000/file-000.parquet")
    assert episodes["episode_index"].tolist() == [0, 1]
    assert episodes["length"].tolist() == [3, 3]
    assert (output / "videos/observation.images.top/chunk-000/file-000.mp4").is_file()


def test_import_raw_rejects_missing_matching_video(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "episode_000000.jsonl").write_text(
        json.dumps(_rows()[0]) + "\n", encoding="utf-8"
    )
    with pytest.raises(FileNotFoundError, match="matching video"):
        import_raw_dataset(raw, tmp_path / "out")


def test_import_raw_rejects_non_monotonic_timestamps(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    rows = _rows()
    rows[2]["timestamp"] = rows[1]["timestamp"]
    (raw / "episode_000000.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    _write_h264(raw / "episode_000000.mp4")
    with pytest.raises(ValueError, match="strictly increasing"):
        import_raw_dataset(raw, tmp_path / "out")


def test_import_raw_cli_and_validate_cli_print_real_output(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "episode_000000.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in _rows()), encoding="utf-8"
    )
    _write_h264(raw / "episode_000000.mp4")
    output = tmp_path / "cli_v3"

    command = [
        sys.executable, "-m", "lerobot_v3_bridge.cli", "import-raw",
        str(raw), "-o", str(output), "--task", "pick and place",
    ]
    imported = subprocess.run(command, capture_output=True, text=True, check=True)
    print("$ " + " ".join(command))
    print(imported.stdout, end="")
    assert "episodes: 1  frames: 3  videos: yes" in imported.stdout

    validation_command = [sys.executable, "-m", "lerobot_v3_bridge.cli", "validate", str(output)]
    validated = subprocess.run(validation_command, capture_output=True, text=True, check=True)
    print("$ " + " ".join(validation_command))
    print(validated.stdout, end="")
    assert "valid LeRobot v3.0 layout" in validated.stdout
