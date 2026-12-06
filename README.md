# lerobot-v3-bridge

Convert LeRobot v2.0 / v2.1 datasets and raw teleoperation recordings to v3.0, and validate the result.

Standalone: no lerobot or PyTorch install required. Dependencies remain numpy, pandas, pyarrow, av, huggingface_hub, tqdm.

## Install

    pip install -e .
    pip install -e ".[dev]"   # pytest

## Usage

    lerobot-v3-bridge convert ./my_v2_dataset -o ./my_v3_dataset
    lerobot-v3-bridge import-raw ./raw_teleop -o ./teleop_v3 --task "pick and place"
    lerobot-v3-bridge validate ./teleop_v3

Raw input layout (episode tables and matching MP4 files live directly in the directory):

    raw_teleop/
      episode_000000.jsonl
      episode_000000.mp4
      episode_000001.csv
      episode_000001.mp4

Each JSONL record or CSV row must contain timestamp (seconds), state (numeric vector), and action (numeric vector). CSV vectors may be JSON arrays such as "[0.1, 0.2]" or comma-separated values such as "0.1,0.2". Table row count must equal the matching MP4 frame count. Episodes must use consistent state/action dimensions and compatible video codec, resolution, pixel format, and frame rate. Video is passed through the existing v3 conversion path without re-encoding.

The raw table reader is an adapter boundary so HDF5 support can be added without changing the v3 writer.

## Python API

    from lerobot_v3_bridge.import_raw import import_raw_dataset
    import_raw_dataset("./raw_teleop", "./teleop_v3", task="pick and place")

## Verification

Synthetic tests create small H.264 MP4 recordings and validate the resulting v3.0 dataset with the package structural validator. The validator does not replace loading the dataset with lerobot.

## Limitations

- Raw table formats currently supported: JSONL and CSV.
- Raw timestamps are retained as the timestamp feature; the MP4 stream frame rate is used for dataset metadata.
