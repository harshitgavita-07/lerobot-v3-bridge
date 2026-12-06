# lerobot-v3-bridge

Convert LeRobot **v2.0 / v2.1** datasets to the **v3.0** format, and validate the result.

Standalone: it does **not** need a `lerobot` or PyTorch install. Dependencies are
`numpy`, `pandas`, `pyarrow`, `av`, `huggingface_hub`, `tqdm` — all pure wheels that
install on Linux, macOS and Windows.

## Why

[LeRobotDataset v3.0](https://huggingface.co/docs/lerobot/lerobot-dataset-v3) is the
current LeRobot dataset format: many episodes per Parquet/MP4 file, Parquet-based
episode metadata, Hub-native streaming. Tooling in the robot-data stack imports v3.0
directly — for example [Ivy by Interlatent](https://interlatent.com/docs/ivy/import-datasets).
A lot of public datasets are still on v2.x, and lerobot's own converter
(`lerobot/scripts/convert_dataset_v21_to_v30.py`) requires a full lerobot + PyTorch
install and accepts **v2.1 only**.

This package:

- converts **v2.0 and v2.1** (v2.0 datasets lack `episodes_stats.jsonl`, so the
  per-episode stats are computed during conversion),
- imports raw per-episode JSONL/CSV + MP4 teleoperation recordings,
- runs anywhere Python runs — no lerobot, no torch,
- adds a `validate` command that checks the v3.0 layout end to end,
- optionally downloads the source from, and pushes the result to, the Hugging Face Hub
  (free tier).

## Install

```bash
pip install -e .          # from this repo
pip install -e ".[dev]"   # with pytest for the test suite
```

## Usage

```bash
# convert a local dataset folder
lerobot-v3-bridge convert ./my_v2_dataset -o ./my_v3_dataset

# convert straight from the Hub
lerobot-v3-bridge convert --from-hub ncavallo/so100_test_lerobot2_4 -o ./out

# convert and push the result to the Hub (uses HF_TOKEN or huggingface-cli login)
lerobot-v3-bridge convert ./my_v2_dataset --push-to-hub username/my-dataset-v3

# import raw teleoperation recordings (one table and one MP4 per episode)
lerobot-v3-bridge import-raw ./raw_teleop -o ./teleop_v3 --task "pick and place"

# check any v3.0 dataset
lerobot-v3-bridge validate ./my_v3_dataset
lerobot-v3-bridge validate --from-hub lerobot/pusht
```

## Bring your own Hugging Face dataset

Point `convert` at any v2.0 or v2.1 dataset repo on the Hub - public or private - and get
a v3.0 dataset back:

```bash
# public repo, latest revision
lerobot-v3-bridge convert --from-hub username/my-v2-dataset -o ./my_v3_dataset

# a specific revision, tag or branch (e.g. the lerobot team's v2.0 branch of PushT)
lerobot-v3-bridge convert --from-hub lerobot/pusht --revision v2.0 -o ./pusht_v3

# push the converted dataset straight back to the Hub (tagged v3.0)
lerobot-v3-bridge convert --from-hub username/my-v2-dataset --push-to-hub username/my-dataset-v3
```

Private repos work too: set `HF_TOKEN` (a Hugging Face access token) or run
`huggingface-cli login` first, then use the same commands. v2.0 datasets have no
`episodes_stats.jsonl`, so per-episode stats are computed from the data and videos during
conversion (this takes a little longer); v2.1 stats carry over as-is. All Hub operations
are free-tier.

Raw input layout (episode tables and matching MP4 files live directly in the directory):

```text
raw_teleop/
  episode_000000.jsonl
  episode_000000.mp4
  episode_000001.csv
  episode_000001.mp4
```

Each JSONL record or CSV row must contain `timestamp` (seconds), `state` (numeric vector), and `action` (numeric vector). CSV vectors may be JSON arrays such as `"[0.1, 0.2]"` or comma-separated values such as `"0.1,0.2"`. The table row count must equal the corresponding MP4 frame count. Episodes must use consistent state/action dimensions and compatible video codec, resolution, pixel format and frame rate. Raw timestamps (float64 seconds, relative or Unix epoch) are retained as a feature; MP4 frame rate supplies dataset FPS. Episode numbers need not start at zero; the train split covers the imported episode range.

Python API: `convert_dataset(src, dst)`, `import_raw_dataset(src, dst)` and `validate_v3(dst)` from `lerobot_v3_bridge` / `lerobot_v3_bridge.import_raw`.

## What the conversion does

Mirrors lerobot's official v2.1→v3.0 migration:

| v2.x | v3.0 |
| --- | --- |
| `data/chunk-XXX/episode_XXXXXX.parquet` (one file per episode) | `data/chunk-XXX/file-XXX.parquet` (many episodes per file, split at ~100 MB uncompressed) |
| `videos/chunk-XXX/<camera>/episode_XXXXXX.mp4` | `videos/<camera>/chunk-XXX/file-XXX.mp4` (split at ~200 MB) |
| `meta/tasks.jsonl` | `meta/tasks.parquet` |
| `meta/episodes.jsonl` + `meta/episodes_stats.jsonl` | `meta/episodes/chunk-000/file-000.parquet` (episode rows with data/video locations, tasks, lengths, flattened per-episode stats) |
| `meta/info.json` @ v2.x | `meta/info.json` @ `v3.0` with v3 path templates |
| — | `meta/stats.json` re-aggregated from the per-episode stats |

Videos are concatenated with stream copy (no re-encode), so frames are bit-identical.
The input directory is never modified.

## Verification

What the test suite covers (`pytest`):

- Synthetic v2.1 and v2.0 datasets (with real H.264 video): layout, `info.json`
  fields, episode metadata offsets, tasks, global stats math, row-for-row data
  preservation, video duration preservation, forced multi-file splitting, and
  rejection of wrong versions / non-empty outputs.
- Synthetic raw teleoperation recordings using JSONL and CSV tables with H.264 MP4 videos; output is checked by `validate_v3` and the CLI.
- Public datasets from the Hub (`pytest -m network`):
  [ncavallo/so100_test_lerobot2_3](https://huggingface.co/datasets/ncavallo/so100_test_lerobot2_3)
  (v2.1, 1 episode) and
  [ncavallo/so100_test_lerobot2_4](https://huggingface.co/datasets/ncavallo/so100_test_lerobot2_4)
  (v2.1, 4 episodes, 1037 frames).

Additionally, the converted output of `ncavallo/so100_test_lerobot2_4` was opened with
lerobot 0.4.4's `LeRobotDataset`: all 1037 rows matched the source via lerobot's own
loader, episode boundaries read back correctly, and every video frame decoded
bit-identical to the source episodes. A converted synthetic v2.0 dataset loads the same
way, with its computed stats parsed from `stats.json`.

## Limitations

- v2.0 datasets whose camera features use `dtype: "image"` (PNG rows instead of video)
  are rejected: their per-episode image stats can't be computed here. Re-encode to
  video first. (`dtype: "video"` is fully supported; stats are computed by decoding.)
- Video concatenation requires all episode videos of a camera to share codec,
  resolution and frame rate (same constraint as lerobot's own converter). Nothing is
  re-encoded.
- Episode metadata is written as a single Parquet file, matching lerobot's writer
  (fine up to ~100 MB of metadata).
- `validate` is a structural check, not a lerobot load test.
- Raw teleoperation import currently supports JSONL and CSV; HDF5 is not implemented.

## Roadmap

- Import from non-LeRobot teleop formats (raw JSONL/CSV + MP4, HDF5) straight into v3.0.
- Optional Hub PR flow for proposing converted versions upstream.
