# lerobot-v3-bridge

A small tool that turns robot-learning datasets into the newest LeRobot format (called **v3.0**), and checks that the result is built correctly.

## The problem

LeRobot is a popular open-source toolkit for robot learning. It stores recorded robot data (movements, camera video, tasks) in a "dataset" folder with a fixed layout. That layout has changed over time. The versions are called v2.0, v2.1 and v3.0.

- Many public datasets on Hugging Face (a website for sharing datasets) are still in the old v2.x layout.
- Newer tools, such as [Ivy by Interlatent](https://interlatent.com/docs/ivy/import-datasets), read v3.0 directly.
- LeRobot has its own converter, but it only accepts v2.1, and it needs the full LeRobot install plus PyTorch (a very large machine-learning library).
- Your own raw recordings (a table of numbers plus an MP4 video per episode) have no easy path into v3.0 at all.

## What this tool does

- Converts v2.0 and v2.1 datasets to v3.0.
- Imports raw recordings (JSONL or CSV tables plus MP4 videos) into v3.0.
- Checks any v3.0 dataset with a `validate` command.
- Can download a dataset from Hugging Face and upload the result back (free tier, private repos work).
- Runs anywhere Python runs. It does not need LeRobot or PyTorch.

Some words used below:
- **Episode**: one recording of the robot doing one attempt at a task.
- **Frame**: one time step in an episode (one row of numbers plus one video picture).
- **Stats**: summary numbers per column (smallest, largest, average, spread). Training code uses them to scale the data.

## Install

```bash
pip install -e .          # from a copy of this repo
pip install -e ".[dev]"   # also installs the test tools
```

It needs Python plus numpy, pandas, pyarrow, av, huggingface_hub and tqdm. All of these install as ready-made packages on Linux, macOS and Windows.

## Commands

```bash
# 1. Convert a dataset folder on your computer
lerobot-v3-bridge convert ./my_v2_dataset -o ./my_v3_dataset

# 2. Convert straight from Hugging Face (add --revision to pick a branch or tag)
lerobot-v3-bridge convert --from-hub username/my-v2-dataset -o ./out
lerobot-v3-bridge convert --from-hub lerobot/pusht --revision v2.0 -o ./pusht_v3

# 3. Convert and upload the result to your Hugging Face account
lerobot-v3-bridge convert --from-hub username/my-v2-dataset --push-to-hub username/my-dataset-v3

# 4. Import raw recordings
lerobot-v3-bridge import-raw ./raw_teleop -o ./teleop_v3 --task "pick and place"

# 5. Check a v3.0 dataset (local or on Hugging Face)
lerobot-v3-bridge validate ./my_v3_dataset
lerobot-v3-bridge validate --from-hub lerobot/pusht
```

Private Hugging Face repos: set the `HF_TOKEN` environment variable to an access token (a write token if you upload), or run `huggingface-cli login`. Never paste a token into a chat or commit it.

Your original files are never changed. The output folder must be empty or new.

You can also call it from Python: `convert_dataset(src, dst)`, `import_raw_dataset(src, dst)` and `validate_v3(dst)`.

## Raw recordings: what the folder must look like

```text
raw_teleop/
  episode_000000.jsonl
  episode_000000.mp4
  episode_000001.csv
  episode_000001.mp4
```

- Each row needs `timestamp` (seconds), `state` (list of numbers) and `action` (list of numbers).
- In CSV files a list can be written as `"[0.1, 0.2]"` or as `"0.1,0.2"`.
- The number of rows must equal the number of video frames.
- Every episode must use the same state and action sizes, and videos must share codec, size, pixel format and frame rate.
- The video frame rate becomes the dataset frame rate.

## How the conversion works

The old layout has one file per episode. v3.0 packs many episodes into a few big files and keeps the episode list in a table file.

- Data: `data/chunk-XXX/episode_XXXXXX.parquet` becomes `data/chunk-XXX/file-XXX.parquet` (many episodes per file, split at about 100 MB).
- Video: `videos/chunk-XXX/<camera>/episode_XXXXXX.mp4` becomes `videos/<camera>/chunk-XXX/file-XXX.mp4` (split at about 200 MB). Videos are joined without re-encoding, so the pictures are not changed.
- Tasks: `meta/tasks.jsonl` becomes `meta/tasks.parquet`.
- Episode list and stats: `meta/episodes.jsonl` and `meta/episodes_stats.jsonl` become one table, `meta/episodes/chunk-000/file-000.parquet`. It records where each episode sits in the big files.
- `meta/info.json` is rewritten for v3.0, and `meta/stats.json` (whole-dataset stats) is rebuilt from the per-episode stats.
- v2.0 datasets have no per-episode stats file, so the tool computes them from the data and videos. This takes longer.

## Proof: what was measured

**Tests.** The default test suite had 11 passing tests when this README was written. It covers made-up v2.0, v2.1 and raw datasets with real H.264 video: file layout, `info.json` fields, episode positions, tasks, stats, row-for-row data, video length, splitting into several files, and rejection of wrong input. A separate set of 3 tests downloads real datasets from Hugging Face and passed (`pytest -m network`).

**Real v2.1 dataset** (`ncavallo/so100_test_lerobot2_4`, 4 episodes, 1037 frames). After conversion it was opened with LeRobot 0.4.4 itself. All 1037 rows matched the source, episode boundaries were right, and every video frame matched the source exactly.

**Real v2.0 dataset** (`lerobot/pusht`, branch `v2.0`, 206 episodes, 25650 frames). Converted in about 45 seconds and `validate` passed.

**Raw import.** `import-raw` was run on real recordings in JSONL, CSV and mixed form, and the results passed `validate`.

**Ivy.** Harshit reported that Ivy imported the converted dataset (4 of 4 episodes). This was run by him in his own Ivy account and was not re-checked here.

**Side-by-side with the official v3.0 version.** `lerobot/pusht` also exists natively in v3.0 (branch `main`). We converted its v2.0 branch with this tool and compared the two:

- Data table: same shape, same columns and types. All 10 columns are exactly equal in all 25650 rows (largest difference 0).
- Episode list: all 206 episodes have the same lengths, start and end positions, tasks and video positions (100%).
- Tasks: identical.
- Video: same codec (AV1) and frame rate. All 25650 frames decode to identical pictures (largest pixel difference 0). The video file bytes differ, so the files are not identical, but the pictures are.
- `info.json`: 12 of 13 fields equal. The one difference is the video split size setting (500 in the official file, 200 here). It has no effect at this size.
- Whole-dataset stats: for every column except the camera, the largest difference is below 0.00001. For the camera, the average differs by up to 0.00018, the spread by up to 0.0004, and the frame count is 25650 here against 19619 in the official file. The official file appears to use only some of the video frames for camera stats. That is our reading, not checked in their code.
- Per-episode stats: all columns except the camera match to within 0.0003 (most to within 0.000001). The camera columns differ a little more (average up to 0.0027, spread up to 0.006, smallest value up to 0.26 on a 0 to 1 scale) for the same likely reason.
- These numbers come from one dataset (`lerobot/pusht`). They are not a score for every dataset.

**A bug this comparison found.** Before the fix, whole-dataset stats for single-number columns (timestamp, frame_index, episode_index, index, task_index and the `next.*` columns) were wrong for converted v2.0 datasets. They were saved as a list of 206 numbers instead of 1, and the values were wrong. The data, videos and episode list were not affected. The fix is in a separate pull request that is not merged yet. The comparison numbers above were measured with the fix. v2.1 conversions copy their stats from the source, so they were not affected by this path.

## Limits

- v2.0 datasets whose cameras are stored as PNG pictures inside the data table (`dtype: "image"`) are rejected. Re-encode them to video first.
- All episode videos of one camera must share codec, size and frame rate. Nothing is re-encoded.
- The episode table is one file, which is fine up to about 100 MB of metadata.
- `validate` checks the layout only. It does not prove a training run will work.
- Raw import supports JSONL and CSV. HDF5 is not supported.
- The camera stats are not identical to the official ones (see above).

## Next steps

- Merge the stats fix.
- Add a test that compares scalar-column stats with a recomputation from the data.
- Support HDF5 raw import and PNG-picture datasets.
- Publish on PyPI so `pip install lerobot-v3-bridge` works.
