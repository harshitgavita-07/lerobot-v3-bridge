"""Shared constants for the LeRobot dataset formats.

Values mirror lerobot's own ``src/lerobot/datasets/utils.py`` so the output of
this converter matches what ``lerobot`` produces and reads.
"""

V20 = "v2.0"
V21 = "v2.1"
V30 = "v3.0"
SUPPORTED_INPUT_VERSIONS = (V20, V21)

DEFAULT_CHUNK_SIZE = 1000  # max number of files per chunk
DEFAULT_DATA_FILE_SIZE_IN_MB = 100  # max size per data file
DEFAULT_VIDEO_FILE_SIZE_IN_MB = 200  # max size per video file

CHUNK_FILE_PATTERN = "chunk-{chunk_index:03d}/file-{file_index:03d}"

INFO_PATH = "meta/info.json"
STATS_PATH = "meta/stats.json"
DEFAULT_TASKS_PATH = "meta/tasks.parquet"
DEFAULT_EPISODES_PATH = "meta/episodes/" + CHUNK_FILE_PATTERN + ".parquet"
DEFAULT_DATA_PATH = "data/" + CHUNK_FILE_PATTERN + ".parquet"
DEFAULT_VIDEO_PATH = "videos/{video_key}/" + CHUNK_FILE_PATTERN + ".mp4"

LEGACY_EPISODES_PATH = "meta/episodes.jsonl"
LEGACY_EPISODES_STATS_PATH = "meta/episodes_stats.jsonl"
LEGACY_TASKS_PATH = "meta/tasks.jsonl"
