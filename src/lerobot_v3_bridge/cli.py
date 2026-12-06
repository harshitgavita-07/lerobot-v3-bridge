"""Command line interface: lerobot-v3-bridge convert|import-raw|validate."""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
from pathlib import Path

from .constants import DEFAULT_DATA_FILE_SIZE_IN_MB, DEFAULT_VIDEO_FILE_SIZE_IN_MB
from .convert import convert_dataset
from .hub import download_dataset, push_dataset
from .import_raw import import_raw_dataset
from .validate import validate_v3


def _resolve_source(source: str, from_hub: bool, revision: str | None, workdir: Path) -> tuple[Path, str]:
    """Return (local_path, display_name) for a local dir or a hub repo id."""
    if from_hub:
        local = workdir / source.replace("/", "_")
        download_dataset(source, revision, local)
        return local, source
    path = Path(source)
    if not path.is_dir():
        raise FileNotFoundError(f"No such dataset directory: {source}")
    return path, source


def cmd_convert(args: argparse.Namespace) -> int:
    with tempfile.TemporaryDirectory(prefix="lerobot_v3_bridge_") as tmp:
        if args.from_hub:
            source_path, display = _resolve_source(args.source, True, args.revision, Path(tmp))
        else:
            source_path, display = _resolve_source(args.source, False, None, Path(tmp))

        if args.output:
            out_root = Path(args.output)
        else:
            name = display.replace("/", "_")
            out_root = Path.cwd() / f"{name}_v30"

        summary = convert_dataset(
            source_path,
            out_root,
            data_file_size_in_mb=args.data_file_size_in_mb,
            video_file_size_in_mb=args.video_file_size_in_mb,
        )

    print(f"converted {display}: {summary['from_version']} -> {summary['to_version']}")
    print(f"  episodes: {summary['total_episodes']}  frames: {summary['total_frames']}  "
          f"videos: {'yes' if summary['has_videos'] else 'no'}")
    print(f"  output: {summary['output']}")

    issues = validate_v3(out_root)
    if issues:
        print("validation found problems:", file=sys.stderr)
        for issue in issues:
            print(f"  - {issue}", file=sys.stderr)
        return 1
    print("  validation: ok")

    if args.push_to_hub:
        url = push_dataset(out_root, args.push_to_hub, private=args.private)
        print(f"  pushed: {url} (tagged v3.0)")
    return 0


def cmd_import_raw(args: argparse.Namespace) -> int:
    summary = import_raw_dataset(
        args.source,
        args.output,
        task=args.task,
        video_key=args.video_key,
        data_file_size_in_mb=args.data_file_size_in_mb,
        video_file_size_in_mb=args.video_file_size_in_mb,
    )
    print(f"imported raw recordings: {summary['to_version']}")
    print(f"  episodes: {summary['total_episodes']}  frames: {summary['total_frames']}  videos: yes")
    print(f"  output: {summary['output']}")
    issues = validate_v3(args.output)
    if issues:
        print("validation found problems:", file=sys.stderr)
        for issue in issues:
            print(f"  - {issue}", file=sys.stderr)
        return 1
    print("  validation: ok")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    if args.from_hub:
        with tempfile.TemporaryDirectory(prefix="lerobot_v3_bridge_") as tmp:
            source_path, display = _resolve_source(args.source, True, args.revision, Path(tmp))
            issues = validate_v3(source_path)
    else:
        display = args.source
        issues = validate_v3(args.source)
    if issues:
        print(f"{display}: {len(issues)} problem(s)")
        for issue in issues:
            print(f"  - {issue}")
        return 1
    print(f"{display}: valid LeRobot v3.0 layout")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lerobot-v3-bridge",
        description="Convert LeRobot v2.0/v2.1 datasets to the v3.0 format and validate them. "
        "Standalone: no lerobot or PyTorch install required.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_convert = sub.add_parser("convert", help="convert a v2.0/v2.1 dataset to v3.0")
    p_convert.add_argument("source", help="local dataset directory, or a HF repo id with --from-hub")
    p_convert.add_argument("-o", "--output", help="output directory (default: <name>_v30)")
    p_convert.add_argument("--from-hub", action="store_true", help="download SOURCE from the HF hub first")
    p_convert.add_argument("--revision", help="hub revision/tag to download (with --from-hub)")
    p_convert.add_argument("--data-file-size-in-mb", type=int, default=DEFAULT_DATA_FILE_SIZE_IN_MB)
    p_convert.add_argument("--video-file-size-in-mb", type=int, default=DEFAULT_VIDEO_FILE_SIZE_IN_MB)
    p_convert.add_argument("--push-to-hub", metavar="REPO_ID",
                           help="upload the result to this HF dataset repo and tag it v3.0 "
                                "(uses HF_TOKEN or huggingface-cli login)")
    p_convert.add_argument("--private", action="store_true", help="create the hub repo as private")
    p_convert.set_defaults(func=cmd_convert)

    p_raw = sub.add_parser(
        "import-raw",
        help="import per-episode JSONL/CSV tables and matching MP4 teleoperation videos",
    )
    p_raw.add_argument("source", help="directory containing episode_N.jsonl/csv and episode_N.mp4 pairs")
    p_raw.add_argument("-o", "--output", required=True, help="output LeRobot v3.0 directory")
    p_raw.add_argument("--task", default="teleoperation", help="task label stored in dataset metadata")
    p_raw.add_argument("--video-key", default="observation.images.top", help="LeRobot video feature key")
    p_raw.add_argument("--data-file-size-in-mb", type=int, default=DEFAULT_DATA_FILE_SIZE_IN_MB)
    p_raw.add_argument("--video-file-size-in-mb", type=int, default=DEFAULT_VIDEO_FILE_SIZE_IN_MB)
    p_raw.set_defaults(func=cmd_import_raw)

    p_validate = sub.add_parser("validate", help="check a v3.0 dataset layout")
    p_validate.add_argument("source", help="local dataset directory, or a HF repo id with --from-hub")
    p_validate.add_argument("--from-hub", action="store_true", help="download SOURCE from the HF hub first")
    p_validate.add_argument("--revision", help="hub revision/tag to download (with --from-hub)")
    p_validate.set_defaults(func=cmd_validate)

    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
