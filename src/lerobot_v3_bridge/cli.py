"""Command line interface: convert|import-raw|validate."""
from __future__ import annotations
import argparse, logging, sys, tempfile
from pathlib import Path
from .constants import DEFAULT_DATA_FILE_SIZE_IN_MB, DEFAULT_VIDEO_FILE_SIZE_IN_MB
from .convert import convert_dataset
from .hub import download_dataset, push_dataset
from .import_raw import import_raw_dataset
from .validate import validate_v3

def _resolve_source(source, from_hub, revision, workdir):
    if from_hub:
        local = workdir / source.replace("/", "_")
        download_dataset(source, revision, local)
        return local, source
    path = Path(source)
    if not path.is_dir():
        raise FileNotFoundError(f"No such dataset directory: {source}")
    return path, source

def cmd_convert(args):
    with tempfile.TemporaryDirectory(prefix="lerobot_v3_bridge_") as tmp:
        source_path, display = _resolve_source(args.source, args.from_hub, args.revision, Path(tmp))
        out_root = Path(args.output) if args.output else Path.cwd() / f"{display.replace('/', '_')}_v30"
        summary = convert_dataset(source_path, out_root, data_file_size_in_mb=args.data_file_size_in_mb,
                                  video_file_size_in_mb=args.video_file_size_in_mb)
    print(f"converted {display}: {summary['from_version']} -> {summary['to_version']}")
    print(f"  episodes: {summary['total_episodes']}  frames: {summary['total_frames']}  videos: {'yes' if summary['has_videos'] else 'no'}")
    print(f"  output: {summary['output']}")
    issues = validate_v3(out_root)
    if issues:
        print("validation found problems:", file=sys.stderr)
        for issue in issues: print(f"  - {issue}", file=sys.stderr)
        return 1
    print("  validation: ok")
    if args.push_to_hub:
        url = push_dataset(out_root, args.push_to_hub, private=args.private)
        print(f"  pushed: {url} (tagged v3.0)")
    return 0

def cmd_import_raw(args):
    summary = import_raw_dataset(args.source, args.output, task=args.task, video_key=args.video_key,
        data_file_size_in_mb=args.data_file_size_in_mb, video_file_size_in_mb=args.video_file_size_in_mb)
    print(f"imported raw recordings: {summary['to_version']}")
    print(f"  episodes: {summary['total_episodes']}  frames: {summary['total_frames']}  videos: yes")
    print(f"  output: {summary['output']}")
    issues = validate_v3(args.output)
    if issues:
        print("validation found problems:", file=sys.stderr)
        for issue in issues: print(f"  - {issue}", file=sys.stderr)
        return 1
    print("  validation: ok")
    return 0

def cmd_validate(args):
    if args.from_hub:
        with tempfile.TemporaryDirectory(prefix="lerobot_v3_bridge_") as tmp:
            source_path, display = _resolve_source(args.source, True, args.revision, Path(tmp))
            issues = validate_v3(source_path)
    else:
        display, issues = args.source, validate_v3(args.source)
    if issues:
        print(f"{display}: {len(issues)} problem(s)")
        for issue in issues: print(f"  - {issue}")
        return 1
    print(f"{display}: valid LeRobot v3.0 layout")
    return 0

def build_parser():
    parser = argparse.ArgumentParser(prog="lerobot-v3-bridge",
        description="Convert LeRobot v2.x or raw teleoperation recordings to v3.0. No lerobot/PyTorch required.")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("convert", help="convert a v2.0/v2.1 dataset to v3.0")
    p.add_argument("source"); p.add_argument("-o", "--output")
    p.add_argument("--from-hub", action="store_true"); p.add_argument("--revision")
    p.add_argument("--data-file-size-in-mb", type=int, default=DEFAULT_DATA_FILE_SIZE_IN_MB)
    p.add_argument("--video-file-size-in-mb", type=int, default=DEFAULT_VIDEO_FILE_SIZE_IN_MB)
    p.add_argument("--push-to-hub", metavar="REPO_ID"); p.add_argument("--private", action="store_true")
    p.set_defaults(func=cmd_convert)
    p = sub.add_parser("import-raw", help="import per-episode JSONL/CSV + MP4 teleoperation recordings")
    p.add_argument("source", help="directory containing matching episode_N.jsonl/csv and episode_N.mp4 files")
    p.add_argument("-o", "--output", required=True); p.add_argument("--task", default="teleoperation")
    p.add_argument("--video-key", default="observation.images.top")
    p.add_argument("--data-file-size-in-mb", type=int, default=DEFAULT_DATA_FILE_SIZE_IN_MB)
    p.add_argument("--video-file-size-in-mb", type=int, default=DEFAULT_VIDEO_FILE_SIZE_IN_MB)
    p.set_defaults(func=cmd_import_raw)
    p = sub.add_parser("validate", help="check a v3.0 dataset layout")
    p.add_argument("source"); p.add_argument("--from-hub", action="store_true"); p.add_argument("--revision")
    p.set_defaults(func=cmd_validate)
    return parser

def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    return args.func(args)

if __name__ == "__main__":
    sys.exit(main())
