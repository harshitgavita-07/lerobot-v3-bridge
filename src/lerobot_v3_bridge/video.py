"""Video helpers built on PyAV.

``concatenate_video_files`` mirrors lerobot's own implementation: it remuxes
packets through ffmpeg's concat demuxer with stream copy (no re-encode) and
moves the moov atom to the front (faststart).
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Sequence

import av


def get_video_duration_in_s(video_path: str | Path) -> float:
    """Duration of a video file in seconds, via PyAV."""
    with av.open(str(video_path)) as container:
        video_stream = container.streams.video[0]
        if video_stream.duration is not None:
            return float(video_stream.duration * video_stream.time_base)
        return float(container.duration / av.time_base)


def get_video_info(video_path: str | Path) -> dict:
    """Basic compatibility facts about the first video stream."""
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        return {
            "video.width": stream.codec_context.width,
            "video.height": stream.codec_context.height,
            "video.codec": stream.codec_context.name,
            "video.pix_fmt": stream.codec_context.pix_fmt,
            "video.fps": float(stream.codec_context.base_rate),
        }


def concatenate_video_files(
    input_video_paths: Sequence[str | Path],
    output_video_path: str | Path,
    overwrite: bool = True,
    compatibility_check: bool = False,
) -> None:
    """Concatenate videos into one mp4 with stream copy (no re-encode).

    All inputs must share codec, resolution and frame rate. Set
    ``compatibility_check=True`` to enforce that before concatenating.
    """
    output_video_path = Path(output_video_path)

    if output_video_path.exists() and not overwrite:
        return
    if len(input_video_paths) == 0:
        raise FileNotFoundError("No input video paths provided.")

    output_video_path.parent.mkdir(parents=True, exist_ok=True)

    if compatibility_check:
        reference = get_video_info(input_video_paths[0])
        for input_path in input_video_paths[1:]:
            info = get_video_info(input_path)
            for key in ("video.height", "video.width", "video.fps", "video.codec", "video.pix_fmt"):
                if info[key] != reference[key]:
                    raise ValueError(
                        f"Input video {input_path} is not compatible with the reference "
                        f"{input_video_paths[0]}: {key} {info[key]} != {reference[key]}."
                    )

    # ffconcat playlist for ffmpeg's concat demuxer
    tmp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".ffconcat", delete=False)
    with tmp:
        tmp.write("ffconcat version 1.0\n")
        for input_path in input_video_paths:
            path = Path(input_path).resolve().as_posix().replace("'", "'\\''")
            tmp.write(f"file '{path}'\n")
    tmp_concatenate_path = tmp.name

    input_container = av.open(tmp_concatenate_path, mode="r", format="concat", options={"safe": "0"})

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_named_file:
        tmp_output_video_path = tmp_named_file.name

    output_container = av.open(tmp_output_video_path, mode="w", options={"movflags": "faststart"})

    stream_map = {}
    for input_stream in input_container.streams:
        if input_stream.type in ("video", "audio", "subtitle"):
            stream_map[input_stream.index] = output_container.add_stream_from_template(
                template=input_stream, opaque=True
            )
            stream_map[input_stream.index].time_base = input_stream.time_base

    for packet in input_container.demux():
        if packet.stream.index not in stream_map:
            continue
        if packet.dts is None:  # skip demux flushing packets
            continue
        packet.stream = stream_map[packet.stream.index]
        output_container.mux(packet)

    input_container.close()
    output_container.close()
    shutil.move(tmp_output_video_path, output_video_path)
    Path(tmp_concatenate_path).unlink()
