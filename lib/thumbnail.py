"""Thumbnail = plain photo frame from the clip (no text, no overlay, no filter)."""
from __future__ import annotations

import subprocess
from pathlib import Path

FFMPEG = "ffmpeg"


def make_plain_thumbnail(image_path: str | Path, out: str | Path) -> str:
    """Plain raw frame: the generated still, just resized to 1280x720 (no text/filter)."""
    vf = "scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720,setsar=1"
    subprocess.run(
        [FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
         "-i", str(image_path), "-frames:v", "1", "-vf", vf, "-q:v", "2", str(out)],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    return str(out)


def make_thumbnail(src_clip: str | Path, out: str | Path, at: float | None = None,
                   duration: float = 0.0) -> str:
    if at is None:
        at = min(25.0, duration / 2.0) if duration > 4 else 0.0
    vf = "scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720,setsar=1"
    subprocess.run(
        [FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{at:.2f}",
         "-i", str(src_clip), "-frames:v", "1", "-vf", vf, "-q:v", "2", str(out)],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    return str(out)
