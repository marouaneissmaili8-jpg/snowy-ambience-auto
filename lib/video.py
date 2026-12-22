"""Video helpers: hidden-seam loop, 3h loop + audio mux (stream copy), probing."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

FFMPEG = "ffmpeg"
FFPROBE = "ffprobe"


def _run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    print("  $", " ".join(str(c) for c in cmd[:14]), ("..." if len(cmd) > 14 else ""), flush=True)
    return subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **kw)


def probe(path: str | Path) -> dict:
    res = subprocess.run(
        [FFPROBE, "-v", "error", "-show_entries",
         "format=duration,size,bit_rate:stream=codec_type,codec_name,width,height,r_frame_rate,sample_rate,channels",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    data = json.loads(res.stdout)
    out = {"duration": float(data["format"].get("duration", 0) or 0),
           "size": int(data["format"].get("size", 0) or 0),
           "bit_rate": int(data["format"].get("bit_rate", 0) or 0), "streams": data.get("streams", [])}
    for s in out["streams"]:
        if s["codec_type"] == "video":
            out["video"] = s
        elif s["codec_type"] == "audio":
            out["audio"] = s
    return out


def make_loop(src: str | Path, out: str | Path, fps: int = 24, crf: int = 20,
              maxrate: str = "4000k", bufsize: str = "8000k", trim_lead: float = 1.0) -> float:
    """Turn any clip (duration D) into a seamless loop of length D - trim_lead.

    The last `trim_lead` seconds of the clip are crossfaded into its first
    `trim_lead` seconds, so the loop join is invisible. The pixels themselves
    are unchanged (only encoder settings + downscale of >1080p sources).
    Returns the loop duration in seconds.
    """
    info = probe(src)
    dur = info["duration"]
    if dur < trim_lead + 2.0:
        raise RuntimeError(f"clip too short ({dur:.1f}s) for seam hiding")
    v = info.get("video") or {}
    w = int(v.get("width") or 0)
    prep = f"fps={fps},setsar=1"
    if w > 1920:
        prep += ",scale=1920:-2"
    prep += ",format=yuv420p"
    offset = round(dur - 2 * trim_lead, 3)
    fc = (
        f"[0:v]{prep},split=2[a][b];"
        f"[a]trim=start={trim_lead},setpts=PTS-STARTPTS[main];"
        f"[b]trim=start=0:end={trim_lead},setpts=PTS-STARTPTS[head];"
        f"[main][head]xfade=transition=fade:duration={trim_lead}:offset={offset},format=yuv420p[out]"
    )
    _run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src),
          "-an", "-filter_complex", fc, "-map", "[out]",
          "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
          "-maxrate", maxrate, "-bufsize", bufsize, "-pix_fmt", "yuv420p", str(out)])
    loop_dur = probe(out)["duration"]
    return loop_dur


def build_final(loop_path: str | Path, audio_path: str | Path, out_path: str | Path,
                duration: float = 10800.0) -> dict:
    """Loop the short video to `duration` and mux the audio, stream copy only."""
    loop_dur = probe(loop_path)["duration"]
    if loop_dur <= 0:
        raise RuntimeError("invalid loop duration")
    loops = int(duration // loop_dur) + 2
    _run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-fflags", "+genpts",
          "-stream_loop", str(loops), "-i", str(loop_path),
          "-i", str(audio_path), "-t", str(int(duration)),
          "-map", "0:v:0", "-map", "1:a:0", "-c", "copy",
          "-movflags", "+faststart", "-avoid_negative_ts", "make_zero", str(out_path)])
    return probe(out_path)


def verify_output(path: str | Path, expect_duration: float = 10800.0) -> dict:
    info = probe(path)
    v = info.get("video") or {}
    a = info.get("audio") or {}
    ok = (v.get("codec_name") == "h264" and a.get("codec_name") == "aac"
          and abs(info["duration"] - expect_duration) < 2.0)
    return {"ok": ok, "duration": info["duration"], "size": info["size"],
            "video": f"{v.get('width')}x{v.get('height')}@{v.get('r_frame_rate')}",
            "audio": f"{a.get('codec_name')} {a.get('sample_rate')}Hz {a.get('channels')}ch"}
