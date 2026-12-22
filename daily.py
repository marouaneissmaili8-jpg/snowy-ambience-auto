#!/usr/bin/env python3
"""Daily pipeline — Snowy Ambience Auto.

100% from-scratch content (no stock footage, no image API):
  1. paint a unique cozy snowy room procedurally (lib/painting.py, channel theme + seed)
  2. render a seamlessly looping subtle-motion clip (live flames, firelight, snow in windows)
  3. build the long-form video (stream copy loop) + calm soundtrack (soft fire + quiet pad)
  4. plain photo-frame thumbnail (1280x720, no text, no overlay)
  5. upload to YouTube + set thumbnail, scheduled to publish at the channel's evening slot
     (18:00 / 18:10 / 18:20 Africa/Casablanca)
  6. save state/channel_N.json (history of uploads, durations, seeds)

Examples:
  python daily.py --channel 1 --test        # short local smoke test, no upload
  python daily.py --channel 1 --no-upload   # full build, no upload
  python daily.py --channel 1               # build + upload scheduled
  python daily.py --channel 1 --now-public  # upload public immediately
  python daily.py --channel 1 --duration 5400   # force a 90-minute cut
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except Exception:
    pass

from lib import audio as audio_lib
from lib import clips as clip_lib
from lib import scene as scene_lib
from lib import thumbnail as thumb_lib
from lib import video as video_lib
from lib import youtube as yt_lib


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def load_config() -> dict:
    cfg = clip_lib.load_json(ROOT / "channels.json")
    if not cfg:
        raise SystemExit("channels.json missing")
    return cfg


def _length_label(seconds: float) -> str:
    minutes = int(round(seconds / 60.0))
    if minutes >= 120:
        h, m = divmod(minutes, 60)
        return f"{h}h{m:02d}" if m else f"{h} hours"
    return f"{minutes} minutes"


def build_description(ch: dict, title: str, duration: float) -> str:
    theme = ch.get("theme", "snowy cabin")
    intro = ch.get("description_intro") or (
        f"Step inside a quiet, snow-covered {theme} where the fire is warm, the snow falls softly, "
        f"and the rest of the world stays outside."
    )
    extra = ch.get("description_extra") or ""
    hashtags = ch.get("hashtags") or ["#CozyAmbience", "#SnowfallAmbience", "#FireplaceSounds",
                                      "#DeepSleep", "#WinterAmbience", "#RelaxingSounds"]
    length = _length_label(duration)
    parts = [
        title,
        "",
        intro.strip(),
        "",
        "Close the door, leave the cold outside, and let the evening slow down. "
        f"Every detail of this snowy {theme} — the logs, the blankets, the falling snow and the "
        "flickering flames — is painted from scratch, with nothing reused from stock footage.",
        "",
        "━━━━━━━━━━━━━━━━━━━━━━━",
        "🔥 WHAT YOU'LL HEAR",
        "• Soft crackling fireplace — warm, low and never harsh",
        "• Very gentle ambient pads drifting slowly underneath",
        "• No talking, no sudden noises, no interruptions",
        "",
        "❄️ WHAT YOU'LL SEE",
        "• A one-of-a-kind cozy winter room: golden firelight against the cold blue snow outside",
        "• Gently falling snow through the windows",
        "• Live flickering flames and tiny rising embers",
        "• Slow, calm camera breathing — soft enough to fall asleep to",
        "",
        "🛏️ PERFECT FOR",
        "Deep sleep • Falling asleep faster • Reading • Studying • Meditation • Cozy winter evenings",
        "",
        f"⏱️ Length: {length} — seamless loop made for all-night listening",
        "🕕 A new cozy snowy video every evening at 6 PM (Morocco time)",
    ]
    if extra:
        parts += ["", extra.strip()]
    parts += [
        "",
        "💬 Which cozy spot should we paint next? Tell us in the comments.",
        "",
        " ".join(hashtags),
    ]
    return "\n".join(parts)


def run_channel(ch: dict, cfg: dict, args, test_mode: bool = False) -> dict:
    ch_id = int(ch["id"])
    name = ch.get("name", f"Channel {ch_id}")
    log(f"=== CHANNEL {ch_id} — {name} ===")
    state_path = ROOT / ch["state_file"]
    state = clip_lib.load_json(state_path, {"uploaded": []})
    run_index = len(state.get("uploaded", []))

    titles = ch.get("titles") or ["Cozy Snowy Ambience ❄️🔥 Fireplace & Falling Snow for Deep Sleep"]
    title_idx = (run_index + ch_id - 1) % len(titles)
    title = titles[title_idx][:95]

    img_seed = int(args.seed or (12345 + ch_id * 104729 + (run_index + 1) * 7919))
    loop_seed = int((img_seed * 31 + 7) % 1000003)
    key = f"gen-ch{ch_id}-{run_index + 1:04d}-{img_seed}"

    vcfg = cfg.get("video", {})
    fps = int(vcfg.get("fps", 24))
    loop_seconds = 10.0 if test_mode else float(vcfg.get("loop_seconds", 16))
    durations = ch.get("durations_seconds") or [int(cfg.get("duration_seconds", 10800))]
    planned = float(args.duration or durations[run_index % len(durations)])
    duration = loop_seconds if test_mode else planned

    description = build_description(ch, title, duration)
    clip = {"key": key, "title": title, "description": description,
            "tags": ch.get("default_tags", []), "title_idx": title_idx}

    work = ROOT / "work" / f"ch{ch_id}_{key}_{int(time.time())}"
    work.mkdir(parents=True, exist_ok=True)
    log(f"scene: {key} (title #{title_idx + 1}) — {title[:70]} | planned length {duration/60:.0f} min")

    try:
        # --- 1. paint the scene from scratch
        img, regions = scene_lib.generate_scene(ch_id, run_index, img_seed, work / "room.jpg")

        # --- 2. plain thumbnail (raw frame of the scene, no text / overlay)
        thumb = thumb_lib.make_plain_thumbnail(img, work / "thumbnail.jpg")
        log(f"thumbnail (plain frame): {Path(thumb).name}")

        # --- 3. seamless subtle-motion loop
        loop_path = work / "loop.mp4"
        scene_lib.render_loop(
            img, loop_path, regions=regions, seconds=loop_seconds, fps=fps, seed=loop_seed,
            crf=int(vcfg.get("crf", 18)),
            maxrate=str(vcfg.get("maxrate", "4000k")), bufsize=str(vcfg.get("bufsize", "8000k")),
        )
        log(f"loop built: {video_lib.probe(loop_path)['duration']:.2f}s (seamless), "
            f"{Path(loop_path).stat().st_size/1e6:.1f} MB")

        # --- 4. calm soundtrack (soft fire crackle + quiet pad), different every video
        variant = run_index % 11
        music_seed = 300 + run_index * 7 + ch_id * 101
        fire_seed = 900 + run_index * 13 + ch_id * 37
        ainfo = audio_lib.build_soundtrack(work, variant, music_seed, fire_seed, seconds=duration,
                                           fire_loop_seconds=min(180.0, duration))
        log(f"soundtrack: variant {ainfo['variant']} [{ainfo['name']}] seeds {music_seed}/{fire_seed}")

        # --- 5. final video (loop stream-copied, no re-encode)
        out = work / "final.mp4"
        finfo = video_lib.build_final(loop_path, ainfo["path"], out, duration=duration)
        log(f"final video: {finfo['duration']:.1f}s {finfo['size']/1e9:.2f} GB")

        # level check on a 20s window around the middle
        ss = max(0.0, duration / 2 - 10) if duration > 30 else 0.0
        lvl = audio_lib.measure_level(out, ss=ss, t=min(20.0, duration))
        log(f"audio level: mean {lvl.get('mean_db')} dB / max {lvl.get('max_db')} dB")

        entry = {
            "clip_key": key,
            "title": title,
            "title_idx": title_idx,
            "image_seed": img_seed,
            "loop_seed": loop_seed,
            "duration_seconds": duration,
            "variant": ainfo["variant"],
            "music_seed": music_seed,
            "fire_seed": fire_seed,
            "size_bytes": finfo["size"],
            "audio_mean_db": lvl.get("mean_db"),
            "audio_max_db": lvl.get("max_db"),
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
        }

        # --- 6. upload
        if test_mode or args.no_upload:
            log("upload skipped (test/no-upload mode)")
            entry["video_id"] = None
        else:
            token = yt_lib.write_token_from_env(ch)
            if not token:
                raise SystemExit(
                    f"YouTube token for channel {ch_id} missing: put JSON in {ch.get('token_file')} "
                    f"or set secret {ch.get('token_env', ['YOUTUBE_TOKEN_CH' + str(ch_id)])[0]}"
                )
            service = yt_lib.get_service(token)
            slot = ch.get("publish_time") or cfg.get("publish_time", "18:00")
            if args.now_public:
                publish_at = None
                privacy = "public"
            elif args.publish_at:
                publish_at = args.publish_at
                privacy = "private"
            else:
                publish_at = yt_lib.next_publish_at(
                    tz=cfg.get("publish_tz", "Africa/Casablanca"),
                    time_hhmm=slot,
                    min_lead_minutes=int(cfg.get("min_lead_minutes", 25)),
                )
                privacy = "private"
            log(f"uploading… channel slot {slot} | publishAt={publish_at or 'immediately (' + privacy + ')'}")
            video_id = yt_lib.upload_video(
                service, out, clip.get("title", ""), clip.get("description", ""),
                clip.get("tags", []), publish_at=publish_at,
                privacy=args.privacy or privacy, category_id=cfg.get("category_id", "10"),
            )
            yt_lib.set_thumbnail(service, video_id, thumb)
            entry["video_id"] = video_id
            entry["publish_at"] = publish_at
            entry["publish_time"] = slot
            entry["url"] = f"https://youtu.be/{video_id}"

        if not test_mode and entry.get("video_id"):
            state.setdefault("uploaded", []).append(entry)
            clip_lib.save_json(state_path, state)
            log(f"state saved: {state_path.relative_to(ROOT)} ({len(state['uploaded'])} uploaded)")

        result = {"ok": True, "channel": ch_id, "entry": entry,
                  "video": f"https://youtu.be/{entry['video_id']}" if entry.get("video_id") else None}
        log("RESULT " + json.dumps(result, ensure_ascii=False))
        return result
    finally:
        if not args.keep_work:
            shutil.rmtree(work, ignore_errors=True)
        else:
            log(f"work kept: {work}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Snowy Ambience daily pipeline")
    ap.add_argument("--channel", type=int, help="channel id from channels.json (1,2,3)")
    ap.add_argument("--all", action="store_true", help="run every channel sequentially")
    ap.add_argument("--test", action="store_true", help="short smoke test, never uploads")
    ap.add_argument("--no-upload", action="store_true", help="build full video but skip upload")
    ap.add_argument("--now-public", action="store_true", help="upload public immediately (no publishAt)")
    ap.add_argument("--publish-at", help="explicit ISO publishAt (scheduled private -> public)")
    ap.add_argument("--privacy", choices=["public", "private", "unlisted"])
    ap.add_argument("--seed", type=int, help="force the scene seed (default: derived from state)")
    ap.add_argument("--duration", type=float, help="duration seconds (default: channel rotation)")
    ap.add_argument("--keep-work", action="store_true", help="keep work/ files for inspection")
    args = ap.parse_args()

    cfg = load_config()
    channels = cfg.get("channels", [])
    if args.all:
        todo = channels
    elif args.channel:
        todo = [c for c in channels if int(c["id"]) == args.channel]
        if not todo:
            raise SystemExit(f"channel {args.channel} not found in channels.json")
    else:
        ap.error("give --channel N or --all")

    results, failed = [], 0
    for ch in todo:
        try:
            results.append(run_channel(ch, cfg, args, test_mode=args.test))
        except SystemExit as e:
            print(f"ERROR channel {ch['id']}: {e}", flush=True)
            failed += 1
        except Exception as e:
            print(f"ERROR channel {ch['id']}: {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()
            failed += 1
    if failed:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
