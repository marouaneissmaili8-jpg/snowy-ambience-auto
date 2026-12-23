"""YouTube upload helpers (multi-channel tokens, scheduled publish, thumbnail)."""
from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload

SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]


def get_service(token_path: str | Path):
    token_path = Path(token_path)
    if not token_path.exists():
        raise RuntimeError(f"YouTube token missing: {token_path}")
    creds = Credentials.from_authorized_user_file(str(token_path))
    if not creds.valid:
        if creds.expired and creds.refresh_token:
            creds.refresh(Request())
            token_path.write_text(creds.to_json(), encoding="utf-8")
        else:
            raise RuntimeError(f"YouTube token invalid/revoked: {token_path} — re-run auth_youtube.py")
    return build("youtube", "v3", credentials=creds, cache_discovery=False)


def next_publish_at(now: datetime | None = None, tz: str = "Africa/Casablanca",
                    time_hhmm: str = "18:00", min_lead_minutes: int = 25) -> str:
    """Next occurrence of `time_hhmm` in `tz`, as ISO 8601 with offset (YouTube publishAt)."""
    tzinfo = ZoneInfo(tz)
    now = now or datetime.now(timezone.utc)
    loc = now.astimezone(tzinfo)
    h, m = map(int, time_hhmm.split(":"))
    target = loc.replace(hour=h, minute=m, second=0, microsecond=0)
    if target <= loc + timedelta(minutes=min_lead_minutes):
        target += timedelta(days=1)
    return target.isoformat()


def clean_tags(tags: list[str], title: str = "") -> list[str]:
    out = []
    for t in (tags or []):
        t = str(t).strip()
        if t and t not in out:
            out.append(t)
    if len(out) < 5 and title:
        for w in ["cozy ambience", "winter ambience", "fireplace sounds", "deep sleep", "snowfall"]:
            if w not in out:
                out.append(w)
    # YouTube limit: 500 chars total
    res, total = [], 0
    for t in out:
        if total + len(t) + 1 > 480:
            break
        res.append(t)
        total += len(t) + 1
    return res


def upload_percent(status) -> int:
    """Compatible avec toutes les versions de google-api-python-client."""
    pct = getattr(status, "progress_percent", None)
    if callable(pct):
        try:
            return int(pct())
        except Exception:
            pass
    prog = getattr(status, "progress", None)
    if callable(prog):
        try:
            return int(float(prog()) * 100)
        except Exception:
            pass
    total = getattr(status, "total_size", 0) or 0
    done = getattr(status, "resumable_progress", 0) or 0
    if total:
        return min(100, int(100 * done / total))
    return 0


def upload_video(service, video_path: str | Path, title: str, description: str,
                 tags: list[str], publish_at: str | None = None,
                 privacy: str = "public", category_id: str = "10") -> str:
    title = title.strip()[:95]
    body = {
        "snippet": {
            "title": title,
            "description": description,
            "tags": clean_tags(tags, title),
            "categoryId": category_id,
            "defaultLanguage": "en",
            "defaultAudioLanguage": "en",
        },
        "status": {"privacyStatus": privacy, "selfDeclaredMadeForKids": False},
    }
    if publish_at:
        body["status"]["privacyStatus"] = "private"
        body["status"]["publishAt"] = publish_at
    media = MediaFileUpload(str(video_path), chunksize=8 * 1024 * 1024,
                            resumable=True, mimetype="video/mp4")
    request = service.videos().insert(part="snippet,status", body=body, media_body=media)
    response = None
    retries = 0
    while response is None:
        try:
            status, response = request.next_chunk()
            if status:
                print(f"  [upload] {upload_percent(status)}%", flush=True)
            retries = 0
        except HttpError as e:
            if e.resp.status in (500, 502, 503, 504) and retries < 5:
                retries += 1
                wait = 5 * retries
                print(f"  [upload] transient HTTP {e.resp.status}, retry in {wait}s", flush=True)
                time.sleep(wait)
                continue
            raise
    vid = response["id"]
    print(f"  [upload] done -> https://youtu.be/{vid}", flush=True)
    return vid


def set_thumbnail(service, video_id: str, thumb_path: str | Path) -> bool:
    try:
        service.thumbnails().set(
            videoId=video_id,
            media_body=MediaFileUpload(str(thumb_path), mimetype="image/jpeg"),
        ).execute()
        print(f"  [upload] thumbnail set for {video_id}", flush=True)
        return True
    except Exception as e:
        print(f"  [upload] WARNING thumbnail failed ({type(e).__name__}): {str(e)[:200]}", flush=True)
        return False


def write_token_from_env(channel: dict) -> Path | None:
    """If YOUTUBE_TOKEN_CHx is set in env (GitHub secret), write it to tokens/."""
    token_file = Path(channel["token_file"])
    raw = None
    for env_name in channel.get("token_env", []):
        raw = raw or _pick_env(env_name)
    if token_file.exists() and not raw:
        return token_file
    if raw:
        token_file.parent.mkdir(parents=True, exist_ok=True)
        token_file.write_text(raw.strip(), encoding="utf-8")
        try:
            token_file.chmod(0o600)
        except OSError:
            pass
        return token_file
    return token_file if token_file.exists() else None


def _pick_env(name: str):
    import os
    v = os.environ.get(name)
    if not v:
        for alt in (name + "_JSON", name.lower(), name.lower() + "_json"):
            v = os.environ.get(alt)
            if v:
                break
    return v or None
