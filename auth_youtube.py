#!/usr/bin/env python3
"""OAuth helper: authorize one YouTube channel and save tokens/channel_N.json.

Usage:
    python auth_youtube.py --channel 2 --port 8765
    python auth_youtube.py --channel 3 --port 8766

Open the printed URL in your browser, sign in with the Google account that
owns the channel, PICK THE RIGHT BRAND ACCOUNT / CHANNEL on the consent screen,
then accept. The redirect to http://localhost:<port>/ saves the token.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
]
ROOT = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", type=int, required=True, help="channel id (1,2,3)")
    ap.add_argument("--port", type=int, default=0, help="local callback port (default random)")
    ap.add_argument("--client-secrets", default=str(ROOT / "client_secrets.json"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out = Path(args.out) if args.out else ROOT / "tokens" / f"channel_{args.channel}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    flow = InstalledAppFlow.from_client_secrets_file(args.client_secrets, SCOPES)
    creds = flow.run_local_server(port=args.port, open_browser=False,
                                  authorization_prompt_message="Open this URL in your browser:\n{url}\n")
    out.write_text(creds.to_json(), encoding="utf-8")
    try:
        out.chmod(0o600)
    except OSError:
        pass
    print(f"OK token saved -> {out}")
    try:
        yt = build("youtube", "v3", credentials=creds, cache_discovery=False)
        resp = yt.channels().list(part="snippet,statistics", mine=True).execute()
        for ch in resp.get("items", []):
            info = {
                "channel_id": ch["id"],
                "title": ch["snippet"]["title"],
                "handle": ch["snippet"].get("customUrl"),
                "subscribers": ch["statistics"].get("subscriberCount"),
                "videos": ch["statistics"].get("videoCount"),
            }
            meta = out.with_suffix(".meta.json")
            meta.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"CHANNEL AUTHORIZED -> {info['title']} ({info['handle']}) id={info['channel_id']} "
                  f"subs={info['subscribers']} videos={info['videos']}")
        if not resp.get("items"):
            print("WARNING: no channel returned by channels.list(mine=True)")
    except Exception as e:
        print(f"WARNING: could not read channel info: {type(e).__name__}: {str(e)[:200]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
