"""YouTube connection (OAuth on localhost) and video upload."""
from __future__ import annotations

import json
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path

# OAuth redirect goes to http://127.0.0.1 (loopback), which is allowed for Desktop clients.
os.environ.setdefault("OAUTHLIB_INSECURE_TRANSPORT", "1")
os.environ.setdefault("OAUTHLIB_RELAX_TOKEN_SCOPE", "1")

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
    # needed only to change publish times of already-uploaded videos (YouTube has no narrower scope)
    "https://www.googleapis.com/auth/youtube",
]
MANAGE_SCOPE = "https://www.googleapis.com/auth/youtube"


class NotConnected(Exception):
    pass


class QuotaError(Exception):
    """YouTube refused because of daily quota / upload limits. Retry later."""


class YouTube:
    def __init__(self, secrets_dir: Path, port: int):
        self.dir = secrets_dir
        self.dir.mkdir(exist_ok=True)
        os.chmod(self.dir, 0o700)
        self.client_file = self.dir / "client_secret.json"
        self.token_file = self.dir / "youtube_token.json"
        self.channel_file = self.dir / "youtube_channel.json"
        self.redirect = f"http://127.0.0.1:{port}/"
        self._flows: dict = {}
        self._lock = threading.Lock()
        self.last_error = ""

    # ---------------- setup ----------------
    def save_client(self, data: dict) -> None:
        cfg = data.get("installed") or data.get("web")
        if not cfg or not cfg.get("client_id") or not cfg.get("client_secret"):
            raise ValueError("That doesn't look like a Google OAuth client file (client_secret_….json).")
        if "web" in data:
            raise ValueError("This is a 'Web application' client. Create a 'Desktop app' OAuth client instead.")
        self.client_file.write_text(json.dumps(data))
        os.chmod(self.client_file, 0o600)

    def configured(self) -> bool:
        return self.client_file.exists()

    def connected(self) -> bool:
        return self.token_file.exists()

    def can_manage(self) -> bool:
        try:
            return MANAGE_SCOPE in (json.loads(self.token_file.read_text()).get("scopes") or [])
        except (OSError, ValueError):
            return False

    def status(self) -> dict:
        ch = json.loads(self.channel_file.read_text()) if self.channel_file.exists() else None
        return {"configured": self.configured(), "connected": self.connected(), "channel": ch,
                "error": self.last_error, "can_manage": self.can_manage()}

    # ---------------- OAuth ----------------
    def auth_url(self) -> str:
        from google_auth_oauthlib.flow import Flow

        if not self.configured():
            raise ValueError("Add your Google client file first.")
        flow = Flow.from_client_secrets_file(str(self.client_file), scopes=SCOPES, redirect_uri=self.redirect,
                                             autogenerate_code_verifier=True)
        url, state = flow.authorization_url(access_type="offline", prompt="consent", include_granted_scopes="true")
        with self._lock:
            self._flows = {state: flow}  # only the latest attempt is valid
        return url

    def finish(self, state: str, code: str) -> None:
        with self._lock:
            flow = self._flows.pop(state, None)
        if not flow:
            raise ValueError("This sign-in link expired. Click Connect YouTube again.")
        flow.fetch_token(code=code)
        self._save_creds(flow.credentials)
        self.last_error = ""
        self.refresh_channel()

    def disconnect(self) -> None:
        for f in (self.token_file, self.channel_file):
            f.unlink(missing_ok=True)

    def _save_creds(self, creds) -> None:
        self.token_file.write_text(creds.to_json())
        os.chmod(self.token_file, 0o600)

    def _creds(self):
        from google.auth.exceptions import RefreshError
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials

        if not self.token_file.exists():
            raise NotConnected("YouTube isn't connected.")
        granted = json.loads(self.token_file.read_text()).get("scopes") or SCOPES
        creds = Credentials.from_authorized_user_file(str(self.token_file), granted)
        if not creds.valid:
            try:
                creds.refresh(Request())
            except RefreshError as e:
                # Typical in Google "testing" mode: refresh tokens expire after ~7 days.
                self.disconnect()
                self.last_error = "YouTube sign-in expired. Click Connect YouTube again."
                raise NotConnected(self.last_error) from e
            self._save_creds(creds)
        return creds

    def _service(self):
        from googleapiclient.discovery import build

        return build("youtube", "v3", credentials=self._creds(), cache_discovery=False)

    def refresh_channel(self) -> None:
        res = self._service().channels().list(part="snippet", mine=True).execute()
        items = res.get("items") or []
        if not items:
            self.channel_file.write_text(json.dumps({"title": "(no channel on this Google account)", "id": None}))
            return
        sn = items[0]["snippet"]
        self.channel_file.write_text(json.dumps({
            "id": items[0]["id"], "title": sn.get("title"),
            "thumb": ((sn.get("thumbnails") or {}).get("default") or {}).get("url"),
        }))

    def statuses(self, video_ids: list[str]) -> dict:
        """{video_id: {'privacy', 'publish_at' (epoch|None), 'published' (epoch|None), 'views'}}; missing = deleted."""
        out = {}
        svc = self._service()
        for k in range(0, len(video_ids), 50):
            res = svc.videos().list(part="status,snippet,statistics", id=",".join(video_ids[k:k + 50])).execute()
            for v in res.get("items", []):
                st, sn = v.get("status", {}), v.get("snippet", {})

                def ts(x):
                    return datetime.fromisoformat(x.replace("Z", "+00:00")).timestamp() if x else None

                out[v["id"]] = {"privacy": st.get("privacyStatus"), "publish_at": ts(st.get("publishAt")),
                                "published": ts(sn.get("publishedAt")),
                                "views": int(v.get("statistics", {}).get("viewCount", 0) or 0)}
        return out

    def set_publish_at(self, video_id: str, publish_at: float) -> None:
        """Move a scheduled (still private) video to a new publish time, keeping its other status fields."""
        if not self.can_manage():
            raise NotConnected("Reconnect YouTube to allow rescheduling (Disconnect, then Connect YouTube).")
        svc = self._service()
        res = svc.videos().list(part="status", id=video_id).execute()
        if not res.get("items"):
            raise RuntimeError("Video not found on YouTube (deleted?).")
        st = res["items"][0]["status"]
        if st.get("privacyStatus") != "private" or not st.get("publishAt"):
            raise RuntimeError("Already public (or not scheduled), so it can't be moved.")
        keep = {k: st[k] for k in ("privacyStatus", "license", "embeddable", "publicStatsViewable",
                                     "selfDeclaredMadeForKids", "containsSyntheticMedia") if k in st}
        keep["publishAt"] = datetime.fromtimestamp(publish_at, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
        svc.videos().update(part="status", body={"id": video_id, "status": keep}).execute()

    # ---------------- upload ----------------
    def upload(self, path: Path, title: str, description: str, tags: list[str], category: str,
               privacy: str, publish_at: float | None, on_progress=None, synthetic: bool = False) -> str:
        from googleapiclient.errors import HttpError
        from googleapiclient.http import MediaFileUpload

        status = {"privacyStatus": privacy, "selfDeclaredMadeForKids": False, "embeddable": True}
        if synthetic:
            status["containsSyntheticMedia"] = True  # YouTube's "altered or synthetic content" disclosure
        if publish_at:
            status["privacyStatus"] = "private"  # required by YouTube for scheduled videos
            status["publishAt"] = datetime.fromtimestamp(publish_at, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
        body = {
            "snippet": {"title": title[:100], "description": description[:4900], "tags": tags[:15],
                        "categoryId": category},
            "status": status,
        }
        media = MediaFileUpload(str(path), mimetype="video/mp4", chunksize=4 * 1024 * 1024, resumable=True)
        req = self._service().videos().insert(part="snippet,status", body=body, media_body=media)
        try:
            resp = None
            while resp is None:
                st, resp = req.next_chunk(num_retries=3)
                if st and on_progress:
                    on_progress(st.progress())
        except HttpError as e:
            reason = ""
            try:
                reason = json.loads(e.content)["error"]["errors"][0]["reason"]
            except Exception:  # noqa: BLE001
                pass
            if reason in ("quotaExceeded", "uploadLimitExceeded", "rateLimitExceeded", "dailyLimitExceeded"):
                raise QuotaError(f"YouTube limit reached ({reason}).") from e
            raise RuntimeError(f"YouTube error {e.status_code}: {reason or e.reason}") from e
        return resp["id"]


# ---------------- search ----------------
_DUR_RE = re.compile(r"P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?")


def _iso_dur(s: str) -> int:
    m = _DUR_RE.fullmatch(s or "")
    if not m:
        return 0
    d, h, mi, se = (int(x or 0) for x in m.groups())
    return d * 86400 + h * 3600 + mi * 60 + se


_COMPILATION = re.compile(r"\b(moments?|compilation|highlights?|best of|funniest|clips?|reacts?|reaction|"
                          r"top \d+|fails?)\b", re.I)


def _looks_reupload(title: str, channel: str) -> bool:
    """Compilations of someone else's content are the classic 'CC but not theirs to license' case."""
    if not _COMPILATION.search(title):
        return False
    words = set(re.findall(r"[a-z0-9]{3,}", channel.lower()))
    leading = re.findall(r"[A-Za-z0-9]{3,}", title)[:3]  # 'xQc HILARIOUS GTA...' -> creator named first
    return not any(w.lower() in words for w in leading)


def search(yt: "YouTube", q: str, cc_only: bool = True, length: str = "long", lang: str = "",
           days: int = 0, order: str = "relevance", page: str = "") -> dict:
    """Search YouTube and return verified details. Creative Commons is checked per video, not trusted
    from the search filter alone."""
    from datetime import timedelta

    from googleapiclient.errors import HttpError

    svc = yt._service()
    params = {"part": "snippet", "type": "video", "q": q[:200], "maxResults": 25, "order": order,
              "safeSearch": "none"}
    if cc_only:
        params["videoLicense"] = "creativeCommon"
    if length in ("long", "medium", "short"):
        params["videoDuration"] = length
    if lang:
        params["relevanceLanguage"] = lang
    if days:
        after = datetime.now(timezone.utc) - timedelta(days=days)
        params["publishedAfter"] = after.strftime("%Y-%m-%dT%H:%M:%SZ")
    if page:
        params["pageToken"] = page
    try:
        res = svc.search().list(**params).execute()
        ids = [it["id"]["videoId"] for it in res.get("items", []) if it.get("id", {}).get("videoId")]
        details = svc.videos().list(part="snippet,status,contentDetails,statistics", id=",".join(ids),
                                    maxResults=50).execute() if ids else {"items": []}
    except HttpError as e:
        reason = ""
        try:
            reason = json.loads(e.content)["error"]["errors"][0]["reason"]
        except Exception:  # noqa: BLE001
            pass
        if reason in ("quotaExceeded", "dailyLimitExceeded"):
            raise QuotaError("Daily YouTube search limit reached. It resets at midnight Pacific time.") from e
        raise RuntimeError(f"YouTube search failed ({reason or e.status_code}).") from e
    by_id = {v["id"]: v for v in details.get("items", [])}
    out = []
    for vid in ids:
        v = by_id.get(vid)
        if not v:
            continue
        sn, st = v["snippet"], v.get("status", {})
        if sn.get("liveBroadcastContent") in ("live", "upcoming"):
            continue
        lic = st.get("license")
        if cc_only and lic != "creativeCommon":
            continue
        thumbs = sn.get("thumbnails") or {}
        title = sn.get("title") or ""
        out.append({
            "reupload": _looks_reupload(title, sn.get("channelTitle") or ""),
            "id": vid, "url": f"https://www.youtube.com/watch?v={vid}", "title": sn.get("title"),
            "channel": sn.get("channelTitle"), "published": sn.get("publishedAt"),
            "thumb": (thumbs.get("medium") or thumbs.get("high") or thumbs.get("default") or {}).get("url"),
            "duration": _iso_dur(v.get("contentDetails", {}).get("duration", "")),
            "views": int(v.get("statistics", {}).get("viewCount", 0) or 0),
            "license": lic, "lang": sn.get("defaultAudioLanguage") or sn.get("defaultLanguage") or "",
        })
    return {"items": out, "next": res.get("nextPageToken", "")}
