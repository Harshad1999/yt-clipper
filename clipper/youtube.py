"""YouTube connection (OAuth on localhost) and video upload."""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

# OAuth redirect goes to http://127.0.0.1 (loopback), which is allowed for Desktop clients.
os.environ.setdefault("OAUTHLIB_INSECURE_TRANSPORT", "1")
os.environ.setdefault("OAUTHLIB_RELAX_TOKEN_SCOPE", "1")

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
]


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

    def status(self) -> dict:
        ch = json.loads(self.channel_file.read_text()) if self.channel_file.exists() else None
        return {"configured": self.configured(), "connected": self.connected(), "channel": ch,
                "error": self.last_error}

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
        creds = Credentials.from_authorized_user_file(str(self.token_file), SCOPES)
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

    # ---------------- upload ----------------
    def upload(self, path: Path, title: str, description: str, tags: list[str], category: str,
               privacy: str, publish_at: float | None, on_progress=None) -> str:
        from googleapiclient.errors import HttpError
        from googleapiclient.http import MediaFileUpload

        status = {"privacyStatus": privacy, "selfDeclaredMadeForKids": False, "embeddable": True}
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
