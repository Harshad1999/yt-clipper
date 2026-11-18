"""Local dashboard: start clip jobs, watch progress, review clips, manage facecam presets."""
from __future__ import annotations

import json
import mimetypes
import re
import shutil
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

from . import tools
from .jobs import JobQueue, build_args

PAGE_FILE = Path(__file__).with_name("dashboard.html")
_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


def _clips(work: Path) -> list[dict]:
    out = []
    for mp4 in work.glob("*/clips/**/*.mp4"):
        rel = mp4.relative_to(work)
        status = mp4.parent.name if mp4.parent.name in ("kept", "rejected") else "new"
        meta_path = mp4.with_suffix(".json")
        try:
            meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        except json.JSONDecodeError:
            meta = {}
        out.append({
            "path": str(rel),
            "status": status,
            "folder": rel.parts[0],
            "source": meta.get("title") or rel.parts[0],
            "at": meta.get("at", ""),
            "score": meta.get("score", 0),
            "caption": meta.get("caption", ""),
            "mtime": mp4.stat().st_mtime,
        })
    out.sort(key=lambda c: (-c["mtime"] // 60, -(c["score"] or 0)))
    return out


def serve(root: Path, work: Path, presets_file: Path, port: int = 8765, open_browser: bool = True) -> None:
    work = work.resolve()
    work.mkdir(exist_ok=True)
    queue = JobQueue(root, work / "jobs.json")

    def presets() -> dict:
        return tools.load_json(presets_file) if presets_file.exists() else {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code: int, body, ctype: str = "application/json"):
            if not isinstance(body, bytes):
                body = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length", 0) or 0)
            try:
                return json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                return {}

        def _safe(self, rel: str) -> Path | None:
            p = (work / unquote(rel)).resolve()
            return p if p.is_relative_to(work) and p.is_file() else None

        def _same_origin(self) -> bool:
            # block other websites from poking the local API
            origin = self.headers.get("Origin")
            return origin is None or origin in (f"http://127.0.0.1:{port}", f"http://localhost:{port}")

        # ---------------- GET ----------------
        def do_GET(self):
            u = urlparse(self.path)
            path = u.path
            if path == "/":
                return self._send(200, PAGE_FILE.read_bytes(), "text/html; charset=utf-8")
            if path == "/api/clips":
                return self._send(200, _clips(work))
            if path == "/api/jobs":
                return self._send(200, queue.list())
            if path == "/api/presets":
                return self._send(200, presets())
            if path.startswith("/media/"):
                f = self._safe(path[len("/media/"):])
                if f:
                    return self._stream(f, download="dl" in parse_qs(u.query))
            self._send(404, {"error": "not found"})

        def _stream(self, f: Path, download: bool = False):
            size = f.stat().st_size
            start, end = 0, size - 1
            rng = self.headers.get("Range", "")
            if rng.startswith("bytes="):
                a, _, b = rng[6:].split(",")[0].partition("-")
                try:
                    if a:
                        start, end = int(a), (int(b) if b else end)
                    elif b:
                        start = max(0, size - int(b))
                except ValueError:
                    start, end = 0, size - 1
                end = min(end, size - 1)
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:
                self.send_response(200)
            self.send_header("Content-Type", mimetypes.guess_type(f.name)[0] or "application/octet-stream")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(max(0, end - start + 1)))
            if download:
                self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{quote(f.name)}")
            self.end_headers()
            try:
                with f.open("rb") as fh:
                    fh.seek(start)
                    left = end - start + 1
                    while left > 0:
                        chunk = fh.read(min(1 << 20, left))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        left -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass

        # ---------------- POST ----------------
        def do_POST(self):
            if not self._same_origin():
                return self._send(403, {"error": "forbidden"})
            path = urlparse(self.path).path
            data = self._body()

            if path == "/api/jobs":
                try:
                    args = build_args(data, presets())
                except ValueError as e:
                    return self._send(400, {"error": str(e)})
                return self._send(200, queue.add(data, args))

            m = re.fullmatch(r"/api/jobs/([0-9a-f]{8})/(cancel|remove)", path)
            if m:
                if m.group(2) == "cancel":
                    queue.cancel(m.group(1))
                else:
                    queue.remove(m.group(1))
                return self._send(200, {"ok": True})

            if path == "/api/move":
                f = self._safe(data.get("path", ""))
                to = data.get("to")
                if not f or f.suffix != ".mp4" or to not in ("kept", "rejected", "new"):
                    return self._send(400, {"error": "bad request"})
                clips_dir = f.parent.parent if f.parent.name in ("kept", "rejected") else f.parent
                dest = clips_dir if to == "new" else clips_dir / to
                dest.mkdir(exist_ok=True)
                for sib in (f, f.with_suffix(".json")):
                    if sib.exists():
                        shutil.move(str(sib), str(dest / sib.name))
                return self._send(200, {"ok": True})

            if path == "/api/presets":
                name = (data.get("name") or "").strip()
                if not _NAME_RE.match(name):
                    return self._send(400, {"error": "Preset name: letters, numbers, - or _ only."})
                p = presets()
                if data.get("delete"):
                    p.pop(name, None)
                else:
                    try:
                        cam = [float(v) for v in data.get("cam", [])]
                    except (TypeError, ValueError):
                        cam = []
                    if len(cam) != 4 or not all(0 <= v <= 1 for v in cam) or cam[2] <= 0 or cam[3] <= 0:
                        return self._send(400, {"error": "Facecam box must be 4 numbers between 0 and 1."})
                    p[name] = {"cam": cam}
                tools.save_json(presets_file, p)
                return self._send(200, p)

            self._send(404, {"error": "not found"})

        def do_OPTIONS(self):
            self._send(403, {"error": "forbidden"})

    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}/"
    print(f"Clipper dashboard: {url}  (keep this window open; Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.")
