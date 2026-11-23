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
from .jobs import JobQueue, build_args, build_story_args
from .uploads import UploadQueue
from .youtube import YouTube

PAGE_FILE = Path(__file__).with_name("dashboard.html")
_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


def _clips(work: Path, uploads: dict) -> list[dict]:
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
            "upload": uploads.get(str(rel)),
        })
    out.sort(key=lambda c: (-c["mtime"] // 60, -(c["score"] or 0)))
    return out


def _size(p: Path) -> int:
    if p.is_symlink():
        return 0
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file() and not f.is_symlink())


def _streams(work: Path, by_clip: dict | None = None) -> list[dict]:
    by_clip = by_clip or {}
    out = []
    for d in sorted(work.iterdir(), key=lambda x: -x.stat().st_mtime):
        if not d.is_dir():
            continue
        info = {}
        if (d / "info.json").exists():
            try:
                info = json.loads((d / "info.json").read_text())
            except json.JSONDecodeError:
                pass
        big = sum(_size(f) for f in [d / "audio.wav", *d.glob("source.*")])
        clips = d / "clips"
        out.append({
            "folder": d.name, "title": info.get("title") or d.name, "url": info.get("url"),
            "total": _size(d), "video": big, "clips_size": _size(clips) if clips.exists() else 0,
            "clips": len(list(clips.glob("**/*.mp4"))) if clips.exists() else 0,
            "kept": len(list((clips / "kept").glob("*.mp4"))) if (clips / "kept").exists() else 0,
            "has_video": big > 0 or any(d.glob("source.*")),
            "to_review": len([p for p in clips.glob("*.mp4")]) if clips.exists() else 0,
            "delete_at": max((v["delete_at"] for k, v in by_clip.items()
                              if k.startswith(d.name + "/") and v.get("delete_at")), default=None),
            "waiting_upload": sum(1 for k, v in by_clip.items()
                                  if k.startswith(d.name + "/") and v["status"] in ("waiting", "uploading", "failed")),
        })
    return out


def serve(root: Path, work: Path, presets_file: Path, port: int = 8765, open_browser: bool = True) -> None:
    work = work.resolve()
    work.mkdir(exist_ok=True)
    queue = JobQueue(root, work / "jobs.json")
    from .live import LiveManager
    live = LiveManager(work, queue, lambda: presets(), lambda: settings(), build_args)
    yt = YouTube(root / "secrets", port)
    uploads = UploadQueue(work, yt)

    settings_file = root / "settings.json"

    def settings() -> dict:
        return tools.load_json(settings_file) if settings_file.exists() else {"cookies_browser": ""}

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
            q = parse_qs(u.query)
            if path == "/" and ("code" in q or "error" in q):
                return self._oauth_callback(q)
            if path == "/":
                return self._send(200, PAGE_FILE.read_bytes(), "text/html; charset=utf-8")
            if path == "/oauth/start":
                try:
                    return self._redirect(yt.auth_url())
                except Exception as e:  # noqa: BLE001
                    yt.last_error = str(e)
                    return self._redirect("/#youtube")
            if path == "/api/youtube":
                return self._send(200, {**yt.status(), **uploads.state()})
            if path == "/api/search":
                from .youtube import NotConnected, QuotaError, search
                qs = {k: v[0] for k, v in q.items()}
                text = (qs.get("q") or "").strip()
                if not text:
                    return self._send(400, {"error": "Type a topic to search for."})
                if not yt.connected():
                    return self._send(400, {"error": "Connect YouTube first (YouTube section below)."})
                try:
                    days = int(qs.get("days") or 0)
                except ValueError:
                    days = 0
                order = qs.get("order") if qs.get("order") in ("relevance", "viewCount", "date") else "relevance"
                length = qs.get("len") if qs.get("len") in ("long", "medium", "any") else "long"
                lang = qs.get("lang") if qs.get("lang") in ("hi", "en", "mr") else ""
                try:
                    res = search(yt, text, qs.get("cc", "1") == "1", length, lang, days, order, qs.get("page", ""))
                except (NotConnected, QuotaError, RuntimeError) as e:
                    return self._send(400, {"error": str(e)})
                done = {p.name.split("_")[0].removeprefix("Youtube-") for p in work.iterdir() if p.is_dir()}
                for it in res["items"]:
                    it["clipped"] = it["id"] in done
                return self._send(200, res)
            if path == "/api/streams":
                return self._send(200, _streams(work, uploads.by_clip()))
            if path == "/api/clips":
                return self._send(200, _clips(work, uploads.by_clip()))
            if path == "/api/jobs":
                return self._send(200, queue.list())
            if path == "/api/live":
                return self._send(200, live.list())
            if path == "/api/presets":
                return self._send(200, presets())
            if path == "/api/settings":
                return self._send(200, settings())
            if path.startswith("/media/"):
                f = self._safe(path[len("/media/"):])
                if f:
                    return self._stream(f, download="dl" in parse_qs(u.query))
            self._send(404, {"error": "not found"})

        def _redirect(self, url: str):
            self.send_response(302)
            self.send_header("Location", url)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _oauth_callback(self, q: dict):
            if "error" in q:
                yt.last_error = f"Google sign-in was cancelled ({q['error'][0]})."
            else:
                try:
                    yt.finish(q.get("state", [""])[0], q["code"][0])
                except Exception as e:  # noqa: BLE001
                    yt.last_error = f"Couldn't connect: {str(e)[:200]}"
            return self._redirect("/#youtube")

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
                    args = build_args(data, presets(), settings())
                except ValueError as e:
                    return self._send(400, {"error": str(e)})
                return self._send(200, queue.add(data, args))

            if path == "/api/story":
                try:
                    args = build_story_args(data)
                except ValueError as e:
                    return self._send(400, {"error": str(e)})
                job = queue.add({"source": data.get("topic", "")}, args)
                with queue.lock:
                    job["label"] = f"🎨 Story: {data.get('topic', '')[:70]}"
                return self._send(200, job)
            if path == "/api/live":
                try:
                    return self._send(200, live.start(data))
                except ValueError as e:
                    return self._send(400, {"error": str(e)})
            m = re.fullmatch(r"/api/live/([0-9a-f]{8})/(stop|remove)", path)
            if m:
                (live.stop if m.group(2) == "stop" else live.remove)(m.group(1))
                return self._send(200, {"ok": True})

            m = re.fullmatch(r"/api/jobs/([0-9a-f]{8})/(cancel|remove|retry)", path)
            if m:
                if m.group(2) == "retry":
                    job = queue.retry(m.group(1), settings().get("cookies_browser"))
                    if not job:
                        return self._send(400, {"error": "Only failed or cancelled jobs can be retried."})
                    return self._send(200, job)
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
                old_rel, new_rel = str(f.relative_to(work)), str((dest / f.name).relative_to(work))
                uploads.clip_moved(old_rel, new_rel)
                queued = False
                if to == "kept" and uploads.settings["auto_queue"]:
                    try:
                        uploads.add(new_rel)
                        queued = True
                    except ValueError:
                        pass
                return self._send(200, {"ok": True, "queued": queued})

            m = re.fullmatch(r"/api/streams/([A-Za-z0-9_-]+)/(free|delete)", path)
            if m:
                d = (work / m.group(1)).resolve()
                if not d.is_dir() or d.parent != work:
                    return self._send(404, {"error": "Not found."})
                if queue.busy():
                    return self._send(409, {"error": "A clip job is running. Try again when it finishes."})
                from .cli import free_space
                if m.group(2) == "free":
                    freed = free_space(d)
                    return self._send(200, {"ok": True, "freed": freed})
                pending = [it for it in uploads.state()["items"]
                           if it["clip"].startswith(d.name + "/") and it["status"] in ("waiting", "uploading")]
                if pending:
                    return self._send(409, {"error": f"{len(pending)} clip(s) from this stream are still waiting to "
                                                     "upload. Remove them from the YouTube queue first."})
                freed = _size(d)
                shutil.rmtree(d)
                return self._send(200, {"ok": True, "freed": freed})

            if path == "/api/youtube/client":
                try:
                    yt.save_client(data)
                except ValueError as e:
                    return self._send(400, {"error": str(e)})
                return self._send(200, yt.status())
            if path == "/api/youtube/reschedule":
                from .youtube import NotConnected
                try:
                    return self._send(200, uploads.reschedule())
                except NotConnected as e:
                    return self._send(400, {"error": str(e)})
            if path == "/api/youtube/prioritize":
                ids = [str(x) for x in (data.get("ids") or [])][:500]
                return self._send(200, {"moved": uploads.prioritize(ids)})
            if path == "/api/youtube/sync":
                try:
                    return self._send(200, {"changed": uploads.sync()})
                except Exception as e:  # noqa: BLE001
                    return self._send(400, {"error": str(e)[:200]})
            if path == "/api/youtube/resume":
                uploads.resume()
                return self._send(200, {"ok": True})
            if path == "/api/youtube/disconnect":
                yt.disconnect()
                return self._send(200, yt.status())
            if path == "/api/youtube/settings":
                try:
                    return self._send(200, uploads.update_settings(data))
                except ValueError as e:
                    return self._send(400, {"error": str(e)})
            if path == "/api/youtube/queue":
                f = self._safe(data.get("clip", ""))
                if not f or f.suffix != ".mp4":
                    return self._send(400, {"error": "Clip not found."})
                try:
                    return self._send(200, uploads.add(str(f.relative_to(work))))
                except ValueError as e:
                    return self._send(400, {"error": str(e)})
            m = re.fullmatch(r"/api/youtube/item/([0-9a-f]{8})", path)
            if m:
                try:
                    uploads.edit(m.group(1), data)
                except ValueError as e:
                    return self._send(400, {"error": str(e)})
                return self._send(200, {"ok": True})

            if path == "/api/settings":
                b = data.get("cookies_browser") or ""
                if b not in ("", "chrome", "safari", "firefox", "brave", "edge", "arc"):
                    return self._send(400, {"error": "Unknown browser."})
                s2 = {**settings(), "cookies_browser": b}
                tools.save_json(settings_file, s2)
                return self._send(200, s2)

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

    import threading
    import time as _time

    def _janitor():
        n = 0
        while True:
            _time.sleep(60)
            n += 1
            if n % 10 == 1:  # every ~10 minutes: match YouTube's real status
                try:
                    uploads.sync()
                except Exception as e:  # noqa: BLE001
                    print(f"YouTube sync error: {e}")
            try:
                gone = uploads.janitor(queue.busy)
                if gone:
                    print(f"Auto-deleted (uploaded to YouTube): {', '.join(gone)}")
            except Exception as e:  # noqa: BLE001
                print(f"auto-delete error: {e}")

    threading.Thread(target=_janitor, daemon=True).start()

    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}/"
    print(f"Clipper dashboard: {url}  (keep this window open; Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.")
