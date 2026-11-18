"""Live mode: record a live stream in batches and turn each batch into clips while it's still live.

Each watcher loops: resolve the live HLS URL (it expires, so every batch) -> record N minutes with
ffmpeg (stream copy, light on CPU) -> queue a normal clip job for that batch -> start the next batch
straight away. Recording runs in parallel with clip jobs, which run one at a time as usual.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import time
import uuid
from pathlib import Path

from . import tools


def _resolve(url: str, browser: str | None) -> dict:
    """Return {'live', 'inputs': [(hls_url, headers), ...], 'title', 'uploader', 'id'}.

    YouTube serves live video and audio as separate HLS playlists; Twitch serves one muxed playlist.
    """
    import yt_dlp

    opts = {"quiet": True, "no_warnings": True, "skip_download": True, "ignore_no_formats_error": True,
            "format": "bv*[height<=1080]+ba/b[height<=1080]/b"}
    if browser:
        opts["cookiesfrombrowser"] = (browser,)
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)
    parts = info.get("requested_formats") or ([info] if info.get("url") else [])
    inputs = [(f["url"], f.get("http_headers") or info.get("http_headers") or {}) for f in parts if f.get("url")]
    return {
        "live": bool(info.get("is_live")) and bool(inputs), "inputs": inputs, "title": info.get("title"),
        "uploader": info.get("uploader") or info.get("channel"), "id": info.get("id"),
    }


class LiveManager:
    def __init__(self, work: Path, jobs, presets, settings, build_args):
        self.work = work
        self.store = work / "live.json"
        self.jobs, self.presets, self.settings, self.build_args = jobs, presets, settings, build_args
        self.lock = threading.Lock()
        self.watches: list[dict] = json.loads(self.store.read_text()) if self.store.exists() else []
        self.procs: dict[str, subprocess.Popen] = {}
        for w in self.watches:
            if w["status"] in ("starting", "recording"):
                w["status"], w["detail"] = "stopped", "Stopped (dashboard was closed)"
        self._save()

    def _save(self) -> None:
        tmp = self.store.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.watches[-30:], ensure_ascii=False, indent=1))
        tmp.replace(self.store)

    def list(self) -> list[dict]:
        with self.lock:
            return list(reversed(self.watches))

    def start(self, opts: dict) -> dict:
        url = (opts.get("source") or "").strip()
        if not url.startswith(("http://", "https://")):
            raise ValueError("Paste the live stream link (YouTube or Twitch).")
        try:
            chunk_min = max(5, min(60, int(opts.get("chunk_min") or 20)))
            max_hours = max(0.5, min(12.0, float(opts.get("max_hours") or 4)))
        except ValueError:
            raise ValueError("Batch minutes and stop-after hours must be numbers.") from None
        # validate the clip options once up front (same rules as a normal job)
        self.build_args({**opts, "source": url}, self.presets(), self.settings())
        w = {
            "id": uuid.uuid4().hex[:8], "url": url, "label": url, "status": "starting", "detail": "Checking stream…",
            "chunk_min": chunk_min, "max_hours": max_hours, "batches": 0, "started": time.time(),
            "chunk_started": None, "opts": {k: v for k, v in opts.items() if k not in ("source",)},
        }
        with self.lock:
            if any(x["url"] == url and x["status"] in ("starting", "recording") for x in self.watches):
                raise ValueError("Already recording this stream.")
            self.watches.append(w)
            self._save()
        threading.Thread(target=self._run, args=(w,), daemon=True).start()
        return w

    def stop(self, wid: str) -> None:
        with self.lock:
            w = next((x for x in self.watches if x["id"] == wid), None)
            if not w:
                return
            w["stop"] = True
            proc = self.procs.get(wid)
        if proc and proc.poll() is None:
            # 'q' makes ffmpeg finish the file cleanly, so the partial batch still gets clipped
            try:
                proc.stdin.write(b"q")
                proc.stdin.flush()
            except Exception:  # noqa: BLE001
                os.killpg(proc.pid, signal.SIGTERM)

    def remove(self, wid: str) -> None:
        with self.lock:
            self.watches = [x for x in self.watches if not (x["id"] == wid and x["status"] not in ("starting", "recording"))]
            self._save()

    # ------------------------------------------------------------------
    def _set(self, w: dict, **kw) -> None:
        with self.lock:
            w.update(kw)
            self._save()

    def _run(self, w: dict) -> None:
        folder = self.work / f"live_{w['id']}"
        folder.mkdir(exist_ok=True)
        deadline = w["started"] + w["max_hours"] * 3600
        misses = 0
        while not w.get("stop") and time.time() < deadline:
            try:
                info = _resolve(w["url"], self.settings().get("cookies_browser") or None)
            except Exception as e:  # noqa: BLE001
                from .download import friendly
                misses += 1
                if misses >= 3:
                    self._set(w, status="error", detail=friendly(e))
                    return
                self._set(w, detail=f"Couldn't reach the stream, retrying… ({friendly(e)[:120]})")
                time.sleep(30)
                continue
            if not info["live"]:
                self._set(w, status="ended", detail="The stream isn't live (or has ended)." if not w["batches"]
                          else f"Stream ended after {w['batches']} batch(es).")
                return
            misses = 0
            n = w["batches"] + 1
            label = f"🔴 {info['title'] or w['url']}"
            self._set(w, status="recording", label=label, chunk_started=time.time(),
                      detail=f"Recording batch {n} ({w['chunk_min']} min)")
            out = folder / f"batch_{n:03d}.mp4"
            secs = min(w["chunk_min"] * 60, max(60, int(deadline - time.time())))
            cmd = [tools.ffmpeg(), "-y", "-loglevel", "error"]
            for hls, hdrs in info["inputs"]:
                headers = "".join(f"{k}: {v}\r\n" for k, v in hdrs.items())
                if headers:
                    cmd += ["-headers", headers]
                cmd += ["-i", hls]
            maps = ["-map", "0:v:0", "-map", "1:a:0"] if len(info["inputs"]) > 1 else ["-map", "0:v:0", "-map", "0:a:0?"]
            cmd += [*maps, "-t", str(secs), "-c", "copy", "-f", "mp4", str(out)]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.PIPE, start_new_session=True)
            with self.lock:
                self.procs[w["id"]] = proc
            _, err = proc.communicate()
            with self.lock:
                self.procs.pop(w["id"], None)
            if not out.exists() or out.stat().st_size < 200_000:
                out.unlink(missing_ok=True)
                if w.get("stop"):
                    break
                self._set(w, detail=f"Batch {n} failed to record ({(err or b'').decode()[-120:].strip()}), retrying…")
                time.sleep(15)
                continue
            # hand the batch to the normal clip pipeline
            opts = {**w["opts"], "source": str(out), "delete_source": True, "start": "", "end": "",
                    "live_title": info["title"], "live_uploader": info["uploader"], "live_url": w["url"]}
            try:
                args = self.build_args(opts, self.presets(), self.settings())
                job = self.jobs.add(opts, args)
                with self.jobs.lock:
                    job["label"] = f"{label} · batch {n}"
            except Exception as e:  # noqa: BLE001
                self._set(w, detail=f"Couldn't queue batch {n}: {e}")
            self._set(w, batches=n)
        self._set(w, status="stopped" if w.get("stop") else "ended",
                  detail=f"Stopped after {w['batches']} batch(es)." if w.get("stop")
                  else f"Reached the {w['max_hours']} h limit after {w['batches']} batch(es).")
