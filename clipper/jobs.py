"""Background job queue: runs `clipper run ...` jobs one at a time and tracks progress."""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

MODELS = {
    "best": "mlx-community/whisper-large-v3-turbo",
    "fast": "mlx-community/whisper-small-mlx",
}
STAGES = {1: "Downloading", 2: "Extracting audio", 3: "Transcribing", 4: "Finding moments", 5: "Rendering"}
_STAGE_RE = re.compile(r"^\[(\d)/5\]")
_RENDER_RE = re.compile(r"^\s+(\d+)/(\d+)\s+\d")
_DL_RE = re.compile(r"\[download\]\s+([\d.]+)%")
_TIME_RE = re.compile(r"^\d{1,2}(:\d{1,2}){0,2}$")


def build_args(opts: dict, presets: dict, settings: dict | None = None) -> list[str]:
    """Validate dashboard form input and turn it into CLI args. Raises ValueError."""
    src = (opts.get("source") or "").strip()
    if not src:
        raise ValueError("Paste a video link.")
    if not (src.startswith(("http://", "https://")) or Path(src).expanduser().is_file()):
        raise ValueError("That isn't a link (http…) or a file on this Mac.")
    args = ["run", src]
    for key in ("start", "end"):
        v = (opts.get(key) or "").strip()
        if v:
            if not _TIME_RE.match(v):
                raise ValueError(f"{key.title()} time should look like 1:30:00")
            args += [f"--{key}", v]
    try:
        count = int(opts.get("count") or 15)
    except ValueError:
        raise ValueError("Number of clips must be a number.") from None
    if not 1 <= count <= 50:
        raise ValueError("Number of clips must be between 1 and 50.")
    args += ["--count", str(count)]
    preset = (opts.get("preset") or "").strip()
    layout = opts.get("layout") or "blur"
    if preset:
        if preset not in presets:
            raise ValueError(f"Unknown preset '{preset}'.")
        args += ["--preset", preset]
        if layout not in ("cam", "camsmall"):
            layout = "cam"
    if layout not in ("blur", "crop", "cam", "camsmall"):
        raise ValueError("Unknown layout.")
    if layout in ("cam", "camsmall") and not preset:
        raise ValueError("Facecam layout needs a facecam preset.")
    args += ["--layout", layout]
    lang = opts.get("language") or ""
    if lang:
        if lang not in ("en", "hi", "mr"):
            raise ValueError("Unknown language.")
        args += ["--language", lang]
    args += ["--model", MODELS.get(opts.get("speed") or "best", MODELS["best"])]
    picker = opts.get("picker") or "smart"
    if picker not in ("smart", "fast"):
        raise ValueError("Unknown clip picker.")
    args += ["--picker", picker]
    if not opts.get("chat", True):
        args.append("--no-chat")
    browser = (settings or {}).get("cookies_browser")
    if browser in ("chrome", "safari", "firefox", "brave", "edge", "arc"):
        args += ["--cookies-browser", browser]
    if opts.get("delete_source"):
        args.append("--delete-source-file")
    for key, flag in (("live_title", "--meta-title"), ("live_uploader", "--meta-uploader"), ("live_url", "--meta-url")):
        if opts.get(key):
            args += [flag, str(opts[key])[:300]]
    if opts.get("cleanup", True):
        args.append("--cleanup")
    tags = (opts.get("hashtags") or "").strip()
    if tags:
        args += ["--hashtags", tags[:200]]
    return args


def _label(src: str) -> str:
    return src if src.startswith(("http://", "https://")) else Path(src).expanduser().name


def build_story_args(opts: dict) -> list[str]:
    topic = (opts.get("topic") or "").strip()
    if len(topic) < 3:
        raise ValueError("Describe the story idea (a few words at least).")
    style = opts.get("style") or "cartoon"
    lang = opts.get("language") or "en"
    voice = opts.get("voice") or "female"
    quality = opts.get("quality") or "fast"
    try:
        length = int(opts.get("length") or 45)
    except ValueError:
        length = 45
    if style not in ("cartoon", "anime", "storybook", "nature", "diagram") or lang not in ("en", "hi", "mr") \
            or voice not in ("female", "male") or quality not in ("fast", "best") or length not in (30, 45, 60):
        raise ValueError("Invalid story options.")
    args = ["story", topic[:400], "--style", style, "--language", lang, "--length", str(length),
            "--voice", voice, "--quality", quality, "--id", uuid.uuid4().hex[:8]]
    tags = (opts.get("hashtags") or "").strip()
    if tags:
        args += ["--hashtags", tags[:200]]
    return args


class JobQueue:
    def __init__(self, root: Path, store: Path):
        self.root = root
        self.store = store
        self.lock = threading.Lock()
        self.jobs: list[dict] = []
        self.proc: subprocess.Popen | None = None
        self._wake = threading.Event()
        self._load()
        threading.Thread(target=self._worker, daemon=True).start()

    # ---- persistence -------------------------------------------------
    def _load(self) -> None:
        if self.store.exists():
            try:
                self.jobs = json.loads(self.store.read_text())
            except json.JSONDecodeError:
                self.jobs = []
        for j in self.jobs:
            if j["status"] == "running":
                j["status"], j["detail"] = "failed", "Interrupted (dashboard was closed)"

    def _save(self) -> None:
        tmp = self.store.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.jobs[-100:], ensure_ascii=False))
        tmp.replace(self.store)

    # ---- public API --------------------------------------------------
    def list(self) -> list[dict]:
        with self.lock:
            return [dict(j, log=j["log"][-40:]) for j in reversed(self.jobs)]

    def add(self, opts: dict, args: list[str]) -> dict:
        job = {
            "id": uuid.uuid4().hex[:8], "source": opts["source"].strip(), "args": args,
            "label": _label(opts["source"].strip()),
            "status": "queued", "stage": 0, "stage_name": "Waiting", "detail": "",
            "progress": 0.0, "created": time.time(), "finished": None, "log": [],
        }
        with self.lock:
            self.jobs.append(job)
            self._save()
        self._wake.set()
        return job

    def cancel(self, job_id: str) -> bool:
        with self.lock:
            job = next((j for j in self.jobs if j["id"] == job_id), None)
            if not job or job["status"] not in ("queued", "running"):
                return False
            if job["status"] == "queued":
                job["status"], job["detail"] = "cancelled", "Cancelled"
                self._save()
                return True
            proc = self.proc
            job["cancel"] = True
        if proc and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        return True

    def retry(self, job_id: str, browser: str | None) -> dict | None:
        """Queue a fresh copy of a failed/cancelled job, using the current browser-login setting."""
        with self.lock:
            old = next((j for j in self.jobs if j["id"] == job_id), None)
            if not old or old["status"] not in ("failed", "cancelled"):
                return None
            args, skip = [], False
            for a in old["args"]:
                if skip:
                    skip = False
                    continue
                if a == "--cookies-browser":
                    skip = True
                    continue
                args.append(a)
            if browser in ("chrome", "safari", "firefox", "brave", "edge", "arc"):
                args += ["--cookies-browser", browser]
            self.jobs.remove(old)
        return self.add({"source": old["source"]}, args)

    def busy(self) -> bool:
        with self.lock:
            return any(j["status"] == "running" for j in self.jobs)

    def remove(self, job_id: str) -> None:
        with self.lock:
            self.jobs = [j for j in self.jobs if not (j["id"] == job_id and j["status"] not in ("queued", "running"))]
            self._save()

    # ---- worker ------------------------------------------------------
    def _next(self) -> dict | None:
        with self.lock:
            return next((j for j in self.jobs if j["status"] == "queued"), None)

    def _worker(self) -> None:
        while True:
            job = self._next()
            if not job:
                self._wake.wait(2)
                self._wake.clear()
                continue
            self._run(job)

    def _update(self, job: dict, line: str) -> None:
        m = _STAGE_RE.match(line)
        if m:
            job["stage"] = int(m.group(1))
            rest = line.split("]", 1)[1].strip()
            job["stage_name"] = (rest[:1].upper() + rest[1:]) if rest else STAGES[job["stage"]]
            job["detail"] = ""
        elif (m := re.match(r"^\s+scene (\d+)/(\d+)", line)):
            job["detail"] = f"clip {m.group(1)} of {m.group(2)}".replace("clip", "scene")
        elif (m := _DL_RE.search(line)) and job["stage"] == 1:
            job["detail"] = f"{float(m.group(1)):.0f}%"
        elif (m := _RENDER_RE.match(line)) and job["stage"] == 5:
            job["detail"] = f"clip {m.group(1)} of {m.group(2)}"
        elif line.strip().startswith("reading part ") and job["stage"] == 4:
            job["detail"] = "AI " + line.strip().split(" (")[0]
        elif "chat messages" in line and job["stage"] == 1:
            job["detail"] = line.strip()
        elif line.startswith("  '") and " by " in line and job["stage"] == 1:
            job["label"] = line.strip()
        base = (job["stage"] - 1) / 5 if job["stage"] else 0
        frac = 0.0
        if job["detail"].endswith("%"):
            frac = float(job["detail"][:-1]) / 100
        elif job["detail"].startswith("AI reading part "):
            a, b = re.findall(r"\d+", job["detail"])[:2]
            frac = (int(a) - 1) / int(b)
        elif job["detail"].startswith(("clip ", "scene ")):
            a, b = re.findall(r"\d+", job["detail"])[:2]
            frac = int(a) / int(b)
        job["progress"] = round(min(1.0, base + frac / 5), 3)

    def _run(self, job: dict) -> None:
        with self.lock:
            job["status"], job["started"] = "running", time.time()
            self._save()
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "clipper.cli", *job["args"]],
            cwd=self.root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, start_new_session=True, errors="replace",
        )
        last_save = 0.0
        assert self.proc.stdout
        for raw in self.proc.stdout:  # text mode turns yt-dlp's \r progress into lines
            line = raw.rstrip()
            if not line or line.startswith("[libx264") or line.startswith("[aac @"):
                continue
            with self.lock:
                if _DL_RE.search(line) and job["log"] and _DL_RE.search(job["log"][-1]):
                    job["log"][-1] = line
                else:
                    job["log"].append(line)
                    job["log"] = job["log"][-300:]
                self._update(job, line)
                if time.time() - last_save > 3:
                    self._save()
                    last_save = time.time()
        code = self.proc.wait()
        with self.lock:
            job["finished"] = time.time()
            if job.pop("cancel", False):
                job["status"], job["detail"] = "cancelled", "Cancelled"
            elif code == 0:
                done = next((l for l in reversed(job["log"]) if l.startswith("Done in")), "")
                none = any("no stand-out moments" in l for l in job["log"])
                job["status"], job["progress"] = "done", 1.0
                job["stage_name"] = "Finished"
                job["detail"] = "No stand-out moments found" if none else done.split(" ->")[0]
            else:
                job["status"] = "failed"
                err = next((l for l in reversed(job["log"]) if "Error" in l or "error" in l), "")
                job["detail"] = (err or (job["log"][-1] if job["log"] else f"exit code {code}"))[:300]
            self.proc = None
            self._save()
