"""Locating external binaries and small shared helpers."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

# Homebrew's plain `ffmpeg` ships without libass (no subtitle burn-in), so prefer ffmpeg-full.
_FFMPEG_CANDIDATES = [
    "/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg",
    "/usr/local/opt/ffmpeg-full/bin/ffmpeg",
]


def ffmpeg() -> str:
    for c in _FFMPEG_CANDIDATES:
        if Path(c).exists():
            return c
    found = shutil.which("ffmpeg")
    if not found:
        raise SystemExit("ffmpeg not found. Install with: brew install ffmpeg-full")
    return found


def ffprobe() -> str:
    return str(Path(ffmpeg()).with_name("ffprobe"))


def check_ffmpeg_has_subtitles() -> None:
    out = subprocess.run([ffmpeg(), "-hide_banner", "-filters"], capture_output=True, text=True).stdout
    if " ass " not in out:
        raise SystemExit(
            f"{ffmpeg()} was built without libass, so captions can't be burned in.\n"
            "Install the full build: brew install ffmpeg-full"
        )


def run(cmd: list[str]) -> None:
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd[:4])} ...\n{res.stderr[-2000:]}")


def probe_duration(path: Path) -> float:
    out = subprocess.run(
        [ffprobe(), "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    return float(json.loads(out)["format"]["duration"])


def probe_size(path: Path) -> tuple[int, int]:
    out = subprocess.run(
        [ffprobe(), "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    s = json.loads(out)["streams"][0]
    return int(s["width"]), int(s["height"])


def parse_time(s: str | None) -> float | None:
    """'1:02:03' / '62:03' / '3723' -> seconds."""
    if s is None:
        return None
    secs = 0.0
    for p in s.split(":"):
        secs = secs * 60 + float(p)
    return secs


def fmt_time(t: float) -> str:
    t = int(t)
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}"


def load_json(path: Path):
    return json.loads(path.read_text())


def save_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1))
