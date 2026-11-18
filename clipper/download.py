"""Fetch the video (optionally just a section), its audio, and chat replay."""
from __future__ import annotations

import re
from pathlib import Path

from . import tools


BROWSERS = ("chrome", "safari", "firefox", "brave", "edge", "arc")
COOKIES_BROWSER: str | None = None  # set by the CLI (--cookies-browser)
BOT_HINT = ("YouTube asked to confirm you're not a bot. In the dashboard, open Settings and pick the "
            "browser you're logged into YouTube with, then retry.")


def _base_opts() -> dict:
    if COOKIES_BROWSER in BROWSERS:
        return {"cookiesfrombrowser": (COOKIES_BROWSER,)}
    return {}


def friendly(e: Exception) -> str:
    msg = str(e)
    if "not a bot" in msg or "Sign in to confirm" in msg:
        return BOT_HINT
    if "Private video" in msg or "members-only" in msg.lower():
        return "This video is private or members-only, so it can't be downloaded."
    if "is not a valid URL" in msg or "Unsupported URL" in msg:
        return "That link isn't a video page yt-dlp understands."
    return msg.replace("ERROR: ", "")[:300]


def video_info(url: str) -> tuple[str, dict]:
    import yt_dlp

    with yt_dlp.YoutubeDL({"quiet": True, "skip_download": True, "no_warnings": True, **_base_opts()}) as ydl:
        info = ydl.extract_info(url, download=False)
    vid = f"{info.get('extractor_key', 'vid')}-{info['id']}"
    return re.sub(r"[^A-Za-z0-9_-]", "_", vid), info


def download_video(url: str, out: Path, start: float | None, end: float | None) -> None:
    if out.exists():
        print(f"  video already downloaded: {out.name}")
        return
    import yt_dlp
    from yt_dlp.utils import download_range_func

    opts = {
        **_base_opts(),
        "format": "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/bv*[height<=1080]+ba/b[height<=1080]/b",
        "merge_output_format": "mp4",
        "outtmpl": str(out.parent / "source.%(ext)s"),
        "ffmpeg_location": tools.ffmpeg(),
    }
    if start is not None or end is not None:
        # cut at the nearest keyframes (no re-encode): a second or two of slack, but far faster
        opts["download_ranges"] = download_range_func(None, [(start or 0, end or float("inf"))])
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])
    if not out.exists():
        cands = [c for c in out.parent.glob("source.*") if c.suffix in (".mp4", ".mkv", ".webm")]
        if not cands:
            raise RuntimeError("Download finished but no video file was found.")
        tools.run([tools.ffmpeg(), "-y", "-i", str(cands[0]), "-c", "copy", str(out)])


def extract_audio(video: Path, out: Path) -> None:
    if out.exists():
        return
    print("  extracting audio")
    tools.run([tools.ffmpeg(), "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000",
               "-c:a", "pcm_s16le", str(out)])


def download_chat(url: str, start: float | None, end: float | None) -> list[float]:
    """Chat message timestamps in seconds, relative to the downloaded section.

    Best-effort: chat replay isn't available everywhere, so failures just return what we have.
    """
    try:
        from chat_downloader import ChatDownloader
    except ImportError:
        return []
    kwargs = {}
    if start is not None:
        kwargs["start_time"] = int(start)
    if end is not None:
        kwargs["end_time"] = int(end)
    offset = start or 0
    times: list[float] = []
    try:
        for msg in ChatDownloader().get_chat(url, **kwargs):
            t = msg.get("time_in_seconds")
            if t is not None:
                times.append(float(t) - offset)
                if len(times) % 2000 == 0:
                    print(f"    {len(times)} chat messages...", end="\r", flush=True)
    except Exception as e:  # noqa: BLE001 - chat is optional
        print(f"  chat replay stopped ({type(e).__name__}: {str(e)[:120]})")
    print(f"  {len(times)} chat messages")
    return times
