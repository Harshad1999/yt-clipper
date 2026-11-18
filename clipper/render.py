"""Cut a moment out of the source and render it as a 1080x1920 short with captions."""
from __future__ import annotations

import subprocess
from pathlib import Path

from . import tools
from .captions import H, W

CAM_H = 640           # top third: facecam
GAME_H = H - CAM_H    # bottom two thirds: gameplay

LAYOUTS = ("blur", "crop", "cam")


def caption_y(layout: str) -> int:
    return {"cam": CAM_H + 40, "blur": 1500, "crop": 1420}[layout]


def _filter(layout: str, cam: tuple[float, float, float, float] | None, ass: Path) -> str:
    ass_arg = str(ass).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
    if layout == "cam":
        if not cam:
            raise ValueError("layout 'cam' needs --cam x,y,w,h")
        x, y, w, h = cam
        game_ar = W / GAME_H
        v = (
            f"[0:v]split=2[c][g];"
            f"[c]crop=iw*{w}:ih*{h}:iw*{x}:ih*{y},"
            f"scale={W}:{CAM_H}:force_original_aspect_ratio=increase,crop={W}:{CAM_H}[cam];"
            f"[g]crop='min(iw,ih*{game_ar:.5f})':ih,scale={W}:{GAME_H}[game];"
            f"[cam][game]vstack[st];"
        )
    elif layout == "blur":
        v = (
            f"[0:v]split=2[a][b];"
            f"[a]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},gblur=sigma=40,eq=brightness=-0.08[bg];"
            f"[b]scale={W}:-2[fg];"
            f"[bg][fg]overlay=(W-w)/2:(H-h)/2-120[st];"
        )
    elif layout == "crop":
        v = f"[0:v]crop='min(iw,ih*{W / H:.5f})':ih,scale={W}:{H}[st];"
    else:
        raise ValueError(f"unknown layout {layout}")
    return v + f"[st]ass='{ass_arg}',format=yuv420p[v]"


_HW_ENCODER: bool | None = None


def _has_videotoolbox() -> bool:
    global _HW_ENCODER
    if _HW_ENCODER is None:
        out = subprocess.run([tools.ffmpeg(), "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
        _HW_ENCODER = "h264_videotoolbox" in out
    return _HW_ENCODER


def render(source: Path, start: float, end: float, ass: Path, out: Path,
           layout: str = "blur", cam: tuple[float, float, float, float] | None = None) -> None:
    enc = (["-c:v", "h264_videotoolbox", "-b:v", "9M", "-maxrate", "12M", "-bufsize", "18M"]
           if _has_videotoolbox() else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"])
    cmd = [
        tools.ffmpeg(), "-y", "-ss", f"{start:.2f}", "-t", f"{end - start:.2f}", "-i", str(source),
        "-filter_complex", _filter(layout, cam, ass),
        "-map", "[v]", "-map", "0:a:0?",
        *enc, "-r", "30", "-c:a", "aac", "-b:a", "160k", "-ar", "48000",
        "-movflags", "+faststart", "-f", "mp4", str(out),
    ]
    tools.run(cmd)


def snapshot(source: Path, at: float, out: Path) -> None:
    tools.run([tools.ffmpeg(), "-y", "-ss", f"{at:.2f}", "-i", str(source), "-frames:v", "1", "-q:v", "2", str(out)])
