"""Word-by-word 'shorts style' captions as an ASS subtitle file."""
from __future__ import annotations

from pathlib import Path

W, H = 1080, 1920
WORDS_PER_CHUNK = 3
HIGHLIGHT = "&H0000E5FF"  # ASS colours are &HAABBGGRR -> bright yellow
BASE = "&H00FFFFFF"


def _ts(t: float) -> str:
    t = max(0.0, t)
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


def _clean(word: str) -> str:
    return word.replace("{", "(").replace("}", ")").replace("\\", "").upper()


def build_ass(words: list[dict], clip_start: float, clip_end: float, y: int, out: Path,
              font: str = "Arial Black", size: int = 86) -> None:
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{font},{size},{BASE},{BASE},&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,7,3,5,60,60,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    ws = [w for w in words if w["end"] > clip_start and w["start"] < clip_end]
    lines = []
    for i in range(0, len(ws), WORDS_PER_CHUNK):
        chunk = ws[i:i + WORDS_PER_CHUNK]
        chunk_end = chunk[-1]["end"]
        nxt = ws[i + WORDS_PER_CHUNK]["start"] if i + WORDS_PER_CHUNK < len(ws) else chunk_end + 0.4
        chunk_end = min(max(chunk_end, chunk[-1]["start"] + 0.25), nxt)
        for j, w in enumerate(chunk):
            a = w["start"] - clip_start
            b = (chunk[j + 1]["start"] if j + 1 < len(chunk) else chunk_end) - clip_start
            if b <= a:
                b = a + 0.1
            text = " ".join(
                (f"{{\\c{HIGHLIGHT}\\fscx110\\fscy110}}{_clean(x['word'])}{{\\c{BASE}\\fscx100\\fscy100}}"
                 if k == j else _clean(x["word"]))
                for k, x in enumerate(chunk)
            )
            lines.append(f"Dialogue: 0,{_ts(a)},{_ts(b)},Cap,,0,0,0,,{{\\pos({W // 2},{y})}}{text}")
    out.write_text(header + "\n".join(lines) + "\n", encoding="utf-8")
