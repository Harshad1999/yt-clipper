"""Score every second of the stream and pick the best moments.

Signals (all free, all local):
  - audio loudness spikes (screams, laughs, explosions)
  - chat message bursts (chat reacts a few seconds after the moment)
  - hype words / exclamations in the transcript
"""
from __future__ import annotations

import re
import wave
from pathlib import Path

import numpy as np

HYPE_PATTERNS = [
    # English
    r"no way", r"oh my god", r"\bomg\b", r"\bwhat+\b", r"\bbro+\b", r"\bdude\b", r"\bholy\b",
    r"let'?s go+", r"\binsane\b", r"\bcrazy\b", r"\bwtf\b", r"\bfuck\w*", r"\bshit\b", r"\byo+\b",
    r"\brun+\b", r"\bpolice\b", r"\bcops?\b", r"\bwanted\b", r"\bdead\b", r"\bdied\b", r"\bclutch\b",
    r"\bha(ha)+\b", r"\blol\b", r"\bno+\b", r"\bwait\b", r"\bbruh\b",
    # Hinglish (romanised)
    r"\bbhai\b", r"\barre+\b", r"\bkya\b", r"\babe+\b", r"\bbhaag\w*", r"\bmar gay\w*", r"\bpagal\b",
    r"\bbas\b", r"\bchal\b",
    # Marathi (romanised + Devanagari)
    r"\bbhau\b", r"\bkay\b", r"\bnako\b", r"baap ?re", r"lay bhari", r"\bvedya\b", r"\bekdum\b",
    r"भाऊ", r"काय", r"बापरे", r"लय भारी", r"वेड्या", r"एकदम",
    # Hindi (Devanagari)
    r"भाई", r"अरे", r"क्या", r"भाग", r"मर गय", r"पागल", r"अबे",
]
_HYPE_RE = re.compile("|".join(HYPE_PATTERNS), re.IGNORECASE)

CHAT_DELAY = 6  # seconds chat typically lags the moment


def _zscore(x: np.ndarray) -> np.ndarray:
    if x.size == 0 or x.std() < 1e-9:
        return np.zeros_like(x, dtype=float)
    # robust z: median/MAD so one huge spike doesn't flatten everything else
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826 + 1e-9
    return np.clip((x - med) / mad, -3, 6)


def _smooth(x: np.ndarray, win: int) -> np.ndarray:
    if win <= 1 or x.size == 0:
        return x
    k = np.ones(win) / win
    return np.convolve(x, k, mode="same")


def audio_loudness(wav_path: Path) -> np.ndarray:
    """RMS loudness in dB for every second, streamed so 8-hour files don't blow up RAM."""
    out = []
    with wave.open(str(wav_path), "rb") as w:
        sr = w.getframerate()
        while True:
            frames = w.readframes(sr)
            if not frames:
                break
            a = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768
            out.append(20 * np.log10(np.sqrt(np.mean(a * a)) + 1e-6))
    return np.array(out)


def chat_rate(times: list[float], n: int) -> np.ndarray:
    rate = np.zeros(n)
    for t in times:
        i = int(t) - CHAT_DELAY
        if 0 <= i < n:
            rate[i] += 1
    return rate


def hype_track(transcript: dict, n: int) -> np.ndarray:
    track = np.zeros(n)
    for seg in transcript["segments"]:
        words = seg.get("words") or [{"start": seg["start"], "word": seg["text"]}]
        for w in words:
            i = int(w["start"])
            if not 0 <= i < n:
                continue
            hits = len(_HYPE_RE.findall(w["word"]))
            if "!" in w["word"]:
                hits += 1
            track[i] += hits
    return track


def _local(x: np.ndarray, win: int = 301) -> np.ndarray:
    """How much louder than the surrounding ~5 minutes (game volume and mic levels drift)."""
    if x.size < 30:
        return x - np.median(x) if x.size else x
    win = min(win, x.size if x.size % 2 else x.size - 1)
    pad = win // 2
    padded = np.pad(x, pad, mode="edge")
    base = np.median(np.lib.stride_tricks.sliding_window_view(padded, win), axis=1)
    return x - base[: x.size]


def score(loudness: np.ndarray, chat_times: list[float], transcript: dict) -> dict[str, np.ndarray]:
    n = len(loudness)
    parts = {
        "audio": _zscore(_smooth(_local(loudness), 3)),
        "hype": _zscore(_smooth(hype_track(transcript, n), 8)),
    }
    weights = {"audio": 1.0, "hype": 0.8}
    if chat_times:
        parts["chat"] = _zscore(_smooth(chat_rate(chat_times, n), 10))
        weights["chat"] = 1.3
    total = sum(weights[k] * v for k, v in parts.items())
    parts["total"] = _smooth(total, 10)
    return parts


def _sentence_bounds(transcript: dict) -> tuple[list[float], list[float]]:
    starts = [s["start"] for s in transcript["segments"]]
    ends = [s["end"] for s in transcript["segments"]]
    return starts, ends


def pick(scores: dict[str, np.ndarray], transcript: dict, count: int = 15,
         min_len: float = 20, max_len: float = 55, gap: float = 15,
         pre: float = 20, post: float = 14) -> list[dict]:
    total = scores["total"]
    n = len(total)
    starts, ends = _sentence_bounds(transcript)
    order = np.argsort(total)[::-1]
    chosen: list[dict] = []
    taken = np.zeros(n, dtype=bool)
    for peak in order.tolist():
        if len(chosen) >= count:
            break
        if total[peak] <= 0.5:  # nothing meaningfully above normal
            break
        # skip peaks inside (or within `gap` s of) an already chosen clip
        if taken[max(0, int(peak - gap)):int(peak + gap) + 1].any():
            continue
        # the build-up before the peak matters more than the aftermath
        s = max(0.0, float(peak) - pre)
        e = min(float(n), float(peak) + post)
        # snap start back to the sentence that contains it, end forward to sentence end
        before = [x for x in starts if x <= s]
        if before and s - before[-1] < 6:
            s = before[-1]
        after = [x for x in ends if x >= e]
        if after and after[0] - e < 6:
            e = after[0]
        if e - s < min_len:
            pad = (min_len - (e - s)) / 2
            s, e = max(0.0, s - pad), min(float(n), e + pad)
        if e - s > max_len:
            e = s + max_len
        taken[int(s):int(e)] = True
        lo, hi = int(s), max(int(s) + 1, int(e))
        chosen.append({
            "start": round(s, 2),
            "end": round(e, 2),
            "peak": int(peak),
            "score": round(float(total[peak]), 2),
            "why": {k: round(float(v[lo:hi].max()), 2) for k, v in scores.items() if k != "total"},
        })
    chosen.sort(key=lambda c: -c["score"])
    return chosen


def clip_text(transcript: dict, start: float, end: float) -> str:
    parts = [s["text"] for s in transcript["segments"] if s["end"] > start and s["start"] < end]
    return " ".join(parts).strip()
