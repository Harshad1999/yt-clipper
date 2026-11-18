"""Local speech-to-text with word timestamps (mlx-whisper on Apple Silicon)."""
from __future__ import annotations

import re
import wave
from collections import Counter
from pathlib import Path

import numpy as np

from . import tools

DEFAULT_MODEL = "mlx-community/whisper-large-v3-turbo"
SR = 16000
# Whisper often labels Hindi/Hinglish speech as Urdu and then writes Urdu script.
LANG_ALIASES = {"ur": "hi"}
_OK_CHARS = re.compile(r"[\sA-Za-z0-9ऀ-ॿ.,!?'\"’‘“”…:;()\-–—%&@#*/+=₹$]")


def _read_slice(wav_path: Path, start_s: float, dur_s: float) -> np.ndarray:
    with wave.open(str(wav_path), "rb") as w:
        w.setpos(min(int(start_s * SR), max(0, w.getnframes() - 1)))
        frames = w.readframes(int(dur_s * SR))
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768


def _lang_probs(model, audio: np.ndarray) -> dict:
    import mlx.core as mx
    from mlx_whisper.audio import N_SAMPLES, log_mel_spectrogram, pad_or_trim
    from mlx_whisper.decoding import detect_language as _detect

    mel = log_mel_spectrogram(pad_or_trim(mx.array(audio), N_SAMPLES), n_mels=model.dims.n_mels)
    _, probs = _detect(model, mel)
    return probs[0] if isinstance(probs, list) else probs


def detect_language(wav_path: Path, model: str, samples: int = 6) -> str | None:
    """Average language probabilities over samples spread across the whole file.

    Hinglish streams are often 'won' by English on Whisper's first 30 s, after which it
    translates the Hindi into made-up English. So if Hindi (or Urdu, same speech) holds a
    real share of the probability anywhere, we transcribe as Hindi.
    """
    import mlx.core as mx
    from mlx_whisper.load_models import load_model

    dur = tools.probe_duration(wav_path)
    if dur < 20:
        return None
    m = load_model(model, dtype=mx.float16)
    total: Counter = Counter()
    used = 0
    for k in range(samples):
        t = dur * (k + 0.5) / samples
        audio = _read_slice(wav_path, max(0, t - 15), 30)
        if audio.size == 0 or np.sqrt(np.mean(audio ** 2)) < 0.003:  # silence
            continue
        for lang, p in _lang_probs(m, audio).items():
            total[LANG_ALIASES.get(lang, lang)] += p
        used += 1
    if not used:
        return None
    avg = {k: v / used for k, v in total.items()}
    if avg.get("mr", 0) >= 0.2:  # Marathi is checked first: Marathi speech also scores some Hindi
        return "mr"
    if avg.get("hi", 0) >= 0.12:
        return "hi"
    return max(avg, key=avg.get)


def _junk(seg: dict) -> bool:
    text = seg.get("text", "").strip()
    if not text:
        return True
    if seg.get("compression_ratio", 0) > 2.4:          # repeated loops
        return True
    if seg.get("no_speech_prob", 0) > 0.6 and seg.get("avg_logprob", 0) < -1.0:
        return True
    bad = sum(1 for ch in text if not _OK_CHARS.match(ch))
    return bad / max(1, len(text)) > 0.25              # stray Korean/Arabic/etc. hallucinations


def transcribe(audio: Path, out: Path, model: str = DEFAULT_MODEL, language: str | None = None) -> dict:
    if out.exists():
        print("  transcript cached")
        return tools.load_json(out)
    import mlx_whisper

    if not language:
        print("  detecting language from several points in the video")
        language = detect_language(audio, model)
        print(f"  language: {language or 'auto'}")
    language = LANG_ALIASES.get(language, language)
    print(f"  transcribing with {model} (first run downloads the model, ~1.6 GB)")
    res = mlx_whisper.transcribe(
        str(audio),
        path_or_hf_repo=model,
        word_timestamps=True,
        language=language,
        condition_on_previous_text=False,  # reduces hallucinated loops on long, noisy streams
        verbose=None,
    )
    segs = [s for s in res["segments"] if not _junk(s)]
    dropped = len(res["segments"]) - len(segs)
    data = {
        "language": language or res.get("language"),
        "segments": [
            {
                "start": s["start"],
                "end": s["end"],
                "text": s["text"].strip(),
                "words": [
                    {"start": w["start"], "end": w["end"], "word": w["word"].strip()}
                    for w in s.get("words", [])
                    if w["word"].strip()
                ],
            }
            for s in segs
        ],
    }
    tools.save_json(out, data)
    print(f"  {len(segs)} segments, language={data['language']}" + (f" ({dropped} junk lines dropped)" if dropped else ""))
    return data
