"""Local speech-to-text with word timestamps (mlx-whisper on Apple Silicon)."""
from __future__ import annotations

from pathlib import Path

from . import tools

DEFAULT_MODEL = "mlx-community/whisper-large-v3-turbo"


def transcribe(audio: Path, out: Path, model: str = DEFAULT_MODEL, language: str | None = None) -> dict:
    if out.exists():
        print("  transcript cached")
        return tools.load_json(out)
    import mlx_whisper

    print(f"  transcribing with {model} (first run downloads the model, ~1.6 GB)")
    res = mlx_whisper.transcribe(
        str(audio),
        path_or_hf_repo=model,
        word_timestamps=True,
        language=language,
        condition_on_previous_text=False,  # reduces hallucinated loops on long, noisy streams
        verbose=None,
    )
    data = {
        "language": res.get("language"),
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
            for s in res["segments"]
        ],
    }
    tools.save_json(out, data)
    print(f"  {len(data['segments'])} segments, language={data['language']}")
    return data
