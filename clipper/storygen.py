"""AI story Shorts: local LLM writes a story -> local image model draws each scene in one 2D style ->
local TTS narrates -> scenes get cinematic camera moves + crossfades -> captions -> 1080x1920 mp4.

Everything runs on the Mac (MLX). Output lands in work/story_<id>/clips/ like any other clip, so it
goes through the same review -> Keep -> YouTube flow.
"""
from __future__ import annotations

import gc
import json
import random
import re
import subprocess
import time
import wave
from pathlib import Path

import numpy as np

from . import captions, tools

STYLES = {
    "cartoon": ("2D cartoon illustration, flat colors, bold clean outlines, vibrant, cheerful animated series style, "
                "simple shapes, expressive faces"),
    "anime": ("2D anime illustration, cel shading, vibrant colors, expressive anime characters, detailed painted "
              "anime film background, cinematic lighting"),
    "storybook": ("2D children's storybook illustration, soft watercolor and gouache textures, warm gentle colors, "
                  "hand-painted, cozy and whimsical"),
}
NO_TEXT = "No text, no letters, no words, no writing, no logos, no watermark."

IMAGE_MODELS = {  # quality -> (mflux command, model repo, base model, steps)
    "fast": ("mflux-generate-flux2", "mflux-community/flux2-klein-4b-mflux-q4", "flux2-klein-4b", 4),
    "best": ("mflux-generate-z-image-turbo", "mflux-community/z-image-turbo-mflux-q4", "z-image-turbo", 8),
}
IMG_W, IMG_H = 768, 1344
TTS_MODEL = "prince-canuma/Kokoro-82M"
VOICES = {  # language -> (kokoro lang_code, female voice, male voice)
    "en": ("a", "af_heart", "am_michael"),
    "hi": ("h", "hf_alpha", "hm_omega"),
    "mr": ("h", "hf_alpha", "hm_omega"),  # no Marathi voice in Kokoro yet: Hindi voice reads Marathi text
}
LANG_NAMES = {"en": "English", "hi": "Hindi", "mr": "Marathi"}
FPS = 30
XFADE = 0.4
MOVES = ("zoom_in", "zoom_out", "pan_left", "pan_right", "pan_up")
W, H = captions.W, captions.H

STORY_PROMPT = """You write short animated stories for YouTube Shorts that people watch to the end.
Write an English story about: {topic}

Rules:
- Exactly {n} scenes. Each scene's narration is 1-2 short, vivid sentences (about 6 seconds read aloud).
- Scene 1 hooks instantly with something surprising or funny. Build a small problem, raise the stakes, then end with a satisfying payoff, twist or punchline in the last scene.
- Use concrete, specific details (names, places, objects), simple words, no clichés, no filler.
- Keep the SAME main character(s) in every scene. Describe their look once in "character": species/age, clothes, colors, one distinctive detail.
- "visual" describes what to draw for that scene: action, setting, camera angle. Never include text, signs or writing in the picture.
- "move" is one of: zoom_in, zoom_out, pan_left, pan_right, pan_up (vary them).
- "title" is a catchy YouTube Shorts title, max 60 characters.

Reply with ONLY this JSON, no other text:
{{"title": "...", "character": "...", "scenes": [{{"narration": "...", "visual": "...", "move": "zoom_in"}}]}}"""

TRANSLATE_PROMPT = """Translate each line into natural, simple, spoken {lang_name} the way a storyteller would say it to kids and families.
Write it in Devanagari script only. Character names stay names: write them phonetically in Devanagari (Tuna -> ट्यूना), never translate a name as a word. Keep the meaning, mood and punchline. One output line per input line, same order, same count.

Lines:
{lines}

Reply with ONLY a JSON array of {count} strings."""

TITLE_PROMPT = """Write a catchy YouTube Shorts title (max 60 characters) for this story in {lang_name}, using ENGLISH letters only (like "Chotu billi ka cricket sapna 🏏"), never Devanagari. At most one emoji. Story: {story}
Reply with the title only."""


def _say(*a) -> None:
    print(*a, flush=True)


# ---------------------------------------------------------------- 1. story
def _deva_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    return sum(1 for c in letters if "\u0900" <= c <= "\u097f") / max(1, len(letters))


def write_story(topic: str, language: str, n_scenes: int, llm_repo: str) -> dict:
    from .story import _LLM

    llm = _LLM(llm_repo)

    def ask(prompt: str, tokens: int, system: str = "You are a creative writer who replies with strict JSON only.") -> str:
        return re.sub(r"<think>.*?</think>", "", llm.ask(system, prompt, max_tokens=tokens), flags=re.S).strip()

    story = None
    for attempt in range(3):
        raw = ask(STORY_PROMPT.format(topic=topic.strip()[:400], n=n_scenes), 1800)
        a, b = raw.find("{"), raw.rfind("}")
        try:
            data = json.loads(raw[a:b + 1])
            scenes = [s for s in data.get("scenes", []) if s.get("narration") and s.get("visual")]
            if len(scenes) >= max(3, n_scenes - 1) and data.get("character"):
                story = {"title": str(data.get("title") or topic)[:90], "character": str(data["character"])[:400],
                         "scenes": scenes[:n_scenes]}
                break
        except (ValueError, TypeError):
            pass
        _say(f"  story attempt {attempt + 1} wasn't usable, retrying")
    if not story:
        raise RuntimeError("The AI couldn't write a usable story. Try rephrasing the topic.")

    if language != "en":
        name = LANG_NAMES[language]
        english = [s["narration"] for s in story["scenes"]]
        lines = "\n".join(f"{k + 1}. {t}" for k, t in enumerate(english))
        done = None
        raw = ask(TRANSLATE_PROMPT.format(lang_name=name, lines=lines, count=len(english)), 1500,
                  system=f"You are an expert {name} translator who replies with strict JSON only.")
        a, b = raw.find("["), raw.rfind("]")
        try:
            out = [re.sub(r"^\d+[.)]\s*", "", str(x).strip()) for x in json.loads(raw[a:b + 1])]
        except (ValueError, TypeError):
            out = []
        if len(out) == len(english) and all(x and _deva_ratio(x) > 0.6 for x in out):
            done = out
        else:
            _say(f"  translating line by line ({len(out)} of {len(english)} lines came back usable)")
            done = []
            for line in english:
                best = ""
                for _ in range(3):
                    t = ask(f"Translate into natural spoken {name}, Devanagari script only. Keep character names as names, written phonetically in Devanagari. Reply with the translation only.\n\n{line}",
                            200, system=f"You are an expert {name} translator.")
                    t = t.strip().strip('"').splitlines()[0] if t.strip() else ""
                    if t and _deva_ratio(t) > 0.6:
                        best = t
                        break
                if not best:
                    done = None
                    break
                done.append(best)
        if not done:
            raise RuntimeError(f"Couldn't produce {name} narration in Devanagari. Try again or use English.")
        for s, t, e in zip(story["scenes"], done, english):
            s["narration"], s["english"] = t, e
        title = ask(TITLE_PROMPT.format(lang_name=name, story=" ".join(english)), 60, system="Reply with the title only.")
        title = title.strip().strip('"').splitlines()[0] if title else ""
        if title and _deva_ratio(title) < 0.2:
            story["title"] = title[:80]
    del llm
    _free_mlx()
    for i, s in enumerate(story["scenes"]):
        if s.get("move") not in MOVES:
            s["move"] = MOVES[i % len(MOVES)]
    return story


def _free_mlx() -> None:
    gc.collect()
    try:
        import mlx.core as mx
        mx.clear_cache()
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------- 2. images
def draw_scenes(story: dict, style: str, quality: str, out: Path, seed: int) -> list[Path]:
    cmd_name, repo, base, steps = IMAGE_MODELS[quality]
    exe = Path(tools.__file__).resolve().parent.parent / ".venv" / "bin" / cmd_name
    exe = str(exe) if exe.exists() else cmd_name
    paths = []
    for i, s in enumerate(story["scenes"], 1):
        p = out / f"scene_{i:02d}.png"
        paths.append(p)
        _say(f"  scene {i}/{len(story['scenes'])}")
        if p.exists():
            continue
        prompt = f"{STYLES[style]}. Main character: {story['character']}. Scene: {s['visual']}. Vertical 9:16 composition. {NO_TEXT}"
        res = subprocess.run([exe, "--model", repo, "--base-model", base, "--prompt", prompt[:1500],
                              "--steps", str(steps), "--width", str(IMG_W), "--height", str(IMG_H),
                              "--seed", str(seed + i), "--output", str(p)], capture_output=True, text=True)
        if res.returncode != 0 or not p.exists():
            raise RuntimeError(f"Image generation failed on scene {i}: {(res.stderr or res.stdout)[-300:]}")
    return paths


# ---------------------------------------------------------------- 3. voice
def _write_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def narrate(story: dict, language: str, voice: str, out: Path) -> list[tuple[Path, float]]:
    from mlx_audio.tts.utils import load_model

    lang_code, female, male = VOICES[language]
    model = load_model(TTS_MODEL)
    res = []
    for i, s in enumerate(story["scenes"], 1):
        p = out / f"voice_{i:02d}.wav"
        chunks, sr = [], 24000
        for r in model.generate(text=s["narration"], voice=male if voice == "male" else female,
                                lang_code=lang_code, speed=1.0):
            chunks.append(np.array(r.audio, dtype=np.float32))
            sr = r.sample_rate
        audio = np.concatenate(chunks) if chunks else np.zeros(sr // 2, dtype=np.float32)
        audio = np.concatenate([audio, np.zeros(int(sr * 0.35), dtype=np.float32)])  # breath between scenes
        _write_wav(p, audio, sr)
        res.append((p, len(audio) / sr))
    del model
    _free_mlx()
    return res


# ---------------------------------------------------------------- 4. animate
def _zoompan(move: str, frames: int) -> str:
    z_end = 1.18
    step = (z_end - 1) / max(1, frames)
    f = max(1, frames - 1)
    if move == "zoom_in":
        z, x, y = f"1+{step:.6f}*on", "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"
    elif move == "zoom_out":
        z, x, y = f"{z_end}-{step:.6f}*on", "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"
    elif move == "pan_left":
        z, x, y = "1.15", f"(iw-iw/zoom)*(1-on/{f})", "ih/2-(ih/zoom/2)"
    elif move == "pan_right":
        z, x, y = "1.15", f"(iw-iw/zoom)*on/{f}", "ih/2-(ih/zoom/2)"
    else:  # pan_up
        z, x, y = "1.15", "iw/2-(iw/zoom/2)", f"(ih-ih/zoom)*(1-on/{f})"
    # upscale first so slow moves don't jitter
    return (f"scale={W * 2}:{H * 2}:force_original_aspect_ratio=increase,crop={W * 2}:{H * 2},"
            f"zoompan=z='{z}':x='{x}':y='{y}':d={frames}:s={W}x{H}:fps={FPS},setsar=1,format=yuv420p")


def animate(images: list[Path], voices: list[tuple[Path, float]], story: dict, out: Path) -> tuple[Path, float]:
    segs = []
    for i, (img, (_, dur)) in enumerate(zip(images, voices), 1):
        seg = out / f"seg_{i:02d}.mp4"
        frames = int((dur + XFADE) * FPS)
        tools.run([tools.ffmpeg(), "-y", "-loop", "1", "-i", str(img), "-vf", _zoompan(story["scenes"][i - 1]["move"], frames),
                   "-frames:v", str(frames), "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", str(seg)])
        segs.append((seg, frames / FPS))
    # chain crossfades
    inputs, chain, last, t = [], "", "0:v", 0.0
    for k, (seg, d) in enumerate(segs):
        inputs += ["-i", str(seg)]
        if k == 0:
            t = d
            continue
        t -= XFADE
        chain += f"[{last}][{k}:v]xfade=transition=fade:duration={XFADE}:offset={t:.3f}[v{k}];"
        last = f"v{k}"
        t += d
    video = out / "video.mp4"
    if len(segs) == 1:
        segs[0][0].replace(video)
    else:
        tools.run([tools.ffmpeg(), "-y", *inputs, "-filter_complex", chain.rstrip(";"), "-map", f"[{last}]",
                   "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", str(video)])
    return video, t


def _narration_track(voices: list[tuple[Path, float]], out: Path, music_dir: Path, total: float) -> tuple[Path, list[float]]:
    """Place each scene's voice at its scene start (scenes overlap by XFADE), add optional music."""
    starts, t = [], 0.0
    for k, (_, d) in enumerate(voices):
        starts.append(t + (XFADE / 2 if k else 0))
        t += d + XFADE - XFADE  # each scene lasts d+XFADE, minus the overlap with the next
    inputs, parts = [], []
    for k, ((p, _), st) in enumerate(zip(voices, starts)):
        inputs += ["-i", str(p)]
        ms = int(st * 1000)
        parts.append(f"[{k}:a]adelay={ms}|{ms},aresample=48000[a{k}]")
    mix = "".join(f"[a{k}]" for k in range(len(voices)))
    fc = ";".join(parts) + f";{mix}amix=inputs={len(voices)}:normalize=0[voice]"
    tracks = sorted([*music_dir.glob("*.mp3"), *music_dir.glob("*.m4a"), *music_dir.glob("*.wav")]) if music_dir.exists() else []
    if tracks:
        inputs += ["-stream_loop", "-1", "-i", str(random.choice(tracks))]
        m = len(voices)
        fc += (f";[{m}:a]aresample=48000,volume=0.12,afade=t=out:st={max(0, total - 1.5):.2f}:d=1.5[music];"
               f"[voice][music]amix=inputs=2:duration=first:normalize=0[aout]")
        out_label = "[aout]"
    else:
        out_label = "[voice]"
    audio = out / "audio.m4a"
    tools.run([tools.ffmpeg(), "-y", *inputs, "-filter_complex", fc, "-map", out_label, "-t", f"{total:.2f}",
               "-c:a", "aac", "-b:a", "160k", str(audio)])
    return audio, starts


def _caption_words(story: dict, voices: list[tuple[Path, float]], starts: list[float]) -> list[dict]:
    """We know the exact text, so spread each scene's words over its spoken duration (by length)."""
    words = []
    for s, (_, dur), st in zip(story["scenes"], voices, starts):
        toks = s["narration"].split()
        speak = max(0.5, dur - 0.35)
        weights = [len(w) + 2 for w in toks]
        total = sum(weights) or 1
        t = st
        for w, wt in zip(toks, weights):
            d = speak * wt / total
            words.append({"start": t, "end": t + d * 0.92, "word": w})
            t += d
    return words


# ---------------------------------------------------------------- main entry
def make_story(topic: str, out_dir: Path, style: str = "cartoon", language: str = "en", length: int = 45,
               voice: str = "female", quality: str = "fast", llm_repo: str = "mlx-community/Qwen3-8B-4bit",
               hashtags: str = "#shorts #KadakClips", music_dir: Path | None = None) -> Path:
    if style not in STYLES or language not in VOICES or quality not in IMAGE_MODELS:
        raise ValueError("bad style/language/quality")
    t0 = time.time()
    n = {30: 5, 45: 7, 60: 9}.get(length, 7)
    tmp = out_dir / "build"
    tmp.mkdir(parents=True, exist_ok=True)
    clips = out_dir / "clips"
    clips.mkdir(exist_ok=True)

    _say("[1/5] writing the story")
    story_file = tmp / "story.json"
    if story_file.exists():
        story = json.loads(story_file.read_text())
    else:
        story = write_story(topic, language, n, llm_repo)
        story_file.write_text(json.dumps(story, ensure_ascii=False, indent=1))
    _say(f"  '{story['title']}' ({len(story['scenes'])} scenes)")

    _say(f"[2/5] drawing scenes ({style}, {quality})")
    images = draw_scenes(story, style, quality, tmp, seed=random.randint(1, 10_000))

    _say("[3/5] recording the voice")
    voices = narrate(story, language, voice, tmp)

    _say("[4/5] animating")
    video, total = animate(images, voices, story, tmp)
    audio, starts = _narration_track(voices, tmp, music_dir or Path("/nonexistent"), total)

    _say("[5/5] captions and final render")
    words = _caption_words(story, voices, starts)
    ass = tmp / "captions.ass"
    captions.build_ass(words, 0, total, 1500, ass)
    ass_arg = str(ass).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
    name = "01_story"
    part, final = clips / f"{name}.mp4.part", clips / f"{name}.mp4"
    tools.run([tools.ffmpeg(), "-y", "-i", str(video), "-i", str(audio),
               "-vf", f"ass='{ass_arg}',format=yuv420p", "-map", "0:v", "-map", "1:a",
               "-c:v", "h264_videotoolbox", "-b:v", "9M", "-c:a", "copy", "-shortest",
               "-movflags", "+faststart", "-f", "mp4", str(part)])
    narration = " ".join(s["narration"] for s in story["scenes"])
    tools.save_json(final.with_suffix(".json"), {
        "start": 0, "end": round(total, 2), "peak": 0, "score": "", "at": "AI story",
        "title": f"AI story: {topic[:60]}", "transcript": narration, "hook": story["title"],
        "caption": f"{story['title']} {hashtags}".strip(), "hashtags": hashtags, "synthetic": True,
        "story": {"topic": topic, "style": style, "language": language, "voice": voice, "quality": quality},
    })
    part.replace(final)
    for f in tmp.glob("seg_*.mp4"):
        f.unlink()
    _say(f"\nDone in {(time.time() - t0) / 60:.1f} min -> {final}")
    return final
