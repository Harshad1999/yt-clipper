"""Smart moment picker: a local LLM reads the transcript and picks self-contained moments.

Audio loudness / chat spikes / hype words are still computed (highlights.score) and are passed
to the model as hints, because in gaming streams the best moments are often on screen.
"""
from __future__ import annotations

import json
import re
import time

import numpy as np

DEFAULT_LLM = "mlx-community/Qwen3-8B-4bit"
WINDOW = 240      # seconds of transcript per LLM call
OVERLAP = 45      # so a moment on a window edge isn't cut in half
LEAD, TAIL = 0.3, 0.8  # small padding: breath before, reaction after

SYSTEM = """You are an expert YouTube Shorts editor. You receive a timestamped transcript chunk from a livestream or video (it may be in Hindi/Hinglish, Marathi, English, or a mix).
Each line is: [id] mm:ss text. Lines ending with 🔥 had loud reactions or chat spikes (something exciting may have happened on screen).

Find moments that work as a STANDALONE Short of {min_len}-{max_len} seconds (use the timestamps to check the length).
A good Short:
- has a hook in the first seconds and a clear payoff: a funny line, fail, win, shock, rage, clutch play, roast, strong opinion, complete mini-story or useful tip
- makes sense to someone who has NOT watched the stream
- starts at the beginning of a thought and ends right after the payoff or reaction
Reject: filler, reading chat or donations, greetings, talk about the stream setup, incomplete thoughts, moments that need earlier context.

Be a strict judge. Score 1-10 for how likely the Short goes viral: most ordinary moments are 4-6, give 8+ only to a clear standout, 10 almost never.

Reply with ONLY a JSON array, no other text. Each item:
{{"start": <first line id>, "end": <last line id>, "title": "<catchy hook title, max 60 characters>", "why": "<max 12 words, in English>", "score": <1-10>}}
Title language: if the speaker talks Hindi/Hinglish or Marathi, write the title in that language using ENGLISH letters (e.g. Hindi: "Bhai ne seedha goli chala di 😂", Marathi: "Bhau ne direct goli maarli 😂"), never Devanagari. Otherwise use the speaker's language.
Emojis are optional: use at most one, and only if it matches the mood (😂 only for something actually funny, never for serious, sad or motivational moments).
At most 3 items. Reply [] if nothing is good enough."""


def sentences(transcript: dict, max_words: int = 28) -> list[dict]:
    """Split word timestamps into sentence-ish units (punctuation, pauses, or length)."""
    words = [w for s in transcript["segments"] for w in s.get("words", [])]
    if not words:  # no word timestamps: fall back to segments
        return [{"start": s["start"], "end": s["end"], "text": s["text"]} for s in transcript["segments"]]
    out, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        end_punct = re.search(r"[.?!।…]$", w["word"])
        pause = nxt is not None and nxt["start"] - w["end"] > 1.2
        if nxt is None or end_punct or pause or len(cur) >= max_words:
            out.append({"start": cur[0]["start"], "end": cur[-1]["end"],
                        "text": " ".join(x["word"] for x in cur).strip()})
            cur = []
    return out


def _mmss(t: float) -> str:
    t = int(t)
    return f"{t // 60:02d}:{t % 60:02d}" if t < 3600 else f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}"


def _windows(sents: list[dict]) -> list[tuple[int, int]]:
    if not sents:
        return []
    wins, i = [], 0
    while i < len(sents):
        t0 = sents[i]["start"]
        j = i
        while j + 1 < len(sents) and sents[j + 1]["end"] - t0 <= WINDOW:
            j += 1
        wins.append((i, j))
        if j + 1 >= len(sents):
            break
        # next window starts OVERLAP seconds before this one ends
        k = j
        while k > i + 1 and sents[j]["end"] - sents[k]["start"] < OVERLAP:
            k -= 1
        i = max(i + 1, k)
    return wins


def _parse(text: str) -> list[dict]:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    a, b = text.find("["), text.rfind("]")
    if a < 0 or b <= a:
        return []
    try:
        data = json.loads(text[a:b + 1])
    except json.JSONDecodeError:
        # tolerate trailing commas
        try:
            data = json.loads(re.sub(r",\s*([\]}])", r"\1", text[a:b + 1]))
        except json.JSONDecodeError:
            return []
    return [d for d in data if isinstance(d, dict)]


class _LLM:
    def __init__(self, repo: str):
        from mlx_lm import load

        print(f"  loading {repo} (first run downloads ~5 GB)")
        self.model, self.tok = load(repo)

    def ask(self, system: str, user: str, max_tokens: int = 450) -> str:
        from mlx_lm import generate

        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        try:
            prompt = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                                  enable_thinking=False)
        except TypeError:
            prompt = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        return generate(self.model, self.tok, prompt=prompt, max_tokens=max_tokens, verbose=False)


def pick(transcript: dict, scores: dict[str, np.ndarray], count: int = 15, min_len: float = 20,
         max_len: float = 55, model: str = DEFAULT_LLM) -> list[dict]:
    sents = sentences(transcript)
    if not sents:
        return []
    total = scores["total"]
    n = len(total)

    def excite(a: float, b: float) -> float:
        lo, hi = max(0, int(a)), min(n, max(int(a) + 1, int(b) + 1))
        return float(total[lo:hi].max()) if hi > lo else 0.0

    for s in sents:
        s["ex"] = excite(s["start"], s["end"])

    llm = _LLM(model)
    system = SYSTEM.format(min_len=int(min_len), max_len=int(max_len))
    wins = _windows(sents)
    cands: list[dict] = []
    for w, (i, j) in enumerate(wins, 1):
        print(f"  reading part {w}/{len(wins)} ({_mmss(sents[i]['start'])}–{_mmss(sents[j]['end'])})", flush=True)
        lines = []
        for k in range(i, j + 1):
            s = sents[k]
            fire = " 🔥🔥" if s["ex"] >= 3 else " 🔥" if s["ex"] >= 1.5 else ""
            lines.append(f"[{k}] {_mmss(s['start'])} {s['text']}{fire}")
        t0 = time.time()
        try:
            out = llm.ask(system, "\n".join(lines))
            print(f"    {time.time() - t0:.0f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"    model error: {e}")
            continue
        for c in _parse(out):
            m = _validate(c, sents, i, j, min_len, max_len, n)
            if m:
                cands.append(m)

    # rank: mostly the editor's judgement, plus the excitement signal
    for c in cands:
        c["ex"] = excite(c["start"], c["end"])
        c["rank"] = 0.75 * c["llm_score"] / 10 + 0.25 * min(1.0, max(0.0, c["ex"]) / 4)
    cands.sort(key=lambda c: -c["rank"])
    chosen: list[dict] = []
    for c in cands:
        if len(chosen) >= count:
            break
        if any(min(c["end"], o["end"]) - max(c["start"], o["start"]) > 0.3 * (c["end"] - c["start"]) for o in chosen):
            continue
        lo, hi = int(c["start"]), max(int(c["start"]) + 1, int(c["end"]))
        peak = lo + int(np.argmax(total[lo:min(hi, n)])) if hi <= n and hi > lo else lo
        if re.search(r"[\u0900-\u097F]", c["title"]):  # Devanagari slipped through: romanise it
            try:
                fixed = llm.ask("Rewrite this YouTube Shorts title in the same language (Hindi/Marathi) using only English (Latin) letters. "
                                "Keep it catchy, max 60 characters, keep emojis. Reply with the title only.",
                                c["title"], max_tokens=60)
                fixed = re.sub(r"<think>.*?</think>", "", fixed, flags=re.S).strip().strip('"').splitlines()[0]
                if fixed and not re.search(r"[\u0900-\u097F]", fixed):
                    c["title"] = fixed[:80]
            except Exception:  # noqa: BLE001
                pass
        chosen.append({
            "start": round(c["start"], 2), "end": round(c["end"], 2), "peak": peak,
            "score": round(c["rank"] * 10, 1), "title": c["title"], "reason": c["why"],
            "why": {"editor": c["llm_score"], "excitement": round(c["ex"], 2)},
        })
    return chosen


def _validate(c: dict, sents: list[dict], lo_id: int, hi_id: int, min_len: float, max_len: float,
              n: int) -> dict | None:
    try:
        a, b = int(c["start"]), int(c["end"])
        score = float(c.get("score", 5))
    except (KeyError, TypeError, ValueError):
        return None
    if a > b:
        a, b = b, a
    if a < lo_id or b > hi_id or score < 4:
        return None
    dur = lambda x, y: sents[y]["end"] - sents[x]["start"]  # noqa: E731
    # too long: drop sentences from the end (keep the setup), never below the start
    while b > a and dur(a, b) > max_len:
        b -= 1
    if dur(a, b) > max_len:
        return None
    # too short: extend forward a little (the reaction usually comes after)
    while dur(a, b) < min_len and b + 1 < len(sents) and dur(a, b + 1) <= max_len and b + 1 <= hi_id + 3:
        b += 1
    if dur(a, b) < min_len * 0.75:
        return None
    title = str(c.get("title") or "").strip().strip('"')[:80]
    if not title:
        return None
    return {
        "start": max(0.0, sents[a]["start"] - LEAD),
        "end": min(float(n), sents[b]["end"] + TAIL),
        "llm_score": max(1.0, min(10.0, score)),
        "title": title,
        "why": str(c.get("why") or "")[:200],
    }
