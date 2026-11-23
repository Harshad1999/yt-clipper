"""clipper: long stream/VOD -> vertical shorts with captions, fully local and free."""
from __future__ import annotations

import argparse
import re
import shutil
import sys
import time
from pathlib import Path

from . import tools

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "work"
PRESETS = ROOT / "presets.json"


def _presets() -> dict:
    return tools.load_json(PRESETS) if PRESETS.exists() else {}


def _parse_cam(s: str) -> tuple[float, float, float, float]:
    vals = tuple(float(v) for v in s.split(","))
    if len(vals) != 4 or not all(0 <= v <= 1 for v in vals):
        raise SystemExit("--cam must be x,y,w,h as fractions 0-1 of the frame, e.g. 0.75,0.70,0.24,0.29")
    return vals  # type: ignore[return-value]


def _prepare(args) -> tuple[Path, dict]:
    """Download (or link) the source into work/<id>/ and return (dir, info)."""
    from . import download

    start, end = tools.parse_time(args.start), tools.parse_time(args.end)
    src = Path(args.source).expanduser()
    if src.exists():
        vid = "file-" + re.sub(r"[^A-Za-z0-9_-]", "_", src.stem)
        if src.resolve().is_relative_to(WORK.resolve()) and src.parent.name.startswith("live_"):
            vid = f"{src.parent.name}_{src.stem}"  # live batches: keep folders unique per stream
        info = {"title": args.meta_title or src.stem, "uploader": args.meta_uploader, "webpage_url": args.meta_url}
        d = WORK / vid
        d.mkdir(parents=True, exist_ok=True)
        video = d / "source.mp4"
        if not video.exists():
            if start is None and end is None and src.suffix.lower() == ".mp4":
                video.symlink_to(src.resolve())
            else:
                print("  cutting/remuxing local file")
                cmd = [tools.ffmpeg(), "-y"]
                if start is not None:
                    cmd += ["-ss", str(start)]
                if end is not None:
                    cmd += ["-to", str(end)]
                tools.run(cmd + ["-i", str(src), "-c", "copy", str(video)])
        return d, info

    print("[1/5] fetching video info")
    download.COOKIES_BROWSER = args.cookies_browser
    try:
        vid, info = download.video_info(args.source)
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"Error: {download.friendly(e)}") from None
    if start is not None or end is not None:
        vid += f"_{int(start or 0)}-{int(end) if end else 'end'}"
    d = WORK / vid
    d.mkdir(parents=True, exist_ok=True)
    tools.save_json(d / "info.json", {"title": info.get("title"), "url": args.source,
                                      "uploader": info.get("uploader"), "start": start, "end": end})
    print(f"  {info.get('title')!r} by {info.get('uploader')}")
    try:
        download.download_video(args.source, d / "source.mp4", start, end)
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"Error: {download.friendly(e)}") from None
    if not args.no_chat and not (d / "chat.json").exists():
        print("  downloading chat replay (Ctrl+C skips it)")
        try:
            times = download.download_chat(args.source, start, end)
        except KeyboardInterrupt:
            print("\n  chat skipped")
            times = []
        tools.save_json(d / "chat.json", times)
    return d, info


def cmd_run(args) -> None:
    tools.check_ffmpeg_has_subtitles()
    from . import captions, download, highlights, render, transcribe

    cam = None
    if args.preset:
        p = _presets().get(args.preset)
        if not p:
            raise SystemExit(f"No preset '{args.preset}'. Known: {', '.join(_presets()) or 'none'}")
        cam = tuple(p["cam"])
        args.layout = args.layout or "cam"
    if args.cam:
        cam = _parse_cam(args.cam)
        args.layout = args.layout or "cam"
    layout = args.layout or "blur"
    if layout in ("cam", "camsmall") and not cam:
        raise SystemExit(f"layout '{layout}' needs --cam x,y,w,h or --preset NAME")

    t0 = time.time()
    d, info = _prepare(args)
    video = d / "source.mp4"
    offset = tools.parse_time(args.start) or 0

    print("[2/5] audio")
    download.extract_audio(video, d / "audio.wav")

    print("[3/5] transcript")
    tr = transcribe.transcribe(d / "audio.wav", d / "transcript.json", args.model, args.language)

    print("[4/5] finding moments")
    chat = tools.load_json(d / "chat.json") if (d / "chat.json").exists() else []
    loud = highlights.audio_loudness(d / "audio.wav")
    scores = highlights.score(loud, chat, tr)
    moments = None
    if args.picker == "smart":
        from . import story
        try:
            moments = story.pick(tr, scores, count=args.count, min_len=args.min_len, max_len=args.max_len,
                                 model=args.llm)
            print(f"  AI editor picked {len(moments)} moments")
        except Exception as e:  # noqa: BLE001 - never lose a run because of the AI step
            print(f"  smart picker failed ({type(e).__name__}: {str(e)[:150]}); using the fast picker")
    if moments is None:
        moments = highlights.pick(scores, tr, count=args.count, min_len=args.min_len, max_len=args.max_len)
    tools.save_json(d / "highlights.json", moments)
    if not moments:
        print("  no stand-out moments found (stream may be too short or too flat)")
        _finish(args, d)
        return
    print(f"  {len(moments)} moments" + (" (using chat)" if chat else " (no chat data)"))

    print(f"[5/5] rendering ({layout} layout)")
    clips = d / "clips"
    clips.mkdir(exist_ok=True)
    for old in clips.glob("*.*"):  # clear previous unreviewed clips; kept/rejected subfolders stay
        old.unlink()
    words = [w for s in tr["segments"] for w in s.get("words", [])]
    tag = args.hashtags
    for i, m in enumerate(moments, 1):
        stamp = tools.fmt_time(m["start"] + offset)
        name = f"{i:02d}_{stamp.replace(':', '-')}"
        ass = clips / f"{name}.ass"
        captions.build_ass(words, m["start"], m["end"], render.caption_y(layout), ass)
        out = clips / f"{name}.mp4"
        part = clips / f"{name}.mp4.part"  # invisible to the dashboard until fully written
        print(f"  {i:2d}/{len(moments)}  {stamp}  {m['end'] - m['start']:.0f}s  score {m['score']}")
        try:
            render.render(video, m["start"], m["end"], ass, part, layout, cam)
        except RuntimeError as e:
            print(f"     render failed: {str(e)[-300:]}")
            part.unlink(missing_ok=True)
            continue
        finally:
            ass.unlink(missing_ok=True)
        text = highlights.clip_text(tr, m["start"], m["end"])
        hook = m.pop("title", None)  # AI editor's hook title, when the smart picker was used
        if not hook:
            peak_text = highlights.clip_text(tr, max(m["start"], m["peak"] - 4), min(m["end"], m["peak"] + 6)) or text
            hook = peak_text[:90].rsplit(" ", 1)[0] + "…" if len(peak_text) > 90 else peak_text
        tools.save_json(out.with_suffix(".json"), {
            **m, "at": stamp, "title": info.get("title"), "transcript": text,
            "caption": f"{hook} {tag}".strip(), "hook": hook, "hashtags": tag,
            "uploader": info.get("uploader"), "url": info.get("webpage_url") or info.get("url"),
        })
        part.replace(out)  # metadata first, then the video appears
    _finish(args, d)
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min -> {clips}")
    print("Review them in the dashboard:  uv run clipper app")


def _finish(args, d: Path) -> None:
    """Post-run cleanup, also on runs that found nothing (so long live sessions don't fill the disk)."""
    if args.delete_source_file:
        src = Path(args.source).expanduser()
        if src.is_file() and src.resolve().is_relative_to(WORK.resolve()):  # only files we recorded ourselves
            src.unlink()
            print("  deleted the recorded live batch")
    if args.cleanup:
        freed = free_space(d)
        print(f"  deleted the downloaded video and audio ({freed / 1e9:.2f} GB freed; clips kept)")
    if args.delete_source_file and not any((d / "clips").glob("**/*.mp4")):
        shutil.rmtree(d, ignore_errors=True)  # live batch with nothing worth clipping: leave no trace


def free_space(d: Path) -> int:
    """Delete the big source files of a stream folder, keep clips/transcript. Returns bytes freed."""
    freed = 0
    for f in [d / "audio.wav", *d.glob("source.*")]:
        if f.is_symlink():  # local file: only remove our link, never the user's original
            f.unlink()
        elif f.is_file():
            freed += f.stat().st_size
            f.unlink()
    return freed


def cmd_story(args) -> None:
    import uuid

    from . import storygen

    tools.check_ffmpeg_has_subtitles()
    d = WORK / f"story_{args.id or uuid.uuid4().hex[:8]}"
    d.mkdir(parents=True, exist_ok=True)
    kind = "AI explainer" if args.style in ("nature", "diagram") else "AI story"
    tools.save_json(d / "info.json", {"title": f"{kind}: {args.topic[:80]}", "url": None})
    try:
        storygen.make_story(args.topic, d, style=args.style, language=args.language, length=args.length,
                            voice=args.voice, quality=args.quality, hashtags=args.hashtags,
                            music_dir=ROOT / "music")
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"Error: {e}") from None


def cmd_app(args) -> None:
    from .app import serve

    tools.check_ffmpeg_has_subtitles()
    serve(ROOT, WORK, PRESETS, args.port, not args.no_browser)


def cmd_frame(args) -> None:
    """Save a still frame so you can measure where the facecam sits."""
    from . import render

    src = Path(args.source)
    if not src.exists():
        cands = [p for p in WORK.glob(f"*{args.source}*/source.mp4")]
        if not cands:
            raise SystemExit("Pass a local video file or (part of) a work/ folder name.")
        src = cands[0]
    out = Path(args.out).resolve()
    render.snapshot(src, tools.parse_time(args.at) or 0, out)
    w, h = tools.probe_size(src)
    print(f"Saved {out} ({w}x{h}).")
    print("Find the facecam box in pixels, then divide: x/w, y/h, width/w, height/h -> --cam x,y,w,h")


def cmd_preset(args) -> None:
    p = _presets()
    if args.action == "add":
        if not args.name or not args.cam:
            raise SystemExit("usage: clipper preset add NAME --cam x,y,w,h")
        p[args.name] = {"cam": list(_parse_cam(args.cam))}
        tools.save_json(PRESETS, p)
        print(f"Saved preset '{args.name}'")
    elif args.action == "rm":
        p.pop(args.name, None)
        tools.save_json(PRESETS, p)
    else:
        for k, v in p.items():
            print(f"{k:20s} cam={','.join(str(x) for x in v['cam'])}")
        if not p:
            print("No presets yet. Add one: clipper preset add NAME --cam x,y,w,h")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="clipper", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="make shorts from a YouTube/Twitch link or a local video")
    r.add_argument("source", help="URL or local video file")
    r.add_argument("--start", help="only use the stream from this time (e.g. 1:30:00)")
    r.add_argument("--end", help="...until this time (e.g. 3:00:00)")
    r.add_argument("--count", type=int, default=15, help="how many clips to make (default 15)")
    r.add_argument("--layout", choices=["blur", "crop", "cam", "camsmall"],
                   help="blur: full frame over blurred bg (default) | crop: centre crop | cam: facecam top + gameplay")
    r.add_argument("--cam", help="facecam box as fractions x,y,w,h (implies --layout cam)")
    r.add_argument("--preset", help="use a saved streamer preset (see: clipper preset)")
    r.add_argument("--min-len", type=float, default=20)
    r.add_argument("--max-len", type=float, default=55)
    r.add_argument("--language", help="force transcription language, e.g. en or hi (default: auto)")
    r.add_argument("--model", default="mlx-community/whisper-large-v3-turbo",
                   help="whisper model (faster/smaller: mlx-community/whisper-small-mlx)")
    r.add_argument("--no-chat", action="store_true", help="skip chat replay download")
    r.add_argument("--picker", choices=["smart", "fast"], default="smart",
                   help="smart: local AI reads the transcript for complete moments (default) | fast: loudness/chat only")
    r.add_argument("--llm", default="mlx-community/Qwen3-8B-4bit", help="local model for the smart picker")
    r.add_argument("--hashtags", default="#shorts #KadakClips")
    r.add_argument("--cookies-browser", choices=["chrome", "safari", "firefox", "brave", "edge", "arc"],
                   help="use this browser's YouTube login (fixes 'confirm you're not a bot')")
    r.add_argument("--delete-source-file", action="store_true", help=argparse.SUPPRESS)
    r.add_argument("--meta-title", help=argparse.SUPPRESS)
    r.add_argument("--meta-uploader", help=argparse.SUPPRESS)
    r.add_argument("--meta-url", help=argparse.SUPPRESS)
    r.add_argument("--cleanup", action="store_true",
                   help="delete the downloaded video + audio after clips are made (clips are kept)")
    r.set_defaults(fn=cmd_run)

    g = sub.add_parser("story", help="generate an AI story Short, or a science explainer (--style nature/diagram)")
    g.add_argument("topic")
    g.add_argument("--style", choices=["cartoon", "anime", "storybook", "nature", "diagram"], default="cartoon")
    g.add_argument("--language", choices=["en", "hi", "mr"], default="en")
    g.add_argument("--length", type=int, choices=[30, 45, 60], default=45)
    g.add_argument("--voice", choices=["female", "male"], default="female")
    g.add_argument("--quality", choices=["fast", "best"], default="fast")
    g.add_argument("--hashtags", default="#shorts #KadakClips #story")
    g.add_argument("--id", help=argparse.SUPPRESS)
    g.set_defaults(fn=cmd_story)

    for name, help_ in (("app", "open the dashboard (make, track and review clips)"),
                        ("review", "same as: app")):
        v = sub.add_parser(name, help=help_)
        v.add_argument("--port", type=int, default=8765)
        v.add_argument("--no-browser", action="store_true")
        v.set_defaults(fn=cmd_app)

    f = sub.add_parser("frame", help="save a still frame to measure the facecam position")
    f.add_argument("source", help="local video or work/ folder name")
    f.add_argument("--at", default="60")
    f.add_argument("--out", default="frame.png")
    f.set_defaults(fn=cmd_frame)

    p = sub.add_parser("preset", help="save facecam positions per streamer")
    p.add_argument("action", choices=["list", "add", "rm"], nargs="?", default="list")
    p.add_argument("name", nargs="?")
    p.add_argument("--cam")
    p.set_defaults(fn=cmd_preset)

    args = ap.parse_args(argv)
    try:
        args.fn(args)
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
