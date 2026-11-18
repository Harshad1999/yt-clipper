# yt-clipper

Free, local tool that turns a long YouTube/Twitch stream into vertical shorts with
word-by-word captions. Nothing is uploaded anywhere, and there are no paid APIs.

```
link ──► download (yt-dlp) ──► transcribe (Whisper, on your Mac)
                                  │
            chat replay ──────────┤
            audio loudness ───────┼──► score every second ──► top moments
            hype words ───────────┘
                                                   │
                         9:16 render + captions (ffmpeg) ──► review page ──► you upload
```

## One-time setup

```bash
brew install uv ffmpeg-full      # ffmpeg-full is needed to burn in captions
cd yt-clipper && uv sync
```

The first run downloads the Whisper model (~1.6 GB).

## Dashboard (easiest)

```bash
cd ~/Desktop/projects/yt-clipper
uv run clipper app
```

Opens http://127.0.0.1:8765 in your browser. Paste a link, click **Make clips**,
watch progress under **Jobs**, then keep/reject/download clips below. Keep the
Terminal window open while you use it. You can queue several links; they run one
after another.

## YouTube auto-upload

In the dashboard's **YouTube** card, follow the one-time setup (free Google Cloud
project + YouTube Data API + a "Desktop app" OAuth client), choose the downloaded
JSON file, then click **Connect YouTube**.

After that, tapping **Keep** on a clip queues it. Each clip uploads right away and is
scheduled with YouTube (gap, max per day, posting hours are in the card), so YouTube
publishes it later even if the laptop is off. Titles can be edited while queued.
Credentials live in `secrets/` (git-ignored). While the Google app is in "testing"
mode, you may need to reconnect about once a week.

## Command line

```bash
# a VOD (YouTube or Twitch). For long streams, do a 1-2 hour section at a time.
uv run clipper run "https://www.twitch.tv/videos/123456789" --start 1:00:00 --end 2:30:00

# a local file
uv run clipper run ~/Downloads/stream.mp4

# then review in the dashboard
uv run clipper app
```

Clips land in `work/<video>/clips/`. Kept ones move to `clips/kept/`.

### Useful flags

| flag | what it does |
|---|---|
| `--count 20` | number of clips (default 15) |
| `--layout blur` | full frame over a blurred background (default, works for anything) |
| `--layout crop` | centre crop, fills the screen, loses the sides |
| `--cam x,y,w,h` | facecam on top, gameplay below. Fractions of the frame (see below) |
| `--preset NAME` | use a saved facecam position |
| `--language hi` | force Hindi (default auto-detect) |
| `--model mlx-community/whisper-small-mlx` | ~3x faster transcription, slightly worse captions |
| `--no-chat` | skip chat replay (faster; chat helps pick better moments) |
| `--min-len 20 --max-len 55` | clip length in seconds |
| `--hashtags "#GTA6 #shorts"` | appended to the suggested caption |

### Facecam layout

```bash
uv run clipper frame work/<video-folder> --at 10:00 --out frame.png
```

Open `frame.png`, note the facecam box in pixels, then divide by the frame size.
Example: on 1920x1080, a cam at x=1440, y=760, 480x320 is
`--cam 0.75,0.70,0.25,0.30`. Save it once per streamer:

```bash
uv run clipper preset add streamername --cam 0.75,0.70,0.25,0.30
uv run clipper run <link> --preset streamername
```

Re-running the same link reuses the download and transcript, so trying a different
layout or clip count only takes the render time.

## Speed (Apple Silicon, rough)

- Transcription with large-v3-turbo: roughly 10-20x real time, so a 1-hour section takes 3-6 minutes.
- Rendering: about 5-10 seconds per clip with the hardware encoder.

## Rules

Only clip streamers who allow it, follow their clipping rules, and credit them in
the caption. Reposting without permission can get your channel copyright strikes.
