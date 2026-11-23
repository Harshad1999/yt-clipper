"""Upload queue: kept clips go up to YouTube one at a time, each scheduled into the next free slot.

Uploads happen as soon as the dashboard is running and YouTube is connected. With the default
"schedule" mode each video is uploaded as scheduled (publishAt), so YouTube itself makes it public
later; the laptop only needs to be on while files upload.
"""
from __future__ import annotations

import json
import re
import threading
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path

from .youtube import NotConnected, QuotaError, YouTube

DEFAULT_SETTINGS = {
    "mode": "schedule",      # schedule | public | private
    "interval_min": 90,      # gap between scheduled publishes
    "daily_cap": 8,          # max publishes per day
    "window_start": 9,       # earliest hour to publish (local time)
    "window_end": 23,        # no publishes at or after this hour
    "auto_queue": True,      # tapping Keep adds the clip to the queue
    "category": "20",        # 20 Gaming, 24 Entertainment, 22 People & Blogs, 17 Sports
    "credit": True,          # add "Credit: <channel> <link>" to description
    "auto_delete": True,     # delete local files once a clip is uploaded to YouTube
    "delete_after_h": 1,     # ...this many hours after the upload finished (0 = right away)
}
EDITABLE = {"title", "description"}


def next_slot(taken: list[float], s: dict, now: float | None = None) -> float:
    """Next publish time (epoch) after `taken`, respecting interval, window and daily cap."""
    now = now or time.time()
    start_h, end_h = int(s["window_start"]), int(s["window_end"])
    interval = timedelta(minutes=max(5, int(s["interval_min"])))
    cand = datetime.fromtimestamp(now) + timedelta(minutes=20)  # YouTube needs publishAt in the future
    if taken:
        cand = max(cand, datetime.fromtimestamp(max(taken)) + interval)
    per_day: dict = {}
    for t in taken:
        d = datetime.fromtimestamp(t).date()
        per_day[d] = per_day.get(d, 0) + 1
    for _ in range(400):
        day_start = cand.replace(hour=start_h, minute=0, second=0, microsecond=0)
        if cand < day_start:
            cand = day_start
        if cand.hour >= end_h or per_day.get(cand.date(), 0) >= int(s["daily_cap"]):
            cand = (cand + timedelta(days=1)).replace(hour=start_h, minute=0, second=0, microsecond=0)
            continue
        return cand.timestamp()
    return cand.timestamp()


class UploadQueue:
    def __init__(self, work: Path, yt: YouTube):
        self.work = work
        self.yt = yt
        self.file = work / "uploads.json"
        self.settings_file = work / "upload_settings.json"
        self.lock = threading.Lock()
        self.items: list[dict] = json.loads(self.file.read_text()) if self.file.exists() else []
        self.settings = dict(DEFAULT_SETTINGS)
        if self.settings_file.exists():
            self.settings.update(json.loads(self.settings_file.read_text()))
        self.paused_until = 0.0
        self.pause_reason = ""
        for it in self.items:
            if it["status"] == "uploading":
                it["status"], it["progress"] = "waiting", 0
        threading.Thread(target=self._worker, daemon=True).start()

    def _save(self) -> None:
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.items, ensure_ascii=False, indent=1))
        tmp.replace(self.file)

    # ---------------- public API ----------------
    def state(self) -> dict:
        with self.lock:
            items = [{**it, "delete_at": self.delete_at(it)} for it in reversed(self.items)]
            return {"settings": self.settings, "items": items,
                    "paused_until": self.paused_until if self.paused_until > time.time() else 0,
                    "pause_reason": self.pause_reason if self.paused_until > time.time() else ""}

    def delete_at(self, it: dict) -> float | None:
        """When the local copy goes: YouTube already has the file once the upload finished (scheduled,
        private or public), and re-spacing / syncing only need the video id."""
        if not self.settings.get("auto_delete") or it.get("local_deleted"):
            return None
        if it["status"] not in ("scheduled", "published", "private") or not it.get("video_id"):
            return None  # waiting / uploading / failed / removed: the file is still needed (or gone)
        t = it.get("uploaded") or it.get("publish_at") or it.get("created")
        return None if t is None else t + float(self.settings.get("delete_after_h", 1)) * 3600

    def by_clip(self) -> dict:
        with self.lock:
            return {it["clip"]: {"status": it["status"], "video_id": it.get("video_id"),
                                 "delete_at": self.delete_at(it)} for it in self.items if not it.get("local_deleted")}

    def janitor(self, busy) -> list[str]:
        """Delete local copies of clips already uploaded to YouTube, then whole stream folders once
        nothing in them still needs you (no clips left to review or waiting to upload)."""
        import shutil

        now, removed = time.time(), []
        with self.lock:
            due = [it for it in self.items if not it.get("local_deleted") and (self.delete_at(it) or now + 1) <= now]
            for it in due:
                clip = self.work / it["clip"]
                for f in (clip, clip.with_suffix(".json")):
                    f.unlink(missing_ok=True)
                it["local_deleted"] = True
                removed.append(it["clip"])
            if due:
                self._save()
            done_folders = {it["clip"].split("/")[0] for it in self.items if it.get("local_deleted")}
            pending = {it["clip"].split("/")[0] for it in self.items if not it.get("local_deleted")}
        if busy():
            return removed
        for name in done_folders - pending:
            d = self.work / name
            clips = d / "clips"
            if not d.is_dir():
                continue
            left = [p for p in clips.glob("**/*.mp4") if p.parent.name != "rejected"] if clips.exists() else []
            if left or time.time() - d.stat().st_mtime < 600:
                continue  # still has clips to review/keep, or something touched it recently
            shutil.rmtree(d, ignore_errors=True)
            removed.append(name + "/")
        return removed

    def sync(self) -> int:
        """Make local state match YouTube (e.g. videos made public by hand in Studio, or deleted there)."""
        with self.lock:
            ids = [i["video_id"] for i in self.items if i.get("video_id") and i["status"] in ("scheduled", "published", "private")]
        if not ids or not self.yt.connected():
            return 0
        real = self.yt.statuses(ids)
        changed = 0
        with self.lock:
            for it in self.items:
                r = real.get(it.get("video_id") or "")
                if it.get("video_id") not in ids:
                    continue
                if r is None:
                    if it["status"] != "removed":
                        it["status"], it["error"], changed = "removed", "Deleted on YouTube", changed + 1
                    continue
                it["views"] = r["views"]
                if r["privacy"] == "public" and it["status"] != "published":
                    it["status"] = "published"  # keep "uploaded": the 24 h upload-limit timer depends on it
                    it["publish_at"] = r["published"] or it.get("publish_at")
                    changed += 1
                elif r["privacy"] == "private" and r["publish_at"] and abs((it.get("publish_at") or 0) - r["publish_at"]) > 60:
                    it["status"], it["publish_at"] = "scheduled", r["publish_at"]
                    changed += 1
                elif r["privacy"] == "private" and not r["publish_at"] and it["status"] != "private":
                    it["status"], changed = "private", changed + 1
            self._save()
        return changed

    def reschedule(self) -> dict:
        try:
            self.sync()
        except Exception:  # noqa: BLE001
            pass
        """Re-space every not-yet-public scheduled video using the current gap / daily cap / hours."""
        now = time.time()
        with self.lock:
            s = dict(self.settings)
            fixed = [i["publish_at"] for i in self.items
                     if i["publish_at"] and i["status"] in ("scheduled", "published") and i["publish_at"] <= now + 20 * 60]
            movable = sorted((i for i in self.items if i["status"] == "scheduled" and i.get("video_id")
                              and i["publish_at"] and i["publish_at"] > now + 20 * 60),
                             key=lambda i: (not i.get("priority"), i["publish_at"]))  # priority clips first
        moved, errors, taken = 0, [], list(fixed)
        for it in movable:
            slot = next_slot(taken, s, now)
            taken.append(slot)
            if abs(slot - it["publish_at"]) < 60:
                continue
            try:
                self.yt.set_publish_at(it["video_id"], slot)
            except NotConnected:
                raise
            except Exception as e:  # noqa: BLE001
                errors.append(f"{it['title'][:40]}: {str(e)[:120]}")
                taken[-1] = it["publish_at"]
                continue
            with self.lock:
                it["publish_at"] = slot
                self._save()
            moved += 1
        return {"moved": moved, "checked": len(movable), "errors": errors}

    def prioritize(self, ids: list[str]) -> int:
        """Move these waiting items to the front of the upload line (in the given order) and mark them
        priority, so a later re-space gives them the earliest publish slots."""
        with self.lock:
            pick = [i for k in ids for i in self.items if i["id"] == k and i["status"] in ("waiting", "failed")]
            for it in pick:
                self.items.remove(it)
                it["priority"] = True
            first_waiting = next((n for n, i in enumerate(self.items) if i["status"] in ("waiting", "failed")),
                                 len(self.items))
            self.items[first_waiting:first_waiting] = pick
            self._save()
            return len(pick)

    def resume(self) -> None:
        with self.lock:
            self.paused_until = 0.0
            self.pause_reason = ""

    def update_settings(self, data: dict) -> dict:
        s = dict(self.settings)
        if data.get("mode") in ("schedule", "public", "private"):
            s["mode"] = data["mode"]
        for k, lo, hi in (("interval_min", 5, 1440), ("daily_cap", 1, 100), ("window_start", 0, 23), ("window_end", 1, 24)):
            if k in data:
                try:
                    s[k] = max(lo, min(hi, int(data[k])))
                except (TypeError, ValueError):
                    raise ValueError(f"{k} must be a number") from None
        if s["window_end"] <= s["window_start"]:
            raise ValueError("The posting window must end after it starts.")
        for k in ("auto_queue", "credit"):
            if k in data:
                s[k] = bool(data[k])
        if "auto_delete" in data:
            s["auto_delete"] = bool(data["auto_delete"])
        if "delete_after_h" in data:
            try:
                s["delete_after_h"] = max(0.0, min(24 * 30, float(data["delete_after_h"])))
            except (TypeError, ValueError):
                raise ValueError("Delete delay must be a number of hours.") from None
        if str(data.get("category", s["category"])) in ("20", "24", "22", "17", "23", "10"):
            s["category"] = str(data.get("category", s["category"]))
        with self.lock:
            self.settings = s
            self.settings_file.write_text(json.dumps(s, indent=1))
        return s

    def add(self, clip_rel: str) -> dict:
        clip = self.work / clip_rel
        meta_file = clip.with_suffix(".json")
        meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
        hook = (meta.get("hook") or meta.get("caption") or "").split(" #")[0].strip()
        if not hook or re.fullmatch(r"\d+_[\d-]+", hook):  # never use a file name as a title
            words = (meta.get("transcript") or "").split()
            hook = " ".join(words[:10]) + ("…" if len(words) > 10 else "")
        hook = hook or (meta.get("title") or "Clip")
        hashtags = [w for w in (meta.get("hashtags") or "#shorts").split() if w.startswith("#")]
        title = hook if len(hook) <= 88 else hook[:87].rsplit(" ", 1)[0] + "…"
        if "#shorts" not in title.lower():
            title = f"{title} #shorts"
        desc = f"{hook}\n\n{' '.join(hashtags)}".strip()
        if self.settings["credit"] and (meta.get("uploader") or meta.get("url")):
            desc += f"\n\nCredit: {meta.get('uploader') or ''} {meta.get('url') or ''}".rstrip()
        item = {
            "id": uuid.uuid4().hex[:8], "clip": clip_rel, "title": title, "description": desc,
            "tags": [h.lstrip("#") for h in hashtags][:15], "status": "waiting", "progress": 0,
            "publish_at": None, "video_id": None, "error": "", "created": time.time(),
            "synthetic": bool(meta.get("synthetic")),
        }
        with self.lock:
            if any(it["clip"] == clip_rel and it["status"] != "failed" for it in self.items):
                raise ValueError("This clip is already in the upload queue.")
            self.items = [it for it in self.items if it["clip"] != clip_rel]  # drop old failed attempts
            self.items.append(item)
            self._save()
        return item

    def clip_moved(self, old_rel: str, new_rel: str | None) -> None:
        """Keep the queue in sync when a clip is moved between to-review/kept/rejected."""
        with self.lock:
            for it in list(self.items):
                if it["clip"] != old_rel:
                    continue
                if it["status"] in ("waiting", "failed"):
                    self.items.remove(it)
                elif new_rel:
                    it["clip"] = new_rel
            self._save()

    def edit(self, item_id: str, data: dict) -> None:
        with self.lock:
            it = next((i for i in self.items if i["id"] == item_id), None)
            if not it:
                raise ValueError("Not found.")
            if data.get("remove"):
                if it["status"] == "uploading":
                    raise ValueError("It's uploading right now; try again in a moment.")
                self.items.remove(it)
            elif data.get("retry"):
                it["status"], it["error"], it["progress"] = "waiting", "", 0
                self.paused_until = 0
            else:
                if it["status"] not in ("waiting", "failed"):
                    raise ValueError("Already uploaded; edit it in YouTube Studio.")
                for k in EDITABLE & data.keys():
                    v = str(data[k]).strip()
                    if k == "title" and not v:
                        raise ValueError("Title can't be empty.")
                    it[k] = v[:100] if k == "title" else v[:4900]
            self._save()

    # ---------------- worker ----------------
    def _next(self) -> dict | None:
        with self.lock:
            return next((i for i in self.items if i["status"] == "waiting"), None)

    def _worker(self) -> None:
        while True:
            time.sleep(3)
            if self.paused_until > time.time() or not self.yt.connected():
                continue
            it = self._next()
            if not it:
                continue
            path = self.work / it["clip"]
            if not path.exists():
                with self.lock:
                    it["status"], it["error"] = "failed", "Clip file is missing."
                    self._save()
                continue
            with self.lock:
                s = dict(self.settings)
                publish_at = None
                if s["mode"] == "schedule":
                    taken = [i["publish_at"] for i in self.items
                             if i["publish_at"] and i["status"] in ("scheduled", "published", "uploading")]
                    publish_at = next_slot(taken, s)
                it["status"], it["progress"], it["error"], it["publish_at"] = "uploading", 0, "", publish_at
                self._save()

            def prog(p, it=it):
                it["progress"] = round(p, 3)

            try:
                vid = self.yt.upload(path, it["title"], it["description"], it["tags"], s["category"],
                                     "private" if s["mode"] == "private" else "public", publish_at, prog,
                                     synthetic=it.get("synthetic", False))
            except QuotaError as e:
                with self.lock:
                    it["status"], it["publish_at"], it["error"] = "waiting", None, str(e)
                    now = time.time()
                    recent = [i["uploaded"] for i in self.items if i.get("uploaded") and i["uploaded"] > now - 86400]
                    if "uploadLimitExceeded" in str(e) and recent:
                        # YouTube's per-channel limit is a rolling 24 h window: retry when the oldest recent
                        # upload drops out of it, instead of guessing.
                        self.paused_until = max(now + 15 * 60, min(recent) + 86400 + 5 * 60)
                        when = datetime.fromtimestamp(self.paused_until).strftime("%a %H:%M")
                        self.pause_reason = (f"YouTube's daily upload limit for this channel is reached "
                                             f"({len(recent)} uploads in the last 24 h). Next try {when}, when the "
                                             f"oldest of those leaves YouTube's 24-hour window.")
                    else:
                        self.paused_until = now + 6 * 3600
                        self.pause_reason = f"{e} Uploads paused for 6 hours."
                    self._save()
                continue
            except NotConnected as e:
                with self.lock:
                    it["status"], it["publish_at"], it["error"] = "waiting", None, str(e)
                    self._save()
                continue
            except Exception as e:  # noqa: BLE001
                with self.lock:
                    it["status"], it["publish_at"], it["error"] = "failed", None, str(e)[:300]
                    self._save()
                continue
            with self.lock:
                it["video_id"], it["progress"] = vid, 1
                it["status"] = "scheduled" if publish_at else ("private" if s["mode"] == "private" else "published")
                it["uploaded"] = time.time()
                self._save()
