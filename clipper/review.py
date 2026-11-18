"""Tiny local review page: watch each clip, keep it or reject it."""
from __future__ import annotations

import json
import mimetypes
import shutil
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Clip Review</title>
<style>
:root{--bg:#0e0f12;--card:#181a20;--text:#eceef3;--muted:#8b90a0;--keep:#2fbf71;--rej:#e5484d;--line:#262933}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 -apple-system,system-ui,sans-serif}
header{padding:18px 20px;border-bottom:1px solid var(--line);display:flex;gap:16px;align-items:baseline;flex-wrap:wrap}
h1{font-size:18px;margin:0}.muted{color:var(--muted)}
.tabs button{background:none;border:1px solid var(--line);color:var(--text);padding:6px 12px;border-radius:999px;cursor:pointer;margin-right:6px}
.tabs button.on{background:var(--text);color:var(--bg)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:18px;padding:20px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;overflow:hidden;display:flex;flex-direction:column}
video{width:100%;aspect-ratio:9/16;background:#000;display:block}
.body{padding:12px;display:flex;flex-direction:column;gap:8px}
.meta{display:flex;justify-content:space-between;color:var(--muted);font-size:12px}
.title{font-size:13px;max-height:5.8em;overflow:auto}
.row{display:flex;gap:8px}.row button{flex:1;border:0;border-radius:8px;padding:9px;font-weight:600;cursor:pointer;color:#fff}
.k{background:var(--keep)}.r{background:var(--rej)}.c{background:#3a3f4d}
.empty{padding:60px 20px;text-align:center;color:var(--muted)}
</style></head><body>
<header><h1>Clip Review</h1><span class="muted" id="count"></span>
<div class="tabs"><button data-s="new" class="on">To review</button><button data-s="kept">Kept</button><button data-s="rejected">Rejected</button></div></header>
<div class="grid" id="grid"></div>
<script>
let state='new', clips=[];
const grid=document.getElementById('grid');
async function load(){clips=await (await fetch('/api/clips')).json();render();}
function render(){
  const list=clips.filter(c=>c.status===state);
  document.getElementById('count').textContent=clips.filter(c=>c.status==='new').length+' to review · '+clips.filter(c=>c.status==='kept').length+' kept';
  grid.innerHTML=list.length?'':'<div class="empty">Nothing here.</div>';
  for(const c of list){
    const el=document.createElement('div');el.className='card';
    el.innerHTML=`<video controls preload="metadata" src="/media/${encodeURI(c.path)}"></video>
    <div class="body"><div class="meta"><span class="src"></span><span>score ${c.score}</span></div>
    <div class="title"></div>
    <div class="row">${state!=='kept'?'<button class="k">Keep</button>':''}${state!=='rejected'?'<button class="r">Reject</button>':''}<button class="c">Copy caption</button></div></div>`;
    el.querySelector('.src').textContent=c.source+' · '+c.at;
    el.querySelector('.title').textContent=c.caption;
    const act=async s=>{await fetch('/api/move',{method:'POST',body:JSON.stringify({path:c.path,to:s})});load();};
    el.querySelector('.k')?.addEventListener('click',()=>act('kept'));
    el.querySelector('.r')?.addEventListener('click',()=>act('rejected'));
    el.querySelector('.c').addEventListener('click',e=>{navigator.clipboard.writeText(c.caption);e.target.textContent='Copied';});
    grid.appendChild(el);
  }
}
document.querySelectorAll('.tabs button').forEach(b=>b.onclick=()=>{document.querySelectorAll('.tabs button').forEach(x=>x.classList.remove('on'));b.classList.add('on');state=b.dataset.s;render();});
load();
</script></body></html>"""


def _clips(work: Path) -> list[dict]:
    out = []
    for mp4 in sorted(work.glob("*/clips/**/*.mp4")):
        rel = mp4.relative_to(work)
        status = mp4.parent.name if mp4.parent.name in ("kept", "rejected") else "new"
        meta_path = mp4.with_suffix(".json")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        out.append({
            "path": str(rel),
            "status": status,
            "source": meta.get("title") or rel.parts[0],
            "at": meta.get("at", ""),
            "score": meta.get("score", ""),
            "caption": meta.get("caption", ""),
        })
    return out


def serve(work: Path, port: int = 8765, open_browser: bool = True) -> None:
    work = work.resolve()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code: int, body: bytes, ctype: str = "application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _safe(self, rel: str) -> Path | None:
            p = (work / unquote(rel)).resolve()
            return p if p.is_relative_to(work) and p.is_file() else None

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/":
                return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            if path == "/api/clips":
                return self._send(200, json.dumps(_clips(work)).encode())
            if path.startswith("/media/"):
                f = self._safe(path[len("/media/"):])
                if f:
                    return self._stream(f)
            self._send(404, b"not found", "text/plain")

        def _stream(self, f: Path):
            # Range support is required for seeking (and for Safari to play at all).
            size = f.stat().st_size
            start, end = 0, size - 1
            rng = self.headers.get("Range", "")
            if rng.startswith("bytes="):
                a, _, b = rng[6:].split(",")[0].partition("-")
                if a:
                    start, end = int(a), (int(b) if b else end)
                elif b:
                    start = max(0, size - int(b))
                end = min(end, size - 1)
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:
                self.send_response(200)
            self.send_header("Content-Type", mimetypes.guess_type(f.name)[0] or "application/octet-stream")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            try:
                with f.open("rb") as fh:
                    fh.seek(start)
                    left = end - start + 1
                    while left > 0:
                        chunk = fh.read(min(1 << 20, left))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        left -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_POST(self):
            if urlparse(self.path).path != "/api/move":
                return self._send(404, b"{}")
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            f = self._safe(data.get("path", ""))
            to = data.get("to")
            if not f or to not in ("kept", "rejected"):
                return self._send(400, b'{"error":"bad request"}')
            clips_dir = f.parent.parent if f.parent.name in ("kept", "rejected") else f.parent
            dest = clips_dir / to
            dest.mkdir(exist_ok=True)
            for sib in (f, f.with_suffix(".json")):
                if sib.exists():
                    shutil.move(str(sib), str(dest / sib.name))
            self._send(200, b'{"ok":true}')

    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}/"
    print(f"Review page: {url}  (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
