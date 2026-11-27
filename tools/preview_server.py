#!/usr/bin/env python3
"""Tiny read-only gallery for generated PNGs (and logs) over SSH.

Offline dev tool only: it is not part of the build, the tests, or the runtime.
Run it by hand when you need to look at `kokorin/outputs/` from another machine:

    python3 tools/preview_server.py --port 8000
    # then, from your laptop:
    ssh -N -L 8000:127.0.0.1:8000 <user>@<host>
    # and open http://127.0.0.1:8000

Only files inside the served directory are reachable; there is no upload,
no write path, and no directory listing outside it.
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import mimetypes
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import quote, unquote, urlparse

TEXT_SUFFIXES = {".log", ".txt", ".md", ".json"}


def human_size(num: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if num < 1024 or unit == "GB":
            return f"{num:.1f} {unit}" if unit != "B" else f"{num} B"
        num /= 1024.0
    return f"{num:.1f} GB"


def safe_join(root: str, name: str) -> str | None:
    """Resolve `name` inside `root`, or None if it escapes."""
    candidate = os.path.realpath(os.path.join(root, name))
    root_real = os.path.realpath(root)
    if candidate == root_real or candidate.startswith(root_real + os.sep):
        return candidate if os.path.isfile(candidate) else None
    return None


def render_index(root: str) -> str:
    entries = []
    for name in os.listdir(root):
        path = os.path.join(root, name)
        if not os.path.isfile(path):
            continue
        if not name.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
            continue
        stat = os.stat(path)
        entries.append(
            (
                stat.st_mtime,
                name,
                stat.st_size,
            )
        )
    entries.sort(key=lambda item: item[0], reverse=True)

    logs = sorted(
        name
        for name in os.listdir(root)
        if os.path.isfile(os.path.join(root, name))
        and os.path.splitext(name)[1].lower() in TEXT_SUFFIXES
    )

    cards = []
    for mtime, name, size in entries:
        stamp = dt.datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S")
        href = "/img/" + quote(name)
        cards.append(
            f"""
      <figure class="card">
        <a href="{href}" target="_blank">
          <img src="{href}" alt="{html.escape(name)}" loading="lazy">
        </a>
        <figcaption>
          <code>{html.escape(name)}</code><br>
          <span class="meta">{stamp} &middot; {human_size(size)}</span><br>
          <a class="raw" href="{href}" target="_blank">mở ảnh gốc</a>
        </figcaption>
      </figure>"""
        )

    log_links = "".join(
        f'<li><a href="/log/{quote(name)}" target="_blank">{html.escape(name)}</a></li>'
        for name in logs
    )

    return f"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>kokorin outputs</title>
<style>
  :root {{ color-scheme: dark; }}
  body {{ margin: 0; padding: 24px; background: #14161a; color: #e6e8eb;
         font: 14px/1.5 system-ui, sans-serif; }}
  h1 {{ font-size: 18px; margin: 0 0 4px; }}
  .sub {{ color: #8b93a1; margin-bottom: 20px; }}
  .grid {{ display: grid; gap: 18px;
           grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); }}
  .card {{ margin: 0; background: #1c1f26; border: 1px solid #2a2f39;
           border-radius: 10px; overflow: hidden; }}
  .card img {{ width: 100%; height: auto; display: block; background: #0d0f12; }}
  figcaption {{ padding: 10px 12px; }}
  code {{ font-size: 12px; color: #b7c0cd; word-break: break-all; }}
  .meta {{ color: #8b93a1; font-size: 12px; }}
  .raw {{ color: #6ea8fe; font-size: 12px; }}
  a {{ color: #6ea8fe; text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  ul {{ padding-left: 18px; }}
</style>
</head>
<body>
  <h1>kokorin outputs</h1>
  <div class="sub">{html.escape(os.path.abspath(root))} &middot; {len(entries)} ảnh &middot; tự cập nhật khi tải lại trang</div>
  <div class="grid">{''.join(cards)}
  </div>
  {f'<h2 style="font-size:15px;margin-top:28px">Log</h2><ul>{log_links}</ul>' if log_links else ''}
</body>
</html>
"""


def make_handler(root: str):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # keep the terminal quiet
            pass

        def _send(self, body: bytes, content_type: str, status: int = 200):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802 - stdlib naming
            path = unquote(urlparse(self.path).path)

            if path in ("/", "/index.html"):
                page = render_index(root).encode("utf-8")
                self._send(page, "text/html; charset=utf-8")
                return

            for prefix in ("/img/", "/log/"):
                if path.startswith(prefix):
                    name = path[len(prefix):]
                    target = safe_join(root, name)
                    if target is None:
                        self._send(b"not found", "text/plain; charset=utf-8", 404)
                        return
                    ctype = (
                        mimetypes.guess_type(target)[0]
                        or "application/octet-stream"
                    )
                    if ctype.startswith("text/"):
                        ctype += "; charset=utf-8"
                    with open(target, "rb") as handle:
                        self._send(handle.read(), ctype)
                    return

            self._send(b"not found", "text/plain; charset=utf-8", 404)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", default="kokorin/outputs", help="directory to serve")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--bind", default="0.0.0.0")
    args = parser.parse_args()

    root = os.path.abspath(args.dir)
    if not os.path.isdir(root):
        raise SystemExit(f"not a directory: {root}")

    server = ThreadingHTTPServer((args.bind, args.port), make_handler(root))
    print(f"serving {root} on http://{args.bind}:{args.port}", flush=True)
    print("ssh -N -L 8000:127.0.0.1:8000 <user>@<host>", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
