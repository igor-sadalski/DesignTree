#!/usr/bin/env python3
"""Serve the DesignTree viewer.

    python3 serve.py                 # http://localhost:8790/
    python3 serve.py --port 9000
    python3 serve.py --host 0.0.0.0  # reachable from other machines (default: this machine only)

Static files only: app/index.html, data/tree.json (the tree) and data/sweeps.json (the out-of-distribution sweeps).
The JSON files are sent gzip-compressed when the browser accepts it (tree.json: 6 MB -> 1.7 MB), compressed once
per file version and kept in memory. No dependencies beyond the Python standard library. The page loads React,
React Flow, KaTeX and highlight.js from a CDN, so the browser needs internet access.
"""
import argparse
import gzip
import hashlib
import http.server
import os
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP = ROOT / "app"
DATA = ROOT / "data"
JSON_FILES = {"/tree.json": DATA / "tree.json", "/sweeps.json": DATA / "sweeps.json"}
_GZ = {}            # path -> (mtime_ns, size, raw bytes, gzip bytes)
_GZ_LOCK = threading.Lock()


def load_json(p):
    """The file's bytes and their gzip form, compressed once per version (mtime + size)."""
    st = p.stat()
    with _GZ_LOCK:
        hit = _GZ.get(p)
        if hit and hit[0] == st.st_mtime_ns and hit[1] == st.st_size:
            return hit[2], hit[3]
        raw = p.read_bytes()
        gz = gzip.compress(raw, compresslevel=6, mtime=0)
        _GZ[p] = (st.st_mtime_ns, st.st_size, raw, gz)
        return raw, gz


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(APP), **k)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in JSON_FILES:
            return self.send_json(JSON_FILES[path])
        super().do_GET()

    def send_json(self, p):
        if not p.exists():
            self.send_error(404, f"{p.name} missing: see README.md")
            return
        st = p.stat()
        etag = '"' + hashlib.sha1(f"{st.st_mtime_ns}-{st.st_size}".encode()).hexdigest()[:16] + '"'
        if self.headers.get("If-None-Match") == etag:        # the page polls every 20 s; unchanged data -> 304
            self.send_response(304)
            self.send_header("ETag", etag)
            self.end_headers()
            return
        raw, gz = load_json(p)
        use_gz = "gzip" in self.headers.get("Accept-Encoding", "")
        body = gz if use_gz else raw
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        if use_gz:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Vary", "Accept-Encoding")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("ETag", etag)
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self):                                   # never cache the page itself: edits must show on reload
        if self.path.split("?")[0] not in JSON_FILES:
            self.send_header("Cache-Control", "no-cache, must-revalidate")
        super().end_headers()

    def log_message(self, *a):
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8790)))
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    print(f"DesignTree at http://{'localhost' if a.host == '127.0.0.1' else a.host}:{a.port}/   (Ctrl-C to stop)")
    http.server.ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
