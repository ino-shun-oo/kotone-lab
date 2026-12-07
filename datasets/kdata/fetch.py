"""Download dataset source files listed in a sources.json, with size/sha256 checks.

Usage:
    python datasets/kdata/fetch.py datasets/fleurs_ja/sources.json

sources.json format:
    {"dest": "downloads", "files": [{"url": ..., "path": ..., "size": int|null, "sha256": str|null}]}
`dest` is relative to the sources.json directory. Existing files that pass the
checks are skipped, so the command is safe to re-run. Standard library only.
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

CHUNK = 1 << 20


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def verify(path: Path, size: int | None, sha256: str | None) -> bool:
    if not path.exists():
        return False
    if size is not None and path.stat().st_size != size:
        return False
    if sha256 is not None and sha256_of(path) != sha256:
        return False
    return True


def download(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "kotone-data-fetch/0.1"})
    with urllib.request.urlopen(req, timeout=60) as r, tmp.open("wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            block = r.read(CHUNK)
            if not block:
                break
            f.write(block)
            done += len(block)
            if total and done % (64 * CHUNK) < CHUNK:
                print(f"  {path.name}: {done / total:6.1%}", flush=True)
    tmp.replace(path)


def main(sources_json: str) -> int:
    src = Path(sources_json)
    spec = json.loads(src.read_text(encoding="utf-8"))
    dest = src.parent / spec.get("dest", "downloads")
    failed = 0
    for item in spec["files"]:
        path = dest / item["path"]
        size, sha = item.get("size"), item.get("sha256")
        if verify(path, size, sha):
            print(f"ok (cached) {path}")
            continue
        print(f"get {item['url']}")
        download(item["url"], path)
        if verify(path, size, sha):
            print(f"ok {path}")
        else:
            print(f"FAILED check {path}", file=sys.stderr)
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
