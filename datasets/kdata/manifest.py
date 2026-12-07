"""JSONL manifest read/write and phoneme labelling (spec: datasets/MANIFEST_SPEC.md)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Iterator

from . import text as ktext

REPO_ROOT = Path(__file__).resolve().parents[2]


def rel(path: Path) -> str:
    """Repo-root-relative POSIX path."""
    return Path(path).resolve().relative_to(REPO_ROOT).as_posix()


def resolve(audio: str) -> Path:
    return REPO_ROOT / audio


def read(path: str | Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write(path: str | Path, rows: Iterable[dict]) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class FrozenTestChanged(SystemExit):
    pass


def update_freeze(freeze_path: str | Path, manifest_path: str | Path, *, version: str | None = None,
                  note: str | None = None, extra: dict | None = None) -> dict:
    """Write/refresh a test_freeze.json. If the manifest or any audio hash differs from the
    existing freeze, a new `version` (and should be: prior notice to QA) is required."""
    freeze_path, manifest_path = Path(freeze_path), Path(manifest_path)
    rows = list(read(manifest_path))
    new = {"manifest": rel(manifest_path), "manifest_sha256": file_sha256(manifest_path),
           **(extra or {}),
           "files": {r["id"]: file_sha256(resolve(r["audio"])) for r in rows}}
    old = json.loads(freeze_path.read_text(encoding="utf-8")) if freeze_path.exists() else None
    if old is not None:
        unchanged = old.get("manifest_sha256") == new["manifest_sha256"] and old.get("files") == new["files"]
        if unchanged:
            return old
        if not version or version == old.get("version"):
            raise FrozenTestChanged(
                f"{freeze_path}: frozen test set changed (current version {old.get('version')}). "
                "Re-run with a new --test-version/--version and notify QA before committing.")
    new = {"version": version or "1.0", **new,
           "history": (old or {}).get("history", []) + [{"version": version or "1.0", "note": note,
                                                          "manifest_sha256": new["manifest_sha256"]}]}
    freeze_path.write_text(json.dumps(new, indent=1) + "\n", encoding="utf-8", newline="\n")
    return new


def add_labels(row: dict) -> dict:
    """Fill phonemes/kana/accent from row['text'] when G2P is available."""
    if not ktext.g2p_available() or not row.get("text"):
        return row
    try:
        row["phonemes"] = ktext.phonemes(row["text"])
        row["kana"] = ktext.kana(row["text"])
        row["accent"] = ktext.prosody_symbols(row["text"])
        row.setdefault("label_source", {})["phonemes"] = f"auto:{ktext.g2p_backend()}"
        row["label_source"]["accent"] = f"auto:{ktext.g2p_backend()}"
    except Exception as e:  # keep row, record failure
        row["phonemes"] = row["kana"] = row["accent"] = None
        row.setdefault("label_source", {})["g2p_error"] = repr(e)[:200]
    return row


def fix_vad(row: dict) -> dict:
    """Apply the edge-blip filter to an energy-VAD label made before it existed (idempotent)."""
    from . import quality as kq

    ls = row.get("label_source") or {}
    if str(ls.get("vad", "")).startswith("auto:energy") and row.get("vad"):  # filter is idempotent
        row["vad"] = kq.drop_edge_blips(row["vad"])
        ls["vad"] = "auto:energy+edge_blip_filter"
    return row


def relabel(path: str | Path) -> int:
    """Re-run G2P (and the VAD edge-blip filter) on an existing manifest in place.
    Returns rows labelled."""
    rows = list(read(path))
    n = 0
    for r in rows:
        fix_vad(r)
        add_labels(r)
        n += r.get("phonemes") is not None
    write(path, rows)
    return n


if __name__ == "__main__":  # python -m kdata.manifest <manifest.jsonl>...  (cwd: datasets/)
    import argparse

    ap = argparse.ArgumentParser(description="Re-run G2P on manifests in place")
    ap.add_argument("manifests", nargs="+")
    ap.add_argument("--version", default=None, help="new test version, required if a frozen test manifest changes")
    ap.add_argument("--note", default=None)
    a = ap.parse_args()
    for p in a.manifests:
        print(p, relabel(p), "rows labelled with", ktext.g2p_backend())
        fz = Path(p).resolve().parents[2] / "test_freeze.json"
        if Path(p).name == "test.jsonl" and fz.exists():
            update_freeze(fz, p, version=a.version, note=a.note,
                          extra={k: v for k, v in json.loads(fz.read_text(encoding="utf-8")).items()
                                 if k == "limit"})
