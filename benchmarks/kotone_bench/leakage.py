"""Data leakage checks on JSONL manifests.

Manifest line (JSONL), provisional common spec:
  {"id": str, "audio": relative path, "split": "train"|"dev"|"test"|"holdout",
   "speaker": str, "text": str, "sha256": hex (optional), "duration": float (optional)}

Checks: required fields, duplicate ids, speaker overlap across splits, exact text overlap
(normalized), near-duplicate text (char 3-gram Jaccard), audio hash mismatches / missing files,
and the manifest's own SHA-256 (record it in the experiment record).
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from .normalize import normalize_text

REQUIRED = ("id", "audio", "split")
EVAL_SPLITS = ("dev", "test", "holdout")


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def load_manifest(path: str | Path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{ln}: invalid JSON: {exc}") from exc
    return out


def verify_freeze(freeze_path: str | Path, root: str | Path) -> dict:
    """Check a frozen test list {"manifest", "manifest_sha256", "files": {id: sha256}} against disk."""
    root = Path(root)
    fz = json.loads(Path(freeze_path).read_text(encoding="utf-8"))
    man = root / fz["manifest"]
    out = {"version": fz.get("version"), "manifest_sha256": fz.get("manifest_sha256"),
           "manifest_sha256_ok": None, "n_frozen": len(fz.get("files", {})), "missing_ids": [],
           "extra_ids": [], "hash_mismatch": [], "missing_audio": []}
    if man.is_file():
        out["manifest_sha256_ok"] = sha256_file(man) == fz.get("manifest_sha256")
        entries = {e["id"]: e for e in load_manifest(man)}
        out["missing_ids"] = sorted(set(fz["files"]) - set(entries))
        out["extra_ids"] = sorted(set(entries) - set(fz["files"]))
        for i, h in fz["files"].items():
            e = entries.get(i)
            if e is None:
                continue
            p = root / e["audio"]
            if not p.is_file():
                out["missing_audio"].append(i)
            elif sha256_file(p) != h:
                out["hash_mismatch"].append(i)
    bad = (out["manifest_sha256_ok"] is not True or out["missing_ids"] or out["extra_ids"]
           or out["hash_mismatch"] or out["missing_audio"])
    out["verdict"] = "FAIL" if bad else "PASS"
    return out


def _ngrams(s: str, n: int = 3) -> set[str]:
    return {s[i:i + n] for i in range(max(1, len(s) - n + 1))} if s else set()


def check(entries: list[dict], audio_root: str | Path | None = None, verify_hash: bool = False,
          near_dup_threshold: float = 0.8, manifest_path: str | Path | None = None) -> dict:
    problems: dict[str, list] = defaultdict(list)
    for k, e in enumerate(entries):
        miss = [f for f in REQUIRED if f not in e]
        if miss:
            problems["missing_fields"].append({"line": k + 1, "fields": miss})

    ids = defaultdict(int)
    for e in entries:
        ids[e.get("id")] += 1
    problems["duplicate_ids"] = [i for i, c in ids.items() if c > 1]

    by_split: dict[str, list[dict]] = defaultdict(list)
    for e in entries:
        by_split[e.get("split")].append(e)

    spk = {s: {e["speaker"] for e in es if e.get("speaker")} for s, es in by_split.items()}
    for a, b in combinations(sorted(by_split, key=str), 2):
        inter = spk.get(a, set()) & spk.get(b, set())
        if inter:
            problems["speaker_overlap"].append({"splits": [a, b], "n": len(inter),
                                                "examples": sorted(inter)[:5]})

    norm = {s: {} for s in by_split}
    for s, es in by_split.items():
        for e in es:
            t = normalize_text(e.get("text", ""))
            if t:
                norm[s].setdefault(t, e["id"] if "id" in e else None)
    for a, b in combinations(sorted(by_split, key=str), 2):
        inter = set(norm[a]) & set(norm[b])
        if inter:
            problems["text_overlap"].append({"splits": [a, b], "n": len(inter)})

    # near duplicates: evaluation splits vs train, via inverted 3-gram index
    train_texts = list(norm.get("train", {}).keys())
    index = defaultdict(set)
    grams = []
    for i, t in enumerate(train_texts):
        g = _ngrams(t)
        grams.append(g)
        for x in g:
            index[x].add(i)
    for s in EVAL_SPLITS:
        for t in norm.get(s, {}):
            g = _ngrams(t)
            cand = set()
            for x in g:
                cand |= index.get(x, set())
            for i in cand:
                if train_texts[i] == t:
                    continue  # exact overlap already reported
                j = len(g & grams[i]) / len(g | grams[i])
                if j >= near_dup_threshold:
                    problems["near_duplicate_text"].append({"split": s, "jaccard": round(j, 3)})

    if audio_root is not None:
        root = Path(audio_root)
        for e in entries:
            p = root / e.get("audio", "")
            if not p.is_file():
                problems["missing_audio"].append(e.get("id"))
            elif verify_hash and e.get("sha256") and sha256_file(p) != e["sha256"]:
                problems["hash_mismatch"].append(e.get("id"))

    fatal = ("missing_fields", "duplicate_ids", "speaker_overlap", "text_overlap", "hash_mismatch",
             "missing_audio")
    warn = ("near_duplicate_text",)
    if any(problems.get(k) for k in fatal):
        verdict = "FAIL"
    elif any(problems.get(k) for k in warn):
        verdict = "WARN"
    else:
        verdict = "PASS"
    report = {"verdict": verdict, "n_entries": len(entries),
              "splits": {str(s): len(es) for s, es in by_split.items()},
              "problems": {k: v for k, v in problems.items() if v},
              "speaker_info_missing": sum(1 for e in entries if not e.get("speaker"))}
    if manifest_path is not None:
        report["manifest_sha256"] = sha256_file(manifest_path)
    if report["speaker_info_missing"]:
        report["notes"] = ["entries without speaker cannot be checked for speaker overlap"]
        if verdict == "PASS":
            report["verdict"] = "WARN"
    return report
