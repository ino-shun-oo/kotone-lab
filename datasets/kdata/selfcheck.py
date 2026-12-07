"""Validate manifests against MANIFEST_SPEC.md and check split leakage.

    python datasets/kdata/selfcheck.py            # all datasets found under datasets/*/processed/manifests
Exit code 1 if any error. Checks: required fields, file exists, 16 kHz mono,
num_samples matches, vad/eou within bounds, phonemes in vocab, unique ids,
no audio path / source / normalised text shared across splits, test_freeze match.
"""

from __future__ import annotations

import json
import sys
import wave
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kdata import manifest as kman  # noqa: E402
from kdata import quality as kq  # noqa: E402
from kdata.text import phoneme_inventory  # noqa: E402

DS = Path(__file__).resolve().parents[1]
REQUIRED = ("id", "dataset", "split", "audio", "sr", "num_samples", "duration", "license", "label_source")


def check_dataset(root: Path, errors: list[str], deep: bool) -> dict:
    vocab = set(phoneme_inventory())
    ids: set[str] = set()
    by_split: dict[str, dict[str, set]] = defaultdict(lambda: defaultdict(set))
    counts = {}
    for mf in sorted((root / "processed" / "manifests").glob("*.jsonl")):
        if mf.stem == "rejects" or "_" in mf.stem:  # subsets (train_1h etc.) are copies of rows
            continue
        n = 0
        for r in kman.read(mf):
            n += 1
            tag = f"{mf.relative_to(DS)}:{r.get('id')}"
            for k in REQUIRED:
                if k not in r:
                    errors.append(f"{tag}: missing {k}")
            if r["id"] in ids:
                errors.append(f"{tag}: duplicate id")
            ids.add(r["id"])
            if r["split"] != mf.stem:
                errors.append(f"{tag}: split field {r['split']} != file {mf.stem}")
            p = kman.resolve(r["audio"])
            if not p.exists():
                errors.append(f"{tag}: audio missing")
                continue
            if deep:
                with wave.open(str(p)) as w:
                    if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (16000, 1, 2):
                        errors.append(f"{tag}: not 16k mono 16-bit")
                    if w.getnframes() != r["num_samples"]:
                        errors.append(f"{tag}: num_samples mismatch")
            for s, e in r.get("vad") or []:
                if not (0 <= s < e <= r["duration"] + 0.05):
                    errors.append(f"{tag}: vad segment out of range {s},{e}")
            if "utt" in r:
                if [u[1] for u in r["utt"]] != r.get("eou"):
                    errors.append(f"{tag}: eou != utt ends")
                for s, e in r["utt"]:
                    if not (0 <= s < e <= r["duration"] + 1e-3):
                        errors.append(f"{tag}: utt out of range {s},{e}")
                for s, e in r.get("vad") or []:
                    if not any(us - 1e-3 <= s and e <= ue + 1e-3 for us, ue in r["utt"]):
                        errors.append(f"{tag}: vad segment outside utt {s},{e}")
                        break
                # exactness: each utt must start/end at speech, not at an isolated edge event
                for us, ue in r["utt"]:
                    inner = [v for v in r.get("vad") or [] if us - 1e-3 <= v[0] and v[1] <= ue + 1e-3]
                    if not inner or kq.drop_edge_blips(inner, **kq.STRICT_EDGE) != inner                             or abs(inner[0][0] - us) > 2e-3 or abs(inner[-1][1] - ue) > 2e-3:
                        errors.append(f"{tag}: utt {us},{ue} not bounded by speech segments")
                        break
            for t in r.get("eou") or []:
                if not 0 <= t <= r["duration"] + 0.05:
                    errors.append(f"{tag}: eou out of range {t}")
            if r.get("phonemes"):
                bad = set(r["phonemes"].split()) - vocab
                if bad:
                    errors.append(f"{tag}: phonemes not in vocab {sorted(bad)}")
            sp = by_split[r["split"]]
            sp["audio"].add(r["audio"])
            if r.get("text"):
                sp["text"].add(r["text"])
            for s in r.get("sources") or []:
                sp["sources"].add(s)
            if r.get("source", {}).get("file"):
                sp["srcfile"].add(r["source"]["file"])
        counts[mf.stem] = n
    splits = sorted(by_split)
    for i, a in enumerate(splits):
        for b in splits[i + 1:]:
            for key in ("audio", "text", "sources", "srcfile"):
                shared = by_split[a][key] & by_split[b][key]
                if shared:
                    errors.append(f"{root.name}: {len(shared)} {key} shared between {a} and {b}")
    # synth_vad sources must come from the same split
    for split in splits:
        for s in by_split[split]["sources"]:
            if f"-{split}-" not in s:
                errors.append(f"{root.name}: {split} uses source from another split: {s}")
                break
    fz = root / "test_freeze.json"
    if fz.exists() and (root / "processed" / "manifests" / "test.jsonl").exists():
        freeze = json.loads(fz.read_text(encoding="utf-8"))
        cur = kman.file_sha256(root / "processed" / "manifests" / "test.jsonl")
        if cur != freeze["manifest_sha256"]:
            errors.append(f"{root.name}: test manifest differs from test_freeze.json")
        if deep:
            rows = {r["id"]: r for r in kman.read(root / "processed" / "manifests" / "test.jsonl")}
            for uid, h in freeze["files"].items():
                if uid not in rows or kman.file_sha256(kman.resolve(rows[uid]["audio"])) != h:
                    errors.append(f"{root.name}: frozen test file changed: {uid}")
                    break
    return counts


def main() -> int:
    deep = "--fast" not in sys.argv
    errors: list[str] = []
    for root in sorted(p for p in DS.iterdir() if (p / "processed" / "manifests").is_dir()):
        counts = check_dataset(root, errors, deep)
        print(root.name, counts)
    for e in errors[:50]:
        print("ERROR", e)
    print(f"{len(errors)} error(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
