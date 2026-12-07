"""Build the FLEURS ja_jp manifests: 16 kHz mono PCM WAV + JSONL with labels.

    python datasets/kdata/build_fleurs.py [--splits train dev test] [--limit N]

Reads   datasets/fleurs_ja/downloads/{split}.tsv and {split}.tar.gz
Writes  datasets/fleurs_ja/processed/wav/{split}/*.wav          (Git-ignored)
        datasets/fleurs_ja/processed/manifests/{split}.jsonl    (Git-ignored)
        datasets/fleurs_ja/processed/manifests/rejects.jsonl
        datasets/fleurs_ja/stats.json, test_freeze.json          (tracked; no audio/text)
Leakage guard: train rows whose normalised text also occurs in dev/test are dropped.
"""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `kdata` importable

from kdata import SAMPLE_RATE  # noqa: E402
from kdata import audio as kaudio  # noqa: E402
from kdata import manifest as kman  # noqa: E402
from kdata import quality as kq  # noqa: E402
from kdata import text as ktext  # noqa: E402

ROOT = Path(__file__).resolve().parents[1] / "fleurs_ja"
DL, OUT = ROOT / "downloads", ROOT / "processed"
VAD_SOURCE = "auto:energy+edge_blip_filter"
LICENSE = {"audio": "CC-BY-4.0", "text": "CC-BY-SA-4.0 (FLORES)", "source": "google/fleurs ja_jp"}


def read_tsv(split: str) -> dict[str, dict]:
    rows = {}
    for line in (DL / f"{split}.tsv").read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) < 7:
            continue
        sid, fname, raw, trans, _, nsamp, gender = parts[:7]
        rows[fname] = {"sentence_id": sid, "raw": raw, "transcription": trans,
                       "num_samples_src": int(nsamp), "gender": gender.lower() or None}
    return rows


def build_split(split: str, limit: int | None, eval_texts: set[str]) -> tuple[list, list]:
    meta = read_tsv(split)
    kept, rejected = [], []
    wav_dir = OUT / "wav" / split
    with tarfile.open(DL / f"{split}.tar.gz", "r:gz") as tar:
        for member in tar:
            if not member.isfile() or not member.name.lower().endswith(".wav"):
                continue
            fname = Path(member.name).name
            m = meta.get(fname)
            if m is None:
                continue
            x, sr = kaudio.read_wav_bytes(tar.extractfile(member).read())
            x = kaudio.to_common(x, sr)
            text = ktext.normalize(m["raw"])
            uid = f"fleurs_ja-{split}-{Path(fname).stem}"
            src_peak = float(abs(x).max()) if len(x) else 0.0
            src_clip = float((abs(x) >= 0.999).mean()) if len(x) else 0.0
            x, gain_db = kq.normalize_level(x)
            q = kq.metrics(x)
            q["clip_ratio"] = round(src_clip, 6)  # clipping is a property of the source
            q["gain_db"] = gain_db
            q["src_peak"] = round(src_peak, 4)
            reasons = kq.check(x, q)
            if not text:
                reasons.append("empty_text")
            if split == "train" and text in eval_texts:
                reasons.append("text_in_eval")
            row = {
                "id": uid, "dataset": "fleurs_ja", "split": split,
                "audio": None, "sr": SAMPLE_RATE, "num_samples": int(len(x)),
                "duration": round(len(x) / SAMPLE_RATE, 3),
                "speaker": None, "gender": m["gender"],
                "text_raw": m["raw"], "text": text,
                "phonemes": None, "kana": None, "accent": None,
                "vad": kq.drop_edge_blips(kq.energy_vad(x)),
                "quality": q,
                "source": {"file": fname, "sentence_id": m["sentence_id"], "sr_src": sr},
                "license": LICENSE,
                # energy VAD under-detects speech on noisy clips (median speech ratio 0.18 at SNR<12 dB)
                "label_source": {"vad": VAD_SOURCE, "vad_reliable": q["snr_est_db"] >= 20.0},
            }
            if reasons:
                row["reject"] = reasons
                rejected.append(row)
            else:
                path = wav_dir / f"{Path(fname).stem}.wav"
                kaudio.write_wav(path, x)
                row["audio"] = kman.rel(path)
                kman.add_labels(row)
                kept.append(row)
            if limit and len(kept) >= limit:
                break
    return kept, rejected


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["dev", "test", "train"])
    ap.add_argument("--limit", type=int, default=None, help="max kept rows per split (smoke test)")
    ap.add_argument("--test-version", default=None,
                    help="required if the rebuilt test manifest differs from test_freeze.json (notify QA first)")
    ap.add_argument("--test-note", default=None, help="changelog note for a test version bump")
    a = ap.parse_args()

    # eval texts first so train can be filtered against them
    eval_texts = set()
    for s in ("dev", "test"):
        if (DL / f"{s}.tsv").exists():
            eval_texts |= {ktext.normalize(r["raw"]) for r in read_tsv(s).values()}

    stats = json.loads((ROOT / "stats.json").read_text(encoding="utf-8")) if (ROOT / "stats.json").exists() else {}
    all_rejects = []
    for split in a.splits:
        kept, rej = build_split(split, a.limit, eval_texts)
        kman.write(OUT / "manifests" / f"{split}.jsonl", kept)
        all_rejects += rej
        stats[split] = {
            "kept": len(kept), "rejected": len(rej),
            "hours": round(sum(r["duration"] for r in kept) / 3600, 3),
            "reject_reasons": dict(Counter(x for r in rej for x in r["reject"])),
            "gender": dict(Counter(r["gender"] for r in kept)),
            "sentences": len({r["source"]["sentence_id"] for r in kept}),
            "g2p_labelled": sum(r["phonemes"] is not None for r in kept),
            "limit": a.limit,
        }
        print(split, stats[split], flush=True)
        if split == "test":
            kman.update_freeze(ROOT / "test_freeze.json", OUT / "manifests" / "test.jsonl",
                               version=a.test_version, note=a.test_note, extra={"limit": a.limit})
    kman.write(OUT / "manifests" / "rejects.jsonl", all_rejects)
    stats["g2p_backend"] = ktext.g2p_backend()
    (ROOT / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
