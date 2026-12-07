"""Build a synthetic VAD / end-of-utterance (EOU) set from clean manifests.

    python datasets/kdata/synth_vad.py --src datasets/fleurs_ja/processed/manifests \
        --n train=1000 dev=150 test=150 [--seed 0]

Each clip = leading silence + 1..3 utterances separated by pauses, optionally
reverberated (SLR26 RIR), mixed with synthetic noise at a random SNR.
Labels (seconds): `vad` = speech segments (source energy-VAD shifted to clip time),
`eou` = end of each utterance's speech, `turn_end` = end of the last utterance.
Splits draw only from the same source split, so no source audio crosses splits.
Writes datasets/synth_vad/processed/{wav/<split>/, manifests/<split>.jsonl}.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kdata import SAMPLE_RATE  # noqa: E402
from kdata import audio as kaudio  # noqa: E402
from kdata import augment as kaug  # noqa: E402
from kdata import manifest as kman  # noqa: E402
from kdata import quality as kq  # noqa: E402

ROOT = Path(__file__).resolve().parents[1] / "synth_vad"
RIR_ZIP = Path(__file__).resolve().parents[1] / "slr26_rir" / "downloads" / "sim_rir_16k.zip"
SR = SAMPLE_RATE


def sources(manifest: Path) -> list[dict]:
    """Clean sources with strict edge-event removal (FLEURS start/stop clicks and thumps).

    Edge segments < 0.8 s separated by > 0.3 s are dropped before trimming, so the
    trimmed audio starts/ends at speech; sources with an isolated interior blip, or
    under 1 s of speech left, are skipped.
    """
    out = []
    for r in kman.read(manifest):
        if not (r.get("label_source", {}).get("vad_reliable") and r.get("vad")):
            continue
        segs = kq.drop_edge_blips(r["vad"], **kq.STRICT_EDGE)
        if kq.has_interior_blip(segs) or sum(e - s for s, e in segs) < 1.0:
            continue
        out.append({**r, "vad": segs})
    return out


def make_clip(src: list[dict], rng: np.random.Generator, rirs: kaug.RIRBank | None) -> tuple[np.ndarray, dict]:
    k = int(rng.integers(1, 4))
    picks = [src[int(i)] for i in rng.choice(len(src), size=k, replace=False)]
    use_rir = rirs is not None and len(rirs) > 0 and rng.random() < 0.5
    rir_name, rir = (rirs.sample(rng) if use_rir else (None, None))
    pieces, vad, utt, eou, used = [], [], [], [], []
    t = int(rng.uniform(0.2, 1.5) * SR) / SR  # sample-aligned so labels are exact
    pieces.append(np.zeros(int(round(t * SR)), np.float32))
    for j, r in enumerate(picks):
        x, _ = kaudio.read_wav(kman.resolve(r["audio"]))
        segs = r.get("vad") or [[0.0, r["duration"]]]
        # trim the source to its speech extent: everything outside the placed region
        # is generated silence/noise, so utterance boundaries are exact by construction
        a, b = int(segs[0][0] * SR), min(len(x), int(np.ceil(segs[-1][1] * SR)))
        x = x[a:b]
        segs = [[max(0.0, s - a / SR), min(len(x) / SR, e - a / SR)] for s, e in segs]
        if rir is not None:
            x = kaug.apply_rir(x, rir)
        x = kaug.gain(x, rng.uniform(-6, 3))
        for s, e in segs:
            vad.append([round(t + s, 3), round(t + e, 3)])
        utt.append([round(t, 4), round(t + len(x) / SR, 4)])
        eou.append(round(t + len(x) / SR, 4))
        used.append(r["id"])
        pieces.append(x)
        t += len(x) / SR
        gap = int((rng.uniform(0.3, 2.0) if j < k - 1 else rng.uniform(0.5, 2.0)) * SR)
        pieces.append(np.zeros(gap, np.float32))
        t += gap / SR
    clip = np.concatenate(pieces)
    speech_rms = float(np.mean([kaug.rms(p) for p in pieces[1::2]]))
    noise_kind, snr = None, None
    if rng.random() < 0.85:
        noise_kind = str(rng.choice(kaug.NOISE_KINDS))
        snr = float(rng.uniform(0, 30))
        clip = kaug.add_noise(clip, kaug.colored_noise(len(clip), noise_kind, rng), snr, ref_rms=speech_rms)
    peak = float(np.max(np.abs(clip)))
    if peak > 0.99:
        clip = clip * (0.99 / peak)
    meta = {"sources": used, "vad": vad, "utt": utt, "eou": eou, "turn_end": eou[-1],
            "augment": {"rir": rir_name, "noise": noise_kind,
                        "snr_db": None if snr is None else round(snr, 2)}}
    return clip.astype(np.float32), meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(Path(__file__).resolve().parents[1] / "fleurs_ja" / "processed" / "manifests"))
    ap.add_argument("--n", nargs="+", default=["train=1000", "dev=150", "test=150"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rirs = kaug.RIRBank(RIR_ZIP, seed=a.seed) if RIR_ZIP.exists() else None
    if rirs is None:
        print("note: SLR26 zip not found, building without reverberation")
    stats = {}
    for spec in a.n:
        split, n = spec.split("=")
        # only clean sources: their energy-VAD segments are trustworthy, and noise is added here
        src = sources(Path(a.src) / f"{split}.jsonl")
        if len(src) < 3:
            print(f"skip {split}: only {len(src)} source rows")
            continue
        split_key = sum(ord(c) * 31**i for i, c in enumerate(split)) % 2**31  # stable (not hash())
        rng = np.random.default_rng([a.seed, split_key])
        rows = []
        for i in range(int(n)):
            clip, meta = make_clip(src, rng, rirs)
            uid = f"synth_vad-{split}-{i:06d}"
            path = ROOT / "processed" / "wav" / split / f"{uid}.wav"
            kaudio.write_wav(path, clip)
            rows.append({"id": uid, "dataset": "synth_vad", "split": split, "audio": kman.rel(path),
                         "sr": SR, "num_samples": len(clip), "duration": round(len(clip) / SR, 3),
                         "speaker": None, "text": None, **meta,
                         "license": {"audio": "derived from fleurs_ja (CC-BY-4.0) + SLR26 (Apache-2.0) + synthetic noise"},
                         "label_source": {"utt": "synthetic:exact", "eou": "synthetic:exact",
                                          "turn_end": "synthetic:exact",
                                          "vad": "auto:energy+strict_edge_filter(source, trimmed)+placement"}})
        kman.write(ROOT / "processed" / "manifests" / f"{split}.jsonl", rows)
        speech = sum(e - s for r in rows for s, e in r["vad"])
        total = sum(r["duration"] for r in rows)
        stats[split] = {"clips": len(rows), "hours": round(total / 3600, 3),
                        "speech_ratio": round(speech / total, 3) if total else None}
        print(split, stats[split], flush=True)
    stats["seed"] = a.seed
    stats["rir"] = "SLR26 sim_rir_16k" if rirs else None
    (ROOT / "stats.json").parent.mkdir(parents=True, exist_ok=True)
    (ROOT / "stats.json").write_text(json.dumps(stats, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
