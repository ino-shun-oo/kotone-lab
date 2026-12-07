"""Reference data loader for model training (numpy; PyTorch optional).

    from kdata.loader import ManifestDataset, PhonemeVocab
    ds = ManifestDataset("datasets/fleurs_ja/processed/manifests/train.jsonl")
    item = ds[0]  # {"id", "audio": float32[n], "phoneme_ids": int64[m] | None, "vad_frames": uint8[t], ...}

Frame labels use a 10 ms hop (160 samples at 16 kHz): frame i covers [i*0.01, (i+1)*0.01).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import SAMPLE_RATE
from . import manifest as kman
from .audio import read_wav
from .text import phoneme_inventory

HOP_S = 0.01


class PhonemeVocab:
    """id 0 = <blank> (CTC), 1 = <unk>, then the fixed OpenJTalk inventory."""

    SPECIALS = ["<blank>", "<unk>"]

    def __init__(self, symbols: list[str] | None = None):
        self.symbols = self.SPECIALS + (symbols or phoneme_inventory())
        self.index = {s: i for i, s in enumerate(self.symbols)}

    def __len__(self) -> int:
        return len(self.symbols)

    def encode(self, phonemes: str) -> np.ndarray:
        return np.array([self.index.get(p, 1) for p in phonemes.split()], dtype=np.int64)

    def decode(self, ids) -> str:
        return " ".join(self.symbols[int(i)] for i in ids if int(i) > 1)


def segments_to_frames(segs: list[list[float]], n_samples: int) -> np.ndarray:
    n = int(np.ceil(n_samples / SAMPLE_RATE / HOP_S))
    y = np.zeros(n, dtype=np.uint8)
    for s, e in segs or []:
        y[int(s / HOP_S): int(np.ceil(e / HOP_S))] = 1
    return y


def eou_frames(times: list[float], n_samples: int) -> np.ndarray:
    n = int(np.ceil(n_samples / SAMPLE_RATE / HOP_S))
    y = np.zeros(n, dtype=np.uint8)
    for t in times or []:
        i = int(t / HOP_S)
        if 0 <= i < n:
            y[i] = 1
    return y


class ManifestDataset:
    def __init__(self, manifest: str | Path, vocab: PhonemeVocab | None = None):
        self.rows = list(kman.read(manifest))
        self.vocab = vocab or PhonemeVocab()

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        r = self.rows[i]
        x, sr = read_wav(kman.resolve(r["audio"]))
        assert sr == SAMPLE_RATE, f"{r['id']}: expected 16 kHz, got {sr}"
        return {
            "id": r["id"],
            "audio": x,
            "text": r.get("text"),
            "phoneme_ids": self.vocab.encode(r["phonemes"]) if r.get("phonemes") else None,
            "vad_frames": segments_to_frames(r.get("vad"), len(x)),
            "eou_frames": eou_frames(r.get("eou"), len(x)) if "eou" in r else None,
        }


def torch_dataset(manifest: str | Path, vocab: PhonemeVocab | None = None):
    """Wrap as torch.utils.data.Dataset (requires torch)."""
    import torch
    from torch.utils.data import Dataset

    base = ManifestDataset(manifest, vocab)

    class _TorchDS(Dataset):
        def __len__(self):
            return len(base)

        def __getitem__(self, i):
            d = base[i]
            return {k: (torch.from_numpy(v) if isinstance(v, np.ndarray) else v) for k, v in d.items()}

    return _TorchDS()
