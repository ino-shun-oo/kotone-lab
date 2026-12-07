"""データセットの共通入口。合成データ（synth.py 出力）と DE マニフェスト（MANIFEST_SPEC v0.1）を同じ形で扱う。

インターフェース：len(ds)、ds.wav(i) → float32[n]、ds.rows[i]["phonemes"]、ds.off（長さの累積和）。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import KOTONE_ROOT
from .synth import SynthSet


class ManifestSet:
    def __init__(self, manifest: Path, require_phonemes: bool = True, cache: bool = True):
        rows = [json.loads(line) for line in open(manifest, encoding="utf-8") if line.strip()]
        if require_phonemes:
            rows = [r for r in rows if r.get("phonemes")]
        self.rows = rows
        self.off = np.concatenate([[0], np.cumsum([r["num_samples"] for r in rows])])
        self._cache: dict[int, np.ndarray] = {} if cache else None

    def __len__(self):
        return len(self.rows)

    def wav(self, i: int) -> np.ndarray:
        if self._cache is not None and i in self._cache:
            return self._cache[i]
        import soundfile as sf

        x, sr = sf.read(KOTONE_ROOT / self.rows[i]["audio"], dtype="float32", always_2d=False)
        assert sr == 16000 and x.ndim == 1, (sr, x.shape)
        if self._cache is not None:
            self._cache[i] = x
        return x


def open_set(data: Path, split: str, need_phonemes: bool = True):
    data = Path(data)
    if (data / f"{split}_audio.npy").exists():
        return SynthSet(data, split)
    return ManifestSet(data / f"{split}.jsonl", require_phonemes=need_phonemes)
