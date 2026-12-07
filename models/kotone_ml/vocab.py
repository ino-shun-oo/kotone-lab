"""音素語彙。DE の kdata.loader.PhonemeVocab と同一順序（0=<blank>, 1=<unk>, OpenJTalk 43 音素 + kw, gw）。"""

from __future__ import annotations

import numpy as np

SPECIALS = ["<blank>", "<unk>"]
INVENTORY = [
    "pau", "a", "i", "u", "e", "o", "A", "I", "U", "E", "O", "N", "cl",
    "k", "ky", "g", "gy", "s", "sh", "z", "j", "t", "ts", "ty", "ch", "d", "dy",
    "n", "ny", "h", "hy", "f", "b", "by", "p", "py", "m", "my", "y", "r", "ry", "w", "v",
    "kw", "gw",  # DE PhonemeVocab v2 で末尾に追加（FLEURS train に出現）
]
SYMBOLS = SPECIALS + INVENTORY
INDEX = {s: i for i, s in enumerate(SYMBOLS)}


def encode(phonemes: str) -> np.ndarray:
    return np.array([INDEX.get(p, 1) for p in phonemes.split()], dtype=np.int64)


def decode(ids) -> list[str]:
    return [SYMBOLS[int(i)] for i in ids if int(i) > 1]


def ctc_greedy(log_probs: np.ndarray) -> list[int]:
    """(T, V) → 繰り返しを畳み、blank(0) を除いた id 列。"""
    best = log_probs.argmax(-1)
    out, prev = [], -1
    for b in best:
        if b != prev and b != 0:
            out.append(int(b))
        prev = b
    return out
