"""評価指標（QA の正式実装ができたら照合する）。"""

from __future__ import annotations

import numpy as np


def edit_distance(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


DEVOICED = {"A": "a", "I": "i", "U": "u", "E": "e", "O": "o"}


def per(refs: list[list[str]], hyps: list[list[str]], drop=("pau",), merge_devoiced: bool = False) -> float:
    """音素誤り率 = 編集距離の総和 / 参照長の総和。drop の記号は両側から除く。
    merge_devoiced=True で無声化母音（大文字）を小文字に統一（QA scorer の定義）。"""
    e = n = 0
    f = (lambda p: DEVOICED.get(p, p)) if merge_devoiced else (lambda p: p)
    for r, h in zip(refs, hyps):
        r = [f(p) for p in r if p not in drop]
        h = [f(p) for p in h if p not in drop]
        e += edit_distance(r, h)
        n += len(r)
    return e / max(n, 1)


def frame_prf(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    t, p = y_true.astype(bool), y_pred.astype(bool)
    tp, fp, fn = int((t & p).sum()), int((~t & p).sum()), int((t & ~p).sum())
    pr = tp / max(tp + fp, 1)
    rc = tp / max(tp + fn, 1)
    return {"precision": pr, "recall": rc, "f1": 2 * pr * rc / max(pr + rc, 1e-9), "frames": int(t.size)}
