"""学習済みモデル（weights/model.pt）を任意のデータで評価する。

    python -m kotone_ml.evaluate phoneme_ctc --data datasets/fleurs_ja/processed/manifests --split dev --exp ML-0004-...
"""

from __future__ import annotations

import argparse
import json
import sys

import torch

from . import KOTONE_ROOT
from .data import open_set
from .export import load
from .train import ctc_eval, vad_eval


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", nargs="+", default=["dev"])
    ap.add_argument("--exp", default=None, help="指定すると experiments/ml/<exp>/eval_<model>.json に保存")
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    task, m = load(a.model)
    res = {"model": a.model, "data": a.data.replace("\\", "/")}
    for sp in a.split:
        ds = open_set(a.data, sp, need_phonemes=(task == "ctc"))
        res[sp] = ctc_eval(m, ds, 11, noisy=False) if task == "ctc" else vad_eval(m, ds, 11, n=min(300, 2 * len(ds)))
        print(sp, json.dumps(res[sp], ensure_ascii=False), flush=True)
    if a.exp:
        d = KOTONE_ROOT / "experiments" / "ml" / a.exp
        d.mkdir(parents=True, exist_ok=True)
        (d / f"eval_{a.model}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
