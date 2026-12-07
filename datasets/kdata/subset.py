"""Deterministic duration-capped subsets of a manifest (for quick experiments).

    python datasets/kdata/subset.py datasets/fleurs_ja/processed/manifests/train.jsonl 10m 1h 5h
Writes train_10m.jsonl etc. next to the input. Rows are shuffled with a fixed
seed and taken until the duration cap; balanced by gender when the field exists.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kdata import manifest as kman  # noqa: E402


def parse(cap: str) -> float:
    unit = {"s": 1, "m": 60, "h": 3600}[cap[-1]]
    return float(cap[:-1]) * unit


def subset(rows: list[dict], cap_s: float, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(str(r.get("gender")), []).append(r)
    for g in groups.values():
        rng.shuffle(g)
    out, total, i = [], 0.0, 0
    keys = sorted(groups)
    while total < cap_s and any(i < len(groups[k]) for k in keys):  # round-robin over genders
        for k in keys:
            if i < len(groups[k]) and total < cap_s:
                out.append(groups[k][i])
                total += groups[k][i]["duration"]
        i += 1
    return out


def main() -> int:
    src = Path(sys.argv[1])
    rows = list(kman.read(src))
    for cap in sys.argv[2:]:
        sub = subset(rows, parse(cap))
        dst = src.with_name(f"{src.stem}_{cap}.jsonl")
        kman.write(dst, sub)
        print(dst.name, len(sub), "rows", round(sum(r["duration"] for r in sub) / 60, 1), "min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
