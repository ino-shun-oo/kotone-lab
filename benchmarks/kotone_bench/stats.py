"""Descriptive statistics and bootstrap confidence intervals (stdlib only)."""

from __future__ import annotations

import random
import statistics
from typing import Callable, Sequence

from .metrics import EditStats


def quantile(values: Sequence[float], q: float) -> float:
    """Linear-interpolation quantile (type 7), q in [0, 1]."""
    if not values:
        raise ValueError("empty")
    v = sorted(values)
    pos = (len(v) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def describe(values: Sequence[float]) -> dict:
    n = len(values)
    if n == 0:
        return {"n": 0}
    mean = statistics.fmean(values)
    sd = statistics.stdev(values) if n > 1 else 0.0
    q1, q3 = quantile(values, 0.25), quantile(values, 0.75)
    iqr = q3 - q1
    outliers = [x for x in values if x > q3 + 3 * iqr or x < q1 - 3 * iqr]
    return {"n": n, "median": statistics.median(values), "mean": mean, "stdev": sd,
            "cv": sd / mean if mean else None, "q1": q1, "q3": q3, "iqr": iqr,
            "min": min(values), "max": max(values), "outliers_3iqr": len(outliers)}


def bootstrap_ci(values: Sequence[float], stat: Callable[[Sequence[float]], float] = statistics.fmean,
                 n_resamples: int = 1000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    if not values:
        raise ValueError("empty")
    rng = random.Random(seed)
    n = len(values)
    stats_ = sorted(stat([values[rng.randrange(n)] for _ in range(n)]) for _ in range(n_resamples))
    return quantile(stats_, alpha / 2), quantile(stats_, 1 - alpha / 2)


def _corpus_rate(items: Sequence[EditStats]) -> float:
    errs = sum(e.errors for e in items)
    ref = sum(e.ref_len for e in items)
    return errs / ref if ref else 0.0


def corpus_rate_ci(per_utt: Sequence[EditStats], n_resamples: int = 1000, alpha: float = 0.05,
                   seed: int = 0) -> tuple[float, float]:
    """Utterance-level bootstrap CI of a corpus error rate."""
    rng = random.Random(seed)
    n = len(per_utt)
    if n == 0:
        raise ValueError("empty")
    rates = sorted(_corpus_rate([per_utt[rng.randrange(n)] for _ in range(n)]) for _ in range(n_resamples))
    return quantile(rates, alpha / 2), quantile(rates, 1 - alpha / 2)


def paired_rate_diff_ci(a: Sequence[EditStats], b: Sequence[EditStats], n_resamples: int = 1000,
                        alpha: float = 0.05, seed: int = 0) -> dict:
    """Paired bootstrap of (rate_b - rate_a) over the same utterances.
    'significant' only when the CI excludes 0."""
    if len(a) != len(b) or not a:
        raise ValueError("paired inputs must be same non-zero length")
    rng = random.Random(seed)
    n = len(a)
    diffs = []
    for _ in range(n_resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(_corpus_rate([b[i] for i in idx]) - _corpus_rate([a[i] for i in idx]))
    diffs.sort()
    lo, hi = quantile(diffs, alpha / 2), quantile(diffs, 1 - alpha / 2)
    return {"diff": _corpus_rate(b) - _corpus_rate(a), "ci": (lo, hi), "significant": lo > 0 or hi < 0}
