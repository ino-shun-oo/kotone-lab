"""Evaluation metrics (each definition is documented on its function).

Error rates are aggregated over the corpus (sum of edits / sum of reference units),
never as a mean of per-utterance rates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from .normalize import non_kana_chars, normalize_text

Segment = tuple[float, float]


# --------------------------------------------------------------------------
# Edit distance
# --------------------------------------------------------------------------
@dataclass
class EditStats:
    sub: int = 0
    dele: int = 0
    ins: int = 0
    ref_len: int = 0

    @property
    def errors(self) -> int:
        return self.sub + self.dele + self.ins

    @property
    def rate(self) -> float | None:
        if self.ref_len == 0:
            return None if self.errors == 0 else math.inf
        return self.errors / self.ref_len

    def __add__(self, other: "EditStats") -> "EditStats":
        return EditStats(self.sub + other.sub, self.dele + other.dele, self.ins + other.ins,
                         self.ref_len + other.ref_len)


def align(ref: Sequence, hyp: Sequence) -> EditStats:
    """Levenshtein alignment with unit costs; returns S/D/I counts.

    Ties are broken in the order match/substitution, deletion, insertion.
    """
    n, m = len(ref), len(hyp)
    # cost matrix (n+1) x (m+1)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        d[i][0] = i
    for j in range(1, m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        ri = ref[i - 1]
        row, prev = d[i], d[i - 1]
        for j in range(1, m + 1):
            c = prev[j - 1] + (0 if ri == hyp[j - 1] else 1)
            dl = prev[j] + 1
            ins = row[j - 1] + 1
            row[j] = c if c <= dl and c <= ins else (dl if dl <= ins else ins)
    s = dl_ = ins_ = 0
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            if ref[i - 1] != hyp[j - 1]:
                s += 1
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            dl_ += 1
            i -= 1
        else:
            ins_ += 1
            j -= 1
    return EditStats(s, dl_, ins_, n)


@dataclass
class ErrorReport:
    unit: str
    total: EditStats
    per_utt: list[EditStats] = field(repr=False, default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def rate(self) -> float | None:
        return self.total.rate

    def to_dict(self) -> dict:
        t = self.total
        return {"unit": self.unit, "rate": t.rate, "sub": t.sub, "del": t.dele, "ins": t.ins,
                "ref_len": t.ref_len, "n_utts": len(self.per_utt), "warnings": self.warnings}


def _corpus(unit: str, pairs: Iterable[tuple[Sequence, Sequence]]) -> ErrorReport:
    per = [align(r, h) for r, h in pairs]
    total = EditStats()
    for e in per:
        total = total + e
    return ErrorReport(unit, total, per)


def cer(refs: Sequence[str], hyps: Sequence[str], normalize: bool = True) -> ErrorReport:
    _check_len(refs, hyps)
    if normalize:
        refs = [normalize_text(r) for r in refs]
        hyps = [normalize_text(h) for h in hyps]
    return _corpus("char", zip(refs, hyps))


def kana_cer(ref_kana: Sequence[str], hyp_kana: Sequence[str]) -> ErrorReport:
    """CER on katakana readings. Both sides must already be kana (convert hypotheses with a
    recorded reading converter first). Non-kana characters are reported as warnings."""
    _check_len(ref_kana, hyp_kana)
    refs = [normalize_text(r, kana="kata") for r in ref_kana]
    hyps = [normalize_text(h, kana="kata") for h in hyp_kana]
    rep = _corpus("kana", zip(refs, hyps))
    bad_r = sum(len(non_kana_chars(r)) for r in refs)
    bad_h = sum(len(non_kana_chars(h)) for h in hyps)
    if bad_r:
        rep.warnings.append(f"reference contains {bad_r} non-kana chars; Kana CER invalid for those")
    if bad_h:
        rep.warnings.append(f"hypothesis contains {bad_h} non-kana chars; convert readings first")
    return rep


def _tokens(x: str | Sequence[str]) -> list[str]:
    return x.split() if isinstance(x, str) else list(x)


def wer(ref_tokens: Sequence, hyp_tokens: Sequence) -> ErrorReport:
    """WER over pre-tokenized input (space-separated strings or token lists).
    The tokenizer and dictionary version must be recorded with the result."""
    _check_len(ref_tokens, hyp_tokens)
    return _corpus("word", ((_tokens(r), _tokens(h)) for r, h in zip(ref_tokens, hyp_tokens)))


def per(ref_phones: Sequence, hyp_phones: Sequence) -> ErrorReport:
    """Phoneme error rate over space-separated phoneme strings or lists."""
    _check_len(ref_phones, hyp_phones)
    return _corpus("phone", ((_tokens(r), _tokens(h)) for r, h in zip(ref_phones, hyp_phones)))


def _check_len(a: Sequence, b: Sequence) -> None:
    if len(a) != len(b):
        raise ValueError(f"reference/hypothesis count mismatch: {len(a)} vs {len(b)}")


# --------------------------------------------------------------------------
# Detection metrics
# --------------------------------------------------------------------------
def prf1(tp: int, fp: int, fn: int) -> dict:
    """Precision/recall/F1. Undefined values are None (not silently 0)."""
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    if p is None or r is None:
        f = None
    else:
        f = 0.0 if p + r == 0 else 2 * p * r / (p + r)
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "fp": fp, "fn": fn}


def segments_to_frames(segments: Iterable[Segment], duration: float, hop: float = 0.01) -> list[bool]:
    n = int(round(duration / hop))
    frames = [False] * n
    for s, e in segments:
        a = max(0, int(math.floor(s / hop + 1e-9)))
        b = min(n, int(math.ceil(e / hop - 1e-9)))
        for k in range(a, b):
            frames[k] = True
    return frames


def frame_prf1(ref: Iterable[Segment], hyp: Iterable[Segment], duration: float, hop: float = 0.01) -> dict:
    rf = segments_to_frames(ref, duration, hop)
    hf = segments_to_frames(hyp, duration, hop)
    tp = sum(1 for a, b in zip(rf, hf) if a and b)
    fp = sum(1 for a, b in zip(rf, hf) if b and not a)
    fn = sum(1 for a, b in zip(rf, hf) if a and not b)
    out = prf1(tp, fp, fn)
    out["hop_s"] = hop
    return out


def event_prf1(ref: Sequence[Segment], hyp: Sequence[Segment], collar: float = 0.2) -> dict:
    """One-to-one event matching: a hypothesis matches a reference when both onset and
    offset are within `collar` seconds. Greedy by smallest boundary error."""
    cands = []
    for i, (rs, re_) in enumerate(ref):
        for j, (hs, he) in enumerate(hyp):
            if abs(hs - rs) <= collar and abs(he - re_) <= collar:
                cands.append((abs(hs - rs) + abs(he - re_), i, j))
    cands.sort()
    used_r, used_h = set(), set()
    for _, i, j in cands:
        if i not in used_r and j not in used_h:
            used_r.add(i)
            used_h.add(j)
    tp = len(used_r)
    out = prf1(tp, len(hyp) - tp, len(ref) - tp)
    out["collar_s"] = collar
    return out


def endpoint_errors(ref: Sequence[Segment], hyp: Sequence[Segment], collar: float = 0.2,
                    late_tolerance: float = 0.5) -> dict:
    """Utterance-endpoint errors per reference utterance.

    - early_cut: some hypothesis segment overlapping the utterance ends more than `collar`
      before the reference end (mid-utterance truncation, e.g. at an internal pause).
    - late: the last overlapping hypothesis ends more than `late_tolerance` after the reference end.
    - miss: no hypothesis overlaps the utterance.
    Early and late are reported separately (never merged into one number).
    """
    n = len(ref)
    early = late = miss = 0
    delays: list[float] = []
    for rs, re_ in ref:
        ov = [(hs, he) for hs, he in hyp if he > rs and hs < re_]
        if not ov:
            miss += 1
            continue
        if any(he < re_ - collar for hs, he in ov):
            early += 1
        last_end = max(he for _, he in ov)
        delays.append(last_end - re_)
        if last_end > re_ + late_tolerance:
            late += 1

    def rate(k: int) -> float | None:
        return k / n if n else None

    return {"n_utts": n, "early_cut_rate": rate(early), "late_rate": rate(late), "miss_rate": rate(miss),
            "early_cut": early, "late": late, "miss": miss, "end_offsets_s": delays,
            "collar_s": collar, "late_tolerance_s": late_tolerance}


def eou_errors(eou: Sequence[float], hyp: Sequence[Segment], early_tol: float = 0.2,
               max_delay: float = 1.0) -> dict:
    """End-of-utterance detection against reference EOU times.

    Each reference EOU t is matched to the first unused hypothesis segment end in
    [t - early_tol, t + max_delay]; delay = end - t. Unmatched EOUs are misses. Hypothesis ends
    not matched to any EOU are false EOUs (e.g. cutting at a mid-utterance pause).
    """
    ends = sorted(e for _, e in hyp)
    used = [False] * len(ends)
    delays, miss = [], 0
    for t in sorted(eou):
        k = next((i for i, e in enumerate(ends) if not used[i] and t - early_tol <= e <= t + max_delay), None)
        if k is None:
            miss += 1
        else:
            used[k] = True
            delays.append(ends[k] - t)
    return {"n_eou": len(eou), "matched": len(delays), "miss": miss, "false_eou": used.count(False),
            "delays_s": delays, "early_tol_s": early_tol, "max_delay_s": max_delay}


# --------------------------------------------------------------------------
# Pitch (prosody) metrics
# --------------------------------------------------------------------------
def pitch_errors(ref_f0: Sequence[float], est_f0: Sequence[float], gross_threshold: float = 0.2) -> dict:
    """F0 accuracy on aligned frames (0 = unvoiced).

    GPE: share of frames voiced in both whose relative error exceeds `gross_threshold`.
    VDE: share of all frames with a wrong voicing decision.
    FPE: mean absolute error in cents on voiced-both frames without gross error.
    """
    n = min(len(ref_f0), len(est_f0))
    if n == 0:
        return {"n_frames": 0, "gpe": None, "vde": None, "fpe_cents": None}
    both = gross = vde = 0
    cents = []
    for r, e in zip(ref_f0[:n], est_f0[:n]):
        rv, ev = r > 0, e > 0
        if rv != ev:
            vde += 1
        if rv and ev:
            both += 1
            if abs(e - r) / r > gross_threshold:
                gross += 1
            else:
                cents.append(abs(1200 * math.log2(e / r)))
    return {"n_frames": n, "length_mismatch": len(ref_f0) != len(est_f0),
            "gpe": gross / both if both else None, "vde": vde / n,
            "fpe_cents": sum(cents) / len(cents) if cents else None, "voiced_both": both}


def max_abs_diff(a: Sequence[float], b: Sequence[float]) -> float:
    """Numerical correctness check of features against a reference implementation."""
    if len(a) != len(b):
        raise ValueError(f"length mismatch: {len(a)} vs {len(b)}")
    return max((abs(x - y) for x, y in zip(a, b)), default=0.0)


# --------------------------------------------------------------------------
# Speed
# --------------------------------------------------------------------------
def rtf(processing_s: float, audio_s: float) -> float:
    if audio_s <= 0:
        raise ValueError("audio duration must be positive")
    return processing_s / audio_s


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile (q in [0, 100])."""
    if not values:
        raise ValueError("empty")
    v = sorted(values)
    if q <= 0:
        return v[0]
    rank = math.ceil(q / 100 * len(v))
    return v[min(len(v), rank) - 1]


def latency_summary(values_s: Sequence[float]) -> dict:
    """P50/P95/P99 (nearest rank). P99 is withheld (None) when n < 1000, per protocol."""
    n = len(values_s)
    if n == 0:
        return {"n": 0, "p50": None, "p95": None, "p99": None}
    return {"n": n, "p50": percentile(values_s, 50), "p95": percentile(values_s, 95),
            "p99": percentile(values_s, 99) if n >= 1000 else None,
            "p99_note": None if n >= 1000 else "n<1000: P99 not reported", "max": max(values_s)}
