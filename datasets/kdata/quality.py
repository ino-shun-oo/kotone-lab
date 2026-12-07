"""Signal-level quality metrics and energy-based VAD labels (automatic, not gold)."""

from __future__ import annotations

import numpy as np

from . import SAMPLE_RATE

FRAME = 400  # 25 ms
HOP = 160  # 10 ms


def frame_log_energy(x: np.ndarray) -> np.ndarray:
    if len(x) < FRAME:
        x = np.pad(x, (0, FRAME - len(x)))
    n = 1 + (len(x) - FRAME) // HOP
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(n)[:, None]
    e = np.mean(x[idx].astype(np.float64) ** 2, axis=1)
    return 10.0 * np.log10(e + 1e-10)


def metrics(x: np.ndarray) -> dict:
    e = frame_log_energy(x)
    noise = float(np.percentile(e, 10))
    speech = float(np.percentile(e, 90))
    return {
        "rms_db": round(float(10 * np.log10(np.mean(x.astype(np.float64) ** 2) + 1e-10)), 2),
        "peak": round(float(np.max(np.abs(x))) if len(x) else 0.0, 4),
        "clip_ratio": round(float(np.mean(np.abs(x) >= 0.999)), 6),
        "snr_est_db": round(speech - noise, 2),
    }


def energy_vad(x: np.ndarray, margin_db: float = 12.0, min_speech: float = 0.10,
               min_gap: float = 0.20, pad: float = 0.05) -> list[list[float]]:
    """Speech segments [[start, end], ...] in seconds from adaptive energy threshold."""
    e = frame_log_energy(x)
    floor = np.percentile(e, 10)
    peak = np.percentile(e, 95)
    thr = max(floor + margin_db, peak - 35.0)
    active = e > thr
    segs: list[list[float]] = []
    start = None
    for i, a in enumerate(active):
        if a and start is None:
            start = i
        elif not a and start is not None:
            segs.append([start, i])
            start = None
    if start is not None:
        segs.append([start, len(active)])
    t = HOP / SAMPLE_RATE
    out: list[list[float]] = []
    for s, en in segs:
        s_t, e_t = max(0.0, s * t - pad), min(len(x) / SAMPLE_RATE, (en * t) + FRAME / SAMPLE_RATE + pad)
        if out and s_t - out[-1][1] < min_gap:
            out[-1][1] = e_t
        else:
            out.append([s_t, e_t])
    return [[round(a, 3), round(b, 3)] for a, b in out if b - a >= min_speech]


def drop_edge_blips(segs: list[list[float]], max_len: float = 0.4,
                    min_gap: float = 1.0) -> list[list[float]]:
    """Remove isolated short segments at either end of the VAD output.

    FLEURS ja recordings carry recording start/stop events (dev/test: a click
    ~0.41 s before the file end, centroid ~4.7 kHz; train and leading ones:
    low-frequency thumps) that the energy VAD reports as speech. A first/last
    segment shorter than max_len separated from the rest by more than min_gap
    is treated as such an event. Read-speech sentences make a real isolated
    word of that shape unlikely; the filter never removes the only segment.
    """
    out = [list(s) for s in segs]
    while len(out) >= 2 and out[-1][1] - out[-1][0] < max_len and out[-1][0] - out[-2][1] > min_gap:
        out.pop()
    while len(out) >= 2 and out[0][1] - out[0][0] < max_len and out[1][0] - out[0][1] > min_gap:
        out.pop(0)
    return out


def has_interior_blip(segs: list[list[float]], max_len: float = 0.4, min_gap: float = 1.0) -> bool:
    """True if a short segment sits isolated (gap > min_gap on both sides) inside the clip."""
    return any(segs[i][1] - segs[i][0] < max_len and segs[i][0] - segs[i - 1][1] > min_gap
               and segs[i + 1][0] - segs[i][1] > min_gap for i in range(1, len(segs) - 1))


# synth_vad trims the source audio together with its labels, so dropping a real edge
# word only shortens the source; under-dropping would push utt/eou past the speech.
STRICT_EDGE = {"max_len": 0.8, "min_gap": 0.3}


def normalize_level(x: np.ndarray, target_rms_db: float = -23.0, max_peak: float = 0.95) -> tuple[np.ndarray, float]:
    """Scale toward target RMS without exceeding max_peak. Returns (y, gain_db).

    Needed because some FLEURS ja recordings (mostly female speakers) sit near
    -60 dBFS; rejecting them as 'too quiet' removed every female speaker.
    """
    r = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12)
    p = float(np.max(np.abs(x))) if len(x) else 0.0
    if p <= 0:
        return x, 0.0
    g = min(10 ** (target_rms_db / 20) / r, max_peak / p)
    return (x * g).astype(np.float32), round(20 * float(np.log10(g)), 2)


def check(x: np.ndarray, m: dict, *, min_dur: float = 0.5, max_dur: float = 30.0,
          max_clip: float = 0.001, min_snr: float = 5.0, min_rms_db: float = -50.0) -> list[str]:
    """Return list of reasons to reject (empty = keep). Run after normalize_level().

    min_snr is deliberately loose: the percentile SNR estimate is biased low on
    tightly trimmed clips. Use quality.snr_est_db to filter further downstream.
    """
    reasons = []
    dur = len(x) / SAMPLE_RATE
    if dur < min_dur:
        reasons.append("too_short")
    if dur > max_dur:
        reasons.append("too_long")
    if m["clip_ratio"] > max_clip:
        reasons.append("clipping")
    if m["snr_est_db"] < min_snr:
        reasons.append("low_snr")
    if m["rms_db"] < min_rms_db:
        reasons.append("too_quiet")
    return reasons
