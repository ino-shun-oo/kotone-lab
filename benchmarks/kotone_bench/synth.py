"""Synthetic speech-like test signals with exact ground truth.

These are NOT speech. They are harmonic tones with an F0 contour, syllable-rate amplitude
modulation and background noise, so VAD segments and F0 are known exactly. Use them to check
that a pipeline works and to measure speed. Never report them as recognition accuracy.

Common provisional spec: 16 kHz, mono, PCM16 on disk, float32 in memory.
"""

from __future__ import annotations

import math
import random
import wave
from array import array
from dataclasses import dataclass, field
from pathlib import Path

SR = 16000
F0_HOP = 0.01  # seconds per F0 ground-truth frame


@dataclass
class Utterance:
    samples: array  # array('f'), float32 in [-1, 1]
    sr: int
    segments: list[tuple[float, float]]  # reference speech regions (internal pauses included)
    f0: list[float] = field(default_factory=list)  # per F0_HOP frame, 0 = unvoiced
    meta: dict = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return len(self.samples) / self.sr


def _gauss_noise(rng: random.Random, n: int, sigma: float) -> list[float]:
    return [rng.gauss(0.0, sigma) for _ in range(n)]


def make_utterance(seed: int, duration: float = 4.0, n_segments: int = 2, pause_inside: bool = False,
                   snr_db: float = 20.0, sr: int = SR, speech_level: float = 0.3) -> Utterance:
    """Build one utterance with `n_segments` speech regions separated by silence.

    pause_inside=True inserts a 0.3 s internal pause in the first segment; the reference still
    counts the whole segment as one utterance (tests mid-utterance truncation).
    """
    rng = random.Random(seed)
    n = int(duration * sr)
    x = [0.0] * n
    n_f0 = int(round(duration / F0_HOP))
    f0 = [0.0] * n_f0

    lead, tail = 0.4, 0.4
    usable = duration - lead - tail
    gap = 0.6
    seg_len = (usable - gap * (n_segments - 1)) / n_segments
    if seg_len < 0.5:
        raise ValueError("duration too short for the requested segments")

    segments: list[tuple[float, float]] = []
    t = lead
    for k in range(n_segments):
        s, e = t, t + seg_len
        segments.append((round(s, 6), round(e, 6)))
        pause = (s + seg_len * 0.45, s + seg_len * 0.45 + 0.3) if (pause_inside and k == 0) else None
        f0_start = rng.uniform(110, 240)
        f0_end = f0_start * rng.uniform(0.7, 1.2)  # declination / rise
        am_rate = rng.uniform(4.0, 6.5)  # ~ mora rate
        phase = 0.0
        i0, i1 = int(s * sr), int(e * sr)
        for i in range(i0, i1):
            tt = i / sr
            if pause and pause[0] <= tt < pause[1]:
                continue
            frac = (tt - s) / seg_len
            f = f0_start + (f0_end - f0_start) * frac
            phase += 2 * math.pi * f / sr
            env = 0.55 + 0.45 * math.sin(2 * math.pi * am_rate * (tt - s))
            edge = min(1.0, (tt - s) / 0.02, (e - tt) / 0.02)  # 20 ms ramps
            v = sum(math.sin(h * phase) / h for h in range(1, 6))
            x[i] += speech_level * 0.55 * env * edge * v
        for j in range(int(math.ceil(s / F0_HOP)), min(n_f0, int(e / F0_HOP))):
            tt = j * F0_HOP
            if pause and pause[0] <= tt < pause[1]:
                continue
            f0[j] = f0_start + (f0_end - f0_start) * (tt - s) / seg_len
        t = e + gap

    # Noise is scaled to the measured RMS of the speech-active samples, so snr_db is exact.
    active = [v for v in x if v != 0.0]
    speech_rms = math.sqrt(sum(v * v for v in active) / len(active))
    noise = _gauss_noise(rng, n, speech_rms / (10 ** (snr_db / 20)))
    x = [a + b for a, b in zip(x, noise)]

    samples = array("f", (max(-1.0, min(1.0, v)) for v in x))
    return Utterance(samples, sr, segments, f0,
                     {"seed": seed, "snr_db": snr_db, "pause_inside": pause_inside, "synthetic": True})


def make_corpus(n: int = 20, seed: int = 0, duration: float = 4.0) -> list[Utterance]:
    """Deterministic mixed corpus: SNR 30/20/10 dB, 1-3 segments, half with internal pauses."""
    out = []
    for i in range(n):
        out.append(make_utterance(seed * 100003 + i, duration=duration, n_segments=1 + i % 3,
                                  pause_inside=(i % 2 == 1), snr_db=(30.0, 20.0, 10.0)[i % 3]))
    return out


# --------------------------------------------------------------------------
# WAV I/O (PCM16 mono). SE's kotone.audio is the production path; this is QA's reference.
# --------------------------------------------------------------------------
def write_wav(path: str | Path, samples: array, sr: int = SR) -> None:
    pcm = array("h", (int(round(max(-1.0, min(1.0, v)) * 32767)) for v in samples))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def read_wav(path: str | Path) -> tuple[array, int]:
    with wave.open(str(path), "rb") as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError(f"expected mono PCM16, got ch={w.getnchannels()} width={w.getsampwidth()}")
        sr = w.getframerate()
        pcm = array("h")
        pcm.frombytes(w.readframes(w.getnframes()))
    return array("f", (v / 32768.0 for v in pcm)), sr
