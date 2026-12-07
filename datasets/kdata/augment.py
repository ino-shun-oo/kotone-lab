"""Data augmentation primitives (numpy, float32, 16 kHz). Deterministic given an RNG.

Noise is generated synthetically (white / pink / brown / hum) so it carries no
licence or speech-contamination risk; RIRs come from OpenSLR SLR26 (Apache-2.0).
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np

from . import SAMPLE_RATE
from .audio import read_wav_bytes, to_common

NOISE_KINDS = ("white", "pink", "brown", "hum")


def colored_noise(n: int, kind: str, rng: np.random.Generator) -> np.ndarray:
    if kind == "hum":
        t = np.arange(n) / SAMPLE_RATE
        f0 = rng.choice([50.0, 60.0])
        y = sum(np.sin(2 * np.pi * f0 * k * t + rng.uniform(0, 6.28)) / k for k in range(1, 6))
        y = y + 0.05 * rng.standard_normal(n)
    else:
        spec = np.fft.rfft(rng.standard_normal(n))
        f = np.fft.rfftfreq(n, 1 / SAMPLE_RATE)
        f[0] = f[1] if len(f) > 1 else 1.0
        exponent = {"white": 0.0, "pink": 0.5, "brown": 1.0}[kind]
        y = np.fft.irfft(spec / f**exponent, n)
    y = y.astype(np.float32)
    return y / (np.sqrt(np.mean(y**2)) + 1e-9)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12)


def add_noise(speech: np.ndarray, noise: np.ndarray, snr_db: float, ref_rms: float | None = None) -> np.ndarray:
    """Mix noise at the given SNR (relative to ref_rms, default: speech RMS)."""
    ref = ref_rms if ref_rms is not None else rms(speech)
    scale = ref / (rms(noise) * 10 ** (snr_db / 20))
    return (speech + scale * noise[: len(speech)]).astype(np.float32)


def apply_rir(x: np.ndarray, rir: np.ndarray) -> np.ndarray:
    rir = rir / (np.max(np.abs(rir)) + 1e-9)
    n = len(x) + len(rir) - 1
    nfft = 1 << (n - 1).bit_length()
    y = np.fft.irfft(np.fft.rfft(x, nfft) * np.fft.rfft(rir, nfft), nfft)[: len(x)]
    return (y * (rms(x) / rms(y))).astype(np.float32)


def speed(x: np.ndarray, factor: float) -> np.ndarray:
    """Speed perturbation by linear-interpolation resampling (changes pitch, like sox speed)."""
    n_out = int(round(len(x) / factor))
    return np.interp(np.arange(n_out) * factor, np.arange(len(x)), x).astype(np.float32)


def gain(x: np.ndarray, db: float) -> np.ndarray:
    return np.clip(x * 10 ** (db / 20), -1.0, 1.0).astype(np.float32)


class RIRBank:
    """Lazily loads RIRs straight from sim_rir_16k.zip (no extraction to disk)."""

    def __init__(self, zip_path: str | Path, max_items: int = 2000, seed: int = 0):
        self.zip_path = Path(zip_path)
        with zipfile.ZipFile(self.zip_path) as z:
            names = sorted(n for n in z.namelist() if n.lower().endswith(".wav"))
        rng = np.random.default_rng(seed)
        self.names = list(rng.permutation(names)[:max_items]) if names else []
        self._zip = None

    def __len__(self) -> int:
        return len(self.names)

    def sample(self, rng: np.random.Generator) -> tuple[str, np.ndarray]:
        if self._zip is None:
            self._zip = zipfile.ZipFile(self.zip_path)
        name = self.names[int(rng.integers(len(self.names)))]
        x, sr = read_wav_bytes(self._zip.read(name))
        return name, to_common(x, sr)
