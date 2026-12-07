"""Torch 版の対数メル特徴量。

SE の numpy 参照実装 kotone.audio.features.log_mel（暫定共通仕様）と同一パラメータ：
16kHz, n_fft=512, win=400 (periodic Hann, n_fft 内で中央配置), hop=160,
80 mel (HTK, 0–8000Hz, 正規化なし), log(max(mel_power, 1e-10)), center=True (reflect)。
フレーム数は 1 + len(x)//160。一致性は tests_ml/test_features.py で確認する。
"""

from __future__ import annotations

import numpy as np
import torch

SR, N_FFT, WIN, HOP, N_MELS, F_MIN, F_MAX, FLOOR = 16000, 512, 400, 160, 80, 0.0, 8000.0, 1e-10


def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m) / 2595.0) - 1.0)


def mel_filterbank() -> np.ndarray:
    freqs = np.linspace(0, SR / 2, N_FFT // 2 + 1)
    hz = _mel_to_hz(np.linspace(_hz_to_mel(F_MIN), _hz_to_mel(F_MAX), N_MELS + 2))
    fb = np.zeros((N_MELS, freqs.size), dtype=np.float32)
    for i in range(N_MELS):
        lo, c, hi = hz[i], hz[i + 1], hz[i + 2]
        up = (freqs - lo) / max(c - lo, 1e-9)
        dn = (hi - freqs) / max(hi - c, 1e-9)
        fb[i] = np.maximum(0.0, np.minimum(up, dn))
    return fb


class LogMel(torch.nn.Module):
    """(B, N) float32 波形 → (B, T, 80) 対数メル。"""

    def __init__(self):
        super().__init__()
        w = torch.hann_window(WIN, periodic=True)
        left = (N_FFT - WIN) // 2
        self.register_buffer("window", torch.nn.functional.pad(w, (left, N_FFT - WIN - left)), persistent=False)
        self.register_buffer("fb", torch.from_numpy(mel_filterbank()), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        spec = torch.stft(x, N_FFT, HOP, N_FFT, self.window, center=True, pad_mode="reflect", return_complex=True)
        power = spec.real**2 + spec.imag**2  # (B, F, T)
        mel = torch.matmul(self.fb, power)  # (B, M, T)
        return torch.log(torch.clamp(mel, min=FLOOR)).transpose(1, 2)


_LM = None


def log_mel_np(x: np.ndarray) -> np.ndarray:
    """numpy 入出力の便宜関数（torch 実装を使用）。"""
    global _LM
    if _LM is None:
        _LM = LogMel()
    with torch.no_grad():
        return _LM(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None])[0].numpy()


def n_frames(n_samples: int) -> int:
    return 1 + n_samples // HOP
