"""QA reference baselines. NOT Kotone models.

EnergyVAD is a simple adaptive-threshold detector used to (1) exercise the benchmark
before ML/SE models exist and (2) serve as the floor that a Kotone VAD must beat.
"""

from __future__ import annotations

import math
from typing import Sequence


class EnergyVAD:
    """Frame-energy VAD with adaptive noise floor and hangover. Supports streaming.

    Streaming API: reset(), process(chunk) -> finalized segments, flush() -> remaining segments.
    Offline API: detect(samples, sr) -> segments.
    """

    name = "qa-baseline-energy-vad"
    is_mock = False
    is_baseline = True

    def __init__(self, sr: int = 16000, hop_s: float = 0.01, margin_db: float = 9.0,
                 hangover_s: float = 0.35, min_speech_s: float = 0.1, init_frames: int = 10):
        self.sr = sr
        self.hop = int(round(hop_s * sr))
        self.hop_s = self.hop / sr
        self.margin_db = margin_db
        self.hangover = int(round(hangover_s / self.hop_s))
        self.min_speech = int(round(min_speech_s / self.hop_s))
        self.init_frames = init_frames
        self.reset()

    def reset(self) -> None:
        self._buf: list[float] = []
        self._frame = 0
        self._floor: float | None = None
        self._init: list[float] = []
        self._start: int | None = None
        self._last_speech = -1

    def _db(self, frame: Sequence[float]) -> float:
        e = sum(v * v for v in frame) / len(frame)
        return 10 * math.log10(e + 1e-12)

    def _step(self, db: float, out: list) -> None:
        k = self._frame
        if self._floor is None:
            self._init.append(db)
            if len(self._init) >= self.init_frames:
                self._floor = sorted(self._init)[len(self._init) // 4]
            self._frame += 1
            return
        speech = db > self._floor + self.margin_db
        if speech:
            if self._start is None:
                self._start = k
            self._last_speech = k
        else:
            self._floor = 0.98 * self._floor + 0.02 * db if db < self._floor + 3 else self._floor
            if self._start is not None and k - self._last_speech > self.hangover:
                self._close(out)
        self._frame += 1

    def _close(self, out: list) -> None:
        if self._start is not None and self._last_speech - self._start + 1 >= self.min_speech:
            out.append((self._start * self.hop_s, (self._last_speech + 1) * self.hop_s))
        self._start = None

    def process(self, chunk: Sequence[float]) -> list[tuple[float, float]]:
        self._buf.extend(chunk)
        out: list = []
        h = self.hop
        i = 0
        while len(self._buf) - i >= h:
            self._step(self._db(self._buf[i:i + h]), out)
            i += h
        del self._buf[:i]
        return out

    def flush(self) -> list[tuple[float, float]]:
        out: list = []
        self._close(out)
        return out

    def detect(self, samples: Sequence[float], sr: int) -> list[tuple[float, float]]:
        if sr != self.sr:
            raise ValueError(f"EnergyVAD expects {self.sr} Hz, got {sr}")
        self.reset()
        segs = self.process(samples)
        segs += self.flush()
        return segs
