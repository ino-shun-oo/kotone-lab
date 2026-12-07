"""Kotone ML — 小型 VAD / 日本語音素 CTC モデルの学習パイプライン（ML部門）。

実行例は models/README.md を参照。PYTHONPATH に models/ を含めて使う。
"""

from pathlib import Path

KOTONE_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_RATE = 16000
HOP = 160
N_MELS = 80
