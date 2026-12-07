"""小型モデル定義。入力はすべて (B, T, 80) の対数メル（SE 共通仕様）。正規化はモデル内のバッファで行う。"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class CMVN(nn.Module):
    def __init__(self, dim: int = 80):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))

    def forward(self, x):
        return (x - self.mean) / self.std


def _rnn(rnn: nn.GRU, x: torch.Tensor, lengths: torch.Tensor | None) -> torch.Tensor:
    if lengths is None:
        return rnn(x)[0]
    packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
    return pad_packed_sequence(rnn(packed)[0], batch_first=True, total_length=x.shape[1])[0]


class TinyVAD(nn.Module):
    """因果的（未来フレームを見ない）CNN+GRU。10ms フレームごとの発話確率を出す。約1.4万パラメータ。"""

    def __init__(self, n_mels: int = 80, ch: int = 32, hidden: int = 32):
        super().__init__()
        self.cmvn = CMVN(n_mels)
        self.k = 3
        self.conv = nn.Conv1d(n_mels, ch, self.k)
        self.gru = nn.GRU(ch, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def logits(self, feats: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        x = self.cmvn(feats).transpose(1, 2)
        x = torch.relu(self.conv(nn.functional.pad(x, (self.k - 1, 0)))).transpose(1, 2)
        return self.out(_rnn(self.gru, x, lengths)).squeeze(-1)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:  # ONNX: features [1,T,80] → prob [1,T]
        return torch.sigmoid(self.logits(feats))


class PhonemeCTC(nn.Module):
    """Conv1d（時間方向 1/2 間引き）+ 双方向 GRU + CTC。出力は 20ms ごと。"""

    def __init__(self, vocab: int, n_mels: int = 80, ch: int = 256, hidden: int = 192, layers: int = 3, dropout: float = 0.15):
        super().__init__()
        self.cmvn = CMVN(n_mels)
        self.conv = nn.Sequential(
            nn.Conv1d(n_mels, ch, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv1d(ch, ch, 3, padding=1), nn.ReLU(),
        )
        self.gru = nn.GRU(ch, hidden, num_layers=layers, batch_first=True, bidirectional=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden, vocab)

    @staticmethod
    def out_lengths(lengths: torch.Tensor) -> torch.Tensor:
        return (lengths - 1) // 2 + 1

    def logits(self, feats: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        x = self.conv(self.cmvn(feats).transpose(1, 2)).transpose(1, 2)
        ol = None if lengths is None else self.out_lengths(lengths)
        return self.out(self.drop(_rnn(self.gru, x, ol)))

    def forward(self, feats: torch.Tensor) -> torch.Tensor:  # ONNX: features [1,T,80] → log_probs [1,T',V]
        return torch.log_softmax(self.logits(feats), dim=-1)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
