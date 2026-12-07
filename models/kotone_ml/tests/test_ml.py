"""ML パイプラインの単体テスト（軽量・CPU 数秒）。

    PYTHONPATH="models;src" python -m pytest models/kotone_ml/tests -q
"""

import numpy as np
import pytest
import torch

from kotone_ml import vocab
from kotone_ml.features import log_mel_np, n_frames
from kotone_ml.metrics import edit_distance, frame_prf, per
from kotone_ml.nets import PhonemeCTC, TinyVAD


@pytest.mark.parametrize("n", [400, 12345, 16000, 16001])
def test_logmel_matches_se_reference(n):
    ref = pytest.importorskip("kotone.audio.features")
    x = (np.random.default_rng(n).standard_normal(n) * 0.1).astype(np.float32)
    a, b = log_mel_np(x), ref.log_mel(x)
    assert a.shape == b.shape == (n_frames(n), 80)
    assert np.abs(a - b).max() < 1e-3


def test_vocab_matches_de_loader():
    import sys
    from kotone_ml import KOTONE_ROOT

    sys.path.insert(0, str(KOTONE_ROOT / "datasets"))
    kl = pytest.importorskip("kdata.loader")
    assert kl.PhonemeVocab().symbols == vocab.SYMBOLS


def test_ctc_greedy_and_metrics():
    lp = np.log(np.eye(5)[[0, 2, 2, 0, 2, 3, 3, 0]] + 1e-6)
    assert vocab.ctc_greedy(lp) == [2, 2, 3]
    assert edit_distance("kitten", "sitting") == 3
    assert per([["a", "pau", "b"]], [["a", "b"]]) == 0.0
    assert frame_prf(np.array([1, 1, 0, 0]), np.array([1, 0, 0, 1]))["f1"] == pytest.approx(0.5)


def test_model_shapes():
    x = torch.randn(1, 101, 80)
    assert TinyVAD()(x).shape == (1, 101)
    m = PhonemeCTC(len(vocab.SYMBOLS)).eval()
    out = m(x)
    assert out.shape == (1, int(m.out_lengths(torch.tensor(101))), len(vocab.SYMBOLS))
    assert torch.allclose(out.exp().sum(-1), torch.ones(out.shape[:2]), atol=1e-4)


def test_vad_is_causal():
    m = TinyVAD().eval()
    x = torch.randn(1, 50, 80)
    y = x.clone()
    y[:, 30:] += 5.0
    with torch.no_grad():
        assert torch.allclose(m(x)[:, :30], m(y)[:, :30], atol=1e-6)
