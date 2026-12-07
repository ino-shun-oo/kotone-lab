# Kotone 0.1-alpha 統合評価

- commit: 22c5111457df58ec47038edb8bf2aec92e0726e3 (bench code dirty: False)
- Windows-11-10.0.26300-SP0 / Python 3.13.5 / CPUs 12
- experiment: EXP-P0-QA-002
- FLEURS test freeze: version 1.1, n=648, verdict PASS
- model file `models/vad_tiny/kotone_model.json` sha256 33f1611f95feb17c…
- model file `models/vad_tiny/model.onnx` sha256 cd9f4cccf593c480…
- model file `models/vad_tiny/weights/model.pt` sha256 4004cab03795aef4…
- model file `models/phoneme_ctc/kotone_model.json` sha256 17bbdc3c3190d4af…
- model file `models/phoneme_ctc/model.onnx` sha256 6d73d42e59f6dfe7…
- model file `models/phoneme_ctc/weights/model.pt` sha256 7e3de0dda3bea28d…

## VAD

| モデル | データ | frame F1 | event F1 | 誤切断率 | 遅延判定率 | 見逃し率 | EOU miss | 誤EOU/クリップ | EOU遅延P50 | RTF | Peak RAM MiB | 備考 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qa_energy | 合成信号 | 0.971 | 0.917 | 0.083 | 0.000 | 0.000 | — | — | — | 0.0010 | 42 |  |
| qa_energy | synth_vad test (vad) | 0.843 | 0.165 | 0.139 | 0.380 | 0.224 | 0.595 | 3.37 | 0.003 | 0.0010 | 73 | VAD reference labels are automatic or unspecified, not gold: F1 is agreement, not accuracy |
| qa_energy | synth_vad test (utt) | 0.844 | 0.129 | 0.649 | 0.186 | 0.007 | 0.595 | 3.37 | 0.003 | 0.0010 | 73 |  |
| se_energy | 合成信号 | 0.949 | 0.692 | 0.250 | 0.000 | 0.000 | — | — | — | 0.0003 | 53 | model is a mock: results excluded from performance evaluation |
| se_energy | synth_vad test (vad) | 0.853 | 0.150 | 0.221 | 0.207 | 0.333 | 0.746 | 5.77 | 0.062 | 0.0002 | 84 | VAD reference labels are automatic or unspecified, not gold: F1 is agreement, not accuracy; model is a mock: results exc |
| se_energy | synth_vad test (utt) | 0.797 | 0.068 | 0.790 | 0.058 | 0.010 | 0.746 | 5.77 | 0.062 | 0.0002 | 84 | model is a mock: results excluded from performance evaluation |
| ml_vad_tiny | 合成信号 | 0.872 | 0.088 | 0.000 | 0.100 | 0.000 | — | — | — | 0.0025 | 83 |  |
| ml_vad_tiny | synth_vad test (vad) | 0.938 | 0.409 | 0.057 | 0.136 | 0.232 | 0.378 | 3.94 | 0.076 | 0.0010 | 141 | VAD reference labels are automatic or unspecified, not gold: F1 is agreement, not accuracy |
| ml_vad_tiny | synth_vad test (utt) | 0.856 | 0.009 | 0.976 | 0.003 | 0.000 | 0.378 | 3.94 | 0.076 | 0.0010 | 139 |  |

## ASR（FLEURS ja test）

| モデル | n | PER | PER 95%CI | Kana CER | CER(漢字かな, 参考) | RTF | Peak RAM MiB | 備考 |
|---|---|---|---|---|---|---|---|---|
| ml_phoneme_ctc | 648 | 0.459 | 0.451–0.466 | 0.657 | 1.107 | 0.0057 | 146 |  |

注：合成信号での値はパイプライン検証用です。PER・Kana CER の参照は自動ラベル（pyopenjtalk-plus）で、正解ラベル（gold）ではありません。PER は pau を除外し、無声化母音を小文字に統合して計算しています。VRAM は測定していません。
synth_vad の `vad` ラベルは発話内部の区切りが自動検出（音声活動の評価用）、`utt` は発話領域全体で構成上正確（終端検出・EOU の評価用。発話内の休止で区間を分割する VAD は `utt` に対し誤切断として数えられる）。
