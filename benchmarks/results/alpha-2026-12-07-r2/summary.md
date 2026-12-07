# Kotone 0.1-alpha 統合評価

- commit: dbc941a75c0ddd8e4025db4c91de024e36d2aa7a (bench code dirty: False)
- Windows-11-10.0.26300-SP0 / Python 3.13.5 / CPUs 12
- experiment: EXP-P0-QA-002
- fleurs_ja test freeze: version 1.2, n=648, verdict PASS
- synth_vad test freeze: version 2.0, n=150, verdict PASS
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
| qa_energy | synth_vad test (vad) | 0.876 | 0.254 | 0.231 | 0.298 | 0.103 | 0.459 | 2.29 | -0.027 | 0.0011 | 64 | VAD reference labels are automatic or unspecified, not gold: F1 is agreement, not accuracy |
| qa_energy | synth_vad test (utt) | 0.877 | 0.208 | 0.476 | 0.153 | 0.014 | 0.459 | 2.29 | -0.027 | 0.0011 | 64 |  |
| se_energy | 合成信号 | 0.949 | 0.692 | 0.250 | 0.000 | 0.000 | — | — | — | 0.0003 | 53 | model is a mock: results excluded from performance evaluation |
| se_energy | synth_vad test (vad) | 0.875 | 0.182 | 0.347 | 0.211 | 0.098 | 0.435 | 4.23 | -0.004 | 0.0003 | 74 | VAD reference labels are automatic or unspecified, not gold: F1 is agreement, not accuracy; model is a mock: results exc |
| se_energy | synth_vad test (utt) | 0.869 | 0.110 | 0.616 | 0.109 | 0.014 | 0.435 | 4.23 | -0.004 | 0.0002 | 74 | model is a mock: results excluded from performance evaluation |
| ml_vad_tiny | 合成信号 | 0.872 | 0.088 | 0.000 | 0.100 | 0.000 | — | — | — | 0.0026 | 82 |  |
| ml_vad_tiny | synth_vad test (vad) | 0.964 | 0.445 | 0.061 | 0.155 | 0.088 | 0.119 | 1.49 | 0.068 | 0.0013 | 129 | VAD reference labels are automatic or unspecified, not gold: F1 is agreement, not accuracy |
| ml_vad_tiny | synth_vad test (utt) | 0.955 | 0.299 | 0.418 | 0.003 | 0.000 | 0.119 | 1.49 | 0.068 | 0.0013 | 129 |  |

## ASR（FLEURS ja test）

| モデル | n | PER | PER 95%CI | Kana CER | CER(漢字かな, 参考) | RTF | Peak RAM MiB | 備考 |
|---|---|---|---|---|---|---|---|---|
| ml_phoneme_ctc | 648 | 0.459 | 0.451–0.466 | 0.657 | 1.107 | 0.0064 | 146 |  |

注：合成信号での値はパイプライン検証用です。PER・Kana CER の参照は自動ラベル（pyopenjtalk-plus）で、正解ラベル（gold）ではありません。PER は pau を除外し、無声化母音を小文字に統合して計算しています。VRAM は測定していません。
synth_vad の `vad` ラベルは発話内部の区切りが自動検出（音声活動の評価用）、`utt` は発話領域全体で構成上正確（終端検出・EOU の評価用。発話内の休止で区間を分割する VAD は `utt` に対し誤切断として数えられる）。
