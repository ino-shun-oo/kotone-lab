# models/ — Kotone ML（0.1-alpha 試作）

ML部門の学習パイプライン（`kotone_ml/`）と学習済みモデルの置き場。

| パス | 内容 | Git |
|---|---|---|
| `kotone_ml/` | 特徴抽出（torch）・モデル定義・合成データ生成・学習・ONNX 書き出し・CPU 測定 | 管理する |
| `vad_tiny/` | 独自小型 VAD（因果的 CNN+GRU、約1.4万パラメータ）。`kotone_model.json` | 管理する |
| `phoneme_ctc/` | 日本語音素認識（Conv+BiGRU+CTC、約2.17M パラメータ）。`kotone_model.json` | 管理する |
| `*/model.onnx`, `*/weights/` | 学習済み重み | 管理しない（下記手順で再生成） |

**重要：現在のモデルは pyopenjtalk-plus の TTS（話者1名）による合成音声のみで学習している。**
評価値は合成音声上のものであり、実音声での認識性能を示すものではない（`experiments/ml/` 参照）。

## 再現手順（Windows / PowerShell、Kotone ルートで）

```powershell
$env:PYTHONPATH = "models;src"
.venv\Scripts\python -m kotone_ml.synth --out .tmp/ml/synth_v1 --n train=4000 dev=300 test=300
.venv\Scripts\python -m kotone_ml.train vad --data .tmp/ml/synth_v1 --exp ML-0001-vad-synth --minutes 7 --max-epochs 30
.venv\Scripts\python -m kotone_ml.train ctc --data .tmp/ml/synth_v1 --exp ML-0002-ctc-synth --minutes 30 --max-epochs 12
.venv\Scripts\python -m kotone_ml.export vad_tiny phoneme_ctc
.venv\Scripts\python -m kotone_ml.bench --exp ML-0003-cpu-bench
.venv\Scripts\python -m pytest models/kotone_ml/tests -q
```

環境：`.venv`（Python 3.13）に torch 2.15.0+cpu、onnx、onnxscript、soundfile を ML が導入。
numpy・onnxruntime・pyopenjtalk-plus は SE が導入（依存関係の管理は SE の `pyproject.toml`）。

## 他部門とのインターフェース

- 特徴量：SE の `kotone.audio.features.log_mel` と同一仕様（16kHz、n_fft 512、窓 400、hop 160、80 mel HTK、log 下限 1e-10）。
  `kotone_ml.features.LogMel` は数値一致を単体テストで確認している（最大誤差 約2e-5）。
- ONNX 契約（SE ランタイム）：VAD `features[1,T,80] → prob[1,T]`（10ms）、ASR `features[1,T,80] → log_probs[1,T',V]`（20ms、CTC blank=0）。
  正規化（CMVN）はモデル内部に含むので、入力は生の対数メルでよい。
- 音素語彙：DE の `kdata.loader.PhonemeVocab` と同一（0=`<blank>`、1=`<unk>`、OpenJTalk 43 音素）。
- 実データへの切り替え：DE のマニフェスト（`datasets/*/processed/manifests/*.jsonl`）に対応したデータセットクラスを `train.py` に追加する予定。

## ライセンスと出典

- **コード**（`models/kotone_ml/` と各 `kotone_model.json`）：Apache-2.0。
- **依存パッケージ**：リポジトリには含めず、pip などで各自インストールする。ライセンスはインストール済みのメタデータで確認した（2026-12-07）。torch 2.15.0（Apache-2.0 ほか BSD 系の複合）、onnx 1.23.2（Apache-2.0）、onnxscript 0.7.2（MIT）、soundfile 0.14.0（BSD-3-Clause）、onnxruntime 1.32.0（MIT）、numpy 2.5.5（BSD-3-Clause ほか）、pyopenjtalk-plus 0.4.1.post10（MIT）。
- **モデルの重み**（`weights/`・`model.onnx`）：Git 管理外で、公開しない。社内で配布する場合も、少なくとも下記の学習データの出典を添える。

### 学習データの出典（重みに関係するもの）

| データ | 使い方 | ライセンス・出典 |
|---|---|---|
| 合成音声（ML 独自生成、`kotone_ml.synth`） | ML-0001・ML-0002 の学習。文章は ML が独自に作成 | 音声は pyopenjtalk-plus（MIT）同梱の HTS Voice "Mei"（Copyright (c) 2009-2013 Nagoya Institute of Technology、CC BY 3.0、MMDAgent Project Team 公開）で合成。読みの辞書は NAIST-jdic（Copyright (c) 2009 Nara Institute of Science and Technology、BSD 系） |
| FLEURS ja（DE、`datasets/fleurs_ja`） | ML-0004 の学習・評価 | 音声 CC-BY-4.0（google/fleurs）。テキストは FLoRes 由来で CC-BY-SA-4.0。音素ラベルは pyopenjtalk-plus による自動付与 |
| synth_vad（DE、`datasets/synth_vad`） | ML-0005・ML-0008 の学習・評価 | FLEURS の音声（CC-BY-4.0）に SLR26 の RIR（Apache-2.0）と合成雑音を合成 |

データセットのライセンスの詳細は DE の各 README（`datasets/*/README.md`）を正とする。
実験結果（`experiments/ml/`）には、FLEURS の文や音素列を残さない（2026-12-07 に例示を削除）。
