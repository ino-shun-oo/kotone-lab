# datasets/ — データ準備

## 提供中のデータ

| 名前 | 内容 | 規模 | ライセンス |
|---|---|---|---|
| `fleurs_ja` | FLEURS 日本語の読み上げ音声。自動の音素・カナ・韻律・VAD ラベル付き | train 2,292（7.4h）／dev 266（0.9h）／test 648（2.4h） | 音声 CC-BY-4.0、テキスト CC-BY-SA-4.0 |
| `synth_vad` | VAD・EOU 用の合成クリップ（雑音・残響付き） | train 1,000（5.9h）／dev 150（0.88h）／test 150（0.87h） | fleurs_ja・SLR26 からの派生 |
| `slr26_rir` | シミュレーションRIR（データ拡張用） | 60,000 個 | Apache-2.0 |

`fleurs_ja` には、短時間で実験するための train の部分集合（`train_10m`、`train_1h`、`train_5h`）がある。性別のバランスを取って抽出している。

## 使い方

- 仕様：[MANIFEST_SPEC.md](MANIFEST_SPEC.md)
- ローダー：`datasets/kdata/loader.py`
- 各データセットの出典・処理・分割：各ディレクトリの README.md

```python
import sys; sys.path.insert(0, "datasets")
from kdata.loader import ManifestDataset, PhonemeVocab, torch_dataset
ds = ManifestDataset("datasets/fleurs_ja/processed/manifests/train.jsonl")
```

## 再構築

ルートの `.venv` に `pip install .[data]` が入っている前提。

```powershell
python datasets/kdata/fetch.py datasets/fleurs_ja/sources.json
python datasets/kdata/fetch.py datasets/slr26_rir/sources.json
.venv\Scripts\python.exe datasets/kdata/build_fleurs.py
.venv\Scripts\python.exe datasets/kdata/synth_vad.py
.venv\Scripts\python.exe datasets/kdata/subset.py datasets/fleurs_ja/processed/manifests/train.jsonl 10m 1h 5h
.venv\Scripts\python.exe datasets/kdata/selfcheck.py
```

## ストレージ（2026-12-07 実測）

| 内訳 | 容量 |
|---|---|
| 元アーカイブ | 1.9GB |
| fleurs_ja の変換済みデータ | 1.2GB |
| synth_vad | 0.94GB |
| SLR26 | 0.17GB |
| **合計** | **約4.2GB** |

元アーカイブは、再構築が不要になれば削除できる（1.9GB 減る）。

## 方針

- 利用条件が不明なデータは取得しない。
- データ本体・マニフェストは Git の管理対象外。
- 統計・凍結ハッシュ・出典は Git で管理する。
