# benchmarks/results — 評価結果

QA の評価スイート（`python -m kotone_bench.suite`）の出力です。各ディレクトリの `summary.md` に表、`suite.json` に測定環境・コミット・凍結検証・モデルファイルの sha256、項目ごとの JSON に詳細があります。

| ディレクトリ | 内容 |
|---|---|
| `alpha-2026-12-07/` | 初回測定（fleurs_ja test v1.1、synth_vad 修正前）。synth_vad の `utt`・EOU 指標はラベル不具合の影響を受けているため参考扱い |
| `alpha-2026-12-07-r2/` | DE のラベル修正後（synth_vad test v2.0、fleurs_ja test v1.2）。vad_tiny は ML-0005 |
| `alpha-2026-12-07-r3/` | vad_tiny を ML-0008 に差し替えた後。測定中に無関係なプロセスの CPU 負荷があり、RTF は参考値 |
| `alpha-2026-12-08-r4/` | phoneme_ctc を ML-0009 に差し替えた後（FLEURS test PER 0.459 → 0.285）。vad_tiny は ML-0008 のまま |

## 再現性

モデルの重み（`weights/`・`model.onnx`）は公開しません。`suite.json` には各モデルファイルの sha256 だけを記録しています。重みを持たない環境では、vad_tiny・phoneme_ctc の数値は再現できません。評価ツールとベースライン（`qa_energy`）の結果は再現できます。

各結果に記録されたコミット ID は、リポジトリ分割前の開発用リポジトリ（非公開）のものです。公開リポジトリには存在しません。

## 出典の表示

評価データとその派生物について、次を出典として表示します。

- **FLEURS**：Conneau et al., 2022, "FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech", arXiv:2205.12446（音声：CC-BY-4.0）
- **FLoRes**：Goyal et al., 2021（FLEURS のテキストの由来：CC-BY-SA-4.0 として扱う）
- **SLR26**（simulated RIRs、OpenSLR）：Apache-2.0。`synth_vad` の残響付加に使用
- 参照の読み・音素ラベルは pyopenjtalk-plus による自動付与で、人手の正解ラベルではありません

`*.hyp.jsonl`（FLEURS の音声に対するモデルの出力。参照テキストは含まない）は公開リポジトリに含めず、非公開で保管しています。各 `asr_*.json` の指標はこれらから算出したものです。

## ライセンス

- QA のコード（`benchmarks/kotone_bench/`、`tests/`）は Apache-2.0 です。
- 本ディレクトリの評価結果はデータ由来物です。そのライセンスは未決定です。決定までは `datasets/fleurs_ja/README.md` の扱い（テキスト由来の派生物は CC-BY-SA-4.0 を継承するとみなす）に従ってください。
