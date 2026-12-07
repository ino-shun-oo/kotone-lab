# Kotone Bench（QA）

評価・測定ツールです（Kotone 0.1-alpha）。標準ライブラリだけで動きます。numpy が入っていれば、外部モデルには numpy 配列を渡します。
各指標の定義は `kotone_bench/metrics.py` の関数の説明に記載しています。

## 実行方法（リポジトリルートで実行）

```powershell
$env:PYTHONPATH = "benchmarks;src"
python -m kotone_bench vad --model kotone_bench.baselines:EnergyVAD     # 合成コーパスでの VAD 測定
python -m kotone_bench vad --model kotone.vad:detect                    # SE / ML の VAD
python -m kotone_bench vad-manifest datasets/<name>/processed/manifests/test.jsonl --model kotone.vad:detect
python -m kotone_bench asr --ref <manifest.jsonl> --hyp <hyp.jsonl>     # CER / Kana CER / PER（95%信頼区間付き）
python -m kotone_bench freeze datasets/fleurs_ja/test_freeze.json       # テストセットの凍結ハッシュを照合
python -m kotone_bench leak <train.jsonl> <dev.jsonl> <test.jsonl>      # 分割間の漏洩を検査
python -m unittest discover -s tests -t .                               # QA テスト（.venv で実行すると統合テストも走る）
```

記録は `.tmp/bench/` に出力されます（`--out` で変更可）。正式な測定記録は `benchmarks/results/` に置き、生データは `benchmarks/**/raw/` に置きます（`raw/` は Git 管理対象外）。

## 他部門との接続方法

| 対象 | 渡し方 |
|---|---|
| VAD | `module:attr` 形式で指定します。`detect(x, sr) -> [(start_s, end_s)]` を持つ関数またはクラスであれば動きます。`reset/process/flush` があれば、ストリーミング遅延と発話終了の判定遅延も測ります。 |
| ASR | 仮説を JSONL（`{"id", "text", "kana"?, "phonemes"?, "is_mock"?}`）で出力すると、DE のマニフェストと突き合わせて採点します。 |
| モック | `is_mock=True`（またはモジュールの `get_backend().is_mock`）を検出し、記録に異常として残します。モックの結果は性能評価に使いません。 |

## 注意

- 合成音声（`synth.py`）は音声ではありません。動作確認と速度測定に使うもので、認識精度としては報告しません。
- 参照ラベルの `label_source` が `auto:` の場合、F1 は自動ラベルとの一致度であって精度ではありません。
- VRAM は 0.1-alpha では測定しません（未測定と記録し、0 とは書きません）。Peak RAM はプロセス生存期間中のピークです。
