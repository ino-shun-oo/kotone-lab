<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/banner-lab-dark.png">
    <img alt="Kotone lab — Kotone の学習・データ・ベンチマーク" src="docs/assets/brand/banner-lab-light.png" width="100%">
  </picture>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-F0522D"></a>
  <img alt="Stage: 0.1-alpha" src="https://img.shields.io/badge/stage-0.1--alpha-F5A623">
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-111111">
</p>

<p align="center"><a href="README.md">English</a> · <a href="#セットアップ">セットアップ</a> · <a href="benchmarks/README.md">ベンチマーク</a> · <a href="datasets/MANIFEST_SPEC.md">マニフェスト仕様</a> · <a href="https://github.com/ino-shun-oo/kotone">kotone</a></p>

kotone-lab は、[Kotone](https://github.com/ino-shun-oo/kotone) のモデルを学習し、測定するためのリポジトリです。学習コード、データセットの取得・前処理スクリプト、ベンチマーク、実験ごとの記録を置いています。実行環境と SDK は kotone リポジトリにあります。

> [!IMPORTANT]
> 学習済みの重みとデータセットの音声は含みません。データセットは `datasets/kdata/` のスクリプトで公開元から作り直します。ベンチマークの数値は自動ラベルを参照にしたもので、正解ラベルではありません。

## 構成

| パス | 内容 |
| --- | --- |
| [models/kotone_ml](models/kotone_ml/) | モデル定義・学習・評価・ONNX 書き出し（PyTorch、CPU） |
| `models/<name>/kotone_model.json` | モデルのマニフェスト。重み（`model.onnx`）は含まない |
| [datasets](datasets/) | 取得・前処理スクリプト（`kdata/`）、[マニフェスト仕様](datasets/MANIFEST_SPEC.md)、各データセットの出典と統計 |
| [benchmarks](benchmarks/) | VAD・ASR の評価ツール（`kotone_bench`）と[結果](benchmarks/results/) |
| [experiments](experiments/) | 実験ごとの条件と結果 |
| [tests](tests/) | 評価ツールと kotone 連携のテスト |

## セットアップ

kotone をこのリポジトリの隣に置きます。uv は `pyproject.toml` の `tool.uv.sources` でそれを使います。

```text
<作業フォルダ>/
├── kotone/
└── kotone-lab/
```

```sh
uv venv --python 3.13 .venv
uv pip install --python .venv -e ".[ml,data,dev]"
python -m unittest discover -s tests -t .
```

PyTorch は CPU 版のインデックスから取得します。この設定を読むのは uv だけです。pip を使う場合は、先に kotone を入れ、`--extra-index-url https://download.pytorch.org/whl/cpu` を付けてください。

## データセット

データセットの音声は含みません。出典とライセンスは各 `datasets/<name>/README.md` にあります。研究用モデルの学習に使った第三者の素材は [models/README.md](models/README.md) にあります。

## コントリビューション

Issue とプルリクエストを [GitHub Issues](../../issues) で受け付けています。実在の人の声の録音や個人情報は添付しないでください。

## ライセンス

コードは [Apache License 2.0](LICENSE) です。モデルの重みとデータセットに由来するものは、このライセンスの対象外です。「Kotone」の名称とロゴも、このライセンスの対象外です。
