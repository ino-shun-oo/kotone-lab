<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/banner-lab-dark.png">
    <img alt="Kotone lab — training, data and benchmarks for Kotone" src="docs/assets/brand/banner-lab-light.png" width="100%">
  </picture>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-F0522D"></a>
  <img alt="Stage: 0.1-alpha" src="https://img.shields.io/badge/stage-0.1--alpha-F5A623">
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-111111">
</p>

<p align="center"><a href="README.ja.md">日本語</a> · <a href="#setup">Setup</a> · <a href="benchmarks/README.md">Benchmarks</a> · <a href="datasets/MANIFEST_SPEC.md">Manifest spec</a> · <a href="https://github.com/ino-shun-oo/kotone">kotone</a></p>

kotone-lab is where [Kotone](https://github.com/ino-shun-oo/kotone)'s models are trained and measured. It holds the training code, the scripts that fetch and prepare datasets, the benchmark suite and a record of every experiment. The runtime and SDK live in the kotone repository.

> [!IMPORTANT]
> This repository contains no trained weights and no dataset audio. Datasets are rebuilt from their public sources with the scripts in `datasets/kdata/`. Benchmark figures use automatic reference labels, not gold labels.

## Contents

| Path | What it is |
| --- | --- |
| [models/kotone_ml](models/kotone_ml/) | Model definitions, training, evaluation and ONNX export (PyTorch, CPU) |
| `models/<name>/kotone_model.json` | Model manifests. The weights (`model.onnx`) are not included |
| [datasets](datasets/) | Fetch and preparation scripts (`kdata/`), the [manifest spec](datasets/MANIFEST_SPEC.md), and each dataset's sources and statistics |
| [benchmarks](benchmarks/) | VAD and ASR evaluation suite (`kotone_bench`) and [results](benchmarks/results/) |
| [experiments](experiments/) | Conditions and results of each experiment |
| [tests](tests/) | Tests for the benchmark tools and the link to kotone |

## Setup

Clone kotone next to this repository. uv picks it up through `tool.uv.sources` in `pyproject.toml`.

```text
<workspace>/
├── kotone/
└── kotone-lab/
```

```sh
uv venv --python 3.13 .venv
uv pip install --python .venv -e ".[ml,data,dev]"
python -m unittest discover -s tests -t .
```

PyTorch comes from the CPU-only index; only uv reads that setting. With pip, install kotone first and add `--extra-index-url https://download.pytorch.org/whl/cpu`.

## Datasets

Dataset audio is not included. Sources and licenses are listed in each `datasets/<name>/README.md`. Third-party material used to train the research models is listed in [models/README.md](models/README.md).

## Contributing

Issues and pull requests are welcome through [GitHub Issues](../../issues). Do not attach recordings of real people's voices or any personal data.

## License

The code is licensed under the [Apache License 2.0](LICENSE). Model weights and material derived from datasets are not covered by it. The name "Kotone" and the Kotone logo are not covered by the license either.
