# slr26_rir — OpenSLR SLR26 シミュレーション室内インパルス応答（16kHz）

| 項目 | 内容 |
|---|---|
| 出典 | Ko et al., ICASSP 2017。https://www.openslr.org/26/ |
| ライセンス | Apache 2.0（OpenSLR ページの記載、確認日 2026-12-07） |
| ファイル | `sim_rir_16k.zip`（178,818,025 バイト） |
| 用途 | 残響付与によるデータ拡張（`kdata.augment.RIRBank`） |
| 使い方 | zip から直接読み込む。展開してディスクに置くことはしない |

```powershell
python datasets/kdata/fetch.py datasets/slr26_rir/sources.json
```

- シミュレーションで作られたデータなので、上流の権利の問題は最も少ない。
- SLR28（実測RIR）は上流の条件を確認していないため使わない。
