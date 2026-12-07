# fleurs_ja — Google FLEURS 日本語（ja_jp）

## 出典とライセンス（確認日 2026-12-07）

| 項目 | 内容 | 根拠 |
|---|---|---|
| 提供元 | Google（Conneau et al., 2022, arXiv:2205.12446） | — |
| 取得元 | `huggingface.co/datasets/google/fleurs` の `data/ja_jp/`（ゲートなし、ログイン不要） | — |
| 音声 | CC-BY-4.0 | HF データセットカードの YAML `license: cc-by-4.0` |
| テキスト | FLoRes-101 由来。CC-BY-SA-4.0 として扱う | facebookresearch/flores の README（FLORES-200: CC-BY-SA 4.0）、gsarti/flores_101 のカード（CC BY-SA 4.0） |

- **表示義務**：音声・テキストとも、FLEURS（Conneau et al. 2022）と FLoRes（Goyal et al. 2021）を出典として表示する。
- **継承（SA）**：テキストに由来する派生物（書き起こし・ラベルのマニフェスト）は CC-BY-SA-4.0 を継承するとみなす。
- **未確定事項**：学習済み重みにライセンス義務が及ぶかは未確定（法務確認が必要な事項）。

## 取得と構築

```powershell
python datasets/kdata/fetch.py datasets/fleurs_ja/sources.json
.venv\Scripts\python.exe datasets/kdata/build_fleurs.py
.venv\Scripts\python.exe datasets/kdata/selfcheck.py
```

- 取得：`sources.json` にある URL・サイズ・SHA-256（HF LFS の oid）で検証する。
- G2P：pyopenjtalk-plus（`pip install .[data]`）が必要。

## 処理内容

1. 元音声（32-bit float WAV、16kHz）を 16-bit PCM、16kHz、モノラルに変換する。
2. 音量を正規化する（目標 RMS −23dBFS、ピーク 0.95 以下）。
   - 女性話者の多くが約 −60dBFS で収録されている。正規化しないと「小さすぎる」として全員除外されていた。
3. 除外条件：0.5秒未満または30秒超、元音声のクリップ率 0.1%超、推定SNR 5dB未満、テキストが空。
4. テキストを正規化し、自動 G2P で音素・カナ・韻律記号を付ける。
5. エネルギー VAD で発話区間を付け、両端の録音開始・停止イベント（0.4秒未満で1秒超離れた区間）を除く（テスト v1.2）。推定SNR 20dB 以上の行だけ `vad_reliable=true` とする。

## 分割とリーク対策

- FLEURS の公式分割（train / dev / test）を使う。公式には、学習と開発・評価で話者が重ならない。
- dev・test と正規化後のテキストが一致する train 行は除外する（`text_in_eval`）。
- test は `test_freeze.json` で ID と SHA-256 を凍結している。照合は `selfcheck.py` で行う。
- **話者IDがない**ため、話者単位の分割の検証と個人適応には使えない。

## 統計

`stats.json` を参照。
