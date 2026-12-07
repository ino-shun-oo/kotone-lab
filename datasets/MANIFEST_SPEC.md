# Kotone データマニフェスト仕様 v0.1

暫定の共通仕様（16kHz・モノラル・PCM、JSONL）に基づく。変更時はこの版番号を上げる。

## 1. ファイル配置

| 種類 | 置き場所 | Git |
|---|---|---|
| 変換済み音声 | `datasets/<name>/processed/wav/<split>/<file>.wav` | 管理しない |
| マニフェスト | `datasets/<name>/processed/manifests/<split>.jsonl` | 管理しない（再生成可能） |
| 除外行 | `datasets/<name>/processed/manifests/rejects.jsonl` | 管理しない |
| 統計 | `datasets/<name>/stats.json` | 管理する |
| テストセット凍結情報 | `datasets/<name>/test_freeze.json`（ID と SHA-256 のみ） | 管理する |

- `split` は `train` / `dev` / `test`。
- **テストセットの版管理**：`test_freeze.json` には `version` と `history` を持たせる。
  - テストの音声・ラベル・ID のどれかが変わると、ハッシュが一致しなくなる。このとき `build_fleurs.py --test-version X.Y`（再ラベルの場合は `python -m kdata.manifest ... --version X.Y`）で新しい版を指定しないと、処理を中止する。
  - 版を上げる場合は、**コミットする前に評価（QA）の担当に通知する**。測定済みの結果と比較できなくなるため。
- 1行1発話（または1クリップ）の UTF-8 JSON。改行は LF。

## 2. 音声形式

- 16,000 Hz、モノラル、16-bit PCM WAV（RIFF）。
- 読み込み後は float32、値域 [-1, 1] を前提とする（`kdata.audio.read_wav`）。

## 3. フィールド

| フィールド | 型 | 必須 | 内容 |
|---|---|---|---|
| `id` | str | ○ | `<dataset>-<split>-<元ID>`。全データセットで一意 |
| `dataset` | str | ○ | `fleurs_ja`、`synth_vad` など |
| `split` | str | ○ | `train` / `dev` / `test` |
| `audio` | str | ○ | リポジトリルートからの相対パス（POSIX 区切り） |
| `sr` | int | ○ | 常に 16000 |
| `num_samples` | int | ○ | サンプル数 |
| `duration` | float | ○ | 秒 |
| `speaker` | str / null |  | 話者ID。不明なら null（FLEURS は話者IDがないため null） |
| `gender` | str / null |  | `male` / `female` / `other` / null |
| `text_raw` | str / null |  | 元の書き起こし |
| `text` | str / null |  | 正規化済みテキスト（NFKC、句読点統一、括弧・引用符除去。`kdata.text.normalize`） |
| `phonemes` | str / null |  | 空白区切りの OpenJTalk 音素。ポーズは `pau`。無声化母音は大文字（`A I U E O`） |
| `kana` | str / null |  | カタカナ読み |
| `accent` | str / null |  | 韻律記号付き音素列（後述） |
| `vad` | [[float, float]] |  | 発話区間 [開始秒, 終了秒] |
| `utt` | [[float, float]] |  | 発話領域 [開始秒, 終了秒]。元音声を区間の外側で切り詰め、外側は生成した無音・雑音なので、構成上正確（`synthetic:exact`）。synth_vad のみ |
| `eou` | [float] |  | 発話終了時刻（秒）。`utt` の終端と同じ（`synthetic:exact`）。synth_vad のみ |
| `turn_end` | float |  | クリップ内の最終発話の終了時刻。synth_vad のみ |
| `quality` | object |  | `rms_db`、`peak`、`clip_ratio`、`snr_est_db` |
| `source` | object |  | 元ファイル名、元のサンプリング周波数など |
| `sources` | [str] |  | synth_vad が使った元発話の `id` |
| `augment` | object |  | synth_vad の拡張パラメータ（`rir`、`noise`、`snr_db`） |
| `license` | object | ○ | 構成要素ごとのライセンス |
| `label_source` | object | ○ | 各ラベルの出典。`auto:` は自動ラベルで、正解ラベル（gold）ではない |
| `reject` | [str] |  | rejects.jsonl のみ。除外理由 |

null は「ラベルなし」を意味する。推測値で埋めない。

## 4. 韻律記号（`accent`）

jsut-label の e2e_symbol と同じ記号体系（ESPnet の `pyopenjtalk_g2p_prosody` と同じアルゴリズム）。

| 記号 | 意味 |
|---|---|
| `^` | 文頭 |
| `$` | 文末（平叙） |
| `?` | 文末（疑問） |
| `_` | ポーズ |
| `#` | アクセント句境界 |
| `[` | ピッチ上昇 |
| `]` | アクセント核（下降） |

`accent` 列では、無声化母音を小文字に戻している。

## 5. フレームラベル（VAD / EOU）

- ホップ 10ms（160サンプル）。フレーム i は [i×0.01, (i+1)×0.01) 秒を表す。
- `kdata.loader.segments_to_frames(vad, num_samples)` → 0/1 の uint8 配列。
- `kdata.loader.eou_frames(eou, num_samples)` → 発話終了フレームだけが 1。

## 6. 音素語彙

`kdata.loader.PhonemeVocab`：

| id | 記号 |
|---|---|
| 0 | `<blank>`（CTC） |
| 1 | `<unk>` |
| 2〜 | `kdata.text.phoneme_inventory()` の固定順（`pau a i u e o A I U E O N cl k ky …`） |

語彙の順序は変更しない。追加する場合は末尾に足す。

## 7. ラベルの信頼度

| ラベル | 出典 | 注意 |
|---|---|---|
| `phonemes` / `kana` / `accent` | pyopenjtalk-plus による自動 G2P | 読み誤りがありうる（特に固有名詞・数字） |
| `vad`（fleurs_ja） | エネルギー閾値による自動検出＋端の録音イベント除去（`auto:energy+edge_blip_filter`） | 正解ラベルではない。FLEURS の録音開始・停止時のクリック音や衝撃音を発話と誤検出するため、両端にある 0.4秒未満で他の区間から1秒超離れた区間を除く（テスト v1.2）。これより長い・近いイベントは残りうる。`label_source.vad_reliable` が false の行（推定SNR 20dB未満）は発話を過少検出する傾向がある（SNR 12dB未満では発話率の中央値が0.18）ため、VAD学習・評価には使わない |
| `utt` / `eou` / `turn_end`（synth_vad） | 構成上正確（`synthetic:exact`） | VAD・EOU の主評価用。境界の外側に元音声は存在しない。元発話は端の録音イベントを厳しめに除いて（0.8秒未満で0.3秒超離れた端の区間）から切り詰める（test_freeze v2.0）。発話から0.2秒以内のイベントは発話と結合されるため、0.3秒未満の境界誤差は残りうる。selfcheck が「各 `utt` の両端が発話区間であること」を検査する |
| `vad`（synth_vad） | 元発話の自動 VAD を、切り詰めて配置時刻でずらしたもの | 発話内部のポーズ位置は自動検出。元発話は `vad_reliable` が true で、内部に孤立した短い区間（0.4秒未満・前後1秒超）がないものだけ |

評価で使う場合は、自動ラベルであることを明記すること。
