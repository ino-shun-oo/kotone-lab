# experiments/ml — ML 部門の実験記録

各実験の `result.json` は `python -m kotone_ml.train` / `kotone_ml.evaluate` / `kotone_ml.bench` が自動で書き出したもの（手修正は `note` に明記）。
生ログは `.tmp/ml/logs/<実験ID>.log`（Git 管理外）。数値はすべてこの PC（Ryzen 5 5500、CPU のみ、torch 2.15.0+cpu）で実測した値。

## データの区別（重要）

| 種別 | 内容 | 結果の扱い |
|---|---|---|
| synthetic | ML 独自生成。pyopenjtalk-plus の同梱 HTS 音声（**1話者**）で TTS し、速度・ピッチ・雑音をランダム化 | **実音声の性能ではない**。パイプラインの動作確認用 |
| synth_vad（DE） | FLEURS の実発話に無音・RIR・合成雑音を合成。ラベルは自動 | VAD の準実データ評価 |
| fleurs_ja（DE） | 実音声。ラベルは OpenJTalk による自動付与（gold ではない）。train は女性 84%、dev/test は男性 約88% | 実音声の評価。test（v1.1 凍結）は最終報告時に 1 回のみ使用 |

合成データの再生成（約 488MB、`.tmp/ml/synth_v1`）：

    PYTHONPATH=models .venv/Scripts/python -m kotone_ml.synth --out .tmp/ml/synth_v1 --n train=4000 dev=300 test=300 --seed 1

dev/test のテキストは train から除外。test_shift は速度 1.3〜1.45・半音 −7〜−5 の分布外条件。
生成物の sha256（先頭 8 桁）：dev 45960109、test 64ba1481、test_shift 87bd1c0a、train 36afb90f、stats e88eb661。

## 実験一覧

| ID | 内容 | データ | 主な結果 |
|---|---|---|---|
| ML-0001-vad-synth | vad_tiny（14,081 パラメータ）を合成データで学習。5 epoch / 469 秒 | synthetic | test フレーム F1 0.979（エネルギー基準 0.751）、test_shift 0.976。※epoch 4〜5 は誤って重複起動した学習と並走したため時間は参考値 |
| ML-0002-ctc-synth | phoneme_ctc（2,167,727 パラメータ）を合成データで学習。12 epoch / 1231 秒 | synthetic | test PER 0.025、雑音付き 0.047、test_shift 0.039。**FLEURS dev（実音声）ではゼロショット PER 0.750**（`eval_phoneme_ctc.json`） |
| ML-0003-cpu-bench | 学習ステップ時間のスレッド依存（batch 32 × 4 秒のダミー特徴量、データ読込・特徴抽出は含まない）と ONNX Runtime の RTF | ダミー入力 | CTC 学習：1T 4.54 s/step（28 音声秒/秒）→ 6T 3.22 s/step（39.7）、12T は 6T と同等。VAD 学習：1T 0.36 → 6T 0.17 s/step（747 音声秒/秒）。推論 10 秒音声：VAD 1.3 ms（1〜4T でほぼ同じ）、CTC 36.2 ms（1T、RTF 0.0036）→ 28.5 ms（4T） |
| ML-0004-ctc-fleurs-ft | ML-0002 の重みから FLEURS train で微調整（batch 16、lr 1e-3）。50 分上限で 6 epoch 中 2 epoch で停止 | fleurs_ja | dev PER 0.491→0.447、**test PER 0.454**、test_noisy 0.472（pau 除去） |
| ML-0005-vad-synthvad | ML-0001 の重みから synth_vad で微調整。5 epoch / 470 秒 | synth_vad | test F1 0.953（P 0.974 / R 0.932、エネルギー基準 0.691）。※test 150 クリップから 8 秒の切り出しを 300 回無作為に抽出した推定値。QA が全区間で測った正式値は F1 0.938 |
| ML-0006-dml-trial | DirectML（torch-directml、Python 3.12 の別環境 `.tmp/ml/dml-venv`）で GPU 学習を試行。RX 6400 は認識された | ダミー入力 | **vad_tiny・phoneme_ctc とも GPU では学習できない**：DirectML に GRU（`aten::_thnn_fused_gru_cell`）が無い。GRU を含まない畳み込みだけのネット（Kotone のモデルではない）では学習でき、0.077 s/step と CPU（6T）の 0.192 s/step より 2.5 倍速く、損失も一致 |
| ML-0007-vad-postprocess | vad_tiny の区間化設定（threshold・min_speech・min_silence・pad）を探索。区間化は SE の `probs_to_segments`、採点は QA の `event_prf1`（collar 0.2 s、`vad` ラベル） | synth_vad dev（DE 確定版 ed6d028） | 改善はほぼ threshold による。旧モデル（ML-0005）の event F1：既定 0.394、threshold 0.5 で最良 0.423、0.8〜0.85 で 約0.487。新モデル（ML-0008）＋ threshold 0.8・他は SE 既定：0.479（threshold 0.9〜0.95 ならさらに高いが探索範囲の端で、実音声で発話が分割されるため採らない）。FLEURS dev（vad_reliable の 156 本）のフレーム再現率／適合率：threshold 0.5 で 0.966/0.864、0.8 で 0.947/0.922 |
| ML-0008-vad-synthvad-v2 | ML-0005 の重みから DE 確定版 synth_vad（ed6d028）で再学習。4 epoch / 403 秒 | synth_vad | dev フレーム F1 0.9675。dev の event F1 は ML-0007 参照。result.json の test は学習スクリプトが自動で出す抽出推定値で、モデルの選択には使っていない |
| ML-0009-ctc-fleurs-long | ML-0004 の重みから FLEURS train で長く学習（20 epoch / 8462 秒、batch 16、lr 1e-3、雑音 0.3、スピード変換 0.85〜1.15 倍を確率 0.5、pack_padded なしで 1 step 約 2.9 秒） | fleurs_ja | **dev PER 0.447 → 0.289**（無声化母音を統合すると 0.283）。最後の数 epoch はほぼ横ばいで収束。test はモデル選択に使わず、学習後の自動評価も止めた（QA が測定） |

現在 `models/` にある重みは vad_tiny = ML-0008（threshold 0.8、postprocess は SE 既定と同値を明記）、phoneme_ctc = ML-0009。ML-0005 の重みは `.tmp/ml/vad_tiny_ml0005.pt` に退避。

## 既知の制約・注意

- ML-0001/0002/0004 の result.json には git コミットとデータ指紋がない（記録機能の追加前に開始したため）。ML-0004/0005 の `data_kind` は実行時に誤って「synthetic」と記録されたため手で修正した（`note` あり）。
- ML-0004 の学習は 1 step 約 13 秒（FLEURS の発話が長く、batch 16）。2 epoch で dev PER は改善中であり、収束していない。
- PER の定義は QA に合わせて pau を除去。無声化母音（A I U E O）の統合版は `per_merge_devoiced`（ML-0004 では未記録）。
- vad_tiny は約 −55dBFS の実雑音で誤検出することがある。SE 報告のクリップ（fleurs dev 10282008873026289596、先頭 4.5 秒）では誤検出フレームが ML-0001 の 157/450 から ML-0005 では 19/450 に減ったが、ゼロではない。
- QA の正式測定（`benchmarks/results/alpha-2026-12-07/summary.md`）：phoneme_ctc の FLEURS test PER 0.459（無声化母音を統合）。vad_tiny の synth_vad test フレーム F1 は 0.938。イベント F1 は 0.409（`vad` ラベル）と低いが、QA は当初の「細切れ」判定を撤回した（仮説区間は 1 クリップあたり 5.15、参照は 7.19。終了位置の誤差の中央値は +0.111 秒）。主因はモデルの境界精度と、参照区間の 36.5% が 0.3 秒未満であること（SE の分析）。`utt` / 発話終了（EOU）の指標は、dev/test の 60〜65% のクリップ（train では 5.5%）の末尾にある短い発話区間ラベルの影響を受けている可能性があり、DE が確認中。それまで EOU に合わせた調整はしない。
- ML-0006 の CPU 側（torch 2.4.1、lengths なし）では CTC の学習ステップが 0.91 s と、ML-0003（torch 2.15、pack_padded あり）の 3.22 s より速い。原因が torch のバージョンか pack_padded かは切り分けていない。
- QA の再測定（`benchmarks/results/alpha-2026-12-07-r3/summary.md`、3384e69 で測定）。synth_vad test v2.0 で ML-0005 → ML-0008：event F1 0.445→0.486、フレーム F1 0.964→0.965、EOU 見逃し 0.119→0.112 は改善。一方、EOU の誤検出 1.49→1.66 回/クリップ、`utt` に対する早切り 0.418→0.466 は悪化。150 クリップのため有意差は未検定。次に EOU に合わせて調整するときは、dev の EOU 誤検出も併せて見る。
- 再現性：モデルの重みは公開しない。重みがないと、vad_tiny・phoneme_ctc の数値はそのままでは再現できない。学習コード・合成データの生成・データ取得スクリプトは公開されるので、上記の手順で学習し直すことはできる（結果は乱数・環境によって変わり得る）。
- QA の再測定（`benchmarks/results/alpha-2026-12-08-r4`、3a425dc で測定）：phoneme_ctc（ML-0009）の FLEURS test PER は 0.459 → **0.285**（95% 信頼区間 0.279〜0.292）、カナ CER 0.657 → 0.470、RTF 0.0053、メモリ最大 147 MiB。test の値が dev（0.289）とほぼ同じで、dev への過学習は見られない。
