# ポートフォリオ：Aether Frontier AI & MiniLLM

**テーマ**: 家庭用 GPU 1 枚（RTX 4070 12GB）で、LLM の「継続学習・自己進化・動的マルチ解像度アーキテクチャ・4K 視覚高速化」をゼロから発明・実装・実証し、日常使えるローカル AI アプリまで統合する研究開発プロジェクト。

- **Web ポートフォリオ（GitHub Pages 対応）**: [docs/index.html](index.html)
- **リポジトリトップ**: [README.md](../README.md)
- **自動テスト**: `uv run pytest -v`（全 113 件 PASS・孤立コアモジュール 0 件）

---

## 1. このプロジェクトで示したエンジニアリング＆研究力

1. **既存技術の「使うだけ」を超えたアルゴリズム発明**: 既存論文（Titans / LoRA / PHOTON / Spatial PHOTON）を自前でゼロから実装し、実際に突き当たった失敗・限界から独自手法（`S²-AdaptiveOrthoSlot`, `PHOTON-Pulse`, `Query-Guided Spatial PHOTON v2`, `Expert-OrthoSlot`）を考案。
2. **厳密な仮説検証と誠実な反証**: 同一データ・同一パラメータ・リークゼロ条件でベースライン（LoRA / AdamW / Flat Transformer / 固定 PHOTON）と直接対決させ、反証された仮説（固定 SVD 除去の書式崩壊、浅層シャード分割の保持低下）もそのまま記録して次の設計へ反映。
3. **ハードウェア制約下での最適化とプロダクト統合**: 12GB VRAM での BF16 4B 実験、マイクロバッチ勾配累積、大行列 `svd_lowrank` による 100 倍高速化、`torchvision` 非依存の VLM パッチエンコーダ実装、標準ライブラリのみの HTTP+SSE Web アプリ（`mini-llm-app`）統合まで一気通貫で完遂。

---

## 2. 代表的な 5 つの研究成果（すべて実測ベース）

### 成果 ①：`S²-AdaptiveOrthoSlot`（Zero-Replay 連続学習エンジン）
- **課題**: 過去データを見返さずに新知識・新スキルを連続追加すると、標準の LoRA / AdamW は破滅的忘却を起こし、既存の一般常識まで崩壊する。
- **独自アプローチ**:
  1. **重み空間の非衝突スロット凍結**（既占有座標の衝突率 `0.0%`）
  2. **活性空間 Null-Space 射影**（過去ラウンド活性基底 $U_{<t}$ の直交補空間へ勾配と差分を射影）
  3. **Adaptive Spectral Gate**（生更新の上位特異エネルギー比 $\rho_r$ から「個別事実型」と「共通書式スキル型」を自動判別し、安全射影済み低ランクチャネル $\alpha(\rho_r)$ を自律開閉）
- **実測結果**:
  - `Qwen3-1.7B` 10 ラウンド連続（50 新事実・Zero-Replay）: **`34/50`**（LoRA `4/50` の **8.5 倍**、OOD KL `0.01938` で **27.8 倍削減**、Code `6/6` 無傷）
  - `Qwen3.5-4B` 混合スキル＋知識 3 ラウンド: **`17/30`**（R1 JSON `8→8`・R2 Telemetry `3→3` **忘却 0%**、一般常識 **`30/30` 満点**、OOD KL `0.00586` で LoRA 比 **11.0 倍削減**）
- **実装 / 論文**: [cartridge.py](../src/mini_llm/frontier/cartridge.py) / [paper_s2_orthoslot_continual.md](paper_s2_orthoslot_continual.md) / [main.tex](../paper/main.tex)

---

### 成果 ②：ゼロ忘却・自己進化 RLVR ループ（外部教師ゼロ）
- **課題**: モデル自身の試行錯誤と単体テスト検証（RLVR）だけで能力を連続進化させると、LoRA ではドメインを重ねるごとに OOD 分布ドリフトが増大し続ける。
- **独自アプローチ**: 文字列パース → DP/区間 → グラフ/データ構造の 3 ドメインを、外部の正解データ一切なしで Python サンドボックス自動採点のみにより自己発見し、終盤 6 層共有の `S²-AdaptiveOrthoSlot` で連続焼き込み。
- **実測結果（`Qwen3-1.7B`）**:
  - 未見難問 Held-Out 12 問: **`4/12 → 7/12`（+75% 自力進化、LoRA と同点）**
  - 既存 GK `28/30`・既存 Code `6/6` を全ラウンド完全無傷、**OOD KL `0.00156`（LoRA `0.01966` 比 12.6 倍削減・D2→D3 で完全飽和）**
  - 適応ゲート $\alpha$ が問題構造に応じ `0.785 → 0.359 → 0.007` と自律開閉
- **実装**: [exp_self_evolving_rlvr_orthoslot.py](../src/mini_llm/surgery/exp_self_evolving_rlvr_orthoslot.py)

---

### 成果 ③：新発明 `PHOTON-Pulse`（動的サプライズ階層デコーダ × パルス記憶バンク × `S²-Titans`）
- **課題**: 富士通 PHOTON の垂直階層デコーダを自前実装（[photon_hierarchy.py](../src/mini_llm/photon_hierarchy.py)）して検証したところ、**①固定チャンク長 $C$ で重要キーも定型句も均一に潰れる問題** と **②下位ローカル層が単一の Top-Down 状態しか受け取れない情報ボトルネック** を発見。
- **独自発明**:
  - **SurpriseBoundaryRouter**: 因果 1D Conv と自己教師あり Surprise Alignment Loss により、ラベルなしで冗長文脈を最大 $C=8$ へ高圧縮し、高驚き度トークンだけ $C \approx 1$ で自動ズーム発火。
  - **PulseBankCrossAttention**: 濃縮された少数パルス記憶バンク $Z_{\le k}$（$K \ll T$）へ下位ローカル層から厳密因果にピンポイント読出し。
  - 数学的検証: **未来リーク `0.000000`**、学習 `forward()` と推論 `generate_pulse_recgen()` の **100% ビット一致**。
- **実測結果**:
  - 未見 500 クエリ MQAR-Boilerplate: **`32.0%`（本家固定 PHOTON `6.8%` の 4.7 倍、標準 Transformer `12.8%` の 2.5 倍）**、ラベルなし重要箇所選択性 **`412.46×`**、KV メモリ Flat 比 **5.0 倍圧縮**
  - 垂直階層 × `S²-Titans` 融合（実コーパス）: WHT `q4_0` KV **19.23 倍圧縮（1.18MB → 61KB）**、生成速度 **2.34 倍（134.8 tok/s）**、Val PPL も Flat を逆転し最良化（`25.26` vs `25.65`）
- **実装 / レポート**: [photon_pulse.py](../src/mini_llm/photon_pulse.py) / [invention_photon_pulse.md](invention_photon_pulse.md)

---

### 成果 ④：新発明 `Query-Guided Spatial PHOTON v2`（再学習ゼロ・4K 視覚高速化）
- **課題**: 既存の VLM（`Qwen3.5-4B`）へ 4K 画像（8,160 視覚トークン）をそのまま通すと ViT が激重（単発 `3,622 ms`・12GB GPU でメモリ退避頻発）。一方、エッジ密度のみで切り出す v1 は、画面いっぱいに 12 パネルが並ぶ超高密度画面では質問に関係ないパネルを選んで `1/6` に沈む。
- **独自発明（再学習ゼロ）**:
  - **v1（エッジ粗→密）**: 4K スクショ 6 問で単純縮小 `0/6` → **`6/6`（100%）**、ViT **22.3 倍高速（`162 ms`）**、トークン **17.4 倍削減**。
  - **v2（Scout-and-Sniper 質問誘導ズーム）**: Stage 1 で薄い格子ラベル `A1..C4` 付き超軽量画像（209 tok）を既存 VLM 自身に見せて質問関連セルを狙撃させ、Stage 2 で指定セルだけクリーンな元 4K から 1:1 高精細読解。
- **実測結果（12 パネル超高密度 4K・`Qwen3.5-4B` BF16・再学習ゼロ）**:
  - 単純縮小 `0/6`、Spatial v1（エッジのみ）`1/6` → **Query-Guided v2 `5/6`（Scout 狙撃率 `6/6 = 100%`、2 パネル合算難問も一発正解）**
  - 平均視覚トークン **`487.0`**（4K 原寸比 **16.8 倍削減**、v1 の `564` よりさらに軽量）、平均 ViT **`82.1 ms`**（4K 原寸比 **44.1 倍高速**）
- **実装**: [spatial_photon.py](../src/mini_llm/frontier/spatial_photon.py) / [exp_query_guided_spatial_photon_v2.py](../src/mini_llm/surgery/exp_query_guided_spatial_photon_v2.py)

---

### 成果 ⑤：新発明④ `Strata-OrthoSlot` & Strata 3階層連携 / Web アプリ統合
- **`Strata-OrthoSlot`（Hot-Expert 動的 VRAM キャッシュ × 三重直交ゼロ忘却継続学習）**: 64〜256 エキスパート級 MoE 向けに、単一の OOD 発火率シグナルで **「Hot-Core の VRAM 永久ピン留め（高速化＆保護）」** と **「RAM 側休眠エキスパートへの 0% 衝突 L3 焼き込み」** を同時最適化（[expert_orthoslot.py](../src/mini_llm/frontier/expert_orthoslot.py)）。RTX 4070 実測（64-Exp・1GB/層・VRAM 上限 8/64 = **87.5% 削減**）で LRU スラッシングを突破し **ヒット率 `31.4% → 44.2%`・PCIe 転送 1.79× 削減・1.50× 高速化**、同時に 8R Zero-Replay 継続学習で **R1 忘却 114.2× 削減・OOD ドリフト 81.0× 削減** を実証。
- **Strata 3階層エンジン連携（[strata_backend.py](../src/mini_llm/frontier/strata_backend.py)）**: `Niko1221/Strata` の OpenAI 互換 API を自動検出・SSE ストリーミング接続し、`mini-llm-app` の UI・CLI（`--backend strata`）から L1/L3 記憶・4K 狙撃・Python 検算司令塔と融合利用可能。
- **Aether v4.0 最先端 4 大理論パック（[frontier_theories.py](../src/mini_llm/frontier_theories.py)）**: DeepSeek **`mHC`**（Sinkhorn-Knopp Birkhoff 多面体射影：16層非制約 HC `1,870×` 爆発を `1.0000×` 安定化）、DeepSeek **`Engram`**（$O(1)$ N-Gram 条件付き記憶：Val Loss `-14.7%`）、Google **`MIRAS` Huber × `S²-Slot`**（18× 外れ値スパイク下の記憶ドリフト **75.8× 削減**）、**`EAT + MTI + REFRAIN`**（実機 `Qwen3-1.7B` 220t 予算で過思考打ち切り `0/6` → **`6/6`・トークン `-47.4%`・`1.96×` 高速化**）を `MiniLLM` / `NeuralMemory` / `AetherNativeBackend` / `UniversalAgent` へ本接続。
- **Aether v5.3 Full Overdrive × 富士通・市川研 2026 4大技術統合（[overdrive.py](../src/mini_llm/frontier/overdrive.py) / [kv_cache.py](../src/mini_llm/kv_cache.py) / [arc_memory.py](../src/mini_llm/frontier/arc_memory.py) / [sleep_evolution.py](../src/mini_llm/frontier/sleep_evolution.py)）**:
  - **`LLM-as-an-Improver` (VRR)**: 局所修復行き詰まり時に初稿を隠して別アルゴリズムでゼロから書き直す Fresh Alternative Branch＋再選択を統合。同一条件 12 難問 `7/12 → 9/12`（FPR/FNR `0.0%`）に加え、難問 3 問集中再検証で最難関区間 DP `burst_balloons` も突破（偽合格ゼロ維持）。
  - **`HayateQuant` 風 Folded-2D K4/V2 KV 圧縮**: 2D 標準正規分布最適 1+5+10 コードブック（2-bit スカラー比 MSE `-7.35%`）と K/V 非対称配分により、実パック KV メモリを `q4_0` 比さらに **-20.4% 削減（FP16 比 4.19× 圧縮）**。
  - **`ARC` 無劣化 ID 圧縮記憶 & `LOGOS` Fail-Closed 睡眠進化**: 長距離エージェントの古い巨大ツール出力を不変 ID へ退避し `recall_arc` で 1 文字も劣化させず復元。睡眠進化は固定 Hold-out＋OOD カナリア通過時のみバージョン昇格・異常時自動ロールバックに対応。
- **プロダクト統合（`mini-llm-app` v5.0）**: Python 標準ライブラリのみで動作する HTTP + SSE サーバー（[server.py](../src/mini_llm/frontier/server.py)）とブラウザ UI（[index.html](../src/mini_llm/frontier/web/index.html)）に、**`AetherNativeBackend`**（`.aether1b` L3 カートリッジ自動ホットスワップ × `PulseKV v2` 14.2× 長文圧縮）、`StrataBackend`、`UniversalAgent` への L3 学習済み記憶の自動想起注入、`--backend auto` ゼロクラッシュ自動起動、Spatial PHOTON v2 4K 質問の会話履歴自動保存を完全統合。

---

## 3. 技術スタック

| カテゴリ | 技術・ツール |
|---|---|
| 言語・基盤 | Python 3.12, PyTorch 2.11 (CUDA 12.8), NumPy, Pillow |
| LLM / VLM 研究 | Transformers (`Qwen3-1.7B`, `Qwen3.5-4B`, `Qwen4-35B-A3B`), GQA, RoPE, SwiGLU, Walsh-Hadamard 4-bit KV, Meta-TTT / Titans, RLVR |
| アプリ・テスト | Python `ThreadingHTTPServer` + SSE, Vanilla HTML/CSS/JS, `pytest` (113/113 PASS), LaTeX (arXiv 形式) |
| 計算環境 | ローカル NVIDIA GeForce RTX 4070 (12GB VRAM) 1 枚 |
