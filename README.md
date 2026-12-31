<p align="center">
  <img src="assets/icon.svg" width="76" height="76" alt="Aether Frontier AI & MiniLLM">
</p>

<h1 align="center">Aether Frontier AI &amp; MiniLLM</h1>

<p align="center">
  <strong>家庭用 GPU 1 枚（RTX 4070 12GB）で、ゼロ忘却継続学習・自己進化 RLVR・動的マルチ解像度 PHOTON・ローカル Web アプリまでを一貫研究開発した自作 AI プラットフォーム</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white" alt="Python 3.12+">
  <img src="https://img.shields.io/badge/PyTorch-2.6+%20CUDA-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Tests-113%20Passed-2EA043" alt="113 Passed">
  <img src="https://img.shields.io/badge/Hardware-RTX%204070%2012GB-76B900?logo=nvidia&logoColor=white" alt="RTX 4070">
  <img src="https://img.shields.io/badge/Portfolio-docs%2Findex.html-6366F1" alt="Portfolio">
</p>

---

## プロジェクト概要

本リポジトリは、単なる既存 LLM のラッパーではなく、**「既存モデルの重み空間・継続学習アルゴリズムの独自発明」**、**「PyTorch ゼロ実装の独自階層言語モデル（MiniLLM / PHOTON-Pulse / S²-Titans）」**、**「再学習ゼロの 4K 視覚高速化エンジン（Spatial PHOTON v1/v2）」**、そしてそれらを統合した **「ローカル万能 AI Web アプリ（`mini-llm-app`）」** を 1 つのコードベースに結実させた研究開発プロジェクトです。

- **公開ポートフォリオサイト（GitHub Pages）**: [https://asahi1119.github.io/aether-frontier-ai/](https://asahi1119.github.io/aether-frontier-ai/)（ソース: [docs/index.html](docs/index.html)）
- **ポートフォリオ（Markdown 詳報）**: [docs/PORTFOLIO.md](docs/PORTFOLIO.md)
- **独自研究論文・技術レポート**:
  - [S²-OrthoSlot & Adaptive Spectral Gate（Zero-Replay 連続学習・自己進化 RLVR・MoE）](docs/paper_s2_orthoslot_continual.md) / [LaTeX 原稿](paper/main.tex)
  - [Unified Adaptive-Resolution PHOTON（新発明① PHOTON-Pulse × 新発明② Query-Guided Spatial PHOTON v2）](docs/invention_photon_pulse.md)
  - [新発明③ PulseKV v2（既存 LLM 向け・再学習ゼロ・FlashAttention 互換 14.2× KV 圧縮）](docs/invention_pulse_kv.md)
  - [スペクトル対座標パラドックス（1-Bit / スパース 3 値 Fast Weights）](docs/paper_spectral_coordinate_paradox.md)

---

## 5 大独自研究・発明と実測ハイライト（すべて RTX 4070 12GB 実測）

| # | 研究テーマ / 独自発明 | 解いた課題 | 実測ハイライト（対ベースライン比較） | 主な実装 |
|---|---|---|---|---|
| **1** | **`S²-AdaptiveOrthoSlot`**<br>二重直交スパース 3 値継続学習＋適応スペクトルゲート | 過去データなし（Zero-Replay）の連続追加学習で LoRA / AdamW が破滅的忘却する問題 | ・**10R 連続 50 新事実（1.7B）**: **`34/50`**（LoRA `4/50` の **8.5×**、OOD KL **27.8× 削減**）<br>・**4B 混合スキル＋知識 3R**: **`17/30`**（R1 `8→8`・R2 `3→3` **忘却 0%**、GK **30/30 満点**、OOD KL **11.0× 削減**） | [cartridge.py](src/mini_llm/frontier/cartridge.py) |
| **2** | **ゼロ忘却・自己進化 RLVR ループ** | 外部教師データなしでコーディング能力を連続自己成長させると OOD 分布が劣化する問題 | ・3 ドメイン Python テスト自動検証のみで未見難問 **`4/12 → 7/12`（+75% 成長）**<br>・LoRA と同等の進化幅のまま既存 GK `28/30`・Code `6/6` 無傷、OOD KL **12.6× 削減（`0.00156` で飽和）** | [exp_self_evolving_rlvr_orthoslot.py](src/mini_llm/surgery/exp_self_evolving_rlvr_orthoslot.py) |
| **3** | **`PHOTON-Pulse`（新発明①）**<br>動的サプライズ階層デコーダ × パルス記憶バンク × `S²-Titans` | 本家 PHOTON の「固定チャンク長 $C$ による重要情報の潰れ」と「単一 Top-Down 状態ボトルネック」 | ・**未見 500 問 MQAR 想起**: **`32.0%`**（本家固定 PHOTON `6.8%` の **4.7×**、標準 Transformer `12.8%` の **2.5×**）<br>・ラベルなし重要箇所選択性 **`412.5×`**、KV メモリ Flat 比 **5.0× 圧縮**（厳密因果＆RecGen 完全一致）<br>・垂直階層＋`S²-Titans` 融合で WHT `q4_0` KV **19.2× 圧縮**・速度 **2.34×**・Val PPL 最良化 | [photon_pulse.py](src/mini_llm/photon_pulse.py)<br>[photon_hierarchy.py](src/mini_llm/photon_hierarchy.py) |
| **4** | **`Query-Guided Spatial PHOTON v2`（新発明②）**<br>再学習ゼロ・Scout-and-Sniper 4K 視覚高速化 | 4K 画像（8,160 視覚トークン）を既存 VLM に通すと激重、一方エッジ密度のみの v1 は全面密集画面で迷う問題 | ・**4K スクショ 6 問（Qwen3.5-4B BF16）**: 単純縮小 `0/6` → Spatial PHOTON **`6/6`（100%）**、ViT **22.3× 高速**（`3,622 → 162 ms`）<br>・**12 パネル超高密度 4K 6 問**: v1 `1/6` → **Query-Guided v2 `5/6`（Scout 狙撃 6/6 = 100%）**、トークン **16.8× 削減**・ViT **82 ms** | [spatial_photon.py](src/mini_llm/frontier/spatial_photon.py) |
| **5** | **`PulseKV v2`（新発明③）**<br>既存 LLM 向け・再学習ゼロ・FlashAttention 互換 KV 圧縮 | StreamingLLM は中盤ニードル全滅、H2O は FlashAttention 非両立という既存 KV 圧縮の壁 | ・**長文 12 問 Needle（Qwen3-1.7B, 再学習ゼロ）**: StreamingLLM `1/12`・Uniform `0/12` に対し、**`PulseKV v2 (25%)` = `11/12`（Full-KV `11/12` と完全同点・無劣化！）**<br>・**`+ WHT q4_0` で 14.2× KV 圧縮しても `11/12` 無劣化**、極限 **23.7× 圧縮** でも `7/12` 維持 | [pulse_kv.py](src/mini_llm/frontier/pulse_kv.py) |
| **6** | **`Strata-OrthoSlot`（新発明④）** &amp; **Strata 3階層連携 / v3.0 統合アプリ** | 12GB GPU で 64〜256 エキスパート級 MoE の VRAM 制限と継続学習の忘却を同時解決する課題 | ・**64-Exp 1GB/層 RTX 4070 実測（VRAM 87.5%削減）**: Hot-Core ピン留めで LRU スラッシング突破（ヒット **`31.4→44.2%`**・PCIe 転送 **1.79×↓**・**1.50× 高速**）＋休眠 L3 で **R1 忘却 114.2×↓**・**OOD ドリフト 81.0×↓**<br>・**`StrataBackend` 融合**: `Niko1221/Strata` API 自動検出・SSE ストリーミング・UI 1クリック接続＋`AetherNativeBackend` / L3 自動想起 / 4K 会話保存を 1 本に結線 | [expert_orthoslot.py](src/mini_llm/frontier/expert_orthoslot.py)<br>[strata_backend.py](src/mini_llm/frontier/strata_backend.py)<br>[native_backend.py](src/mini_llm/frontier/native_backend.py)<br>[server.py](src/mini_llm/frontier/server.py) |
| **7** | **Aether v4.0 最先端 4 大理論パック**<br>(`mHC` / `Engram` / `MIRAS` / `EAT+MTI`) | 多層残差発散、FFN への静的暗記負担、外れ値による記憶崩壊、推論モデルの過思考（Overthinking） | ・**DeepSeek `mHC`**: 16 層伝播で非制約 HC `1,870×` 爆発 → Birkhoff 射影 **`1.0000×` 完全安定**（誤差 `2.57e-5`）<br>・**DeepSeek `Engram`**: $O(1)$ N-Gram 記憶で Val Loss **`0.0272 → 0.0232` (-14.7%)**<br>・**Google `MIRAS` Huber × `S²-Slot`**: 18× 外れ値スパイク下の記憶ドリフト **75.8× 削減**<br>・**`EAT + MTI` on `Qwen3-1.7B`**: 220t 予算下の過思考打ち切り `0/6` → **`6/6`（100%）**・トークン **`-47.4%`**・**`1.96×` 高速化** | [frontier_theories.py](src/mini_llm/frontier_theories.py)<br>[model.py](src/mini_llm/model.py)<br>[neural_memory.py](src/mini_llm/neural_memory.py) |
| **8** | **Aether v5.3 Full Overdrive × 市川研 2026 4大技術**<br>(`VRR` × `HayateQuant` KV × `ARC` × `LOGOS`) | 局所修復の行き詰まり、KV 4-bit の先の圧縮限界、長距離ツール実行の文脈爆発、睡眠進化の回帰保証 | ・**`Overdrive v5.3` (`LLM-as-an-Improver` VRR 統合)**: 同一実行 12 難問で初稿 **`7/12 → 9/12`（FPR/FNR 0%）**、さらに VRR 難問 3 問集中検証で最難関区間 DP `burst_balloons` も突破（10/12 相当、偽合格ゼロ維持）<br>・**`HayateQuant` 風 Folded-2D K4/V2 KV キャッシュ**: 最適 1+5+10 2D コードブックで 2-bit スカラー比 **MSE `-7.35%`**、実パック KV **`q4_0` 比さらに `-20.4%`（FP16 比 4.19× 圧縮）**<br>・**`ARC` 無劣化 ID 記憶圧縮 & `LOGOS` Fail-Closed 睡眠進化**: 古い巨大ツール出力を ID 引用スタブへ退避し `recall_arc` で原文無劣化復元；固定 Hold-out＋OOD カナリア通過時のみバージョン昇格＆異常時自動ロールバック | [overdrive.py](src/mini_llm/frontier/overdrive.py)<br>[kv_cache.py](src/mini_llm/kv_cache.py)<br>[arc_memory.py](src/mini_llm/frontier/arc_memory.py)<br>[sleep_evolution.py](src/mini_llm/frontier/sleep_evolution.py) |

---

## 全体アーキテクチャ（3 階層記憶 × 動的マルチ解像度）

```mermaid
flowchart LR
  User["ユーザー入力 (テキスト / 資料 / 4K画像)"] --> L1["L1: PHOTON 厳密検索記憶<br/>(未学習資料 5/5 · 誤発火 0/50)"]
  User --> Vision["Spatial PHOTON v1 / v2<br/>(再学習ゼロ · 4K 16.8x〜17.4x圧縮)"]
  L1 --> Brain["推論・生成エンジン<br/>(MiniLLM / PHOTON-Pulse / Qwen3.5-4B)"]
  Vision --> Brain
  Brain <--> L2["L2: S²-Titans 短期脳 & WHT q4_0 KV<br/>(推論時 OOD忘却 23.7x↓ · KV 19.2x↓)"]
  Brain <--> L3["L3: S²-AdaptiveOrthoSlot 永続学習<br/>(Zero-Replay · 自己進化 RLVR · MoE 三重直交)"]
  L3 --> Web["Web アプリ (mini-llm-app)<br/>チャット / L3学習予約 / Spatial PHOTON UI"]
```

---

## 科学的な誠実さ：反証と現在地の限界

本プロジェクトでは、うまくいった結果だけでなく **仮説が反証された実験と限界** も隠さず記録し、次の設計へ活かしています。

1. **固定 `drop_top_svd=2` が 4B の厳密 JSON 書式スキルで `0/10` に崩壊** → 生更新の Top-2 特異エネルギー比が事実（19.8%）と書式スキル（35.9%）で異なる「双対法則」を発見し、`Adaptive Spectral Gate` の発明へ直結（`0/10 → 8/10`, 忘却 0%）。
2. **10 ラウンド耐久での浅層シャード分割（Layer-Sharding v2）は逆効果** → OOD KL は下がる（`0.019 → 0.015`）一方、浅い層の表現が後段層更新で非線形に歪み長期保持が低下（`34/50 → 25/50 → 16/50`）。**「終盤 6 層共有＋層内 Null-Space 直交化」が最適**であることを実証。
3. **実験規模の現在地** → 自己進化 RLVR は 1.7B・3 ドメイン（未見 12 問）、`PHOTON-Pulse` は MQAR 合成 500 クエリ、`Expert-OrthoSlot` は 16-expert MoE での検証であり、35B MoE 実機（BF16/FP8）や 32K 自然言語長文へのスケールは 48GB+ GPU 環境での次期課題です。

---

## クイックスタート

### 1. セットアップ（Python 3.12+ / `uv`）

```powershell
uv sync --extra dev
# 大規模モデル改造・VLM 実験も行う場合
uv sync --extra dev --extra surgery
```

### 2. 万能ローカル AI Web アプリを起動（`mini-llm-app`）

```powershell
# ローカル最良モデルを自動検出し、クラッシュゼロで起動（--backend auto が既定）
uv run mini-llm-app --open
# 独自統合バックエンド（PulseKV v2 × L3 カートリッジ自動着脱）で起動する場合
uv run mini-llm-app --backend native --open
# Strata 3階層推論エンジン (VRAM/RAM/SSD) と融合起動する場合
uv run mini-llm-app --backend strata --strata-url http://127.0.0.1:8080/v1 --open
# 同一 Wi-Fi のスマホからもアクセスする場合
uv run mini-llm-app --host 0.0.0.0 --port 7860
# .aether1b メモリカートリッジ管理 CLI
uv run mini-llm-cartridge --help
```

主なエンドポイント:
- `GET /api/continual/status` / `POST /api/continual/queue` / `POST /api/continual/train` — L3 `S²-AdaptiveOrthoSlot` セッション監視・予約・**1 クリック実学習＆`.aether1b` カートリッジ自動出力**（学習済み知識は直後の通常チャットへ自動反映）
- `POST /api/vision/spatial-photon` / `POST /api/vision/spatial-photon-v2` / `POST /api/vision/ask` / `POST /api/vision/unload` — 再学習なし 4K 視覚圧縮＆**Scout-and-Sniper ライブ 4K 画像質問（会話履歴自動保存・VRAM 即時解放対応）**
- `GET /api/photon/extensions` / `GET /api/strata/status` / `POST /api/strata/connect` / `POST /api/switch-model` — Strata 3階層 MoE ライブ接続・`aether-native-1.7b`・`qwen4-35b-a3b`・`mini-photon-pulse` の即時切替

- `GET /api/cockpit/telemetry` / `POST /api/overdrive/solve` / `POST /api/sleep-evolve/run` — リアルタイム脳内コックピット監視・敵対的テスト自己修復・非回帰ゲート付き睡眠 L3 自動焼き込み

### 3. 独自研究・新発明の再現実験コマンド

```powershell
# 全 113 件の単体・統合テストを実行（引数なし・CPU のみでも約 55 秒で完走）
uv run pytest -v

# Aether v5.0 Full Overdrive: 全部盛り自作脳 Aether-Titan-v4 学習 & 12難問ブラインド自己修復
uv run python src/mini_llm/surgery/train_aether_titan_v4.py
uv run python src/mini_llm/surgery/exp_overdrive_v5_showdown.py --llamacpp

# Aether v4.0 最先端 4 大理論パック (mHC / Engram / MIRAS / EAT+MTI) 実測ベンチマーク
uv run python src/mini_llm/surgery/exp_frontier_theories_v4.py

# Strata-OrthoSlot（新発明④）64-Expert VRAM 87.5%削減 × ゼロ忘却継続学習ベンチマーク
uv run python src/mini_llm/surgery/exp_strata_orthoslot_fusion.py

# 0. PulseKV v2（新発明③）再学習ゼロ 14.2x KV 圧縮対決（要 Qwen3-1.7B）
uv run python src/mini_llm/surgery/exp_pulse_kv_showdown.py

# 1. PHOTON-Pulse（新発明①）vs 本家固定 PHOTON vs Flat Transformer
uv run python src/mini_llm/surgery/exp_photon_pulse_invention.py

# 2. PHOTON 垂直階層 MiniLLM × S²-Titans ベンチマーク
uv run python src/mini_llm/surgery/exp_photon_hierarchical_minillm.py

# 3. Query-Guided Spatial PHOTON v2（新発明②）on 12 パネル超高密度 4K（要 Qwen3.5-4B）
uv run python src/mini_llm/surgery/exp_query_guided_spatial_photon_v2.py

# 4. ゼロ忘却・自己進化 RLVR ループ（要 Qwen3-1.7B）
uv run python src/mini_llm/surgery/exp_self_evolving_rlvr_orthoslot.py

# 5. Sparse MoE 三重直交 Expert-OrthoSlot 検証（CPU / GPU どちらでも ~20 秒）
uv run python src/mini_llm/surgery/exp_moe_expert_orthoslot.py
```

---

## ディレクトリ構成

```text
src/mini_llm/
  ├── model.py                  # 自作 MiniLLM 本体（GQA + QK-Norm + RoPE + SwiGLU + mHC + Engram）
  ├── neural_memory.py          # Titans / S²-Titans / MIRAS Huber 頑健短期脳（Meta-TTT 対応）
  ├── frontier_theories.py      # ★ Aether v4.0: DeepSeek mHC / Engram / Google MIRAS / EAT+MTI+REFRAIN
  ├── kv_cache.py               # Walsh-Hadamard q4_0 / HayateQuant風 Folded-2D (K4/V2) KV + Sink保護 + 累積RoPE退避
  ├── photon_hierarchy.py       # 本家 PHOTON 垂直マルチ解像度デコーダ（Bottom-Up → RecGen → Top-Down）
  ├── photon_pulse.py           # ★ 新発明①: PHOTON-Pulse（動的サプライズ境界 + パルス記憶バンク Cross-Readout）
  ├── frontier/
  │   ├── cartridge.py          # ★ S²-AdaptiveOrthoSlot 継続学習エンジン & 1-Bit / スパース3値カートリッジ
  │   ├── cartridge_cli.py      # .aether1b カートリッジ管理 CLI（mini-llm-cartridge）
  │   ├── expert_orthoslot.py   # ★ 新発明④: Strata-OrthoSlot (Hot-Expert VRAMキャッシュ × MoE 三重直交L3)
  │   ├── strata_backend.py     # ★ Niko1221/Strata 3階層 MoE 連携 (自動検出・SSE ストリーミング・RAM 診断)
  │   ├── pulse_kv.py           # ★ 新発明③: PulseKV v2（既存 LLM 向け・再学習ゼロ・14.2x KV 圧縮）
  │   ├── native_backend.py     # ★ AetherNativeBackend（L3 カートリッジ自動着脱 × PulseKV v2 統合脳）
  │   ├── spatial_photon.py     # ★ 新発明②: 再学習ゼロ Spatial PHOTON v1 & Query-Guided v2
  │   ├── unified_photon.py     # L1 PHOTON × L2 S²-Titans × L3 S²-OrthoSlot 3 階層統合エンジン
  │   ├── overdrive.py          # ★ Aether v5.3: 敵対的テスト合成＋LLM-as-an-Improver(VRR)＋Traceback 自己修復
  │   ├── arc_memory.py         # ★ ARC (Addressable Recall Compaction): 巨大ツール出力の ID 無劣化退避・復元
  │   ├── sleep_evolution.py    # ★ LOGOS Fail-Closed バージョン管理＋固定Hold-out/OODゲート付き睡眠進化
  │   ├── l3_worker.py          # L3 永続学習ワーカー & 学習済み知識リトリーバ
  │   ├── agent.py              # UniversalAgent（L1 検索・L3 記憶自動注入・Opus Critic・サンドボックス）
  │   ├── server.py             # HTTP + SSE Web サーバー（mini-llm-app, --backend auto 既定）
  │   └── web/index.html        # ローカル AI ブラウザ UI（L3 予約・学習 & Spatial PHOTON 会話統合）
  └── surgery/                  # 全再現実験スクリプト群（10R 耐久 / 4B 混合 / 自己進化 RLVR / 4K VLM 等）
docs/
  ├── index.html                # Web 公開・GitHub Pages 対応ポートフォリオサイト
  ├── PORTFOLIO.md              # 採用・技術紹介用ポートフォリオ詳報（Markdown）
  ├── paper_s2_orthoslot_continual.md
  ├── invention_photon_pulse.md
  ├── invention_pulse_kv.md
  └── paper_spectral_coordinate_paradox.md
paper/                          # arXiv 提出形式 LaTeX 論文一式（main.tex, references.bib, figures/）
tests/                          # 全 113 件の単体・統合テストスイート（17 テストファイル）
```

---

## ライセンス・開発環境

- 開発・検証環境: Windows 11 / Python 3.12 / PyTorch 2.11 (CUDA 12.8) / NVIDIA GeForce RTX 4070 (12GB VRAM)
- 外部基盤モデル（`Qwen/Qwen3-1.7B`, `Qwen/Qwen3.5-4B` 等）は各配布元のライセンスに従い、リポジトリ内にはモデル重みや個人データを含めていません。
