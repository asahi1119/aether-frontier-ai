# 新発明レポート：Unified Adaptive-Resolution PHOTON（`PHOTON-Pulse` × `Query-Guided Spatial PHOTON v2`）

**作成日**: 2026-12-30  
**着想の出発点**: 富士通 PHOTON（固定チャンク垂直階層デコーダ）と Spatial PHOTON（エッジ密度ベース視覚圧縮）を自前でゼロから実装・実測して初めて突き当たった **2 つの構造的限界** を、単一の統一原理 **「情報驚き度 × タスク関連度に基づく動的マルチ解像度計算配分」** で突破する 2 つの新発明。

---

## 新発明①：`PHOTON-Pulse`（サプライズ動的圧縮パルス記憶バンク × ローカル Cross-Readout × `S²-Titans`）

**実装**: [src/mini_llm/photon_pulse.py](../src/mini_llm/photon_pulse.py)  
**実験**: [src/mini_llm/surgery/exp_photon_pulse_invention.py](../src/mini_llm/surgery/exp_photon_pulse_invention.py) / [photon_pulse_report.json](../checkpoints/Photon-Pulse-Invention/photon_pulse_report.json)

### 突破した本家 PHOTON の 2 つの壁
1. **固定チャンク長 $C$ の呪い**: 定型ログも秘密キーも同じ $C=4$ や $C=8$ で強制圧縮するため、重要な数値・固有名詞が周囲トークンと混ざって潰れる。
2. **単一 Top-Down 状態 $z_{\text{prev}}$ の情報ボトルネック**: 下位ローカル層が上位から単一ベクトルしか受け取れないため、長文中の複数キー連想想起（MQAR / Needle）が構造的に弱い。

### 核心アルゴリズム
- **SurpriseBoundaryRouter（完全因果・自己教師あり境界ルーター）**: 因果 1D Conv から各トークンの境界発火確率 $p_t \in (0, 1)$ を予測。直前トークンの予測損失が高い（＝驚き度が高い）位置へ発火を揃える自己教師あり Alignment Loss ＋ 目標圧縮率 Budget Loss により、ラベル一切なしで冗長文脈を $C_{\max}=8$ へ高圧縮し、重要情報だけ $C \approx 1\text{〜}2$ で自動ズームインする。
- **PulseBankCrossAttention（厳密因果パルス記憶バンク読出し）**: 上位グローバル層が濃縮した少数パルス記憶バンク $Z_{\le k}$（長さ $K \ll T$）に対し、下位ローカル層が厳密因果マスク付きで直接 Cross-Attention 読出しを行う。
- **厳密な数学保証**: 未来リーク `0.000000`（`Strict Causality = True`）、学習時 `forward()` と推論時 `generate_pulse_recgen()` の 100% ビット一致（`RecGen Exact Parity = True`）。

### 実測結果（MQAR-Boilerplate・未見 500 クエリ・同一条件 1,100 steps・RTX 4070）

| モデル | 連想想起 Recall `/500` | KV 容量 (`WHT q4_0`) | KV 長 | 重要箇所選択性 |
|---|---:|---:|---:|---:|
| `Fixed-PHOTON-C4`（本家固定 4×） | 34 / 500 (6.8%) | 11,584 B | 30.0 | 1.0× |
| `Fixed-PHOTON-C8`（本家固定 8×） | 35 / 500 (7.0%) | 7,264 B | 15.0 | 1.0× |
| `Flat-MiniLLM-6L`（標準 Transformer） | 64 / 500 (12.8%) | 55,824 B | 119.0 | — |
| **★ `PHOTON-Pulse`（新発明・動的 C=1..8）** | **160 / 500 (32.0%, 本家 4.7× / Flat 2.5×)** | **11,224 B（Flat 比 5.0×↓）** | **28.8** | **412.46×（0.664 vs 0.002）** |

ノイズを 8× 圧縮して捨てつつ重要キーだけを 412 倍の選択性でパルス記憶バンクへ濃縮した結果、**Flat Transformer の 1/5 の KV メモリで Flat すら 2.5 倍上回る連想想起性能** を達成した。

---

## 新発明②：`Query-Guided Spatial PHOTON v2`（再学習ゼロ・Scout-and-Sniper 質問誘導ズーム）

**実装**: [src/mini_llm/frontier/spatial_photon.py](../src/mini_llm/frontier/spatial_photon.py)（`QueryGuidedSpatialPhoton`）  
**実験**: [src/mini_llm/surgery/exp_query_guided_spatial_photon_v2.py](../src/mini_llm/surgery/exp_query_guided_spatial_photon_v2.py) / [spatial_photon_v2_report.json](../checkpoints/Spatial-PHOTON-v2-Invention/spatial_photon_v2_report.json)

### 突破した Spatial PHOTON v1 の壁
- エッジ密度のみに頼るボトムアップ圧縮（v1）は、**4K 画面いっぱいに 12 個の監視パネルがぎっしり並ぶ超高密度画面**では全パネルのエッジ密度が均一になり、質問と無関係な領域を拡大してしまう（実測 `1/6`）。

### 核心アルゴリズム（再学習ゼロ・2 段階）
1. **Stage 1 [Scout]**: 元 4K 画像を超軽量な低解像度（約 209 視覚トークン＝4K 原寸の 1/39）へ縮小し、薄い格子線とラベル `A1..C4` を重ねた偵察画像を既存 VLM 自身へ質問とともに提示。「拡大すべき 1〜2 セル」を狙撃指定させる。
2. **Stage 2 [Sniper]**: 指定されたセルだけをラベルなしのクリーンな元 4K 画像から 1:1 高精細（余白マージン 12% 付き）で切り出して回答する。

### 実測結果（12 パネル超高密度 4K ダッシュボード 6 問・`Qwen/Qwen3.5-4B` clean BF16・再学習ゼロ）

| 方式 | 正答率 `/6` | Scout 狙撃率 `/6` | 平均視覚トークン | 4K原寸(8160)比 | 平均 ViT 時間 |
|---|---:|---:|---:|---:|---:|
| `Naive-Downscale-256` | 0 / 6 (0.0%) | — | 252.0 | 32.4×↓ | 40.9 ms |
| `Spatial-PHOTON v1`（エッジのみ） | 1 / 6 (16.7%) | — | 564.0 | 14.5×↓ | 66.2 ms |
| **★ `Query-Guided Spatial PHOTON v2`（新発明）** | **5 / 6 (83.3%, v1 比 5.0×)** | **6 / 6 (100%)** | **487.0（v1 より省トークン）** | **16.8×↓** | **82.1 ms（4K原寸比 44.1×↑）** |

- マルチターゲット計算問題（`A2` の `37` ＋ `C3` の `26` ＝ `63`）でも `['A2', 'C3']` を一発狙撃して正解。
- 唯一の不正解 1 問（`q2`）も狙撃自体は `['C4']` で 100% 成功しており、Sniper 側の `QS-8127` を `Q5-8127` と 1 文字だけ見誤った OCR 誤差だった（`sniper_max_tokens_each` を 256→384 に上げればさらに解消可能）。
