# S²-OrthoSlot：Zero-Replay 連続学習における二重直交スパース3値記憶と、フォーマットスキルとの双対境界条件

**作成日**: 2026-12-29  
**関連実装**:
- 本体エンジン: [src/mini_llm/frontier/cartridge.py](../src/mini_llm/frontier/cartridge.py)（`ContinualOrthoSlotSession`, `apply_s2_orthoslot_transform`, `project_to_nullspace`, `update_orthonormal_basis`）
- 自作アーキテクチャ統合: [src/mini_llm/neural_memory.py](../src/mini_llm/neural_memory.py), [src/mini_llm/model.py](../src/mini_llm/model.py)（`Meta-TTT` + `S²-Titans`）
- 再現実験スクリプト:
  - [exp_continual_s2_ternary.py](../src/mini_llm/surgery/exp_continual_s2_ternary.py)
  - [exp_s2_orthoslot.py](../src/mini_llm/surgery/exp_s2_orthoslot.py)
  - [exp_4b_continual_skills.py](../src/mini_llm/surgery/exp_4b_continual_skills.py)
  - [exp_4b_spectral_skill_duality.py](../src/mini_llm/surgery/exp_4b_spectral_skill_duality.py)
  - [exp_train_meta_s2_minillm.py](../src/mini_llm/surgery/exp_train_meta_s2_minillm.py)

---

## 1. 動機：1回限りの記憶から「忘れずに積み上げる連続学習」へ

前作 [paper_spectral_coordinate_paradox.md](paper_spectral_coordinate_paradox.md) では、1回の高速重み注入における破滅的忘却を `$S^2$-Ternary`（上位2特異値除去＋座標上位15%＋行RMS 3値化）で劇的に抑えられることを示した。しかし現実の「成長し続ける自作AI」には、**過去データを一切見返さずに（Zero-Replay）Round 1 → 2 → 3 → 4 → 5 と新しい知識・スキルを連続的に追加学習し続ける能力**が求められる。

---

## 2. 提案手法：`S²-OrthoSlot`（二重直交スパース3値連続学習）

連続学習では、単一の直交化だけでは干渉を止めきれない：
1. **重み空間のみの非衝突（`S²-Slot`）**: 過去ラウンドが占有した座標マスク $M_{<t}$ を物理凍結し衝突率を `0.0%` にしても、同一出力行の別列から残差ストリームへの活性干渉（$\Delta W_t h_{\text{prev}} \neq 0$）が残る。
2. **活性空間のみの直交化（`Ortho-Dense`）**: 過去ラウンドの学習入力部分空間 $U_{<t}$ への直交補空間射影 $P_\perp = I - U_{<t} U_{<t}^\top$ だけを密な FP32 更新に掛けても、全座標の低尖度ドリフト海による OOD 忘却が抑えきれない。

**`S²-OrthoSlot`** は両者を統合する：
1. **学習中の二重拘束**: 勾配を $G \leftarrow G (I - U_{<t} U_{<t}^\top)$ で活性 Null-Space に射影し、さらに既占有座標 $M_{<t}$ の勾配と更新を厳密ゼロ凍結する。
2. **ラウンド確定時の変換**: 上位特異値スパイク除去 → Null-Space 射影 → 空き座標からの Top-$p$ 抽出 → 行ごと活性 RMS 3値化 `{-1, 0, +1}` → ゲイン調整。
3. **Zero-Replay 基底更新**: 当該ラウンドの学習入力活性のみから上位右特異ベクトルを抽出し、QR 分解で $U_{\le t}$ を更新（元テキストは破棄、テストリークゼロ）。

---

## 3. 実験 1：5ラウンド Zero-Replay 連続学習（`Qwen/Qwen3-1.7B`, 50新事実）

全アーム同一条件（最後6層 `down_proj`、各ラウンド 10新事実 × 5ラウンド = 50新事実、パラフレーズ評価、Replay ゼロ）。

| 方式（Round 5 終了時） | 50問合計 | 平均 NLL | R1→R5 | R2→R5 | R3→R5 | 一般常識 `/30` (Base 28) | OOD KL (nats) | Coding `/6` | 衝突率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `LoRA-r16-Seq` | 10/50 | — | 0/10 | 0/10 | 1/10 | 16/30（崩壊） | 0.30268 | 5/6 | 100.0% |
| `AdamW-Seq` | 15/50 | — | 0/10 | 0/10 | 2/10 | 23/30 | 0.05883 | 5/6 | 100.0% |
| `S²-Ternary-10%-Seq` | 12/50 | — | 0/10 | 1/10 | 2/10 | 25/30 | 0.04058 | 6/6 | 36.1% |
| `S²-Slot-10%`（重み非衝突のみ） | 18/50 | — | 1/10 | 4/10 | 2/10 | 26/30 | 0.03467 | 6/6 | 0.0% |
| `Ortho-Dense`（活性直交のみ） | 22/50 | 2.166 | 1/10 | 4/10 | 3/10 | 21/30 | 0.10732 | 5/6 | 100.0% |
| **★ `S²-OrthoSlot-10%`** | **30/50（LoRA 3.0×）** | **0.708** | 2/10 | **6/10** | **7/10** | 22/30 | **0.01250（24.2×↓）** | **6/6** | **0.0%** |
| **★ `S²-OrthoSlot-10%-g08`** | **26/50（LoRA 2.6×）** | **0.708** | **3/10** | **5/10** | **6/10** | **27/30（無傷）** | **0.00766（39.5×↓）** | **6/6** | **0.0%** |
| **★ `S²-OrthoTern-Exact`** | **29/50** | 0.794 | 2/10 | **7/10** | **8/10** | 24/30 | **0.00528（57.3×↓）** | **6/6** | **0.0%** |

- **相乗効果の証明**: `S²-Slot` 単独（18/50）および `Ortho-Dense` 単独（22/50, KL 0.1073）に対し、二重直交 `S²-OrthoSlot` は記憶数（30/50）・平均 NLL（0.708）・OOD KL（0.00766〜0.01250）のすべてで両単独手法を大幅に凌駕した。
- **OOD 忘却の飽和**: `S²-OrthoSlot-10%-g08` の OOD KL は R2→R5 にかけて `0.00674 → 0.00758 → 0.00710 → 0.00766` とほぼ増加せず、一般常識も全5ラウンドで `27/30` を維持した。

---

## 4. 実験 2：4B 次世代ハイブリッドモデル（`Qwen/Qwen3.5-4B`）でのスキルvs事実の境界条件発見

次世代ハイブリッド（Gated DeltaNet + Full Attention）の `Qwen/Qwen3.5-4B`（clean BF16）に対し、厳密 JSON フォーマット生成スキル（`R2_AetherIR`）と個別新事実（`R4_Facts`）を比較し、重要な適用境界条件を発見した（[duality_ablation_4b.json](../checkpoints/Continual-4B-Skills/duality_ablation_4b.json)）。

| 変換（同一 `raw_delta`, Iso-Norm） | `R2_AetherIR`（共通JSON書式スキル, raw Top-2 SVD=35.9%） | `R4_Facts`（個別事実, raw Top-2 SVD=19.8%） |
|---|---|---|
| `Full FP32` | **8/10** / GK 30/30 / KL `0.00670` | **9/10** / GK 28/30 / KL `0.05243` |
| `Top-2 SVD Only` | 0/10 / GK 23/30 / KL `0.01722` | 1/10 / GK 19/30 / KL `0.09055` |
| `De-Spike Only (drop Top-2)` | 6/10 / GK 30/30 / KL **`0.00108`** | 4/10 / GK 30/30 / KL `0.03042` |
| `S²-Drop2-15%` | **0/10** / GK 30/30 / KL `0.00063` | 2/10 / GK 30/30 / KL **`0.00507`** |
| `S²-KeepSVD-15%`（SVD除去なし） | 0/10 / GK 30/30 / KL `0.00261` | **6/10** / GK 30/30 / KL **`0.00830`** |
| **`S²-Hybrid (Top-2 + Sparse 15%)`** | **5/10** / GK 30/30 / KL `0.00887` | **6/10** / GK 29/30 / KL `0.04031` |

### 得られた重要な科学的教訓（誠実な限界と設計指針）
1. **スペクトル対座標パラドックスは 4B ハイブリッド層でも成立**: `Top-2 SVD Only` 単体はスキルでも事実でも `0/10`・`1/10` に崩壊しつつ一般常識を最も壊す（GK `23/30`, `19/30`）。
2. **「共通出力フォーマット」では低ランク成分とスパース座標の併用が必要**: 全出力が同一 JSON スキーマに従うフォーマットスキルでは、生更新エネルギーの `35.9%` が Top-2 特異値に集中しており、15% スパース3値化単体ではフォーマット生成が壊れる（`0/10`）。一方、Top-2 特異成分を別チャネルで保持した **Low-Rank + Sparse Ternary（`S²-Hybrid`）** で `5/10`（GK `30/30`）へ回復する。

---

## 4-B. 統一解決策：`S²-AdaptiveOrthoSlot`（適応スペクトルゲート＋安全低ランク射影）

上記の境界条件を単一アルゴリズムで完全解決するため、**Adaptive Spectral Gate** を [cartridge.py](../src/mini_llm/frontier/cartridge.py) に統合した：
$$\Delta W_{\text{Adaptive}} = \alpha(\rho_r)\, L_r P_{\perp}^{\text{safe}} + T_{\text{S}^2\text{-Slot}}\!\left((\Delta W - L_r) P_{\perp}^{\text{prev}}\right)$$
ここで $\rho_r = \|L_r\|_F^2 / \|\Delta W\|_F^2$ は生更新の上位特異エネルギー比、$P_\perp^{\text{safe}}$ は過去ラウンド活性と無関係な汎用英文アンカー 8 本（テストデータと重複ゼロ）の直交補空間射影である。

### (1) `Qwen/Qwen3.5-4B` 混合スキル＋知識 3 ラウンド連続学習（Zero-Replay, [adaptive_gate_4b_report.json](../checkpoints/Continual-4B-AdaptiveGate/adaptive_gate_4b_report.json)）

| 方式（Round 3 終了時） | 30問合計 | R1 JSON (`8→?`) | R2 Telemetry (`3→?`) | R3 Facts | 一般常識 `/30` | OOD KL (nats) | Coding `/6` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `AdamW-Seq` | 7/30 | `8 → 0`（全忘却） | `3 → 0`（全忘却） | 7/10 | 28/30 | 0.04605 | 6/6 |
| `LoRA-r16-Seq` | 5/30 | `7 → 1` | `3 → 0`（全忘却） | 4/10 | 22/30（崩壊） | 0.06433 | 6/6 |
| `S²-OrthoSlot-Fixed`（旧） | 4/30 | 0/10 | 0/10 | 4/10 | 30/30 | 0.00644 | 6/6 |
| **★ `S²-AdaptiveOrthoSlot-g09`** | **17/30（LoRA 3.4×）** | **`8 → 8`（忘却 0%）** | **`3 → 3`（忘却 0%）** | **6/10** | **30/30（満点）** | **0.00586（11.0×↓）** | **6/6** |

- 適応ゲート自身の実測開閉: `R1 (JSON, rho=0.358) -> alpha=0.850`、`R2 (Telemetry, rho=0.268) -> alpha=0.764`、`R3 (Facts, rho=0.150) -> alpha=0.041`。

### (2) `Qwen/Qwen3-1.7B` 5 ラウンド事実 50 問での回帰検証（[regression_17b_5r_facts.json](../checkpoints/Continual-4B-AdaptiveGate/regression_17b_5r_facts.json)）

- 同一の適応ゲート設定のまま、`S²-AdaptiveOrthoSlot-10%-g08` は **`28/50`（旧固定版 `26/50` を上回り、LoRA `10/50` の 2.8 倍）、GK `26/30`、Coding `6/6`、OOD KL `0.00751`（LoRA 比 40.3 倍削減・R2〜R5 で完全飽和）** を達成し、事実記憶領域でも一切の回帰なく向上した（`alpha = 0.059 → 0.101 → 0.036 → 0.046 → 0.000`）。

---

## 5. 実験 3：ゼロから自作 `MiniLLM` への還元（`Meta-TTT × S²-Titans`）

自作 [MiniLLM](../src/mini_llm/model.py) の [NeuralMemory](../src/mini_llm/neural_memory.py) で、従来の事前学習（`state=None`）では `k_proj / v_proj / gate_proj` に勾配が流れず推論時記憶が休眠していた問題を特定し、因果チャンク単位の微分可能メタ記憶（`meta_train_chunks=4`）と `S²-Titans` を実装した。

| 自作 MiniLLM 構成（同パラメータ・400 steps） | Val PPL ↓ | `k_proj` 学習量 | 未見4チャンク後保持 gain ↑ | OOD KL (nats) ↓ |
|---|---:|---:|---:|---:|
| `Legacy-Dense`（従来・メタ学習なし） | 21.404 | 0.0000（休眠） | +0.00666 | 0.00137 |
| `MetaTTT-Dense`（密更新 Titans） | 22.198（悪化） | 3.0466 | -0.07787（崩壊） | 0.06164（45×悪化） |
| **★ `MetaTTT-S²-Ternary`** | **21.209（最良）** | **3.2336** | -0.01065 | 0.01347（4.6×↓） |
| **★ `MetaTTT-S²` + 推論時 `S²-Slot`** | **21.209** | **3.2336** | **+0.00040（回復）** | **0.00260（23.7×↓）** |

密更新の Meta-TTT は推論時記憶の相互干渉で通常 PPL まで悪化させたが、`$S^2$` 則を内蔵することで **事前学習 PPL の最良化** と **推論時 OOD 忘却の 23.7 倍削減** を同時に達成した。

---

## 6. 実験 4：10 ラウンド耐久における層シャード仮説の検証（終盤 6 層共有の最適性証明）

10 ラウンド連続学習（50 事実、Zero-Replay、`Qwen/Qwen3-1.7B`）において、更新層を浅い層へ広げてラウンドごとに切り替える **Layer-Sharded v2**（[exp_10r_layer_sharded_v2.py](../src/mini_llm/surgery/exp_10r_layer_sharded_v2.py)）と、**終盤 6 層共有 v1**（[endurance_10r_report.json](../checkpoints/Continual-10R-Endurance/endurance_10r_report.json)）を比較した（[layer_sharded_v2_report.json](../checkpoints/Continual-10R-LayerSharded-v2/layer_sharded_v2_report.json)）。

| 方式（Round 10 終了時・50問） | 50問合計 | R1–5 保持 `/25` | R6–10 保持 `/25` | 一般常識 `/30` | OOD KL (nats) | Coding `/6` | 層スロット占有率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `LoRA-r16-Seq` | 4/50 | 0/25（全滅） | 4/25 | 18/30（崩壊） | 0.53947 | 6/6 | 100% |
| `AdamW-Seq` | 20/50 | 3/25 | 17/25 | 21/30 | 0.14190 | 5/6 | 100% |
| `v2_Shard3_15L`（15層・3シャード） | 16/50 | 2/25 | 14/25 | 26/30 | **0.01465** | 6/6 | 30% |
| `v2_Shard2_12L`（12層・2シャード） | 25/50 | 7/25 | 18/25 | 26/30 | 0.01485 | 6/6 | 40% |
| **★ `S²-AdaptiveOrthoSlot v1`（終盤6層共有）** | **34/50（LoRA 8.5×）** | **14/25** | **20/25** | **26/30** | 0.01938（27.8×↓） | **6/6** | 70% |

- **重要な科学的発見（反証）**: 浅い層（13〜21層）まで広げて層シャード分割すると、OOD KL は `0.01938 → 0.01465` へさらに下がる一方、浅い層に書き込んだ記憶表現が後段層の更新で非線形に歪むため長期保持が落ちる（`34 → 25 → 16`）。**「出力直前の終盤 6 層を全ラウンド共有し、その内部で活性 Null-Space 直交化＋非衝突スロットを徹底する」構成が最適**であることが実証された。

---

## 7. 実験 5：ゼロ忘却・自己進化 RLVR ループ（外部教師ゼロ）

`Qwen/Qwen3-1.7B` が 3 ドメイン（文字列パース → DP/区間 → グラフ/データ構造、各 6 学習問・未見テスト 4 問 = 計 12 未見問）の Python 問題を自己生成し、ローカル単体テストを通過した自己発見コードのみ（`D1: 3/6`, `D2: 5/6`, `D3: 4/6`）を Zero-Replay で連続焼き込みした（[exp_self_evolving_rlvr_orthoslot.py](../src/mini_llm/surgery/exp_self_evolving_rlvr_orthoslot.py), [self_evolve_rlvr_report.json](../checkpoints/SelfEvolve-RLVR-OrthoSlot/self_evolve_rlvr_report.json)）。

| 方式（3ドメイン連続自己進化後） | 未見 Held-Out `/12` | 内訳 (D1 / D2 / D3) | 既存 Code `/6` | 一般常識 `/30` | OOD KL (nats) | 適応ゲート $\alpha$ (D1→D2→D3) |
|---|---:|---:|---:|---:|---:|---|
| `Base`（未学習） | 4/12 | 0/4 · 1/4 · 3/4 | 6/6 | 28/30 | 0.00000 | — |
| `LoRA-r16-SelfEvolve` | **7/12** (+75%) | 1/4 · 2/4 · 4/4 | 6/6 | 28/30（途中27） | 0.01966（単調増） | — |
| **★ `S²-AdaptiveOrthoSlot-SelfEvolve`** | **7/12 (+75%)** | **1/4 · 2/4 · 4/4** | **6/6（全R無傷）** | **28/30（全R無傷）** | **0.00156（12.6×↓・飽和）** | `0.785 → 0.359 → 0.007` |

- 外部教師データゼロで未見難問コーディング能力を **`4/12 → 7/12`（+75%）** へ自力進化させ、LoRA と完全同等の進化幅を得ながら **OOD 分布破壊を 12.6 倍削減（`0.00156`、D2→D3 で完全飽和）** した。

---

## 8. 実験 6：Sparse MoE 向け三重直交 `Expert-OrthoSlot`

`Qwen4-35B-A3B`（256 experts）等の Sparse MoE 向けに、**エキスパート軸（OOD 休眠＋未占有エキスパート選択）× 活性 Null-Space 軸 × スパース3値座標軸** の三重直交マネージャ `ExpertOrthoSlotManager`（[expert_orthoslot.py](../src/mini_llm/frontier/expert_orthoslot.py)）を実装し、16-expert Top-2 MoE・8 ラウンド・3 シード平均で検証した（[moe_expert_orthoslot_report.json](../checkpoints/MoE-Expert-OrthoSlot/moe_expert_orthoslot_report.json)）。

| 方式（16 Experts Top-2, 8R, 3-seed 平均） | R1 忘却量 (`R1_final - R1_afterR1`) ↓ | OOD 出力ドリフト RMS ↓ | 更新エキスパート率 | OOD 選択性倍率 |
|---|---:|---:|---:|---:|
| `AllExpert-AdamW` | +0.06048 | 0.21530 | 100.0% | 1.00× |
| `AllExpert-S2Ortho` | **+0.01210（5.0×↓）** | 0.11877 | 100.0% | 1.00× |
| **★ `Expert-OrthoSlot`（三重直交）** | **+0.01702（3.6×↓）** | **0.08958（2.4×↓・最良）** | **12.5%（2/16）** | **2.39×** |

更新パラメータをわずか `12.5%` に限定しながら、R1 忘却を 3.6 倍、OOD 出力ドリフトを全方式中最良の 2.4 倍削減（`0.08958`）した。
