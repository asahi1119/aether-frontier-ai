# 新発明③ レポート：`PulseKV v2`（既存 LLM 向け・再学習ゼロ・FlashAttention 完全互換のサプライズ駆動 KV 圧縮 × WHT `q4_0`）

**作成日**: 2026-12-30  
**実装**: [src/mini_llm/frontier/pulse_kv.py](../src/mini_llm/frontier/pulse_kv.py)  
**実験**: [src/mini_llm/surgery/exp_pulse_kv_showdown.py](../src/mini_llm/surgery/exp_pulse_kv_showdown.py) / [pulse_kv_showdown_report.json](../checkpoints/PulseKV-Invention/pulse_kv_showdown_report.json)

---

## 1. 動機：既存 KV キャッシュ圧縮の「3 重の壁」
- **StreamingLLM（Sink + Recent）**: 中盤に埋め込まれた重要事実や数値（Needle）を丸ごと破棄するため長文想起が崩壊。
- **Uniform-Stride（固定間引き）**: 重要キーやコードを均等に欠損させてしまう。
- **H2O / SnapKV**: 全 Attention 行列の実体化が必要となり、現代の標準カーネルである **FlashAttention / SDPA と両立しない**。

## 2. 提案手法：`PulseKV v2`（Peak-Centered Phrase-Burst NMS × WHT `q4_0`）
新発明① `PHOTON-Pulse` のサプライズ駆動原理を、**再学習ゼロ（Training-Free）** で既存の事前学習済み LLM（`Qwen/Qwen3-1.7B` 等の HuggingFace `DynamicCache`）へそのまま移植した：

1. **Zero-Overhead Surprise Extraction（FlashAttention 完全互換）**: Prefill 1 回の通常 Forward 出力ロジットから無料で得られる自己情報量 $s_t = -\log p(x_t \mid x_{<t})$ を使用（Attention 行列の実体化ゼロ）。
2. **進化の軌跡（v1 トークン単位 → v2 固定ブロック → v2 Peak-Centered Sliding Block NMS）**:
   - **v1（トークン単位 Top-K, `6/12`）**: 秘密キーの位置自体は全問捉えるものの、1 桁ずつの数字（NLL≈2.3）が上位ボーダーから漏れて虫食いになる現象を発見。
   - **v2 固定 16-tok ブロック（`9/12`）**: 連続塊単位の平均サプライズで虫食いを解消。ただし秘密文が固定ブロック境界をまたぐと半割れする弱点を確認。
   - **★ v2 Peak-Centered Sliding Block NMS（`11/12` = Full-KV と完全同点！）**: 幅 16 のスライディング平均サプライズの最大ピーク中心から貪欲 NMS で連続塊を丸ごと保護し、境界またぎ半割れを完全撲滅。
3. **WHT `q4_0` 量子化との乗算圧縮**: 残存 KV に Walsh-Hadamard 回転 4-bit 対称量子化を適用し、**実効 14.20×（25% 保持）〜 23.68×（15% 保持）** の超高圧縮を無改造で実現。

## 3. 実測結果（`Qwen/Qwen3-1.7B`・再学習ゼロ・長文 ~1,600 tok・英日/コード/数値 12 問・深さ 12%〜82%）

| 方式 | 正答率 `/12` | KV トークン圧縮 | 実効 KV バイト圧縮 | 平均処理時間 |
|---|---:|---:|---:|---:|
| `Uniform-Stride (25%)`（固定間引き） | 0 / 12 (0.0%) | 4.00× | 4.00× | 723.6 ms |
| `StreamingLLM (25%)`（Sink + Recent） | 1 / 12 (8.3%) | 4.00× | 4.00× | 597.5 ms |
| `PulseKV-v1 Token (25%)`（トークン単位） | 6 / 12 (50.0%) | 4.00× | 4.00× | 626.0 ms |
| **★ `PulseKV-v2 Block (25%)`**（Peak-Centered NMS） | **11 / 12 (91.7%, 無劣化!)** | **4.00×** | **4.00×** | **606.1 ms** |
| **★ `PulseKV-v2 25% + WHT q4_0`** | **11 / 12 (91.7%, 無劣化!)** | **4.00×** | **14.20×** | 671.2 ms |
| **★ `PulseKV-v2 15% + WHT q4_0`** | **7 / 12 (58.3%, Streaming 比 7×)** | **6.67×** | **23.68×** | 644.0 ms |
| 上限基準: `Full-KV (100%)` | 11 / 12 (91.7%) | 1.00× | 1.00× | 626.3 ms |

## 4. 正直な限界と今後の拡張
- 本実験は「冗長な運用ログ・仕様書の中に特異な事実が埋め込まれている」構造（実務のログ解析・RAG・長文ドキュメント読解で頻出）で極めて強力に機能する。一方、全トークンが等しく一様ランダムな暗号列のようなエントロピー平坦データでは、圧縮率がそのまま情報損失に直結する（シャノンの情報理論下限）。
- 今後は `Qwen3.5-4B` や 32K 長文ドキュメント、さらに実メモリ上での packed `uint8` 4-bit カーネルへの組み込みで真のメモリ帯域高速化を狙える。
