"""2026 富士通・市川研論文 4 大技術統合テスト:
1. HayateQuant (Folded-2D 2.0-bit ペア結合量子化 × K4/V2 非対称 KV キャッシュ)
2. ARC (Addressable Recall Compaction: 古い巨大ツール出力の ID 退避 & 無劣化 recall_arc 復元)
3. LOGOS (Fail-Closed バージョン管理睡眠進化・固定 Hold-out & OOD カナリアゲート・バージョン巻き戻し)
4. LLM-as-an-Improver (VRR: 局所修復行き詰まり時の Fresh Alternative Branch 生成＆再選択)
"""

from __future__ import annotations

from pathlib import Path

import torch

from mini_llm.frontier.agent import UniversalAgent
from mini_llm.frontier.arc_memory import ARCArchive
from mini_llm.frontier.backends import GenerationResult, LLMBackend
from mini_llm.frontier.memory import MemoryStore
from mini_llm.frontier.overdrive import StrataOverdriveSolver
from mini_llm.frontier.sleep_evolution import SleepEvolutionEngine
from mini_llm.kv_cache import KVCacheConfig, _dequantize_hayate_2d, _quantize_hayate_2d, hadamard_transform
from mini_llm.model import MiniLLM, ModelConfig


def test_hayate_kv_folded_2d_beats_scalar_2bit_and_saves_memory_over_q4() -> None:
    """HayateQuant Folded-2D が独立 2-bit スカラー量子化より低い 2D MSE を出し、q4_0 より実 KV メモリを削減すること."""
    torch.manual_seed(42)
    # WHT 後のガウスに近い高次元ベクトルで 2D MSE 比較
    x = hadamard_transform(torch.randn(4, 4, 64, 32))
    packed, scales = _quantize_hayate_2d(x, group_size=32)
    rec_h = _dequantize_hayate_2d(packed, scales, 32, torch.float32)
    mse_hayate = float((x - rec_h).pow(2).mean().item())

    # 同じ 2.0-bit/elem の独立 2-bit スカラー量子化 (4 レベル対称 [-1.5, -0.5, 0.5, 1.5] * rms)
    rms = x.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
    xn = x / rms
    levels = torch.tensor([-1.51, -0.453, 0.453, 1.51])
    idx = (xn.unsqueeze(-1) - levels).abs().argmin(dim=-1)
    rec_s2 = levels[idx] * rms
    mse_scalar2 = float((x - rec_s2).pow(2).mean().item())

    # Folded-2D (more geometry per bit) は同ビット数の独立 2-bit より低誤差
    assert mse_hayate < mse_scalar2

    # MiniLLM KV キャッシュ統合: hayate は q4_0 より実バイト数が小さく、正常生成できること
    cfg = ModelConfig(vocab_size=64, context_length=64, d_model=64, n_heads=4, n_kv_heads=2, n_layers=2, dropout=0.0)
    m = MiniLLM(cfg).eval()
    ids = torch.randint(0, 64, (1, 40))
    kv_q4 = m.create_kv_cache(KVCacheConfig(kv_type="q4_0", use_hadamard=True, sink_tokens=4))
    kv_ha = m.create_kv_cache(KVCacheConfig(kv_type="hayate", use_hadamard=True, sink_tokens=4))
    with torch.no_grad():
        lg_q4, _ = m(ids[:, :32], kv_cache=kv_q4)
        lg_ha, _ = m(ids[:, :32], kv_cache=kv_ha)
        dec_ha, _ = m(ids[:, 32:33], kv_cache=kv_ha)
    assert torch.isfinite(lg_ha).all() and torch.isfinite(dec_ha).all()
    assert kv_ha.memory_bytes() < kv_q4.memory_bytes()
    assert lg_q4.shape == lg_ha.shape


def test_arc_addressable_recall_compaction_in_universal_agent(tmp_path: Path) -> None:
    """ARC が古い巨大ツール出力を無劣化退避しつつ引用スタブへ圧縮し、エージェントが recall_arc で原文を完全復元できること."""
    arc = ARCArchive(archive_path=tmp_path / "arc.jsonl", compact_threshold=200)
    huge_payload = "HEADER\n" + "\n".join(f"line_{i}: SECRET_TOKEN_{i:04d} payload" for i in range(40))
    stub, ent = arc.compact_message_if_large(huge_payload, source="python_exec")
    assert ent is not None
    assert len(stub) < len(huge_payload) * 0.4
    assert ent.arc_id in stub

    ok, recalled = arc.recall(ent.arc_id, query="SECRET_TOKEN_0037")
    assert ok is True and "SECRET_TOKEN_0037" in recalled

    # UniversalAgent E2E: Step 1 で巨大ファイル読取 → Step 2 で古い出力が自動 ARC 圧縮 → Step 3 で recall_arc 復元
    big_file = tmp_path / "big_log.txt"
    big_file.write_text("\n".join(f"log_row_{i:03d}: " + "A" * 40 for i in range(45)) + "\nKEY_777=OMEGA\n", encoding="utf-8")
    seen_user_msgs: list[list[str]] = []

    class _ArcAgentBackend(LLMBackend):
        def __init__(self) -> None:
            self.step = 0

        def generate(self, messages, **kwargs) -> GenerationResult:
            self.step += 1
            seen_user_msgs.append([m["content"] for m in messages if m["role"] == "user"])
            if self.step == 1:
                return GenerationResult(
                    text='<tool_call>{"name": "file_read", "arguments": {"path": "big_log.txt", "start_line": 1, "end_line": 60}}</tool_call>',
                    elapsed_s=0.01,
                    tokens=10,
                )
            if self.step == 2:
                return GenerationResult(
                    text='<tool_call>{"name": "python_exec", "arguments": {"code": "print(1 + 1)"}}</tool_call>',
                    elapsed_s=0.01,
                    tokens=8,
                )
            if self.step == 3:
                return GenerationResult(
                    text='<tool_call>{"name": "recall_arc", "arguments": {"arc_id": "arc_0001", "query": "KEY_777"}}</tool_call>',
                    elapsed_s=0.01,
                    tokens=8,
                )
            return GenerationResult(text="復元した値は OMEGA です。", elapsed_s=0.01, tokens=6)

    agent = UniversalAgent(
        backend=_ArcAgentBackend(),
        memory_store=MemoryStore(tmp_path / "mem.json"),
        workspace_root=tmp_path,
        max_tool_steps=5,
    )
    events = list(agent.stream_turn([], "長い出力を処理して KEY_777 を確認して", thinking_mode="fast", enable_workspace=True))
    done = events[-1]
    assert done["type"] == "done"
    assert done["arc_stats"]["archived_entries"] == 1
    assert done["arc_stats"]["saved_chars"] > 600
    assert done["arc_stats"]["recall_count"] == 1
    # Step 3 時点で Step 1 の巨大出力が [ARC:arc_0001 ...] に圧縮されていること
    assert any("[ARC:arc_0001" in m for m in seen_user_msgs[2])
    # Step 4 時点で recall_arc の結果に KEY_777=OMEGA が含まれていること
    assert any("KEY_777=OMEGA" in m for m in seen_user_msgs[3])


def test_logos_sleep_evolution_versioning_fail_closed_and_rollback(tmp_path: Path) -> None:
    """LOGOS Fail-Closed ゲートが正常リリースを v1/v2 へ昇格し、異常時はロールバック・任意バージョン復元できること."""
    eng = SleepEvolutionEngine(tmp_path)
    eng.record_solved_lesson(
        problem_id="lesson_v1",
        question="独自関数 alpha_calc(x) を実装せよ",
        verified_code="def alpha_calc(x): return x + 10",
        verification_tests="assert alpha_calc(5) == 15",
    )
    r1 = eng.run_sleep_cycle(mode="fast_session")
    assert r1["ok"] is True
    assert r1["logos_version"] == 1
    assert r1["rolled_back"] is False
    assert r1["logos_gate"]["ood_false_hits"] == 0

    # v2 を追加昇格
    eng.record_solved_lesson(
        problem_id="lesson_v2",
        question="独自関数 beta_calc(x) を実装せよ",
        verified_code="def beta_calc(x): return x * 3",
        verification_tests="assert beta_calc(4) == 12",
    )
    r2 = eng.run_sleep_cycle(mode="fast_session")
    assert r2["ok"] is True
    assert r2["logos_version"] == 2
    assert r2["logos_gate"]["holdout_passed"] >= 1

    # v1 へロールバックすると v2 が未統合へ戻り archived 行数も復元される
    rb = eng.rollback_to_version(1)
    assert rb["ok"] is True
    assert rb["rolled_back_to"] == 1
    st = eng.get_status()
    assert st["consolidated_lessons"] == 1
    assert st["pending_lessons"] == 1


def test_llm_as_an_improver_vrr_fresh_branch_rescues_stuck_local_repair() -> None:
    """LLM-as-an-Improver (VRR): 局所修復が 2 回とも行き詰まった難問を Fresh Alternative Branch が別方針で突破すること."""

    class _StuckThenFreshBackend(LLMBackend):
        def generate(self, messages, **kwargs) -> GenerationResult:
            sys_txt = messages[0].get("content", "")
            if "QA エンジニア" in sys_txt:
                return GenerationResult(text="```python\nassert f(5) == 25\nassert f(-3) == 9\n```", elapsed_s=0.01, tokens=6)
            if "Fresh-Approach" in sys_txt:
                # 過去コードを見ずゼロから別アルゴリズムで正解を出力！
                return GenerationResult(text="```python\ndef f(x):\n    return abs(x) ** 2\n```", elapsed_s=0.01, tokens=8)
            if "熟練デバッガ" in sys_txt:
                # 局所修復は負数の扱いにハマり続ける
                return GenerationResult(text="```python\ndef f(x):\n    return x * 5 if x > 0 else x\n```", elapsed_s=0.01, tokens=8)
            # 初稿（誤方針）
            return GenerationResult(text="```python\ndef f(x):\n    return x * 5\n```", elapsed_s=0.01, tokens=6)

    solver = StrataOverdriveSolver(_StuckThenFreshBackend(), max_repairs=2, enable_vrr_fresh_branch=True)
    res = solver.solve("整数の二乗を返す f(x) を実装せよ", problem_id="vrr_rescue")
    assert res.verdict == "PASS"
    assert res.vrr_fresh_used is True
    assert res.vrr_fresh_won is True
    assert res.candidates_evaluated >= 3
    assert "abs(x) ** 2" in res.code


def test_cross_family_test_synthesis_breaks_correlated_blind_spot() -> None:
    """同一モデルの共倒れ盲点（実装と自己テストの両方で単項+を忘れる）を異系統テスト合成が突いて修復突破すること."""

    class _BlindMainBackend(LLMBackend):
        def generate(self, messages, **kwargs) -> GenerationResult:
            sys_txt = messages[0].get("content", "")
            if "QA エンジニア" in sys_txt:
                # 主モデルは単項マイナスしかテストしない（共倒れ盲点）
                return GenerationResult(text="```python\nassert parse_num('-5') == -5\nassert parse_num('3') == 3\n```", elapsed_s=0.01, tokens=6)
            if "熟練デバッガ" in sys_txt:
                # 異系統テストの失敗を見て単項プラスに対応
                assert "+5" in messages[-1]["content"]
                return GenerationResult(
                    text="```python\ndef parse_num(s):\n    s = s.strip()\n    return int(s)\n```",
                    elapsed_s=0.01,
                    tokens=8,
                )
            # 初稿は単項プラスで落ちる実装
            return GenerationResult(
                text="```python\ndef parse_num(s):\n    s = s.strip()\n    if s.startswith('+'): raise ValueError('unexpected +')\n    return int(s)\n```",
                elapsed_s=0.01,
                tokens=8,
            )

    class _CrossFamilyCriticBackend(LLMBackend):
        def generate(self, messages, **kwargs) -> GenerationResult:
            # 異系統モデルは重複 1 本 + 単項プラスの盲点テスト 1 本を提案
            return GenerationResult(
                text="```python\nassert parse_num('3') == 3\nassert parse_num('+5') == 5\n```",
                elapsed_s=0.01,
                tokens=8,
            )

    # 異系統なしでは初稿が偽合格で素通りしてしまう
    sol_single = StrataOverdriveSolver(_BlindMainBackend(), max_repairs=1)
    r_single = sol_single.solve("符号付き整数文字列をパースする parse_num(s) を実装せよ")
    assert r_single.repairs_used == 0
    assert "unexpected +" in r_single.code

    # 異系統テスト合成ありでは +5 テストが盲点を暴き、1 回修復で正しく突破する
    sol_cf = StrataOverdriveSolver(_BlindMainBackend(), max_repairs=1, test_backend=_CrossFamilyCriticBackend())
    r_cf = sol_cf.solve("符号付き整数文字列をパースする parse_num(s) を実装せよ")
    assert r_cf.verdict == "PASS"
    assert r_cf.cross_family_tests_count == 1
    assert r_cf.repairs_used == 1
    assert "unexpected +" not in r_cf.code

