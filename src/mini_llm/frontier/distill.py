"""自己進化パイプライン Step 1: Frontier 27B で万能検証済みオリジナル学習データを自動生成するツール.

手元の RTX 4070 + Qwen3.8-27B（Frontier 思考エンジン＋UniversalAgent）を使い、
以下の4ジャンルのタスクを解かせ、**テスト・検算・ツール実行に完全合格したトレースだけ** を
オリジナル学習データセット（JSONL）として収集します:
1. 難問アルゴリズム・デバッグ（HARD_BENCHMARK 全12問 — サンドボックス全テスト合格のみ採用）
2. 算術・論理推論（厳密数値一致のみ採用）
3. PHOTON 長文根拠検索（行番号＋最新値の厳密一致のみ採用）
4. 万能自律ツール実行（UniversalAgent で python_exec / memory_save / doc_grep を実際に成功させたマルチターン会話）

実行例:
    uv run mini-llm-distill --out data/distill/verified_traces.jsonl --max-code-problems 12 --synthetic-count 16 --agent-tasks 6
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
import time
from pathlib import Path

from mini_llm.frontier.agent import UniversalAgent
from mini_llm.frontier.benchmark import HARD_BENCHMARK, BenchmarkProblem
from mini_llm.frontier.cli import build_backend
from mini_llm.frontier.engine import FrontierEngine
from mini_llm.frontier.memory import MemoryStore
from mini_llm.frontier.sandbox import extract_final_answer, extract_python_blocks, run_python_sandbox

DISTILL_SYSTEM_PROMPT = (
    "あなたは世界最高水準の万能エンジニア兼推論AI（Aether Frontier AI）です。"
    "手順と境界条件を簡潔に整理した上で、正確で効率的な解決コード（```python ... ```）"
    "または根拠付きの最終回答（`#### <答え>`）を出力してください。"
)


def build_synthetic_exact_tasks(count: int = 16, seed: int = 42) -> list[dict[str, str]]:
    """算術・論理・PHOTON型長文根拠検索の自動生成タスク（答えが厳密に自動検証可能）."""
    rng = random.Random(seed)
    tasks: list[dict[str, str]] = []
    items = [
        "非常口の暗証番号",
        "サーバー室の入室コード",
        "冷凍倉庫の設定温度",
        "予備発電機の点検ID",
        "屋上ハッチの解除番号",
        "機材庫のダイヤル番号",
        "避難階段の開錠コード",
    ]
    for i in range(count):
        if i % 2 == 0:
            a, b, c = rng.randint(15, 98), rng.randint(4, 19), rng.randint(10, 85)
            ans = a * b - c
            tasks.append(
                {
                    "id": f"synth_math_{i:02d}",
                    "category": "Math",
                    "task_type": "exact",
                    "prompt": (
                        f"倉庫に1箱あたり {a} 個入りの部品箱が {b} 箱あります。"
                        f"そこから検品のために {c} 個を取り出した残りは何個ですか？"
                        "途中計算を簡潔に示し、最後に `#### <数字>` で答えてください。"
                    ),
                    "answer": str(ans),
                }
            )
        else:
            target = items[i % len(items)]
            old_v = rng.randint(1000, 9999)
            new_v = rng.randint(1000, 9999)
            while new_v == old_v:
                new_v = rng.randint(1000, 9999)
            lines = [
                f"[1] 5月1日: {target}は {old_v} で運用を開始した。",
                f"[2] 5月6日: 照明のLED化工事を完了した（伝票番号 {rng.randint(100, 999)}）。",
                f"[3] 5月12日: 通路の安全柵を補修し、点検表へ記入した。",
                f"[4] 5月19日: セキュリティ改定に伴い、{target}を {new_v} へ更新した。",
                f"[5] 5月24日: 清掃および換気フィルター交換を実施した。",
            ]
            rng.shuffle(lines)
            doc = "\n".join(lines)
            tasks.append(
                {
                    "id": f"synth_photon_{i:02d}",
                    "category": "PHOTON-Research",
                    "task_type": "exact",
                    "prompt": (
                        f"以下の記録だけを読み、最新の「{target}」を該当する行番号 `[N]` とともに答えてください。"
                        f"最後に必ず `#### <数字>` のみを1行で明記すること。\n\n{doc}"
                    ),
                    "answer": str(new_v),
                }
            )
    return tasks


def build_agent_tool_tasks() -> list[dict]:
    """万能エージェントの自律ツール実行（python_exec / doc_grep / memory_save）を蒸留するためのタスク."""
    return [
        {
            "id": "agent_prime_sum",
            "category": "Agent-Python",
            "prompt": "Pythonツールを実際に使って、10万以下の素数の個数と合計を正確に計算して答えてください。",
            "expected_tool": "python_exec",
            "must_contain": "9592",
            "documents": [],
            "enable_python": True,
        },
        {
            "id": "agent_comb_calc",
            "category": "Agent-Python",
            "prompt": "Pythonツールを使って、20人から5人を選ぶ組み合わせ数 C(20, 5) と 15!（15の階乗）を正確に計算して答えてください。",
            "expected_tool": "python_exec",
            "must_contain": "15504",
            "documents": [],
            "enable_python": True,
        },
        {
            "id": "agent_stats_calc",
            "category": "Agent-Python",
            "prompt": "Pythonツールでリスト [12, 18, 25, 31, 44, 52, 68] の平均値と中央値と標準偏差（小数点第2位まで）を正確に計算してください。",
            "expected_tool": "python_exec",
            "must_contain": "31",
            "documents": [],
            "enable_python": True,
        },
        {
            "id": "agent_doc_grep",
            "category": "Agent-PHOTON",
            "prompt": "添付資料を doc_grep ツールで検索し、バックアップサーバーのポート番号を行番号つきで答えてください。",
            "expected_tool": "doc_grep",
            "must_contain": "8443",
            "documents": [
                {
                    "name": "infra_memo.txt",
                    "content": "\n".join(
                        [
                            "運用メモ: Webフロントはポート 3000 で稼働中。",
                            "運用メモ: 監視ダッシュボードはポート 9090 を使用。",
                            "運用メモ: バックアップサーバーの待受ポート番号は 8443 に変更済み。",
                            "運用メモ: 週次メンテナンスは毎週日曜 03:00 に実施。",
                        ]
                    ),
                }
            ],
            "enable_python": False,
        },
        {
            "id": "agent_memory_pref",
            "category": "Agent-Memory",
            "prompt": "私は結論を先に箇条書きでまとめるスタイルが好みだということを長期記憶に保存してください。",
            "expected_tool": "memory_save",
            "must_contain": "",
            "documents": [],
            "enable_python": False,
        },
        {
            "id": "agent_memory_env",
            "category": "Agent-Memory",
            "prompt": "開発環境は Windows 11 + Python 3.12 + RTX 4070 12GB であることを長期記憶に保存しておいてください。",
            "expected_tool": "memory_save",
            "must_contain": "",
            "documents": [],
            "enable_python": False,
        },
    ]


def generate_verified_traces(
    engine: FrontierEngine,
    out_path: str | Path = "data/distill/verified_traces.jsonl",
    max_code_problems: int = 12,
    synthetic_count: int = 16,
    agent_task_count: int = 6,
    n_candidates: int = 2,
    max_rounds: int = 3,
    escalate_thinking: bool = True,
    seed: int = 42,
) -> dict[str, int | float | str]:
    """Frontier 思考エンジン＋UniversalAgent で問題を解き、完全合格したトレースだけを JSONL へ保存する."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    code_problems: list[BenchmarkProblem] = HARD_BENCHMARK[:max_code_problems]
    exact_tasks = build_synthetic_exact_tasks(count=synthetic_count, seed=seed)
    agent_tasks = build_agent_tool_tasks()[:agent_task_count]

    records: list[dict] = []
    attempted = 0
    t0 = time.perf_counter()

    # 1. 難問コーディング（サンドボックス全テスト合格のみ採用）
    for prob in code_problems:
        attempted += 1
        res = engine.solve_best_of_n(
            question=prob.prompt,
            n_candidates=n_candidates,
            test_code=prob.test,
            max_rounds=max_rounds,
            early_stop_on_test=True,
            escalate_thinking=escalate_thinking,
            base_seed=seed + attempted,
        )
        blocks = extract_python_blocks(res.answer)
        if res.verified and blocks:
            check = run_python_sandbox(blocks[-1], test_code=prob.test, timeout_s=8.0)
            if check.passed:
                records.append(
                    {
                        "id": prob.id,
                        "category": prob.category,
                        "task_type": "code",
                        "verified": True,
                        "elapsed_s": round(res.elapsed_s, 2),
                        "test_code": prob.test,
                        "messages": [
                            {"role": "system", "content": DISTILL_SYSTEM_PROMPT},
                            {"role": "user", "content": prob.prompt},
                            {"role": "assistant", "content": res.answer},
                        ],
                    }
                )
                print(f"  [VERIFIED] {prob.id} ({prob.category}, {res.elapsed_s:.1f}s)")
            else:
                print(f"  [SKIP]     {prob.id} (最終再検証に失敗)")
        else:
            print(f"  [REJECT]   {prob.id} (検証未合格のため除外)")

    # 2. 算術・PHOTON 長文根拠検索タスク（厳密一致のみ採用）
    for task in exact_tasks:
        attempted += 1
        gen = engine.backend.generate(
            messages=[
                {"role": "system", "content": DISTILL_SYSTEM_PROMPT},
                {"role": "user", "content": task["prompt"]},
            ],
            max_tokens=512,
            temperature=0.0,
            seed=seed + attempted,
            enable_thinking=False,
        )
        extracted = (extract_final_answer(gen.text) or "").replace(",", "").strip()
        if extracted == task["answer"]:
            records.append(
                {
                    "id": task["id"],
                    "category": task["category"],
                    "task_type": "exact",
                    "verified": True,
                    "elapsed_s": round(gen.elapsed_s, 2),
                    "expected_answer": task["answer"],
                    "messages": [
                        {"role": "system", "content": DISTILL_SYSTEM_PROMPT},
                        {"role": "user", "content": task["prompt"]},
                        {"role": "assistant", "content": gen.text.strip()},
                    ],
                }
            )
            print(f"  [VERIFIED] {task['id']} ({task['category']}, {gen.elapsed_s:.1f}s)")
        else:
            print(f"  [REJECT]   {task['id']} (期待={task['answer']} vs 出力={extracted!r})")

    # 3. 万能エージェント自律ツール実行トレース（python_exec / doc_grep / memory_save）
    if agent_tasks:
        with tempfile.TemporaryDirectory(prefix="distill_agent_") as td:
            ms = MemoryStore(Path(td) / "mem.json")
            agent = UniversalAgent(backend=engine.backend, memory_store=ms, max_tool_steps=3)
            for at in agent_tasks:
                attempted += 1
                done_ev = None
                for ev in agent.stream_turn(
                    history=[],
                    user_message=at["prompt"],
                    documents=at["documents"],
                    thinking_mode="fast",
                    enable_web=False,
                    enable_python=at["enable_python"],
                ):
                    if ev["type"] == "done":
                        done_ev = ev

                if done_ev is None:
                    print(f"  [REJECT]   {at['id']} (完了イベントなし)")
                    continue

                used = done_ev.get("tools_used", [])
                ans = done_ev.get("answer", "").strip()
                tool_ok = any(t["name"] == at["expected_tool"] and t["ok"] for t in used)
                ans_ok = (not at["must_contain"]) or (at["must_contain"] in ans.replace(",", ""))

                if tool_ok and ans_ok and ans:
                    # ツール呼び出し -> 結果 -> 最終回答のマルチターン会話をそのまま SFT 教材として保存
                    t0_call = next(t for t in used if t["name"] == at["expected_tool"] and t["ok"])
                    msgs = [
                        {"role": "system", "content": DISTILL_SYSTEM_PROMPT},
                        {"role": "user", "content": at["prompt"]},
                        {
                            "role": "assistant",
                            "content": f'<tool_call>{json.dumps({"name": t0_call["name"], "arguments": t0_call["arguments"]}, ensure_ascii=False)}</tool_call>',
                        },
                        {"role": "user", "content": f"ツール `{t0_call['name']}` の実行結果 (成功):\n{t0_call['output']}"},
                        {"role": "assistant", "content": ans},
                    ]
                    records.append(
                        {
                            "id": at["id"],
                            "category": at["category"],
                            "task_type": "agent_tool",
                            "verified": True,
                            "elapsed_s": done_ev.get("elapsed_s", 0.0),
                            "messages": msgs,
                        }
                    )
                    print(f"  [VERIFIED] {at['id']} ({at['category']}, {done_ev.get('elapsed_s', 0.0):.1f}s)")
                else:
                    print(f"  [REJECT]   {at['id']} (tool_ok={tool_ok}, ans_ok={ans_ok})")

    with out.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    elapsed_total = round(time.perf_counter() - t0, 1)
    summary = {
        "out_path": str(out),
        "attempted": attempted,
        "verified": len(records),
        "pass_rate": round(len(records) / max(1, attempted) * 100.0, 1),
        "elapsed_s": elapsed_total,
    }
    print(
        f"\n[Distill Done] {summary['verified']}/{summary['attempted']} 件の検証済みオリジナルデータを保存 "
        f"({summary['pass_rate']}%, {elapsed_total}s) -> {out}"
    )
    return summary


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    parser = argparse.ArgumentParser(description="Frontier 27B で万能検証済みオリジナル学習データ (JSONL) を生成します。")
    parser.add_argument("--out", type=str, default="data/distill/verified_traces.jsonl")
    parser.add_argument("--max-code-problems", type=int, default=12, help="収集するコード難問数 (最大12)")
    parser.add_argument("--synthetic-count", type=int, default=16, help="算術＋PHOTON長文根拠タスク数")
    parser.add_argument("--agent-tasks", type=int, default=6, help="万能自律ツール実行タスク数 (最大6)")
    parser.add_argument("--candidates", type=int, default=2)
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--no-escalate", action="store_true", help="難問時の <think> 昇格を無効化")
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--backend", type=str, default="photon", choices=["photon", "openai", "mini"])
    parser.add_argument("--worker", type=str, default=None)
    parser.add_argument("--photon-bundle", type=str, default=None)
    parser.add_argument("--context", type=int, default=16384)
    parser.add_argument("--exact-tokens", type=int, default=4096)
    parser.add_argument("--photon-search", type=int, default=0)
    parser.add_argument("--kv-type", type=str, default="q4_0", choices=["f16", "q8_0", "q4_0"])
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", type=str, default="default")
    parser.add_argument("--api-key", type=str, default="local")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/hybrid_ja/latest.pt")
    args = parser.parse_args()

    with build_backend(args) as backend:
        engine = FrontierEngine(backend=backend, enable_thinking=False)
        generate_verified_traces(
            engine=engine,
            out_path=args.out,
            max_code_problems=args.max_code_problems,
            synthetic_count=args.synthetic_count,
            agent_task_count=args.agent_tasks,
            n_candidates=args.candidates,
            max_rounds=args.max_rounds,
            escalate_thinking=not args.no_escalate,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
