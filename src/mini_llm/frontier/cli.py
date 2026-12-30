"""Frontier 思考エンジン CLI（手元の Qwen3.8-27B / OpenAI互換API / 自作MiniLLM 対応）.

実行例:
    # 手元の Qwen3.8-27B (PHOTON CUDA + q4_0) を自動検出して対話
    uv run mini-llm-frontier

    # 難問を Test-Time Scaling (Best-of-3 + サンドボックス実行検証) で解く
    uv run mini-llm-frontier --mode best_of_n --candidates 3 --prompt "長さNの配列から最長増加部分列の長さをO(N log N)で求める関数 lis_len(nums) を実装してください"

    # 長文ファイルやフォルダを PHOTON + ARC 方式で調査
    uv run mini-llm-frontier --doc src/mini_llm --prompt "KVキャッシュのWalsh-Hadamard変換はどこで実装されていますか？"

    # 単発回答 vs Frontier 思考エンジンの実力比較ベンチマーク
    uv run mini-llm-frontier --benchmark
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from mini_llm.frontier.backends import (
    AetherGGUFBackend,
    AetherLoRABackend,
    LLMBackend,
    MiniLLMBackend,
    OpenAICompatBackend,
    PhotonBackend,
    detect_local_photon_assets,
)
from mini_llm.frontier.benchmark import run_hard_benchmark
from mini_llm.frontier.engine import FrontierEngine, FrontierResult
from mini_llm.frontier.sandbox import extract_python_blocks, run_python_sandbox

_RESEARCH_EXTS = {".txt", ".md", ".py", ".ts", ".tsx", ".js", ".json", ".toml", ".yaml", ".yml", ".cpp", ".h", ".c"}


def load_research_corpus(path: str | Path) -> str:
    """単一ファイルまたはフォルダ配下のテキスト・ソースコードを行番号調査用に連結して読み込む."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"参照パスが見つかりません: {target}")
    if target.is_file():
        return target.read_text(encoding="utf-8", errors="replace")

    files = sorted(
        p
        for p in target.rglob("*")
        if p.is_file()
        and p.suffix.lower() in _RESEARCH_EXTS
        and "__pycache__" not in p.parts
        and ".venv" not in p.parts
    )
    if not files:
        raise ValueError(f"調査可能なテキスト/コードファイルが見つかりません: {target}")

    sections: list[str] = []
    for f in files:
        rel = f.relative_to(target).as_posix()
        body = f.read_text(encoding="utf-8", errors="replace").strip()
        if body:
            sections.append(f"=== FILE: {rel} ===\n{body}")
    return "\n\n".join(sections)


BUILTIN_BENCHMARK: list[dict[str, str]] = [
    {
        "id": "lis_nlogn",
        "prompt": (
            "整数リスト nums の狭義最長増加部分列（Strictly Increasing Subsequence）の長さを "
            "O(N log N) で返す Python 関数 `lis_len(nums: list[int]) -> int` を実装してください。"
            "空リストの場合は 0 を返します。"
        ),
        "test": (
            "assert lis_len([]) == 0\n"
            "assert lis_len([10, 9, 2, 5, 3, 7, 101, 18]) == 4\n"
            "assert lis_len([7, 7, 7, 7]) == 1\n"
            "assert lis_len([0, 1, 0, 3, 2, 3]) == 4\n"
            "assert lis_len(list(range(2000))) == 2000\n"
        ),
    },
    {
        "id": "interval_merge",
        "prompt": (
            "閉区間のリスト `intervals: list[tuple[int, int]]` を受け取り、重なり合う区間や端点がつながる区間を"
            "すべてマージして昇順のタプルリストで返す関数 `merge_intervals(intervals)` を実装してください。"
        ),
        "test": (
            "assert merge_intervals([]) == []\n"
            "assert merge_intervals([(1, 3), (2, 6), (8, 10), (15, 18)]) == [(1, 6), (8, 10), (15, 18)]\n"
            "assert merge_intervals([(5, 7), (1, 4), (4, 5)]) == [(1, 7)]\n"
            "assert merge_intervals([(10, 12), (1, 2), (3, 9), (2, 3)]) == [(1, 9), (10, 12)]\n"
        ),
    },
    {
        "id": "modular_fib",
        "prompt": (
            "非負整数 n に対してフィボナッチ数 F(n) (F(0)=0, F(1)=1) を 10**9 + 7 で割った余りを "
            "O(log n) 時間で求める関数 `fib_mod(n: int) -> int` を実装してください。"
        ),
        "test": (
            "MOD = 10**9 + 7\n"
            "assert fib_mod(0) == 0\n"
            "assert fib_mod(1) == 1\n"
            "assert fib_mod(10) == 55\n"
            "assert fib_mod(50) == 12586269025 % MOD\n"
            "assert fib_mod(10**12) == 730695249\n"
        ),
    },
]


def build_backend(args: argparse.Namespace) -> LLMBackend:
    if args.backend == "photon":
        return PhotonBackend(
            worker=args.worker,
            photon_bundle=args.photon_bundle,
            context=args.context,
            exact_tokens=args.exact_tokens,
            search_steps=args.photon_search,
            kv_type=args.kv_type,
            device=args.device,
        )
    if args.backend == "qwopus":
        model_p = Path(args.aether_gguf) if args.aether_gguf else Path("checkpoints/Qwopus3.5-9B-v3/Qwopus3.5-9B-v3.Q4_K_M.gguf")
        lora_p = Path(args.aether_lora_gguf) if args.aether_lora_gguf != "checkpoints/Aether-8B-v2/Aether-8B-v2-lora-f16.gguf" else None
        return AetherGGUFBackend(
            model_gguf=model_p,
            lora_gguf=lora_p,
            context=min(args.context, 8192),
        )
    if args.backend == "aether-qwen35":
        from mini_llm.frontier.server import resolve_aether_qwen35_paths

        model_p, lora_p, _ = resolve_aether_qwen35_paths(
            quant=getattr(args, "quant", "q4km"),
            aether_gguf=args.aether_gguf,
            aether_lora_gguf=args.aether_lora_gguf,
        )
        return AetherGGUFBackend(
            model_gguf=model_p,
            lora_gguf=lora_p,
            context=min(args.context, 16384),
        )
    if args.backend == "aether-gguf":
        return AetherGGUFBackend(
            model_gguf=args.aether_gguf,
            lora_gguf=args.aether_lora_gguf,
            context=min(args.context, 16384),
        )
    if args.backend == "aether":
        return AetherLoRABackend(adapter_dir=args.aether_dir)
    if args.backend == "openai":
        return OpenAICompatBackend(
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
        )
    return MiniLLMBackend(
        checkpoint=args.checkpoint,
        kv_type=args.kv_type,
        device="auto" if args.device == "cuda" else args.device,
    )


def print_result(res: FrontierResult) -> None:
    print("\n" + "=" * 72)
    status = "検証合格 (VERIFIED)" if res.verified else "未検証/要確認"
    print(f"[Frontier Result] mode={res.mode} | status={status} | time={res.elapsed_s:.2f}s")
    if res.candidates:
        c_summary = ", ".join(
            f"#{c.candidate_idx + 1}(r={c.rounds}, ok={bool(c.sandbox and c.sandbox.passed)}, score={c.score:.1f})"
            for c in res.candidates
        )
        print(f"[Candidates]      {c_summary}")
    if res.search_trace:
        searches = [t for t in res.search_trace if t.get("event") == "search"]
        ctx = next((t for t in res.search_trace if t.get("event") == "context"), {})
        print(
            f"[PHOTON Research] ctx={ctx.get('mode', '?')} ({ctx.get('kept_lines', 0)}/{ctx.get('total_lines', 0)} lines) "
            f"| searches={len(searches)}"
        )
        for s in searches:
            print(f"                  - _{s['action']} {s['query']!r} -> {s['matched']} hits")
    print("=" * 72)
    print(res.answer)
    if res.final_extracted:
        print(f"\n[Final Answer] {res.final_extracted}")
    print()


def run_benchmark(engine: FrontierEngine, max_rounds: int, n_candidates: int) -> None:
    print("=" * 72)
    print(f"Frontier 実力比較ベンチマーク（全 {len(BUILTIN_BENCHMARK)} 問: 単発 Baseline vs Frontier 検証エンジン）")
    print("=" * 72)

    base_ok = 0
    front_ok = 0

    for item in BUILTIN_BENCHMARK:
        pid = item["id"]
        print(f"\n--- 問題: {pid} ---")
        # 1. 単発 Baseline（検証・修正なし）
        gen = engine.backend.generate(
            messages=[{"role": "user", "content": item["prompt"]}],
            max_tokens=1024,
            temperature=0.0,
            seed=42,
            enable_thinking=engine.enable_thinking,
        )
        blocks = extract_python_blocks(gen.text)
        b_pass = bool(blocks and run_python_sandbox(blocks[-1], test_code=item["test"]).passed)
        base_ok += int(b_pass)

        # 2. Frontier エンジン（Best-of-N + 実行検証＆自己修正 + テスト合格時 Early Stop）
        res = engine.solve_best_of_n(
            question=item["prompt"],
            n_candidates=n_candidates,
            test_code=item["test"],
            max_rounds=max_rounds,
            early_stop_on_test=True,
        )
        f_pass = res.verified
        front_ok += int(f_pass)
        print(
            f"  Baseline(単発): {'PASS' if b_pass else 'FAIL'} ({gen.elapsed_s:.1f}s) | "
            f"Frontier(検証+N={n_candidates}): {'PASS' if f_pass else 'FAIL'} ({res.elapsed_s:.1f}s)"
        )

    print("\n" + "=" * 72)
    print(f"[Benchmark Summary] Baseline: {base_ok}/{len(BUILTIN_BENCHMARK)} -> Frontier: {front_ok}/{len(BUILTIN_BENCHMARK)}")
    print("=" * 72)


def interactive_loop(
    engine: FrontierEngine,
    mode: str,
    n_candidates: int,
    max_rounds: int,
    max_tokens: int,
    doc_text: str | None,
) -> None:
    print("=" * 72)
    print("MiniLLM Frontier 思考エンジン（Test-Time Compute × 実行検証 × PHOTON検索）")
    print(f"モード: {mode} | Best-of-N={n_candidates} | 最大修正={max_rounds} | 参照文書={'あり' if doc_text else 'なし'}")
    print("コマンド: /mode auto|verify|best_of_n|research | /n <数> | /doc <パス> | /clear-doc | /quit")
    print("=" * 72)

    while True:
        try:
            q = input("\n質問 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n終了します。")
            break
        if not q:
            continue
        if q in {"/quit", "/exit", "quit", "exit"}:
            print("終了します。")
            break
        if q.startswith("/mode "):
            m = q.split(maxsplit=1)[1].strip()
            if m in {"auto", "verify", "best_of_n", "research"}:
                mode = m
                print(f"mode = {mode}")
            else:
                print("auto / verify / best_of_n / research から選んでください。")
            continue
        if q.startswith("/n "):
            try:
                n_candidates = max(1, int(q.split(maxsplit=1)[1]))
                print(f"n_candidates = {n_candidates}")
            except ValueError:
                print("整数を指定してください（例: /n 3）")
            continue
        if q.startswith("/doc "):
            p = q.split(maxsplit=1)[1].strip()
            try:
                doc_text = load_research_corpus(p)
                print(f"参照文書を読み込みました: {p} ({len(doc_text):,} 文字)")
            except Exception as exc:
                print(f"読み込み失敗: {exc}")
            continue
        if q == "/clear-doc":
            doc_text = None
            print("参照文書を解除しました。")
            continue

        res = engine.solve(
            question=q,
            mode=mode,
            document=doc_text,
            n_candidates=n_candidates,
            max_rounds=max_rounds,
            max_tokens=max_tokens,
        )
        print_result(res)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    parser = argparse.ArgumentParser(description="Frontier 思考エンジン CLI（Qwen3.8-27B / OpenAI API / MiniLLM）")
    parser.add_argument("--backend", type=str, default="photon", choices=["photon", "qwopus", "aether-qwen35", "aether-gguf", "aether", "openai", "mini"])
    parser.add_argument("--aether-dir", type=str, default="checkpoints/Aether-8B-v2/lora_adapter", help="自己進化済み Aether-8B-v2 LoRA アダプタのパス")
    parser.add_argument("--aether-gguf", type=str, default=None, help="Aether-8B ベース GGUF のパス")
    parser.add_argument("--aether-lora-gguf", type=str, default="checkpoints/Aether-8B-v2/Aether-8B-v2-lora-f16.gguf", help="Aether-8B LoRA GGUF のパス")
    parser.add_argument("--quant", type=str, default="q4km", choices=["q4km", "iq4xs", "iq3m"], help="Aether-Qwen3.5-9B-v1 の量子化サイズ選択 (q4km / iq4xs / iq3m=4GB級)")
    parser.add_argument("--mode", type=str, default="auto", choices=["auto", "verify", "best_of_n", "opus", "research"])
    parser.add_argument("--prompt", type=str, default=None, help="1回だけ解いて終了する質問")
    parser.add_argument("--doc", type=str, default=None, help="PHOTON 長文調査に使うファイル/フォルダ")
    parser.add_argument("--test-code", type=str, default=None, help="verify/best_of_n 用の追加 assert テストコード")
    parser.add_argument("--candidates", type=int, default=3, help="Best-of-N の候補数")
    parser.add_argument("--max-rounds", type=int, default=3, help="コード検証・自己修正の最大ラウンド数")
    parser.add_argument("--max-tokens", type=int, default=1024, help="1回の最大生成トークン数")
    parser.add_argument("--thinking", action="store_true", help="モデルの <think> 思考トークン出力を常時有効化")
    parser.add_argument("--escalate-thinking", action="store_true", help="1回目失敗した難問だけ <think> 思考モードへ自動昇格")
    parser.add_argument("--benchmark", action="store_true", help="3問のクイック比較ベンチマークを実行")
    parser.add_argument("--benchmark-hard", action="store_true", help="12問の難問比較ベンチマーク（Baseline vs Fast vs Deep）を実行")

    # PhotonBackend オプション（省略時は手元の Qwen3.8-27B .photon と build-a14 を自動検出）
    parser.add_argument("--worker", type=str, default=None, help="photon-core.exe のパス")
    parser.add_argument("--photon-bundle", type=str, default=None, help=".photon バンドルのパス")
    parser.add_argument("--context", type=int, default=32768, help="PHOTON コンテキスト長")
    parser.add_argument("--exact-tokens", type=int, default=4096, help="PHOTON 原文保持予算")
    parser.add_argument("--photon-search", type=int, default=0, help="photon-core 側の検索回数 (0-8)")
    parser.add_argument("--kv-type", type=str, default="q4_0", choices=["f16", "q8_0", "q4_0"])
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])

    # OpenAI 互換 API オプション
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", type=str, default="default")
    parser.add_argument("--api-key", type=str, default="local")

    # MiniLLM オプション
    parser.add_argument("--checkpoint", type=str, default="checkpoints/hybrid_ja/latest.pt")
    args = parser.parse_args()

    if args.backend == "photon":
        assets = detect_local_photon_assets()
        print(
            f"[Photon Assets] worker={args.worker or assets['worker']} | "
            f"bundle={args.photon_bundle or assets['photon_bundle']} | kv={args.kv_type}",
            file=sys.stderr,
        )

    doc_text = load_research_corpus(args.doc) if args.doc else None
    with build_backend(args) as backend:
        engine = FrontierEngine(backend=backend, enable_thinking=args.thinking)
        if args.benchmark_hard:
            run_hard_benchmark(engine, n_candidates=args.candidates, max_rounds=args.max_rounds)
            return
        if args.benchmark:
            run_benchmark(engine, max_rounds=args.max_rounds, n_candidates=args.candidates)
            return
        if args.prompt is not None:
            res = engine.solve(
                question=args.prompt,
                mode=args.mode,
                document=doc_text,
                test_code=args.test_code,
                n_candidates=args.candidates,
                max_rounds=args.max_rounds,
                max_tokens=args.max_tokens,
            )
            print_result(res)
            return
        interactive_loop(
            engine=engine,
            mode=args.mode,
            n_candidates=args.candidates,
            max_rounds=args.max_rounds,
            max_tokens=args.max_tokens,
            doc_text=doc_text,
        )


if __name__ == "__main__":
    main()
