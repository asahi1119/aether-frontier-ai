"""Qwen3.5-9B (Base / Aether-Qwen3.5-9B-v1 / v2) を C++ CUDA GGUF で厳密比較するベンチマーク."""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from mini_llm.frontier.backends import AetherGGUFBackend, LLMBackend, PhotonBackend

PY_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
ANS_RE = re.compile(r"####\s*([^\n]+)")

CODE_SYSTEM_PROMPT = (
    "あなたは世界最高水準のアルゴリズム競技・ソフトウェアエンジニアAIです。"
    "前置きや長い解説は一切書かず、エッジケースと計算量を厳密に満たす完全な Python コードだけを "
    "```python ... ``` ブロック 1 つで出力してください。"
)

EXACT_SYSTEM_PROMPT = (
    "あなたは正確な推論AIです。簡潔に確認した上で、必ず最終行に `#### <数字>` だけを明記してください。"
)

HELD_OUT_CODE: list[tuple[str, str, str]] = [
    (
        "palindrome_min_cut",
        "文字列 s をすべて回文の部分文字列に分割するとき、必要な最小カット数を O(N^2) で返す関数 `min_palindrome_cuts(s: str) -> int` を実装してください。",
        "assert min_palindrome_cuts('')==0\nassert min_palindrome_cuts('a')==0\nassert min_palindrome_cuts('aab')==1\nassert min_palindrome_cuts('abacdc')==1\nassert min_palindrome_cuts('abccbc')==2",
    ),
    (
        "distinct_subseq_mod",
        "文字列 s の部分列のうち t と一致するものの個数を mod (10**9+7) で返す関数 `num_distinct_subseq(s: str, t: str) -> int` を実装してください。",
        "assert num_distinct_subseq('rabbbit', 'rabbit')==3\nassert num_distinct_subseq('babgbag', 'bag')==5\nassert num_distinct_subseq('abc', '')==1\nassert num_distinct_subseq('', 'a')==0",
    ),
    (
        "interval_job_profit",
        "各ジョブが `(start, end, profit)` で与えられるリスト jobs に対し、互いに時間が重ならない（end <= next_start は許可）ジョブを選んで得られる最大利益を O(N log N) で返す関数 `max_job_profit(jobs: list[tuple[int, int, int]]) -> int` を実装してください。",
        "assert max_job_profit([])==0\nassert max_job_profit([(1,3,50),(2,4,10),(3,5,40),(3,6,70)])==120\nassert max_job_profit([(1,2,20),(2,5,20),(3,10,100),(4,6,70),(6,9,60)])==150",
    ),
    (
        "osa_distance",
        "文字列 a, b に対して、挿入・削除・置換および隣接2文字のスワップ（いずれもコスト1）を含む最適文字列整列距離（OSA / restricted Damerau-Levenshtein）を返す関数 `osa_distance(a: str, b: str) -> int` を実装してください。",
        "assert osa_distance('', '')==0\nassert osa_distance('ca', 'abc')==3\nassert osa_distance('ab', 'ba')==1\nassert osa_distance('kitten', 'sitting')==3\nassert osa_distance('abcdef', 'abcfed')==2",
    ),
    (
        "count_scc",
        "0..n-1 の有向グラフ edges (u, v) に対して、強連結成分（SCC）の個数を O(V+E) で返す関数 `count_scc(n: int, edges: list[tuple[int, int]]) -> int` を実装してください。",
        "assert count_scc(0, [])==0\nassert count_scc(5, [(0,1),(1,2),(2,0),(1,3),(3,4)])==3\nassert count_scc(4, [(0,1),(1,2),(2,3),(3,0)])==1\nassert count_scc(4, [(0,1),(2,3)])==4",
    ),
    (
        "largest_rect_hist",
        "非負整数リスト heights で表されるヒストグラム内の最大長方形面積を O(N) で返す関数 `largest_rectangle_area(heights: list[int]) -> int` を実装してください。",
        "assert largest_rectangle_area([])==0\nassert largest_rectangle_area([2,1,5,6,2,3])==10\nassert largest_rectangle_area([2,4])==4\nassert largest_rectangle_area([6,2,5,4,5,1,6])==12",
    ),
    (
        "count_inversions",
        "整数リスト nums の転倒数（i < j かつ nums[i] > nums[j] の組数）を O(N log N) で返す関数 `count_inversions(nums: list[int]) -> int` を実装してください。",
        "assert count_inversions([])==0\nassert count_inversions([2,4,1,3,5])==3\nassert count_inversions([5,4,3,2,1])==10\nassert count_inversions(list(range(200,0,-1)))==19900",
    ),
    (
        "fib_mod",
        "非負整数 n に対し F(n) mod (10**9+7) (F(0)=0,F(1)=1) を O(log n) で返す関数 `fib_mod(n: int) -> int` を実装してください。",
        "assert fib_mod(0)==0\nassert fib_mod(10)==55\nassert fib_mod(10**12)==730695249",
    ),
    (
        "lfu_cache",
        "容量 `capacity` の `LFUCache` クラスを O(1) 操作で実装してください（`get(key)->int`, `put(key, val)->None`、最小頻度同率時は最古利用を削除、`capacity==0` 対応）。",
        "c=LFUCache(2); c.put(1,1); c.put(2,2); assert c.get(1)==1; c.put(3,3); assert c.get(2)==-1; assert c.get(3)==3; c.put(4,4); assert c.get(1)==-1; assert c.get(3)==3; assert c.get(4)==4\nz=LFUCache(0); z.put(1,1); assert z.get(1)==-1",
    ),
    (
        "alien_order",
        "未知の言語の辞書順ソート済み単語リスト `words` から、矛盾がなければ辞書順最小の有効な文字順序文字列を返し、矛盾（例: 接頭辞違反や閉路）があれば空文字 `''` を返す関数 `alien_order(words: list[str]) -> str` を実装してください。",
        "assert alien_order(['wrt','wrf','er','ett','rftt'])=='wertf'\nassert alien_order(['z','x','z'])==''\nassert alien_order(['abc','ab'])==''\nassert alien_order(['z','z'])=='z'",
    ),
    (
        "trapping_rain_2d",
        "2D 標高マップ `height_map: list[list[int]]` に溜まる雨水の総量を返す関数 `trap_rain_water_2d(height_map: list[list[int]]) -> int` を実装してください。",
        "assert trap_rain_water_2d([[1,4,3,1,3,2],[3,2,1,3,2,4],[2,3,3,2,3,1]])==4\nassert trap_rain_water_2d([[3,3,3,3,3],[3,2,2,2,3],[3,2,1,2,3],[3,2,2,2,3],[3,3,3,3,3]])==10\nassert trap_rain_water_2d([])==0",
    ),
    (
        "max_flow_dinic",
        "頂点 0..n-1 と容量付き有向辺 `edges: list[tuple[int,int,int]]` (u, v, cap) が与えられたとき、始点 `s` から終点 `t` への最大流を返す関数 `max_flow(n: int, edges: list[tuple[int,int,int]], s: int, t: int) -> int` を実装してください（並列辺も合算）。",
        "assert max_flow(4, [(0,1,3),(0,2,2),(1,2,1),(1,3,2),(2,3,3)], 0, 3)==5\nassert max_flow(2, [(0,1,4),(0,1,5)], 0, 1)==9\nassert max_flow(3, [(0,1,5)], 0, 2)==0",
    ),
    (
        "wildcard_match",
        "文字列 `s` と `?`（任意1文字）および `*`（任意0文字以上）を含むパターン `p` が完全一致するか O(|s|*|p|) 以下で返す関数 `is_wildcard_match(s: str, p: str) -> bool` を実装してください。",
        "assert is_wildcard_match('aa', 'a') is False\nassert is_wildcard_match('aa', '*') is True\nassert is_wildcard_match('adceb', '*a*b') is True\nassert is_wildcard_match('acdcb', 'a*c?b') is False\nassert is_wildcard_match('a'*50+'b', '*a*a*a*a*c') is False",
    ),
    (
        "shortest_superseq",
        "2つの文字列 `a`, `b` の両方を部分列として含む最短文字列（Shortest Common Supersequence）の **長さ** を返す関数 `scs_length(a: str, b: str) -> int` を実装してください。",
        "assert scs_length('abac', 'cab')==5\nassert scs_length('geek', 'eke')==5\nassert scs_length('', 'abc')==3\nassert scs_length('abc', 'abc')==3",
    ),
    (
        "min_cost_connect",
        "2D 平面上の点リスト `points: list[tuple[int,int]]` をマンハッタン距離の辺ですべて連結する最小全域木（MST）の総コストを返す関数 `min_cost_connect_points(points: list[tuple[int,int]]) -> int` を実装してください。",
        "assert min_cost_connect_points([])==0\nassert min_cost_connect_points([(0,0),(2,2),(3,10),(5,2),(7,0)])==20\nassert min_cost_connect_points([(3,12),(-2,5),(-4,1)])==18",
    ),
    (
        "count_range_sum",
        "整数配列 `nums` と範囲 `[lower, upper]` に対し、連続部分配列の和が `lower <= sum <= upper` を満たす区間 `(i, j)` (i <= j) の個数を O(N log N) で返す関数 `count_range_sum(nums: list[int], lower: int, upper: int) -> int` を実装してください。",
        "assert count_range_sum([-2,5,-1], -2, 2)==3\nassert count_range_sum([0], 0, 0)==1\nassert count_range_sum([1,-1,1,-1], 0, 0)==4",
    ),
]


def build_frontier_heldout() -> list[dict]:
    rng_ev = random.Random(2026)
    items = ["非常口の暗証番号", "サーバー室の鍵番号", "冷凍庫の設定温度", "予備電源コード"]
    rows: list[dict] = [{"id": k, "task_type": "code", "prompt": q, "answer": t} for k, q, t in HELD_OUT_CODE]
    for i in range(4):
        a, b, c = rng_ev.randint(23, 97), rng_ev.randint(7, 19), rng_ev.randint(15, 89)
        rows.append(
            {
                "id": f"eval_math_{i}",
                "task_type": "exact",
                "prompt": f"1箱 {a} 個入りの部品箱が {b} 箱あり、検品で {c} 個取り出しました。残りは何個ですか？最後に `#### <数字>` で答えてください。",
                "answer": str(a * b - c),
            }
        )
        it = items[i % len(items)]
        v1, v2, v3 = rng_ev.randint(1000, 9999), rng_ev.randint(1000, 9999), rng_ev.randint(1000, 9999)
        while len({v1, v2, v3}) < 3:
            v2, v3 = rng_ev.randint(1000, 9999), rng_ev.randint(1000, 9999)
        lines = [
            f"[1] 4月1日: {it}は {v1} に設定。",
            f"[2] 4月9日: 点検番号 {rng_ev.randint(100,999)} を実施。",
            f"[3] 4月14日: 一時対応で {it}を {v2} へ変更。",
            f"[4] 4月22日: 本番更新により {it}を {v3} へ再設定。",
        ]
        rng_ev.shuffle(lines)
        rows.append(
            {
                "id": f"eval_photon_{i}",
                "task_type": "exact",
                "prompt": f"次の記録だけを読み、最新の「{it}」を答えてください。最後に `#### <数字>` のみ明記すること。\n\n" + "\n".join(lines),
                "answer": str(v3),
            }
        )
    return rows


def exec_test(code: str, test_code: str, timeout_s: float = 4.0) -> bool:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "sol.py"
        p.write_text(f"{code}\n\n{test_code}\n", encoding="utf-8")
        try:
            proc = subprocess.run([sys.executable, "-I", str(p)], cwd=td, capture_output=True, timeout=timeout_s)
            return proc.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def eval_backend(label: str, backend: LLMBackend, load_s: float, max_tokens: int = 2048, enable_thinking: bool = False) -> dict:
    rows = build_frontier_heldout()
    code_ok = 0
    exact_ok = 0
    tot_tok = 0
    failed: list[str] = []
    t0 = time.perf_counter()
    try:
        for idx, row in enumerate(rows, 1):
            sys_p = CODE_SYSTEM_PROMPT if row["task_type"] == "code" else EXACT_SYSTEM_PROMPT
            res = backend.generate(
                [{"role": "system", "content": sys_p}, {"role": "user", "content": row["prompt"]}],
                max_tokens=max_tokens,
                temperature=0.0,
                enable_thinking=enable_thinking,
            )
            tot_tok += res.tokens
            if row["task_type"] == "code":
                blks = PY_RE.findall(res.text)
                ok = exec_test(blks[-1], row["answer"]) if blks else False
                if ok:
                    code_ok += 1
                else:
                    failed.append(row["id"])
            else:
                ms = ANS_RE.findall(res.text)
                val = re.sub(r"^(?:#+\s*|[:：]\s*|<[^>]+>\s*)+", "", ms[-1].strip()).replace(",", "") if ms else ""
                ok = val == row["answer"].strip()
                if ok:
                    exact_ok += 1
                else:
                    failed.append(row["id"])
            print(f"  [{idx:02d}/{len(rows)}] {row['id']:22s} -> {'PASS' if ok else 'FAIL'} ({res.tokens} tok, {res.elapsed_s:.1f}s)", flush=True)
    finally:
        backend.close()
    dt = time.perf_counter() - t0
    tok_s = tot_tok / max(dt, 1e-6)
    out = {
        "label": label,
        "load_s": round(load_s, 2),
        "total": code_ok + exact_ok,
        "code": code_ok,
        "exact": exact_ok,
        "n": len(rows),
        "tokens": tot_tok,
        "elapsed_s": round(dt, 1),
        "tok_s": round(tok_s, 1),
        "failed": failed,
    }
    print(
        f"[{label}] {out['total']}/{out['n']} (code={code_ok}/16, exact={exact_ok}/8) | "
        f"{out['elapsed_s']}s | {out['tok_s']} tok/s | load={out['load_s']}s | failed={failed}",
        flush=True,
    )
    return out


def _query_vram_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return 0


def eval_gguf(
    label: str,
    model_gguf: Path,
    lora_gguf: Path | None,
    max_tokens: int = 2048,
    enable_thinking: bool = False,
    draft_gguf: Path | None = None,
    spec_type: str = "draft-dflash2",
    spec_draft_n_max: int = 16,
) -> dict:
    idle_mib = _query_vram_mib()
    t_load = time.perf_counter()
    backend = AetherGGUFBackend(
        model_gguf=model_gguf,
        lora_gguf=lora_gguf,
        context=8192,
        draft_gguf=draft_gguf,
        spec_type=spec_type,
        spec_draft_n_max=spec_draft_n_max,
    )
    load_s = time.perf_counter() - t_load
    loaded_mib = _query_vram_mib()
    res = eval_backend(label=label, backend=backend, load_s=load_s, max_tokens=max_tokens, enable_thinking=enable_thinking)
    res["file_gib"] = round(model_gguf.stat().st_size / (1024**3), 2)
    res["idle_vram_mib"] = idle_mib
    res["loaded_vram_mib"] = loaded_mib
    res["model_vram_mib"] = max(0, loaded_mib - idle_mib)
    print(
        f"  [VRAM] file={res['file_gib']} GiB | model_vram={res['model_vram_mib']} MiB "
        f"(idle={idle_mib} -> loaded={loaded_mib})",
        flush=True,
    )
    return res


def eval_blind_opus_on_failed(
    label: str,
    model_gguf: Path,
    lora_gguf: Path | None,
    single_shot_json: Path,
    n_candidates: int = 2,
    max_rounds: int = 3,
    max_tokens: int = 2048,
) -> dict:
    """単発ベンチで落とした難問だけを 100% ブラインド Frontier v4 (solve_opus, test_code=None) で再挑戦し総合スコアを実測."""
    from mini_llm.frontier.engine import FrontierEngine
    from mini_llm.frontier.sandbox import extract_python_blocks

    base_res = json.loads(single_shot_json.read_text(encoding="utf-8"))
    failed_ids = list(base_res.get("failed", []))
    rows_by_id = {r["id"]: r for r in build_frontier_heldout()}

    idle_mib = _query_vram_mib()
    t_load = time.perf_counter()
    backend = AetherGGUFBackend(model_gguf=model_gguf, lora_gguf=lora_gguf, context=8192)
    load_s = time.perf_counter() - t_load
    loaded_mib = _query_vram_mib()

    recovered = 0
    details: list[dict] = []
    t0 = time.perf_counter()
    try:
        engine = FrontierEngine(backend=backend, enable_thinking=False)
        for idx, pid in enumerate(failed_ids, 1):
            row = rows_by_id.get(pid)
            if not row or row["task_type"] != "code":
                continue
            t_p = time.perf_counter()
            res = engine.solve_opus(
                question=row["prompt"],
                test_code=None,  # 100% ブラインド（正解テストは一切見せない）
                n_candidates=n_candidates,
                max_rounds=max_rounds,
                max_tokens=max_tokens,
                base_seed=42,
            )
            blocks = extract_python_blocks(res.answer)
            passed = bool(blocks and exec_test(blocks[-1], row["answer"]))
            if passed:
                recovered += 1
            dt_p = round(time.perf_counter() - t_p, 1)
            details.append(
                {
                    "id": pid,
                    "blind_opus_pass": passed,
                    "self_verified": bool(res.verified),
                    "elapsed_s": dt_p,
                }
            )
            print(
                f"  [Blind Opus {idx}/{len(failed_ids)}] {pid:22s} -> {'PASS' if passed else 'FAIL'} "
                f"(self_verified={res.verified}, {dt_p}s)",
                flush=True,
            )
    finally:
        backend.close()

    base_total = int(base_res["total"])
    n_total = int(base_res["n"])
    new_total = base_total + recovered
    out = {
        "label": label,
        "single_shot_total": base_total,
        "recovered": recovered,
        "blind_opus_total": new_total,
        "n": n_total,
        "blind_opus_pct": round(100.0 * new_total / max(1, n_total), 1),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "load_s": round(load_s, 2),
        "file_gib": round(model_gguf.stat().st_size / (1024**3), 2),
        "model_vram_mib": max(0, loaded_mib - idle_mib),
        "details": details,
    }
    print(
        f"[{label}] Blind Frontier v4: {base_total}/{n_total} -> {new_total}/{n_total} "
        f"({out['blind_opus_pct']}%, +{recovered} recovered in {out['elapsed_s']}s | VRAM={out['model_vram_mib']} MiB)",
        flush=True,
    )
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="gguf", choices=["gguf", "photon"])
    parser.add_argument("--model-gguf", default="checkpoints/Aether-Qwen3.5-9B-v1/gguf/Qwen3.5-9B-Q4_K_M.gguf")
    parser.add_argument("--lora-gguf", default=None)
    parser.add_argument("--draft-gguf", default=None)
    parser.add_argument("--spec-type", default="draft-dflash2")
    parser.add_argument("--spec-draft-n-max", type=int, default=16)
    parser.add_argument("--label", default="Qwen3.5-9B")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--blind-opus-from", default=None, help="単発ベンチJSONの失敗問を100%ブラインドFrontier v4で再評価")
    parser.add_argument("--candidates", type=int, default=2)
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()
    if args.blind_opus_from:
        res = eval_blind_opus_on_failed(
            label=args.label,
            model_gguf=Path(args.model_gguf),
            lora_gguf=Path(args.lora_gguf) if args.lora_gguf else None,
            single_shot_json=Path(args.blind_opus_from),
            n_candidates=args.candidates,
            max_tokens=args.max_tokens,
        )
    elif args.backend == "photon":
        t_load = time.perf_counter()
        backend = PhotonBackend(context=16384, exact_tokens=4096, kv_type="q4_0", device="cuda")
        load_s = time.perf_counter() - t_load
        res = eval_backend(
            label=args.label,
            backend=backend,
            load_s=load_s,
            max_tokens=args.max_tokens,
            enable_thinking=args.thinking,
        )
    else:
        res = eval_gguf(
            label=args.label,
            model_gguf=Path(args.model_gguf),
            lora_gguf=Path(args.lora_gguf) if args.lora_gguf else None,
            max_tokens=args.max_tokens,
            enable_thinking=args.thinking,
            draft_gguf=Path(args.draft_gguf) if args.draft_gguf else None,
            spec_type=args.spec_type,
            spec_draft_n_max=args.spec_draft_n_max,
        )
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
