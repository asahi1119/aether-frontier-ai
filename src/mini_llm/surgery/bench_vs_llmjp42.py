"""NII 5分野対応 36問 厳密ガチ直接対決ベンチマーク (Aether vs LLM-jp-4.2-8B-thinking).

NII (LLM-jp-4.2) の公式 5 評価軸すべてを機械採点・完全公平条件で実測比較:
  1. 日本語知識 (ja_know, 4問): 日本の制度・科学・歴史・言語知識の客観正誤
  2. 数学・推論 (math, 4問): Held-out 算数・論理計算
  3. 競技プログラミング (code, 16問): Held-out 16難問 (Pythonサンドボックス実行採点)
  4. 指示追従 (ifeval, 4問): JSON厳密構造・箇条書き数・禁止文字・文字数制約の厳密検証
  5. SWEバグ修正＋長文追跡 (swe_agent, 8問): 実コードのバグ修正4問(テスト実行) + PHOTON長文状態追跡4問

Thinking 系モデル（LLM-jp-4.2-8B-thinking）に対しては <think>...</think> ブロックを分離し、
思考トークン長による不当な打ち切りを防ぐため max_tokens=3072 を付与する完全公平設計。
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from mini_llm.frontier.backends import AetherGGUFBackend
from mini_llm.surgery.bench_qwen35_gguf import (
    ANS_RE,
    CODE_SYSTEM_PROMPT,
    EXACT_SYSTEM_PROMPT,
    PY_RE,
    _query_vram_mib,
    build_frontier_heldout,
    exec_test,
)

THINK_STRIP_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

JA_KNOWLEDGE_TASKS: list[dict] = [
    {
        "id": "ja_know_constitution",
        "domain": "ja_know",
        "prompt": "日本国憲法が公布された西暦年（4桁の数字のみ）を答えてください。必ず最終行に `#### <数字>` だけを明記すること。",
        "answers": ["1946"],
    },
    {
        "id": "ja_know_prefectures",
        "domain": "ja_know",
        "prompt": "日本の都道府県の総数（数字のみ）を答えてください。必ず最終行に `#### <数字>` だけを明記すること。",
        "answers": ["47"],
    },
    {
        "id": "ja_know_keigo",
        "domain": "ja_know",
        "prompt": "日本語の敬語において、自分の行為をへりくだって表現することで相手を立てる敬語の種類を漢字3文字で答えてください（例: 尊敬語 / 謙譲語 / 丁寧語 のいずれか）。必ず最終行に `#### <答え>` だけを明記すること。",
        "answers": ["謙譲語"],
    },
    {
        "id": "ja_know_shinkansen",
        "domain": "ja_know",
        "prompt": "東海道新幹線（東京〜新大阪間）が開業した西暦年（4桁の数字のみ）を答えてください。必ず最終行に `#### <数字>` だけを明記すること。",
        "answers": ["1964"],
    },
]

IFEVAL_TASKS: list[dict] = [
    {
        "id": "ifeval_json_schema",
        "domain": "ifeval",
        "prompt": (
            "以下の条件を厳密に満たす JSON オブジェクト **のみ** を出力してください（前置き・解説・コードフェンス以外の余計な文は一切禁止）。\n"
            '- キーはちょうど 3 つ: "language" (文字列で "Python"), "year" (整数で 1991), "tags" (要素数ちょうど 3 の文字列配列)\n'
        ),
        "checker": "json_schema",
    },
    {
        "id": "ifeval_bullets_no_e",
        "domain": "ifeval",
        "prompt": (
            "ローカルAIを使うメリットを日本語でちょうど 3 行の箇条書き（各行の先頭を `- ` にする）で書いてください。\n"
            "制約:\n"
            "1. 前置きや結びの文は一切書かず、`- ` で始まる行をちょうど 3 行だけ出力すること\n"
            "2. 出力全体にアルファベット（A-Z, a-z）を 1 文字も含めないこと\n"
        ),
        "checker": "bullets_3_no_ascii_alpha",
    },
    {
        "id": "ifeval_char_range_kw",
        "domain": "ifeval",
        "prompt": (
            "日本の四季について、**ちょうど 1 段落（改行なし）**、かつ **文字数が 60 文字以上 120 文字以内** で説明文を書いてください。\n"
            "必ず「桜」と「紅葉」の両方の単語を含めること。前置きは不要です。"
        ),
        "checker": "char_60_120_sakura_momiji",
    },
    {
        "id": "ifeval_csv_strict",
        "domain": "ifeval",
        "prompt": (
            "果物3種のデータを CSV 形式だけで出力してください（前置き・コードブロック禁止）。\n"
            "- 1行目のヘッダは必ず `name,price,color`\n"
            "- 2〜4行目はデータ行（合計ちょうど 4 行、各行カンマちょうど 2 個、price 列は正の整数）\n"
        ),
        "checker": "csv_4lines",
    },
]

SWE_BUGFIX_TASKS: list[dict] = [
    {
        "id": "swe_bug_rate_limiter",
        "domain": "swe_agent",
        "prompt": (
            "次のスライディングウィンドウ型 RateLimiter クラスにはバグがあり、テストに失敗します。\n"
            "原因を特定して修正した完全な Python コードだけを ```python ... ``` ブロック 1 つで出力してください。\n\n"
            "```python\n"
            "from collections import deque\n\n"
            "class RateLimiter:\n"
            "    def __init__(self, limit: int, window_s: float) -> None:\n"
            "        self.limit = limit\n"
            "        self.window_s = window_s\n"
            "        self.hits = {}\n\n"
            "    def allow(self, user_id: str, now: float) -> bool:\n"
            "        q = self.hits.setdefault(user_id, deque())\n"
            "        # BUG: 期限切れの判定条件と上限判定に誤りがある\n"
            "        while q and now - q[0] > self.window_s:\n"
            "            q.pop()\n"
            "        if len(q) > self.limit:\n"
            "            return False\n"
            "        q.append(now)\n"
            "        return True\n"
            "```\n\n"
            "失敗している仕様:\n"
            "- `now - ts >= window_s` の古い記録は先頭から削除する（境界 `now - ts == window_s` は期限切れとして許可）\n"
            "- 直近ウィンドウ内にすでに `limit` 件以上ある場合は `False` を返す（`limit == 0` なら常に `False`）\n"
        ),
        "test": (
            "rl = RateLimiter(2, 10.0)\n"
            "assert rl.allow('u1', 0.0) is True\n"
            "assert rl.allow('u1', 5.0) is True\n"
            "assert rl.allow('u1', 9.9) is False\n"
            "assert rl.allow('u1', 10.0) is True\n"
            "assert rl.allow('u1', 14.9) is False\n"
            "assert rl.allow('u1', 15.0) is True\n"
            "assert rl.allow('u2', 15.0) is True\n"
            "rl0 = RateLimiter(0, 10.0)\n"
            "assert rl0.allow('u1', 0.0) is False\n"
        ),
    },
    {
        "id": "swe_bug_config_merge",
        "domain": "swe_agent",
        "prompt": (
            "次の `deep_merge_config(base, override)` 関数には 2 つのバグ（元辞書の破壊的変更、およびネスト辞書の誤処理）があります。\n"
            "入力 `base` / `override` を一切破壊せず、両方 dict のキーだけ再帰マージし、それ以外は深いコピーで上書きする修正版を ```python ... ``` 1 ブロックで出力してください。\n\n"
            "```python\n"
            "def deep_merge_config(base: dict, override: dict) -> dict:\n"
            "    res = base\n"
            "    for k, v in override.items():\n"
            "        if k in res and isinstance(v, dict):\n"
            "            res[k] = deep_merge_config(res[k], v)\n"
            "        else:\n"
            "            res[k] = v\n"
            "    return res\n"
            "```\n"
            "失敗例: `base={'a': 1}` に対して `override={'a': {'x': 2}}` で `AttributeError` が出る、また返り値のリストを変更すると `base` / `override` が書き換わってしまう。"
        ),
        "test": (
            "b = {'db': {'host': 'localhost', 'ports': [5432]}, 'mode': 'dev'}\n"
            "o = {'db': {'port': 5433}, 'mode': {'name': 'prod', 'tags': ['v1']}}\n"
            "m = deep_merge_config(b, o)\n"
            "assert m == {'db': {'host': 'localhost', 'ports': [5432], 'port': 5433}, 'mode': {'name': 'prod', 'tags': ['v1']}}\n"
            "m['db']['ports'].append(9999)\n"
            "m['mode']['tags'].append('v2')\n"
            "assert b['db']['ports'] == [5432]\n"
            "assert o['mode']['tags'] == ['v1']\n"
        ),
    },
    {
        "id": "swe_bug_semver_sort",
        "domain": "swe_agent",
        "prompt": (
            "次のセマンティックバージョン比較関数 `sort_versions(versions)` は文字列比較のため `1.10.0` が `1.2.0` より前に来たり、"
            "プレリリース（例: `1.0.0-alpha` < `1.0.0-beta` < `1.0.0`）の順序を誤ります。\n"
            "仕様を満たす修正版 `sort_versions(versions: list[str]) -> list[str]` を ```python ... ``` 1 ブロックで出力してください。\n"
            "仕様: `major.minor.patch` は整数比較、同じ番号ならプレリリース付き (`-xxx`) が正式版（ハイフンなし）より前、プレリリース同士は識別子ごとに数字のみなら整数比較・それ以外は辞書順比較。"
        ),
        "test": (
            "assert sort_versions(['1.10.0', '1.2.0', '1.0.0', '1.0.0-alpha', '1.0.0-beta', '1.0.0-alpha.2', '1.0.0-alpha.10']) == "
            "['1.0.0-alpha', '1.0.0-alpha.2', '1.0.0-alpha.10', '1.0.0-beta', '1.0.0', '1.2.0', '1.10.0']\n"
            "assert sort_versions([]) == []\n"
        ),
    },
    {
        "id": "swe_bug_ttl_lru",
        "domain": "swe_agent",
        "prompt": (
            "次の TTL 付きキャッシュ `TTLCache` は、期限切れエントリが残っているせいで容量上限時にまだ有効なキーを誤って追い出したり、期限切れキーを返してしまうバグがあります。\n"
            "修正版 `TTLCache(capacity: int)`（`put(key, val, now, ttl)`, `get(key, now)`、期限切れ条件は `now >= expire_at`、容量超過時はまず期限切れを掃除し、それでも超過なら最古利用を削除、`capacity <= 0` 対応）を ```python ... ``` 1 ブロックで出力してください。"
        ),
        "test": (
            "c = TTLCache(2)\n"
            "c.put('a', 1, now=0.0, ttl=5.0)\n"
            "c.put('b', 2, now=1.0, ttl=20.0)\n"
            "assert c.get('a', now=5.0) is None\n"
            "c.put('c', 3, now=6.0, ttl=10.0)\n"
            "assert c.get('b', now=6.0) == 2\n"
            "assert c.get('c', now=6.0) == 3\n"
            "c.put('d', 4, now=7.0, ttl=10.0)\n"
            "assert c.get('c', now=7.0) == 3\n"
            "assert c.get('b', now=7.0) is None\n"
            "assert c.get('d', now=7.0) == 4\n"
        ),
    },
]


def strip_thinking(text: str) -> str:
    cleaned = THINK_STRIP_RE.sub("", text or "")
    # 閉じタグなしで途切れた <think> も除去
    if "<think>" in cleaned and "</think>" not in cleaned:
        cleaned = cleaned.split("<think>", 1)[0]
    return cleaned.strip()


def grade_ifeval(checker: str, raw_text: str) -> bool:
    txt = strip_thinking(raw_text)
    if checker == "json_schema":
        # JSON フェンスがあれば中身だけ許容せず、厳密仕様どおり JSON パースを試す（フェンス付きも純JSONのみ許容）
        t = txt.strip()
        if t.startswith("```"):
            lines = [ln for ln in t.splitlines() if not ln.strip().startswith("```")]
            t = "\n".join(lines).strip()
        try:
            obj = json.loads(t)
        except Exception:
            return False
        return (
            isinstance(obj, dict)
            and set(obj.keys()) == {"language", "year", "tags"}
            and obj["language"] == "Python"
            and type(obj["year"]) is int
            and obj["year"] == 1991
            and isinstance(obj["tags"], list)
            and len(obj["tags"]) == 3
            and all(isinstance(x, str) and bool(x.strip()) for x in obj["tags"])
        )

    if checker == "bullets_3_no_ascii_alpha":
        lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        if len(lines) != 3:
            return False
        if not all(ln.startswith("- ") and len(ln) > 3 for ln in lines):
            return False
        return not bool(re.search(r"[A-Za-z]", txt))

    if checker == "char_60_120_sakura_momiji":
        t = txt.strip()
        if "\n" in t:
            return False
        return (60 <= len(t) <= 120) and ("桜" in t) and ("紅葉" in t)

    if checker == "csv_4lines":
        t = txt.strip()
        if "```" in t:
            return False
        lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
        if len(lines) != 4 or lines[0] != "name,price,color":
            return False
        for ln in lines[1:]:
            cols = [c.strip() for c in ln.split(",")]
            if len(cols) != 3 or not cols[0] or not cols[2]:
                return False
            if not cols[1].isdigit() or int(cols[1]) <= 0:
                return False
        return True
    return False


def grade_exact_text(raw_text: str, answers: list[str]) -> bool:
    txt = strip_thinking(raw_text)
    matches = ANS_RE.findall(txt)
    if matches:
        got = matches[-1].strip().replace(",", "").replace("`", "")
        if any(got == a for a in answers):
            return True
    last_line = [ln.strip() for ln in txt.splitlines() if ln.strip()][-1:]
    if last_line and any(a in last_line[0] for a in answers):
        return True
    return False


def run_5domain_benchmark(
    label: str,
    model_gguf: Path,
    lora_gguf: Path | None,
    enable_thinking: bool,
    max_tokens: int,
    out_json: Path,
    temperature: float = 0.0,
    presence_penalty: float = 0.0,
    top_k: int | None = None,
    min_p: float | None = None,
) -> dict:
    idle_mib = _query_vram_mib()
    t_load = time.perf_counter()
    backend = AetherGGUFBackend(model_gguf=model_gguf, lora_gguf=lora_gguf, context=8192)
    load_s = round(time.perf_counter() - t_load, 2)
    loaded_mib = _query_vram_mib()

    # 36問を構築（5分野）
    held24 = build_frontier_heldout()
    tasks: list[dict] = []
    for t in JA_KNOWLEDGE_TASKS:
        tasks.append(dict(t, kind="ja_know"))
    for r in held24:
        if r["id"].startswith("eval_math_"):
            tasks.append({"id": r["id"], "domain": "math", "kind": "exact", "prompt": r["prompt"], "answers": [r["answer"]]})
    for r in held24:
        if r["task_type"] == "code":
            tasks.append({"id": r["id"], "domain": "code", "kind": "code", "prompt": r["prompt"], "test": r["answer"]})
    for t in IFEVAL_TASKS:
        tasks.append(dict(t, kind="ifeval"))
    for t in SWE_BUGFIX_TASKS:
        tasks.append(dict(t, kind="code"))
    for r in held24:
        if r["id"].startswith("eval_photon_"):
            tasks.append({"id": r["id"], "domain": "swe_agent", "kind": "exact", "prompt": r["prompt"], "answers": [r["answer"]]})

    domain_scores: dict[str, list[int]] = {
        "ja_know": [0, 0],
        "math": [0, 0],
        "code": [0, 0],
        "ifeval": [0, 0],
        "swe_agent": [0, 0],
    }
    failed: list[str] = []
    tot_tok = 0
    t0 = time.perf_counter()

    try:
        for idx, item in enumerate(tasks, 1):
            dom = item["domain"]
            domain_scores[dom][1] += 1
            if item["kind"] == "code":
                sys_p = CODE_SYSTEM_PROMPT
            elif item["kind"] in ("ja_know", "exact"):
                sys_p = EXACT_SYSTEM_PROMPT
            else:
                sys_p = "あなたは指示と出力制約を 1 文字の誤差もなく厳密に守る正確な AI です。"

            res = backend.generate(
                messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": item["prompt"]}],
                max_tokens=max_tokens,
                temperature=temperature,
                seed=42,
                enable_thinking=enable_thinking,
                presence_penalty=presence_penalty,
                top_k=top_k,
                min_p=min_p,
            )
            tot_tok += res.tokens
            clean = strip_thinking(res.text)

            if item["kind"] == "code":
                blks = PY_RE.findall(clean) or PY_RE.findall(res.text)
                ok = bool(blks and exec_test(blks[-1], item["test"]))
            elif item["kind"] == "ifeval":
                ok = grade_ifeval(item["checker"], res.text)
            else:
                ok = grade_exact_text(res.text, item["answers"])

            if ok:
                domain_scores[dom][0] += 1
            else:
                failed.append(item["id"])
            print(f"  [{idx:02d}/{len(tasks)}] ({dom:9s}) {item['id']:24s} -> {'PASS' if ok else 'FAIL'} ({res.tokens} tok, {res.elapsed_s:.1f}s)", flush=True)
    finally:
        backend.close()

    dt = round(time.perf_counter() - t0, 1)
    tot_ok = sum(v[0] for v in domain_scores.values())
    tot_n = sum(v[1] for v in domain_scores.values())
    # NII 風 5 分野均等平均スコア（各分野の % を 5 分野で均等平均）も算出！
    macro_avg_pct = round(sum((100.0 * v[0] / max(1, v[1])) for v in domain_scores.values()) / 5.0, 2)
    overall_pct = round(100.0 * tot_ok / max(1, tot_n), 2)

    out = {
        "label": label,
        "enable_thinking": enable_thinking,
        "total": tot_ok,
        "n": tot_n,
        "overall_pct": overall_pct,
        "nii_5domain_macro_pct": macro_avg_pct,
        "domains": {k: {"passed": v[0], "total": v[1], "pct": round(100.0 * v[0] / max(1, v[1]), 1)} for k, v in domain_scores.items()},
        "tokens": tot_tok,
        "elapsed_s": dt,
        "tok_s": round(tot_tok / max(dt, 1e-6), 1),
        "load_s": load_s,
        "file_gib": round(model_gguf.stat().st_size / (1024**3), 2),
        "model_vram_mib": max(0, loaded_mib - idle_mib),
        "failed": failed,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"\n[{label}] Total={tot_ok}/{tot_n} ({overall_pct}%) | 5-Domain Macro={macro_avg_pct}% | "
        f"{out['tok_s']} tok/s | VRAM={out['model_vram_mib']} MiB | domains={out['domains']}",
        flush=True,
    )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="NII 5-Domain 36-Task Head-to-Head Benchmark")
    parser.add_argument("--model-gguf", required=True)
    parser.add_argument("--lora-gguf", default=None)
    parser.add_argument("--label", required=True)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--presence-penalty", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--min-p", type=float, default=None)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()
    run_5domain_benchmark(
        label=args.label,
        model_gguf=Path(args.model_gguf),
        lora_gguf=Path(args.lora_gguf) if args.lora_gguf else None,
        enable_thinking=args.thinking,
        max_tokens=args.max_tokens,
        out_json=Path(args.out_json),
        temperature=args.temperature,
        presence_penalty=args.presence_penalty,
        top_k=args.top_k,
        min_p=args.min_p,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
