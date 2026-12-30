"""ローカル RTX 4070 (12GB・0.00 CU) で Gold-Solution SFT蒸留 + DAPO RLVR + TIES 統合を実行する進化パイプライン.

--target 9b: ① Aether-Qwen3.5-9B-v6（キャッシュ済み 9B を Gold SFT + DAPO 進化 → v6 単体 & v1×v6 TIES を 24 問非回帰ゲート比較）
--target 4b: ② Aether-Qwen3.5-4B-v1（Qwen3.5-4B を Gold SFT + DAPO 進化 → 3.28 GiB Q6_K + FP16 LoRA を 24 問比較）
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F

from mini_llm.surgery.bench_qwen35_gguf import eval_gguf
from mini_llm.surgery.lora_surgery import ties_merge_loras

PY_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

HELDOUT_BAN_WORDS = (
    "palindrome-partitioning",
    "distinct-subsequences",
    "maximum-profit-in-job-scheduling",
    "edit-distance",
    "largest-rectangle-in-histogram",
    "reverse-pairs",
    "fibonacci",
    "lfu-cache",
    "alien-dictionary",
    "trapping-rain-water-ii",
    "wildcard-matching",
    "shortest-common-supersequence",
    "min-cost-to-connect-all-points",
    "count-of-range-sum",
)

CODE_SYS = (
    "あなたは世界最高水準のアルゴリズム競技・ソフトウェアエンジニアAIです。"
    "前置きや長い解説は書かず、与えられた仕様・エッジケース・計算量を厳密に満たす完全な Python コードだけを "
    "```python ... ``` ブロック 1 つで出力してください。"
)

JA_TOOL_SFT_PAIRS = [
    (
        "あなたは誰ですか？どんなことができますか？",
        "私はローカル環境で動作する万能フロンティアAI「Aether」です。アルゴリズム設計・Python実行検算・ワークスペースのコード検索と編集・テスト実行・Web調査・長文検索に対応しています。",
    ),
    (
        "このリポジトリのテストを自動実行して結果を確認してください。",
        '<tool_call>{"name": "run_pytest", "arguments": {"target": ""}}</tool_call>',
    ),
    (
        "Python で O(N log N) の狭義最長増加部分列 (LIS) の長さを返す関数を書いてください。",
        "```python\nfrom bisect import bisect_left\n\ndef lis_length(nums: list[int]) -> int:\n    tails: list[int] = []\n    for x in nums:\n        i = bisect_left(tails, x)\n        if i == len(tails):\n            tails.append(x)\n        else:\n            tails[i] = x\n    return len(tails)\n```",
    ),
    (
        "非負重み有向グラフの単一始点最短路を Dijkstra 法で O((V+E) log V) で書いてください。",
        "```python\nimport heapq\n\ndef dijkstra(n: int, edges: list[tuple[int, int, int]], src: int) -> list[int]:\n    g: list[list[tuple[int, int]]] = [[] for _ in range(n)]\n    for u, v, w in edges:\n        g[u].append((v, w))\n    inf = 10**18\n    dist = [inf] * n\n    dist[src] = 0\n    pq = [(0, src)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist[u]:\n            continue\n        for v, w in g[u]:\n            nd = d + w\n            if nd < dist[v]:\n                dist[v] = nd\n                heapq.heappush(pq, (nd, v))\n    return dist\n```",
    ),
    (
        "1箱 48 個入りの部品が 13 箱あり、検品で 37 個取り出しました。残りは何個ですか？最後に `#### <数字>` で答えてください。",
        "48 × 13 = 624、624 - 37 = 587 です。\n#### 587",
    ),
    (
        "Union-Find（経路圧縮＋サイズ統合）を Python で簡潔に実装してください。",
        "```python\nclass UnionFind:\n    def __init__(self, n: int) -> None:\n        self.p = list(range(n))\n        self.sz = [1] * n\n\n    def find(self, x: int) -> int:\n        while self.p[x] != x:\n            self.p[x] = self.p[self.p[x]]\n            x = self.p[x]\n        return x\n\n    def union(self, a: int, b: int) -> bool:\n        ra, rb = self.find(a), self.find(b)\n        if ra == rb:\n            return False\n        if self.sz[ra] < self.sz[rb]:\n            ra, rb = rb, ra\n        self.p[rb] = ra\n        self.sz[ra] += self.sz[rb]\n        return True\n```",
    ),
]


def load_leetcode_gold_pool(cache_jsonl: Path) -> list[dict]:
    if cache_jsonl.is_file():
        rows = [json.loads(ln) for ln in cache_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(rows) >= 80 and any(r.get("completion") for r in rows):
            return rows

    raw_rows: list[dict] = []
    for offset in range(0, 900, 100):
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=newfacade/LeetCodeDataset&config=default&split=train&offset={offset}&length=100"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Aether-v6/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            batch = [r["row"] for r in data.get("rows", [])]
            if not batch:
                break
            raw_rows.extend(batch)
        except Exception as exc:
            print(f"[Data] warn offset={offset}: {exc}", flush=True)
            break

    pool: list[dict] = []
    for row in raw_rows:
        diff = str(row.get("difficulty", "")).strip()
        if diff not in {"Medium", "Hard"}:
            continue
        tid = str(row.get("task_id", "")).strip().lower()
        if not tid or any(b in tid for b in HELDOUT_BAN_WORDS):
            continue
        desc = str(row.get("problem_description", "")).strip()
        starter = str(row.get("starter_code", "")).strip()
        test_code = str(row.get("test", "")).strip()
        entry_point = str(row.get("entry_point", "")).strip()
        prefix_prompt = str(row.get("prompt", "")).strip()
        completion = str(row.get("completion", "")).strip()
        if not desc or not starter or not test_code or not entry_point or len(desc) > 2000:
            continue
        user_q = (
            f"以下の仕様とスターターコードに従い、全テストを通過する完全な Python 実装を ```python ... ``` ブロック 1 つで書いてください。\n\n"
            f"### Problem ({diff})\n{desc}\n\n"
            f"### Starter Code\n```python\n{starter}\n```"
        )
        pool.append(
            {
                "id": tid,
                "difficulty": diff,
                "user_q": user_q,
                "prefix_prompt": prefix_prompt,
                "test": test_code,
                "entry_point": entry_point,
                "completion": completion,
            }
        )
    random.Random(20261225).shuffle(pool)
    cache_jsonl.parent.mkdir(parents=True, exist_ok=True)
    cache_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in pool) + "\n", encoding="utf-8")
    print(f"[Data] Cached {len(pool)} Medium/Hard verified problems with gold completions -> {cache_jsonl}", flush=True)
    return pool


def score_leetcode(text: str, prefix_prompt: str, test_code: str, entry_point: str, timeout_s: float = 4.0) -> tuple[float, bool]:
    fmt = 0.0
    blks = PY_RE.findall(text)
    if blks:
        fmt += 0.2
    if text.strip() and "<think>" not in text:
        fmt += 0.1
    if not blks:
        return fmt, False
    code = blks[-1]
    assert_lines = [ln.strip() for ln in test_code.splitlines() if ln.strip().startswith("assert ")]
    if assert_lines:
        harness = (
            f"{prefix_prompt}\n\n{code}\n\n"
            f"candidate = {entry_point}\n"
            f"_passed = 0\n"
            f"_stmts = {assert_lines[:20]!r}\n"
            f"for _s in _stmts:\n"
            f"    try:\n"
            f"        exec(_s, globals())\n"
            f"        _passed += 1\n"
            f"    except Exception:\n"
            f"        pass\n"
            f"print(f'__PARTIAL__={{_passed}}/{{len(_stmts)}}')\n"
        )
    else:
        harness = f"{prefix_prompt}\n\n{code}\n\n{test_code}\n\ncheck({entry_point})\nprint('__PARTIAL__=1/1')\n"
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "sol.py"
        p.write_text(harness, encoding="utf-8")
        try:
            proc = subprocess.run([sys.executable, "-I", str(p)], cwd=td, capture_output=True, text=True, timeout=timeout_s)
            m = re.search(r"__PARTIAL__=(\d+)/(\d+)", proc.stdout or "")
            if m:
                pn, tn = int(m.group(1)), max(1, int(m.group(2)))
                if pn == tn:
                    return 2.0 + fmt, True
                return round(0.2 + 1.4 * (pn / tn), 4) + fmt, False
            return fmt, False
        except subprocess.TimeoutExpired:
            return fmt, False


def compute_mlp_bnorm(model) -> float:
    total = 0.0
    for name, p in model.named_parameters():
        if p.requires_grad and "lora_B" in name and "mlp" in name:
            total += float(p.detach().float().norm().cpu())
    return round(total, 4)


def convert_lora_to_gguf(base_cfg_dir: Path, lora_dir: Path, out_gguf: Path) -> None:
    env = {**os.environ, "PYTHONPATH": str(Path("tools/llama-cpp").resolve())}
    subprocess.run(
        [
            sys.executable,
            "tools/llama-cpp/convert_lora_to_gguf.py",
            "--base",
            str(base_cfg_dir),
            "--outtype",
            "f16",
            "--outfile",
            str(out_gguf),
            str(lora_dir),
        ],
        env=env,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Local RTX 4070 Gold-SFT + DAPO Evolution (9B-v6 / 4B-v1)")
    parser.add_argument("--target", choices=["9b", "4b"], required=True)
    parser.add_argument("--sft-steps", type=int, default=48)
    parser.add_argument("--rlvr-updates", type=int, default=12)
    parser.add_argument("--max-minutes", type=float, default=16.0)
    args = parser.parse_args()

    import bitsandbytes as bnb
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import load_file, save_file
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

    t0 = time.perf_counter()
    deadline_s = args.max_minutes * 60.0

    if args.target == "9b":
        model_id = "Qwen/Qwen3.5-9B"
        out_dir = Path("checkpoints/Aether-Qwen3.5-9B-v6")
        base_gguf = Path("checkpoints/Aether-Qwen3.5-9B-v1/gguf/Qwen3.5-9B-Q4_K_M.gguf")
        base_cfg_dir = Path("checkpoints/Aether-Qwen3.5-9B-v1/base_cfg")
        champion_score = 21
        sft_lr, dapo_lr = 5.5e-5, 1.4e-5
    else:
        model_id = "Qwen/Qwen3.5-4B"
        out_dir = Path("checkpoints/Aether-Qwen3.5-4B-v1")
        base_gguf = Path("checkpoints/Aether-Qwen3.5-4B-v1/gguf/Qwen3.5-4B-Q6_K.gguf")
        base_cfg_dir = out_dir / "base_cfg"
        champion_score = 18  # Base 4B Q6_K baseline
        sft_lr, dapo_lr = 8.0e-5, 1.8e-5

    out_dir.mkdir(parents=True, exist_ok=True)
    base_cfg_dir.mkdir(parents=True, exist_ok=True)
    pool = load_leetcode_gold_pool(Path("checkpoints/leetcode_gold_pool.jsonl"))

    print(f"=== [{args.target.upper()}] Loading {model_id} (4-bit NF4 BF16) on {torch.cuda.get_device_name(0)} ===", flush=True)
    cfg_hf = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    cfg_hf.save_pretrained(str(base_cfg_dir))
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    load_kw = dict(
        quantization_config=bnb_cfg,
        device_map={"": 0},
        dtype=torch.bfloat16,
        trust_remote_code=True,
        use_kernels=False,
    )
    try:
        model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kw)
    except TypeError:
        load_kw.pop("use_kernels", None)
        model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kw)
    if hasattr(model, "set_use_kernels"):
        model.set_use_kernels(False)

    for p in model.parameters():
        p.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    target_regex = (
        r".*language_model\.layers\.\d+\."
        r"(self_attn\.(q|k|v|o)_proj|linear_attn\.out_proj|mlp\.(gate|up|down)_proj)$"
    )
    lora_cfg = LoraConfig(r=32, lora_alpha=32, target_modules=target_regex, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora_cfg)
    trainable = [p for p in model.parameters() if p.requires_grad]
    t0 = time.perf_counter()  # ダウンロード完了後から学習時間予算をカウント

    def render_prompt(sys_p: str, user_p: str) -> str:
        msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}]
        try:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    # -------- Phase 1: Optional Gold-Solution SFT Warmup (sft_steps=0 で純粋 On-Policy DAPO のみ) --------
    sft_losses = []
    sft_dir = out_dir / "lora_sft"
    if args.sft_steps > 0:
        sft_items: list[tuple[str, str]] = []
        for q_ja, a_ja in JA_TOOL_SFT_PAIRS * 2:
            sft_items.append((render_prompt("あなたは正確で簡潔な万能ローカルAI「Aether」です。", q_ja), a_ja + tokenizer.eos_token))
        for row in pool:
            if row.get("completion") and len(row["completion"]) < 2200:
                ans = f"```python\n{row['completion'].strip()}\n```{tokenizer.eos_token}"
                sft_items.append((render_prompt(CODE_SYS, row["user_q"]), ans))
            if len(sft_items) >= args.sft_steps + 10:
                break
        random.Random(42).shuffle(sft_items)

        opt_sft = bnb.optim.AdamW8bit(trainable, lr=sft_lr, weight_decay=0.01)
        torch.nn.Module.train(model, True)
        for step_i, (p_str, a_str) in enumerate(sft_items[: args.sft_steps], 1):
            if (time.perf_counter() - t0) > deadline_s * 0.45:
                break
            p_ids = tokenizer(p_str, add_special_tokens=False).input_ids
            a_ids = tokenizer(a_str, add_special_tokens=False).input_ids[:512]
            full_ids = (p_ids + a_ids)[-1024:]
            ans_start = max(1, len(full_ids) - len(a_ids))
            inp = torch.tensor([full_ids], dtype=torch.long, device="cuda")
            labels = inp.clone()
            labels[:, :ans_start] = -100
            opt_sft.zero_grad(set_to_none=True)
            loss = model(input_ids=inp, labels=labels, use_cache=False).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt_sft.step()
            sft_losses.append(float(loss.detach().cpu()))
            if step_i == 1 or step_i % 12 == 0 or step_i == args.sft_steps:
                print(f"[SFT {step_i}/{args.sft_steps}] loss={sft_losses[-1]:.4f} | bnorm={compute_mlp_bnorm(model)} | {time.perf_counter()-t0:.0f}s", flush=True)

        model.save_pretrained(str(sft_dir))
        tokenizer.save_pretrained(str(sft_dir))
        del opt_sft
        gc.collect()

    # -------- Phase 2: DAPO RLVR (Dynamic Sampling + Asymmetric Clip) --------
    opt_rl = bnb.optim.AdamW8bit(trainable, lr=dapo_lr, weight_decay=0.01)
    kl_beta = 0.025
    clip_low, clip_high = 0.20, 0.28

    def seq_logprobs(full_ids: torch.Tensor, prompt_len: int, need_grad: bool) -> torch.Tensor:
        ctx = torch.enable_grad() if need_grad else torch.no_grad()
        with ctx:
            logits = model(input_ids=full_ids, use_cache=False).logits
            shift_logits = logits[:, prompt_len - 1 : -1, :].float()
            shift_labels = full_ids[:, prompt_len:]
            logp = F.log_softmax(shift_logits, dim=-1)
            return logp.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1).squeeze(0)

    updates = 0
    for item in pool[args.sft_steps :]:
        if updates >= args.rlvr_updates or (time.perf_counter() - t0) > deadline_s:
            break
        prompt_text = render_prompt(CODE_SYS, item["user_q"])
        enc = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to("cuda")
        p_len = enc.input_ids.shape[1]
        if p_len > 950:
            continue

        torch.nn.Module.train(model, False)
        with torch.no_grad():
            gens = model.generate(
                **enc,
                do_sample=True,
                temperature=0.75,
                top_p=0.95,
                max_new_tokens=640,
                num_return_sequences=3,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        rewards, full_seqs = [], []
        passes = 0
        for g in gens:
            comp_ids = g[p_len:]
            nz = (comp_ids == tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
            if nz.numel() > 0:
                comp_ids = comp_ids[: int(nz[0].item()) + 1]
            if comp_ids.numel() < 4:
                continue
            txt = tokenizer.decode(comp_ids, skip_special_tokens=True)
            rew, ok = score_leetcode(txt, item["prefix_prompt"], item["test"], item["entry_point"])
            rewards.append(rew)
            full_seqs.append(torch.cat([enc.input_ids[0], comp_ids]).unsqueeze(0))
            passes += int(ok)

        if len(rewards) < 2:
            continue
        r_t = torch.tensor(rewards, dtype=torch.float32)
        if float(r_t.std()) < 1e-4:
            continue

        advs = ((r_t - r_t.mean()) / (r_t.std() + 1e-6)).tolist()
        old_lps, ref_lps = [], []
        for seq in full_seqs:
            old_lps.append(seq_logprobs(seq, p_len, need_grad=False).detach())
            with model.disable_adapter():
                ref_lps.append(seq_logprobs(seq, p_len, need_grad=False).detach())

        torch.nn.Module.train(model, True)
        opt_rl.zero_grad(set_to_none=True)
        tot_loss = 0.0
        for seq, old_lp, ref_lp, adv in zip(full_seqs, old_lps, ref_lps, advs):
            cur_lp = seq_logprobs(seq, p_len, need_grad=True)
            ratio = torch.exp((cur_lp - old_lp).clamp(-4.0, 4.0))
            clipped = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high)
            surr = torch.minimum(ratio * adv, clipped * adv).mean()
            kl_est = (torch.exp((ref_lp - cur_lp).clamp(-4.0, 4.0)) - (ref_lp - cur_lp) - 1.0).clamp(min=0.0).mean()
            loss = (-surr + kl_beta * kl_est) / len(full_seqs)
            loss.backward()
            tot_loss += float(loss.detach().cpu())

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt_rl.step()
        updates += 1
        print(
            f"[DAPO upd {updates:02d}/{args.rlvr_updates}] {item['id'][:26]:26s} | "
            f"pass={passes}/{len(rewards)} | loss={tot_loss:.4f} | bnorm={compute_mlp_bnorm(model)} | {time.perf_counter()-t0:.0f}s",
            flush=True,
        )
        if updates == 10:
            m10 = out_dir / "lora_upd10"
            model.save_pretrained(str(m10))
            tokenizer.save_pretrained(str(m10))

    final_dir = out_dir / "lora_final"
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    final_bnorm = compute_mlp_bnorm(model)

    del model, opt_rl
    gc.collect()
    torch.cuda.empty_cache()

    # -------- Export FP16 LoRA GGUF + Non-Regression Gate on Held-out 24 --------
    candidates: list[tuple[str, Path]] = []
    if args.sft_steps > 0 and sft_dir.is_dir():
        candidates.append(("sft", sft_dir))
    if (out_dir / "lora_upd10").is_dir():
        candidates.append(("upd10", out_dir / "lora_upd10"))
    candidates.append(("final", final_dir))

    # 9B の場合は王者 v1 (80%) × v6 (20%) の TIES マージ候補も自動作成して検証！
    if args.target == "9b":
        v1_st = Path("checkpoints/Aether-Qwen3.5-9B-v1/lora_adapter/adapter_model.safetensors")
        if v1_st.is_file():
            ties_dir = out_dir / "lora_ties_v1_80_v6_20"
            ties_dir.mkdir(parents=True, exist_ok=True)
            for fn in ("adapter_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
                sp = final_dir / fn
                if sp.is_file():
                    (ties_dir / fn).write_bytes(sp.read_bytes())
            sd_v1 = load_file(str(v1_st), device="cpu")
            sd_v6 = load_file(str(final_dir / "adapter_model.safetensors"), device="cpu")
            merged = ties_merge_loras([(sd_v1, 0.80), (sd_v6, 0.20)], density=0.85)
            save_file(merged, str(ties_dir / "adapter_model.safetensors"))
            candidates.append(("ties_v1_80_v6_20", ties_dir))
            print("[TIES] Built v1(80%) x v6(20%) merged LoRA candidate!", flush=True)

    evals: list[dict] = []
    for cname, cdir in candidates:
        gguf_p = out_dir / f"Aether-{args.target}-{cname}-lora-f16.gguf"
        print(f"[Export] Converting {cname} -> {gguf_p.name} ...", flush=True)
        convert_lora_to_gguf(base_cfg_dir, cdir, gguf_p)
        ev = eval_gguf(f"Aether-{args.target}-{cname}", base_gguf, gguf_p, max_tokens=2048)
        ev["candidate"] = cname
        ev["gguf_path"] = str(gguf_p)
        evals.append(ev)

    best = max(evals, key=lambda r: (r["total"], r["tok_s"]))
    promoted = best["total"] > champion_score
    print(
        f"\n[NON-REGRESSION GATE] target={args.target} | Best={best['label']} ({best['total']}/24) "
        f"vs Baseline/Champion={champion_score}/24 -> {'PROMOTED!' if promoted else 'HELD'}",
        flush=True,
    )

    # 採用 LoRA を正規パスへ配置（4B はベース超えなら採用、9B は王者超えなら v6 正規パスへ配置）
    canonical = (
        out_dir / "Aether-Qwen3.5-9B-v6-lora-f16.gguf"
        if args.target == "9b"
        else out_dir / "Aether-Qwen3.5-4B-v1-lora-f16.gguf"
    )
    if promoted or best["total"] >= champion_score:
        Path(best["gguf_path"]).replace(canonical)
        best["gguf_path"] = str(canonical)
    for ev in evals:
        p = Path(ev["gguf_path"])
        if p.is_file() and p != canonical:
            p.unlink(missing_ok=True)

    report = {
        "target": args.target,
        "model_id": model_id,
        "sft_steps": len(sft_losses),
        "sft_loss_start": round(sft_losses[0], 4) if sft_losses else 0.0,
        "sft_loss_end": round(sft_losses[-1], 4) if sft_losses else 0.0,
        "rlvr_updates": updates,
        "final_mlp_bnorm": final_bnorm,
        "champion_score": champion_score,
        "best": best,
        "promoted": promoted,
        "evals": evals,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (out_dir / f"report_{args.target}_v6.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Saved] {out_dir / f'report_{args.target}_v6.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
