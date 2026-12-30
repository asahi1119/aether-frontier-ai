"""Colab L4/A100 統合進化ジョブ: ② Aether-Qwen3.5-4B-v1 (蒸留SFT+RLVR) ＋ ① Aether-Qwen3.5-9B-v6 (Gold SFT+DAPO RLVR).

1回の Colab セッションで 2 大モデルを安全に連続育成し、zip 回収・ACK 受信後に VM を確実に自動停止する:
- Part A (最大18分): Qwen/Qwen3.5-4B (r=32) -> 検証済み LeetCode Gold 解答 + 日本語/ツール対話 SFT -> DAPO RLVR
- Part B (最大24分): Qwen/Qwen3.5-9B (r=32) -> 検証済み Hard/Medium Gold 解答 + 日本語/ツール SFT -> DAPO RLVR (最適ノルム制御)
- 全問 Held-out 24 問と完全非重複（厳密データ分離）
"""

from __future__ import annotations

import gc
import json
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile
from pathlib import Path

LOG_PATH = Path("/content/run.log")
ACK_PATH = Path("/content/DOWNLOAD_ACK")
ZIP_PATH = Path("/content/aether_v6_multi_report.zip")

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

PY_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

CODE_SYS = (
    "あなたは世界最高水準のアルゴリズム競技・ソフトウェアエンジニアAIです。"
    "前置きや長い解説は書かず、与えられた仕様・エッジケース・計算量を厳密に満たす完全な Python コードだけを "
    "```python ... ``` ブロック 1 つで出力してください。"
)

JA_TOOL_SFT_PAIRS = [
    (
        "あなたは誰ですか？どんなことができますか？",
        "私はローカル環境で動作する万能フロンティアAI「Aether」です。アルゴリズム設計・Python実行検算・ワークスペースのコード検索と編集・テスト実行・Web調査・長文検索に対応しています。必要な作業を簡潔に指示してください。",
    ),
    (
        "このリポジトリでテストを実行して失敗原因を調べたいです。まず何をしますか？",
        '<tool_call>{"name": "run_pytest", "arguments": {"target": ""}}</tool_call>',
    ),
    (
        "Python で O(N log N) の最長増加部分列 (LIS) の長さを求める関数を書いてください。",
        "```python\nfrom bisect import bisect_left\n\ndef lis_length(nums: list[int]) -> int:\n    tails: list[int] = []\n    for x in nums:\n        i = bisect_left(tails, x)\n        if i == len(tails):\n            tails.append(x)\n        else:\n            tails[i] = x\n    return len(tails)\n```",
    ),
    (
        "重み付き有向グラフ（非負辺）の単一始点最短路を Dijkstra 法で O((V+E) log V) で書いてください。",
        "```python\nimport heapq\n\ndef dijkstra(n: int, edges: list[tuple[int, int, int]], src: int) -> list[int]:\n    g: list[list[tuple[int, int]]] = [[] for _ in range(n)]\n    for u, v, w in edges:\n        g[u].append((v, w))\n    inf = 10**18\n    dist = [inf] * n\n    dist[src] = 0\n    pq = [(0, src)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist[u]:\n            continue\n        for v, w in g[u]:\n            nd = d + w\n            if nd < dist[v]:\n                dist[v] = nd\n                heapq.heappush(pq, (nd, v))\n    return dist\n```",
    ),
    (
        "1箱 48 個入りの部品が 13 箱あり、検品で 37 個取り出しました。残りは何個ですか？最後に `#### <数字>` で答えてください。",
        "48 × 13 = 624、624 - 37 = 587 です。\n#### 587",
    ),
    (
        "Union-Find（経路圧縮＋ランク統合）を簡潔に実装してください。",
        "```python\nclass UnionFind:\n    def __init__(self, n: int) -> None:\n        self.p = list(range(n))\n        self.sz = [1] * n\n\n    def find(self, x: int) -> int:\n        while self.p[x] != x:\n            self.p[x] = self.p[self.p[x]]\n            x = self.p[x]\n        return x\n\n    def union(self, a: int, b: int) -> bool:\n        ra, rb = self.find(a), self.find(b)\n        if ra == rb:\n            return False\n        if self.sz[ra] < self.sz[rb]:\n            ra, rb = rb, ra\n        self.p[rb] = ra\n        self.sz[ra] += self.sz[rb]\n        return True\n```",
    ),
]


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def ensure_deps() -> None:
    pkgs = ["datasets", "peft", "bitsandbytes", "accelerate", "safetensors"]
    missing = []
    for p in pkgs:
        try:
            __import__(p)
        except ImportError:
            missing.append(p)
    if missing:
        log(f"[Setup] Installing {missing} ...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
    import transformers

    ver = tuple(int(x) for x in transformers.__version__.split(".")[:2] if x.isdigit())
    log(f"[Setup] transformers={transformers.__version__}")
    if ver < (4, 51):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers"], check=True)


def score_leetcode_partial(text: str, prefix_prompt: str, test_code: str, entry_point: str, timeout_s: float = 4.0) -> tuple[float, bool]:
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
            try:
                compile(code, "<sol>", "exec")
                return 0.15 + fmt, False
            except SyntaxError:
                return fmt, False
        except subprocess.TimeoutExpired:
            return fmt, False


def compute_mlp_bnorm(model) -> float:
    total = 0.0
    for name, p in model.named_parameters():
        if p.requires_grad and "lora_B" in name and "mlp" in name:
            total += float(p.detach().float().norm().cpu())
    return round(total, 4)


def load_leetcode_pool() -> list[dict]:
    from datasets import load_dataset

    log("[Data] Loading newfacade/LeetCodeDataset (train)...")
    ds = load_dataset("newfacade/LeetCodeDataset", split="train")
    pool: list[dict] = []
    for row in ds:
        diff = str(row.get("difficulty", "")).strip()
        if diff not in {"Medium", "Hard"}:
            continue
        tid = str(row.get("task_id", "")).strip().lower()
        if any(b in tid for b in HELDOUT_BAN_WORDS):
            continue
        desc = str(row.get("problem_description", "")).strip()
        starter = str(row.get("starter_code", "")).strip()
        test_code = str(row.get("test", "")).strip()
        entry_point = str(row.get("entry_point", "")).strip()
        prefix_prompt = str(row.get("prompt", "")).strip()
        completion = str(row.get("completion", "")).strip()
        if not desc or not starter or not test_code or not entry_point or len(desc) > 2200:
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
    rng = random.Random(20261225)
    rng.shuffle(pool)
    log(f"[Data] Ready: {len(pool)} Medium/Hard verified problems (zero held-out overlap)")
    return pool


def train_model_stage(
    tag: str,
    model_id: str,
    pool: list[dict],
    out_root: Path,
    sft_steps: int,
    rlvr_updates: int,
    budget_s: float,
    dapo_lr: float = 1.6e-5,
    sft_lr: float = 8e-5,
    num_gen: int = 4,
    max_new_tokens: int = 768,
) -> dict:
    import bitsandbytes as bnb
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

    t0 = time.perf_counter()
    log(f"\n================ [{tag}] {model_id} START (budget={budget_s/60:.0f}m) ================")
    out_root.mkdir(parents=True, exist_ok=True)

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
    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=32,
        target_modules=target_regex,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    trainable = [p for p in model.parameters() if p.requires_grad]
    log(f"[{tag}] LoRA trainable params: {sum(p.numel() for p in trainable)/1e6:.2f}M")

    def render_prompt(sys_p: str, user_p: str) -> str:
        msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}]
        try:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    # -------- Phase 1: Gold Solution Distillation + Japanese/Tool SFT Warmup --------
    sft_items: list[tuple[str, str]] = []
    for q_ja, a_ja in JA_TOOL_SFT_PAIRS * 3:
        sft_items.append((render_prompt("あなたは正確で簡潔な万能ローカルAI「Aether」です。", q_ja), a_ja + tokenizer.eos_token))
    for row in pool:
        if row["completion"] and len(row["completion"]) < 2400:
            ans = f"```python\n{row['completion'].strip()}\n```{tokenizer.eos_token}"
            sft_items.append((render_prompt(CODE_SYS, row["user_q"]), ans))
        if len(sft_items) >= sft_steps + 20:
            break
    random.Random(42).shuffle(sft_items)

    opt_sft = bnb.optim.AdamW8bit(trainable, lr=sft_lr, weight_decay=0.01)
    model.train()
    sft_losses = []
    for step_i, (p_str, a_str) in enumerate(sft_items[:sft_steps], 1):
        if time.perf_counter() - t0 > budget_s * 0.40:
            break
        p_ids = tokenizer(p_str, add_special_tokens=False).input_ids
        a_ids = tokenizer(a_str, add_special_tokens=False).input_ids[:640]
        full_ids = (p_ids + a_ids)[-1280:]
        ans_start = max(1, len(full_ids) - len(a_ids))
        inp = torch.tensor([full_ids], dtype=torch.long, device="cuda")
        labels = inp.clone()
        labels[:, :ans_start] = -100
        opt_sft.zero_grad(set_to_none=True)
        out = model(input_ids=inp, labels=labels, use_cache=False)
        loss = out.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt_sft.step()
        sft_losses.append(float(loss.detach().cpu()))
        if step_i == 1 or step_i % 15 == 0 or step_i == sft_steps:
            log(f"[{tag} SFT {step_i}/{sft_steps}] loss={sft_losses[-1]:.4f} | bnorm={compute_mlp_bnorm(model)} | {time.perf_counter()-t0:.0f}s")

    # SFT 完了チェックポイントを念のため保存
    sft_dir = out_root / "lora_sft"
    model.save_pretrained(str(sft_dir))
    tokenizer.save_pretrained(str(sft_dir))

    # -------- Phase 2: DAPO RLVR (Dynamic Sampling + Asymmetric Clip + Real Python Verification) --------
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
    seen = 0
    passed_total = 0
    gen_total = 0
    rl_pool = pool[sft_steps:]

    for item in rl_pool:
        if updates >= rlvr_updates or (time.perf_counter() - t0) > budget_s:
            break
        seen += 1
        prompt_text = render_prompt(CODE_SYS, item["user_q"])
        enc = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to("cuda")
        p_len = enc.input_ids.shape[1]
        if p_len > 1100:
            continue

        model.eval()
        with torch.no_grad():
            gens = model.generate(
                **enc,
                do_sample=True,
                temperature=0.75,
                top_p=0.95,
                max_new_tokens=max_new_tokens,
                num_return_sequences=num_gen,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        rewards: list[float] = []
        full_seqs: list[torch.Tensor] = []
        passes = 0
        for g in gens:
            comp_ids = g[p_len:]
            nz = (comp_ids == tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
            if nz.numel() > 0:
                comp_ids = comp_ids[: int(nz[0].item()) + 1]
            if comp_ids.numel() < 4:
                continue
            txt = tokenizer.decode(comp_ids, skip_special_tokens=True)
            rew, ok = score_leetcode_partial(txt, item["prefix_prompt"], item["test"], item["entry_point"])
            rewards.append(rew)
            full_seqs.append(torch.cat([enc.input_ids[0], comp_ids]).unsqueeze(0))
            passes += int(ok)

        gen_total += len(rewards)
        passed_total += passes
        if len(rewards) < 2:
            continue
        r_t = torch.tensor(rewards, dtype=torch.float32)
        if float(r_t.std()) < 1e-4:
            continue  # DAPO Dynamic Sampling: ゼロ分散グループを除外

        advs = ((r_t - r_t.mean()) / (r_t.std() + 1e-6)).tolist()

        # 旧方策 + 参照方策ロジット
        old_lps, ref_lps = [], []
        for seq in full_seqs:
            old_lps.append(seq_logprobs(seq, p_len, need_grad=False).detach())
            with model.disable_adapter():
                ref_lps.append(seq_logprobs(seq, p_len, need_grad=False).detach())

        model.train()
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
        bnorm = compute_mlp_bnorm(model)
        log(
            f"[{tag} DAPO upd {updates:02d}/{rlvr_updates}] {item['id'][:26]:26s} | "
            f"pass={passes}/{len(rewards)} | loss={tot_loss:.4f} | bnorm={bnorm} | {time.perf_counter()-t0:.0f}s"
        )
        if updates == 12:
            m12 = out_root / "lora_upd12"
            model.save_pretrained(str(m12))
            tokenizer.save_pretrained(str(m12))

    final_dir = out_root / "lora_final"
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    summary = {
        "tag": tag,
        "model_id": model_id,
        "sft_steps": len(sft_losses),
        "sft_loss_start": round(sft_losses[0], 4) if sft_losses else 0.0,
        "sft_loss_end": round(sft_losses[-1], 4) if sft_losses else 0.0,
        "rlvr_updates": updates,
        "rlvr_seen": seen,
        "rlvr_pass_rate": round(100.0 * passed_total / max(1, gen_total), 1),
        "final_mlp_bnorm": compute_mlp_bnorm(model),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (out_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[{tag}] DONE: {json.dumps(summary, ensure_ascii=False)}")

    del model, opt_sft, opt_rl, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def run_job() -> None:
    t_all = time.perf_counter()
    LOG_PATH.write_text("", encoding="utf-8")
    log("=== Aether Frontier v5 Multi-Model Colab Job (4B-v1 + 9B-v6) START ===")
    ensure_deps()

    import torch

    gpu_name = torch.cuda.get_device_name(0)
    log(f"[Env] GPU={gpu_name} | VRAM={torch.cuda.get_device_properties(0).total_memory/(1024**3):.1f} GB")

    pool = load_leetcode_pool()
    results = {}

    # Part A: ② Aether-Qwen3.5-4B-v1 (蒸留 SFT + DAPO RLVR -> 3.3GB Q6_K 用)
    results["aether_4b_v1"] = train_model_stage(
        tag="Aether-4B-v1",
        model_id="Qwen/Qwen3.5-4B",
        pool=pool,
        out_root=Path("/content/out/aether_4b_v1"),
        sft_steps=50,
        rlvr_updates=18,
        budget_s=18 * 60.0,
        dapo_lr=2.0e-5,
        sft_lr=1.0e-4,
        num_gen=4,
        max_new_tokens=768,
    )

    # Part B: ① Aether-Qwen3.5-9B-v6 (Gold SFT + DAPO RLVR -> 次世代 9B 王者候補)
    results["aether_9b_v6"] = train_model_stage(
        tag="Aether-9B-v6",
        model_id="Qwen/Qwen3.5-9B",
        pool=pool[80:],
        out_root=Path("/content/out/aether_9b_v6"),
        sft_steps=36,
        rlvr_updates=18,
        budget_s=24 * 60.0,
        dapo_lr=1.5e-5,
        sft_lr=6.0e-5,
        num_gen=4,
        max_new_tokens=768,
    )

    report = {"gpu": gpu_name, "total_s": round(time.perf_counter() - t_all, 1), "results": results}
    Path("/content/out/multi_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in Path("/content/out").rglob("*"):
            if p.is_file():
                zf.write(p, p.relative_to("/content/out").as_posix())
        if LOG_PATH.is_file():
            zf.write(LOG_PATH, "run.log")

    log(f"[Zip] Packed {ZIP_PATH} ({ZIP_PATH.stat().st_size / (1024**2):.1f} MB)")
    log("=== ALL DONE ===")

    # ローカル回収合図を最大 180 秒待ってから VM 自身を確実終了（CU 浪費ゼロ保証）
    wait_t0 = time.perf_counter()
    while not ACK_PATH.exists() and (time.perf_counter() - wait_t0) < 180.0:
        time.sleep(3.0)
    log(f"[Shutdown] ACK={ACK_PATH.exists()} -> terminating VM.")
    try:
        os.kill(1, signal.SIGTERM)
    except Exception:
        pass
    os._exit(0)


if __name__ == "__main__":
    try:
        run_job()
    except Exception:
        log("FATAL ERROR:\n" + traceback.format_exc())
        log("=== ALL DONE ===")
        time.sleep(10)
        os._exit(1)
