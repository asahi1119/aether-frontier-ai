"""手元 RTX 4070 (12GB・0.00 CU) で大規模検証付き LeetCodeDataset (Medium+Hard) による DAPO スケーリング進化を実行.

Colab L4 が 503 で確保できないときも 0.00 CU で確実に完走し、
更新 12 / 18 / 24 の 3 チェックポイントをすべて FP16 LoRA GGUF へ変換 → Held-out 24 問で厳密比較します。
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F

from mini_llm.surgery.bench_qwen35_gguf import eval_gguf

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

SYSTEM_PROMPT = (
    "あなたは世界最高水準のアルゴリズム競技・ソフトウェアエンジニアAIです。"
    "前置きや長い解説は書かず、与えられた starter code / 関数シグネチャ・エッジケース・計算量を厳密に満たす"
    "完全な Python コードだけを ```python ... ``` ブロック 1 つで出力してください。"
)


def load_leetcode_pool(cache_jsonl: Path, target_rows: int = 350) -> list[dict]:
    """newfacade/LeetCodeDataset (train) から Medium/Hard の検証付き問題を取得・ローカルキャッシュする."""
    if cache_jsonl.is_file():
        rows = [json.loads(ln) for ln in cache_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(rows) >= 120:
            return rows

    pool: list[dict] = []
    # まず datasets ライブラリを試す。無ければ HuggingFace Datasets Server API から軽量ページング取得
    try:
        from datasets import load_dataset  # type: ignore

        ds = load_dataset("newfacade/LeetCodeDataset", split="train")
        raw_iter = ds
    except Exception:
        raw_iter = []
        # 1ページ 100 件ずつ最大 800 件取得（数秒で完了・追加パッケージ不要）
        for offset in range(0, 1200, 100):
            url = (
                "https://datasets-server.huggingface.co/rows"
                f"?dataset=newfacade/LeetCodeDataset&config=default&split=train&offset={offset}&length=100"
            )
            req = urllib.request.Request(url, headers={"User-Agent": "Aether-RLVR/1.0"})
            try:
                with urllib.request.urlopen(req, timeout=20) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                batch = [r["row"] for r in data.get("rows", [])]
                if not batch:
                    break
                raw_iter.extend(batch)
                if len(raw_iter) >= 900:
                    break
            except Exception:
                break

    for row in raw_iter:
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
        if not desc or not starter or not test_code or not entry_point or len(desc) > 2200:
            continue
        user_q = (
            "以下の仕様とスターターコードに従い、全テストを通過する完全な Python 実装を ```python ... ``` ブロック 1 つで書いてください。\n\n"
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
            }
        )
        if len(pool) >= target_rows:
            break

    cache_jsonl.parent.mkdir(parents=True, exist_ok=True)
    cache_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in pool) + "\n", encoding="utf-8")
    return pool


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


def main() -> int:
    parser = argparse.ArgumentParser(description="RTX 4070 ローカル大規模 LeetCode RLVR (Aether-Qwen3.5-9B-v5)")
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--name", default="Aether-Qwen3.5-9B-v5-Scale")
    parser.add_argument("--out", default="checkpoints/Aether-Qwen3.5-9B-v5-Scale")
    parser.add_argument("--target-updates", type=int, default=24)
    parser.add_argument("--milestones", default="12,18,24")
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--dapo-lr", type=float, default=1.8e-5)
    parser.add_argument("--kl-beta", type=float, default=0.025)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--champion-score", type=int, default=21)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "v5_scale.log"
    hist_path = out_dir / "dapo_history.jsonl"
    log_path.write_text("", encoding="utf-8")
    if hist_path.exists():
        hist_path.unlink()

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    t_all = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA GPU が必要です"
    gpu_name = torch.cuda.get_device_name(0)
    milestones = {int(x) for x in args.milestones.split(",") if x.strip().isdigit()}

    log(f"=== {args.name} Local RTX 4070 Scale-RLVR Start ===")
    pool = load_leetcode_pool(out_dir / "leetcode_med_hard_pool.jsonl", target_rows=400)
    rng = random.Random(20261224)
    rng.shuffle(pool)
    log(f"[Data] Loaded {len(pool)} unique Medium/Hard LeetCode problems (zero Held-out overlap)")

    import bitsandbytes as bnb
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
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
        model = AutoModelForImageTextToText.from_pretrained(args.model, **load_kw)
    except TypeError:
        load_kw.pop("use_kernels", None)
        model = AutoModelForImageTextToText.from_pretrained(args.model, **load_kw)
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
    model.config.use_cache = False
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.max_length = None

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"[Model] Fresh LoRA loaded: trainable={trainable/1e6:.2f}M | vram={torch.cuda.memory_allocated()/(1024**3):.2f} GiB")

    def render_prompt(q: str) -> str:
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": q}]
        try:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def completion_logprobs(full_ids: torch.Tensor, prompt_len: int) -> torch.Tensor:
        logits = model(input_ids=full_ids, use_cache=False).logits
        shift_logits = logits[0, prompt_len - 1 : -1, :]
        shift_labels = full_ids[0, prompt_len:]
        return -F.cross_entropy(shift_logits.float(), shift_labels, reduction="none")

    optimizer = bnb.optim.PagedAdamW8bit([p for p in model.parameters() if p.requires_grad], lr=args.dapo_lr, weight_decay=0.0)
    eos_ids = model.generation_config.eos_token_id
    eos_list = [eos_ids] if isinstance(eos_ids, int) else (list(eos_ids) if isinstance(eos_ids, (list, tuple)) else [tokenizer.eos_token_id])
    eos_tensor = torch.tensor(eos_list, device="cuda", dtype=torch.long)

    ckpt_root = out_dir / "ckpts"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    saved_dirs: list[Path] = []

    active_updates = 0
    skipped_zero_var = 0
    for step, row in enumerate(pool, 1):
        if active_updates >= args.target_updates:
            break
        ptxt = render_prompt(row["user_q"])
        inp = tokenizer([ptxt], return_tensors="pt").to("cuda")
        prompt_len = int(inp["input_ids"].shape[1])
        if prompt_len > 1400:
            continue

        model.eval()
        model.config.use_cache = True
        with torch.no_grad():
            gen_out = model.generate(
                input_ids=inp["input_ids"].repeat(args.num_generations, 1),
                attention_mask=inp["attention_mask"].repeat(args.num_generations, 1),
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=0.95,
                top_p=0.95,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        completions_ids, rewards, passes = [], [], []
        for g in range(args.num_generations):
            comp = gen_out[g][prompt_len:]
            eos_pos = torch.isin(comp, eos_tensor).nonzero(as_tuple=False)
            if eos_pos.numel() > 0:
                comp = comp[: int(eos_pos[0].item()) + 1]
            if comp.numel() == 0:
                comp = gen_out[g][prompt_len : prompt_len + 1]
            txt = tokenizer.decode(comp, skip_special_tokens=True)
            r, ok = score_leetcode_partial(txt, row["prefix_prompt"], row["test"], row["entry_point"])
            completions_ids.append(torch.cat([inp["input_ids"][0], comp], dim=0).unsqueeze(0))
            rewards.append(r)
            passes.append(ok)

        mean_r = sum(rewards) / len(rewards)
        std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / len(rewards))
        pass_rate = sum(1 for p in passes if p) / len(passes)

        kl_val = 0.0
        updated = False
        if std_r > 1e-4:
            advs = [(r - mean_r) / (std_r + 1e-6) for r in rewards]
            model.eval()
            model.config.use_cache = False
            old_lps, ref_lps = [], []
            with torch.no_grad():
                for full_ids in completions_ids:
                    old_lps.append(completion_logprobs(full_ids, prompt_len).detach())
                with model.disable_adapter():
                    for full_ids in completions_ids:
                        ref_lps.append(completion_logprobs(full_ids, prompt_len).detach())

            model.train()
            model.config.use_cache = False
            optimizer.zero_grad(set_to_none=True)
            for full_ids, adv, old_lp, ref_lp in zip(completions_ids, advs, old_lps, ref_lps):
                cur_lp = completion_logprobs(full_ids, prompt_len)
                log_ratio = torch.clamp(cur_lp - old_lp, -10.0, 10.0)
                ratio = torch.exp(log_ratio)
                clipped = torch.clamp(ratio, 0.80, 1.28)
                adv_t = torch.tensor(adv, device=cur_lp.device, dtype=cur_lp.dtype)
                pg_loss = -torch.minimum(ratio * adv_t, clipped * adv_t)
                kl = torch.exp(torch.clamp(ref_lp - cur_lp, -10.0, 10.0)) - (ref_lp - cur_lp) - 1.0
                ((pg_loss + args.kl_beta * kl).mean() / args.num_generations).backward()
                kl_val += float(kl.mean().detach().cpu()) / args.num_generations

            prog = active_updates / max(1, args.target_updates - 1)
            scale = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg in optimizer.param_groups:
                pg["lr"] = args.dapo_lr * scale
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            active_updates += 1
            updated = True

            if active_updates in milestones:
                mdir = ckpt_root / f"upd_{active_updates:02d}"
                model.save_pretrained(str(mdir))
                tokenizer.save_pretrained(str(mdir))
                saved_dirs.append(mdir)
                log(f"  [Milestone] Saved {mdir.name} | mlp_bnorm={compute_mlp_bnorm(model)}")
        else:
            skipped_zero_var += 1

        bnorm = compute_mlp_bnorm(model)
        rec = {
            "step": step,
            "id": row["id"],
            "diff": row["difficulty"],
            "mean_reward": round(mean_r, 3),
            "pass_rate": round(pass_rate, 3),
            "updated": updated,
            "active_updates": active_updates,
            "kl": round(kl_val, 4),
            "mlp_bnorm": bnorm,
            "elapsed_min": round((time.perf_counter() - t_all) / 60.0, 2),
        }
        with hist_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if step == 1 or updated or step % 4 == 0:
            log(
                f"  [Step {step:02d}] {row['difficulty']:6s} {row['id'][:24]:24s} "
                f"r={mean_r:.2f} pass={pass_rate:.0%} upd={active_updates}/{args.target_updates} "
                f"kl={kl_val:.4f} bnorm={bnorm:.3f} t={rec['elapsed_min']:.1f}m"
            )
        if step % 5 == 0:
            torch.cuda.empty_cache()

    if not saved_dirs or saved_dirs[-1].name != f"upd_{active_updates:02d}":
        fdir = ckpt_root / f"upd_{active_updates:02d}"
        model.save_pretrained(str(fdir))
        tokenizer.save_pretrained(str(fdir))
        saved_dirs.append(fdir)

    peak_vram = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    del optimizer, model
    gc.collect()
    torch.cuda.empty_cache()

    # 全マイルストーンを FP16 LoRA GGUF 変換 -> Held-out 24 厳密非回帰ゲート
    base_cfg_dir = Path("checkpoints/Aether-Qwen3.5-9B-v1/base_cfg")
    base_gguf = Path("checkpoints/Aether-Qwen3.5-9B-v1/gguf/Qwen3.5-9B-Q4_K_M.gguf")
    env = {**os.environ, "PYTHONPATH": str(Path("tools/llama-cpp").resolve())}
    evals: list[dict] = []
    for mdir in saved_dirs:
        gguf_p = out_dir / f"{args.name}-{mdir.name}-lora-f16.gguf"
        log(f"[Export] Converting {mdir.name} -> {gguf_p.name}")
        subprocess.run(
            [
                sys.executable,
                "tools/llama-cpp/convert_lora_to_gguf.py",
                "--base",
                str(base_cfg_dir),
                "--outtype",
                "f16",
                "--outfile",
                str(gguf_p),
                str(mdir),
            ],
            env=env,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        ev = eval_gguf(f"{args.name}-{mdir.name}", base_gguf, gguf_p, max_tokens=2048)
        ev["checkpoint"] = mdir.name
        ev["gguf_path"] = str(gguf_p)
        evals.append(ev)

    best = max(evals, key=lambda r: (r["total"], r["tok_s"]))
    promoted = best["total"] > args.champion_score
    log(
        f"[GATE] Best={best['label']} ({best['total']}/24) vs Champion={args.champion_score}/24 -> "
        f"{'NEW CHAMPION!' if promoted else 'HELD (Keep v1)'}"
    )

    # 非採用の大きな一時 GGUF だけ整理（最良 1 本は保持）
    for ev in evals:
        if ev["gguf_path"] != best["gguf_path"]:
            Path(ev["gguf_path"]).unlink(missing_ok=True)

    report = {
        "custom_model": args.name,
        "dataset": "newfacade/LeetCodeDataset (Medium+Hard, Held-out excluded)",
        "pool_size": len(pool),
        "gpu": gpu_name,
        "active_updates": active_updates,
        "skipped_zero_var": skipped_zero_var,
        "peak_vram_gb": peak_vram,
        "milestone_evals": evals,
        "best_eval": best,
        "promoted_over_champion": promoted,
        "elapsed_min": round((time.perf_counter() - t_all) / 60.0, 2),
    }
    (out_dir / "v5_scale_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"ALL DONE ({report['elapsed_min']:.2f} min)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
