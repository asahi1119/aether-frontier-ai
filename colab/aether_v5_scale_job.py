"""Colab L4 (24GB) 大規模検証付き RLVR ジョブ（Aether-Qwen3.5-9B-v5-ScaleRLVR）.

これまでの実験知見をすべて反映:
1. データ規模の壁を突破: HuggingFace `newfacade/LeetCodeDataset` (train) から Medium/Hard の
   実戦アルゴリズム問題（各問に実行可能な `check(candidate)` テスト付き）を非重複・Held-out 24 完全除外で投入。
2. 最適ノルム領域の厳密探索: Base `Qwen/Qwen3.5-9B` からまっさら r=32 LoRA で DAPO
   （Dynamic Sampling + 非対称クリップ [-0.20, +0.28] + KL=0.025）を回し、
   更新 12 / 24 / 最終（最大36）の3チェックポイントを保存してローカルで厳密比較できるようにする。
3. 鉄壁の自動シャットダウン: VM 内部で壁時計上限（45分）を強制し、zip 出力完了後
   ローカル回収合図 `/content/DOWNLOAD_ACK`（最大180秒待ち）またはタイムアウトで VM 自体を確実に終了。
"""

from __future__ import annotations

import gc
import json
import math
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
HIST_PATH = Path("/content/dapo_history.jsonl")
ACK_PATH = Path("/content/DOWNLOAD_ACK")
ZIP_PATH = Path("/content/aether_v5_scale_report.zip")

# ローカル Held-out 24 問と被る可能性のあるスラッグ語を完全除外（厳密データ分離）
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

SYSTEM_PROMPT = (
    "あなたは世界最高水準のアルゴリズム競技・ソフトウェアエンジニアAIです。"
    "前置きや長い解説は書かず、与えられた starter code / 関数シグネチャ・エッジケース・計算量を厳密に満たす"
    "完全な Python コードだけを ```python ... ``` ブロック 1 つで出力してください。"
)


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
    # Qwen3.5 用に transformers が古ければ更新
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
    # test_code 内の assert 行を個別に実行して部分報酬を与える（0/N..N/N）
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
        harness = (
            f"{prefix_prompt}\n\n{code}\n\n{test_code}\n\n"
            f"check({entry_point})\nprint('__PARTIAL__=1/1')\n"
        )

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


def run_job() -> None:
    t_start = time.perf_counter()
    deadline_s = 45 * 60.0  # 45分ハード上限（CU浪費を構造的に防止）
    target_updates = 36
    save_milestones = {12, 24}
    num_gen = 4
    dapo_lr = 1.8e-5
    kl_beta = 0.025
    clip_low, clip_high = 0.20, 0.28
    max_new_tokens = 896

    LOG_PATH.write_text("", encoding="utf-8")
    if HIST_PATH.exists():
        HIST_PATH.unlink()

    log("=== Aether-Qwen3.5-9B-v5-ScaleRLVR (Colab L4) Start ===")
    ensure_deps()

    import bitsandbytes as bnb
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

    assert torch.cuda.is_available(), "CUDA GPU required"
    gpu_name = torch.cuda.get_device_name(0)
    log(f"[Env] GPU={gpu_name} | target_updates={target_updates} | deadline=45min")

    # 1) 大規模検証付きコーディングデータセット読込（Medium + Hard, Held-out 完全除外）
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
        if not desc or not starter or not test_code or not entry_point:
            continue
        if len(desc) > 2200:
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
            }
        )
    rng = random.Random(20261224)
    rng.shuffle(pool)
    log(f"[Data] Ready: {len(pool)} unique Medium/Hard verified problems (zero overlap with Held-out 24)")

    # 2) Base Qwen/Qwen3.5-9B (4-bit NF4 BF16 compute, fresh r=32 LoRA)
    model_id = "Qwen/Qwen3.5-9B"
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
    model.config.use_cache = False
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.max_length = None

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"[Model] Loaded fresh LoRA: trainable={trainable/1e6:.2f}M | vram={torch.cuda.memory_allocated()/(1024**3):.2f} GiB")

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

    optimizer = bnb.optim.PagedAdamW8bit([p for p in model.parameters() if p.requires_grad], lr=dapo_lr, weight_decay=0.0)
    eos_ids = model.generation_config.eos_token_id
    eos_list = [eos_ids] if isinstance(eos_ids, int) else (list(eos_ids) if isinstance(eos_ids, (list, tuple)) else [tokenizer.eos_token_id])
    eos_tensor = torch.tensor(eos_list, device="cuda", dtype=torch.long)

    ckpt_root = Path("/content/v5_ckpts")
    ckpt_root.mkdir(parents=True, exist_ok=True)
    saved_ckpts: list[str] = []

    active_updates = 0
    skipped_zero_var = 0
    rewards_hist: list[float] = []
    pass_hist: list[float] = []

    for step, row in enumerate(pool, 1):
        elapsed = time.perf_counter() - t_start
        if active_updates >= target_updates or elapsed >= deadline_s:
            log(f"[Stop] active_updates={active_updates}/{target_updates} | elapsed={elapsed/60:.1f}min")
            break

        ptxt = render_prompt(row["user_q"])
        inp = tokenizer([ptxt], return_tensors="pt").to("cuda")
        prompt_len = int(inp["input_ids"].shape[1])
        if prompt_len > 1536:
            continue

        model.eval()
        model.config.use_cache = True
        with torch.no_grad():
            gen_out = model.generate(
                input_ids=inp["input_ids"].repeat(num_gen, 1),
                attention_mask=inp["attention_mask"].repeat(num_gen, 1),
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.95,
                top_p=0.95,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        completions_ids: list[torch.Tensor] = []
        rewards: list[float] = []
        passes: list[bool] = []
        for g in range(num_gen):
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
        rewards_hist.append(mean_r)
        pass_hist.append(pass_rate)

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
                clipped = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high)
                adv_t = torch.tensor(adv, device=cur_lp.device, dtype=cur_lp.dtype)
                pg_loss = -torch.minimum(ratio * adv_t, clipped * adv_t)
                kl = torch.exp(torch.clamp(ref_lp - cur_lp, -10.0, 10.0)) - (ref_lp - cur_lp) - 1.0
                loss_g = (pg_loss + kl_beta * kl).mean()
                (loss_g / num_gen).backward()
                kl_val += float(kl.mean().detach().cpu()) / num_gen

            prog = active_updates / max(1, target_updates - 1)
            scale = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg in optimizer.param_groups:
                pg["lr"] = dapo_lr * scale
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            active_updates += 1
            updated = True

            if active_updates in save_milestones:
                mdir = ckpt_root / f"upd_{active_updates:02d}"
                model.save_pretrained(str(mdir))
                saved_ckpts.append(mdir.name)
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
            "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
        }
        with HIST_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        if step == 1 or updated or step % 5 == 0:
            log(
                f"  [Step {step:02d}] {row['difficulty']:6s} {row['id'][:24]:24s} "
                f"r={mean_r:.2f} pass={pass_rate:.0%} upd={active_updates}/{target_updates} "
                f"kl={kl_val:.4f} bnorm={bnorm:.3f} t={rec['elapsed_min']:.1f}m"
            )
        if step % 6 == 0:
            torch.cuda.empty_cache()

    # 最終チェックポイント保存
    final_dir = ckpt_root / f"upd_{active_updates:02d}_final"
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    saved_ckpts.append(final_dir.name)
    final_bnorm = compute_mlp_bnorm(model)

    report = {
        "custom_model": "Aether-Qwen3.5-9B-v5-ScaleRLVR",
        "dataset": "newfacade/LeetCodeDataset (Medium+Hard, Held-out excluded)",
        "pool_size": len(pool),
        "gpu": gpu_name,
        "active_updates": active_updates,
        "skipped_zero_var": skipped_zero_var,
        "saved_checkpoints": saved_ckpts,
        "final_mlp_bnorm": final_bnorm,
        "mean_reward_first10": round(sum(rewards_hist[:10]) / max(1, len(rewards_hist[:10])), 3),
        "mean_reward_last10": round(sum(rewards_hist[-10:]) / max(1, len(rewards_hist[-10:])), 3),
        "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
    }
    report_path = Path("/content/v5_scale_report.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(report_path, "v5_scale_report.json")
        if HIST_PATH.is_file():
            zf.write(HIST_PATH, "dapo_history.jsonl")
        for fp in ckpt_root.rglob("*"):
            if fp.is_file():
                zf.write(fp, f"ckpts/{fp.relative_to(ckpt_root).as_posix()}")

    log(f"[Export] Zip ready: {ZIP_PATH} ({ZIP_PATH.stat().st_size / (1024**2):.1f} MiB)")
    log(f"ALL DONE ({report['elapsed_min']:.2f} min, upd={active_updates}, bnorm={final_bnorm})")


def vm_self_shutdown() -> None:
    """ローカルからの回収確認（最大180秒）後に VM を自動停止して CU 浪費をゼロ化する."""
    log("[AutoShutdown] Waiting up to 180s for /content/DOWNLOAD_ACK before self-terminating VM...")
    for _ in range(36):
        if ACK_PATH.exists():
            log("[AutoShutdown] Received DOWNLOAD_ACK from local launcher!")
            break
        time.sleep(5)
    log("[AutoShutdown] Triggering VM runtime unassign / shutdown now.")
    try:
        from google.colab import runtime  # type: ignore

        runtime.unassign()
    except Exception:
        pass
    try:
        os.kill(1, signal.SIGKILL)
    except Exception:
        pass


if __name__ == "__main__":
    try:
        run_job()
    except Exception:
        log("JOB FAILED:\n" + traceback.format_exc())
        raise
    finally:
        vm_self_shutdown()
