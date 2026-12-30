"""Discovery Lab — Experiment A: Hybrid Gated-DeltaNet + Full-Attention RLVR Causal Anatomy & Ultra-Compression.

Qwen3.5-9B (3:1 Hybrid: 24 Gated-DeltaNet layers + 8 Full-Attention layers) 上で RLVR によって
獲得されたコーディング能力 (+5問: 16/24 -> 21/24) の正体を、再学習ゼロの外科的介入で因果特定する:
  1. 1-Bit Sign-Only LoRA: B の連続値を全て捨てて ±1 の符号 (+rms スケール) だけ残したら能力は残るか？
  2. Rank-1 SVD LoRA: Rank-16 の RLVR 更新 ΔW = B @ A から特異値 1 本 (6.25%) だけ残したら？
  3. MLP-Only vs Attn/DeltaNet-Only: 推論能力の増分は FFN/MLP にあるのか、ルーティング層にあるのか？
  4. Full-Attn Blocks (25%, L03/07..31) vs DeltaNet Blocks (75%): どちらのブロック型に宿るのか？
  5. Early-Half (L00..15) vs Late-Half (L16..31): 浅層表現か深層判断か？
  6. Anti-LoRA (-1.0 * B): 符号反転でベース未満に落ちるか？（因果極性の対照実験）
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from mini_llm.frontier.backends import AetherGGUFBackend
from mini_llm.surgery.bench_qwen35_gguf import (
    ANS_RE,
    CODE_SYSTEM_PROMPT,
    EXACT_SYSTEM_PROMPT,
    PY_RE,
    build_frontier_heldout,
    exec_test,
)

BASE_GGUF = Path("checkpoints/Aether-Qwen3.5-9B-v1/gguf/Qwen3.5-9B-Q4_K_M.gguf")
LORA_DIR = Path("checkpoints/Aether-Qwen3.5-9B-v1/lora_adapter")
BASE_CFG_DIR = Path("checkpoints/Aether-Qwen3.5-9B-v1/base_cfg")
CONVERT_SCRIPT = Path("tools/llama-cpp/convert_lora_to_gguf.py")
OUT_JSON = Path("checkpoints/discovery_rlvr_anatomy.json")


def _parse_layer_id(key: str) -> int | None:
    if ".layers." not in key:
        return None
    return int(key.split(".layers.")[1].split(".")[0])


def _is_full_attn_layer(lid: int) -> bool:
    return (lid + 1) % 4 == 0  # L03, L07, L11, L15, L19, L23, L27, L31


def _is_mlp_key(key: str) -> bool:
    return ".mlp." in key


def compute_rank_spectrum(sd: dict[str, torch.Tensor]) -> dict:
    """全 LoRA ペア (B @ A) の特異値エネルギー集中率を解析する."""
    r1_ratios: list[float] = []
    r2_ratios: list[float] = []
    r4_ratios: list[float] = []
    by_mod: dict[str, list[float]] = {}
    for k_b, t_b in sd.items():
        if "lora_B" not in k_b:
            continue
        k_a = k_b.replace("lora_B", "lora_A")
        if k_a not in sd:
            continue
        # QR 分解で高速・正確に ΔW = B @ A の特異値を得る（巨大行列を作らない！）
        B = t_b.float()
        A = sd[k_a].float()
        _, rb = torch.linalg.qr(B, mode="reduced")
        _, ra = torch.linalg.qr(A.T, mode="reduced")
        s = torch.linalg.svdvals(rb @ ra.T)
        e = (s * s)
        tot = float(e.sum().item())
        if tot <= 1e-18:
            continue
        r1 = float(e[0].item() / tot)
        r2 = float(e[:2].sum().item() / tot)
        r4 = float(e[:4].sum().item() / tot)
        r1_ratios.append(r1)
        r2_ratios.append(r2)
        r4_ratios.append(r4)
        mod = k_b.split(".layers.")[1].split(".", 1)[1].replace(".lora_B.weight", "") if ".layers." in k_b else "other"
        by_mod.setdefault(mod, []).append(r1)
    return {
        "n_pairs": len(r1_ratios),
        "mean_rank1_energy_pct": round(100.0 * sum(r1_ratios) / max(1, len(r1_ratios)), 2),
        "mean_rank2_energy_pct": round(100.0 * sum(r2_ratios) / max(1, len(r2_ratios)), 2),
        "mean_rank4_energy_pct": round(100.0 * sum(r4_ratios) / max(1, len(r4_ratios)), 2),
        "rank1_energy_by_module_pct": {
            m: round(100.0 * sum(vs) / len(vs), 2) for m, vs in sorted(by_mod.items())
        },
    }


def make_surgical_lora(sd: dict[str, torch.Tensor], variant: str) -> dict[str, torch.Tensor]:
    """元 RLVR LoRA state_dict から外科的介入バリアントを生成する."""
    out: dict[str, torch.Tensor] = {}

    if variant == "rank1_svd":
        for k, t in sd.items():
            if "lora_A" in k:
                continue
            if "lora_B" in k:
                k_a = k.replace("lora_B", "lora_A")
                B = t.float()
                A = sd[k_a].float()
                qb, rb = torch.linalg.qr(B, mode="reduced")
                qa, ra = torch.linalg.qr(A.T, mode="reduced")
                U, S, Vh = torch.linalg.svd(rb @ ra.T, full_matrices=False)
                # Rank-1 のみ残し、他 15 ランクはゼロ埋め
                new_B = torch.zeros_like(B)
                new_A = torch.zeros_like(A)
                s0 = torch.sqrt(S[0].clamp(min=0.0))
                new_B[:, 0] = (qb @ U[:, 0]) * s0
                new_A[0, :] = (qa @ Vh[0, :]) * s0
                out[k] = new_B.to(t.dtype)
                out[k_a] = new_A.to(sd[k_a].dtype)
            else:
                out[k] = t.clone()
        return out

    if variant == "sign_only_1bit":
        for k, t in sd.items():
            tf = t.float()
            rms = float(torch.sqrt(torch.mean(tf * tf)).item())
            if rms < 1e-12:
                out[k] = torch.zeros_like(t)
            else:
                # 完全 1-bit (+1 / -1) × テンソル単一スカラー RMS のみ！
                sgn = torch.where(tf >= 0, torch.ones_like(tf), -torch.ones_like(tf))
                out[k] = (sgn * rms).to(t.dtype)
        return out

    if variant == "anti_lora":
        for k, t in sd.items():
            out[k] = (-t).clone() if "lora_B" in k else t.clone()
        return out

    for k, t in sd.items():
        if "lora_B" not in k:
            out[k] = t.clone()
            continue
        lid = _parse_layer_id(k)
        keep = True
        if variant == "mlp_only":
            keep = _is_mlp_key(k)
        elif variant == "attn_deltanet_only":
            keep = not _is_mlp_key(k)
        elif variant == "full_attn_blocks_only":
            keep = lid is not None and _is_full_attn_layer(lid)
        elif variant == "deltanet_blocks_only":
            keep = lid is not None and not _is_full_attn_layer(lid)
        elif variant == "early_half_only":
            keep = lid is not None and lid < 16
        elif variant == "late_half_only":
            keep = lid is not None and lid >= 16
        else:
            raise ValueError(f"Unknown variant: {variant}")
        out[k] = t.clone() if keep else torch.zeros_like(t)
    return out


def convert_to_lora_gguf(sd: dict[str, torch.Tensor], tmp_root: Path, variant: str) -> Path:
    vdir = tmp_root / variant
    vdir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(LORA_DIR / "adapter_config.json", vdir / "adapter_config.json")
    save_file(sd, str(vdir / "adapter_model.safetensors"))
    out_gguf = tmp_root / f"{variant}.gguf"
    cmd = [
        sys.executable,
        str(CONVERT_SCRIPT.resolve()),
        "--base",
        str(BASE_CFG_DIR.resolve()),
        "--outfile",
        str(out_gguf.resolve()),
        "--outtype",
        "f16",
        str(vdir.resolve()),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0 or not out_gguf.is_file():
        raise RuntimeError(f"convert_lora_to_gguf failed for {variant}:\n{proc.stderr[-1000:]}")
    return out_gguf


def eval_heldout24(label: str, lora_gguf: Path | None) -> dict:
    held24 = build_frontier_heldout()
    b = AetherGGUFBackend(model_gguf=BASE_GGUF, lora_gguf=lora_gguf, context=8192)
    code_ok = 0
    exact_ok = 0
    failed: list[str] = []
    passed_ids: list[str] = []
    tot_tok = 0
    t0 = time.perf_counter()
    try:
        for item in held24:
            sys_p = CODE_SYSTEM_PROMPT if item["task_type"] == "code" else EXACT_SYSTEM_PROMPT
            r = b.generate(
                messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": item["prompt"]}],
                max_tokens=1536,
                temperature=0.0,
                seed=42,
                enable_thinking=False,
            )
            tot_tok += r.tokens
            if item["task_type"] == "code":
                blks = PY_RE.findall(r.text)
                ok = bool(blks and exec_test(blks[-1], item["answer"]))
                if ok:
                    code_ok += 1
            else:
                m = ANS_RE.findall(r.text)
                got = m[-1].strip() if m else ""
                ok = (got == item["answer"]) or (item["answer"] in (r.text.splitlines()[-1] if r.text.strip() else ""))
                if ok:
                    exact_ok += 1
            if ok:
                passed_ids.append(item["id"])
            else:
                failed.append(item["id"])
    finally:
        b.close()
    dt = round(time.perf_counter() - t0, 1)
    tot = code_ok + exact_ok
    print(
        f"  [{label:24s}] Total={tot:2d}/24 (Code={code_ok:2d}/16, Exact={exact_ok}/8) | "
        f"{tot_tok/max(dt,1e-6):.1f} tok/s | {dt}s | failed={failed}",
        flush=True,
    )
    return {
        "variant": label,
        "total": tot,
        "code": code_ok,
        "exact": exact_ok,
        "n": 24,
        "elapsed_s": dt,
        "tokens": tot_tok,
        "failed": failed,
        "passed_ids": passed_ids,
    }


def main() -> int:
    print("=== Experiment A: Hybrid Gated-DeltaNet + Full-Attention RLVR Causal Anatomy ===", flush=True)
    sd = load_file(str(LORA_DIR / "adapter_model.safetensors"))
    spec = compute_rank_spectrum(sd)
    print(f"SVD Spectrum: {json.dumps(spec, ensure_ascii=False)}", flush=True)

    # 既知の厳密コントロール（Base 16/24 & Full LoRA 21/24）も同一セッションで検証記録に含める
    variants = [
        ("sign_only_1bit", "1-Bit Sign-Only (±1 × RMS, 16x smaller)"),
        ("rank1_svd", "Rank-1 SVD Only (6.25% of Rank-16)"),
        ("mlp_only", "MLP-Only (zero Attn & DeltaNet)"),
        ("attn_deltanet_only", "Attn+DeltaNet-Only (zero all MLP)"),
        ("full_attn_blocks_only", "Full-Attn 8 Blocks ONLY (25% layers)"),
        ("deltanet_blocks_only", "DeltaNet 24 Blocks ONLY (75% layers)"),
        ("early_half_only", "Early-Half L00..15 ONLY (50% layers)"),
        ("late_half_only", "Late-Half L16..31 ONLY (50% layers)"),
        ("anti_lora", "Anti-LoRA (-1.0 × B polarity flip)"),
    ]

    results: list[dict] = []
    # まず既存の Base / Full LoRA の結果を直接再計測（完全同一バイナリ・同一プロンプト条件で 100% 厳密対照）
    results.append(eval_heldout24("base_no_lora", None))
    results.append(eval_heldout24("full_rlvr_lora", Path("checkpoints/Aether-Qwen3.5-9B-v1/Aether-Qwen3.5-9B-v1-lora-f16.gguf")))

    with tempfile.TemporaryDirectory(prefix="rlvr_anatomy_") as tmp:
        tmp_root = Path(tmp)
        for key, desc in variants:
            mod_sd = make_surgical_lora(sd, key)
            gpath = convert_to_lora_gguf(mod_sd, tmp_root, key)
            rec = eval_heldout24(key, gpath)
            rec["description"] = desc
            results.append(rec)
            # 途中経過を逐次保存
            OUT_JSON.write_text(
                json.dumps({"spectrum": spec, "results": results}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    print(f"\nSaved complete causal anatomy to {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
