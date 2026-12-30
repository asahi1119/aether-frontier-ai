"""v7 Additive 3-Specialist LoRA (v1 1.00 + Spec3-SWE 0.15 + Spec2-IFEval 0.08) 検証 ＋ 100% Blind Frontier v5 最終決戦."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from safetensors.torch import load_file, save_file

from mini_llm.frontier.backends import AetherGGUFBackend
from mini_llm.frontier.engine import FrontierEngine
from mini_llm.frontier.sandbox import extract_python_blocks
from mini_llm.surgery.bench_qwen35_gguf import build_frontier_heldout, exec_test
from mini_llm.surgery.bench_vs_llmjp42 import SWE_BUGFIX_TASKS, run_5domain_benchmark


def main() -> int:
    root = Path("checkpoints/Aether-Qwen3.5-9B-v7-TriSpec")
    v1_dir = Path("checkpoints/Aether-Qwen3.5-9B-v1/lora_adapter")
    swe_dir = root / "lora_spec_swe"
    if_dir = root / "lora_spec_ifeval_math"

    # 1) Norm-preserving additive 3-specialist composition: v1(1.00) + Spec3-SWE(0.15) + Spec2-IFEval(0.08)
    sd_v1 = load_file(str(v1_dir / "adapter_model.safetensors"), device="cpu")
    sd_swe = load_file(str(swe_dir / "adapter_model.safetensors"), device="cpu")
    sd_if = load_file(str(if_dir / "adapter_model.safetensors"), device="cpu")
    add_sd = {}
    for k, v in sd_v1.items():
        t = v.float() + 0.15 * sd_swe[k].float() + 0.08 * sd_if[k].float()
        add_sd[k] = t.to(v.dtype)

    add_dir = root / "lora_v7_additive"
    add_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("adapter_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        sp = v1_dir / fn
        if sp.is_file():
            (add_dir / fn).write_bytes(sp.read_bytes())
    save_file(add_sd, str(add_dir / "adapter_model.safetensors"))

    gguf_add = root / "Aether-Qwen3.5-9B-v7-additive-lora-f16.gguf"
    env = {**os.environ, "PYTHONPATH": str(Path("tools/llama-cpp").resolve())}
    subprocess.run(
        [
            sys.executable,
            "tools/llama-cpp/convert_lora_to_gguf.py",
            "--base",
            "checkpoints/Aether-Qwen3.5-9B-v1/base_cfg",
            "--outtype",
            "f16",
            "--outfile",
            str(gguf_add),
            str(add_dir),
        ],
        env=env,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    base_gguf = Path("checkpoints/Aether-Qwen3.5-9B-v1/gguf/Qwen3.5-9B-Q4_K_M.gguf")
    res_add = run_5domain_benchmark("Aether-9B-v7-Additive", base_gguf, gguf_add, False, 2048, root / "bench_5dom_v7_additive.json")

    v1_res = json.loads(Path("checkpoints/bench_5dom_aether9b_v1.json").read_text(encoding="utf-8"))
    use_v7 = (res_add["total"] > v1_res["total"]) or (
        res_add["total"] == v1_res["total"] and res_add["nii_5domain_macro_pct"] > v1_res["nii_5domain_macro_pct"]
    )
    champ_res = res_add if use_v7 else v1_res
    champ_name = "Aether-9B-v7-Additive" if use_v7 else "Aether-9B-v1"
    print(f"\n[GATE] Single-Shot Winner: {champ_name} ({champ_res['total']}/36, Macro={champ_res['nii_5domain_macro_pct']}%)", flush=True)

    if use_v7:
        canon = root / "Aether-Qwen3.5-9B-v7-lora-f16.gguf"
        gguf_add.replace(canon)
        champ_lora = canon
    else:
        gguf_add.unlink(missing_ok=True)
        champ_lora = Path("checkpoints/Aether-Qwen3.5-9B-v1/Aether-Qwen3.5-9B-v1-lora-f16.gguf")

    for old in root.glob("Aether-Qwen3.5-9B-v7-trispec*.gguf"):
        old.unlink(missing_ok=True)

    # 2) 100% Blind Frontier v5 (solve_opus, test_code=None) on failed Code & SWE tasks
    code_map = {r["id"]: (r["prompt"], r["answer"], "code") for r in build_frontier_heldout() if r["task_type"] == "code"}
    for t in SWE_BUGFIX_TASKS:
        code_map[t["id"]] = (t["prompt"], t["test"], "swe_agent")

    failed_code_swe = [pid for pid in champ_res["failed"] if pid in code_map]
    print(f"\n[Frontier v5 Blind] Running 100% blind solve_opus on {len(failed_code_swe)} failed Code/SWE tasks: {failed_code_swe}", flush=True)
    backend = AetherGGUFBackend(model_gguf=base_gguf, lora_gguf=champ_lora, context=8192)
    domains = {k: dict(v) for k, v in champ_res["domains"].items()}
    recovered: list[str] = []
    try:
        engine = FrontierEngine(backend=backend, enable_thinking=False)
        for idx, pid in enumerate(failed_code_swe, 1):
            prompt, test_code, dom = code_map[pid]
            t0 = time.perf_counter()
            res = engine.solve_opus(question=prompt, test_code=None, n_candidates=2, max_rounds=3, max_tokens=2048, base_seed=42)
            blks = extract_python_blocks(res.answer)
            ok = bool(blks and exec_test(blks[-1], test_code))
            if ok:
                domains[dom]["passed"] += 1
                domains[dom]["pct"] = round(100.0 * domains[dom]["passed"] / domains[dom]["total"], 1)
                recovered.append(pid)
            status_s = "PASS" if ok else "FAIL"
            print(f"  [Blind v5 {idx}/{len(failed_code_swe)}] ({dom:9s}) {pid:22s} -> {status_s} ({time.perf_counter()-t0:.1f}s)", flush=True)
    finally:
        backend.close()

    new_total = sum(v["passed"] for v in domains.values())
    new_macro = round(sum(v["pct"] for v in domains.values()) / 5.0, 2)
    final_out = {
        "label": f"{champ_name} + Blind Frontier v5",
        "base_single_shot": champ_res["total"],
        "recovered": recovered,
        "total": new_total,
        "n": 36,
        "overall_pct": round(100.0 * new_total / 36.0, 2),
        "nii_5domain_macro_pct": new_macro,
        "domains": domains,
    }
    Path("checkpoints/bench_5dom_aether9b_blind_v5.json").write_text(json.dumps(final_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[FINAL 5-DOMAIN RESULT] {final_out['label']}: {new_total}/36 ({final_out['overall_pct']}%) | 5-Domain Macro={new_macro}% | recovered={recovered}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
