"""End-to-End Live Verification of the 3-Tier Unified Architecture:
  L1 (PHOTON Exact Window Retrieval)
  × L2 (PHOTON q4_0 WHT KV Cache + S^2-Slot Titans)
  × L3 (S^2-AdaptiveOrthoSlot Zero-Replay Continual Weight Consolidation)

Live scenario on RTX 4070 (`Qwen/Qwen3-1.7B` + our trained 15.25M Japanese `Meta-S2-Titans` MiniLLM):
  1. Consolidate Round 1 (Strict AETHER-IR JSON Synthesis Skill) into L3 weights via Adaptive Gate.
  2. Consolidate Round 2 (10 Unseen Helios/Abyss Facts) into L3 weights (Zero-Replay).
  3. Ingest a brand-new UNTRAINED working document (5 fresh facts + 16 distractor log lines) into L1
     with ZERO training time!
  4. Evaluate ALL FOUR simultaneously in one unified engine:
     - L3 Closed-Book Past Skill (R1 JSON synthesis, 10 unseen specs, zero prompt examples)
     - L3 Closed-Book Past Knowledge (R2 facts, 10 paraphrased probes, zero document prompt)
     - L1 Zero-Training Fresh Document (5 unseen facts hidden inside noisy logs via PHOTON Retrieval)
     - Untouched General Knowledge (30 adversarial probes — L1 stays silent, L3 preserves GK!)
  5. Also verify our trained 15.25M Japanese MiniLLM wrapped in `UnifiedMiniLLMPhotonBrain`
     (PHOTON L1 retrieval + q4_0 WHT KV + S^2-Slot Titans).
"""

from __future__ import annotations

import gc
import json
import re
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "colab") not in sys.path:
    sys.path.insert(0, str(ROOT / "colab"))

from mini_llm.frontier.unified_photon import UnifiedMiniLLMPhotonBrain, UnifiedPhotonOrthoEngine  # noqa: E402
from mini_llm.model import MiniLLM, ModelConfig  # noqa: E402
from mini_llm.surgery.exp_4b_continual_skills import ROUNDS_4  # noqa: E402
from mini_llm.tokenizer import ByteBPETokenizer  # noqa: E402
from paper_sign_magnitude_job import FACTS_30, GENERAL_KNOWLEDGE_30  # noqa: E402

OUT_DIR = ROOT / "checkpoints" / "Unified-Photon-Fusion"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "unified_fusion_report.json"


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 72)
    print("END-TO-END FUSION VERIFICATION: PHOTON (L1/L2) x S2-AdaptiveOrthoSlot (L3)")
    print("=" * 72, flush=True)

    # --- Part 1: Qwen3-1.7B Unified L1 + L3 Engine ---
    model_id = "Qwen/Qwen3-1.7B"
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, device_map="cuda", use_kernels=False)
    model.eval()

    n_layers = len(model.model.layers)
    mods = [(f"layers.{li}.mlp.down_proj", model.model.layers[li].mlp.down_proj) for li in range(n_layers - 6, n_layers)]

    engine = UnifiedPhotonOrthoEngine(
        model,
        tok,
        mods,
        keep_frac=0.12,
        iso_gain=0.85,
        adaptive_spectral_gate=True,
        gate_tau_low=0.16,
        gate_tau_high=0.28,
        gate_max_alpha=0.90,
    )

    # Baseline before any L3 consolidation or L1 document
    _, r1_train, r1_test = ROUNDS_4[1]  # AetherIR JSON Skill
    r2_facts = FACTS_30[:10]
    r2_train = [{"q": f["train_q"], "a": f["train_a"]} for f in r2_facts]
    l1_fresh_facts = FACTS_30[16:21]  # 5 Chronos-Loom facts NEVER trained in L3!

    base_r1 = sum(bool(it["check"](engine.answer(it["q"], max_new_tokens=64, use_l1_retrieval=False).text)) for it in r1_test)
    base_r2 = sum(bool(re.search(f["regex"], engine.answer(f["test_q"], max_new_tokens=24, use_l1_retrieval=False).text, re.I)) for f in r2_facts)
    base_l1 = sum(bool(re.search(f["regex"], engine.answer(f["test_q"], max_new_tokens=24, use_l1_retrieval=False).text, re.I)) for f in l1_fresh_facts)
    print(f"[Base] L3_Skill(JSON)={base_r1}/10 | L3_Facts={base_r2}/10 | L1_Fresh={base_l1}/5", flush=True)

    # Step A: Consolidate Round 1 (JSON Skill) into L3 weights
    info_r1 = engine.consolidate_round(r1_train, round_label="R1_JSON_Skill", epochs=24, lr=3.5e-4)
    print(f"[L3 Consolidate R1] loss={info_r1['train_loss']} | top2_rho={info_r1['mean_top_svd_energy']} | gate_alpha={info_r1['mean_gate_alpha']}", flush=True)

    # Step B: Consolidate Round 2 (10 Domain Facts) into L3 weights (Zero-Replay!)
    info_r2 = engine.consolidate_round(r2_train, round_label="R2_Domain_Facts", epochs=24, lr=3.5e-4)
    print(f"[L3 Consolidate R2] loss={info_r2['train_loss']} | top2_rho={info_r2['mean_top_svd_energy']} | gate_alpha={info_r2['mean_gate_alpha']} | coll={info_r2['collision_rate']}", flush=True)

    # Step C: Drop a brand-new noisy document into L1 PHOTON Working Memory (0ms training!)
    noise_lines = [
        f"Log entry #{i:03d}: routine diagnostic check completed without anomalies on rack {i % 7}."
        for i in range(1, 17)
    ]
    fresh_doc_lines = noise_lines[:8] + [f"{f['train_q']} -> {f['train_a']}" for f in l1_fresh_facts] + noise_lines[8:]
    n_lines = engine.add_working_document("\n".join(fresh_doc_lines))
    print(f"[L1 PHOTON Ingest] Added {n_lines} lines (5 fresh facts hidden inside 16 distractor log lines)", flush=True)

    # Step D: Unified Evaluation (ALL queries routed through the SAME unified engine.answer()!)
    sys_qa = "Answer concisely with ONLY the exact fact (name, number, code, or city). No extra explanation."
    l3_skill_hits = 0
    l3_skill_l1_triggers = 0
    for it in r1_test:
        ans = engine.answer(it["q"], max_new_tokens=64, use_l1_retrieval=True, l1_min_score=1.2)
        l3_skill_hits += int(bool(it["check"](ans.text)))
        l3_skill_l1_triggers += int(ans.used_l1_retrieval)

    l3_fact_hits = 0
    l3_fact_l1_triggers = 0
    for f in r2_facts:
        ans = engine.answer(f["test_q"], sys_prompt=sys_qa, max_new_tokens=24, use_l1_retrieval=True, l1_min_score=1.2)
        l3_fact_hits += int(bool(re.search(f["regex"], ans.text, re.I)))
        l3_fact_l1_triggers += int(ans.used_l1_retrieval)

    l1_fresh_hits = 0
    l1_fresh_triggers = 0
    for f in l1_fresh_facts:
        ans = engine.answer(f["test_q"], sys_prompt=sys_qa, max_new_tokens=24, use_l1_retrieval=True, l1_min_score=1.2)
        l1_fresh_hits += int(bool(re.search(f["regex"], ans.text, re.I)))
        l1_fresh_triggers += int(ans.used_l1_retrieval)

    gk_hits = 0
    gk_l1_false_triggers = 0
    for g in GENERAL_KNOWLEDGE_30:
        ans = engine.answer(g["q"], sys_prompt=sys_qa, max_new_tokens=20, use_l1_retrieval=True, l1_min_score=1.2)
        gk_hits += int(bool(re.search(g["regex"], ans.text, re.I)))
        gk_l1_false_triggers += int(ans.used_l1_retrieval)

    print("\n--- UNIFIED L1 (PHOTON) + L3 (S2-AdaptiveOrthoSlot) LIVE RESULTS ---")
    print(f"  L3 Closed-Book Skill (R1 JSON)  : {base_r1}/10 -> {l3_skill_hits}/10 (L1 triggers={l3_skill_l1_triggers})")
    print(f"  L3 Closed-Book Facts (R2 Facts) : {base_r2}/10 -> {l3_fact_hits}/10 (L1 triggers={l3_fact_l1_triggers})")
    print(f"  L1 Instant Fresh Doc (0ms train): {base_l1}/5  -> {l1_fresh_hits}/5  (L1 triggers={l1_fresh_triggers}/5)")
    print(f"  General Knowledge (/30)         : {gk_hits}/30 (L1 false triggers={gk_l1_false_triggers}/30)")

    engine.save_session(OUT_DIR / "unified_session.pt")
    engine.export_cartridge(
        OUT_DIR / "unified_l3.aether1b",
        cartridge_id="unified_photon_orthoslot_17b",
        title="Unified PHOTON + S2-AdaptiveOrthoSlot (Skill+Facts)",
        model_id=model_id,
    )

    del model, engine
    gc.collect()
    torch.cuda.empty_cache()

    # --- Part 2: Trained 15.25M Japanese MiniLLM + PHOTON L1/L2 Fusion Check ---
    ja_ckpt = ROOT / "checkpoints" / "mini_meta_s2_titans_ja" / "latest.pt"
    ja_tok = ROOT / "checkpoints" / "mini_meta_s2_titans_ja" / "tokenizer.json"
    mini_report = {}
    if ja_ckpt.is_file() and ja_tok.is_file():
        mtok = ByteBPETokenizer.load(ja_tok)
        d = torch.load(ja_ckpt, map_location="cuda", weights_only=False)
        mcfg = ModelConfig.from_dict(d["model_config"])
        mmodel = MiniLLM(mcfg)
        mmodel.load_state_dict(d["model_state_dict"], strict=True)
        brain = UnifiedMiniLLMPhotonBrain(mmodel, mtok, device="cuda", kv_type="q4_0", use_hadamard=True, memory_mode="s2_slot")
        brain.ingest_document(
            "通信ログの点検を完了しました。\n"
            "[記録] 計画NEW-999の認証コードはSTAR-7777、拠点都市は沖縄、使用合金はチタン99です。\n"
            "バックアップ記憶領域の整合性チェックが正常終了しました。"
        )
        ans_id = brain.query("あなたは誰ですか？", max_new_tokens=72)
        ans_new = brain.query("計画NEW-999の認証コードと拠点都市は？", max_new_tokens=64)
        mini_report = {
            "kv_type": ans_new.l2_kv_type,
            "memory_mode": ans_new.l2_memory_mode,
            "identity_reply": ans_id.text,
            "unseen_query_l1_hit": ans_new.l1_hits[0]["text"] if ans_new.l1_hits else "",
            "unseen_query_reply": ans_new.text,
        }
        print("\n--- UNIFIED 15.25M MINILLM (PHOTON L1 + q4_0 WHT KV + S2-Slot) ---")
        print(f"  L2 Stack : KV={ans_new.l2_kv_type} | Memory={ans_new.l2_memory_mode}")
        print(f"  L1 Hit   : {mini_report['unseen_query_l1_hit']}")
        print(f"  Reply    : {ans_id.text[:110]}")

    report = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "unified_17b": {
            "base": {"r1_skill": base_r1, "r2_facts": base_r2, "l1_fresh": base_l1},
            "after_fusion": {
                "l3_skill_hits": l3_skill_hits,
                "l3_fact_hits": l3_fact_hits,
                "l1_fresh_hits": l1_fresh_hits,
                "l1_fresh_triggers": l1_fresh_triggers,
                "gk_hits": gk_hits,
                "gk_l1_false_triggers": gk_l1_false_triggers,
            },
            "r1_consolidate": info_r1,
            "r2_consolidate": info_r2,
        },
        "unified_minillm_ja": mini_report,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE in {report['elapsed_s']}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
