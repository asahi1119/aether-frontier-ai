"""Qwen3 分解・層重要度解析・冗長層切除・Titans 外科移植・回復学習 CLI（mini-llm-surgery）.

実行例:
    uv run mini-llm-surgery --model Qwen/Qwen3-1.7B --drop-layers 4 --graft-every 4 --heal-steps 60 --out-dir checkpoints/aether_qwen_titans
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

from mini_llm.dataset import load_corpus
from mini_llm.surgery.graft import (
    SurgeryReport,
    analyze_layer_importance,
    evaluate_causal_nll,
    graft_titans_layers,
    heal_grafted_model,
    prune_layers,
    save_grafted_model,
    select_layers_to_drop,
    set_titans_test_time_mode,
)


def _load_calibration_and_heal_texts(traces_path: Path, corpus_path: Path) -> tuple[list[str], list[str]]:
    """verified_traces.jsonl と日本語コーパスから校正用・回復学習用テキストを構築する."""
    texts: list[str] = []
    if traces_path.is_file():
        for line in traces_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                msgs = rec.get("messages", [])
                joined = "\n\n".join(f"{m.get('role', '')}: {m.get('content', '')}" for m in msgs if m.get("content"))
                if len(joined) >= 60:
                    texts.append(joined)
            except Exception:
                continue

    if corpus_path.is_file():
        raw = load_corpus(corpus_path)
        paras = [p.strip() for p in raw.split("\n\n") if len(p.strip()) >= 80]
        texts.extend(paras)

    if not texts:
        texts = [
            "TransformerのSelf-Attention機構は、Query・Key・Valueの内積から文脈の関連性を計算します。",
            "def fib_mod(n: int, mod: int = 10**9 + 7) -> int:\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, (a + b) % mod\n    return a",
        ]

    # 校正・評価用（先頭 8 本）と回復学習用（全体）
    calib = texts[: min(8, len(texts))]
    return calib, texts


@torch.no_grad()
def _quick_generate_bench(model, tokenizer, device: torch.device, prompt: str, max_new_tokens: int = 96) -> tuple[str, float]:
    model.eval()
    messages = [{"role": "user", "content": prompt}]
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        text = prompt

    inputs = tokenizer(text, return_tensors="pt").to(device)
    t0 = time.perf_counter()
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    elapsed = max(1e-6, time.perf_counter() - t0)
    new_ids = out[0][inputs["input_ids"].shape[1] :]
    tps = len(new_ids) / elapsed
    reply = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    return reply, tps


def run_surgery(args: argparse.Namespace) -> Path:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.perf_counter()
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else (args.device if args.device != "auto" else "cpu"))
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    print("=" * 78)
    print("Aether Model Surgery — Qwen3 分解・冗長層切除・Titans 外科移植エンジン")
    print(f"元モデル: {args.model} | デバイス: {device} ({dtype})")
    print("=" * 78)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, use_kernels=False).to(device)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
    model.eval()

    orig_layers = int(model.config.num_hidden_layers)
    orig_params = sum(p.numel() for p in model.parameters())
    print(f"[1/5] 読み込み完了: layers={orig_layers} | hidden={model.config.hidden_size} | params={orig_params:,}")

    calib_texts, train_texts = _load_calibration_and_heal_texts(Path(args.traces), Path(args.corpus))
    print(f"      校正テキスト={len(calib_texts)} 本 / 回復学習テキスト={len(train_texts)} 本")

    # 1. 改造前ベースライン計測
    nll_before = evaluate_causal_nll(model, tokenizer, calib_texts, device)
    sample_before, tps_before = _quick_generate_bench(model, tokenizer, device, args.prompt)
    print(f"[Baseline] NLL={nll_before:.4f} | 生成速度={tps_before:.1f} tok/s")
    print(f"           応答例: {sample_before[:120]!r}\n")

    # 2. 全層の Block Influence (重要度) 解析
    print("[2/5] 全層の Block Influence（重要度 = 1 - cos_sim）を解析中...")
    scores = analyze_layer_importance(
        model,
        tokenizer,
        calib_texts,
        device=device,
        protect_first=args.protect_first,
        protect_last=args.protect_last,
    )
    ranked = sorted(scores, key=lambda s: s.block_influence)
    print("  最も冗長な層 TOP 6（BI が小さい順）:")
    for s in ranked[:6]:
        tag = " [保護]" if s.protected else ""
        print(f"    Layer {s.layer_idx:2d}: BI={s.block_influence:.5f} (cos={s.cosine_sim:.5f}){tag}")

    # 3. 冗長層の外科切除
    drop_indices = select_layers_to_drop(scores, num_drop=args.drop_layers)
    print(f"\n[3/5] 冗長層を外科切除: {drop_indices} ({orig_layers}層 -> {orig_layers - len(drop_indices)}層)")
    prune_layers(model, drop_indices)
    nll_after_prune = evaluate_causal_nll(model, tokenizer, calib_texts, device)
    print(f"      切除直後 NLL={nll_after_prune:.4f} (変化: {nll_after_prune - nll_before:+.4f})")

    # 4. 自作 Titans NeuralMemory 層の外科移植（ゼロ初期化ゲート）
    print(f"\n[4/5] 自作 Titans NeuralMemory 層を {args.graft_every} 層ごとに外科移植中...")
    grafted_indices = graft_titans_layers(model, every_n=args.graft_every, d_mem=args.titans_dim)
    nll_after_graft = evaluate_causal_nll(model, tokenizer, calib_texts, device)
    final_params = sum(p.numel() for p in model.parameters())
    print(
        f"      移植先インデックス: {grafted_indices} ({len(grafted_indices)}層) | "
        f"移植直後 NLL={nll_after_graft:.4f} (ゼロ初期化ゲート差: {nll_after_graft - nll_after_prune:+.5f})"
    )
    print(f"      パラメータ変化: {orig_params:,} -> {final_params:,} ({(final_params - orig_params)/orig_params*100:+.1f}%)")

    # 5. 回復学習（Healing SFT）
    print(f"\n[5/5] 回復学習（Healing SFT: {args.heal_steps} ステップ、Titans層＋Norm集中学習）...")
    curve = heal_grafted_model(
        model,
        tokenizer,
        train_texts,
        device=device,
        steps=args.heal_steps,
        lr=args.heal_lr,
    )
    if curve:
        print(f"      学習ロス: Step 1={curve[0]:.4f} -> Step {len(curve)}={curve[-1]:.4f}")

    nll_after_heal = evaluate_causal_nll(model, tokenizer, calib_texts, device)
    set_titans_test_time_mode(model, enabled=True, reset=True)
    sample_after, tps_after = _quick_generate_bench(model, tokenizer, device, args.prompt)
    set_titans_test_time_mode(model, enabled=False, reset=True)

    print(f"[After Surgery+Heal] NLL={nll_after_heal:.4f} (切除直後比: {nll_after_heal - nll_after_prune:+.4f}) | 生成速度={tps_after:.1f} tok/s")
    print(f"                     応答例: {sample_after[:180]!r}\n")

    report = SurgeryReport(
        source_model=args.model,
        orig_layers=orig_layers,
        final_layers=int(model.config.num_hidden_layers),
        dropped_layers=drop_indices,
        grafted_layers=grafted_indices,
        orig_params=orig_params,
        final_params=final_params,
        nll_before=round(nll_before, 4),
        nll_after_prune=round(nll_after_prune, 4),
        nll_after_heal=round(nll_after_heal, 4),
        layer_scores=[asdict(s) for s in scores],
        elapsed_s=round(time.perf_counter() - t_start, 1),
    )

    out_path = save_grafted_model(model, tokenizer, args.out_dir, report)
    print(f"[Done] オリジナル改造モデルを保存しました: {out_path} ({report.elapsed_s}s)")
    print(f"       アプリで起動: uv run mini-llm-app --backend grafted --grafted-dir {out_path} --open")
    return out_path


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Qwen3 分解・冗長層切除・Titans 外科移植・回復学習ツール")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-1.7B", help="分解する元モデル（Hugging Face ID）")
    parser.add_argument("--out-dir", type=str, default="checkpoints/aether_qwen_titans", help="改造済みモデルの保存先")
    parser.add_argument("--drop-layers", type=int, default=2, help="切除する冗長層の数（非連続で安全選別）")
    parser.add_argument("--protect-first", type=int, default=2, help="保護する先頭層数")
    parser.add_argument("--protect-last", type=int, default=2, help="保護する末尾層数")
    parser.add_argument("--graft-every", type=int, default=4, help="何層ごとに自作 Titans NeuralMemory 層を移植するか")
    parser.add_argument("--titans-dim", type=int, default=128, help="移植する Titans Fast Weights の内部次元")
    parser.add_argument("--heal-steps", type=int, default=80, help="回復学習（Healing SFT）のステップ数")
    parser.add_argument("--heal-lr", type=float, default=8e-5, help="回復学習の学習率")
    parser.add_argument("--traces", type=str, default="data/distill/verified_traces.jsonl", help="検証済み蒸留データ")
    parser.add_argument("--corpus", type=str, default="data/sample_ja.txt", help="追加日本語テキスト")
    parser.add_argument("--prompt", type=str, default="自己注意（Self-Attention）の仕組みを3行でわかりやすく説明してください。")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()
    run_surgery(args)


if __name__ == "__main__":
    main()
