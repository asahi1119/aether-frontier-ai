"""学習済み MiniLLM と対話・文章生成を行う CLI（PHOTON KV 量子化 + 長文検索対応）.

実行例:
    uv run mini-llm-chat --checkpoint checkpoints/sample_ja/latest.pt --kv-type q4_0
    uv run mini-llm-chat --checkpoint checkpoints/sample_ja/latest.pt --prompt "ある晴れた日の午後、"
    uv run mini-llm-chat --checkpoint checkpoints/sample_ja/latest.pt --doc data/sample_ja.txt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from mini_llm.dataset import load_corpus
from mini_llm.kv_cache import KVCacheConfig
from mini_llm.model import MiniLLM, ModelConfig
from mini_llm.retrieval import DocumentIndex
from mini_llm.tokenizer import ByteBPETokenizer
from mini_llm.train import resolve_device


def load_model_and_tokenizer(
    checkpoint_path: str | Path,
    tokenizer_path: str | Path | None,
    device: torch.device,
) -> tuple[MiniLLM, ByteBPETokenizer]:
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.exists():
        raise FileNotFoundError(f"チェックポイントが見つかりません: {ckpt_file}")

    tok_file = Path(tokenizer_path) if tokenizer_path else ckpt_file.parent / "tokenizer.json"
    if not tok_file.exists():
        raise FileNotFoundError(f"tokenizer.json が見つかりません: {tok_file}")

    tokenizer = ByteBPETokenizer.load(tok_file)
    ckpt = torch.load(ckpt_file, map_location=device, weights_only=True)
    config = ModelConfig.from_dict(ckpt["model_config"])
    model = MiniLLM(config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, tokenizer


def generate_stream(
    model: MiniLLM,
    tokenizer: ByteBPETokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    kv_config: KVCacheConfig,
    use_neural_memory: bool = True,
    show_stats: bool = False,
) -> tuple[str, dict]:
    """マルチバイトUTF-8文字が途中で化けないように差分デコードでストリーミング出力する."""
    prompt_ids = tokenizer.encode(prompt)
    if not prompt_ids:
        prompt_ids = [tokenizer.bos_id]

    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated_ids: list[int] = []
    printed_text = ""
    cache_stats: dict = {}

    def on_token(token_id: int) -> None:
        nonlocal printed_text
        if token_id == tokenizer.eos_id:
            return
        generated_ids.append(token_id)
        decoded = tokenizer.decode(generated_ids)
        clean = decoded.rstrip("\ufffd")
        if len(clean) > len(printed_text):
            delta = clean[len(printed_text) :]
            print(delta, end="", flush=True)
            printed_text = clean

    print(prompt, end="", flush=True)
    model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        eos_token_id=tokenizer.eos_id,
        on_token=on_token,
        kv_config=kv_config,
        use_kv_cache=True,
        use_neural_memory=use_neural_memory,
        return_cache_stats=cache_stats,
    )
    final_decoded = tokenizer.decode(generated_ids)
    if len(final_decoded) > len(printed_text):
        print(final_decoded[len(printed_text) :], end="", flush=True)
    print()
    if show_stats:
        if "summary" in cache_stats:
            print(f"  [KV Cache] {cache_stats['summary']}", file=sys.stderr)
        if "neural_memory" in cache_stats:
            print(f"  [Titans]   {cache_stats['neural_memory']}", file=sys.stderr)
    print()
    return prompt + final_decoded, cache_stats


def interactive_loop(
    model: MiniLLM,
    tokenizer: ByteBPETokenizer,
    device: torch.device,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    kv_config: KVCacheConfig,
    use_neural_memory: bool = True,
    doc_index: DocumentIndex | None = None,
    exact_budget: int | None = None,
) -> None:
    print("=" * 68)
    print("MiniLLM 対話モード（PHOTON Edition）")
    print(f"KV設定: {kv_config.kv_type} | Hadamard回転={kv_config.use_hadamard} | Sink保護={kv_config.sink_tokens}")
    if doc_index is not None:
        print(f"参照文書: 読み込み済み（{len(doc_index.lines)} 行）— PHOTON Exact Window 有効")
    print("コマンド: /kv f16|q8_0|q4_0 | /temp <値> | /tokens <数> | /search <語> | /grep <語> | /quit")
    print("=" * 68)

    last_stats: dict = {}

    while True:
        try:
            prompt = input("\nプロンプト > ")
        except (EOFError, KeyboardInterrupt):
            print("\n終了します。")
            break

        stripped = prompt.strip()
        if not stripped:
            continue
        if stripped in {"/quit", "/exit", "exit", "quit"}:
            print("終了します。")
            break
        if stripped.startswith("/kv "):
            mode = stripped.split(maxsplit=1)[1].strip()
            try:
                kv_config = KVCacheConfig(
                    kv_type=mode,
                    use_hadamard=kv_config.use_hadamard,
                    sink_tokens=kv_config.sink_tokens,
                )
                print(f"KV キャッシュ設定を変更しました: {kv_config}")
            except ValueError as exc:
                print(exc)
            continue
        if stripped == "/stats":
            print(last_stats.get("summary", "まだ生成していません。"))
            continue
        if stripped.startswith("/search "):
            if doc_index is None:
                print("--doc で文書を指定すると検索できます。")
                continue
            q = stripped.split(maxsplit=1)[1]
            hits = doc_index.search(q, top_k=8)
            for h in hits:
                print(f"  [{h.line_no}] ({h.score:.3f}) {h.text}")
            continue
        if stripped.startswith("/grep "):
            if doc_index is None:
                print("--doc で文書を指定すると検索できます。")
                continue
            q = stripped.split(maxsplit=1)[1]
            hits = doc_index.grep(q, max_lines=10)
            if not hits:
                print("  一致する行がありません。")
            for h in hits:
                print(f"  [{h.line_no}] {h.text}")
            continue
        if stripped.startswith("/temp "):
            try:
                temperature = float(stripped.split(maxsplit=1)[1])
                print(f"temperature = {temperature}")
            except ValueError:
                print("数値を指定してください（例: /temp 0.7）")
            continue
        if stripped.startswith("/tokens "):
            try:
                max_new_tokens = int(stripped.split(maxsplit=1)[1])
                print(f"max_new_tokens = {max_new_tokens}")
            except ValueError:
                print("整数を指定してください（例: /tokens 150）")
            continue
        if stripped.startswith("/topk "):
            try:
                top_k = int(stripped.split(maxsplit=1)[1])
                print(f"top_k = {top_k}")
            except ValueError:
                print("整数を指定してください（例: /topk 40）")
            continue
        if stripped.startswith("/topp "):
            try:
                top_p = float(stripped.split(maxsplit=1)[1])
                print(f"top_p = {top_p}")
            except ValueError:
                print("小数を指定してください（例: /topp 0.9）")
            continue

        actual_prompt = prompt
        if doc_index is not None:
            budget = exact_budget or max(64, model.config.context_length - max_new_tokens - 16)
            actual_prompt, meta = doc_index.build_exact_context(prompt, token_budget=budget)
            print(f"[PHOTON Context] mode={meta['mode']} | lines={meta['kept_lines']}/{meta['total_lines']}")

        print("-" * 40)
        _, last_stats = generate_stream(
            model=model,
            tokenizer=tokenizer,
            prompt=actual_prompt,
            device=device,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            kv_config=kv_config,
            use_neural_memory=use_neural_memory,
            show_stats=True,
        )


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="学習済み MiniLLM で文章を生成します（PHOTON Edition）。")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/sample_ja/latest.pt",
        help="学習済みチェックポイント（.pt）のパス",
    )
    parser.add_argument("--tokenizer", type=str, default=None, help="tokenizer.json のパス")
    parser.add_argument("--prompt", type=str, default=None, help="1回だけ生成して終了する場合のプロンプト")
    parser.add_argument("--doc", type=str, default=None, help="PHOTON Exact Window で参照する長文テキスト")
    parser.add_argument("--exact-budget", type=int, default=None, help="Exact Window の最大トークン予算")
    parser.add_argument("--max-new-tokens", type=int, default=120, help="最大生成トークン数")
    parser.add_argument("--temperature", type=float, default=0.8, help="ランダム性（0で決定的）")
    parser.add_argument("--top-k", type=int, default=40, help="Top-K サンプリング")
    parser.add_argument("--top-p", type=float, default=0.9, help="Top-P (Nucleus) サンプリング")
    parser.add_argument("--kv-type", type=str, default="q4_0", choices=["f16", "q8_0", "q4_0"], help="KV キャッシュ量子化型")
    parser.add_argument("--no-hadamard", action="store_true", help="Walsh-Hadamard 回転を無効化（比較実験用）")
    parser.add_argument("--sink-tokens", type=int, default=4, help="高精度保護する先頭 Sink トークン数")
    parser.add_argument("--no-neural-memory", action="store_true", help="Titans 推論時重み記憶を無効化")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()

    device = resolve_device(args.device)
    model, tokenizer = load_model_and_tokenizer(args.checkpoint, args.tokenizer, device)
    kv_config = KVCacheConfig(
        kv_type=args.kv_type,
        use_hadamard=not args.no_hadamard,
        sink_tokens=args.sink_tokens,
    )
    doc_index = DocumentIndex(load_corpus(args.doc), tokenizer, model=model) if args.doc else None

    print(
        f"[Loaded] params={model.num_parameters():,} | vocab={tokenizer.vocab_size} | "
        f"context={model.config.context_length} | qk_norm={model.config.use_qk_norm} | "
        f"kv_heads={model.config.n_kv_heads}/{model.config.n_heads} | device={device}",
        file=sys.stderr,
    )

    if args.prompt is not None:
        actual_prompt = args.prompt
        if doc_index is not None:
            budget = args.exact_budget or max(64, model.config.context_length - args.max_new_tokens - 16)
            actual_prompt, meta = doc_index.build_exact_context(args.prompt, token_budget=budget)
            print(
                f"[PHOTON Context] mode={meta['mode']} | lines={meta['kept_lines']}/{meta['total_lines']}",
                file=sys.stderr,
            )
        generate_stream(
            model=model,
            tokenizer=tokenizer,
            prompt=actual_prompt,
            device=device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            kv_config=kv_config,
            use_neural_memory=not args.no_neural_memory,
            show_stats=True,
        )
    else:
        interactive_loop(
            model=model,
            tokenizer=tokenizer,
            device=device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            kv_config=kv_config,
            use_neural_memory=not args.no_neural_memory,
            doc_index=doc_index,
            exact_budget=args.exact_budget,
        )


if __name__ == "__main__":
    main()
