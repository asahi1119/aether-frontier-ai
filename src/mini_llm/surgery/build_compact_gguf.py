"""Aether-Qwen3.5-9B-v1 の LoRA 完全マージ → カスタム imatrix → 4GB級超小型 GGUF 生成パイプライン.

特徴:
1. キャッシュ済み Qwen/Qwen3.5-9B (BF16) へ Aether-Qwen3.5-9B-v1 LoRA をシャード単位で厳密マージ（低RAM・完全無劣化）
2. 単独スタンドアロン GGUF 化（外部 --lora 不要で高速・省メモリ）
3. コーディング＋日本語推論の独自キャリブレーション（ベンチ24問とは完全独立）で llama-imatrix を計測
4. PHOTON 流ハイブリッド量子化（DeltaNet の ssm_out・Attention・output.weight を高精度保護しつつ FFN を IQ4_XS / IQ3_M 圧縮）
5. 中間 BF16 ファイル（約36GB）を自動削除してディスク容量をクリーンに維持
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import math
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open

_DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}


def find_qwen35_9b_snapshot() -> Path:
    pattern = str(Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen3.5-9B" / "snapshots" / "*")
    matches = sorted(Path(p) for p in glob.glob(pattern) if (Path(p) / "model.safetensors.index.json").is_file())
    if not matches:
        raise FileNotFoundError(f"Qwen/Qwen3.5-9B のローカルキャッシュが見つかりません: {pattern}")
    return matches[-1]


def merge_lora_into_bf16_shards(
    base_snapshot: Path,
    lora_dir: Path,
    out_dir: Path,
) -> dict:
    """BF16 シャードごとに LoRA (W + (alpha/r) * B @ A) を CPU 上で無劣化マージする."""
    t0 = time.perf_counter()
    cfg = json.loads((lora_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    scale = alpha / r

    # LoRA テンソルをメモリへロード（約290MBのみ）
    lora_pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    raw_a: dict[str, torch.Tensor] = {}
    raw_b: dict[str, torch.Tensor] = {}
    with safe_open(str(lora_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.endswith(".lora_A.weight"):
                base_k = k.removeprefix("base_model.model.").removesuffix(".lora_A.weight") + ".weight"
                raw_a[base_k] = f.get_tensor(k)
            elif k.endswith(".lora_B.weight"):
                base_k = k.removeprefix("base_model.model.").removesuffix(".lora_B.weight") + ".weight"
                raw_b[base_k] = f.get_tensor(k)
    for base_k in raw_a:
        if base_k in raw_b:
            lora_pairs[base_k] = (raw_a[base_k], raw_b[base_k])

    out_dir.mkdir(parents=True, exist_ok=True)
    # 設定・トークナイザ・index ファイルをコピー
    for fname in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "model.safetensors.index.json",
        "generation_config.json",
    ):
        src = base_snapshot / fname
        if src.is_file():
            shutil.copy2(src, out_dir / fname)

    index = json.loads((base_snapshot / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shards = sorted(set(index["weight_map"].values()))
    merged_keys: set[str] = set()

    for idx, shard_name in enumerate(shards, 1):
        src_shard = base_snapshot / shard_name
        dst_shard = out_dir / shard_name
        print(f"[Merge {idx}/{len(shards)}] {shard_name} (64-bit streaming I/O) ...", flush=True)
        hits = 0
        with src_shard.open("rb") as in_f:
            orig_hlen = struct.unpack("<Q", in_f.read(8))[0]
            orig_header_bytes = in_f.read(orig_hlen)
            orig_header = json.loads(orig_header_bytes.decode("utf-8"))
            data_base = 8 + orig_hlen
            tensor_items = sorted(
                ((k, v) for k, v in orig_header.items() if k != "__metadata__"),
                key=lambda kv: kv[1]["data_offsets"][0],
            )
            tmp_dst = dst_shard.with_suffix(".tmp")
            with tmp_dst.open("wb") as out_f:
                out_f.write(struct.pack("<Q", len(orig_header_bytes)))
                out_f.write(orig_header_bytes)
                for i_k, (k, info) in enumerate(tensor_items):
                    start, end = info["data_offsets"]
                    nbytes = end - start
                    in_f.seek(data_base + start)
                    buf = bytearray(nbytes)
                    read_n = in_f.readinto(buf)
                    if read_n != nbytes:
                        raise IOError(f"Short read for {k}: {read_n} != {nbytes}")
                    if k in lora_pairs:
                        A, B = lora_pairs[k]
                        shape = tuple(info["shape"])
                        dtype_str = info["dtype"]
                        tdtype = torch.bfloat16 if dtype_str == "BF16" else (torch.float16 if dtype_str == "F16" else torch.float32)
                        t = torch.frombuffer(buf, dtype=tdtype).reshape(shape)
                        merged_f32 = torch.addmm(t.float(), B.float(), A.float(), alpha=scale)
                        out_t = merged_f32.to(tdtype).contiguous()
                        out_f.write(memoryview(out_t.view(torch.uint8).numpy()))
                        del t, merged_f32, out_t
                        merged_keys.add(k)
                        hits += 1
                    else:
                        out_f.write(buf)
                    del buf
                    if (i_k + 1) % 16 == 0:
                        out_f.flush()
                        gc.collect()
            tmp_dst.replace(dst_shard)
        print(f"  -> merged {hits} LoRA tensors into {shard_name}", flush=True)
        gc.collect()

    missing = sorted(set(lora_pairs.keys()) - merged_keys)
    if missing:
        raise RuntimeError(f"未マージの LoRA テンソルがあります ({len(missing)}): {missing[:5]}")

    elapsed = round(time.perf_counter() - t0, 1)
    print(f"[Merge Done] {len(merged_keys)}/{len(lora_pairs)} tensors merged in {elapsed}s", flush=True)
    return {"merged": len(merged_keys), "scale": scale, "elapsed_s": elapsed}


def build_aether_calib_corpus(out_path: Path) -> Path:
    """Held-out 24問とは完全独立な、コーディング＋日本語技術＋アルゴリズム思考用 imatrix キャリブレーション文書を作成."""
    sections: list[str] = []
    # 1. 日本語技術・推論テキスト
    sample_ja = Path("data/sample_ja.txt")
    if sample_ja.is_file():
        sections.append(sample_ja.read_text(encoding="utf-8", errors="replace"))

    # 2. ワークスペースの実コード（bench_qwen35_gguf.py 等のベンチマーク問題ファイルは厳密除外！）
    exclude = {"bench_qwen35_gguf.py", "benchmark.py", "evolve_azr_dapo.py", "evolve_v5_scale_local.py"}
    for p in sorted(Path("src/mini_llm").rglob("*.py")):
        if p.name in exclude or "bench" in p.name.lower():
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        sections.append(f"# File: {p.as_posix()}\n{txt[:6000]}")

    # 3. 汎用的な推論・日本語チャット・数学説明サンプル（ベンチと重複なし）
    sections.append(
        """
### アルゴリズム設計と計算量解析の原則
大規模な配列やグラフに対するアルゴリズムを設計する際は、まず入力サイズ N の上限から許容される時間計算量を見積もる。
N <= 10^5 であれば O(N log N) または O(N) が必要であり、二分探索、優先度付きキュー、セグメント木、Union-Find、スライドウィンドウ、単調スタックなどの基本データ構造を適切に組み合わせる。
エッジケースとして、空配列、要素数 1、負の数、重複要素、オーバーフロー、非連結グラフ、自己ループなどを常に検証する。

```python
from collections import deque

def topological_sort_kahn(n: int, edges: list[tuple[int, int]]) -> list[int]:
    adj = [[] for _ in range(n)]
    indeg = [0] * n
    for u, v in edges:
        adj[u].append(v)
        indeg[v] += 1
    q = deque(i for i in range(n) if indeg[i] == 0)
    order = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return order if len(order) == n else []
```

### ローカル LLM の量子化とハイブリッド状態空間モデル
Qwen3.5-9B は Gated DeltaNet（線形時間再帰状態空間層）と周期的な Full Attention 層を 3:1 で組み合わせたハイブリッド構造を持つ。
量子化においては、トークン予測の最終線形層（output.weight）や再帰状態を読み出す ssm_out、さらに Attention の値射影（attn_v）の感度が高く、
一方で総パラメータの過半数を占める SwiGLU FFN 層（ffn_gate / ffn_up / ffn_down）は Importance Matrix（活性化二乗平均）を活用することで 3〜4 bit 帯へ高効率に圧縮できる。
""".strip()
    )

    joined = "\n\n".join(sections)
    # llama-imatrix は 80〜120KB（約 25,000〜35,000 トークン = 50〜65 チャンク）が精度と速度のスイートスポット
    if len(joined) > 110_000:
        joined = joined[:110_000]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(joined, encoding="utf-8")
    print(f"[Calib] Built {out_path} ({len(joined):,} chars)", flush=True)
    return out_path


def _patch_pruned_qwen35_metadata(path: Path) -> None:
    """--prune-layers 32 で MTP 層を切除した後の recurrent_layers (33->32) を 0 バイト差分で整合化する."""
    with path.open("r+b") as f:
        head = f.read(16 * 1024 * 1024)
        rec_key = b"qwen35.attention.recurrent_layers"
        rec_prefix = struct.pack("<Q", len(rec_key)) + rec_key + struct.pack("<IIQ", 9, 7, 33)
        rec_idx = head.find(rec_prefix)
        if rec_idx == -1:
            return

        # general.name の長さを +1 バイトだけ伸ばし、recurrent_layers の -1 バイトと相殺して 0 バイト差分を保証
        name_prefix = struct.pack("<Q", 12) + b"general.name" + struct.pack("<I", 8)
        name_idx = head.find(name_prefix)
        if name_idx == -1:
            raise RuntimeError(f"general.name not found in {path.name}")
        len_pos = name_idx + len(name_prefix)
        old_name_len = struct.unpack("<Q", head[len_pos : len_pos + 8])[0]
        old_name_bytes = head[len_pos + 8 : len_pos + 8 + old_name_len]
        old_name_entry = name_prefix + struct.pack("<Q", old_name_len) + old_name_bytes
        target_len = old_name_len + 1
        base_label = b"Aether-Qwen3.5-9B"
        new_name_bytes = (base_label[:target_len]).ljust(target_len, b"_")
        new_name_entry = name_prefix + struct.pack("<Q", target_len) + new_name_bytes

        bools_33 = head[rec_idx + len(rec_prefix) : rec_idx + len(rec_prefix) + 33]
        old_rec = rec_prefix + bools_33
        new_rec = struct.pack("<Q", len(rec_key)) + rec_key + struct.pack("<IIQ", 9, 7, 32) + bools_33[:32]

        patched = head.replace(old_name_entry, new_name_entry, 1).replace(old_rec, new_rec, 1)
        if len(patched) != len(head):
            raise RuntimeError(f"GGUF header length mismatch: {len(patched)} != {len(head)}")
        f.seek(0)
        f.write(patched)
        print(f"[Patch OK] {path.name}: recurrent_layers 33->32, general.name={new_name_bytes.decode('ascii')} (0-byte delta)", flush=True)


def run_cmd(cmd: list[str], title: str) -> float:
    print(f"\n=== {title} ===", flush=True)
    print("CMD:", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, check=False)
    elapsed = round(time.perf_counter() - t0, 1)
    if proc.returncode != 0:
        raise RuntimeError(f"{title} failed with exit code {proc.returncode}")
    print(f"=== {title} DONE ({elapsed}s) ===", flush=True)
    return elapsed


def main() -> int:
    parser = argparse.ArgumentParser(description="Build standalone merged or unmerged-base Aether-Qwen3.5-9B-v1 compact GGUFs")
    parser.add_argument("--stage", choices=["merge_convert", "imatrix", "quantize", "unmerged_iq3m", "asym_q6k_down", "all"], default="all")
    parser.add_argument("--base-dir", default="checkpoints/Aether-Qwen3.5-9B-v1")
    parser.add_argument("--chunks", type=int, default=48, help="Number of 512-token chunks for imatrix")
    parser.add_argument("--ngl-imatrix", type=int, default=18, help="GPU offload layers for BF16 imatrix on 12GB VRAM")
    parser.add_argument("--keep-bf16", action="store_true", help="Do not delete temporary BF16 GGUF")
    args = parser.parse_args()

    root = Path(args.base_dir)
    gguf_dir = root / "gguf"
    gguf_dir.mkdir(parents=True, exist_ok=True)
    tmp_hf = root / "_tmp_merged_bf16"
    bf16_gguf = root / "_tmp_Aether-Qwen3.5-9B-v1-BF16.gguf"
    calib_txt = root / "aether_imatrix_calib.txt"
    imatrix_dat = root / "aether_imatrix.dat"

    out_iq4xs = gguf_dir / "Aether-Qwen3.5-9B-v1-AetherIQ4_XS.gguf"
    out_iq3m = gguf_dir / "Aether-Qwen3.5-9B-v1-AetherIQ3_M.gguf"
    out_base_iq3m = gguf_dir / "Base-Qwen3.5-9B-AetherIQ3_M.gguf"
    out_asym_q6k = gguf_dir / "Aether-Qwen3.5-9B-v1-AetherAsym4.6G.gguf"

    llama_dir = Path("tools/llama-cpp")

    if args.stage == "asym_q6k_down":
        # ① ffn_down=Q6_K 重点保護・非対称ハイブリッド量子化（約 4.6 GiB / 単独マージ済み）
        #   - 精度の崖 ffn_down + ssm_out + attn_v + output を Q6_K で死守
        #   - SiLU 入力側の ffn_gate / ffn_up を IQ3_XXS、token_embd を IQ3_S へ強圧縮して 4.6 GiB へ収める
        if not bf16_gguf.is_file():
            snap = find_qwen35_9b_snapshot()
            merge_lora_into_bf16_shards(snap, root / "lora_adapter", tmp_hf)
            run_cmd(
                [
                    sys.executable,
                    str(llama_dir / "convert_hf_to_gguf.py"),
                    str(tmp_hf),
                    "--outfile",
                    str(bf16_gguf),
                    "--outtype",
                    "bf16",
                ],
                "Convert Merged BF16 HF -> BF16 GGUF (for Asym Q6K-Down)",
            )
            shutil.rmtree(tmp_hf, ignore_errors=True)
            print(f"[Cleanup] Removed {tmp_hf}", flush=True)

        run_cmd(
            [
                str(llama_dir / "llama-quantize.exe"),
                "--imatrix",
                str(imatrix_dat),
                "--prune-layers",
                "32",
                "--override-kv",
                "qwen35.nextn_predict_layers=int:0",
                "--output-tensor-type",
                "q6_K",
                "--token-embedding-type",
                "iq3_s",
                "--tensor-type",
                "ffn_down=q6_K",
                "--tensor-type",
                "ffn_gate=iq3_xxs",
                "--tensor-type",
                "ffn_up=iq3_xxs",
                "--tensor-type",
                "ssm_out=q6_K",
                "--tensor-type",
                "attn_v=q6_K",
                "--tensor-type",
                "attn_output=q5_K",
                str(bf16_gguf),
                str(out_asym_q6k),
                "IQ3_M",
                "8",
            ],
            "Quantize Aether-Asym4.6G (ffn_down=Q6_K + ffn_gate/up=IQ3_XXS + DeltaNet=Q6_K)",
        )
        _patch_pruned_qwen35_metadata(out_asym_q6k)
        print(f"[Output] {out_asym_q6k.name}: {out_asym_q6k.stat().st_size / (1024**3):.2f} GiB", flush=True)
        if not args.keep_bf16 and bf16_gguf.is_file():
            bf16_gguf.unlink()
            print(f"[Cleanup] Deleted temporary {bf16_gguf.name}", flush=True)
        return 0

    if args.stage == "unmerged_iq3m":
        # 未マージ Base (BF16) -> 独自 imatrix + DeltaNet 保護 IQ3_M（後段で FP16 LoRA を分離適用する検証用）
        base_bf16 = root / "_tmp_Base-Qwen3.5-9B-BF16.gguf"
        if not base_bf16.is_file():
            snap = find_qwen35_9b_snapshot()
            run_cmd(
                [
                    sys.executable,
                    str(llama_dir / "convert_hf_to_gguf.py"),
                    str(snap),
                    "--outfile",
                    str(base_bf16),
                    "--outtype",
                    "bf16",
                ],
                "Convert Unmerged Base Qwen3.5-9B BF16 -> BF16 GGUF",
            )
        run_cmd(
            [
                str(llama_dir / "llama-quantize.exe"),
                "--imatrix",
                str(imatrix_dat),
                "--prune-layers",
                "32",
                "--override-kv",
                "qwen35.nextn_predict_layers=int:0",
                "--output-tensor-type",
                "q5_K",
                "--token-embedding-type",
                "iq3_s",
                "--tensor-type",
                "ssm_out=q6_K",
                "--tensor-type",
                "attn_v=q6_K",
                "--tensor-type",
                "attn_output=q5_K",
                str(base_bf16),
                str(out_base_iq3m),
                "IQ3_M",
                "8",
            ],
            "Quantize Unmerged Base IQ3_M (DeltaNet-Protected + Aether imatrix)",
        )
        _patch_pruned_qwen35_metadata(out_base_iq3m)
        print(f"[Output] {out_base_iq3m.name}: {out_base_iq3m.stat().st_size / (1024**3):.2f} GiB", flush=True)
        if not args.keep_bf16 and base_bf16.is_file():
            base_bf16.unlink()
            print(f"[Cleanup] Deleted temporary {base_bf16.name}", flush=True)
        return 0

    if args.stage in ("merge_convert", "all"):
        if not bf16_gguf.is_file():
            snap = find_qwen35_9b_snapshot()
            merge_lora_into_bf16_shards(snap, root / "lora_adapter", tmp_hf)
            run_cmd(
                [
                    sys.executable,
                    str(llama_dir / "convert_hf_to_gguf.py"),
                    str(tmp_hf),
                    "--outfile",
                    str(bf16_gguf),
                    "--outtype",
                    "bf16",
                ],
                "Convert Merged BF16 HF -> BF16 GGUF",
            )
            shutil.rmtree(tmp_hf, ignore_errors=True)
            print(f"[Cleanup] Removed {tmp_hf}", flush=True)
        else:
            print(f"[Skip] Using existing {bf16_gguf}", flush=True)

    if args.stage in ("imatrix", "all"):
        build_aether_calib_corpus(calib_txt)
        if not imatrix_dat.is_file():
            run_cmd(
                [
                    str(llama_dir / "llama-imatrix.exe"),
                    "-m",
                    str(bf16_gguf),
                    "-f",
                    str(calib_txt),
                    "-o",
                    str(imatrix_dat),
                    "--chunks",
                    str(args.chunks),
                    "-c",
                    "512",
                    "-ngl",
                    str(args.ngl_imatrix),
                    "-t",
                    "8",
                ],
                f"Generate Custom Aether imatrix ({args.chunks} chunks)",
            )
        else:
            print(f"[Skip] Using existing {imatrix_dat}", flush=True)

    if args.stage in ("quantize", "all"):
        # 1) Aether-IQ4_XS (約 4.7 GiB / 単独マージ済み):
        #    未使用 MTP 層 blk.32 を切除し、DeltaNet ssm_out + Attention V/O + output.weight を Q6_K 保護
        run_cmd(
            [
                str(llama_dir / "llama-quantize.exe"),
                "--imatrix",
                str(imatrix_dat),
                "--prune-layers",
                "32",
                "--override-kv",
                "qwen35.nextn_predict_layers=int:0",
                "--output-tensor-type",
                "q6_K",
                "--token-embedding-type",
                "iq4_xs",
                "--tensor-type",
                "ssm_out=q6_K",
                "--tensor-type",
                "attn_v=q6_K",
                "--tensor-type",
                "attn_output=q6_K",
                "--tensor-type",
                "ffn_down=iq4_xs",
                str(bf16_gguf),
                str(out_iq4xs),
                "IQ4_XS",
                "8",
            ],
            "Quantize Aether-IQ4_XS (DeltaNet-Protected + imatrix + MTP-Pruned)",
        )

        # 2) Aether-IQ3_M (約 4.0-4.1 GiB / 真の 4GB 級!):
        #    未使用 MTP 層 blk.32 を切除し、ssm_out/attn_v を Q6_K、output/attn_output を Q5_K 保護
        run_cmd(
            [
                str(llama_dir / "llama-quantize.exe"),
                "--imatrix",
                str(imatrix_dat),
                "--prune-layers",
                "32",
                "--override-kv",
                "qwen35.nextn_predict_layers=int:0",
                "--output-tensor-type",
                "q5_K",
                "--token-embedding-type",
                "iq3_s",
                "--tensor-type",
                "ssm_out=q6_K",
                "--tensor-type",
                "attn_v=q6_K",
                "--tensor-type",
                "attn_output=q5_K",
                str(bf16_gguf),
                str(out_iq3m),
                "IQ3_M",
                "8",
            ],
            "Quantize Aether-IQ3_M (4GB-Class DeltaNet-Protected + imatrix + MTP-Pruned)",
        )

        for p in (out_iq4xs, out_iq3m):
            if p.is_file():
                _patch_pruned_qwen35_metadata(p)
                print(f"[Output] {p.name}: {p.stat().st_size / (1024**3):.2f} GiB", flush=True)

        if not args.keep_bf16 and bf16_gguf.is_file():
            bf16_gguf.unlink()
            print(f"[Cleanup] Deleted temporary {bf16_gguf.name}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
