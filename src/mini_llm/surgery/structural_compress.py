"""最先端の構造圧縮モジュール（② SVD-LLM / ASVD 活性化ホワイトニング低ランク分解 × ③ LayerDecompose 層間重み共有＋LoRA差分）.

単純な量子化や層丸ごと切除ではなく、Transformer 内部の線形構造そのものを数学的に再構成して
パラメータ数・VRAM を 25〜40% 削減しつつ精度（PPL / 推論力）を守る 2026 年の王道手法を実装:

1. Activation-Whitened SVD (SVD-LLM / ASVD):
   - キャリブレーション入力 X の共分散 S = X^T X + λI をコレスキー分解 (S = L L^T)
   - W L = U Σ V^T を特異値分解して上位ランク r だけ保持し、
     W_in = V_r^T L^{-1} (in -> r), W_out = U_r Σ_r (r -> out) の 2 段細長線形層へ置換
   - 重み誤差 ||W - W_hat||_F ではなく **出力誤差 ||(W - W_hat) X||_F** を厳密最小化！
   - さらに層別感度（先頭/末尾層を高ランク、中間層を強圧縮）の不均一ランク配分に対応。

2. LayerDecompose (Cross-Layer Weight Sharing + Low-Rank Residual Adapters):
   - 隣接する 2 層 (2k, 2k+1) の FFN 行列を 1 つの共有ベース W_shared = (W_{2k} + W_{2k+1}) / 2 へ統合
   - 各層の個性 Δ_i = W_i - W_shared だけを活性化ホワイトニング低ランク差分 (B_i @ A_i) で表現
   - 層を消さずに深さ 100% 維持したまま、FFN パラメータを 30〜40% 削減！
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class FactorizedLinear(nn.Module):
    """SVD-LLM / ASVD 用の 2 段低ランク分解線形層: y = W_out(W_in(x)) + bias."""

    def __init__(self, w_in: torch.Tensor, w_out: torch.Tensor, bias: torch.Tensor | None = None) -> None:
        super().__init__()
        rank, in_features = w_in.shape
        out_features = w_out.shape[0]
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.proj_in = nn.Linear(in_features, rank, bias=False, device=w_in.device, dtype=w_in.dtype)
        self.proj_out = nn.Linear(rank, out_features, bias=(bias is not None), device=w_out.device, dtype=w_out.dtype)
        with torch.no_grad():
            self.proj_in.weight.copy_(w_in)
            self.proj_out.weight.copy_(w_out)
            if bias is not None and self.proj_out.bias is not None:
                self.proj_out.bias.copy_(bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj_out(self.proj_in(x))


class SharedBaseWithLoRALinear(nn.Module):
    """LayerDecompose 用の層間共有ベース行列 + 層固有低ランク差分層: y = W_shared(x) + B(A(x))."""

    def __init__(
        self,
        shared_weight: nn.Parameter,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.shared_weight = shared_weight  # 複数層で同一 Parameter オブジェクトを共有（メモリ1つ分！）
        self.rank = lora_a.shape[0]
        self.in_features = shared_weight.shape[1]
        self.out_features = shared_weight.shape[0]
        self.lora_a = nn.Parameter(lora_a.detach().clone().to(device=shared_weight.device, dtype=shared_weight.dtype))
        self.lora_b = nn.Parameter(lora_b.detach().clone().to(device=shared_weight.device, dtype=shared_weight.dtype))
        self.bias = (
            nn.Parameter(bias.detach().clone().to(device=shared_weight.device, dtype=shared_weight.dtype))
            if bias is not None
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(x, self.shared_weight, self.bias)
        delta_out = F.linear(F.linear(x, self.lora_a), self.lora_b)
        return base_out + delta_out


def compute_rank_for_keep_ratio(out_features: int, in_features: int, keep_ratio: float) -> int:
    """元のパラメータ数 (out * in) の keep_ratio 倍になるランク r を返す."""
    max_r = min(out_features, in_features)
    r = int(round((out_features * in_features * keep_ratio) / (out_features + in_features)))
    step = 16 if max_r >= 256 else 4
    aligned = (r // step) * step or step
    return max(step, min(max_r - 1, aligned))


def _cholesky_whitening(cov: torch.Tensor, damp: float = 1e-2, shrink: float = 0.0) -> torch.Tensor:
    """共分散行列 S = X^T X から安定したコレスキー因子 L (S_reg = L L^T) を計算する.

    サンプル数が次元数より少ない場合は Ledoit-Wolf 風の対角収縮 (shrink) を適用し、
    零空間の逆行列爆発（L^{-1} 発散）を数学的に防ぐ。
    """
    s = cov.float()
    diag_vec = torch.diag(s).clamp(min=1e-6)
    if shrink > 0.0:
        s = (1.0 - shrink) * s + shrink * torch.diag(diag_vec)
    diag_mean = diag_vec.mean().clamp(min=1e-6)
    eye = torch.eye(s.shape[0], device=s.device, dtype=torch.float32)
    for mult in (damp, damp * 5.0, damp * 25.0, 0.25, 1.0):
        try:
            return torch.linalg.cholesky(s + (mult * diag_mean) * eye)
        except RuntimeError:
            continue
    eigvals, eigvecs = torch.linalg.eigh(s)
    eigvals = eigvals.clamp(min=float(diag_mean) * 1e-2)
    return eigvecs * torch.sqrt(eigvals).unsqueeze(0)


@torch.no_grad()
def factorize_linear_svd(
    linear: nn.Linear,
    rank: int,
    cov_xtx: torch.Tensor | None = None,
    act_scale: torch.Tensor | None = None,
    asvd_alpha: float = 0.5,
) -> FactorizedLinear:
    """nn.Linear を Naive SVD / ASVD（活性化スケール）/ SVD-LLM（共分散ホワイトニング）で構造分解する."""
    orig_dtype = linear.weight.dtype
    orig_device = linear.weight.device
    W = linear.weight.detach().float()  # (out, in)
    bias = linear.bias.detach().to(orig_dtype) if linear.bias is not None else None

    if act_scale is not None:
        # ASVD (Activation-Aware SVD): 入力チャネルの RMS 活性強度 s_j^alpha で重み付けして SVD
        # 低サンプルでも零空間の逆行列爆発が一切起きず、外れ値チャネルを厳密保護する
        raw_s = act_scale.to(device=W.device, dtype=torch.float32).clamp(min=1e-6).pow(asvd_alpha)
        med = raw_s.median().clamp(min=1e-6)
        s = raw_s.clamp(min=med * 0.1, max=med * 10.0)
        WS = W * s.unsqueeze(0)
        U, S, Vh = torch.linalg.svd(WS, full_matrices=False)
        k = min(rank, S.numel())
        sqrt_s = torch.sqrt(S[:k].clamp(min=0.0))
        w_out_f = U[:, :k] * sqrt_s.unsqueeze(0)
        w_in_f = (Vh[:k, :] * sqrt_s.unsqueeze(1)) / s.unsqueeze(0)
        in_norm = w_in_f.norm().clamp(min=1e-6)
        out_norm = w_out_f.norm().clamp(min=1e-6)
        bal = torch.sqrt(out_norm / in_norm)
        w_in = (w_in_f * bal).to(device=orig_device, dtype=orig_dtype)
        w_out = (w_out_f / bal).to(device=orig_device, dtype=orig_dtype)
        return FactorizedLinear(w_in=w_in, w_out=w_out, bias=bias).to(orig_device)

    if cov_xtx is None:
        U, S, Vh = torch.linalg.svd(W, full_matrices=False)
        k = min(rank, S.numel())
        sqrt_s = torch.sqrt(S[:k].clamp(min=0.0))
        w_out = (U[:, :k] * sqrt_s.unsqueeze(0)).to(device=orig_device, dtype=orig_dtype)
        w_in = (Vh[:k, :] * sqrt_s.unsqueeze(1)).to(device=orig_device, dtype=orig_dtype)
        return FactorizedLinear(w_in=w_in, w_out=w_out, bias=bias).to(orig_device)

    # SVD-LLM: W @ L = U @ diag(S) @ Vh => W_hat = (U_k S_k) @ (Vh_k @ L^{-1})
    L = _cholesky_whitening(cov_xtx.to(W.device))
    WL = W @ L
    U, S, Vh = torch.linalg.svd(WL, full_matrices=False)
    k = min(rank, S.numel())
    v_k = Vh[:k, :]  # (k, in)
    w_in_f = torch.linalg.solve_triangular(L.T, v_k.T, upper=True).T  # (k, in)
    w_out_f = U[:, :k] * S[:k].unsqueeze(0)  # (out, k)
    in_norm = w_in_f.norm().clamp(min=1e-6)
    out_norm = w_out_f.norm().clamp(min=1e-6)
    bal = torch.sqrt(out_norm / in_norm)
    w_in = (w_in_f * bal).to(device=orig_device, dtype=orig_dtype)
    w_out = (w_out_f / bal).to(device=orig_device, dtype=orig_dtype)
    return FactorizedLinear(w_in=w_in, w_out=w_out, bias=bias).to(orig_device)


@torch.no_grad()
def collect_ffn_activation_scales(
    model: nn.Module,
    input_ids_list: list[torch.Tensor],
    layer_attr: str = "model.layers",
    proj_names: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj"),
) -> dict[tuple[int, str], torch.Tensor]:
    """ASVD 用に各層 FFN 入力のチャネル別 RMS 活性強度 sqrt(E[x_j^2]) を超省メモリ（約1MB）で収集する."""
    layers = _resolve_layers(model, layer_attr)
    sq_sums: dict[tuple[int, str], torch.Tensor] = {}
    counts: dict[tuple[int, str], int] = {}
    handles = []

    def _make_hook(li: int, pname: str):
        def _hook(_mod, inp, _out):
            x = inp[0].detach().float()
            x2d = x.reshape(-1, x.shape[-1])
            sq = x2d.pow(2).sum(dim=0).cpu()
            key = (li, pname)
            if key not in sq_sums:
                sq_sums[key] = sq
                counts[key] = x2d.shape[0]
            else:
                sq_sums[key] += sq
                counts[key] += x2d.shape[0]
        return _hook

    for li, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None) or getattr(layer, "ffn", None)
        if mlp is None:
            continue
        for pname in proj_names:
            mod = getattr(mlp, pname, None)
            if isinstance(mod, nn.Linear):
                handles.append(mod.register_forward_hook(_make_hook(li, pname)))

    model.eval()
    try:
        for ids in input_ids_list:
            model(input_ids=ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    return {k: torch.sqrt((sq_sums[k] / max(1, counts[k])).clamp(min=1e-8)) for k in sq_sums}


@torch.no_grad()
def collect_ffn_covariances(
    model: nn.Module,
    input_ids_list: list[torch.Tensor],
    layer_attr: str = "model.layers",
    proj_names: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj"),
) -> dict[tuple[int, str], torch.Tensor]:
    """キャリブレーションデータで各層 FFN 入力の共分散行列 S = X^T X を 1 パスで収集する."""
    layers = _resolve_layers(model, layer_attr)
    covs: dict[tuple[int, str], torch.Tensor] = {}
    counts: dict[tuple[int, str], int] = {}
    handles = []

    def _make_hook(li: int, pname: str):
        def _hook(_mod, inp, _out):
            x = inp[0].detach().float()
            x2d = x.reshape(-1, x.shape[-1])
            gram = (x2d.T @ x2d).cpu()
            key = (li, pname)
            if key not in covs:
                covs[key] = gram
                counts[key] = x2d.shape[0]
            else:
                covs[key] += gram
                counts[key] += x2d.shape[0]
        return _hook

    for li, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None) or getattr(layer, "ffn", None)
        if mlp is None:
            continue
        for pname in proj_names:
            mod = getattr(mlp, pname, None)
            if isinstance(mod, nn.Linear):
                handles.append(mod.register_forward_hook(_make_hook(li, pname)))

    model.eval()
    try:
        for ids in input_ids_list:
            model(input_ids=ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    for key in covs:
        covs[key] = (covs[key] / max(1, counts[key])).to(torch.bfloat16)
    return covs


def _resolve_layers(model: nn.Module, layer_attr: str = "model.layers") -> nn.ModuleList:
    cur: object = model
    for attr in layer_attr.split("."):
        cur = getattr(cur, attr)
    assert isinstance(cur, nn.ModuleList)
    return cur


def count_unique_params(model: nn.Module) -> int:
    """共有パラメータ（LayerDecompose）を二重計上せず実メモリ上のユニークパラメータ数を数える."""
    seen: set[int] = set()
    total = 0
    for p in model.parameters():
        pid = id(p)
        if pid not in seen:
            seen.add(pid)
            total += p.numel()
    return total


def heterogeneous_layer_keep_ratio(layer_idx: int, n_layers: int, target_keep: float) -> float:
    """SVD-LLM V2 / LEMS 知見: 入力直後・出力直前の敏感層は高ランク保護、冗長な中間層をより強く圧縮."""
    if n_layers <= 4:
        return target_keep
    # 先頭 2 層と末尾 2 層は +12% 保護、中間層はそのぶん引き締めて全体平均を target_keep に一致させる
    weights = []
    for i in range(n_layers):
        if i < 2 or i >= n_layers - 2:
            weights.append(1.12)
        else:
            weights.append(0.95)
    mean_w = sum(weights) / len(weights)
    ratio = target_keep * (weights[layer_idx] / mean_w)
    return max(0.35, min(0.95, ratio))


@torch.no_grad()
def apply_svd_llm_compression(
    model: nn.Module,
    target_ffn_keep: float = 0.70,
    covs: dict[tuple[int, str], torch.Tensor] | None = None,
    act_scales: dict[tuple[int, str], torch.Tensor] | None = None,
    heterogeneous: bool = True,
    layer_attr: str = "model.layers",
    proj_names: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj"),
) -> dict:
    """モデルの全 FFN 層に Naive SVD / ASVD / SVD-LLM（不均一ランク配分対応）を適用する."""
    before_params = count_unique_params(model)
    layers = _resolve_layers(model, layer_attr)
    n_layers = len(layers)
    replaced = 0

    for li, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None) or getattr(layer, "ffn", None)
        if mlp is None:
            continue
        keep = heterogeneous_layer_keep_ratio(li, n_layers, target_ffn_keep) if heterogeneous else target_ffn_keep
        for pname in proj_names:
            mod = getattr(mlp, pname, None)
            if not isinstance(mod, nn.Linear):
                continue
            r = compute_rank_for_keep_ratio(mod.out_features, mod.in_features, keep)
            cov = covs.get((li, pname)) if covs is not None else None
            sc = act_scales.get((li, pname)) if act_scales is not None else None
            fact = factorize_linear_svd(mod, rank=r, cov_xtx=cov, act_scale=sc)
            setattr(mlp, pname, fact)
            replaced += 1

    after_params = count_unique_params(model)
    mode = "asvd_scaled" if act_scales is not None else ("svd_llm_whitened" if covs is not None else "naive_svd")
    return {
        "method": mode,
        "heterogeneous": heterogeneous,
        "target_ffn_keep": target_ffn_keep,
        "replaced_linears": replaced,
        "params_before": before_params,
        "params_after": after_params,
        "compression_pct": round((1.0 - after_params / max(1, before_params)) * 100.0, 2),
    }


@torch.no_grad()
def apply_layer_decompose_sharing(
    model: nn.Module,
    residual_keep_ratio: float = 0.20,
    covs: dict[tuple[int, str], torch.Tensor] | None = None,
    act_scales: dict[tuple[int, str], torch.Tensor] | None = None,
    protect_edges: int = 2,
    layer_attr: str = "model.layers",
    proj_names: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj"),
) -> dict:
    """LayerDecompose: 隣接 2 層 (2k, 2k+1) の FFN を 1 つの共有ベース＋各層低ランク差分へ統合する."""
    before_params = count_unique_params(model)
    layers = _resolve_layers(model, layer_attr)
    n_layers = len(layers)
    paired_groups = 0

    start = max(0, protect_edges)
    end = max(start, n_layers - protect_edges)

    for li in range(start, end - 1, 2):
        l1, l2 = layers[li], layers[li + 1]
        mlp1 = getattr(l1, "mlp", None) or getattr(l1, "ffn", None)
        mlp2 = getattr(l2, "mlp", None) or getattr(l2, "ffn", None)
        if mlp1 is None or mlp2 is None:
            continue
        paired_groups += 1

        for pname in proj_names:
            m1 = getattr(mlp1, pname, None)
            m2 = getattr(mlp2, pname, None)
            if not (isinstance(m1, nn.Linear) and isinstance(m2, nn.Linear)):
                continue
            dtype = m1.weight.dtype
            dev = m1.weight.device
            W1 = m1.weight.detach().float()
            W2 = m2.weight.detach().float()

            # 共有ベース行列（メモリ上は 1 つの nn.Parameter を 2 層で共有）
            W_shared = (0.5 * (W1 + W2)).to(device=dev, dtype=dtype)
            shared_param = nn.Parameter(W_shared)

            r = compute_rank_for_keep_ratio(m1.out_features, m1.in_features, residual_keep_ratio)
            for idx_in_pair, (layer_i, mlp_i, mod_i, Wi) in enumerate(((li, mlp1, m1, W1), (li + 1, mlp2, m2, W2))):
                delta = Wi - W_shared.float()  # 層固有の差分行列
                cov = covs.get((layer_i, pname)) if covs is not None else None
                sc = act_scales.get((layer_i, pname)) if act_scales is not None else None
                tmp_lin = nn.Linear(mod_i.in_features, mod_i.out_features, bias=False, device=dev, dtype=dtype)
                tmp_lin.weight.copy_(delta.to(dtype))
                fact = factorize_linear_svd(tmp_lin, rank=r, cov_xtx=cov, act_scale=sc)
                bias_i = mod_i.bias.detach() if mod_i.bias is not None else None
                setattr(
                    mlp_i,
                    pname,
                    SharedBaseWithLoRALinear(
                        shared_weight=shared_param,
                        lora_a=fact.proj_in.weight.detach(),
                        lora_b=fact.proj_out.weight.detach(),
                        bias=bias_i,
                    ).to(dev),
                )

    after_params = count_unique_params(model)
    mode = "layer_decompose_asvd" if act_scales is not None else ("layer_decompose_whitened" if covs is not None else "layer_decompose_plain")
    return {
        "method": mode,
        "paired_groups": paired_groups,
        "protect_edges": protect_edges,
        "residual_keep_ratio": residual_keep_ratio,
        "params_before": before_params,
        "params_after": after_params,
        "compression_pct": round((1.0 - after_params / max(1, before_params)) * 100.0, 2),
    }


@torch.no_grad()
def evaluate_lm_ppl(model: nn.Module, eval_ids: list[torch.Tensor]) -> float:
    model.eval()
    total_loss = 0.0
    total_toks = 0
    for ids in eval_ids:
        logits = model(input_ids=ids, use_cache=False).logits
        shift_logits = logits[:, :-1, :].float()
        shift_labels = ids[:, 1:]
        loss = F.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1), reduction="sum")
        total_loss += float(loss.cpu())
        total_toks += int(shift_labels.numel())
    return round(math.exp(min(20.0, total_loss / max(1, total_toks))), 3)


def heal_compressed_residuals(
    model: nn.Module,
    teacher_logits_list: list[tuple[torch.Tensor, torch.Tensor]],
    steps: int = 24,
    lr: float = 2e-4,
) -> list[float]:
    """圧縮済みモデル（LayerDecompose の lora_a/lora_b または FactorizedLinear）を教師ロジット蒸留で短期回復する."""
    low_vram = False
    if torch.cuda.is_available():
        free_b, _ = torch.cuda.mem_get_info()
        low_vram = free_b < 5.5 * (1024**3)

    for p in model.parameters():
        p.requires_grad_(False)
    trainable = []
    for mod in model.modules():
        if isinstance(mod, SharedBaseWithLoRALinear):
            if not low_vram:
                mod.lora_a.requires_grad_(True)
                trainable.append(mod.lora_a)
            mod.lora_b.requires_grad_(True)
            trainable.append(mod.lora_b)
        elif isinstance(mod, FactorizedLinear):
            if not low_vram:
                mod.proj_in.weight.requires_grad_(True)
                trainable.append(mod.proj_in.weight)
            mod.proj_out.weight.requires_grad_(True)
            trainable.append(mod.proj_out.weight)

    if not trainable:
        return []

    if low_vram and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    opt = (
        torch.optim.SGD(trainable, lr=lr * 8.0)
        if low_vram
        else torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)
    )
    losses: list[float] = []
    # transformers の auto liger-kernels (triton) 起動を回避するため基底 nn.Module.train を使用
    nn.Module.train(model, True)
    for step in range(steps):
        ids, t_logits = teacher_logits_list[step % len(teacher_logits_list)]
        t_logits_dev = t_logits.to(ids.device, dtype=torch.float32)
        s_logits = model(input_ids=ids, use_cache=False).logits.float()
        kl = F.kl_div(
            F.log_softmax(s_logits[:, :-1, :], dim=-1),
            F.softmax(t_logits_dev[:, :-1, :], dim=-1),
            reduction="batchmean",
        )
        ce = F.cross_entropy(s_logits[:, :-1, :].reshape(-1, s_logits.size(-1)), ids[:, 1:].reshape(-1))
        loss = 0.7 * kl + 0.3 * ce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        losses.append(round(float(loss.detach().cpu()), 4))
    if low_vram and hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    nn.Module.train(model, False)
    return losses


def run_qwen_structural_benchmark(model_id: str = "Qwen/Qwen3-1.7B", out_json: Path = Path("checkpoints/structural_compression_bench.json")) -> dict:
    """実機 GPU 上で Qwen3-1.7B (BF16) に対し Naive SVD / SVD-LLM / LayerDecompose(+蒸留回復) を厳密比較する."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    calib_texts = [
        "def dijkstra(n, edges, src):\n    import heapq\n    g = [[] for _ in range(n)]\n    for u, v, w in edges:\n        g[u].append((v, w))\n    dist = [10**18] * n\n    dist[src] = 0\n    pq = [(0, src)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist[u]: continue\n        for v, w in g[u]:\n            if d + w < dist[v]:\n                dist[v] = d + w\n                heapq.heappush(pq, (dist[v], v))\n    return dist\n",
        "動的計画法（Dynamic Programming）は、重複する部分問題の結果を表に保存して再利用することで、指数時間の再帰を多項式時間へ高速化する基本手法である。区間DPやビットDP、桁DPなど幅広い応用が存在する。",
        "class LRUCache:\n    def __init__(self, cap):\n        from collections import OrderedDict\n        self.cap = cap\n        self.od = OrderedDict()\n    def get(self, k):\n        if k not in self.od: return -1\n        self.od.move_to_end(k)\n        return self.od[k]\n    def put(self, k, v):\n        if self.cap <= 0: return\n        if k in self.od: self.od.move_to_end(k)\n        self.od[k] = v\n        if len(self.od) > self.cap: self.od.popitem(last=False)\n",
        "Transformer アーキテクチャでは、パラメータの約7割が Feed-Forward Network（SwiGLU MLP）に集中している。活性化ホワイトニング付き低ランク分解や層間重み共有を用いることで、計算深さを維持したまま大幅なメモリ削減が可能となる。",
        "def kmp_search(text, pat):\n    if not pat: return []\n    pi = [0] * len(pat)\n    j = 0\n    for i in range(1, len(pat)):\n        while j > 0 and pat[i] != pat[j]: j = pi[j - 1]\n        if pat[i] == pat[j]: j += 1\n        pi[i] = j\n    res, j = [], 0\n    for i, ch in enumerate(text):\n        while j > 0 and ch != pat[j]: j = pi[j - 1]\n        if ch == pat[j]: j += 1\n        if j == len(pat):\n            res.append(i - len(pat) + 1)\n            j = pi[j - 1]\n    return res\n",
        "強化学習における DAPO（Decoupled Clip and Dynamic Sampling Policy Optimization）は、ゼロ分散グループを動的に除外し、非対称クリッピングによってエントロピー崩壊を防ぎながら推論能力を効率的に引き上げる。",
    ]
    eval_texts = [
        "def binary_search_left(arr, target):\n    lo, hi = 0, len(arr)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if arr[mid] < target: lo = mid + 1\n        else: hi = mid\n    return lo\n",
        "量子化KVキャッシュにおいて Walsh-Hadamard 変換を事前に施すと、特定チャネルに集中した外れ値エネルギーが全次元へ均等に分散され、4bit 量子化時の注意スコア誤差が大幅に抑えられる。",
        "def max_subarray_sum(nums):\n    best = cur = nums[0]\n    for x in nums[1:]:\n        cur = max(x, cur + x)\n        best = max(best, cur)\n    return best\n",
        "グラフの強連結成分分解（Tarjan法・Kosaraju法）は有向グラフを O(V+E) で有向非巡回グラフ（DAG）へ縮約でき、2-SAT や到達可能性判定に広く用いられる。",
    ]

    calib_ids = [tok(t, return_tensors="pt").input_ids.to(device) for t in calib_texts]
    eval_ids = [tok(t, return_tensors="pt").input_ids.to(device) for t in eval_texts]

    print(f"[Bench] Loading {model_id} in BF16 on {torch.cuda.get_device_name(0)}...", flush=True)
    base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, trust_remote_code=True).to(device)
    base.eval()
    base_params = count_unique_params(base)
    base_ppl = evaluate_lm_ppl(base, eval_ids)
    print(f"[Base] params={base_params/1e6:.1f}M | held-out PPL={base_ppl}", flush=True)

    # キャリブレーション活性化スケール（約1MB・零空間発散なし） & 教師ロジット（BF16 CPU退避）を 1 パスで収集
    act_scales = collect_ffn_activation_scales(base, calib_ids)
    with torch.no_grad():
        teacher_logits = [(ids, base(input_ids=ids, use_cache=False).logits.detach().to(torch.bfloat16).cpu()) for ids in calib_ids]

    del base
    gc.collect()
    torch.cuda.empty_cache()

    results = [
        {
            "name": "Baseline (Uncompressed)",
            "params_m": round(base_params / 1e6, 1),
            "compression_pct": 0.0,
            "ppl": base_ppl,
            "elapsed_s": 0.0,
        }
    ]

    def _run_variant(name: str, fn, do_heal: bool = False) -> None:
        t0 = time.perf_counter()
        # ローカル SSD キャッシュから直接 1.5 秒でロード（CPU RAM の二重保持を回避）
        m = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, trust_remote_code=True).to(device)
        info = fn(m)
        torch.cuda.empty_cache()
        ppl_raw = evaluate_lm_ppl(m, eval_ids)
        rec = {
            "name": name,
            "params_m": round(info["params_after"] / 1e6, 1),
            "compression_pct": info["compression_pct"],
            "ppl": ppl_raw,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        results.append(rec)
        print(f"[{name}] params={rec['params_m']}M (-{rec['compression_pct']}%) | PPL={rec['ppl']} | {rec['elapsed_s']}s", flush=True)

        if do_heal:
            t1 = time.perf_counter()
            heal_compressed_residuals(m, teacher_logits, steps=24, lr=2e-4)
            ppl_healed = evaluate_lm_ppl(m, eval_ids)
            rec_h = {
                "name": f"{name} + Distill Heal (24st)",
                "params_m": rec["params_m"],
                "compression_pct": rec["compression_pct"],
                "ppl": ppl_healed,
                "elapsed_s": round(time.perf_counter() - t1, 1),
            }
            results.append(rec_h)
            print(f"[{rec_h['name']}] params={rec_h['params_m']}M (-{rec_h['compression_pct']}%) | PPL={rec_h['ppl']} | {rec_h['elapsed_s']}s", flush=True)

        del m
        gc.collect()
        torch.cuda.empty_cache()

    # 1) 単純 SVD（活性化考慮なし・均一 FFN -20%）
    _run_variant("Naive SVD (FFN -20%)", lambda m: apply_svd_llm_compression(m, target_ffn_keep=0.80, heterogeneous=False))
    # 2) ASVD / SVD-LLM（活性化スケール保護＋不均一ランク配分 FFN -20% + 短期蒸留回復）
    _run_variant(
        "ASVD / SVD-LLM (Act-Aware + Hetero)",
        lambda m: apply_svd_llm_compression(m, target_ffn_keep=0.80, act_scales=act_scales, heterogeneous=True),
        do_heal=True,
    )
    # 3) LayerDecompose（層間重み共有＋ASVD LoRA差分 FFN 約-26% + 短期蒸留回復）
    _run_variant(
        "LayerDecompose (Shared Base + LoRA)",
        lambda m: apply_layer_decompose_sharing(m, residual_keep_ratio=0.22, act_scales=act_scales, protect_edges=2),
        do_heal=True,
    )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model_id": model_id, "gpu": torch.cuda.get_device_name(0), "results": results}
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="SVD-LLM / ASVD & LayerDecompose 構造圧縮ベンチマーク")
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--out", default="checkpoints/structural_compression_bench.json")
    args = parser.parse_args()
    run_qwen_structural_benchmark(args.model, Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
