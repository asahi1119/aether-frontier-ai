"""Doc-to-LoRA / Text-to-LoRA 風・文書や指示から一瞬で LoRA 重みを生成するハイパーネットワーク.

Sakana AI の Doc-to-LoRA / Text-to-LoRA の考え方に基づき、
文書やタスク記述を 1 回の順伝播で各 Transformer 層の低ランク重み差分 ΔW = (alpha/r) * B @ A に
変換（コンパイル）して MiniLLM 本体へ着脱可能に差し込みます。

特徴:
- 本体モデルを書き換えずに forward hook で LoRA パッチを瞬時に装着・解除できる。
- 文書を固定個の潜在クエリ（Perceiver 風クロスアテンション）で集約するため、
  長さが異なる文書からでも一定サイズの LoRA 重みを高速生成できる。
- ゼロ近傍初期化により、学習開始直後でも本体モデルの出力を壊さない。
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from mini_llm.model import MiniLLM
from mini_llm.tokenizer import ByteBPETokenizer


@dataclass
class LayerLoRA:
    """1つの Linear 層に対する低ランク差分 ΔW = (scale) * (x @ A.T) @ B.T."""

    a: torch.Tensor  # (rank, in_features)
    b: torch.Tensor  # (out_features, rank)
    scale: float = 1.0


@dataclass
class LoRAPatch:
    """MiniLLM の複数層へ一括装着する LoRA 重みセット."""

    targets: dict[str, LayerLoRA]  # key 例: "blocks.0.attn.q_proj"
    rank: int
    alpha: float = 1.0
    label: str = ""

    def total_params(self) -> int:
        return sum(layer.a.numel() + layer.b.numel() for layer in self.targets.values())

    def flatten(self) -> torch.Tensor:
        """WeightSpaceVAE（Theta 風）へ渡すために全 LoRA 重みを 1 次元ベクトル化する."""
        parts: list[torch.Tensor] = []
        for name in sorted(self.targets.keys()):
            layer = self.targets[name]
            parts.append(layer.a.reshape(-1))
            parts.append(layer.b.reshape(-1))
        return torch.cat(parts, dim=0)

    def unflatten_like(self, flat: torch.Tensor, label: str = "") -> LoRAPatch:
        """1 次元ベクトルから同じ構造の LoRAPatch を復元する（勾配保持対応）."""
        new_targets: dict[str, LayerLoRA] = {}
        offset = 0
        for name in sorted(self.targets.keys()):
            ref = self.targets[name]
            n_a = ref.a.numel()
            n_b = ref.b.numel()
            a = flat[offset : offset + n_a].view_as(ref.a)
            offset += n_a
            b = flat[offset : offset + n_b].view_as(ref.b)
            offset += n_b
            new_targets[name] = LayerLoRA(a=a, b=b, scale=ref.scale)
        return LoRAPatch(targets=new_targets, rank=self.rank, alpha=self.alpha, label=label or self.label)

    def detach_clone(self) -> LoRAPatch:
        return LoRAPatch(
            targets={
                k: LayerLoRA(a=v.a.detach().clone(), b=v.b.detach().clone(), scale=v.scale)
                for k, v in self.targets.items()
            },
            rank=self.rank,
            alpha=self.alpha,
            label=self.label,
        )

    @contextmanager
    def apply_to(self, model: MiniLLM) -> Iterator[None]:
        """本体モデルの重みを一切破壊せず、この LoRA パッチを一時装着するコンテキストマネージャ."""
        modules = dict(model.named_modules())
        handles = []

        def make_hook(layer_lora: LayerLoRA):
            def hook(_mod: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> torch.Tensor:
                x = inputs[0]
                a = layer_lora.a.to(device=x.device, dtype=x.dtype)
                b = layer_lora.b.to(device=x.device, dtype=x.dtype)
                delta = F.linear(F.linear(x, a), b) * layer_lora.scale
                return output + delta

            return hook

        try:
            for name, layer_lora in self.targets.items():
                mod = modules.get(name)
                if mod is None:
                    raise KeyError(f"モデルにターゲット層が見つかりません: {name}")
                handles.append(mod.register_forward_hook(make_hook(layer_lora)))
            yield
        finally:
            for h in handles:
                h.remove()


def default_lora_specs(model: MiniLLM) -> list[tuple[str, int, int]]:
    """MiniLLM の各層の (モジュール名, in_features, out_features) を収集する.

    PHOTON + LoRA 知見: Attention の Q/V と FFN の down_proj を対象にすると表現力と効率のバランスが良い。
    """
    specs: list[tuple[str, int, int]] = []
    for idx, block in enumerate(model.blocks):
        specs.append((f"blocks.{idx}.attn.q_proj", block.attn.q_proj.in_features, block.attn.q_proj.out_features))
        specs.append((f"blocks.{idx}.attn.v_proj", block.attn.v_proj.in_features, block.attn.v_proj.out_features))
        specs.append((f"blocks.{idx}.ffn.down_proj", block.ffn.down_proj.in_features, block.ffn.down_proj.out_features))
    return specs


class HyperLoRA(nn.Module):
    """文書埋め込みから 1 回の順伝播で MiniLLM 専用の LoRAPatch を生成するハイパーネットワーク."""

    def __init__(
        self,
        model: MiniLLM,
        rank: int = 4,
        alpha: float = 1.0,
        hidden_dim: int = 128,
        n_latents: int = 4,
    ) -> None:
        super().__init__()
        self.d_model = model.config.d_model
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / float(rank)
        self.specs = default_lora_specs(model)

        # 文書の可変長トークン列を固定個の要約クエリへ集約する軽量クロスアテンション（Perceiver 風）
        self.doc_queries = nn.Parameter(torch.randn(1, n_latents, self.d_model) * 0.02)
        self.cross_attn = nn.MultiheadAttention(self.d_model, num_heads=4, batch_first=True)
        self.encoder = nn.Sequential(
            nn.LayerNorm(self.d_model * n_latents),
            nn.Linear(self.d_model * n_latents, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )

        # 各ターゲット層の A, B を生成する射影ヘッド
        self.heads_a = nn.ModuleList()
        self.heads_b = nn.ModuleList()
        for _, in_f, out_f in self.specs:
            ha = nn.Linear(hidden_dim, rank * in_f)
            hb = nn.Linear(hidden_dim, out_f * rank)
            nn.init.normal_(ha.weight, std=0.01)
            nn.init.zeros_(ha.bias)
            # B はゼロ近くで初期化（初期状態で ΔW ≈ 0 にし、本体性能を保つ）
            nn.init.normal_(hb.weight, std=1e-4)
            nn.init.zeros_(hb.bias)
            self.heads_a.append(ha)
            self.heads_b.append(hb)

    def encode_document(self, model: MiniLLM, doc_token_ids: torch.Tensor) -> torch.Tensor:
        """文書トークン列 (1, T) から固定長コンテキスト埋め込み (1, hidden_dim) を抽出する."""
        with torch.no_grad():
            emb = model.token_embedding(doc_token_ids).float()  # (1, T, d_model)
        q = self.doc_queries.expand(emb.size(0), -1, -1)
        pooled, _ = self.cross_attn(q, emb, emb, need_weights=False)  # (1, n_latents, d_model)
        return self.encoder(pooled.reshape(emb.size(0), -1))

    def forward(self, model: MiniLLM, doc_token_ids: torch.Tensor, label: str = "") -> LoRAPatch:
        """1 回の順伝播で文書専用の LoRAPatch を生成する（勾配が HyperLoRA へ通る）."""
        cond = self.encode_document(model, doc_token_ids)  # (1, hidden_dim)
        targets: dict[str, LayerLoRA] = {}
        for (name, in_f, out_f), ha, hb in zip(self.specs, self.heads_a, self.heads_b):
            a = ha(cond)[0].view(self.rank, in_f)
            b = hb(cond)[0].view(out_f, self.rank)
            targets[name] = LayerLoRA(a=a, b=b, scale=self.scale)
        return LoRAPatch(targets=targets, rank=self.rank, alpha=self.alpha, label=label)

    @torch.no_grad()
    def generate_from_text(
        self,
        model: MiniLLM,
        tokenizer: ByteBPETokenizer,
        text: str,
        device: torch.device,
        max_doc_tokens: int = 256,
        label: str = "",
    ) -> LoRAPatch:
        """自然言語テキストから推論用 LoRAPatch をワンショット生成する."""
        ids = tokenizer.encode(text)[:max_doc_tokens]
        if not ids:
            ids = [tokenizer.bos_id]
        doc_t = torch.tensor([ids], dtype=torch.long, device=device)
        return self.forward(model, doc_t, label=label).detach_clone()


def train_hyper_lora(
    model: MiniLLM,
    tokenizer: ByteBPETokenizer,
    documents: list[str],
    device: torch.device,
    rank: int = 4,
    steps: int = 80,
    lr: float = 1e-3,
    context_length: int = 128,
) -> tuple[HyperLoRA, dict[str, float]]:
    """複数文書で Doc-to-LoRA ハイパーネットワークを学習し、文書内面化の効果を計測する."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    hyper = HyperLoRA(model, rank=rank).to(device)
    optimizer = torch.optim.AdamW(hyper.parameters(), lr=lr, weight_decay=0.01)

    encoded_docs = [
        ids for doc in documents if len(ids := tokenizer.encode(doc)) >= 24
    ]
    if not encoded_docs:
        raise ValueError("HyperLoRA の学習に十分な長さの文書がありません。")

    eff_ctx = min(context_length, model.config.context_length - 1)

    def eval_docs(use_hyper: bool) -> float:
        hyper.eval()
        losses = []
        with torch.no_grad():
            for ids in encoded_docs:
                seg = ids[: eff_ctx + 1]
                x = torch.tensor([seg[:-1]], dtype=torch.long, device=device)
                y = torch.tensor([seg[1:]], dtype=torch.long, device=device)
                if use_hyper:
                    patch = hyper(model, x)
                    with patch.apply_to(model):
                        _, loss = model(x, y)
                else:
                    _, loss = model(x, y)
                assert loss is not None
                losses.append(loss.item())
        return sum(losses) / len(losses)

    base_loss = eval_docs(use_hyper=False)

    hyper.train()
    for step in range(steps):
        ids = encoded_docs[step % len(encoded_docs)]
        seg = ids[: eff_ctx + 1]
        x = torch.tensor([seg[:-1]], dtype=torch.long, device=device)
        y = torch.tensor([seg[1:]], dtype=torch.long, device=device)

        optimizer.zero_grad(set_to_none=True)
        patch = hyper(model, x)
        with patch.apply_to(model):
            _, loss = model(x, y)
        assert loss is not None
        # 生成 LoRA が過剰なノルムになって本体の言語能力を壊さないよう軽い L2 正則化を付与
        lora_reg = 1e-2 * patch.flatten().pow(2).mean()
        (loss + lora_reg).backward()
        torch.nn.utils.clip_grad_norm_(hyper.parameters(), 1.0)
        optimizer.step()

    after_loss = eval_docs(use_hyper=True)
    for p in model.parameters():
        p.requires_grad_(True)

    return hyper, {
        "base_loss": base_loss,
        "hyper_lora_loss": after_loss,
        "improvement": base_loss - after_loss,
    }
