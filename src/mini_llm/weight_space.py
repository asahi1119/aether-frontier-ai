"""Theta（Weight Space Labs, 2026年12月）風・重み空間エンコーダ／デコーダ（WeightSpaceVAE）.

「AIの重みそのものを学習データにする」Weight Space Learning の中核をミニサイズで再現します:
- 任意の LoRAPatch（数万パラメータ）を固定長ブロックの「Weight Tokens」へ分割＋正弦波位置符号化。
- Transformer Encoder でコンパクトなガウス潜在空間 z（例: 32次元）へ圧縮。
- AdaLN（Adaptive Layer Normalization）で潜在ベクトル z から変調する Transformer Decoder で
  元の機能的な LoRA 重みへ再構成。
- できること:
  1. 重み圧縮・復元（encode / decode）
  2. 重み空間でのモデル合成・補間（interpolate: 物語用LoRA + 技術用LoRA の融合）
  3. 潜在空間での超高速モデル適応（refine_in_latent_space: わずか 32 次元の z だけを数ステップ最適化！）
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from mini_llm.hyper_lora import LoRAPatch
from mini_llm.model import MiniLLM


def _sinusoidal_positions(n_tokens: int, dim: int, device: torch.device) -> torch.Tensor:
    pos = torch.arange(n_tokens, device=device, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe = torch.zeros(n_tokens, dim, device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div[: dim // 2])
    return pe


class AdaLNBlock(nn.Module):
    """Theta のデコーダと同じ AdaLN（条件付き正規化）付き Transformer ブロック."""

    def __init__(self, d_model: int, n_heads: int, cond_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, d_model),
        )
        # 潜在ベクトル z から shift / scale を生成
        self.ada = nn.Linear(cond_dim, d_model * 4)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        s1, g1, s2, g2 = self.ada(cond).unsqueeze(1).chunk(4, dim=-1)
        h1 = self.norm1(x) * (1.0 + g1) + s1
        attn_out, _ = self.attn(h1, h1, h1, need_weights=False)
        x = x + attn_out
        h2 = self.norm2(x) * (1.0 + g2) + s2
        x = x + self.ffn(h2)
        return x


class WeightSpaceVAE(nn.Module):
    """LoRA 重みをトークン化して潜在空間へ圧縮・合成・高速適応する Theta 風モデル."""

    def __init__(
        self,
        total_weight_dim: int,
        token_dim: int = 256,
        d_model: int = 128,
        n_heads: int = 4,
        latent_dim: int = 32,
        n_layers: int = 2,
    ) -> None:
        super().__init__()
        self.total_weight_dim = total_weight_dim
        self.token_dim = token_dim
        self.n_tokens = (total_weight_dim + token_dim - 1) // token_dim
        self.padded_dim = self.n_tokens * token_dim
        self.d_model = d_model
        self.latent_dim = latent_dim

        # Weight Tokenizer -> Transformer Encoder -> Gaussian Latent (mu, logvar)
        self.in_proj = nn.Linear(token_dim, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.to_mu = nn.Linear(d_model, latent_dim)
        self.to_logvar = nn.Linear(d_model, latent_dim)

        # Decoder: 学習可能なトークンプロトタイプ + AdaLN(z) で元の重みを復元
        self.dec_tokens = nn.Parameter(torch.randn(1, self.n_tokens, d_model) * 0.02)
        self.dec_blocks = nn.ModuleList([AdaLNBlock(d_model, n_heads, latent_dim) for _ in range(n_layers)])
        self.dec_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, token_dim)

        # 重みスケールの正規化統計（学習データからセット）
        self.register_buffer("weight_scale", torch.tensor(1.0))

    def _tokenize(self, flat_weights: torch.Tensor) -> torch.Tensor:
        """(B, total_weight_dim) -> (B, n_tokens, token_dim)."""
        if self.padded_dim > self.total_weight_dim:
            pad = self.padded_dim - self.total_weight_dim
            flat_weights = F.pad(flat_weights, (0, pad))
        return flat_weights.view(flat_weights.size(0), self.n_tokens, self.token_dim)

    def encode(self, flat_weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """重みベクトル (B, D) を潜在ガウス分布 (mu, logvar) へエンコードする."""
        scaled = flat_weights / self.weight_scale.clamp(min=1e-6)
        tokens = self._tokenize(scaled)
        pe = _sinusoidal_positions(self.n_tokens, self.d_model, tokens.device).unsqueeze(0)
        h = self.in_proj(tokens) + pe
        h = self.encoder(h)
        pooled = h.mean(dim=1)
        return self.to_mu(pooled), self.to_logvar(pooled).clamp(-8.0, 4.0)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """潜在ベクトル z (B, latent_dim) から機能的な重みベクトル (B, D) を復元する."""
        bsz = z.size(0)
        pe = _sinusoidal_positions(self.n_tokens, self.d_model, z.device).unsqueeze(0)
        h = self.dec_tokens.expand(bsz, -1, -1) + pe
        for block in self.dec_blocks:
            h = block(h, z)
        out_tokens = self.out_proj(self.dec_norm(h))
        flat = out_tokens.reshape(bsz, self.padded_dim)[:, : self.total_weight_dim]
        return flat * self.weight_scale

    def forward(self, flat_weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(flat_weights)
        if self.training:
            std = torch.exp(0.5 * logvar)
            z = mu + torch.randn_like(std) * std
        else:
            z = mu
        recon = self.decode(z)
        return recon, mu, logvar

    @torch.no_grad()
    def interpolate(self, patch_a: LoRAPatch, patch_b: LoRAPatch, alpha: float = 0.5) -> LoRAPatch:
        """重み空間の潜在ベクトル上で2つの AI の重みを滑らかに合成（ブレンド）する."""
        self.eval()
        dev = next(self.parameters()).device
        wa = patch_a.flatten().to(dev).unsqueeze(0)
        wb = patch_b.flatten().to(dev).unsqueeze(0)
        za, _ = self.encode(wa)
        zb, _ = self.encode(wb)
        z_mix = (1.0 - alpha) * za + alpha * zb
        w_mix = self.decode(z_mix)[0]
        return patch_a.unflatten_like(w_mix, label=f"mix({alpha:.2f})")

    def refine_in_latent_space(
        self,
        model: MiniLLM,
        template_patch: LoRAPatch,
        x: torch.Tensor,
        y: torch.Tensor,
        z_init: torch.Tensor | None = None,
        steps: int = 15,
        lr: float = 0.15,
    ) -> tuple[LoRAPatch, dict[str, float]]:
        """Theta の目玉機能: 全重みではなくわずか latent_dim 次元の z だけを数ステップ最適化してモデルを適応させる."""
        self.eval()
        model.eval()
        dev = x.device
        for p in self.parameters():
            p.requires_grad_(False)
        for p in model.parameters():
            p.requires_grad_(False)

        if z_init is None:
            with torch.no_grad():
                z0, _ = self.encode(template_patch.flatten().to(dev).unsqueeze(0))
        else:
            z0 = z_init.detach().to(dev)

        z = nn.Parameter(z0.clone())
        opt = torch.optim.Adam([z], lr=lr)

        with torch.no_grad():
            init_patch = template_patch.unflatten_like(self.decode(z)[0])
            with init_patch.apply_to(model):
                _, init_loss_t = model(x, y)
            assert init_loss_t is not None
            init_loss = init_loss_t.item()

        for _ in range(steps):
            opt.zero_grad()
            w_flat = self.decode(z)[0]
            patch = template_patch.unflatten_like(w_flat)
            with patch.apply_to(model):
                _, loss = model(x, y)
            assert loss is not None
            # 潜在空間の原点から飛びすぎない軽い正則化
            reg = 1e-4 * z.pow(2).mean()
            (loss + reg).backward()
            opt.step()

        with torch.no_grad():
            final_patch = template_patch.unflatten_like(self.decode(z)[0], label="theta-refined").detach_clone()
            with final_patch.apply_to(model):
                _, final_loss_t = model(x, y)
            assert final_loss_t is not None
            final_loss = final_loss_t.item()

        for p in self.parameters():
            p.requires_grad_(True)
        for p in model.parameters():
            p.requires_grad_(True)

        return final_patch, {
            "latent_dim": float(self.latent_dim),
            "full_lora_params": float(self.total_weight_dim),
            "init_loss": init_loss,
            "refined_loss": final_loss,
            "improvement": init_loss - final_loss,
        }


def train_weight_vae(
    patches: list[LoRAPatch],
    device: torch.device,
    token_dim: int = 256,
    latent_dim: int = 32,
    steps: int = 120,
    lr: float = 3e-3,
    kl_weight: float = 1e-4,
) -> tuple[WeightSpaceVAE, dict[str, float]]:
    """複数の LoRAPatch をデータセットとして WeightSpaceVAE（ミニ Theta）を学習する."""
    if not patches:
        raise ValueError("学習する LoRAPatch が 1 つ以上必要です。")

    weights_mat = torch.stack([p.flatten().detach().float() for p in patches], dim=0).to(device)
    total_dim = weights_mat.size(1)
    vae = WeightSpaceVAE(total_weight_dim=total_dim, token_dim=token_dim, latent_dim=latent_dim).to(device)

    scale = weights_mat.std().clamp(min=1e-4)
    vae.weight_scale.fill_(float(scale.item()))

    optimizer = torch.optim.AdamW(vae.parameters(), lr=lr, weight_decay=1e-3)
    vae.train()

    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        # 少数パッチでも汎化しやすいよう微小ガウスノイズを混ぜて学習
        noisy = weights_mat + torch.randn_like(weights_mat) * (0.02 * vae.weight_scale)
        recon, mu, logvar = vae(noisy)
        recon_loss = F.mse_loss(recon / vae.weight_scale, weights_mat / vae.weight_scale)
        kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
        loss = recon_loss + kl_weight * kl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
        optimizer.step()

    vae.eval()
    with torch.no_grad():
        recon, _, _ = vae(weights_mat)
        rel_err = (recon - weights_mat).norm() / weights_mat.norm().clamp(min=1e-8)

    return vae, {
        "n_patches": float(len(patches)),
        "weight_dim": float(total_dim),
        "latent_dim": float(latent_dim),
        "compression_ratio": float(total_dim) / float(latent_dim),
        "relative_recon_error": float(rel_err.item()),
    }
