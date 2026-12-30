"""PHOTON 垂直マルチ解像度・階層的自己回帰デコーダ（Hierarchical Autoregressive MiniLLM × S²-Titans）.

論文 "PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient
Language Generation" の核心アーキテクチャを、自作 MiniLLM（GQA + QK-Norm + RoPE +
WHT q4_0 KV Cache + S²-Titans NeuralMemory）と完全融合した実装:

  1. Bottom-Up Chunk Encoder:
       長さ T のトークン列をチャンクサイズ C ごとに圧縮し、長さ M = ceil(T / C) の
       粗い潜在ストリーム (Coarse Latent Stream) を生成。
  2. Coarse Global Backbone (with S²-Titans & Quantized KV Cache):
       上位の粗いストリーム（長さ T / C）に対してのみグローバル因果アテンションと
       KV キャッシュ・S²-Titans 短期記憶を適用。KV キャッシュ容量とメモリ帯域を
       構造的に 1/C に削減。
  3. Top-Down Bounded Local Decoder:
       上位コンテキスト状態 z_m を先頭トークンとして条件付けし、チャンク内 C トークン
       に厳密制限された Bounded Local Causal Attention（文長 T 非依存の O(C^2)）で
       細粒度トークンを並列学習・高速再帰生成 (RecGen)。
  4. Recursive Generation (RecGen):
       チャンク内 C トークンを生成する間はグローバル KV キャッシュへ一切アクセスせず、
       チャンク境界でのみ上位グローバル層を 1 ステップ更新。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from mini_llm.kv_cache import KVCacheConfig, ModelKVCache
from mini_llm.model import (
    CausalSelfAttention,
    ModelConfig,
    RMSNorm,
    SwiGLU,
    TransformerBlock,
    precompute_rope_cache,
)
from mini_llm.neural_memory import ModelMemoryState


@dataclass
class PhotonHierarchyConfig:
    """PHOTON 垂直階層型 MiniLLM の設定."""

    vocab_size: int = 1024
    context_length: int = 512
    d_model: int = 256
    n_heads: int = 8
    n_kv_heads: int | None = 4
    n_global_layers: int = 4
    n_local_layers: int = 2
    chunk_size: int = 4
    d_ff: int | None = None
    dropout: float = 0.1
    rope_theta: float = 10000.0
    tie_weights: bool = True
    use_qk_norm: bool = True
    use_neural_memory: bool = True
    memory_mode: str = "s2_slot"
    s2_keep_frac: float = 0.20
    s2_drop_svd: int = 1
    meta_train_chunks: int = 1

    def __post_init__(self) -> None:
        if self.chunk_size < 2:
            raise ValueError("chunk_size は 2 以上にしてください。")
        if self.n_global_layers < 1 or self.n_local_layers < 1:
            raise ValueError("n_global_layers / n_local_layers は 1 以上にしてください。")
        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_heads // 2 if self.n_heads % 2 == 0 and self.n_heads >= 4 else self.n_heads
        if self.d_ff is None:
            raw = int(self.d_model * 8 / 3)
            self.d_ff = max(64, ((raw + 63) // 64) * 64)

    @property
    def max_global_chunks(self) -> int:
        return (self.context_length + self.chunk_size - 1) // self.chunk_size + 2

    def to_global_block_config(self) -> ModelConfig:
        return ModelConfig(
            vocab_size=self.vocab_size,
            context_length=self.max_global_chunks,
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_kv_heads=self.n_kv_heads,
            n_layers=self.n_global_layers,
            d_ff=self.d_ff,
            dropout=self.dropout,
            rope_theta=self.rope_theta,
            tie_weights=self.tie_weights,
            use_qk_norm=self.use_qk_norm,
            use_neural_memory=self.use_neural_memory,
            memory_mode=self.memory_mode,
            s2_keep_frac=self.s2_keep_frac,
            s2_drop_svd=self.s2_drop_svd,
            meta_train_chunks=self.meta_train_chunks,
        )

    def to_local_block_config(self) -> ModelConfig:
        # ローカルデコーダはチャンク内 C トークン限定のため NeuralMemory なしの超軽量ブロック
        return ModelConfig(
            vocab_size=self.vocab_size,
            context_length=self.chunk_size + 2,
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_kv_heads=self.n_kv_heads,
            n_layers=self.n_local_layers,
            d_ff=self.d_ff,
            dropout=self.dropout,
            rope_theta=self.rope_theta,
            tie_weights=self.tie_weights,
            use_qk_norm=self.use_qk_norm,
            use_neural_memory=False,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PhotonHierarchyConfig:
        return cls(**dict(data))


class BottomUpChunkEncoder(nn.Module):
    """長さ C のトークン埋め込み塊を 1 本の粗い潜在ベクトルへ圧縮するボトムアップ符号器."""

    def __init__(self, d_model: int, chunk_size: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = d_model
        self.chunk_size = chunk_size
        self.pos_emb = nn.Parameter(torch.randn(1, 1, chunk_size, d_model) * 0.02)
        # 連結投影 + 残差平均プーリングで勾配伝播を高速化
        self.proj = nn.Linear(chunk_size * d_model, d_model, bias=False)
        self.norm = RMSNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, chunk_embs: torch.Tensor) -> torch.Tensor:
        """chunk_embs: [B, M, C, D] -> coarse: [B, M, D]."""
        bsz, n_chunks, c_len, d_model = chunk_embs.shape
        x = chunk_embs + self.pos_emb[:, :, :c_len, :]
        pooled = x.mean(dim=2)
        flat = x.reshape(bsz, n_chunks, c_len * d_model)
        return self.norm(pooled + self.dropout(self.proj(flat)))


class BoundedLocalBlock(nn.Module):
    """チャンク内 C トークンに厳密限定された軽量ローカル自己回帰ブロック."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.ffn_norm = RMSNorm(config.d_model)
        self.ffn = SwiGLU(config)

    def forward(self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), rope_cos, rope_sin, kv_cache=None, pos_offset=0)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class PhotonHierarchicalMiniLLM(nn.Module):
    """PHOTON 垂直階層型 MiniLLM（Bottom-Up → Coarse Global + S²-Titans → Top-Down Bounded Local）.

    厳密な因果性:
      チャンク m のトークン j (0 <= j < C) の予測分布 p(x_{mC+j} | x_{< mC+j}) は、
      - 上位グローバル状態 z_m（過去チャンク 0..m-1 のみに依存、チャンク m は一切見ない）
      - チャンク内先行トークン e_{mC}, ..., e_{mC+j-1}
      のみから計算される。
    """

    def __init__(self, config: PhotonHierarchyConfig) -> None:
        super().__init__()
        self.config = config
        self.chunk_size = config.chunk_size

        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.emb_dropout = nn.Dropout(config.dropout)

        # 1. Bottom-Up Chunk Encoder
        self.bottom_up = BottomUpChunkEncoder(config.d_model, config.chunk_size, dropout=config.dropout)
        self.coarse_bos = nn.Parameter(torch.randn(1, 1, config.d_model) * 0.02)

        # 2. Coarse Global Backbone (with S²-Titans & Quantized KV Cache)
        global_cfg = config.to_global_block_config()
        self.global_blocks = nn.ModuleList([TransformerBlock(global_cfg) for _ in range(config.n_global_layers)])
        self.global_norm = RMSNorm(config.d_model)

        # 3. Top-Down Bounded Local Decoder
        local_cfg = config.to_local_block_config()
        self.local_pos_emb = nn.Parameter(torch.randn(1, config.chunk_size, config.d_model) * 0.02)
        self.local_context_gate = nn.Linear(config.d_model * 2, config.d_model, bias=False)
        self.local_blocks = nn.ModuleList([BoundedLocalBlock(local_cfg) for _ in range(config.n_local_layers)])
        self.final_norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_weights:
            self.lm_head.weight = self.token_embedding.weight

        head_dim = config.d_model // config.n_heads
        g_cos, g_sin = precompute_rope_cache(config.max_global_chunks, head_dim, config.rope_theta)
        l_cos, l_sin = precompute_rope_cache(config.chunk_size + 2, head_dim, config.rope_theta)
        self.register_buffer("global_rope_cos", g_cos, persistent=False)
        self.register_buffer("global_rope_sin", g_sin, persistent=False)
        self.register_buffer("local_rope_cos", l_cos, persistent=False)
        self.register_buffer("local_rope_sin", l_sin, persistent=False)

        self.apply(self._init_weights)
        total_depth = config.n_global_layers + config.n_local_layers
        for name, param in self.named_parameters():
            if name.endswith(("out_proj.weight", "down_proj.weight")):
                nn.init.normal_(param, mean=0.0, std=0.02 / (2 * total_depth) ** 0.5)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self, non_embedding: bool = False) -> int:
        total = sum(p.numel() for p in self.parameters())
        if non_embedding:
            total -= self.token_embedding.weight.numel()
        return total

    def create_global_kv_cache(self, kv_config: KVCacheConfig | None = None) -> ModelKVCache:
        """上位の粗いグローバル層専用 KV キャッシュ（系列長が 1/C に圧縮される）."""
        head_dim = self.config.d_model // self.config.n_heads
        return ModelKVCache(self.config.n_global_layers, head_dim, config=kv_config)

    def create_memory_state(self, batch_size: int = 1, device: torch.device | None = None) -> ModelMemoryState:
        dev = device or self.token_embedding.weight.device
        dtype = self.token_embedding.weight.dtype
        states = [
            blk.neural_memory.create_state(batch_size, dev, dtype) if blk.neural_memory is not None else None
            for blk in self.global_blocks
        ]
        return ModelMemoryState(states)

    def _run_global(
        self,
        coarse_in: torch.Tensor,
        kv_cache: ModelKVCache | None = None,
        memory_state: ModelMemoryState | None = None,
        update_memory: bool = True,
    ) -> torch.Tensor:
        """上位の粗いストリーム [B, M_step, D] をグローバル層へ通す."""
        pos_offset = kv_cache.seq_len if kv_cache is not None else 0
        h = coarse_in
        for idx, blk in enumerate(self.global_blocks):
            layer_cache = kv_cache.layers[idx] if kv_cache is not None else None
            layer_mem = memory_state.layers[idx] if memory_state is not None else None
            h = blk(
                h,
                self.global_rope_cos,
                self.global_rope_sin,
                kv_cache=layer_cache,
                pos_offset=pos_offset,
                memory_state=layer_mem,
                update_memory=update_memory,
            )
        return self.global_norm(h)

    def _run_local_chunk(self, z_cond: torch.Tensor, prefix_embs: torch.Tensor | None) -> torch.Tensor:
        """単一チャンクの Top-Down Bounded Local デコード.

        Args:
            z_cond: [N, 1, D] — 過去全チャンクのグローバル状態
            prefix_embs: [N, L, D] (0 <= L <= C-1) — 現チャンク内の既出トークン埋め込み
        Returns:
            local_hidden: [N, L+1, D] — 位置 j の出力はトークン j の次予測ロジットに対応
        """
        if prefix_embs is None or prefix_embs.size(1) == 0:
            seq = z_cond + self.local_pos_emb[:, :1, :]
        else:
            # 粗い上位状態 z_cond を各ローカルステップにも残差注入して長距離文脈の消失を防止
            z_rep = z_cond.expand(-1, prefix_embs.size(1), -1)
            fused = self.local_context_gate(torch.cat((prefix_embs, z_rep), dim=-1))
            seq = torch.cat((z_cond, fused), dim=1) + self.local_pos_emb[:, : prefix_embs.size(1) + 1, :]
        for blk in self.local_blocks:
            seq = blk(seq, self.local_rope_cos, self.local_rope_sin)
        return self.final_norm(seq)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        memory_state: ModelMemoryState | None = None,
        update_memory: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """完全並列・厳密因果な階層フォワード.

        Note:
            標準的な次トークン予測 `logits[:, t]` が `targets[:, t]` (= `input_ids[:, t+1]`) を
            予測するよう、チャンク境界に厳密整合させる:
            各チャンク m は `input_ids` の位置 [mC .. mC+C-1] を消費して次トークン列
            [mC+1 .. mC+C] を予測する。
            - チャンク m のグローバル状態 z_m は過去チャンク 0..m-1 のトークン
              `input_ids[:, 0 .. mC-1]` のみから構成される。
            - チャンク m のローカルデコーダ入力は `[z_m, emb(mC), ..., emb(mC+C-2)]` ではなく、
              「トークン t の出力が t+1 を予測する」標準 API に合わせるため、
              `input_ids[:, t]` を必ず消費して `t+1` を予測する構成にする:
              * 位置 j (0..C-1) で `emb(mC + j)` と `z_m` を入力すれば、
                ローカル因果アテンションにより位置 j は `z_m`（過去チャンク 0..m-1）と
                現チャンク `mC .. mC+j` のみを見て `mC+j+1` を予測できる！
        """
        bsz, seq_len = input_ids.shape
        if seq_len > self.config.context_length:
            raise ValueError(f"seq_len ({seq_len}) > context_length ({self.config.context_length})")

        c = self.chunk_size
        n_chunks = (seq_len + c - 1) // c
        pad_len = n_chunks * c - seq_len

        embs = self.emb_dropout(self.token_embedding(input_ids))  # [B, T, D]
        if pad_len > 0:
            pad_zeros = torch.zeros(bsz, pad_len, self.config.d_model, device=embs.device, dtype=embs.dtype)
            embs_padded = torch.cat((embs, pad_zeros), dim=1)
        else:
            embs_padded = embs

        # [B, M, C, D]
        chunk_embs = embs_padded.view(bsz, n_chunks, c, self.config.d_model)

        # 1. Bottom-Up: チャンク 0..M-2 を圧縮し、先頭に coarse_bos を付けて長さ M の上位入力を作成
        #    -> 位置 m の出力 z_m はチャンク 0..m-1 のみ参照（厳密因果！）
        bos = self.coarse_bos.expand(bsz, 1, -1)
        if n_chunks > 1:
            past_coarse = self.bottom_up(chunk_embs[:, :-1, :, :])  # [B, M-1, D]
            coarse_in = torch.cat((bos, past_coarse), dim=1)  # [B, M, D]
        else:
            coarse_in = bos  # [B, 1, D]

        # 2. Coarse Global Backbone (長さ M = T / C のみ！)
        z_global = self._run_global(coarse_in, kv_cache=None, memory_state=memory_state, update_memory=update_memory)

        # 3. Top-Down Bounded Local Decoder（全 B*M チャンクを完全並列計算！）
        #    各位置 j in 0..C-1 は (emb_{m,j}, z_m) を融合し、チャンク内 0..j のみに因果注意
        z_flat = z_global.reshape(bsz * n_chunks, 1, self.config.d_model)
        tok_flat = chunk_embs.reshape(bsz * n_chunks, c, self.config.d_model)
        z_rep = z_flat.expand(-1, c, -1)
        local_in = self.local_context_gate(torch.cat((tok_flat, z_rep), dim=-1)) + self.local_pos_emb[:, :c, :]
        for blk in self.local_blocks:
            local_in = blk(local_in, self.local_rope_cos, self.local_rope_sin)
        hidden = self.final_norm(local_in).reshape(bsz, n_chunks * c, self.config.d_model)[:, :seq_len, :]
        logits = self.lm_head(hidden)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate_recgen(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_k: int | None = 40,
        top_p: float | None = 0.9,
        eos_token_id: int | None = None,
        kv_config: KVCacheConfig | None = None,
        use_neural_memory: bool = True,
        return_stats: dict[str, Any] | None = None,
        on_token: Callable[[int], None] | None = None,
    ) -> torch.Tensor:
        """PHOTON RecGen（再帰的階層生成）:

        - 完了チャンクのみ上位グローバル層へ送り、上位 KV キャッシュを 1/C サイズに維持。
        - チャンク内 C トークン生成中は上位グローバル層とグローバル KV を一切触らず、
          軽量な Bounded Local Decoder（最大長 C）のみで爆速デコード。
        """
        was_training = self.training
        self.eval()
        bsz = input_ids.size(0)
        c = self.chunk_size
        generated = input_ids

        global_cache = self.create_global_kv_cache(kv_config)
        mem_state = (
            self.create_memory_state(batch_size=bsz, device=input_ids.device)
            if (use_neural_memory and self.config.use_neural_memory)
            else None
        )
        global_steps = 0
        local_steps = 0

        try:
            # --- Prefill ---
            seq_len = input_ids.size(1)
            n_full = seq_len // c
            rem = seq_len % c
            embs = self.token_embedding(input_ids)

            bos = self.coarse_bos.expand(bsz, 1, -1)
            if n_full > 0:
                full_chunks = embs[:, : n_full * c, :].view(bsz, n_full, c, self.config.d_model)
                coarse_past = self.bottom_up(full_chunks)  # [B, n_full, D]
                # もし rem == 0 なら、最後の完了チャンク n_full-1 が今まさに予測に使うチャンク
                if rem == 0:
                    coarse_in = torch.cat((bos, coarse_past[:, :-1, :]), dim=1) if n_full > 1 else bos
                    cur_chunk_embs = full_chunks[:, -1, :, :]  # [B, C, D]
                    pending_last_full = coarse_past[:, -1:, :]  # 次トークン生成直前にグローバルへ送る
                else:
                    coarse_in = torch.cat((bos, coarse_past), dim=1)  # [B, n_full+1, D]
                    cur_chunk_embs = embs[:, n_full * c :, :]  # [B, rem, D]
                    pending_last_full = None
            else:
                coarse_in = bos
                cur_chunk_embs = embs  # [B, rem, D]
                pending_last_full = None

            z_all = self._run_global(coarse_in, kv_cache=global_cache, memory_state=mem_state, update_memory=True)
            global_steps += 1
            cur_z = z_all[:, -1:, :]  # [B, 1, D]

            # --- Autoregressive RecGen Loop ---
            for _ in range(max_new_tokens):
                # 1. ローカルデコーダで現チャンクの末尾位置から次トークンを予測（グローバル KV ゼロ参照！）
                l_len = cur_chunk_embs.size(1)
                z_rep = cur_z.expand(-1, l_len, -1)
                loc = self.local_context_gate(torch.cat((cur_chunk_embs, z_rep), dim=-1)) + self.local_pos_emb[:, :l_len, :]
                for blk in self.local_blocks:
                    loc = blk(loc, self.local_rope_cos, self.local_rope_sin)
                last_h = self.final_norm(loc[:, -1, :])
                next_logits = self.lm_head(last_h)
                local_steps += 1

                if temperature <= 0:
                    next_tok = torch.argmax(next_logits, dim=-1, keepdim=True)
                else:
                    logits_t = next_logits / temperature
                    if top_k is not None and top_k > 0:
                        k = min(top_k, logits_t.size(-1))
                        thresh = torch.topk(logits_t, k).values[:, -1, None]
                        logits_t = logits_t.masked_fill(logits_t < thresh, float("-inf"))
                    probs = F.softmax(logits_t, dim=-1)
                    next_tok = torch.multinomial(probs, num_samples=1)

                tok_id = int(next_tok[0, 0].item())
                generated = torch.cat((generated, next_tok), dim=1)
                if on_token is not None:
                    on_token(tok_id)
                if eos_token_id is not None and tok_id == eos_token_id:
                    break

                next_emb = self.token_embedding(next_tok)  # [B, 1, D]

                # 2. チャンク境界判定: 現チャンクが満杯 (C) だった場合は上位グローバル層を 1 ステップだけ進める！
                if cur_chunk_embs.size(1) == c:
                    if pending_last_full is not None:
                        coarse_step = pending_last_full
                        pending_last_full = None
                    else:
                        coarse_step = self.bottom_up(cur_chunk_embs.unsqueeze(1))  # [B, 1, D]
                    if global_cache.seq_len < self.config.max_global_chunks:
                        cur_z = self._run_global(
                            coarse_step, kv_cache=global_cache, memory_state=mem_state, update_memory=False
                        )
                        global_steps += 1
                    cur_chunk_embs = next_emb  # 新しいチャンクの 1 トークン目
                else:
                    cur_chunk_embs = torch.cat((cur_chunk_embs, next_emb), dim=1)

            if return_stats is not None:
                return_stats["global_kv_bytes"] = global_cache.memory_bytes()
                return_stats["global_kv_seq_len"] = global_cache.seq_len
                return_stats["total_tokens"] = int(generated.size(1))
                return_stats["kv_compression_vs_tokens"] = round(
                    float(generated.size(1)) / max(1.0, float(global_cache.seq_len)), 2
                )
                return_stats["global_forward_calls"] = global_steps
                return_stats["local_forward_calls"] = local_steps
                if mem_state is not None:
                    return_stats["neural_memory"] = mem_state.summary()
        finally:
            if was_training:
                self.train()

        return generated
