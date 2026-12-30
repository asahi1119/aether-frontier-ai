"""Unified PHOTON × S²-AdaptiveOrthoSlot × S²-Titans 3-Tier Memory & Learning Engine.

プロジェクトの3つの独自・手元技術を、互いの弱点を補い合う「3階層記憶アーキテクチャ」として完全融合する:

  - L1 (即時・厳密記憶): PHOTON + ARC Exact Window & Hybrid Retrieval (`DocumentIndex`)
      初見の文書・最新ログ・1行の正確なコード番号を学習待ちゼロ＆100%原文精度で参照する。
  - L2 (作業記憶・省メモリ推論): PHOTON 4bit WHT-Rotated KV Cache (`q4_0` + Sink保護)
      ＋ 自作 MiniLLM の `S²-Titans` 推論時オンライン記憶（あるいは大型モデルの 1-of-N ホットスワップ）。
  - L3 (永続長期記憶・スキル定着): `S²-AdaptiveOrthoSlot` (`ContinualOrthoSlotSession`)
      繰り返し使う知識や書式スキルを、過去データを見返さずに（Zero-Replay）モデル本体の重みへ
      直接焼き込み（Consolidation）、L1 文書を外した後（Closed-Book）でもプロンプト消費ゼロで想起可能にする。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import torch
import torch.nn as nn

from mini_llm.frontier.cartridge import (
    CartridgeMeta,
    ContinualOrthoSlotSession,
    project_to_nullspace,
    update_orthonormal_basis,
)
from mini_llm.kv_cache import KVCacheConfig
from mini_llm.model import MiniLLM
from mini_llm.retrieval import DocumentIndex, extract_question_block
from mini_llm.tokenizer import ByteBPETokenizer

# テスト・評価と完全に無関係な汎用英文アンカー（OOD保護用・リークゼロ）
GENERIC_DISJOINT_OOD_ANCHORS: tuple[str, ...] = (
    "Sourdough bread develops complex flavor during slow cold fermentation in a humid proofing basket.",
    "A string quartet traditionally pairs two violins with a viola and a cello in chamber halls.",
    "Timber joinery in historic temples relies on interlocking mortise and tenon cuts without iron nails.",
    "Pruning fruit trees during late winter dormancy encourages balanced sunlight across interior branches.",
    "Watercolor pigments disperse differently on cold-pressed cotton paper compared to hot-pressed sheets.",
    "Coastal lighthouses use Fresnel lenses to focus beacon beams across misty shipping lanes at night.",
    "Ceramic glazes vitrify inside reduction kilns when silica melts alongside trace mineral oxides.",
    "Orienteering athletes navigate forest trails using magnetic compass bearings and topographic contour maps.",
)

_L1_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "into", "what", "which",
        "who", "where", "when", "how", "does", "are", "was", "were", "have", "has",
        "is", "in", "on", "at", "to", "of", "by", "as", "an", "or", "be", "it",
        "give", "name", "many", "much", "exact", "used", "using", "under", "about",
        "known", "called", "most", "made", "did", "can", "will", "not",
        "教えて", "何ですか", "なんですか", "について", "ください", "ですか", "ますか",
        "どれ", "どこ", "いつ", "なぜ", "どうして", "お願い", "確認", "質問",
    }
)

_JP_CONTENT_RE = re.compile(r"[\u4e00-\u9fff]{2,}|[\u30a0-\u30ffー]{2,}")
_EN_CODE_RE = re.compile(r"[a-z0-9][a-z0-9_\-]{1,}")


def _extract_l1_tokens(text: str) -> set[str]:
    """英数コード・固有名詞および日本語の漢字/カタカナ語塊を助詞ノイズなしで抽出する."""
    low = text.lower()
    toks: set[str] = set()
    for t in _EN_CODE_RE.findall(low):
        if t not in _L1_STOPWORDS:
            toks.add(t)
            if "-" in t or "_" in t:
                for p in re.split(r"[\-_]", t):
                    if len(p) >= 2 and p not in _L1_STOPWORDS:
                        toks.add(p)
    for t in _JP_CONTENT_RE.findall(text):
        if t not in _L1_STOPWORDS:
            toks.add(t)
    return toks


def _is_specific_l1_token(tok: str) -> bool:
    """単一語一致でも発火してよい特異トークン（コード番号・長英単語・漢字/カタカナ語塊）か判定."""
    if re.search(r"[\d\-]", tok):
        return True
    if _JP_CONTENT_RE.fullmatch(tok) and len(tok) >= 2:
        return True
    return len(tok) >= 6


def score_l1_lines(
    query: str,
    lines: list[str],
    *,
    top_k: int = 4,
    min_score: float = 1.2,
) -> list[dict[str, Any]]:
    """PHOTON 式の質問保持＋ストップワード除外＋固有名詞/コード一致スコアで厳密行を抽出する."""
    if not lines:
        return []
    q_rank, _ = extract_question_block(query)
    q_low = q_rank.lower().strip()
    expanded_q = _extract_l1_tokens(q_rank)
    if not expanded_q:
        return []

    n_lines = len(lines)
    line_tok_sets: list[set[str]] = []
    df: dict[str, int] = {}
    for line in lines:
        lset = _extract_l1_tokens(line)
        line_tok_sets.append(lset)
        for t in lset:
            df[t] = df.get(t, 0) + 1

    scored: list[tuple[float, int, str]] = []
    for idx, (line, lset) in enumerate(zip(lines, line_tok_sets), 1):
        if line.lower().strip() == q_low:
            continue
        matched = expanded_q & lset
        if not matched:
            continue
        idf_sum = 0.0
        for t in matched:
            idf = (1.0 + (n_lines / max(1, df.get(t, 1))) ** 0.5) * 0.5
            idf_sum += idf * (1.8 if _is_specific_l1_token(t) else 0.7)
        score = idf_sum / max(1.0, len(expanded_q) ** 0.5)
        has_specific = any(_is_specific_l1_token(t) for t in matched)
        if score >= min_score and (len(matched) >= 2 or has_specific):
            scored.append((score, idx, line))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [{"line_no": ln, "text": txt, "score": round(sc, 4)} for sc, ln, txt in scored[:top_k]]


@dataclass
class UnifiedAnswer:
    """3階層融合エンジンからの回答と、どの記憶層が寄与したかのトレース."""

    text: str
    used_l1_retrieval: bool = False
    l1_hits: list[dict[str, Any]] = field(default_factory=list)
    l2_kv_type: str = "native"
    l2_memory_mode: str = "off"
    l3_rounds_consolidated: int = 0
    l3_slot_occupancy: float = 0.0


class UnifiedMiniLLMPhotonBrain:
    """完全自作 MiniLLM に L1(PHOTON検索) + L2(PHOTON 4bit WHT KV × S²-Titans) を融合した推論脳.

    - 推論時 KV キャッシュは PHOTON 方式（q4_0 + Walsh-Hadamard 回転 + Attention Sink 保護）で自動圧縮。
    - 推論時ニューラル記憶は `S²-Slot` モードで OOD 干渉を最小化。
    - 文書が与えられた場合は PHOTON Exact Window + `_search`/`_grep` 厳密行抽出を先に当て、
      初見の正確な型番・コード番号の取りこぼしを補完する。
    """

    def __init__(
        self,
        model: MiniLLM,
        tokenizer: ByteBPETokenizer,
        device: torch.device | str = "cpu",
        *,
        kv_type: str = "q4_0",
        use_hadamard: bool = True,
        sink_tokens: int = 4,
        memory_mode: str = "s2_slot",
        s2_keep_frac: float = 0.15,
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer
        self.kv_config = KVCacheConfig(
            kv_type=kv_type,
            use_hadamard=use_hadamard,
            sink_tokens=sink_tokens,
        )
        self.memory_mode = memory_mode
        for blk in self.model.blocks:
            if blk.neural_memory is not None:
                blk.neural_memory.memory_mode = memory_mode
                blk.neural_memory.s2_keep_frac = s2_keep_frac

        self.memory_state = self.model.create_memory_state(1, self.device)
        self._docs: list[str] = []
        self._index: DocumentIndex | None = None

    def ingest_document(self, text: str, *, update_fast_weights: bool = True) -> dict[str, Any]:
        """L1(PHOTON 厳密インデックス) と L2(S²-Titans Fast Weights) へ文書を同時登録する."""
        clean = text.strip()
        if not clean:
            return {"lines": 0, "memorized_chunks": 0}
        self._docs.append(clean)
        merged = "\n\n".join(self._docs)
        self._index = DocumentIndex(merged, self.tokenizer, model=self.model)

        chunks_done = 0
        if update_fast_weights and self.model.config.use_neural_memory:
            ids = self.tokenizer.encode(clean)
            step = max(32, self.model.config.context_length - 16)
            with torch.no_grad():
                for start in range(0, len(ids), step):
                    seg = ids[start : start + step]
                    if len(seg) < 4:
                        continue
                    t = torch.tensor([seg], dtype=torch.long, device=self.device)
                    self.model(t, memory_state=self.memory_state, update_memory=True)
                    chunks_done += 1

        return {"lines": len(self._index.lines), "memorized_chunks": chunks_done}

    def query(
        self,
        question: str,
        *,
        max_new_tokens: int = 80,
        temperature: float = 0.25,
        top_k: int = 20,
        top_k_lines: int = 4,
    ) -> UnifiedAnswer:
        """L1 PHOTON 検索で厳密根拠を引きつつ、L2(PHOTON 4bit KV + S²-Titans) で回答を生成する."""
        l1_hits_meta: list[dict[str, Any]] = []
        context_prefix = ""
        if self._index is not None:
            q_rank, _ = extract_question_block(question)
            hits = self._index.search(q_rank, top_k=top_k_lines, exclude_query=q_rank)
            if hits:
                l1_hits_meta = [{"line_no": h.line_no, "text": h.text, "score": round(h.score, 4)} for h in hits]
                context_prefix = "\n".join(h.text for h in hits) + "\n"

        prompt = f"{context_prefix}<|user|>{question}\n<|assistant|>"
        ids = self.tokenizer.encode(prompt)
        max_in = max(16, self.model.config.context_length - max_new_tokens - 4)
        if len(ids) > max_in:
            ids = ids[-max_in:]
        in_t = torch.tensor([ids], dtype=torch.long, device=self.device)

        with torch.no_grad():
            out = self.model.generate(
                in_t,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                eos_token_id=self.tokenizer.eos_id,
                kv_config=self.kv_config,
                use_neural_memory=True,
                memory_state=self.memory_state,
            )
        gen = self.tokenizer.decode(out[0, in_t.shape[1] :].tolist(), skip_special_tokens=True)
        gen_clean = gen.split("<|user|>")[0].strip()

        return UnifiedAnswer(
            text=gen_clean,
            used_l1_retrieval=bool(l1_hits_meta),
            l1_hits=l1_hits_meta,
            l2_kv_type=f"{self.kv_config.kv_type}+wht" if self.kv_config.use_hadamard else self.kv_config.kv_type,
            l2_memory_mode=self.memory_mode,
        )


class UnifiedPhotonOrthoEngine:
    """大型オープンモデル（1.7B / 4B+）用の L1(PHOTON検索) × L3(S²-AdaptiveOrthoSlot永続学習) 融合エンジン.

    1. **即時参照（L1）**: `add_working_document(text)` で登録した最新資料は、
       PHOTON の質問保持＋厳密行抽出で学習待ちゼロのまま参照可能。
    2. **記憶・スキル定着（L1 → L3 Consolidation）**: `consolidate_round(...)` を呼ぶと、
       `S²-AdaptiveOrthoSlot`（適応スペクトルゲート＋安全低ランク射影＋0%衝突スパース3値スロット）で
       モデル本体の重みへ直接焼き込み、永続セッションを自動更新する。
    3. **統合回答（L1 + L3）**: 過去に定着した知識・書式スキルはプロンプト不要（Closed-Book）でモデル自身から想起し、
       未定着の最新資料だけが L1 Exact Window でピンポイント補完される。
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        target_layers: Iterable[tuple[str, nn.Linear]],
        *,
        keep_frac: float = 0.12,
        iso_gain: float = 0.85,
        drop_top_svd: int = 2,
        rank_per_round: int = 48,
        max_basis_rank: int = 256,
        adaptive_spectral_gate: bool = True,
        gate_tau_low: float = 0.16,
        gate_tau_high: float = 0.28,
        gate_max_alpha: float = 0.90,
        session: ContinualOrthoSlotSession | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.mods: list[tuple[str, nn.Linear]] = list(target_layers)
        self.base_snap: dict[str, torch.Tensor] = {
            name: m.weight.detach().cpu().clone() for name, m in self.mods
        }
        self.orig_dtypes: dict[str, torch.dtype] = {name: m.weight.dtype for name, m in self.mods}

        if session is not None:
            self.session = session
            self._apply_cumulative_weights()
        else:
            self.session = ContinualOrthoSlotSession.from_layers(
                self.mods,
                drop_top_svd=drop_top_svd,
                keep_frac=keep_frac,
                iso_gain=iso_gain,
                rank_per_round=rank_per_round,
                max_basis_rank=max_basis_rank,
                adaptive_spectral_gate=adaptive_spectral_gate,
                gate_tau_low=gate_tau_low,
                gate_tau_high=gate_tau_high,
                gate_max_alpha=gate_max_alpha,
            )

        # L1 Working Document Buffer (PHOTON Exact Window —軽量文字バイグラム＆完全一致検索)
        self._l1_lines: list[str] = []
        self._l1_ready_ood = False

    def _device(self) -> torch.device:
        return self.mods[0][1].weight.device

    def _apply_cumulative_weights(self) -> None:
        with torch.no_grad():
            for name, m in self.mods:
                w = self.base_snap[name].float() + self.session.cum_deltas[name].float()
                m.weight.requires_grad_(False)
                m.weight.data = w.to(device=self._device(), dtype=self.orig_dtypes[name])

    # ---- L1: PHOTON Exact Window / Hybrid Working Retrieval ----
    def add_working_document(self, text: str) -> int:
        """L1 作業記憶へ最新資料を即時追加する（学習不要・0ms で検索可能）."""
        added = [ln.strip() for ln in text.replace("\r\n", "\n").splitlines() if ln.strip()]
        self._l1_lines.extend(added)
        return len(added)

    def clear_working_documents(self) -> None:
        """L1 作業資料を空にする（L3 へ定着済みの知識だけを Closed-Book で試す場合など）."""
        self._l1_lines.clear()

    def retrieve_l1(self, query: str, *, top_k: int = 4, min_score: float = 1.2) -> list[dict[str, Any]]:
        """PHOTON 式の質問保持＋ストップワード除外＋固有名詞/コード一致スコアで厳密行を抽出する."""
        return score_l1_lines(query, self._l1_lines, top_k=top_k, min_score=min_score)

    # ---- L3: S²-AdaptiveOrthoSlot 永続重み定着 ----
    @torch.no_grad()
    def init_ood_anchors(
        self,
        anchor_texts: Iterable[str] = GENERIC_DISJOINT_OOD_ANCHORS,
        *,
        rank: int = 48,
    ) -> None:
        """テスト非重複の汎用英文アンカー活性を計測し、安全低ランク射影基底を登録する."""
        buf: dict[str, list[torch.Tensor]] = {name: [] for name, _ in self.mods}
        hooks = []
        for name, m in self.mods:
            def _mk(n: str):
                return lambda _m, inp, _out: buf[n].append(inp[0].detach().reshape(-1, inp[0].shape[-1]).float().cpu())
            hooks.append(m.register_forward_hook(_mk(name)))

        self.model.eval()
        dev = self._device()
        for txt in anchor_texts:
            ids = self.tokenizer(txt, return_tensors="pt")["input_ids"].to(dev)
            self.model(input_ids=ids)
        for h in hooks:
            h.remove()

        acts = {name: torch.cat(buf[name], dim=0) for name in buf if buf[name]}
        self.session.set_ood_anchor_activations(acts, rank=rank)
        self._l1_ready_ood = True

    def _format_chat(self, sys_prompt: str, user_prompt: str) -> str:
        msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}]
        try:
            return self.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def _prepare_qa_batch(
        self,
        qa_pairs: list[dict[str, str]],
        sys_prompt: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dev = self._device()
        batches = []
        eos = self.tokenizer.eos_token or ""
        for item in qa_pairs:
            p_str = self._format_chat(sys_prompt, item["q"])
            full_str = p_str + item["a"] + eos
            p_ids = self.tokenizer(p_str, return_tensors="pt", add_special_tokens=False)["input_ids"]
            f_ids = self.tokenizer(full_str, return_tensors="pt", add_special_tokens=False)["input_ids"]
            lbs = f_ids.clone()
            lbs[:, : min(p_ids.shape[1], f_ids.shape[1] - 1)] = -100
            batches.append((f_ids, lbs))
        max_len = max(x.shape[1] for x, _ in batches)
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
        in_all = torch.full((len(batches), max_len), pad_id, dtype=torch.long, device=dev)
        am_all = torch.zeros((len(batches), max_len), dtype=torch.long, device=dev)
        lb_all = torch.full((len(batches), max_len), -100, dtype=torch.long, device=dev)
        for i, (ids, lbs) in enumerate(batches):
            L = ids.shape[1]
            in_all[i, :L] = ids[0].to(dev)
            am_all[i, :L] = 1
            lb_all[i, :L] = lbs[0].to(dev)
        return in_all, am_all, lb_all

    def consolidate_round(
        self,
        qa_pairs: list[dict[str, str]],
        *,
        sys_prompt: str = "Follow the learned protocol strictly. Output ONLY the exact answer with no extra text.",
        round_label: str = "",
        epochs: int = 20,
        lr: float = 2.0e-4,
        anchor_lambda: float = 0.03,
        mini_batch: int = 4,
        amp_dtype: torch.dtype | None = None,
    ) -> dict[str, Any]:
        """L3（S²-AdaptiveOrthoSlot）で1ラウンド分の知識・スキルをモデル重みへ永続定着させる."""
        if not self._l1_ready_ood and self.session.adaptive_spectral_gate:
            self.init_ood_anchors()

        dev = self._device()
        use_amp = (dev.type == "cuda")
        adtype = amp_dtype or (torch.bfloat16 if self.orig_dtypes[self.mods[0][0]] == torch.bfloat16 else torch.float16)

        for p in self.model.parameters():
            p.requires_grad_(False)
        start_w: dict[str, torch.Tensor] = {}
        params: list[nn.Parameter] = []
        dev_frozen: dict[str, torch.Tensor] = {}
        dev_bases: dict[str, torch.Tensor | None] = {}
        for name, m in self.mods:
            m.weight.data = m.weight.data.float()
            m.weight.requires_grad_(True)
            start_w[name] = m.weight.detach().clone()
            params.append(m.weight)
            dev_frozen[name] = self.session.frozen_masks[name].to(device=dev)
            u = self.session.null_bases.get(name)
            dev_bases[name] = u.to(device=dev, dtype=torch.float32) if u is not None else None

        in_all, am_all, lb_all = self._prepare_qa_batch(qa_pairs, sys_prompt)
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        self.model.train()
        n_items = in_all.shape[0]
        last_loss = 0.0

        for _ in range(epochs):
            opt.zero_grad(set_to_none=True)
            ep_ce = 0.0
            for s in range(0, n_items, mini_batch):
                e = min(s + mini_batch, n_items)
                sc = (e - s) / n_items
                with torch.amp.autocast("cuda", dtype=adtype, enabled=use_amp):
                    ce = self.model(input_ids=in_all[s:e], attention_mask=am_all[s:e], labels=lb_all[s:e]).loss
                (ce * sc).backward()
                ep_ce += float(ce.item()) * sc
            if anchor_lambda > 0:
                anc = sum(((m.weight - start_w[name]) ** 2).mean() for name, m in self.mods) / len(self.mods)
                (anchor_lambda * anc).backward()
            with torch.no_grad():
                for name, m in self.mods:
                    if m.weight.grad is None:
                        continue
                    if dev_bases[name] is not None:
                        m.weight.grad.copy_(project_to_nullspace(m.weight.grad, dev_bases[name]))
                    m.weight.grad.masked_fill_(dev_frozen[name], 0.0)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            with torch.no_grad():
                for name, m in self.mods:
                    m.weight.data = torch.where(dev_frozen[name], start_w[name], m.weight.data)
            last_loss = ep_ce
            if last_loss < 0.006:
                break

        raw_deltas: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, m in self.mods:
                d = (m.weight.detach() - start_w[name]).float()
                if dev_bases[name] is not None:
                    d = project_to_nullspace(d, dev_bases[name])
                    d = torch.where(dev_frozen[name], torch.zeros_like(d), d)
                raw_deltas[name] = d.cpu()
                m.weight.requires_grad_(False)

        # Commit to S^2-AdaptiveOrthoSlot session and apply clean weights
        _, info = self.session.commit_round_delta(raw_deltas, round_label=round_label)
        self._apply_cumulative_weights()

        # Capture training activations on this round ONLY to extend Null-Space basis (Zero Replay!)
        buf: dict[str, list[torch.Tensor]] = {name: [] for name, _ in self.mods}
        hooks = []
        for name, m in self.mods:
            def _mk(n: str):
                return lambda _m, inp, _out: buf[n].append(inp[0].detach().float()[am_all.bool()].cpu())
            hooks.append(m.register_forward_hook(_mk(name)))
        self.model.eval()
        with torch.no_grad():
            self.model(input_ids=in_all, attention_mask=am_all)
        for h in hooks:
            h.remove()
        for name in buf:
            self.session.null_bases[name] = update_orthonormal_basis(
                self.session.null_bases[name],
                torch.cat(buf[name], dim=0),
                rank_per_round=self.session.rank_per_round,
                max_rank=self.session.max_basis_rank,
            )

        info["train_loss"] = round(last_loss, 4)
        return info

    @torch.no_grad()
    def answer(
        self,
        question: str,
        *,
        sys_prompt: str = "Follow the learned protocol strictly. Output ONLY the exact answer with no extra text.",
        max_new_tokens: int = 48,
        use_l1_retrieval: bool = True,
        l1_min_score: float = 1.2,
    ) -> UnifiedAnswer:
        """L1(PHOTON 厳密検索) と L3(S²-AdaptiveOrthoSlot 定着済み重み) を自動協調させて回答する."""
        hits = self.retrieve_l1(question, top_k=3, min_score=l1_min_score) if use_l1_retrieval else []
        if hits:
            ctx = "\n".join(f"[{h['line_no']}] {h['text']}" for h in hits)
            user_text = f"Reference facts:\n{ctx}\n\nQuestion: {question}"
        else:
            user_text = question

        prompt = self._format_chat(sys_prompt, user_text)
        enc = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self._device())
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
        out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad_id)
        txt = self.tokenizer.decode(out[0, enc["input_ids"].shape[1] :], skip_special_tokens=True)
        txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()

        occ = round(
            sum(float(m.float().mean().item()) for m in self.session.frozen_masks.values())
            / max(1, len(self.session.frozen_masks)),
            4,
        )
        return UnifiedAnswer(
            text=txt,
            used_l1_retrieval=bool(hits),
            l1_hits=hits,
            l2_kv_type="native",
            l2_memory_mode="orthoslot_weights",
            l3_rounds_consolidated=self.session.round_count,
            l3_slot_occupancy=occ,
        )

    def save_session(self, path: Path) -> Path:
        return self.session.save_state(path)

    def export_cartridge(self, out_path: Path, *, cartridge_id: str, title: str, model_id: str) -> CartridgeMeta:
        return self.session.export_cartridge(out_path, cartridge_id=cartridge_id, title=title, model_id=model_id)
