"""PHOTON + ARC ハイブリッド長文記憶・検索エンジン.

PHOTON 研究で実証された長文読解・記憶ノウハウを統合しています:
1. 要約だけでは事実を答えられない → 原文の重要行をそのまま残す（Exact Window）。
2. 短い文書は全文読み、長い文書は重要行抽出へ自動切替。
3. 質問・選択肢の確実保持 → 末尾から疑問符（? / ？）のある段落を優先検出して必ず窓に残す。
4. 検索結果から「質問行そのもの」を除外する（48問中42問で起きたノイズを防止）。
5. `_search`（モデル自身の埋め込み WordVectors + 文字バイグラム BM25）と
   `_grep`（ARC 方式の完全一致行検索）のハイブリッド。
6. 検索結果はアシスタント発言の中ではなく、新しい `<|user|>` ターン枠として渡してから
   `<|assistant|>` を開く（空回答バグを解消した turn_frame 知見）。
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from mini_llm.kv_cache import KVCacheConfig
from mini_llm.model import MiniLLM
from mini_llm.tokenizer import ByteBPETokenizer

_SEARCH_CMD_RE = re.compile(r"^\s*_\s*(search|grep)\s+(.+?)\s*$", re.IGNORECASE)


def split_document_lines(document: str) -> list[str]:
    """文書を空行を除いた行リストへ分割する."""
    return [line.strip() for line in document.replace("\r\n", "\n").split("\n") if line.strip()]


def extract_question_block(prompt: str, max_tail_chars: int = 1200) -> tuple[str, str]:
    """プロンプト末尾から質問段落（疑問符優先）と後続（選択肢・書式指示）を確実に抽出する.

    PHOTON 2026-12-14 の LongBench 修正ノウハウ:
    末尾の書式指定文ではなく、疑問符（? / ？）を含む段落をさかのぼって見つけ、
    その段落をランキング用の質問語にし、そこから末尾までを原文枠へ必ず保持する。

    Returns:
        (question_for_ranking, preserved_tail_block)
    """
    text = prompt.strip()
    if not text:
        return "", ""

    tail = text[-max_tail_chars:]
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", tail) if p.strip()]
    if not paragraphs:
        return tail, tail

    # 1. 末尾から疑問符を含む段落を優先探索
    for idx in range(len(paragraphs) - 1, -1, -1):
        if "?" in paragraphs[idx] or "？" in paragraphs[idx]:
            kept = "\n\n".join(paragraphs[idx:])
            return paragraphs[idx], kept

    # 2. 疑問符がない場合は末尾段落を質問として保持
    return paragraphs[-1], paragraphs[-1]


def _char_bigrams(text: str) -> Counter[str]:
    """日本語・英語混在でも機能する文字バイグラム（+英単語）の頻度表."""
    cleaned = re.sub(r"\s+", " ", text.lower()).strip()
    grams: Counter[str] = Counter()
    # 英数字トークン
    for word in re.findall(r"[a-z0-9_]+", cleaned):
        grams[word] += 1
    # 空白を除いた2文字グラム（日本語に強い）
    compact = re.sub(r"\s+", "", cleaned)
    if len(compact) == 1:
        grams[compact] += 1
    else:
        for i in range(len(compact) - 1):
            grams[compact[i : i + 2]] += 1
    return grams


@dataclass
class SearchHit:
    line_no: int  # 1始まりの行番号
    text: str
    score: float


class DocumentIndex:
    """PHOTON の WordVectors + BM25 + ARC の _grep を統合した軽量文書インデックス."""

    def __init__(
        self,
        document: str,
        tokenizer: ByteBPETokenizer,
        model: MiniLLM | None = None,
    ) -> None:
        self.raw_document = document
        self.lines = split_document_lines(document)
        self.tokenizer = tokenizer
        self.model = model

        # BM25 用の文字バイグラム統計
        self._line_grams = [_char_bigrams(line) for line in self.lines]
        self._line_lens = [sum(g.values()) for g in self._line_grams]
        self._avg_len = (sum(self._line_lens) / len(self._line_lens)) if self._line_lens else 1.0
        self._doc_freq: Counter[str] = Counter()
        for g in self._line_grams:
            for term in g:
                self._doc_freq[term] += 1

        # PHOTON の WordVectors 相当: モデル自身の埋め込み行列だけで各行ベクトルを事前計算
        self._line_embs: torch.Tensor | None = None
        if model is not None and self.lines:
            vecs = [model.embed_token_ids(tokenizer.encode(line)) for line in self.lines]
            self._line_embs = torch.stack(vecs, dim=0)  # (N_lines, d_model)

    @staticmethod
    def _is_question_echo(line: str, exclude_query: str | None) -> bool:
        """PHOTON 知見: 検索結果に質問行そのものが混ざるノイズを防ぐ."""
        if not exclude_query:
            return False
        q = exclude_query.strip()
        if not q or len(q) > 256:
            return False
        ln = line.strip()
        return ln == q or (len(ln) >= 8 and ln in q) or (len(q) >= 8 and q in ln)

    def _bm25_scores(self, query: str, k1: float = 1.5, b: float = 0.75) -> list[float]:
        n_docs = len(self.lines)
        if n_docs == 0:
            return []
        q_grams = _char_bigrams(query)
        scores = [0.0] * n_docs
        for term in q_grams:
            df = self._doc_freq.get(term, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for i, g in enumerate(self._line_grams):
                tf = g.get(term, 0)
                if tf == 0:
                    continue
                denom = tf + k1 * (1.0 - b + b * (self._line_lens[i] / max(1.0, self._avg_len)))
                scores[i] += idf * (tf * (k1 + 1.0)) / max(1e-8, denom)
        return scores

    def search(
        self,
        query: str,
        top_k: int = 10,
        exclude_query: str | None = None,
    ) -> list[SearchHit]:
        """`_search`: WordVectors（埋め込み類似度）+ 文字バイグラム BM25 のハイブリッド検索."""
        if not self.lines:
            return []

        bm25 = self._bm25_scores(query)
        max_bm25 = max(bm25) if bm25 else 0.0
        bm25_norm = [s / max_bm25 if max_bm25 > 0 else 0.0 for s in bm25]

        emb_norm = [0.0] * len(self.lines)
        if self.model is not None and self._line_embs is not None:
            q_vec = self.model.embed_token_ids(self.tokenizer.encode(query))
            sims = torch.mv(self._line_embs, q_vec).tolist()
            # コサイン類似度 [-1, 1] -> [0, 1] へ正規化
            emb_norm = [(s + 1.0) * 0.5 for s in sims]

        hits: list[SearchHit] = []
        for idx, line in enumerate(self.lines):
            if self._is_question_echo(line, exclude_query):
                continue
            # BM25（文字一致の精度）と WordVectors（モデル埋め込みの意味近さ）を融合
            score = 0.65 * bm25_norm[idx] + 0.35 * emb_norm[idx] if self._line_embs is not None else bm25_norm[idx]
            hits.append(SearchHit(line_no=idx + 1, text=line, score=score))

        hits.sort(key=lambda h: (-h.score, h.line_no))
        return hits[:top_k]

    def grep(
        self,
        pattern: str,
        max_lines: int = 20,
        exclude_query: str | None = None,
    ) -> list[SearchHit]:
        """`_grep`: ARC 方式の文字列一致検索（`a|b` または空白区切りで複数語に対応、一致語数降順）."""
        terms = [t.strip() for t in re.split(r"[|\s]+", pattern) if t.strip()]
        if not terms:
            return []

        hits: list[SearchHit] = []
        for idx, line in enumerate(self.lines):
            if self._is_question_echo(line, exclude_query):
                continue
            low = line.lower()
            matched = sum(1 for t in terms if t.lower() in low)
            if matched > 0:
                hits.append(SearchHit(line_no=idx + 1, text=line, score=float(matched)))

        hits.sort(key=lambda h: (-h.score, h.line_no))
        return hits[:max_lines]

    def build_exact_context(
        self,
        prompt: str,
        token_budget: int,
    ) -> tuple[str, dict[str, int | str]]:
        """PHOTON 流ハイブリッド文脈構築（短い文書は全文、長い文書は重要行抽出＋質問保持）.

        Returns:
            (constructed_context_text, metadata)
        """
        question_for_rank, preserved_question = extract_question_block(prompt)
        q_tokens = len(self.tokenizer.encode(preserved_question))
        full_doc_tokens = len(self.tokenizer.encode(self.raw_document))

        # 2026-12-22 知見: 短い文書は全文読みが最も正確
        if full_doc_tokens + q_tokens + 16 <= token_budget:
            combined = f"{self.raw_document.strip()}\n\n{preserved_question}"
            return combined, {
                "mode": "full_document",
                "kept_lines": len(self.lines),
                "total_lines": len(self.lines),
                "doc_tokens": full_doc_tokens,
            }

        # 長い文書: 質問ブロックを先に予約し、残り予算に重要行を原文のまま詰める
        doc_budget = max(32, token_budget - q_tokens - 16)
        ranked = self.search(question_for_rank, top_k=len(self.lines), exclude_query=question_for_rank)

        selected: list[SearchHit] = []
        used = 0
        for hit in ranked:
            formatted = f"[{hit.line_no}] {hit.text}"
            tok_len = len(self.tokenizer.encode(formatted + "\n"))
            if used + tok_len > doc_budget:
                continue
            selected.append(hit)
            used += tok_len
            if used >= doc_budget - 8:
                break

        # 文書の元の順序に戻して読みやすく並べる
        selected.sort(key=lambda h: h.line_no)
        excerpt = "\n".join(f"[{h.line_no}] {h.text}" for h in selected)
        combined = f"{excerpt}\n\n{preserved_question}"
        return combined, {
            "mode": "exact_window",
            "kept_lines": len(selected),
            "total_lines": len(self.lines),
            "doc_tokens": used,
        }


def parse_search_command(text: str) -> tuple[str, str] | None:
    """モデル出力の先頭行から `_search <語>` / `_grep <語>` コマンドを検出する."""
    first_line = text.strip().splitlines()[0] if text.strip() else ""
    m = _SEARCH_CMD_RE.match(first_line)
    if not m:
        return None
    return m.group(1).lower(), m.group(2).strip()


def run_self_search(
    model: MiniLLM,
    tokenizer: ByteBPETokenizer,
    index: DocumentIndex,
    question: str,
    device: torch.device,
    exact_budget: int | None = None,
    max_search_steps: int = 3,
    max_new_tokens: int = 120,
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
    kv_config: KVCacheConfig | None = None,
) -> tuple[str, list[dict]]:
    """PHOTON + ARC の Self-Search ループ付き推論.

    - モデルが `_search` または `_grep` を出力した場合、文書を検索して
      新しい `<|user|>` ターン枠で結果を渡し、`<|assistant|>` から改めて回答を生成する。
    - 検索文のトークンは回答トークン予算に数えない。
    """
    budget = exact_budget or max(64, model.config.context_length - max_new_tokens - 16)
    context_text, meta = index.build_exact_context(question, token_budget=budget)
    history = f"<|user|>{context_text}\n<|assistant|>"
    trace: list[dict] = [{"event": "context", **meta}]

    for step in range(max_search_steps + 1):
        prompt_ids = tokenizer.encode(history)
        if len(prompt_ids) > model.config.context_length - 8:
            prompt_ids = prompt_ids[-(model.config.context_length - 8) :]
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)

        out_ids = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eos_token_id=tokenizer.eos_id,
            kv_config=kv_config,
        )
        new_ids = out_ids[0, len(prompt_ids) :].tolist()
        reply = tokenizer.decode(new_ids, skip_special_tokens=True).strip()

        cmd = parse_search_command(reply)
        if cmd is None or step == max_search_steps:
            return reply, trace

        action, query = cmd
        hits = (
            index.grep(query, max_lines=10, exclude_query=question)
            if action == "grep"
            else index.search(query, top_k=8, exclude_query=question)
        )
        trace.append({"event": "search", "action": action, "query": query, "matched": len(hits)})

        if hits:
            result_body = "\n".join(f"[{h.line_no}] {h.text}" for h in hits)
        else:
            result_body = "一致する行がありません。別の言葉か短い言葉、または _search で探してください。"

        last_note = "（これが最後の検索です。次は答えを述べてください）" if step == max_search_steps - 1 else ""
        # PHOTON 2026-12-11 知見: 検索結果はアシスタント発言内ではなく新しいユーザーターン枠で渡す
        history = (
            f"{history}_{action} {query}<|eos|>\n"
            f"<|user|>検索結果{last_note}:\n{result_body}\n"
            f"<|assistant|>"
        )

    return "", trace
