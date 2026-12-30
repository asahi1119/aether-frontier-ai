"""ゼロから実装する Byte-level BPE（Byte Pair Encoding）トークナイザー.

特徴:
- UTF-8 の生バイト（0〜255）をベース語彙とするため、未知語（<UNK>）が発生しない。
- 日本語・英語・記号・絵文字・プログラムコードをそのまま扱える。
- 文字種境界でプリトークン化（pre-tokenization）してから頻度集計するため、
  純Python実装でも数MBの日本語テキストを数秒で学習できる。
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

# 日本語・英語・記号を自然なまとまりに分けるプリトークン化パターン
# （文節や記号の境界をまたいだ不自然なマージを抑えつつ、学習を大幅に高速化する）
PRETOKEN_PATTERN = re.compile(
    r"\r\n|\n+"
    r"|[一-龥々〆ヶ]+"
    r"|[ぁ-んー]+"
    r"|[ァ-ヶー]+"
    r"|[A-Za-z]+"
    r"|[0-9]+"
    r"|[^\s一-龥々〆ヶぁ-んァ-ヶA-Za-z0-9]+"
    r"|[ \t]+"
)

DEFAULT_SPECIAL_TOKENS = [
    "<|bos|>",
    "<|eos|>",
    "<|pad|>",
    "<|user|>",
    "<|assistant|>",
]


def _merge_pair(ids: tuple[int, ...], pair: tuple[int, int], new_id: int) -> tuple[int, ...]:
    """トークン列の中で指定ペアが連続する箇所をすべて new_id に置換する."""
    out: list[int] = []
    i = 0
    n = len(ids)
    a, b = pair
    while i < n:
        if i + 1 < n and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return tuple(out)


class ByteBPETokenizer:
    """UTF-8バイトベースの BPE トークナイザー."""

    def __init__(
        self,
        merges: dict[tuple[int, int], int] | None = None,
        special_tokens: list[str] | None = None,
    ) -> None:
        self.special_tokens: list[str] = (
            list(special_tokens) if special_tokens is not None else list(DEFAULT_SPECIAL_TOKENS)
        )
        # ID 0..255: UTF-8 生バイト
        # ID 256..(256+S-1): 特殊トークン
        # ID (256+S)..: BPEマージで獲得したサブワード
        self.special_token_to_id: dict[str, int] = {
            tok: 256 + idx for idx, tok in enumerate(self.special_tokens)
        }
        self.id_to_special_token: dict[int, str] = {
            idx: tok for tok, idx in self.special_token_to_id.items()
        }
        self.merges: dict[tuple[int, int], int] = dict(merges) if merges else {}
        self._build_vocab()

    def _build_vocab(self) -> None:
        """ID -> バイト列 の逆引きテーブルを構築する."""
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for tok, idx in self.special_token_to_id.items():
            self.vocab[idx] = tok.encode("utf-8")
        # マージ順（ID昇順）にバイト列を結合
        for (p0, p1), new_id in sorted(self.merges.items(), key=lambda kv: kv[1]):
            self.vocab[new_id] = self.vocab[p0] + self.vocab[p1]

        # 特殊トークン分割用の正規表現を構築
        if self.special_tokens:
            escaped = "|".join(re.escape(t) for t in self.special_tokens)
            self._special_regex: re.Pattern[str] | None = re.compile(f"({escaped})")
        else:
            self._special_regex = None

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def bos_id(self) -> int:
        return self.special_token_to_id["<|bos|>"]

    @property
    def eos_id(self) -> int:
        return self.special_token_to_id["<|eos|>"]

    @property
    def pad_id(self) -> int:
        return self.special_token_to_id["<|pad|>"]

    def train(self, text: str, vocab_size: int = 1024, min_frequency: int = 2, verbose: bool = True) -> None:
        """テキストから BPE マージ規則を学習する."""
        base_size = 256 + len(self.special_tokens)
        if vocab_size < base_size:
            raise ValueError(f"vocab_size ({vocab_size}) は {base_size} 以上にしてください。")

        # 特殊トークンを除いたテキストをプリトークン化し、ユニークな断片ごとの出現回数を集計
        if self._special_regex is not None:
            segments = [s for s in self._special_regex.split(text) if s and s not in self.special_token_to_id]
        else:
            segments = [text]

        chunk_counts: Counter[tuple[int, ...]] = Counter()
        for seg in segments:
            for piece in PRETOKEN_PATTERN.findall(seg):
                chunk_counts[tuple(piece.encode("utf-8"))] += 1

        # 学習の高速化のため、単語リストと頻度リスト、および各ペアの現在頻度を管理
        words: list[tuple[int, ...]] = list(chunk_counts.keys())
        freqs: list[int] = [chunk_counts[w] for w in words]

        pair_counts: Counter[tuple[int, int]] = Counter()
        pair_to_words: dict[tuple[int, int], set[int]] = {}
        for word_idx, (word, freq) in enumerate(zip(words, freqs)):
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                pair_counts[pair] += freq
                pair_to_words.setdefault(pair, set()).add(word_idx)

        num_merges = vocab_size - base_size
        self.merges = {}

        for step in range(num_merges):
            if not pair_counts:
                break
            best_pair, best_count = pair_counts.most_common(1)[0]
            if best_count < min_frequency:
                break

            new_id = base_size + step
            self.merges[best_pair] = new_id

            # best_pair を含む単語だけを更新する（全走査しないので非常に高速）
            affected_indices = list(pair_to_words.get(best_pair, ()))
            for word_idx in affected_indices:
                old_word = words[word_idx]
                freq = freqs[word_idx]
                new_word = _merge_pair(old_word, best_pair, new_id)
                if new_word == old_word:
                    continue

                # 旧単語のペア頻度を減算
                for i in range(len(old_word) - 1):
                    p = (old_word[i], old_word[i + 1])
                    pair_counts[p] -= freq
                    if pair_counts[p] <= 0:
                        pair_counts.pop(p, None)
                    if p in pair_to_words:
                        pair_to_words[p].discard(word_idx)

                # 新単語のペア頻度を加算
                words[word_idx] = new_word
                for i in range(len(new_word) - 1):
                    p = (new_word[i], new_word[i + 1])
                    pair_counts[p] += freq
                    pair_to_words.setdefault(p, set()).add(word_idx)

            pair_counts.pop(best_pair, None)
            pair_to_words.pop(best_pair, None)

        self._build_vocab()

        if verbose:
            print(
                f"[Tokenizer] BPE学習完了: 語彙サイズ={self.vocab_size} "
                f"(基本バイト256 + 特殊{len(self.special_tokens)} + マージ{len(self.merges)})"
            )

    def _encode_chunk(self, chunk_bytes: bytes) -> list[int]:
        """1つのプリトークン断片を BPE でトークンID列へ変換する."""
        ids = list(chunk_bytes)
        while len(ids) >= 2:
            # 現在の列に含まれるペアのうち、最も早く学習された（= ID が最小の）マージ規則を探す
            best_pair: tuple[int, int] | None = None
            best_id = float("inf")
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                merged_id = self.merges.get(pair)
                if merged_id is not None and merged_id < best_id:
                    best_id = merged_id
                    best_pair = pair
            if best_pair is None:
                break
            ids = list(_merge_pair(tuple(ids), best_pair, int(best_id)))
        return ids

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        """文字列をトークンID列へエンコードする."""
        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_id)

        if self._special_regex is not None:
            segments = self._special_regex.split(text)
        else:
            segments = [text]

        cache: dict[str, list[int]] = {}
        for seg in segments:
            if not seg:
                continue
            special_id = self.special_token_to_id.get(seg)
            if special_id is not None:
                ids.append(special_id)
                continue
            for piece in PRETOKEN_PATTERN.findall(seg):
                cached = cache.get(piece)
                if cached is None:
                    cached = self._encode_chunk(piece.encode("utf-8"))
                    cache[piece] = cached
                ids.extend(cached)

        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        """トークンID列を文字列へデコードする."""
        byte_chunks: list[bytes] = []
        for idx in ids:
            if skip_special_tokens and idx in self.id_to_special_token:
                continue
            chunk = self.vocab.get(idx)
            if chunk is not None:
                byte_chunks.append(chunk)
        return b"".join(byte_chunks).decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        """トークナイザーを JSON 形式で保存する（中身を見て学習されたサブワードを確認可能）."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        merges_list = [
            {
                "pair": [p0, p1],
                "id": new_id,
                "token": self.vocab[new_id].decode("utf-8", errors="replace"),
            }
            for (p0, p1), new_id in sorted(self.merges.items(), key=lambda kv: kv[1])
        ]
        payload = {
            "version": 1,
            "special_tokens": self.special_tokens,
            "merges": merges_list,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> ByteBPETokenizer:
        """保存された JSON からトークナイザーを復元する."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        merges = {(int(m["pair"][0]), int(m["pair"][1])): int(m["id"]) for m in payload["merges"]}
        return cls(merges=merges, special_tokens=payload["special_tokens"])
