"""永続パーソナルメモリ（長期記憶）と会話履歴ストア.

Claude / ChatGPT の Memory 機能・スレッド管理をローカル JSON ベースで軽量実装します。
外部 DB や追加パッケージ不要で、文字バイグラム BM25 により関連記憶を自動検索します。
"""

from __future__ import annotations

import json
import math
import re
import time
import uuid
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path


def _bigrams(text: str) -> Counter[str]:
    cleaned = re.sub(r"\s+", " ", text.lower()).strip()
    grams: Counter[str] = Counter()
    for w in re.findall(r"[a-z0-9_]+", cleaned):
        grams[w] += 1
    compact = re.sub(r"\s+", "", cleaned)
    if len(compact) == 1:
        grams[compact] += 1
    else:
        for i in range(len(compact) - 1):
            grams[compact[i : i + 2]] += 1
    return grams


@dataclass
class MemoryItem:
    id: str
    content: str
    category: str = "general"
    created_at: float = field(default_factory=time.time)


class MemoryStore:
    """会話をまたいでユーザーの好み・前提・知識を記憶する永続ストア."""

    def __init__(self, path: str | Path = "data/app/memories.json") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._items: list[MemoryItem] = []
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            self._items = []
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            self._items = [MemoryItem(**item) for item in raw]
        except Exception:
            self._items = []

    def _save(self) -> None:
        self.path.write_text(
            json.dumps([asdict(it) for it in self._items], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def list_all(self) -> list[MemoryItem]:
        return list(self._items)

    def add(self, content: str, category: str = "general") -> MemoryItem:
        clean = content.strip()
        if not clean:
            raise ValueError("空のメモリは保存できません。")
        # 全く同じ内容の重複登録を防止
        for existing in self._items:
            if existing.content == clean:
                return existing
        item = MemoryItem(id=uuid.uuid4().hex[:10], content=clean, category=category.strip() or "general")
        self._items.append(item)
        self._save()
        return item

    def delete(self, mem_id: str) -> bool:
        before = len(self._items)
        self._items = [it for it in self._items if it.id != mem_id]
        if len(self._items) != before:
            self._save()
            return True
        return False

    def search(self, query: str, top_k: int = 5) -> list[MemoryItem]:
        if not self._items:
            return []
        q_g = _bigrams(query)
        if not q_g:
            return self._items[-top_k:]

        docs_g = [_bigrams(it.content) for it in self._items]
        n = len(docs_g)
        df: Counter[str] = Counter()
        for g in docs_g:
            for t in g:
                df[t] += 1
        avg_len = sum(sum(g.values()) for g in docs_g) / max(1, n)

        scored: list[tuple[float, int, MemoryItem]] = []
        for idx, (it, g) in enumerate(zip(self._items, docs_g)):
            doc_len = sum(g.values())
            score = 0.0
            for t in q_g:
                tf = g.get(t, 0)
                if tf == 0:
                    continue
                idf = math.log(1.0 + (n - df[t] + 0.5) / (df[t] + 0.5))
                score += idf * (tf * 2.5) / max(1e-8, tf + 1.5 * (0.25 + 0.75 * doc_len / max(1.0, avg_len)))
            scored.append((score, idx, it))

        scored.sort(key=lambda x: (-x[0], -x[1]))
        # 関連スコアが0のものは最新メモリを少数だけフォールバックで返す
        relevant = [it for sc, _, it in scored if sc > 0.0][:top_k]
        if relevant:
            return relevant
        return self._items[-min(3, top_k) :]


class ConversationStore:
    """複数チャットスレッドを永続保存する軽量ストア."""

    def __init__(self, root: str | Path = "data/app/conversations") -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _file(self, conv_id: str) -> Path:
        safe = re.sub(r"[^a-zA-Z0-9_-]", "", conv_id)
        if not safe:
            raise ValueError("不正な会話IDです。")
        return self.root / f"{safe}.json"

    def create(self, title: str = "新しいチャット") -> dict:
        now = time.time()
        conv = {
            "id": uuid.uuid4().hex[:12],
            "title": title,
            "created_at": now,
            "updated_at": now,
            "messages": [],
            "documents": [],
        }
        self.save(conv)
        return conv

    def get(self, conv_id: str) -> dict | None:
        p = self._file(conv_id)
        if not p.is_file():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def save(self, conv: dict) -> dict:
        conv["updated_at"] = time.time()
        p = self._file(conv["id"])
        p.write_text(json.dumps(conv, ensure_ascii=False, indent=2), encoding="utf-8")
        return conv

    def delete(self, conv_id: str) -> bool:
        p = self._file(conv_id)
        if p.is_file():
            p.unlink()
            return True
        return False

    def list_summaries(self) -> list[dict]:
        items: list[dict] = []
        for p in self.root.glob("*.json"):
            try:
                c = json.loads(p.read_text(encoding="utf-8"))
                items.append(
                    {
                        "id": c["id"],
                        "title": c.get("title", "無題"),
                        "updated_at": c.get("updated_at", 0.0),
                        "message_count": len(c.get("messages", [])),
                        "document_count": len(c.get("documents", [])),
                    }
                )
            except Exception:
                continue
        items.sort(key=lambda x: -x["updated_at"])
        return items
