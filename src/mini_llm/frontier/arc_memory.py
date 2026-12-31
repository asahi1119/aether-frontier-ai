"""ARC: Addressable Recall Compaction (arXiv:2607.25066 着想) — 無劣化 ID アドレス記憶圧縮.

長い自律エージェント実行で過去のツール出力（ファイル全文・検索結果・テストログ）を
雑に要約して情報を捨てる代わりに、以下を分離する:
  1. 追記専用アーカイブ (`ARCArchive`): 原文を 1 文字も劣化させずに不変 ID (`arc_0001` 等) で保存。
  2. アクティブ文脈 (`ARCCitation`): 古くなった巨大出力を極小の引用スタブ
     `[ARC:arc_0001 | source=file_read | 4,280 chars | preview: ... | 復元: recall_arc(arc_id="arc_0001")]`
     へ圧縮し、必要なときだけ ID 指定（＋キーワード行抽出 / オフセット読出）で厳密復元する。
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class ARCEntry:
    arc_id: str
    source: str
    content: str
    chars: int
    lines: int
    created_at: float
    preview: str

    def format_citation(self) -> str:
        """アクティブ文脈に残す極小の ID 付き引用スタブを生成する."""
        return (
            f"[ARC:{self.arc_id} | source={self.source} | {self.chars} chars / {self.lines} lines]\n"
            f"概要: {self.preview}\n"
            f'※原文の厳密復元が必要な場合: <tool_call>{{"name": "recall_arc", "arguments": {{"arc_id": "{self.arc_id}"}}}}</tool_call>'
        )


class ARCArchive:
    """追記専用・ID アドレス指定可能なエージェント観測アーカイブ."""

    def __init__(self, archive_path: Path | None = None, *, compact_threshold: int = 800) -> None:
        self.archive_path = archive_path
        self.compact_threshold = max(200, int(compact_threshold))
        self._entries: dict[str, ARCEntry] = {}
        self._order: list[str] = []
        self._total_saved_chars: int = 0
        self._recall_count: int = 0
        if self.archive_path is not None and self.archive_path.is_file():
            self._load_existing()

    def _load_existing(self) -> None:
        assert self.archive_path is not None
        for ln in self.archive_path.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                d = json.loads(ln)
                ent = ARCEntry(
                    arc_id=str(d["arc_id"]),
                    source=str(d.get("source", "tool")),
                    content=str(d.get("content", "")),
                    chars=int(d.get("chars", len(str(d.get("content", ""))))),
                    lines=int(d.get("lines", 1)),
                    created_at=float(d.get("created_at", 0.0)),
                    preview=str(d.get("preview", "")),
                )
                self._entries[ent.arc_id] = ent
                if ent.arc_id not in self._order:
                    self._order.append(ent.arc_id)
            except Exception:
                continue

    @staticmethod
    def _make_preview(content: str, max_chars: int = 180) -> str:
        clean = " ".join(content.strip().split())
        if len(clean) <= max_chars:
            return clean
        head = clean[: max_chars // 2].rstrip()
        tail = clean[-(max_chars // 2) :].lstrip()
        return f"{head} ... {tail}"

    def store(self, content: str, *, source: str = "tool") -> ARCEntry:
        """原文を不変 ID で追記保存し、ARCEntry を返す."""
        arc_id = f"arc_{len(self._order) + 1:04d}"
        while arc_id in self._entries:
            arc_id = f"arc_{len(self._entries) + 1:04d}"
        ent = ARCEntry(
            arc_id=arc_id,
            source=source,
            content=content,
            chars=len(content),
            lines=max(1, content.count("\n") + 1),
            created_at=time.time(),
            preview=self._make_preview(content),
        )
        self._entries[arc_id] = ent
        self._order.append(arc_id)

        if self.archive_path is not None:
            self.archive_path.parent.mkdir(parents=True, exist_ok=True)
            with self.archive_path.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "arc_id": ent.arc_id,
                            "source": ent.source,
                            "content": ent.content,
                            "chars": ent.chars,
                            "lines": ent.lines,
                            "created_at": ent.created_at,
                            "preview": ent.preview,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        return ent

    def compact_message_if_large(self, content: str, *, source: str = "tool") -> tuple[str, ARCEntry | None]:
        """閾値を超える長文をアーカイブへ無劣化退避し、極小引用スタブへ差し替える."""
        if len(content) <= self.compact_threshold:
            return content, None
        ent = self.store(content, source=source)
        stub = ent.format_citation()
        saved = max(0, len(content) - len(stub))
        self._total_saved_chars += saved
        return stub, ent

    def recall(
        self,
        arc_id: str,
        *,
        query: str = "",
        offset: int = 0,
        limit: int = 2400,
    ) -> tuple[bool, str]:
        """ID 指定でアーカイブ原文を無劣化復元する（任意でキーワード行抽出や範囲読出にも対応）."""
        aid = arc_id.strip()
        ent = self._entries.get(aid)
        if ent is None:
            avail = ", ".join(self._order[-8:]) if self._order else "なし"
            return False, f"ARC ID `{aid}` が見つかりません（利用可能: {avail}）。"

        self._recall_count += 1
        text = ent.content
        q = query.strip()
        if q:
            terms = [t for t in re.split(r"[\s|]+", q) if t]
            matched: list[str] = []
            for idx, ln in enumerate(text.splitlines(), 1):
                low = ln.lower()
                if any(t.lower() in low for t in terms):
                    matched.append(f"[{idx}] {ln}")
            if not matched:
                return True, f"[{aid}] キーワード `{q}` に一致する行はありませんでした（総行数 {ent.lines}）。"
            joined = "\n".join(matched)
            if len(joined) > limit:
                joined = joined[:limit] + "\n...(省略: offset/limit で続きを読めます)"
            return True, f"[{aid} | query={q} | {len(matched)} 行一致]\n{joined}"

        off = max(0, int(offset))
        lim = max(100, min(8000, int(limit)))
        chunk = text[off : off + lim]
        more = f"\n...(残り {len(text) - (off + len(chunk))} chars: offset={off + len(chunk)} で続きを取得可能)" if off + len(chunk) < len(text) else ""
        return True, f"[{aid} | source={ent.source} | {off}..{off + len(chunk)}/{ent.chars} chars]\n{chunk}{more}"

    def stats(self) -> dict[str, Any]:
        return {
            "archived_entries": len(self._entries),
            "saved_chars": self._total_saved_chars,
            "recall_count": self._recall_count,
            "ids": list(self._order),
        }
