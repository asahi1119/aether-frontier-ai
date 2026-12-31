"""万能ローカルフロンティアAI用の自律ツール群.

1. python_exec: 隔離サブプロセスで Python 計算・分析・コード検証を実行
2. web_search: API キー不要の DuckDuckGo Lite / HTML 検索で最新情報を取得
3. web_fetch: Web ページの本文テキストを抽出
4. doc_search / doc_grep: 添付された長文資料に対して PHOTON + ARC 検索を実行
5. memory_save / memory_search: 永続パーソナルメモリへの記録・検索
"""

from __future__ import annotations

import difflib
import html
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from mini_llm.frontier.arc_memory import ARCArchive
from mini_llm.frontier.memory import MemoryStore
from mini_llm.frontier.sandbox import run_python_sandbox
from mini_llm.retrieval import DocumentIndex
from mini_llm.tokenizer import ByteBPETokenizer

_IGNORED_DIRS = {".git", ".venv", "__pycache__", "node_modules", ".pytest_cache", "checkpoints", "data", ".aether_backups"}
_PROTECTED_EDIT_DIRS = {".git", ".venv", "checkpoints", "node_modules", ".aether_backups"}
_TEXT_EXTS = {
    ".py", ".md", ".txt", ".json", ".toml", ".yaml", ".yml",
    ".ts", ".tsx", ".js", ".jsx", ".html", ".css", ".c", ".cpp", ".h", ".bat", ".sh",
}

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


@dataclass
class ToolOutcome:
    name: str
    ok: bool
    output: str


def _strip_html(raw_html: str) -> str:
    text = re.sub(r"<(script|style|noscript|svg)[^>]*>.*?</\1>", " ", raw_html, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<(br|p|div|li|tr|h[1-6])[^>]*>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def web_search_ddg(query: str, max_results: int = 5, timeout_s: float = 12.0) -> ToolOutcome:
    """API キー不要の DuckDuckGo HTML 検索で最新 Web 情報を取得する."""
    q = query.strip()
    if not q:
        return ToolOutcome("web_search", False, "検索クエリが空です。")

    url = "https://html.duckduckgo.com/html/?" + urllib.parse.urlencode({"q": q, "kl": "jp-jp"})
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            page = resp.read().decode("utf-8", errors="replace")
    except Exception as exc:
        return ToolOutcome("web_search", False, f"Web検索に失敗しました: {exc}")

    # DuckDuckGo HTML 結果のタイトル・URL・スニペットを抽出
    links = re.findall(
        r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
        page,
        flags=re.DOTALL | re.IGNORECASE,
    )
    snippets = re.findall(
        r'class="result__snippet"[^>]*>(.*?)</(?:a|div|span)>',
        page,
        flags=re.DOTALL | re.IGNORECASE,
    )

    if not links:
        return ToolOutcome("web_search", True, "該当する検索結果が見つかりませんでした。別のキーワードで試してください。")

    rows: list[str] = []
    for idx, (href, raw_title) in enumerate(links[:max_results], 1):
        # DDG の uddg リダイレクト URL を展開
        parsed = urllib.parse.urlparse(href)
        qs = urllib.parse.parse_qs(parsed.query)
        clean_url = qs.get("uddg", [href])[0]
        title = _strip_html(raw_title)
        snip = _strip_html(snippets[idx - 1]) if idx - 1 < len(snippets) else ""
        rows.append(f"[{idx}] {title}\nURL: {clean_url}\n概要: {snip}")

    return ToolOutcome("web_search", True, "\n\n".join(rows))


def web_fetch_url(url: str, max_chars: int = 4000, timeout_s: float = 12.0) -> ToolOutcome:
    """指定 URL の本文テキストを安全に取得する."""
    u = url.strip()
    if not (u.startswith("http://") or u.startswith("https://")):
        return ToolOutcome("web_fetch", False, "http:// または https:// の URL のみ取得できます。")
    req = urllib.request.Request(u, headers={"User-Agent": _USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            ctype = resp.headers.get("Content-Type", "")
            raw = resp.read(256 * 1024)
            text = raw.decode("utf-8", errors="replace")
            if "html" in ctype.lower() or "<html" in text[:500].lower():
                text = _strip_html(text)
            if len(text) > max_chars:
                text = text[:max_chars] + "\n...(省略)"
            return ToolOutcome("web_fetch", True, text)
    except Exception as exc:
        return ToolOutcome("web_fetch", False, f"ページ取得に失敗しました: {exc}")


class ToolRegistry:
    """エージェントが自律実行できるツール一式を管理・実行する."""

    def __init__(
        self,
        memory_store: MemoryStore,
        doc_index: DocumentIndex | None = None,
        enable_web: bool = True,
        enable_python: bool = True,
        python_timeout_s: float = 8.0,
        workspace_root: str | Path | None = None,
        enable_workspace: bool = False,
        enable_workspace_edit: bool = False,
        arc_archive: ARCArchive | None = None,
    ) -> None:
        self.memory_store = memory_store
        self.doc_index = doc_index
        self.enable_web = enable_web
        self.enable_python = enable_python
        self.python_timeout_s = python_timeout_s
        self.workspace_root = Path(workspace_root).resolve() if workspace_root else None
        self.enable_workspace = bool((enable_workspace or enable_workspace_edit) and self.workspace_root and self.workspace_root.is_dir())
        self.enable_workspace_edit = bool(enable_workspace_edit and self.workspace_root and self.workspace_root.is_dir())
        self.arc_archive = arc_archive
        self._backup_stack: list[tuple[Path, Path | None]] = []

    def _safe_ws_path(self, rel_path: str, for_write: bool = False) -> Path | None:
        if not self.enable_workspace or self.workspace_root is None:
            return None
        cand = (self.workspace_root / (rel_path or ".")).resolve()
        try:
            rel = cand.relative_to(self.workspace_root)
        except ValueError:
            return None
        if for_write and any(part in _PROTECTED_EDIT_DIRS for part in rel.parts):
            return None
        return cand

    def _snapshot_backup(self, target: Path) -> Path | None:
        assert self.workspace_root is not None
        if not target.is_file():
            self._backup_stack.append((target, None))
            return None
        bdir = self.workspace_root / ".aether_backups"
        bdir.mkdir(parents=True, exist_ok=True)
        stamp = f"{int(time.time() * 1000)}_{target.name}.bak"
        bak = bdir / stamp
        bak.write_bytes(target.read_bytes())
        self._backup_stack.append((target, bak))
        return bak

    def describe_for_prompt(self) -> str:
        lines = [
            "必要に応じて以下のツールを呼び出せます。ツールを使うときは、回答の代わりに次の形式だけを出力してください：",
            '<tool_call>{"name": "ツール名", "arguments": {引数JSON}}</tool_call>',
            "",
            "利用可能なツール:",
        ]
        if self.enable_python:
            lines.append(
                '- `python_exec`: {"code": "Pythonコード"} — 計算・データ処理・アルゴリズムの検算や実行テストを行う（暗算せずこれで確かめる）'
            )
            lines.append(
                '- `python_verify`: {"code": "実装コード", "tests": "assert文群"} — 実装コードと境界ケースのテストを分離して自動検証する'
            )
        if self.enable_workspace:
            lines.append(
                '- `file_list`: {"path": "相対パス(省略時は.)"} — ワークスペース内のファイル・フォルダ一覧を表示する'
            )
            lines.append(
                '- `file_read`: {"path": "相対パス", "start_line": 1, "end_line": 120} — ワークスペース内のファイルを行番号付きで読む'
            )
            lines.append(
                '- `file_search`: {"query": "検索語または正規表現", "path": "."} — ワークスペース内のソースコードを横断検索する'
            )
        if self.enable_workspace_edit:
            lines.append(
                '- `file_edit`: {"path": "相対パス", "target": "置換前の完全一致文字列", "replacement": "置換後文字列"} — 既存ファイルを安全に差分編集し自動バックアップと diff を返す'
            )
            lines.append(
                '- `file_write`: {"path": "相対パス", "content": "ファイル全文", "overwrite": false} — 新規ファイル作成（既存上書きは overwrite: true）'
            )
            lines.append(
                '- `file_undo`: {} — 直前の file_edit / file_write を 1 手元に戻す'
            )
            lines.append(
                '- `run_pytest`: {"target": "tests/test_xxx.py (省略時は全件)", "keyword": "任意フィルタ(-k)"} — ワークスペース内で pytest を安全実行して合否とトレースバックを返す'
            )
        if self.enable_web:
            lines.append(
                '- `web_search`: {"query": "検索語"} — 最新のニュース・技術情報・事実を Web 検索する'
            )
            lines.append(
                '- `web_fetch`: {"url": "https://..."} — 検索で見つけた Web ページの本文を読む'
            )
        if self.doc_index is not None:
            lines.append(
                '- `doc_search`: {"query": "検索語"} — 添付文書から意味・語彙が近い行を検索する（PHOTON検索）'
            )
            lines.append(
                '- `doc_grep`: {"pattern": "語1|語2"} — 添付文書から文字列一致する行を検索する（ARC検索）'
            )
        if self.arc_archive is not None:
            lines.append(
                '- `recall_arc`: {"arc_id": "arc_0001", "query": "任意キーワード", "offset": 0, "limit": 2400} — ARC で圧縮退避された過去のツール出力原文を ID 指定で無劣化復元する'
            )
        lines.append(
            '- `memory_save`: {"content": "覚えておく事実", "category": "preference|project|fact"} — ユーザーの好みや重要な前提を長期記憶に保存する'
        )
        lines.append(
            '- `memory_search`: {"query": "検索語"} — 過去の長期記憶から関連情報を検索する'
        )
        return "\n".join(lines)

    def execute(self, name: str, arguments: dict, current_question: str = "") -> ToolOutcome:
        if name == "python_exec":
            if not self.enable_python:
                return ToolOutcome(name, False, "Python実行ツールは現在オフになっています。")
            code = str(arguments.get("code", ""))
            if not code.strip():
                return ToolOutcome(name, False, "code 引数が空です。")
            res = run_python_sandbox(code, timeout_s=self.python_timeout_s)
            return ToolOutcome(name, res.passed, res.feedback_text())

        if name == "python_verify":
            if not self.enable_python:
                return ToolOutcome(name, False, "Python実行ツールは現在オフになっています。")
            code = str(arguments.get("code", ""))
            tests = str(arguments.get("tests", arguments.get("test_code", "")))
            if not code.strip():
                return ToolOutcome(name, False, "code 引数が空です。")
            res = run_python_sandbox(code, test_code=tests, timeout_s=self.python_timeout_s)
            return ToolOutcome(name, res.passed, res.feedback_text())

        if name == "file_list":
            if not self.enable_workspace:
                return ToolOutcome(name, False, "ワークスペース読取は現在オフになっています。")
            rel = str(arguments.get("path", "."))
            target = self._safe_ws_path(rel)
            if target is None or not target.exists():
                return ToolOutcome(name, False, f"パスが見つからないか許可範囲外です: {rel}")
            if target.is_file():
                return ToolOutcome(name, True, f"{target.relative_to(self.workspace_root).as_posix()} ({target.stat().st_size} bytes)")
            entries: list[str] = []
            for p in sorted(target.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
                if p.name in _IGNORED_DIRS:
                    continue
                mark = "/" if p.is_dir() else f" ({p.stat().st_size} B)"
                entries.append(f"{p.relative_to(self.workspace_root).as_posix()}{mark}")
                if len(entries) >= 80:
                    entries.append("...(以下省略)")
                    break
            return ToolOutcome(name, True, "\n".join(entries) if entries else "(空のディレクトリ)")

        if name == "file_read":
            if not self.enable_workspace:
                return ToolOutcome(name, False, "ワークスペース読取は現在オフになっています。")
            rel = str(arguments.get("path", "")).strip()
            target = self._safe_ws_path(rel)
            if target is None or not target.is_file():
                return ToolOutcome(name, False, f"ファイルが見つからないか許可範囲外です: {rel}")
            start = max(1, int(arguments.get("start_line", 1) or 1))
            end = max(start, min(start + 180, int(arguments.get("end_line", start + 120) or (start + 120))))
            lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
            slice_lines = lines[start - 1 : end]
            body = "\n".join(f"[{start + i}] {ln}" for i, ln in enumerate(slice_lines))
            header = f"FILE: {target.relative_to(self.workspace_root).as_posix()} (lines {start}-{min(end, len(lines))}/{len(lines)})"
            return ToolOutcome(name, True, f"{header}\n{body}" if body else f"{header}\n(該当行なし)")

        if name == "file_search":
            if not self.enable_workspace:
                return ToolOutcome(name, False, "ワークスペース読取は現在オフになっています。")
            query = str(arguments.get("query", "")).strip()
            if not query:
                return ToolOutcome(name, False, "query 引数が空です。")
            rel = str(arguments.get("path", "."))
            base = self._safe_ws_path(rel)
            if base is None or not base.exists():
                return ToolOutcome(name, False, f"パスが見つからないか許可範囲外です: {rel}")
            try:
                pat = re.compile(query, re.IGNORECASE)
            except re.error:
                pat = re.compile(re.escape(query), re.IGNORECASE)
            hits: list[str] = []
            files = [base] if base.is_file() else sorted(base.rglob("*"))
            for f in files:
                if not f.is_file() or f.suffix.lower() not in _TEXT_EXTS:
                    continue
                if any(part in _IGNORED_DIRS for part in f.parts):
                    continue
                try:
                    content = f.read_text(encoding="utf-8", errors="replace")
                except Exception:
                    continue
                rel_s = f.relative_to(self.workspace_root).as_posix()
                for ln_no, ln in enumerate(content.splitlines(), 1):
                    if pat.search(ln):
                        hits.append(f"{rel_s}:{ln_no}: {ln.strip()[:160]}")
                        if len(hits) >= 40:
                            break
                if len(hits) >= 40:
                    break
            return ToolOutcome(name, True, "\n".join(hits) if hits else "一致する箇所は見つかりませんでした。")

        if name == "file_edit":
            if not self.enable_workspace_edit:
                return ToolOutcome(name, False, "ワークスペース編集ツールは現在オフになっています。")
            rel = str(arguments.get("path", "")).strip()
            target_str = str(arguments.get("target", ""))
            replacement = str(arguments.get("replacement", ""))
            if not rel or not target_str:
                return ToolOutcome(name, False, "path と target は必須です。")
            fpath = self._safe_ws_path(rel, for_write=True)
            if fpath is None or not fpath.is_file():
                return ToolOutcome(name, False, f"編集対象が見つからないか保護領域です: {rel}")
            before = fpath.read_text(encoding="utf-8", errors="replace")
            count = before.count(target_str)
            if count == 0:
                return ToolOutcome(name, False, "target に一致する箇所が見つかりませんでした。file_read で正確な文字列を確認してください。")
            if count > 1 and not bool(arguments.get("replace_all", False)):
                return ToolOutcome(name, False, f"target が {count} 箇所一致しました。前後の行を含めて一意にするか replace_all: true を指定してください。")
            self._snapshot_backup(fpath)
            after = before.replace(target_str, replacement) if bool(arguments.get("replace_all", False)) else before.replace(target_str, replacement, 1)
            fpath.write_text(after, encoding="utf-8")
            diff_lines = list(
                difflib.unified_diff(
                    before.splitlines(),
                    after.splitlines(),
                    fromfile=f"a/{rel}",
                    tofile=f"b/{rel}",
                    lineterm="",
                    n=2,
                )
            )
            diff_preview = "\n".join(diff_lines[:80])
            return ToolOutcome(name, True, f"編集完了（自動バックアップ済み）:\n{diff_preview}")

        if name == "file_write":
            if not self.enable_workspace_edit:
                return ToolOutcome(name, False, "ワークスペース編集ツールは現在オフになっています。")
            rel = str(arguments.get("path", "")).strip()
            content = str(arguments.get("content", ""))
            overwrite = bool(arguments.get("overwrite", False))
            if not rel:
                return ToolOutcome(name, False, "path は必須です。")
            fpath = self._safe_ws_path(rel, for_write=True)
            if fpath is None:
                return ToolOutcome(name, False, f"許可範囲外または保護領域です: {rel}")
            if fpath.exists() and not overwrite:
                return ToolOutcome(name, False, f"既存ファイルがあります。上書きするには overwrite: true か file_edit を使用してください: {rel}")
            self._snapshot_backup(fpath)
            fpath.parent.mkdir(parents=True, exist_ok=True)
            fpath.write_text(content, encoding="utf-8")
            return ToolOutcome(name, True, f"ファイルを保存しました: {rel} ({len(content)} 文字)")

        if name == "file_undo":
            if not self.enable_workspace_edit:
                return ToolOutcome(name, False, "ワークスペース編集ツールは現在オフになっています。")
            if not self._backup_stack:
                return ToolOutcome(name, False, "戻せる編集履歴がありません。")
            fpath, bak = self._backup_stack.pop()
            if bak is None:
                if fpath.is_file():
                    fpath.unlink()
                return ToolOutcome(name, True, f"新規作成を取り消しました: {fpath.name}")
            if bak.is_file():
                fpath.write_bytes(bak.read_bytes())
                return ToolOutcome(name, True, f"直前の状態へ復元しました: {fpath.name}")
            return ToolOutcome(name, False, "バックアップファイルが見つかりませんでした。")

        if name == "run_pytest":
            if not self.enable_workspace_edit or self.workspace_root is None:
                return ToolOutcome(name, False, "テスト実行ツール（編集/テストモード）は現在オフになっています。")
            target = str(arguments.get("target", "")).strip()
            keyword = str(arguments.get("keyword", "")).strip()
            cmd = [sys.executable, "-B", "-m", "pytest", "-q", "--tb=short"]
            if target:
                safe_t = self._safe_ws_path(target)
                if safe_t is None or not safe_t.exists():
                    return ToolOutcome(name, False, f"テスト対象が見つからないか範囲外です: {target}")
                cmd.append(str(safe_t))
            if keyword:
                if not re.fullmatch(r"[a-zA-Z0-9_ \-\(\)andornot]+", keyword):
                    return ToolOutcome(name, False, "keyword に許可されていない文字が含まれています。")
                cmd.extend(["-k", keyword])
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(self.workspace_root),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=30.0,
                )
                combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
                if len(combined) > 2200:
                    combined = combined[-2200:]
                return ToolOutcome(name, proc.returncode == 0, f"pytest 終了コード {proc.returncode}:\n{combined}")
            except subprocess.TimeoutExpired:
                return ToolOutcome(name, False, "pytest が 30 秒でタイムアウトしました。対象ファイルを絞ってください。")

        if name == "web_search":
            if not self.enable_web:
                return ToolOutcome(name, False, "Web検索ツールは現在オフになっています。")
            return web_search_ddg(str(arguments.get("query", "")))

        if name == "web_fetch":
            if not self.enable_web:
                return ToolOutcome(name, False, "Web取得ツールは現在オフになっています。")
            return web_fetch_url(str(arguments.get("url", "")))

        if name == "doc_search":
            if self.doc_index is None:
                return ToolOutcome(name, False, "参照文書が添付されていません。")
            q = str(arguments.get("query", ""))
            hits = self.doc_index.search(q, top_k=10, exclude_query=current_question)
            if not hits:
                return ToolOutcome(name, True, "該当する行が見つかりませんでした。")
            return ToolOutcome(name, True, "\n".join(f"[{h.line_no}] {h.text}" for h in hits))

        if name == "doc_grep":
            if self.doc_index is None:
                return ToolOutcome(name, False, "参照文書が添付されていません。")
            pat = str(arguments.get("pattern", arguments.get("query", "")))
            hits = self.doc_index.grep(pat, max_lines=15, exclude_query=current_question)
            if not hits:
                return ToolOutcome(name, True, "一致する行がありません。別の語か doc_search を試してください。")
            return ToolOutcome(name, True, "\n".join(f"[{h.line_no}] {h.text}" for h in hits))

        if name == "recall_arc":
            if self.arc_archive is None:
                return ToolOutcome(name, False, "ARC アーカイブが初期化されていません。")
            aid = str(arguments.get("arc_id", "")).strip()
            if not aid:
                return ToolOutcome(name, False, "arc_id を指定してください。")
            q = str(arguments.get("query", ""))
            off = int(arguments.get("offset", 0))
            lim = int(arguments.get("limit", 2400))
            ok, text = self.arc_archive.recall(aid, query=q, offset=off, limit=lim)
            return ToolOutcome(name, ok, text)

        if name == "memory_save":
            content = str(arguments.get("content", "")).strip()
            cat = str(arguments.get("category", "general"))
            if not content:
                return ToolOutcome(name, False, "保存する内容が空です。")
            item = self.memory_store.add(content, category=cat)
            return ToolOutcome(name, True, f"長期記憶に保存しました (id={item.id}): {item.content}")

        if name == "memory_search":
            q = str(arguments.get("query", ""))
            hits = self.memory_store.search(q, top_k=6)
            if not hits:
                return ToolOutcome(name, True, "該当する長期記憶はまだありません。")
            return ToolOutcome(name, True, "\n".join(f"- ({h.category}) {h.content}" for h in hits))

        return ToolOutcome(name, False, f"未知のツールです: {name}")


def build_doc_index(documents: list[dict]) -> DocumentIndex | None:
    """会話に添付された複数ドキュメントを PHOTON DocumentIndex へ統合する."""
    if not documents:
        return None
    parts = []
    for doc in documents:
        name = doc.get("name", "document")
        content = str(doc.get("content", "")).strip()
        if content:
            parts.append(f"=== DOCUMENT: {name} ===\n{content}")
    if not parts:
        return None
    return DocumentIndex("\n\n".join(parts), tokenizer=ByteBPETokenizer(), model=None)
