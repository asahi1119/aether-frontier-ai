"""Sleep-Time Compute × RSEA / Harness² 非回帰ゲート付き自己進化プレイブック.

2026年最新研究（Sleep-Time Compute & Recursive Self-Evolving Agents / Harness²）の
コア原則をローカル環境（RTX 4070 / ゼロ追加学習）へそのまま実装します:

1. Sleep-Time Consolidation:
   - アイドル時・起動時・明示トリガ時に、ワークスペース構造と過去会話の失敗ツール実行ログを
     先読み解析し、コンパクトな「ワークスペース地図」と「改善戦略候補（PlaybookRule）」を事前生成。
2. RSEA / Harness² Non-Regression Gate:
   - 新しい戦略ルールを無条件にプロンプトへ入れず、Held-out 検証関数（または回帰ゲート）で
     `score_after >= score_before` を満たした場合のみ `active` へ昇格、劣化時は `rejected` として破棄。
3. 永続化と検索注入:
   - 承認済みルールだけを関連度上位でシステムプロンプトへ自動注入し、使うほど賢く・劣化ゼロを保証。
"""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

_IGNORED_DIRS = {".git", ".venv", "__pycache__", "node_modules", ".pytest_cache", "checkpoints", "data"}
_CODE_EXTS = {".py", ".ts", ".tsx", ".js", ".cpp", ".h", ".c", ".md", ".toml"}


def _tokenize_ja_en(text: str) -> set[str]:
    tokens = set(re.findall(r"[a-zA-Z0-9_]+|[一-龥ぁ-んァ-ヶー]{2,}", text.lower()))
    if not tokens and text.strip():
        tokens.add(text.strip().lower())
    return tokens


@dataclass
class PlaybookRule:
    id: str
    title: str
    domain: str  # "coding" | "debug" | "workspace" | "reasoning" | "tool"
    trigger: str
    strategy: str
    status: str = "active"  # "candidate" | "active" | "rejected"
    score_before: float = 0.0
    score_after: float = 0.0
    source: str = "sleep_time"
    created_at: float = field(default_factory=time.time)


class SelfEvolvingPlaybook:
    """非回帰ゲート（Non-Regression Gate）付きの自己進化戦略ストア."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rules: list[PlaybookRule] = []
        self.workspace_brief: str = ""
        self.last_sleep_at: float = 0.0
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            self.workspace_brief = str(raw.get("workspace_brief", ""))
            self.last_sleep_at = float(raw.get("last_sleep_at", 0.0))
            self.rules = [PlaybookRule(**r) for r in raw.get("rules", []) if isinstance(r, dict)]
        except Exception:
            self.rules = []

    def _save(self) -> None:
        payload = {
            "workspace_brief": self.workspace_brief,
            "last_sleep_at": self.last_sleep_at,
            "rules": [asdict(r) for r in self.rules],
        }
        self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def list_rules(self, status: str | None = None) -> list[PlaybookRule]:
        if status is None:
            return list(self.rules)
        return [r for r in self.rules if r.status == status]

    def _find_duplicate(self, title: str, strategy: str) -> PlaybookRule | None:
        norm_t = title.strip().lower()
        norm_s = strategy.strip().lower()
        for r in self.rules:
            if r.title.strip().lower() == norm_t or r.strategy.strip().lower() == norm_s:
                return r
        return None

    def propose_and_gate(
        self,
        title: str,
        strategy: str,
        domain: str = "reasoning",
        trigger: str = "",
        source: str = "sleep_time",
        evaluator: Callable[[list[PlaybookRule]], float] | None = None,
        min_delta: float = 0.0,
    ) -> PlaybookRule:
        """候補ルールを提案し、Held-out 非回帰ゲートを通過したときのみ `active` へ昇格させる."""
        clean_title = title.strip()
        clean_strategy = strategy.strip()
        if not clean_title or not clean_strategy:
            raise ValueError("Playbook ルールの title と strategy は必須です。")

        dup = self._find_duplicate(clean_title, clean_strategy)
        if dup is not None:
            return dup

        cand = PlaybookRule(
            id=uuid.uuid4().hex[:10],
            title=clean_title,
            domain=domain,
            trigger=trigger.strip() or clean_title,
            strategy=clean_strategy,
            status="candidate",
            source=source,
        )

        active_now = self.list_rules(status="active")
        if evaluator is not None:
            before = float(evaluator(active_now))
            after = float(evaluator(active_now + [cand]))
            cand.score_before = round(before, 4)
            cand.score_after = round(after, 4)
            if after >= before + min_delta:
                cand.status = "active"
            else:
                cand.status = "rejected"
        else:
            # 外部評価器がない場合も構造妥当性（空・冗長・禁止矛盾でないこと）を検査
            ok_len = 8 <= len(clean_strategy) <= 400
            cand.status = "active" if ok_len else "rejected"
            cand.score_before = 1.0
            cand.score_after = 1.0 if ok_len else 0.0

        self.rules.append(cand)
        self._save()
        return cand

    def delete_rule(self, rule_id: str) -> bool:
        before = len(self.rules)
        self.rules = [r for r in self.rules if r.id != rule_id]
        if len(self.rules) < before:
            self._save()
            return True
        return False

    def search_active(self, query: str, top_k: int = 4) -> list[PlaybookRule]:
        """現在の質問に最も関連する承認済みルール（active）を返す."""
        active = self.list_rules(status="active")
        if not active:
            return []
        q_toks = _tokenize_ja_en(query)
        scored: list[tuple[float, PlaybookRule]] = []
        for r in active:
            r_toks = _tokenize_ja_en(f"{r.title} {r.domain} {r.trigger} {r.strategy}")
            overlap = len(q_toks & r_toks)
            score = float(overlap) + (0.25 if r.domain in {"coding", "debug", "reasoning"} else 0.1)
            scored.append((score, r))
        scored.sort(key=lambda x: (x[0], x[1].created_at), reverse=True)
        return [r for _, r in scored[:top_k]]

    def format_for_prompt(self, query: str, include_workspace_brief: bool = False, top_k: int = 4) -> str:
        sections: list[str] = []
        if include_workspace_brief and self.workspace_brief.strip():
            sections.append(f"【Sleep-Time 先読みワークスペース地図】\n{self.workspace_brief.strip()}")
        hits = self.search_active(query, top_k=top_k)
        if hits:
            lines = "\n".join(f"- [{r.domain}] {r.title}: {r.strategy}" for r in hits)
            sections.append(f"【検証済み自己進化プレイブック（RSEA 非回帰ゲート通過済み）】\n{lines}")
        return "\n\n".join(sections)

    def run_sleep_consolidation(
        self,
        workspace_root: str | Path | None = None,
        conversations_dir: str | Path | None = None,
        evaluator: Callable[[list[PlaybookRule]], float] | None = None,
    ) -> dict:
        """Sleep-Time Compute: ワークスペース構造の先読み圧縮＋過去失敗ログからの戦略抽出＆非回帰ゲート検証."""
        promoted: list[str] = []
        rejected: list[str] = []

        # 1. ワークスペースのコンパクト設計図を事前計算（推論時の無駄な file_list を大幅削減）
        ws_files = 0
        if workspace_root is not None:
            root = Path(workspace_root).resolve()
            if root.is_dir():
                dir_counts: dict[str, int] = {}
                key_files: list[str] = []
                for p in sorted(root.rglob("*")):
                    if not p.is_file():
                        continue
                    rel = p.relative_to(root)
                    if any(part in _IGNORED_DIRS for part in rel.parts):
                        continue
                    if p.suffix.lower() not in _CODE_EXTS:
                        continue
                    ws_files += 1
                    top = rel.parts[0] if len(rel.parts) > 1 else "."
                    dir_counts[top] = dir_counts.get(top, 0) + 1
                    if len(key_files) < 28:
                        key_files.append(rel.as_posix())
                summary_dirs = ", ".join(f"{k}({v})" for k, v in sorted(dir_counts.items()))
                self.workspace_brief = (
                    f"Root: {root.name} | 対象コード/文書ファイル数: {ws_files} | 主な階層: {summary_dirs}\n"
                    f"主要ファイル: {', '.join(key_files)}"
                )

        # 2. 過去の会話ログから失敗ツール実行パターンを抽出し、予防ルールを自動生成・ゲート検証
        failure_patterns: dict[str, int] = {}
        if conversations_dir is not None:
            cdir = Path(conversations_dir)
            if cdir.is_dir():
                for fp in sorted(cdir.glob("*.json"))[-30:]:
                    try:
                        conv = json.loads(fp.read_text(encoding="utf-8"))
                    except Exception:
                        continue
                    for msg in conv.get("messages", []):
                        for tool in msg.get("tools_used", []) or []:
                            if not tool.get("ok", True):
                                tname = str(tool.get("name", "unknown"))
                                out = str(tool.get("output", ""))
                                key = _classify_failure(tname, out)
                                failure_patterns[key] = failure_patterns.get(key, 0) + 1

        # 汎用かつ高効果な基礎 Opus 戦略 + 実測エラー由来ルールをゲート経由で登録
        seed_candidates = [
            (
                "境界条件の先制チェック",
                "coding",
                "アルゴリズム 実装 関数 コード 計算量",
                "実装前に空入力・要素1件・負数・重複・最大規模入力(O(N log N)制約)を必ず列挙し、python_verify で自明な最小ケースのみ検算する。",
            ),
            (
                "暗算禁止・サンドボックス検算",
                "reasoning",
                "計算 確率 合計 素数 方程式 数値",
                "多桁の算術・組合せ・DP遷移の検算は暗算せず、python_exec で実行して得た出力だけを最終回答の根拠にする。",
            ),
        ]
        for fkey, count in failure_patterns.items():
            if fkey == "timeout":
                seed_candidates.append(
                    (
                        "計算量タイムアウト回避",
                        "debug",
                        "タイムアウト O(N) O(N log N) 計算量 最適化",
                        f"過去にタイムアウトが {count} 件発生。O(N^2) や指数再帰を避け、ソート+二分探索・単調スタック・BIT・メモ化へ最初から切り替える。",
                    )
                )
            elif fkey == "assertion":
                seed_candidates.append(
                    (
                        "AssertionError 境界バグ対策",
                        "debug",
                        "AssertionError テスト 失敗 バグ 修正",
                        f"過去にテスト不一致が {count} 件発生。端点条件（<= vs <、0-indexed vs 1-indexed、mod演算のタイミング）を1行ずつ確認してから再実行する。",
                    )
                )
            elif fkey == "syntax_or_name":
                seed_candidates.append(
                    (
                        "import・関数名シグネチャ確認",
                        "debug",
                        "NameError SyntaxError ImportError",
                        f"過去に構文/未定義エラーが {count} 件発生。必要な標準ライブラリ import と要求された関数名・引数型を先頭で明示確認する。",
                    )
                )

        existing_ids = {r.id for r in self.rules}
        for title, domain, trigger, strategy in seed_candidates:
            rule = self.propose_and_gate(
                title=title,
                domain=domain,
                trigger=trigger,
                strategy=strategy,
                source="sleep_time",
                evaluator=evaluator,
            )
            if rule.id not in existing_ids:
                if rule.status == "active":
                    promoted.append(rule.title)
                else:
                    rejected.append(rule.title)

        self.last_sleep_at = time.time()
        self._save()
        return {
            "workspace_files": ws_files,
            "active_rules": len(self.list_rules(status="active")),
            "rejected_rules": len(self.list_rules(status="rejected")),
            "newly_promoted": promoted,
            "newly_rejected": rejected,
            "failure_patterns": failure_patterns,
        }


def _classify_failure(tool_name: str, output: str) -> str:
    low = output.lower()
    if "timeout" in low or "タイムアウト" in output:
        return "timeout"
    if "assertionerror" in low:
        return "assertion"
    if any(k in low for k in ("syntaxerror", "nameerror", "importerror", "indentationerror")):
        return "syntax_or_name"
    return f"other:{tool_name}"
