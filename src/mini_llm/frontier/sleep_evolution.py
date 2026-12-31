"""Aether v5.0 SleepEvolutionEngine — 寝ている間に失敗から自動で学び、忘却ゼロで脳へ焼き込む睡眠進化エンジン.

ワークフロー:
  1. 蓄積 (Record):
       日々の対話や Overdrive 自己修復で「最初につまずいたが解決できた難問・コード・ルール」を
       `data/app/sleep_lessons.jsonl` に自動蓄積する。
  2. 非回帰検証ゲート (Sandbox Verification Gate):
       コード付き教訓は、焼き込む前に必ず Python サンドボックスで再実行し、
       100% 通過した検証済み知識だけを昇格させる（誤学習・回帰をゼロ防止）。
  3. ゼロ忘却 L3 焼き込み (Zero-Replay S²-AdaptiveOrthoSlot Consolidation):
       検証通過済みの教訓を L3 学習キューへ投入し、`run_continual_queue_training` で
       `S²-AdaptiveOrthoSlot` セッション＆`.aether1b` メモリカートリッジへ自動統合。
       さらに `UniversalAgent` の L3 永続記憶検索からも即座に想起可能になる！
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from mini_llm.frontier.l3_worker import load_l3_knowledge_items, run_continual_queue_training
from mini_llm.frontier.sandbox import run_python_sandbox


class SleepEvolutionEngine:
    """失敗・自己修復ログから検証済み教訓を自動抽出し、Zero-Replay L3 焼き込みを行う睡眠進化エンジン."""

    def __init__(self, workspace_root: Path | str) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.app_dir = self.workspace_root / "data" / "app"
        self.app_dir.mkdir(parents=True, exist_ok=True)
        self.lessons_path = self.app_dir / "sleep_lessons.jsonl"
        self.log_path = self.app_dir / "sleep_evolution_log.json"

    def _load_lessons(self) -> list[dict[str, Any]]:
        if not self.lessons_path.is_file():
            return []
        rows: list[dict[str, Any]] = []
        for ln in self.lessons_path.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                rows.append(json.loads(ln))
            except Exception:
                continue
        return rows

    def _save_lessons(self, rows: list[dict[str, Any]]) -> None:
        text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows)
        self.lessons_path.write_text((text + "\n") if text else "", encoding="utf-8")

    def record_solved_lesson(
        self,
        *,
        problem_id: str,
        question: str,
        verified_code: str,
        verification_tests: str = "",
        error_before: str = "",
    ) -> dict[str, Any]:
        """自己修復で解決した難問・検証済みコードを睡眠進化キューへ記録する."""
        entry = {
            "id": problem_id,
            "question": question.strip(),
            "code": verified_code.strip(),
            "tests": verification_tests.strip(),
            "error_before": error_before.strip()[:300],
            "created_at": time.time(),
            "consolidated": False,
        }
        with self.lessons_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def get_status(self) -> dict[str, Any]:
        rows = self._load_lessons()
        pending = [r for r in rows if not r.get("consolidated")]
        done = [r for r in rows if r.get("consolidated")]
        history: list[dict[str, Any]] = []
        if self.log_path.is_file():
            try:
                history = json.loads(self.log_path.read_text(encoding="utf-8"))
            except Exception:
                history = []
        l3_trained = load_l3_knowledge_items(self.workspace_root, include_pending=False)
        return {
            "pending_lessons": len(pending),
            "consolidated_lessons": len(done),
            "total_sleep_cycles": len(history),
            "last_cycle": history[-1] if history else None,
            "l3_trained_knowledge_count": len(l3_trained),
        }

    def run_sleep_cycle(
        self,
        *,
        mode: str = "fast_session",
        label: str | None = None,
    ) -> dict[str, Any]:
        """睡眠進化サイクルを実行: サンドボックス非回帰検証 → L3 S²-AdaptiveOrthoSlot 焼き込み → カートリッジ更新."""
        t0 = time.perf_counter()
        rows = self._load_lessons()
        pending_indices = [i for i, r in enumerate(rows) if not r.get("consolidated")]
        if not pending_indices:
            return {
                "ok": False,
                "error": "未統合の睡眠教訓がありません。難問の自己修復やルール追加後に実行してください。",
                "verified": 0,
                "rejected": 0,
            }

        verified_entries: list[dict[str, Any]] = []
        verified_row_indices: list[int] = []
        rejected_ids: list[str] = []

        for idx in pending_indices:
            r = rows[idx]
            code = str(r.get("code", "")).strip()
            tests = str(r.get("tests", "")).strip()
            if code:
                script = code + ("\n\n" + tests if tests else "") + "\n"
                sbx = run_python_sandbox(script, timeout_s=6.0)
                if not sbx.passed:
                    rejected_ids.append(str(r.get("id", idx)))
                    continue
            # 検証通過した教訓を L3 QA 形式へ変換（まだ consolidated=True にしない: 学習成功後のみ確定！）
            q_short = str(r.get("question", ""))[:260]
            ans_body = f"検証済み解決パターン ({r.get('id', 'lesson')}):\n```python\n{code}\n```" if code else str(r.get("answer", ""))
            verified_entries.append(
                {
                    "q": f"[{r.get('id', 'lesson')}] {q_short}",
                    "a": ans_body,
                    "label": f"sleep_{r.get('id', 'lesson')}",
                    "verified": True,
                }
            )
            verified_row_indices.append(idx)

        if not verified_entries:
            return {
                "ok": False,
                "error": "サンドボックス非回帰ゲートを通過した教訓がありませんでした。",
                "verified": 0,
                "rejected": len(rejected_ids),
                "rejected_ids": rejected_ids,
            }

        # 検証通過済み教訓を L3 キューへ追記して即座に S²-AdaptiveOrthoSlot 焼き込み
        q_path = self.app_dir / "continual_queue.jsonl"
        with q_path.open("a", encoding="utf-8") as fh:
            for item in verified_entries:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")

        train_res = run_continual_queue_training(
            self.workspace_root,
            mode=mode,
            round_label=label or f"sleep_evolve_{int(time.time())}",
        )
        # 学習・アーカイブが確実に成功したときだけ consolidated=True を確定（失敗時は未統合のまま再試行可能）
        if train_res.get("ok"):
            now_ts = time.time()
            for idx in verified_row_indices:
                rows[idx]["consolidated"] = True
                rows[idx]["consolidated_at"] = now_ts
            self._save_lessons(rows)

        cycle_rec = {
            "ok": bool(train_res.get("ok")),
            "timestamp": time.time(),
            "mode": mode,
            "simulation_mode": mode == "fast_session",
            "weight_updated": mode == "hf_1.7b" and bool(train_res.get("ok")),
            "verified": len(verified_entries),
            "rejected": len(rejected_ids),
            "rejected_ids": rejected_ids,
            "round_count": train_res.get("round_count", 0),
            "collision_rate": train_res.get("collision_rate", 0.0),
            "slot_occupancy": train_res.get("slot_occupancy", 0.0),
            "cartridge_path": train_res.get("cartridge_path", ""),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }

        history: list[dict[str, Any]] = []
        if self.log_path.is_file():
            try:
                history = json.loads(self.log_path.read_text(encoding="utf-8"))
            except Exception:
                history = []
        history.append(cycle_rec)
        self.log_path.write_text(json.dumps(history[-50:], indent=2, ensure_ascii=False), encoding="utf-8")
        return cycle_rec
