"""万能ローカルフロンティアAIの自律エージェントコア（UniversalAgent）.

特徴:
- ストリーミングイベント（status / thinking / tool_call / tool_result / token / done）を逐次生成
- ツール自律実行（Python検算・Web検索・Web取得・PHOTON長文検索・長期記憶保存/検索）
- Adaptive Deep Thinking（fast / auto / deep）: 簡単な会話は即答、難問や複雑タスクは自動で <think> 深思考
- PHOTON Exact Window: 添付文書が短ければ全文、長ければ重要行抽出＋質問保持で自動注入
- 永続パーソナルメモリを関連度検索して自動コンテキスト統合
"""

from __future__ import annotations

import json
import queue
import re
import threading
import time
from pathlib import Path
from typing import Iterator

from mini_llm.frontier.arc_memory import ARCArchive
from mini_llm.frontier.backends import LLMBackend
from mini_llm.frontier.l3_worker import retrieve_l3_knowledge_for_prompt
from mini_llm.frontier.memory import MemoryStore
from mini_llm.frontier.playbook import SelfEvolvingPlaybook
from mini_llm.frontier.sandbox import extract_python_blocks, run_python_sandbox
from mini_llm.frontier.tools import ToolRegistry, build_doc_index
from mini_llm.frontier.verifiers import ConstraintVerifier
from mini_llm.frontier_theories import EntropyAdaptiveController

_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_DEEP_HINT_RE = re.compile(
    r"(設計|アルゴリズム|実装|バグ|証明|方程式|最適化|比較分析|詳しく解説|なぜ|徹底|ステップバイステップ|確率|計算|リファクタ|アーキテクチャ|推論)",
    re.IGNORECASE,
)

OPUS_CRITIC_PROMPT = """あなたは極めて厳格なシニアレビューアー（Opus Critic）です。
ユーザーの質問とアシスタントの回答案を照合し、以下を検証してください：
1. 論理の飛躍、計算ミス、エッジケース漏れ、コードのバグはないか？
2. ユーザーの制約（計算量・要件・言語・フォーマット）をすべて満たしているか？
3. 未検証の憶測を断定していないか？

問題がなければ1行目に `APPROVED` だけを書いてください。
明確な誤り・漏れ・改善すべきバグがある場合のみ、1行目に `NEEDS_REVISION` と書き、2行目以降に具体的な問題点と修正指示を簡潔に箇条書きしてください。"""


def parse_tool_call(text: str) -> tuple[str, dict] | None:
    """モデル出力から `<tool_call>{...}</tool_call>` を検出して (name, arguments) を返す."""
    m = _TOOL_CALL_TAG_RE.search(text)
    if not m:
        return None
    raw_json = m.group(1).strip()
    try:
        obj = json.loads(raw_json)
    except json.JSONDecodeError:
        # 末尾のカンマや軽微な崩れを緩和パース
        cleaned = re.sub(r",\s*}", "}", raw_json)
        try:
            obj = json.loads(cleaned)
        except json.JSONDecodeError:
            return None
    if not isinstance(obj, dict) or not obj.get("name"):
        return None
    args = obj.get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {"input": args}
    return str(obj["name"]).strip(), (args if isinstance(args, dict) else {})


def split_thinking_and_answer(text: str) -> tuple[str, str]:
    """モデル応答から `<think>...</think>` と最終本文を分離する."""
    thinks = [m.group(1).strip() for m in _THINK_BLOCK_RE.finditer(text) if m.group(1).strip()]
    body = _THINK_BLOCK_RE.sub("", text).strip()
    return "\n\n".join(thinks), body


class UniversalAgent:
    """手元の RTX 4070 で Claude / ChatGPT のように万能に働くローカルフロンティアエージェント."""

    def __init__(
        self,
        backend: LLMBackend,
        memory_store: MemoryStore,
        max_tool_steps: int = 8,
        workspace_root: str | Path | None = None,
        playbook: SelfEvolvingPlaybook | None = None,
    ) -> None:
        self.backend = backend
        self.memory_store = memory_store
        self.max_tool_steps = max_tool_steps
        self.workspace_root = Path(workspace_root).resolve() if workspace_root else Path.cwd().resolve()
        self.playbook = playbook

    @staticmethod
    def decide_thinking(thinking_mode: str, user_message: str, step: int) -> bool:
        if thinking_mode in {"deep", "opus"}:
            return True
        if thinking_mode == "fast":
            return False
        # auto: 難しそうな質問やツール後の統合ステップだけ思考モードへ自動昇格
        return bool(_DEEP_HINT_RE.search(user_message)) or len(user_message) > 220 or step >= 2

    def _build_system_prompt(
        self,
        user_message: str,
        tools: ToolRegistry,
        has_docs: bool,
        opus_mode: bool = False,
    ) -> str:
        sections = [
            "あなたはローカル環境で動作する世界最高水準の万能AIアシスタント（Aether Frontier AI v3）です。",
            "日常の相談・調査・文章作成・コーディング・数学・長文分析まで、誠実かつ簡潔で分かりやすい日本語で回答してください。",
            "重要な行動原則:",
            "1. 計算・アルゴリズム・コード検証は暗算に頼らず、積極的に `python_exec` / `python_verify` で実際に動かして確かめること。",
            "2. 最新情報や不確かな外部事実は推測せず、`web_search`（必要なら `web_fetch`）で調べてURL付きで答えること。",
            "3. ユーザーが自分の好み・環境・継続的な前提を教えてくれたら `memory_save` で長期記憶に残すこと。",
            "4. ツールを使うときは説明文を長々書かず、`<tool_call>{...}</tool_call>` だけを出力すること。ツールが不要ならそのまま最終回答を書くこと。",
        ]
        if opus_mode:
            sections.extend(
                [
                    "",
                    "【Opus 自律思考モード（System-2 行動規律）】",
                    "- いきなり書き始めず、まず問題の制約・境界条件（空入力・極端値・計算量・反例）を分解してから方針を決めること。",
                    "- コードを書く場合は、必ず `python_verify`（実装 + 境界ケース assert）で自己テストし、1件でも失敗したら原因を診断して通るまで修正すること。",
                    "- コードベースやファイルに関する質問・修正では、推測せず `file_list` / `file_search` / `file_read` で実物を確認し、編集可能時は `file_edit` → `run_pytest` でテスト通過まで完結させること。",
                    "- 最終回答は結論・根拠・検証結果が明確な構成で簡潔にまとめること。",
                ]
            )
        if has_docs:
            sections.append(
                "5. 添付文書に関する質問は必ず原文（行番号 `[N]`）を根拠にし、足りない部分は `doc_search` / `doc_grep` で探し直すこと。"
            )

        # 関連する長期記憶を自動注入
        memories = self.memory_store.search(user_message, top_k=5)
        if memories:
            mem_lines = "\n".join(f"- ({m.category}) {m.content}" for m in memories)
            sections.append(f"\n【あなたの長期記憶（ユーザーに関する既知の前提）】\n{mem_lines}")

        # L3 S²-AdaptiveOrthoSlot 学習済み知識（Unified PHOTON L1 誤発火ゼロ検索）を自動注入
        l3_hits = retrieve_l3_knowledge_for_prompt(self.workspace_root, user_message, top_k=4)
        if l3_hits:
            l3_lines = "\n".join(
                f"- [{h['status']}/{h['label']}] Q: {h['q']} => A: {h['a']}"
                for h in l3_hits
            )
            sections.append(
                "\n【L3 S²-AdaptiveOrthoSlot 学習済み知識（Zero-Replay 永続記憶・最優先で正確に反映すること）】\n"
                + l3_lines
            )

        # Sleep-Time Compute + RSEA 非回帰ゲート通過済みの自己進化プレイブックを自動注入
        if self.playbook is not None:
            pb_text = self.playbook.format_for_prompt(
                user_message,
                include_workspace_brief=tools.enable_workspace,
                top_k=4,
            )
            if pb_text:
                sections.append("\n" + pb_text)

        sections.append("\n" + tools.describe_for_prompt())
        return "\n".join(sections)

    def stream_turn(
        self,
        history: list[dict[str, str]],
        user_message: str,
        documents: list[dict] | None = None,
        thinking_mode: str = "auto",  # "fast" | "auto" | "deep" | "opus"
        enable_web: bool = True,
        enable_python: bool = True,
        enable_workspace: bool = False,
        enable_workspace_edit: bool = False,
        max_tokens: int = 1280,
        temperature: float = 0.2,
    ) -> Iterator[dict]:
        """1 ターンの自律エージェント実行をイベントストリームで配信する."""
        t0 = time.perf_counter()
        opus_mode = thinking_mode == "opus"
        doc_index = build_doc_index(documents or [])
        arc_archive = ARCArchive(compact_threshold=650)
        tools = ToolRegistry(
            memory_store=self.memory_store,
            doc_index=doc_index,
            enable_web=enable_web,
            enable_python=enable_python,
            workspace_root=self.workspace_root,
            enable_workspace=enable_workspace,
            enable_workspace_edit=enable_workspace_edit,
            arc_archive=arc_archive,
        )

        system_prompt = self._build_system_prompt(
            user_message,
            tools,
            has_docs=(doc_index is not None),
            opus_mode=opus_mode,
        )
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]

        # 直近の会話履歴（長すぎる場合は最新 10 ターン）を引き継ぐ
        for msg in history[-10:]:
            role = msg.get("role", "user")
            if role in {"user", "assistant"}:
                messages.append({"role": role, "content": str(msg.get("content", ""))})

        # 添付文書があれば PHOTON Exact Window（短い文書は全文、長い文書は重要行＋質問保持）を自動構築
        user_payload = user_message
        if doc_index is not None:
            ctx_text, meta = doc_index.build_exact_context(user_message, token_budget=3200)
            yield {
                "type": "status",
                "text": f"PHOTON 文脈構築: {meta['mode']} ({meta['kept_lines']}/{meta['total_lines']} 行)",
            }
            user_payload = f"【添付文書（合計 {len(doc_index.lines)} 行）】\n{ctx_text}"
        messages.append({"role": "user", "content": user_payload})

        all_thinking: list[str] = []
        tools_used: list[dict] = []
        final_answer = ""
        auto_verify_attempts = 0
        constraint_verify_attempts = 0
        critic_ran = False
        python_verified_already = False
        adaptive_ctrl = EntropyAdaptiveController()
        refrain_warnings = 0
        tool_result_msg_indices: list[tuple[int, str]] = []

        for step in range(self.max_tool_steps + 1):
            use_think = self.decide_thinking(thinking_mode, user_message, step)
            budget = max(max_tokens, 2048 if opus_mode else 1600) if use_think else max_tokens
            mode_label = "Opus深思考" if opus_mode else ("深思考" if use_think else "高速")
            yield {
                "type": "status",
                "text": f"推論中 (Step {step + 1}, {mode_label})...",
            }

            # バックエンドのストリーミングをキュー経由でリアルタイム転送
            piece_q: queue.Queue[str | None] = queue.Queue()
            gen_box: dict = {}

            def _worker(cur_msgs=list(messages), cur_think=use_think, cur_budget=budget) -> None:
                try:
                    gen_box["res"] = self.backend.generate(
                        messages=cur_msgs,
                        max_tokens=cur_budget,
                        temperature=temperature,
                        seed=42 + step * 31,
                        enable_thinking=cur_think,
                        on_piece=piece_q.put,
                    )
                except Exception as exc:
                    gen_box["err"] = exc
                finally:
                    piece_q.put(None)

            th = threading.Thread(target=_worker, daemon=True)
            th.start()

            raw_buf = ""
            emitted_body_len = 0
            emitted_think_len = 0
            in_tool_candidate = False
            # Opus モードで自動検証・Critic が走り得るドラフト段階では一旦トークン出力を確定後に送る
            defer_stream = opus_mode and not critic_ran and step < self.max_tool_steps

            while True:
                piece = piece_q.get()
                if piece is None:
                    break
                raw_buf += piece

                # `<tool_call>` が出始めたら最終本文としてのストリーミングを保留する
                if "<tool_call" in raw_buf.lower():
                    in_tool_candidate = True

                # `<think>` と本文の増分ストリーミング
                if use_think and "</think>" not in raw_buf:
                    clean_t = raw_buf.replace("<think>", "")
                    if len(clean_t) > emitted_think_len:
                        yield {"type": "thinking", "delta": clean_t[emitted_think_len:]}
                        emitted_think_len = len(clean_t)
                elif not in_tool_candidate and not defer_stream:
                    t_part, b_part = split_thinking_and_answer(raw_buf)
                    if len(t_part) > emitted_think_len:
                        yield {"type": "thinking", "delta": t_part[emitted_think_len:]}
                        emitted_think_len = len(t_part)
                    # タグ途中（`<tool` 等）をそのまま流さないための安全ガード
                    safe_b = re.sub(r"<[a-z_/]*$", "", b_part, flags=re.IGNORECASE)
                    if len(safe_b) > emitted_body_len:
                        yield {"type": "token", "delta": safe_b[emitted_body_len:]}
                        emitted_body_len = len(safe_b)

            th.join()
            if "err" in gen_box:
                raise gen_box["err"]

            full_text = gen_box["res"].text.strip()
            think_text, body_text = split_thinking_and_answer(full_text)
            if think_text:
                all_thinking.append(think_text)
                if adaptive_ctrl.detect_refrain_redundancy(think_text):
                    refrain_warnings += 1
                    yield {
                        "type": "status",
                        "text": f"⚡ REFRAIN 過思考ループ検知 ({adaptive_ctrl.trace.exit_reason})",
                    }

            tool_req = parse_tool_call(body_text) or parse_tool_call(full_text)
            if tool_req is None or step == self.max_tool_steps:
                # Frontier v6: 厳密出力制約（JSON・CSV・文字数・箇条書き・禁止文字等）を Python で自動検証＆修復
                if (
                    ConstraintVerifier.has_strict_constraints(user_message)
                    and constraint_verify_attempts < 2
                    and step < self.max_tool_steps
                ):
                    rep = ConstraintVerifier.verify(user_message, body_text)
                    if rep.checks_run > 0:
                        constraint_verify_attempts += 1
                        c_meta = {"checks": rep.checks_run, "attempt": constraint_verify_attempts}
                        yield {"type": "status", "text": f"📐 制約プログラム検証 (試行 {constraint_verify_attempts})..."}
                        yield {"type": "tool_call", "name": "v6_constraint_verify", "arguments": c_meta}
                        out_msg = (
                            f"ALL {rep.checks_run} CONSTRAINTS PASSED ({', '.join(rep.detected_constraints)})"
                            if rep.passed
                            else "\n".join(rep.violations)
                        )
                        tools_used.append(
                            {
                                "name": "v6_constraint_verify",
                                "arguments": c_meta,
                                "ok": rep.passed,
                                "output": out_msg,
                            }
                        )
                        yield {
                            "type": "tool_result",
                            "name": "v6_constraint_verify",
                            "ok": rep.passed,
                            "output": out_msg,
                        }
                        if not rep.passed:
                            messages.append({"role": "assistant", "content": body_text})
                            messages.append({"role": "user", "content": rep.feedback_prompt()})
                            continue

                # Opus モード: 最終回答に未検証の Python コードが含まれていれば自動サンドボックス検証ゲートを通す
                if (
                    opus_mode
                    and enable_python
                    and not python_verified_already
                    and auto_verify_attempts < 2
                    and step < self.max_tool_steps
                ):
                    py_blocks = extract_python_blocks(body_text)
                    if py_blocks:
                        auto_verify_attempts += 1
                        yield {"type": "status", "text": f"🔍 Opus 自動コード検証中 (試行 {auto_verify_attempts})..."}
                        v_args = {"lines": len(py_blocks[-1].splitlines()), "attempt": auto_verify_attempts}
                        yield {"type": "tool_call", "name": "opus_auto_verify", "arguments": v_args}
                        sbx = run_python_sandbox(py_blocks[-1], timeout_s=8.0)
                        tools_used.append(
                            {
                                "name": "opus_auto_verify",
                                "arguments": v_args,
                                "ok": sbx.passed,
                                "output": sbx.feedback_text(),
                            }
                        )
                        yield {
                            "type": "tool_result",
                            "name": "opus_auto_verify",
                            "ok": sbx.passed,
                            "output": sbx.feedback_text(),
                        }
                        if not sbx.passed:
                            messages.append({"role": "assistant", "content": body_text})
                            messages.append(
                                {
                                    "role": "user",
                                    "content": (
                                        f"自動コード検証でエラーが検出されました:\n{sbx.feedback_text()}\n\n"
                                        "原因を正確に修正し、検証が通る完全な回答を出力してください。"
                                    ),
                                }
                            )
                            continue
                        python_verified_already = True

                # Opus モード: System-2 Critic レビュー（明確な欠陥があれば自己改訂）
                if opus_mode and not critic_ran and step < self.max_tool_steps and len(body_text) >= 40:
                    critic_ran = True
                    yield {"type": "status", "text": "⚖️ Opus Critic 自己査読中..."}
                    c_args = {"check": "logic_edgecases_constraints"}
                    yield {"type": "tool_call", "name": "opus_critic", "arguments": c_args}
                    critic_res = self.backend.generate(
                        messages=[
                            {"role": "system", "content": OPUS_CRITIC_PROMPT},
                            {
                                "role": "user",
                                "content": f"【ユーザーの質問】\n{user_message}\n\n【アシスタントの回答案】\n{body_text}",
                            },
                        ],
                        max_tokens=512,
                        temperature=0.0,
                        seed=997 + step,
                        enable_thinking=False,
                    )
                    verdict = critic_res.text.strip()
                    approved = verdict.upper().startswith("APPROVED")
                    tools_used.append(
                        {
                            "name": "opus_critic",
                            "arguments": c_args,
                            "ok": approved,
                            "output": verdict,
                        }
                    )
                    yield {
                        "type": "tool_result",
                        "name": "opus_critic",
                        "ok": approved,
                        "output": verdict,
                    }
                    if not approved and "NEEDS_REVISION" in verdict.upper():
                        messages.append({"role": "assistant", "content": body_text})
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    f"厳格な査読レビューで次の改善点が指摘されました:\n{verdict}\n\n"
                                    "指摘事項をすべて解消した、より正確で完成度の高い最終回答を出力してください。"
                                ),
                            }
                        )
                        continue

                # まだ送っていない末尾トークンがあればフラッシュ
                if len(body_text) > emitted_body_len:
                    yield {"type": "token", "delta": body_text[emitted_body_len:]}
                final_answer = body_text
                break

            t_name, t_args = tool_req
            yield {"type": "tool_call", "name": t_name, "arguments": t_args}

            outcome = tools.execute(t_name, t_args, current_question=user_message)
            if t_name in {"python_exec", "python_verify"} and outcome.ok:
                python_verified_already = True
            tools_used.append(
                {
                    "name": t_name,
                    "arguments": t_args,
                    "ok": outcome.ok,
                    "output": outcome.output,
                }
            )
            yield {
                "type": "tool_result",
                "name": t_name,
                "ok": outcome.ok,
                "output": outcome.output,
            }

            # PHOTON 2026-12-11 実証知見: ツール実行結果は必ず新しい user ターン枠として渡す
            messages.append(
                {
                    "role": "assistant",
                    "content": f'<tool_call>{json.dumps({"name": t_name, "arguments": t_args}, ensure_ascii=False)}</tool_call>',
                }
            )
            last_hint = "（最後のステップです。ここまでの結果をもとに分かりやすく最終回答をまとめてください）" if step == self.max_tool_steps - 1 else ""
            messages.append(
                {
                    "role": "user",
                    "content": f"ツール `{t_name}` の実行結果 ({'成功' if outcome.ok else '失敗'}){last_hint}:\n{outcome.output}",
                }
            )
            if t_name != "recall_arc":
                tool_result_msg_indices.append((len(messages) - 1, t_name))
                # ARC (Addressable Recall Compaction): 直前の最新ツール出力は生で残し、
                # 1 ステップ以上前の巨大な古いツール出力だけ ID 付き引用スタブへ無劣化退避してコンテキスト爆発を防ぐ
                for old_idx, old_name in tool_result_msg_indices[:-1]:
                    old_txt = messages[old_idx]["content"]
                    if "[ARC:" not in old_txt and len(old_txt) > arc_archive.compact_threshold:
                        stub, ent = arc_archive.compact_message_if_large(old_txt, source=old_name)
                        if ent is not None:
                            messages[old_idx]["content"] = f"ツール `{old_name}` の過去結果（ARC 無劣化圧縮済）:\n{stub}"

        yield {
            "type": "done",
            "answer": final_answer,
            "thinking": "\n\n---\n\n".join(all_thinking),
            "tools_used": tools_used,
            "refrain_warnings": refrain_warnings,
            "arc_stats": arc_archive.stats(),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
