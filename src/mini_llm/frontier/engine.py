"""Frontier 思考エンジン本体（Test-Time Compute × 実行検証ループ × PHOTON + ARC 長文調査）.

単発1回の回答に頼らず、オープンウェイトモデル（Qwen3.8-27B や GRPO 強化済み Qwen3-8B 等）から
フロンティア級の実力を引き出すための推論時アルゴリズムを統合しています:
1. verify: Python コード＋検算テストをサンドボックス実行し、エラー時はトレースバックを渡して自動修正
2. best_of_n: 複数候補を生成→実行検証＆自己修正→合格候補の多数決（Self-Consistency）＋検証スコアで最良案を選出
3. research: PHOTON + ARC 実証方式（短い文書は全文、長い文書は Exact Window + 質問保持 + _search/_grep 自律調査）
4. auto: 入力内容に応じて最適な戦略を自動選択
"""

from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import dataclass, field

from mini_llm.frontier.backends import LLMBackend
from mini_llm.frontier.sandbox import (
    SandboxResult,
    extract_final_answer,
    extract_python_blocks,
    run_python_sandbox,
)
from mini_llm.retrieval import DocumentIndex, parse_search_command
from mini_llm.tokenizer import ByteBPETokenizer

VERIFY_WITH_TEST_SYSTEM_PROMPT = """あなたは世界最高水準のソフトウェアエンジニアです。
要求された関数・コードを正確かつ効率的に実装し、1 つの ```python ... ``` ブロックで出力してください。
ルール:
- 解説は最小限（数行以内）にし、完全な実装コードを優先する。
- 計算量・エッジケース（空入力、重複、大きな数値など）を必ず満たすこと。
- 暗算による誤った `assert` を混ぜないため、コードブロック内にテスト用 `assert` や `print` は書かないこと（外部テストで自動検証されます）。"""

VERIFY_SELF_CHECK_SYSTEM_PROMPT = """あなたは世界最高水準のソフトウェアエンジニア兼数学者です。
問題を解く際は、必ず次のルールに従ってください：
1. 簡潔に方針と境界条件（エッジケース）を整理する。
2. 解決コードまたは検算スクリプトを 1 つの ```python ... ``` ブロックに書く。
3. 数値や短い答えがある場合は、最後に必ず `#### <答え>` の形式で1行で明記する。"""

RESEARCH_SYSTEM_PROMPT = """あなたは極めて正確な長文調査・ドキュメント分析エキスパートです。
与えられた文書の原文（行番号 `[N]` 付き）だけを根拠にして答えてください。推測や捏造は禁止です。
必要な行が抜粋に見当たらない場合は、回答の代わりに先頭行へ次のどちらかの検索コマンドだけを出力してください（言い換えた言葉・文書内にありそうな単語を使うこと）：
- `_search <関連するキーワード>`（意味・語彙のハイブリッド検索）
- `_grep <語1|語2>`（文字列の完全一致検索）
十分な根拠が揃ったら、必ず該当する行番号 `[N]` を引用して明確に答えてください。"""

_CODE_HINT_RE = re.compile(
    r"(コード|実装|関数|python|アルゴリズム|計算|求め|確率|整数|方程式|バグ|修正|デバッグ|プログラム|最適化|テスト)",
    re.IGNORECASE,
)


@dataclass
class CandidateTrace:
    candidate_idx: int
    rounds: int
    answer: str
    final_extracted: str | None
    sandbox: SandboxResult | None
    score: float
    used_thinking: bool = False


@dataclass
class FrontierResult:
    mode: str
    answer: str
    final_extracted: str | None
    verified: bool
    elapsed_s: float
    candidates: list[CandidateTrace] = field(default_factory=list)
    search_trace: list[dict] = field(default_factory=list)


class FrontierEngine:
    """Test-Time Scaling + 自動検証ループ + PHOTON 長文調査を統合した推論エンジン."""

    def __init__(
        self,
        backend: LLMBackend,
        enable_thinking: bool = False,
        sandbox_timeout_s: float = 8.0,
    ) -> None:
        self.backend = backend
        self.enable_thinking = enable_thinking
        self.sandbox_timeout_s = sandbox_timeout_s
        self._simple_tok = ByteBPETokenizer()

    def detect_mode(self, question: str, has_document: bool, test_code: str | None) -> str:
        if has_document:
            return "research"
        if test_code or _CODE_HINT_RE.search(question):
            return "verify"
        return "best_of_n"

    def _run_verify_trajectory(
        self,
        question: str,
        test_code: str | None,
        max_rounds: int,
        max_tokens: int,
        temperature: float,
        seed: int,
        candidate_idx: int = 0,
        escalate_thinking: bool = False,
        force_thinking: bool = False,
        use_system_prompt: bool = True,
    ) -> CandidateTrace:
        messages: list[dict[str, str]] = []
        if use_system_prompt:
            sys_prompt = VERIFY_WITH_TEST_SYSTEM_PROMPT if test_code else VERIFY_SELF_CHECK_SYSTEM_PROMPT
            messages.append({"role": "system", "content": sys_prompt})
        messages.append({"role": "user", "content": question})

        last_answer = ""
        last_sbx: SandboxResult | None = None
        rounds_used = 0
        used_thinking = False

        for r in range(1, max_rounds + 1):
            rounds_used = r
            # Adaptive Escalation: 1回目が失敗した難問だけ <think> 深い思考モードへ自動ギアアップ
            round_thinking = self.enable_thinking or force_thinking or (escalate_thinking and r >= 2)
            if round_thinking:
                used_thinking = True
            # 深い思考モード時は思考トークン分の予算を適度に拡張（長すぎ暴走も防ぐ）
            round_budget = max(max_tokens, 1536) if round_thinking else max_tokens

            gen = self.backend.generate(
                messages=messages,
                max_tokens=round_budget,
                temperature=temperature if r == 1 else max(0.2, temperature),
                seed=seed + r * 97,
                enable_thinking=round_thinking,
            )
            last_answer = gen.text.strip()
            messages.append({"role": "assistant", "content": last_answer})

            blocks = extract_python_blocks(last_answer)
            if not blocks:
                if test_code:
                    messages.append(
                        {
                            "role": "user",
                            "content": "実行可能な ```python ... ``` コードブロックが見つかりませんでした。解決コードを必ず Python ブロックで出力してください。",
                        }
                    )
                    continue
                break

            code = blocks[-1]
            last_sbx = run_python_sandbox(code, test_code=test_code, timeout_s=self.sandbox_timeout_s)
            if last_sbx.passed:
                break

            if r < max_rounds:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"あなたのコードを自動検証したところ失敗しました。\n{last_sbx.feedback_text()}\n\n"
                            "失敗原因をステップごとに丁寧に分析し、修正版の完全な ```python ... ``` コードだけを出力してください。"
                        ),
                    }
                )

        final_ext = extract_final_answer(last_answer)
        if final_ext is None and last_sbx is not None and last_sbx.passed and last_sbx.stdout.strip():
            final_ext = last_sbx.stdout.strip().splitlines()[-1].strip()

        score = 0.0
        if last_sbx is not None:
            score += 10.0 if last_sbx.passed else -2.0
            if test_code and last_sbx.passed:
                score += 5.0
        if final_ext is not None:
            score += 1.0
        score -= 0.1 * (rounds_used - 1)

        return CandidateTrace(
            candidate_idx=candidate_idx,
            rounds=rounds_used,
            answer=last_answer,
            final_extracted=final_ext,
            sandbox=last_sbx,
            score=score,
            used_thinking=used_thinking,
        )

    def solve_verify(
        self,
        question: str,
        test_code: str | None = None,
        max_rounds: int = 3,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        seed: int = 42,
    ) -> FrontierResult:
        t0 = time.perf_counter()
        cand = self._run_verify_trajectory(
            question=question,
            test_code=test_code,
            max_rounds=max_rounds,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
            candidate_idx=0,
        )
        verified = bool(cand.sandbox is not None and cand.sandbox.passed)
        return FrontierResult(
            mode="verify",
            answer=cand.answer,
            final_extracted=cand.final_extracted,
            verified=verified,
            elapsed_s=time.perf_counter() - t0,
            candidates=[cand],
        )

    def solve_best_of_n(
        self,
        question: str,
        n_candidates: int = 3,
        test_code: str | None = None,
        max_rounds: int = 2,
        max_tokens: int = 1024,
        base_seed: int = 42,
        early_stop_on_test: bool = False,
        escalate_thinking: bool = False,
    ) -> FrontierResult:
        """Test-Time Scaling: N 個の多様な思考候補を生成・検証し、多数決＋検証スコアで最良案を選ぶ.

        escalate_thinking=True の場合:
        - 候補 #1 は高速な non-thinking で開始し、失敗時のみ Round 2+ で <think> 深い思考へ昇格
        - 候補 #2 以降（候補 #1 で解けなかった真の難問）は最初から <think> 思考モードで挑戦
        """
        t0 = time.perf_counter()
        candidates: list[CandidateTrace] = []
        temps = [0.0] + [0.6 + 0.1 * (i % 3) for i in range(max(0, n_candidates - 1))]

        for i in range(n_candidates):
            # 候補多様性: 候補#1 は高速システムプロンプト、候補#2 はクリーンプロンプト（Baseline と同分布）で補完
            cand = self._run_verify_trajectory(
                question=question,
                test_code=test_code,
                max_rounds=max_rounds,
                max_tokens=max_tokens,
                temperature=0.0 if i <= 1 else temps[i],
                seed=base_seed + i * 1009,
                candidate_idx=i,
                escalate_thinking=escalate_thinking,
                force_thinking=(escalate_thinking and i >= 1),
                use_system_prompt=(i != 1),
            )
            candidates.append(cand)
            if early_stop_on_test and test_code and cand.sandbox is not None and cand.sandbox.passed:
                break

        # 合格候補（なければ全候補）の間で最終回答の多数決ボーナスを加算（Self-Consistency）
        passed_cands = [c for c in candidates if c.sandbox is not None and c.sandbox.passed]
        pool = passed_cands if passed_cands else candidates
        votes = Counter(c.final_extracted for c in pool if c.final_extracted)
        for c in candidates:
            if c.final_extracted and votes[c.final_extracted] > 1:
                c.score += 2.0 * votes[c.final_extracted]

        best = max(candidates, key=lambda c: c.score)
        verified = bool(best.sandbox is not None and best.sandbox.passed)
        return FrontierResult(
            mode="best_of_n",
            answer=best.answer,
            final_extracted=best.final_extracted,
            verified=verified,
            elapsed_s=time.perf_counter() - t0,
            candidates=candidates,
        )

    def solve_research(
        self,
        question: str,
        document: str,
        exact_token_budget: int = 3500,
        max_search_steps: int = 4,
        max_tokens: int = 768,
        seed: int = 42,
    ) -> FrontierResult:
        """PHOTON + ARC 実証方式の長文調査: 短い文書は全文、長い文書は Exact Window + 自律 _search/_grep."""
        t0 = time.perf_counter()
        index = DocumentIndex(document=document, tokenizer=self._simple_tok, model=None)
        context_text, meta = index.build_exact_context(question, token_budget=exact_token_budget)
        trace: list[dict] = [{"event": "context", **meta}]

        messages: list[dict[str, str]] = [
            {"role": "system", "content": RESEARCH_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"以下は参照文書です（合計 {len(index.lines)} 行）。\n\n{context_text}",
            },
        ]

        last_reply = ""
        for step in range(max_search_steps + 1):
            gen = self.backend.generate(
                messages=messages,
                max_tokens=max_tokens,
                temperature=0.0,
                seed=seed + step,
                enable_thinking=self.enable_thinking,
            )
            last_reply = gen.text.strip()
            cmd = parse_search_command(last_reply)
            if cmd is None or step == max_search_steps:
                break

            action, query = cmd
            hits = (
                index.grep(query, max_lines=15, exclude_query=question)
                if action == "grep"
                else index.search(query, top_k=10, exclude_query=question)
            )
            trace.append({"event": "search", "action": action, "query": query, "matched": len(hits)})

            if hits:
                result_body = "\n".join(f"[{h.line_no}] {h.text}" for h in hits)
            else:
                result_body = "一致する行がありません。別の言い換え語や短い語、または _search を使ってください。"

            last_note = "（これが最後の検索です。次は根拠の行番号を示して最終回答してください）" if step == max_search_steps - 1 else ""
            # PHOTON 2026-12-11 実証ノウハウ: 検索結果は必ず新しい user ターンとして渡す
            messages.append({"role": "assistant", "content": f"_{action} {query}"})
            messages.append({"role": "user", "content": f"検索結果{last_note}:\n{result_body}"})

        return FrontierResult(
            mode="research",
            answer=last_reply,
            final_extracted=extract_final_answer(last_reply),
            verified=True,
            elapsed_s=time.perf_counter() - t0,
            search_trace=trace,
        )

    def synthesize_edge_tests(self, question: str, max_tokens: int = 512, seed: int = 101) -> str:
        """外部テストが与えられない場合でも、モデル自身に境界ケースの assert テスト群を合成させる（Opus Test-Time Verify）."""
        gen = self.backend.generate(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "あなたは厳格な QA エンジニアです。与えられた仕様の関数を検証する軽量な `assert` 文だけを "
                        "1 つの ```python ... ``` ブロックに 2〜4 個書いてください（空入力・要素1個・問題文に明記された例など、"
                        "期待値が100%自明で絶対に誤らない最小ケースのみ）。暗算が必要な複雑な入力の期待値は書かないこと。"
                        "関数本体の実装は書かず、assert 文のみ出力すること。"
                    ),
                },
                {"role": "user", "content": question},
            ],
            max_tokens=max_tokens,
            temperature=0.0,
            seed=seed,
            enable_thinking=False,
        )
        blocks = extract_python_blocks(gen.text)
        if not blocks:
            return ""
        # assert 文だけ安全に抽出（import や単純代入行も許可、def は除外）
        kept = [
            ln
            for ln in blocks[-1].splitlines()
            if ln.strip() and not ln.lstrip().startswith(("def ", "class "))
        ]
        return "\n".join(kept) if any("assert " in ln for ln in kept) else ""

    def solve_opus(
        self,
        question: str,
        test_code: str | None = None,
        n_candidates: int = 3,
        max_rounds: int = 3,
        max_tokens: int = 2048,
        base_seed: int = 42,
    ) -> FrontierResult:
        """Opus-Class System-2 ソルバー: 自動境界テスト合成 + Adaptive <think> + Best-of-N + 自己修復."""
        effective_tests = test_code
        if not effective_tests and _CODE_HINT_RE.search(question):
            effective_tests = self.synthesize_edge_tests(question, seed=base_seed + 17) or None

        res = self.solve_best_of_n(
            question=question,
            n_candidates=n_candidates,
            test_code=effective_tests,
            max_rounds=max_rounds,
            max_tokens=max_tokens,
            base_seed=base_seed,
            early_stop_on_test=bool(test_code),
            escalate_thinking=True,
        )
        res.mode = "opus"
        return res

    def solve(
        self,
        question: str,
        mode: str = "auto",
        document: str | None = None,
        test_code: str | None = None,
        n_candidates: int = 3,
        max_rounds: int = 3,
        max_tokens: int = 1024,
        seed: int = 42,
    ) -> FrontierResult:
        eff_mode = self.detect_mode(question, has_document=bool(document), test_code=test_code) if mode == "auto" else mode
        if eff_mode == "opus":
            return self.solve_opus(
                question=question,
                test_code=test_code,
                n_candidates=n_candidates,
                max_rounds=max_rounds,
                max_tokens=max(max_tokens, 2048),
                base_seed=seed,
            )
        if eff_mode == "research":
            if not document:
                raise ValueError("research モードには document（--doc）の指定が必要です。")
            return self.solve_research(
                question=question,
                document=document,
                max_tokens=max_tokens,
                seed=seed,
            )
        if eff_mode == "best_of_n":
            return self.solve_best_of_n(
                question=question,
                n_candidates=n_candidates,
                test_code=test_code,
                max_rounds=max_rounds,
                max_tokens=max_tokens,
                base_seed=seed,
                early_stop_on_test=bool(test_code),
            )
        return self.solve_verify(
            question=question,
            test_code=test_code,
            max_rounds=max_rounds,
            max_tokens=max_tokens,
            seed=seed,
        )
