"""Frontier v6 Multi-Model Council (Opus-Slayer Router + Cross-Model Verification Engine).

RTX 4070 (12GB VRAM) 上で複数のローカル専門モデル（Aether-9B-v1 / LLM-jp-4.2-8B-thinking / Aether-4B-v1）を
タスク種別に応じて自律ルーティングし、以下の 100% ブラインド検証パイプラインを結合する:
  1. strict_spec  : LLM-jp-4.2-8B-thinking + ConstraintVerifier (Python 制約検証＆自動修復)
  2. code_swe     : Aether-9B-v1 + DifferentialFuzzOracle (愚直リファレンス差分ファズ＆計算量検証)
                    ＋ 難問時は LLM-jp-4.2-8B-thinking へクロスモデル昇格＆トーナメント選出
  3. math_compute : Python 厳密計算スクリプト実行 ＋ Thinking クロス検証
  4. ja_general   : LLM-jp-4.2-8B-thinking (日本語知識・長文追跡・論理推論)
"""

from __future__ import annotations

import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from mini_llm.frontier.backends import (
    AetherGGUFBackend,
    GenerationResult,
    LLMBackend,
    PhotonBackend,
    detect_local_photon_assets,
)
from mini_llm.frontier.consensus import count_asserts, run_check_vector, select_by_consensus
from mini_llm.frontier.sandbox import (
    SandboxResult,
    extract_final_answer,
    extract_python_blocks,
    run_python_sandbox,
)
from mini_llm.frontier.verifiers import (
    ConstraintReport,
    ConstraintVerifier,
    DifferentialFuzzOracle,
    extract_api_contract,
    extract_failing_test_context,
    quarantine_broken_fuzz,
    score_fuzz_assertions,
    strip_think_blocks,
    verify_api_contract,
)

CODE_SOLVER_SYS = (
    "あなたは世界最高水準のソフトウェアエンジニア兼競技プログラマーです。\n"
    "要求された関数・クラスを正確かつ効率的に実装し、1 つの ```python ... ``` ブロックだけで出力してください。\n"
    "ルール:\n"
    "- 解説は書かず、標準ライブラリのみの完全な実装コードだけを出力すること。\n"
    "- 時間計算量とエッジケース（空・境界・重複・負数・特殊規則等）を厳密に満たすこと。\n"
    "- コードブロック内にテスト用 assert や print は書かないこと。"
)

MATH_PYTHON_SYS = (
    "あなたは国際数学オリンピック金メダリスト兼 Python 計算の達人です。\n"
    "暗算に頼らず、必ず Python の厳密計算（`fractions.Fraction`, `math`, DP, 全探索など）で答えを求め、\n"
    "1 つの ```python ... ``` ブロックで計算結果を `print(...)` した後、\n"
    "最終行に必ず `#### <答え>` だけを明記してください。"
)

STRICT_SPEC_SYS = (
    "あなたは指示と出力フォーマット制約（JSON・CSV・Markdown表・段落数・文字数・必須語・禁止文字）を\n"
    "1文字の誤差もなく厳密に守る正確な AI です。要求された形式の本文だけを出力し、余計な前置きや謝罪は書かないこと。"
)

JA_GENERAL_SYS = (
    "あなたは正確な日本語知識・長文分析・論理推論を備えたエキスパート AI です。\n"
    "事実と根拠に基づいて正確に答えてください。指定された出力形式（`#### <答え>` 等）がある場合は必ず厳守してください。"
)

_CODE_RE = re.compile(
    r"(```python|def\s+[a-zA-Z_]\w*\s*\(|class\s+[a-zA-Z_]\w*|Python\s*(?:関数|コード|クラス)|"
    r"アルゴリズム|バグを修正|バグがあり|時間計算量|計算量\s*O\(|実装してください|修正した完全な)",
    re.IGNORECASE,
)
_MATH_RE = re.compile(
    r"(期待値|確率|既約分数|余り|mod\s*\d|通り(?:か|求め)|個数|総数|何通り|ネックレス|ブレスレット|"
    r"マルコフ|剰余|組み合わせ|最小値|最大値|求めよ|求めてください|計算してください|"
    r"合計(?:いくら|何円|何個)|整数で答え)",
    re.IGNORECASE,
)
_PHOTON_TRACK_RE = re.compile(r"(以下の(?:記録|ログ|文書|テキスト)|状態追跡|最終的な値|現在値|===)", re.IGNORECASE)


_COMPLEX_ARCH_RE = re.compile(
    r"(パーサ|トークナイザ|3値論理|Vixie|Cron|閏年|Unified\s*Diff|ハンク|Li\s*Chao|Convex\s*Hull|"
    r"NFA|ReDoS|正規表現|スケジューラ|循環|50,000|30,000|K\s*番目|最短経路|ウォーク|ダイクストラ|部分矩形|O\(log)",
    re.IGNORECASE,
)


def is_complex_architecture_task(prompt: str) -> bool:
    """100行超のステートフル実装・パーサ・高度アルゴリズム等、27B Tier-3 Architect 向け難問か判定する."""
    p = prompt or ""
    bullets = len(re.findall(r"^\s*[-・\d+\.]\s+", p, re.MULTILINE))
    return bool(_COMPLEX_ARCH_RE.search(p)) or (len(p) >= 340 and bullets >= 4)


def detect_local_35b_moe_gguf(base_dir: Path | None = None) -> Path | None:
    """ローカルに存在する 30B〜35B MoE GGUF（例: Qwen3.6-35B-A3B-UD-IQ3_S.gguf）を自動検出する."""
    root = (base_dir or Path.cwd()).resolve()
    ckpt = root / "checkpoints"
    if not ckpt.is_dir():
        return None
    for pat in (
        "Qwen3.6-35B-A3B/gguf/*.gguf",
        "*35B-A3B*/gguf/*.gguf",
        "*35B-A3B*/*.gguf",
        "*30B-A3B*/gguf/*.gguf",
    ):
        for c in sorted(ckpt.glob(pat)):
            if c.is_file() and c.stat().st_size > 8 * 1024**3:
                return c.resolve()
    return None


def detect_local_27b_gguf(base_dir: Path | None = None) -> Path | None:
    """ローカルに存在する 27B/30B/35B 級 GGUF（PHOTON 同梱 GGUF や checkpoints 配下）を自動検出する."""
    root = (base_dir or Path.cwd()).resolve()
    candidates: list[Path] = []
    # 1. PHOTON-Rebuilt/models 配下の GGUF（例: Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf）
    assets = detect_local_photon_assets()
    if assets.get("photon_bundle"):
        pb = Path(assets["photon_bundle"])
        if pb.parent.is_dir():
            candidates.extend(sorted(pb.parent.glob("*.gguf")))
    photon_models = Path.home() / "AppData" / "Local" / "PHOTON-Rebuilt" / "models"
    if photon_models.is_dir():
        candidates.extend(sorted(photon_models.glob("*.gguf")))
    # 2. checkpoints 配下の 27B/30B/35B GGUF
    ckpt = root / "checkpoints"
    if ckpt.is_dir():
        for pat in ("*27B*/*.gguf", "*27B*/*/*.gguf", "*30B*/*/*.gguf", "*35B*/*/*.gguf"):
            candidates.extend(sorted(ckpt.glob(pat)))
    for c in candidates:
        if c.is_file() and c.stat().st_size > 4 * 1024**3:
            return c.resolve()
    return None


def classify_task(prompt: str) -> str:
    """プロンプト文から最適な専門パイプラインを自動判定する."""
    p = prompt or ""
    if ConstraintVerifier.has_strict_constraints(p):
        return "strict_spec"
    if _CODE_RE.search(p):
        return "code_swe"
    if _PHOTON_TRACK_RE.search(p) and not re.search(r"(確率|期待値|既約分数|mod\s*\d|何通り)", p):
        return "ja_general"
    if _MATH_RE.search(p):
        return "math_compute"
    return "ja_general"


@dataclass
class CouncilTrace:
    task_kind: str
    models_used: list[str] = field(default_factory=list)
    answer: str = ""
    extracted: str | None = None
    verified: bool = False
    rounds: int = 1
    elapsed_s: float = 0.0
    notes: list[str] = field(default_factory=list)
    constraint_report: ConstraintReport | None = None
    sandbox: SandboxResult | None = None
    # 事後分析用: 途中で生成した全候補（採点器には使わせない）
    candidates: list[dict[str, str]] = field(default_factory=list)
    tests: list[str] = field(default_factory=list)


class SpecialistPool:
    """12GB VRAM 枠内で複数専門モデルを安全に遅延ロード・切替するプール.

    同じ専門モデルが連続する間は VRAM に常駐させてゼロ遅延で応答し、
    別モデルが必要なときだけ旧モデルを綺麗に解放して 3〜5 秒で切り替える。
    テスト時や外部バックエンド注入時はモック辞書 (`injected`) をそのまま利用できる。
    """

    def __init__(
        self,
        base_dir: Path | None = None,
        context: int = 8192,
        injected: dict[str, LLMBackend] | None = None,
        big_context: int | None = None,
        big_parallel: int = 1,
        big_reasoning_budget: int | None = None,
        big_n_cpu_moe: int = 28,
    ) -> None:
        self.big_n_cpu_moe = big_n_cpu_moe
        self.big_context = big_context
        self.big_parallel = big_parallel
        self.big_reasoning_budget = big_reasoning_budget
        self.base_dir = (base_dir or Path.cwd()).resolve()
        self.context = context
        self._injected: dict[str, LLMBackend] = dict(injected or {})
        self._active_name: str | None = None
        self._active_backend: LLMBackend | None = None

    def available_specialists(self) -> list[str]:
        if self._injected:
            return list(self._injected.keys())
        ckpt = self.base_dir / "checkpoints"
        names: list[str] = []
        if (ckpt / "Aether-Qwen3.5-9B-v1" / "gguf" / "Qwen3.5-9B-Q4_K_M.gguf").is_file():
            names.append("aether-9b")
        if (ckpt / "LLM-jp-4.2-8B-thinking" / "gguf" / "llm-jp-4.2-8b-thinking-Q4_K_M.gguf").is_file():
            names.append("llm-jp-4.2")
        if (ckpt / "Aether-Qwen3.5-4B-v1" / "gguf" / "Qwen3.5-4B-Q6_K.gguf").is_file():
            names.append("aether-4b")
        if detect_local_35b_moe_gguf(self.base_dir) is not None:
            names.append("qwen-35b-moe")
        if detect_local_27b_gguf(self.base_dir) is not None or (
            detect_local_photon_assets().get("worker") and detect_local_photon_assets().get("photon_bundle")
        ):
            names.append("qwen-27b")
        return names

    def _spawn(self, name: str) -> LLMBackend:
        ckpt = self.base_dir / "checkpoints"
        if name == "qwen-35b-moe":
            m = detect_local_35b_moe_gguf(self.base_dir)
            if m is None:
                raise FileNotFoundError("ローカル 35B-A3B MoE GGUF が見つかりません。")
            return AetherGGUFBackend(
                model_gguf=m,
                lora_gguf=None,
                context=self.big_context or min(self.context, 8192),
                kv_cache_type="q8_0",
                n_cpu_moe=self.big_n_cpu_moe,
                timeout_s=1800.0 if self.big_context else 300.0,
                parallel=self.big_parallel,
                reasoning_budget=self.big_reasoning_budget,
            )
        if name == "qwen-27b":
            assets = detect_local_photon_assets()
            if assets.get("worker") and assets.get("photon_bundle"):
                return PhotonBackend(context=8192, exact_tokens=4096, kv_type="q4_0", device="cuda")
            m = detect_local_27b_gguf(self.base_dir)
            if m is None:
                raise FileNotFoundError("ローカル 27B モデルが見つかりません。")
            return AetherGGUFBackend(
                model_gguf=m,
                lora_gguf=None,
                context=min(self.context, 4096),
                kv_cache_type="q4_0",
                timeout_s=300.0,
            )
        if name == "aether-9b":
            m = ckpt / "Aether-Qwen3.5-9B-v1" / "gguf" / "Qwen3.5-9B-Q4_K_M.gguf"
            l_surg = ckpt / "Aether-Qwen3.5-9B-v1" / "Aether-Qwen3.5-9B-v63-surgical-lora-f16.gguf"
            l_cand = l_surg if l_surg.is_file() else (ckpt / "Aether-Qwen3.5-9B-v1" / "Aether-Qwen3.5-9B-v1-lora-f16.gguf")
            return AetherGGUFBackend(
                model_gguf=m,
                lora_gguf=l_cand if l_cand.is_file() else None,
                context=self.context,
                draftless_spec_type="ngram-map-k4v",
            )
        if name == "llm-jp-4.2":
            m = ckpt / "LLM-jp-4.2-8B-thinking" / "gguf" / "llm-jp-4.2-8b-thinking-Q4_K_M.gguf"
            return AetherGGUFBackend(
                model_gguf=m,
                lora_gguf=None,
                context=self.context,
                draftless_spec_type="ngram-map-k4v",
            )
        if name == "aether-4b":
            m = ckpt / "Aether-Qwen3.5-4B-v1" / "gguf" / "Qwen3.5-4B-Q6_K.gguf"
            l_cand = ckpt / "Aether-Qwen3.5-4B-v1" / "Aether-Qwen3.5-4B-v1-lora-f16.gguf"
            return AetherGGUFBackend(
                model_gguf=m,
                lora_gguf=l_cand if l_cand.is_file() else None,
                context=self.context,
            )
        raise ValueError(f"未知の専門モデル名: {name}")

    def get(self, preferred: str) -> tuple[str, LLMBackend]:
        if self._injected:
            if preferred in self._injected:
                return preferred, self._injected[preferred]
            first = next(iter(self._injected))
            return first, self._injected[first]

        avail = self.available_specialists()
        if not avail:
            raise FileNotFoundError("ローカル専門モデル GGUF が checkpoints/ に見つかりません。")
        target = preferred if preferred in avail else avail[0]
        if self._active_name == target and self._active_backend is not None:
            return target, self._active_backend
        if self._active_backend is not None:
            self._active_backend.close()
            self._active_backend = None
            self._active_name = None
        self._active_backend = self._spawn(target)
        self._active_name = target
        return target, self._active_backend

    def close(self) -> None:
        if self._active_backend is not None:
            self._active_backend.close()
            self._active_backend = None
            self._active_name = None


def _gen(
    backend: LLMBackend,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
    seed: int,
    enable_thinking: bool,
    presence_penalty: float = 0.0,
) -> GenerationResult:
    if presence_penalty and isinstance(backend, AetherGGUFBackend):
        return backend.generate(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
            enable_thinking=enable_thinking,
            presence_penalty=presence_penalty,
        )
    return backend.generate(
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        seed=seed,
        enable_thinking=enable_thinking,
    )


class FrontierCouncil:
    """Frontier v6 Opus-Slayer マルチモデル合議＋ブラインド検証エンジン."""

    def __init__(
        self,
        pool: SpecialistPool,
        sandbox_timeout_s: float = 8.0,
        enable_cross_model_escalation: bool = True,
        enable_outsider_critic: bool = True,
        enable_swe_fuzz: bool = True,
        consensus_k: int = 1,
        think_tokens: int = 6144,
    ) -> None:
        self.pool = pool
        # v6.6: k>1 で複雑設計タスクを「独立 k 候補 + 合意選抜」経路に切り替える
        self.consensus_k = consensus_k
        self.think_tokens = think_tokens
        self.sandbox_timeout_s = sandbox_timeout_s
        self.enable_cross_model_escalation = enable_cross_model_escalation
        self.enable_outsider_critic = enable_outsider_critic
        self.enable_swe_fuzz = enable_swe_fuzz
        self.fuzz_oracle = DifferentialFuzzOracle(timeout_s=sandbox_timeout_s)

    @staticmethod
    def _should_think(model_name: str) -> bool:
        return model_name in {"llm-jp-4.2", "qwen-35b-moe"}

    def _solve_strict_spec(self, prompt: str, max_rounds: int = 4) -> CouncilTrace:
        t0 = time.perf_counter()
        m_name, backend = self.pool.get("llm-jp-4.2")
        use_think = self._should_think(m_name)
        models_used = [m_name]
        notes: list[str] = []

        messages: list[dict[str, str]] = [
            {"role": "system", "content": STRICT_SPEC_SYS},
            {"role": "user", "content": prompt},
        ]
        last_clean = ""
        last_rep: ConstraintReport | None = None
        rounds = 0

        for r in range(1, max_rounds + 1):
            rounds = r
            gen = backend.generate(
                messages=messages,
                max_tokens=2048 if use_think else 1024,
                temperature=0.0 if r == 1 else 0.2,
                seed=42 + r * 31,
                enable_thinking=use_think,
            )
            last_clean = strip_think_blocks(gen.text)
            last_rep = ConstraintVerifier.verify(prompt, last_clean)
            if last_rep.passed:
                notes.append(f"ConstraintVerifier PASS (r={r}, checks={last_rep.checks_run})")
                break
            notes.append(f"r={r} violations={len(last_rep.violations)}: {'; '.join(last_rep.violations[:2])}")
            messages.append({"role": "assistant", "content": last_clean})
            messages.append({"role": "user", "content": last_rep.feedback_prompt()})

        # それでも未通過なら Aether-9B へクロスモデル昇格して最終修復
        if last_rep is not None and not last_rep.passed and self.enable_cross_model_escalation:
            avail = self.pool.available_specialists()
            alt = "aether-9b" if "aether-9b" in avail and m_name != "aether-9b" else None
            if alt:
                m2_name, b2 = self.pool.get(alt)
                models_used.append(m2_name)
                esc_msgs = [
                    {"role": "system", "content": STRICT_SPEC_SYS},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": last_clean},
                    {"role": "user", "content": last_rep.feedback_prompt()},
                ]
                for r2 in range(1, 3):
                    rounds += 1
                    g2 = b2.generate(
                        messages=esc_msgs,
                        max_tokens=1024,
                        temperature=0.1 * r2,
                        seed=777 + r2 * 19,
                        enable_thinking=False,
                    )
                    cand2 = strip_think_blocks(g2.text)
                    rep2 = ConstraintVerifier.verify(prompt, cand2)
                    if rep2.passed or len(rep2.violations) < len(last_rep.violations):
                        last_clean, last_rep = cand2, rep2
                    if rep2.passed:
                        notes.append(f"Escalated {m2_name} PASS (r2={r2})")
                        break
                    esc_msgs.append({"role": "assistant", "content": cand2})
                    esc_msgs.append({"role": "user", "content": rep2.feedback_prompt()})

        return CouncilTrace(
            task_kind="strict_spec",
            models_used=models_used,
            answer=last_clean,
            extracted=last_clean,
            verified=bool(last_rep is not None and last_rep.passed),
            rounds=rounds,
            elapsed_s=round(time.perf_counter() - t0, 2),
            notes=notes,
            constraint_report=last_rep,
        )

    def _solve_math_compute(self, prompt: str, max_rounds: int = 3) -> CouncilTrace:
        """数学・組合せ・確率・剰余計算: Aether-9B の Python 厳密スクリプト実行＋独立クロス検算."""
        t0 = time.perf_counter()
        # Python 厳密計算は Aether-9B (no-think, 高速・コード精度高) を第一走者にする
        m_name, backend = self.pool.get("aether-9b")
        use_think = self._should_think(m_name)
        models_used = [m_name]
        notes: list[str] = []

        messages = [
            {"role": "system", "content": MATH_PYTHON_SYS},
            {"role": "user", "content": prompt},
        ]
        last_clean = ""
        last_sbx: SandboxResult | None = None
        verified_answers: list[str] = []
        rounds = 0

        for r in range(1, max_rounds + 1):
            rounds = r
            gen = _gen(
                backend,
                messages=messages,
                max_tokens=3072 if use_think else 2048,
                temperature=0.0 if r == 1 else 0.2,
                seed=42 + r * 53,
                enable_thinking=use_think,
                presence_penalty=0.15 if m_name == "aether-9b" else 0.0,
            )
            last_clean = strip_think_blocks(gen.text)
            blocks = extract_python_blocks(last_clean) or extract_python_blocks(gen.text)
            if blocks:
                last_sbx = run_python_sandbox(blocks[-1], timeout_s=self.sandbox_timeout_s)
                if last_sbx.passed and last_sbx.stdout.strip():
                    out_last = last_sbx.stdout.strip().splitlines()[-1].strip()
                    if out_last.startswith("####"):
                        out_last = out_last[4:].strip()
                    verified_answers.append(out_last)
                    notes.append(f"{m_name} python_ok -> {out_last}")
                    break
                if r < max_rounds:
                    messages.append({"role": "assistant", "content": last_clean})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"検算コードの実行が失敗しました:\n{last_sbx.feedback_text()}\n"
                                "エラーを修正し、正確な答えを `print(...)` して最終行に `#### <答え>` を出力してください。"
                            ),
                        }
                    )
            else:
                ext = extract_final_answer(last_clean)
                if ext is not None and r == max_rounds:
                    verified_answers.append(ext)
                    notes.append(f"{m_name} direct_answer -> {ext}")
                    break
                if r < max_rounds:
                    messages.append({"role": "assistant", "content": last_clean})
                    messages.append(
                        {
                            "role": "user",
                            "content": "暗算ではなく必ず実行可能な検算用 Python コード（`fractions.Fraction` / DP / 全探索）を ```python ... ``` で書き、答えを `print(...)` してください。",
                        }
                    )

        # クロスモデル検算: Python 実行に失敗した場合、35B MoE (なければ 27B) -> LLM-jp-4.2 の順で昇格
        if not verified_answers and self.enable_cross_model_escalation:
            avail = self.pool.available_specialists()
            tier3 = "qwen-35b-moe" if "qwen-35b-moe" in avail else "qwen-27b"
            esc_order = [n for n in (tier3, "llm-jp-4.2") if n in avail and n != m_name]
            for alt in esc_order:
                m2_name, b2 = self.pool.get(alt)
                models_used.append(m2_name)
                g2 = _gen(
                    b2,
                    messages=[
                        {"role": "system", "content": MATH_PYTHON_SYS},
                        {"role": "user", "content": prompt},
                    ],
                    max_tokens=3072 if alt in {"llm-jp-4.2", "qwen-35b-moe"} else 2048,
                    temperature=0.0,
                    seed=123,
                    enable_thinking=(alt in {"llm-jp-4.2", "qwen-35b-moe"}),
                )
                c2 = strip_think_blocks(g2.text)
                b2_blocks = extract_python_blocks(c2) or extract_python_blocks(g2.text)
                if not b2_blocks:
                    # Thinking でトークン超過した場合は即 No-Think Python 直書きでフォールバック
                    g2 = _gen(
                        b2,
                        messages=[
                            {"role": "system", "content": MATH_PYTHON_SYS},
                            {"role": "user", "content": prompt},
                        ],
                        max_tokens=2048,
                        temperature=0.0,
                        seed=124,
                        enable_thinking=False,
                    )
                    c2 = strip_think_blocks(g2.text)
                    b2_blocks = extract_python_blocks(c2) or extract_python_blocks(g2.text)
                if b2_blocks:
                    sbx2 = run_python_sandbox(b2_blocks[-1], timeout_s=self.sandbox_timeout_s)
                    if sbx2.passed and sbx2.stdout.strip():
                        out2 = sbx2.stdout.strip().splitlines()[-1].strip()
                        if out2.startswith("####"):
                            out2 = out2[4:].strip()
                        verified_answers.append(out2)
                        last_sbx = sbx2
                        last_clean = f"{c2}\n\n#### {out2}"
                        notes.append(f"Escalated {m2_name} python_ok -> {out2}")
                        break

        # Python 実行出力を優先して最終回答を整形（暗算と食い違ったら Python 実測を優先！）
        final_ext = verified_answers[-1] if verified_answers else extract_final_answer(last_clean)
        final_answer = last_clean
        if final_ext and f"#### {final_ext}" not in final_answer:
            final_answer = f"{final_answer}\n\n#### {final_ext}"

        return CouncilTrace(
            task_kind="math_compute",
            models_used=models_used,
            answer=final_answer,
            extracted=final_ext,
            verified=bool(last_sbx is not None and last_sbx.passed),
            rounds=rounds,
            elapsed_s=round(time.perf_counter() - t0, 2),
            notes=notes,
            sandbox=last_sbx,
        )

    def _generate_code_with_fallback(
        self,
        backend: LLMBackend,
        messages: list[dict[str, str]],
        use_think: bool,
        seed: int,
        temperature: float = 0.0,
        required_apis: list[str] | None = None,
    ) -> tuple[str, str]:
        """Thinking ON でトークン枯渇してコードブロックが出なかった場合、即座に No-Think で救済する."""

        def _pick_best_block(blks: list[str]) -> str:
            if not blks:
                return ""
            if required_apis and len(blks) > 1:
                for b in reversed(blks):
                    if all(f"def {api}" in b or f"class {api}" in b for api in required_apis):
                        return b
            return blks[-1]

        gen = _gen(
            backend,
            messages=messages,
            max_tokens=self.think_tokens if use_think else 4096,
            temperature=temperature,
            seed=seed,
            enable_thinking=use_think,
            presence_penalty=0.0,
        )
        clean = strip_think_blocks(gen.text)
        # 重要: <think> 内の途中ヘルパー断片を誤抽出しないよう、必ず clean (</think> 以降) のみから抽出する！
        blks = extract_python_blocks(clean)
        if not blks and use_think:
            nudge_msgs = list(messages)
            if nudge_msgs and nudge_msgs[-1].get("role") == "user":
                nudge_msgs = list(nudge_msgs[:-1]) + [
                    {
                        "role": "user",
                        "content": (
                            nudge_msgs[-1]["content"]
                            + "\n\n【出力形式の厳守】長い思考や解説は一切書かず、完全な Python 実装コードだけを 1 つの ```python ... ``` ブロックで簡潔に出力してください。"
                        ),
                    }
                ]
            gen2 = _gen(
                backend,
                messages=nudge_msgs,
                max_tokens=4096,
                temperature=temperature,
                seed=seed + 17,
                enable_thinking=False,
                presence_penalty=0.0,
            )
            clean = strip_think_blocks(gen2.text)
            blks = extract_python_blocks(clean)
        code = _pick_best_block(blks)
        return code, (f"```python\n{code}\n```" if code else clean)

    def _synth_checks(self, backend: LLMBackend, prompt: str, thinking: bool, seed: int, floor: int = 8) -> tuple[str, str]:
        """合成テストを作る。assert が floor 件未満（参照実装を書いて力尽きた等）なら、具体例だけを書かせ直す."""
        suite = self.fuzz_oracle.synthesize_fuzz_suite(
            backend, prompt, "", enable_thinking=thinking, seed=seed, outsider_mode=True
        )
        n1 = count_asserts(suite)
        if n1 >= floor:
            return suite, f"{n1}"
        retry = self.fuzz_oracle.synthesize_fuzz_suite(
            backend,
            prompt
            + "\n\n【テストの書き方】参照実装・ランダムテスト・補助関数は一切書かず、具体的な入力と期待値だけの "
            "`assert 関数(入力) == 期待値` をトップレベルに 20 行ほど並べてください。",
            "",
            enable_thinking=False,
            seed=seed + 7,
            outsider_mode=True,
            max_tokens=3072,
        )
        n2 = count_asserts(retry)
        return (retry, f"{n1}->{n2}") if n2 > n1 else (suite, f"{n1}(retry {n2})")

    def _solve_code_consensus(self, prompt: str) -> CouncilTrace:
        """v6.6: 独立 k 候補を同じ合成テストで採点し、合意で選ぶ。誤った検査を修復根拠にしない."""
        t0 = time.perf_counter()
        required_apis = extract_api_contract(prompt)
        notes: list[str] = []
        models_used: list[str] = []
        suites: list[str] = []
        if self.enable_outsider_critic and "llm-jp-4.2" in self.pool.available_specialists():
            c_name, critic = self.pool.get("llm-jp-4.2")
            models_used.append(f"critic:{c_name}")
            suite, n = self._synth_checks(critic, prompt, True, 777)
            suites.append(suite)
            notes.append(f"critic asserts={n}")
        m_name, backend = self.pool.get("qwen-35b-moe")
        models_used.append(m_name)
        base_msgs = [{"role": "system", "content": CODE_SOLVER_SYS}, {"role": "user", "content": prompt}]

        # 思考ありの k 候補に、失敗傾向の異なる思考なし候補を 1 本加える
        n_gen = self.consensus_k + 1

        def _solve_one(i: int) -> tuple[str, str]:
            return self._generate_code_with_fallback(
                backend=backend,
                messages=base_msgs,
                use_think=i < self.consensus_k,
                seed=42 + i * 1009,
                temperature=0.0 if i in (0, self.consensus_k) else 0.6,
                required_apis=required_apis,
            )

        with ThreadPoolExecutor(max(1, getattr(backend, "parallel", 1))) as ex:
            f_test = ex.submit(self._synth_checks, backend, prompt, False, 101)
            generated = list(ex.map(_solve_one, range(n_gen)))
            suite, n = f_test.result()
            suites.append(suite)
            notes.append(f"self asserts={n}")
        suites = [s for s in suites if s.strip()]
        kept = [i for i, (c, _) in enumerate(generated) if c and not verify_api_contract(c, prompt)]
        cands = [generated[i] for i in kept]
        names = [f"think{i}" if i < self.consensus_k else "nothink" for i in kept]
        log = [{"stage": n, "code": c} for n, (c, _) in zip(names, cands)]
        notes.append(f"v6.6 candidates={len(cands)}/{n_gen} suites={len(suites)}")
        if not cands:
            ans = next((a for _, a in generated if a), "")
            return CouncilTrace("code_swe", models_used, ans, None, False, 1,
                                round(time.perf_counter() - t0, 2), notes, tests=suites)

        vecs = [run_check_vector(c, suites, protected=required_apis) for c, _ in cands]
        res = select_by_consensus(vecs)
        n_checks = len(res.supported) + len(res.suspect)
        notes.append(
            f"consensus best={names[res.best]} clusters={[[names[i] for i in g] for g in res.clusters]} "
            f"passed={[len(v.passed) for v in vecs]}/{n_checks} suspect={len(res.suspect)}"
        )
        rounds = 1
        # 別の独立候補が満たした検査を選抜候補だけが落とす場合に限り、1 回だけ修復する
        evidence = res.supported_failures(res.best)
        if evidence:
            rounds = 2
            best_vec = vecs[res.best]
            detail = "\n".join(
                f"- `{next(v.sources[c] for v in vecs if c in v.sources)}` -> {best_vec.errors.get(c, '未到達')}"
                for c in evidence[:8]
            )
            code, ans = self._generate_code_with_fallback(
                backend=backend,
                messages=base_msgs
                + [
                    {"role": "assistant", "content": cands[res.best][1][:9000]},
                    {
                        "role": "user",
                        "content": (
                            "独立に書かれた別実装は通過し、あなたの実装だけが落とした検査があります:\n"
                            f"{detail}\n\n"
                            "まず仕様文に照らして各検査の期待値が正しいかを判断し、検査の方が仕様違反ならその検査は無視してください。"
                            "実装側の誤りだけを直した完全な実装を 1 つの ```python ... ``` ブロックだけで出力してください。"
                        ),
                    },
                ],
                use_think=True,
                seed=4242,
                temperature=0.0,
                required_apis=required_apis,
            )
            if code and not verify_api_contract(code, prompt):
                log.append({"stage": "r2.repair", "code": code})
                v2 = run_check_vector(code, suites, protected=required_apis)
                if v2.passed > best_vec.passed:  # 真の上位集合のときだけ採用（退行を許さない）
                    cands.append((code, ans))
                    vecs.append(v2)
                    res.best = len(cands) - 1
                    notes.append(f"repair accepted ({len(best_vec.passed)} -> {len(v2.passed)})")
                else:
                    notes.append(f"repair rejected ({len(best_vec.passed)} vs {len(v2.passed)})")
        code, ans = cands[res.best]
        return CouncilTrace(
            task_kind="code_swe",
            models_used=models_used,
            answer=ans,
            extracted=code,
            verified=bool(vecs[res.best].passed) and not (res.supported - vecs[res.best].passed),
            rounds=rounds,
            elapsed_s=round(time.perf_counter() - t0, 2),
            notes=notes,
            candidates=log,
            tests=suites,
        )

    def _solve_code_swe(
        self,
        prompt: str,
        max_repair_rounds: int = 3,
        use_fuzz_oracle: bool = True,
    ) -> CouncilTrace:
        """コーディング・SWEバグ修正: 標準問題は Aether-9B、複雑設計は Tier-3 35B MoE + 異系統 Critic + Traceback 誘導修復."""
        t0 = time.perf_counter()
        avail = self.pool.available_specialists()
        complex_arch = is_complex_architecture_task(prompt)
        required_apis = extract_api_contract(prompt)
        if complex_arch and "qwen-35b-moe" in avail:
            primary_pref = "qwen-35b-moe"
        elif complex_arch and "qwen-27b" in avail:
            primary_pref = "qwen-27b"
        else:
            primary_pref = "aether-9b"

        # Frontier v6.3/v6.5 発見統合（ダビデ対ゴリアテ異系統 Critic + Spec分解 + ゼロ空テスト救済）:
        # 複雑設計タスクでは、35B の実装を見る前に異系統 8B (LLM-jp-4.2) がブラインド敵対テストを先行合成し、
        # 「自己テストの相関盲点」を打ち破る！（モデル切替も 8B -> 35B の 1 回だけ）
        models_used: list[str] = []
        notes: list[str] = []
        fuzz_code = ""
        outsider_used = False
        if (
            use_fuzz_oracle
            and self.enable_outsider_critic
            and complex_arch
            and primary_pref != "llm-jp-4.2"
            and "llm-jp-4.2" in avail
        ):
            out_name, out_backend = self.pool.get("llm-jp-4.2")
            models_used.append(f"critic:{out_name}")
            fuzz_code = self.fuzz_oracle.synthesize_fuzz_suite(
                critic_backend=out_backend,
                problem_prompt=prompt,
                candidate_code="",
                enable_thinking=True,
                seed=777,
                outsider_mode=True,
            )
            if fuzz_code.strip():
                outsider_used = True
                notes.append(f"v6.5_outsider_critic={out_name} ({len(fuzz_code.splitlines())} lines)")

        m_name, backend = self.pool.get(primary_pref)
        primary_think = (m_name == "qwen-35b-moe")
        models_used.append(m_name)
        notes.append(f"primary={m_name} (complex={complex_arch}, think={primary_think})")

        messages = [
            {"role": "system", "content": CODE_SOLVER_SYS},
            {"role": "user", "content": prompt},
        ]
        init_code, init_answer = self._generate_code_with_fallback(
            backend=backend,
            messages=messages,
            use_think=primary_think,
            seed=42,
            temperature=0.0,
            required_apis=required_apis,
        )
        rounds = 1

        # 異系統 Critic を使っていない（またはテスト合成が空だった）場合は主力モデルで Spec-TDD 合成
        if use_fuzz_oracle and init_code and not outsider_used:
            fuzz_code = self.fuzz_oracle.synthesize_fuzz_suite(
                critic_backend=backend,
                problem_prompt=prompt,
                candidate_code=init_code,
                enable_thinking=False,
                seed=101,
            )
            notes.append(f"synthesized_fuzz_lines={len(fuzz_code.splitlines())}")

        if not init_code:
            notes.append(f"{m_name} r1 EMPTY_CODE (raw_len={len(init_answer)})")

        has_fuzz = bool(fuzz_code.strip())

        def _evaluate_candidate(cand_code: str) -> tuple[SandboxResult, tuple[int, int, int, int], str]:
            """候補コードを契約検査＋ブラインドファズ（テスト側バグ自動隔離付き）＋粒度別スコアで評価する."""
            nonlocal fuzz_code, has_fuzz, outsider_used
            contract_errs = verify_api_contract(cand_code, prompt)
            if contract_errs:
                sbx = SandboxResult(
                    passed=False,
                    returncode=1,
                    stdout="",
                    stderr="\n".join(contract_errs),
                    elapsed_s=0.0,
                    code=cand_code,
                )
                return sbx, (0, 0, 0, 0), ""

            if not has_fuzz:
                syn = run_python_sandbox(cand_code, timeout_s=3.0)
                return syn, (0, 1 if syn.passed else 0, 0, 0), ""

            # Frontier v6.5.1: テスト側自身の構文/UnboundLocal/非API NameError を最大3回まで外科隔離
            sbx = self.fuzz_oracle.run_fuzz_check(cand_code, fuzz_code)
            for _ in range(3):
                if sbx.passed or not has_fuzz:
                    break
                new_fuzz, q_note = quarantine_broken_fuzz(
                    cand_code, fuzz_code, required_apis=required_apis, stderr=sbx.stderr
                )
                if q_note is None:
                    break
                notes.append(q_note)
                fuzz_code = new_fuzz
                has_fuzz = bool(fuzz_code.strip())
                if not has_fuzz:
                    # 異系統テストが全滅した場合は主力モデルでクリーンな Spec-TDD を再合成
                    if use_fuzz_oracle and outsider_used:
                        outsider_used = False
                        fuzz_code = self.fuzz_oracle.synthesize_fuzz_suite(
                            critic_backend=backend,
                            problem_prompt=prompt,
                            candidate_code=cand_code,
                            enable_thinking=False,
                            seed=131,
                        )
                        has_fuzz = bool(fuzz_code.strip())
                        notes.append(f"fallback_self_fuzz_lines={len(fuzz_code.splitlines())}")
                    if not has_fuzz:
                        syn = run_python_sandbox(cand_code, timeout_s=3.0)
                        return syn, (0, 1 if syn.passed else 0, 0, 0), ""
                sbx = self.fuzz_oracle.run_fuzz_check(cand_code, fuzz_code)

            if sbx.passed:
                return sbx, (1, 1, 10**6, 0), ""

            # 失敗時のみ詳細診断: Traceback の exact 失敗行 + 全チェック単位の粒度別スコア
            ctx = extract_failing_test_context(cand_code, fuzz_code, sbx.stderr)
            p_cnt, t_cnt, fail_summary = score_fuzz_assertions(
                cand_code, fuzz_code, timeout_s=self.fuzz_oracle.timeout_s
            )
            syn = run_python_sandbox(cand_code, timeout_s=3.0)
            diag_parts: list[str] = []
            if ctx:
                diag_parts.append(ctx)
            if t_cnt > 0:
                diag_parts.append(
                    f"[ブラインド個別チェック通過率: {p_cnt}/{t_cnt}]\n"
                    + (f"失敗項目一覧:\n{fail_summary}" if fail_summary else "")
                )
            rank = (0, 1 if syn.passed else 0, p_cnt, -t_cnt)
            return sbx, rank, "\n\n".join(diag_parts)

        # AST API 契約検査（0.1ms）＋ 合成 Spec-TDD / 異系統 Critic テストで Traceback 誘導自己修復ループ
        best_code = init_code
        best_answer = init_answer
        best_sbx: SandboxResult | None = None
        best_rank: tuple[int, int, int, int] = (-1, -1, -1, 0)
        last_sbx: SandboxResult | None = None
        last_diag = ""

        if init_code:
            last_sbx, init_rank, last_diag = _evaluate_candidate(init_code)
            best_sbx = last_sbx
            best_rank = init_rank

            if last_sbx.passed and has_fuzz:
                notes.append(f"{m_name} r1 PASS {'v6.5 Outsider Critic' if outsider_used else 'blind Spec-TDD'}")
            elif not has_fuzz:
                notes.append(f"{m_name} r1 syntax_only (no_fuzz, ok={last_sbx.passed})")
            else:
                err_tail = last_sbx.stderr.strip().splitlines()[-1] if last_sbx.stderr.strip() else "timeout"
                notes.append(f"{m_name} r1 FAIL (score={init_rank[2]}/{-init_rank[3]}): {err_tail}")
                prev_ans = init_answer
                for r in range(2, max_repair_rounds + 1):
                    rounds = r
                    src_label = "異系統独立テスト（Outsider Critic）" if outsider_used else "独立 Spec-TDD / 差分ファズテスト"
                    diag_section = f"\n\n{last_diag[:1800]}" if last_diag else ""
                    repair_msgs = [
                        {"role": "system", "content": CODE_SOLVER_SYS},
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": prev_ans[:6000]},
                        {
                            "role": "user",
                            "content": (
                                f"あなたのコードを{src_label}で検証したところ失敗しました:\n"
                                f"{last_sbx.feedback_text()[:1200]}"
                                f"{diag_section}\n\n"
                                "上記の失敗行・エラー原因（必須関数名・アルゴリズム・境界条件・時間計算量・仕様解釈）を徹底分析し、"
                                "検出されたバグをすべて修正した完全な実装を 1 つの ```python ... ``` ブロックだけで出力してください。"
                            ),
                        },
                    ]
                    cand_code, cand_ans = self._generate_code_with_fallback(
                        backend=backend,
                        messages=repair_msgs,
                        use_think=primary_think,
                        seed=42 + r * 97,
                        temperature=0.15 * (r - 1),
                        required_apis=required_apis,
                    )
                    if not cand_code:
                        notes.append(f"{m_name} r{r} EMPTY_CODE")
                        continue
                    sbx_r, rank_r, diag_r = _evaluate_candidate(cand_code)
                    if rank_r > best_rank:
                        best_code = cand_code
                        best_answer = cand_ans
                        best_sbx = sbx_r
                        best_rank = rank_r
                    last_sbx = sbx_r
                    last_diag = diag_r
                    prev_ans = cand_ans
                    if sbx_r.passed and has_fuzz:
                        notes.append(f"{m_name} r{r} PASS {'v6.5 Outsider Critic!' if outsider_used else 'blind Spec-TDD!'}")
                        break
                    notes.append(f"{m_name} r{r} FAIL (score={rank_r[2]}/{-rank_r[3]})")

        # Frontier v6.4/v6.5 SWE-Fuzz: テスト通過後でも未到達行（coverage-gaps < 92%）があれば狙い撃ちテストを追加！
        if (
            self.enable_swe_fuzz
            and best_code
            and has_fuzz
            and best_sbx is not None
            and best_sbx.passed
        ):
            cov1 = self.fuzz_oracle.run_coverage_check(best_code, fuzz_code)
            notes.append(f"swe_fuzz_cov1={cov1.coverage_pct}% ({cov1.covered_lines}/{cov1.total_lines})")
            if cov1.passed and cov1.uncovered_lines and cov1.coverage_pct < 92.0:
                gap_tests = self.fuzz_oracle.synthesize_coverage_gap_tests(
                    critic_backend=backend,
                    problem_prompt=prompt,
                    candidate_code=best_code,
                    cov_report=cov1,
                    enable_thinking=False,
                    seed=303,
                )
                if gap_tests.strip():
                    combined_fuzz = f"{fuzz_code}\n\n# --- SWE-Fuzz Coverage-Gap Tests ---\n{gap_tests}"
                    cov2 = self.fuzz_oracle.run_coverage_check(best_code, combined_fuzz)
                    notes.append(
                        f"swe_fuzz_cov2={cov2.coverage_pct}% ({cov2.covered_lines}/{cov2.total_lines}, ok={cov2.passed})"
                    )
                    if not cov2.passed:
                        # 未テスト分岐に潜んでいたバグを発見！修正ラウンドを発動
                        rounds += 1
                        gap_ctx = extract_failing_test_context(best_code, combined_fuzz, cov2.sandbox.stderr)
                        gap_ctx_block = f"\n\n{gap_ctx}" if gap_ctx else ""
                        repair_msgs = [
                            {"role": "system", "content": CODE_SOLVER_SYS},
                            {"role": "user", "content": prompt},
                            {"role": "assistant", "content": best_answer},
                            {
                                "role": "user",
                                "content": (
                                    "SWE-Fuzz カバレッジ誘導テスト（以前は未実行だった分岐を狙い撃ちしたテスト）でバグが検出されました:\n"
                                    f"{cov2.sandbox.feedback_text()}"
                                    f"{gap_ctx_block}\n\n"
                                    "この未到達分岐のバグを修正した完全な実装を 1 つの ```python ... ``` ブロックだけで出力してください。"
                                ),
                            },
                        ]
                        fixed_code, fixed_ans = self._generate_code_with_fallback(
                            backend=backend,
                            messages=repair_msgs,
                            use_think=primary_think,
                            seed=509,
                            temperature=0.0,
                            required_apis=required_apis,
                        )
                        if fixed_code and not verify_api_contract(fixed_code, prompt):
                            sbx_fix = self.fuzz_oracle.run_fuzz_check(fixed_code, combined_fuzz)
                            if sbx_fix.passed:
                                best_code = fixed_code
                                best_answer = fixed_ans
                                best_sbx = sbx_fix
                                notes.append("swe_fuzz_bug_repaired!")

        # クロスモデル昇格: 主力が未検証/失敗の場合、未試行のパートナー（35B MoE -> Aether-9B -> LLM-jp-4.2）へ昇格
        need_escalation = (not best_code) or (best_sbx is None) or (not best_sbx.passed)
        if need_escalation and self.enable_cross_model_escalation:
            esc_cands = [n for n in ("qwen-35b-moe", "aether-9b", "llm-jp-4.2") if n in avail and n not in models_used]
            if esc_cands:
                alt = esc_cands[0]
                m2_name, b2 = self.pool.get(alt)
                models_used.append(m2_name)
                rounds += 1
                esc_prompt = prompt
                if best_sbx is not None and not best_sbx.passed:
                    esc_diag = f"\n{last_diag[:800]}" if last_diag else ""
                    esc_prompt += (
                        "\n\n【注意: 別の実装で以下のエッジケース/検証失敗が発生しました。同じ罠を避けて設計してください】\n"
                        f"{best_sbx.feedback_text()[:600]}{esc_diag}"
                    )
                cand2, ans2 = self._generate_code_with_fallback(
                    backend=b2,
                    messages=[
                        {"role": "system", "content": CODE_SOLVER_SYS},
                        {"role": "user", "content": esc_prompt},
                    ],
                    use_think=self._should_think(m2_name),
                    seed=314,
                    temperature=0.0,
                    required_apis=required_apis,
                )
                if cand2:
                    sbx2, rank2, _ = _evaluate_candidate(cand2)
                    if sbx2.passed and has_fuzz:
                        best_code = cand2
                        best_answer = ans2
                        best_sbx = sbx2
                        best_rank = rank2
                        notes.append(f"Escalated {m2_name} PASS blind Spec-TDD!")
                    elif rank2 > best_rank:
                        best_code = cand2
                        best_answer = ans2
                        best_sbx = sbx2
                        best_rank = rank2
                        notes.append(f"Escalated {m2_name} improved best (score={rank2[2]}/{-rank2[3]})")
                    else:
                        notes.append(f"Escalated {m2_name} did not beat best (score={rank2[2]}/{-rank2[3]} <= {best_rank[2]}/{-best_rank[3]})")

        return CouncilTrace(
            task_kind="code_swe",
            models_used=models_used,
            answer=best_answer,
            extracted=best_code or None,
            verified=bool(best_sbx is not None and best_sbx.passed and (has_fuzz or not use_fuzz_oracle)),
            rounds=rounds,
            elapsed_s=round(time.perf_counter() - t0, 2),
            notes=notes,
            sandbox=best_sbx,
        )

    def _solve_ja_general(self, prompt: str) -> CouncilTrace:
        t0 = time.perf_counter()
        m_name, backend = self.pool.get("llm-jp-4.2")
        use_think = self._should_think(m_name)
        gen = backend.generate(
            messages=[
                {"role": "system", "content": JA_GENERAL_SYS},
                {"role": "user", "content": prompt},
            ],
            max_tokens=2048 if use_think else 1024,
            temperature=0.0,
            seed=42,
            enable_thinking=use_think,
        )
        clean = strip_think_blocks(gen.text)
        return CouncilTrace(
            task_kind="ja_general",
            models_used=[m_name],
            answer=clean,
            extracted=extract_final_answer(clean) or clean,
            verified=True,
            rounds=1,
            elapsed_s=round(time.perf_counter() - t0, 2),
            notes=[f"routed={m_name} (think={use_think})"],
        )

    def solve(
        self,
        prompt: str,
        task_kind: str | None = None,
        use_fuzz_oracle: bool = True,
    ) -> CouncilTrace:
        """タスクを自動分類し、Frontier v6 Opus-Slayer パイプラインで解決する."""
        kind = task_kind or classify_task(prompt)
        if kind == "strict_spec":
            return self._solve_strict_spec(prompt)
        if kind == "code_swe":
            if (
                self.consensus_k > 1
                and is_complex_architecture_task(prompt)
                and "qwen-35b-moe" in self.pool.available_specialists()
            ):
                return self._solve_code_consensus(prompt)
            return self._solve_code_swe(prompt, use_fuzz_oracle=use_fuzz_oracle)
        if kind == "math_compute":
            return self._solve_math_compute(prompt)
        return self._solve_ja_general(prompt)


class CouncilBackend(LLMBackend):
    """Web UI (`server.py`) のモデル切替からそのまま使える Frontier v6 Council バックエンド."""

    def __init__(self, base_dir: Path | None = None, context: int = 8192) -> None:
        self.pool = SpecialistPool(base_dir=base_dir, context=context)
        self.council = FrontierCouncil(self.pool)
        # 起動直後は主力の Aether-9B を温めておく
        self.pool.get("aether-9b")

    def generate(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 1024,
        temperature: float = 0.2,
        top_p: float = 0.95,
        seed: int = 42,
        enable_thinking: bool = False,
        on_piece: Callable[[str], None] | None = None,
    ) -> GenerationResult:
        # 最新のユーザー発言から専門モデルを自動選択
        user_msgs = [m.get("content", "") for m in messages if m.get("role") == "user"]
        last_user = user_msgs[-1] if user_msgs else ""
        kind = classify_task(last_user)
        avail = self.pool.available_specialists()
        if kind == "code_swe":
            if is_complex_architecture_task(last_user) and "qwen-35b-moe" in avail:
                preferred = "qwen-35b-moe"
            else:
                preferred = "aether-9b"
        elif kind == "math_compute":
            preferred = "aether-9b"
        else:
            preferred = "llm-jp-4.2"
        m_name, backend = self.pool.get(preferred)
        use_think = enable_thinking or (m_name in {"llm-jp-4.2", "qwen-35b-moe"})
        return backend.generate(
            messages=messages,
            max_tokens=max(max_tokens, 3072 if m_name == "qwen-35b-moe" else 2048) if use_think else max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            enable_thinking=use_think,
            on_piece=on_piece,
        )

    def close(self) -> None:
        self.pool.close()
