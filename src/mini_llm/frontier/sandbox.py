"""コード実行＆自動採点サンドボックス（Test-Time Verification & GRPO 報酬の共通基盤）."""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import time
from dataclasses import dataclass
from pathlib import Path

_PY_BLOCK_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_ANY_BLOCK_RE = re.compile(r"```\s*\n(.*?)```", re.DOTALL)
_FINAL_ANS_RE = re.compile(r"(?:####|最終回答[:：]?|FINAL_ANSWER[:：]?)\s*([^\n]+)", re.IGNORECASE)


@dataclass
class SandboxResult:
    passed: bool
    returncode: int
    stdout: str
    stderr: str
    elapsed_s: float
    code: str
    timed_out: bool = False

    def feedback_text(self) -> str:
        if self.passed:
            out = self.stdout.strip()
            return f"実行成功（終了コード 0, {self.elapsed_s:.2f}s）" + (f"\n標準出力:\n{out[:800]}" if out else "")
        if self.timed_out:
            return f"タイムアウト（{self.elapsed_s:.1f}秒を超過しました。無限ループや計算量を見直してください）"
        parts = [f"実行失敗（終了コード {self.returncode}）"]
        if self.stderr.strip():
            parts.append(f"エラー出力:\n{self.stderr.strip()[-1200:]}")
        if self.stdout.strip():
            parts.append(f"標準出力:\n{self.stdout.strip()[-600:]}")
        return "\n".join(parts)


def _clean_code_block(raw: str) -> str:
    return textwrap.dedent(raw.strip("\r\n")).rstrip()


def extract_python_blocks(text: str) -> list[str]:
    """回答テキストから Python コードブロックをすべて抽出する（共通インデントを安全に除去）."""
    blocks = [_clean_code_block(m.group(1)) for m in _PY_BLOCK_RE.finditer(text) if m.group(1).strip()]
    if blocks:
        return blocks
    # python 指定がないコードブロックも、Python らしければフォールバック抽出
    fallback = []
    for m in _ANY_BLOCK_RE.finditer(text):
        code = _clean_code_block(m.group(1))
        if any(kw in code for kw in ("def ", "import ", "print(", "assert ", "return ")):
            fallback.append(code)
    if fallback:
        return fallback
    # 閉じフェンス ``` が途切れた未完ブロック、またはフェンスなしの生 Python コードを AST 検証付きで救出
    m_open = re.search(r"```(?:python|py)?\s*\n(.*)$", text, flags=re.DOTALL | re.IGNORECASE)
    raw_cand = _clean_code_block(m_open.group(1)) if m_open else _clean_code_block(text)
    if raw_cand and any(kw in raw_cand for kw in ("def ", "class ")):
        try:
            tree = ast.parse(raw_cand)
            if any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for n in tree.body):
                return [raw_cand]
        except SyntaxError:
            pass
    return []


def extract_final_answer(text: str) -> str | None:
    """`#### 答え` または `最終回答: ...` から最終回答を抽出する."""
    matches = list(_FINAL_ANS_RE.finditer(text))
    if not matches:
        return None
    ans = matches[-1].group(1).strip()
    # 「最終回答: #### 802」のようにプレフィックスが重なった場合も綺麗に数値/答えだけ取り出す
    ans = re.sub(r"^(?:#+\s*|[:：]\s*)+", "", ans).strip()
    return ans or None


_AUTO_INVOKE_TEST_FOOTER = (
    "\n# --- Auto-invoke zero-arg test_*() helpers if defined without direct call ---\n"
    "import inspect as _aether_insp\n"
    "for _k, _fn in list(globals().items()):\n"
    "    if _k.startswith('test_') and callable(_fn):\n"
    "        try:\n"
    "            _sig = _aether_insp.signature(_fn)\n"
    "            if all(p.default is not _aether_insp.Parameter.empty for p in _sig.parameters.values()):\n"
    "                _fn()\n"
    "        except TypeError:\n"
    "            pass\n"
)


def run_python_sandbox(
    code: str,
    test_code: str | None = None,
    timeout_s: float = 8.0,
) -> SandboxResult:
    """一時ディレクトリ内の独立サブプロセスで Python コード＋検証テストを実行する."""
    full_code = _clean_code_block(code)
    if test_code and test_code.strip():
        tc = _clean_code_block(test_code)
        full_code = f"{full_code}\n\n# --- Verification Tests ---\n{tc}\n{_AUTO_INVOKE_TEST_FOOTER}"

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="frontier_sbx_") as tmpdir:
        script_path = Path(tmpdir) / "solution.py"
        script_path.write_text(full_code, encoding="utf-8")

        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"

        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
                env=env,
            )
            elapsed = time.perf_counter() - t0
            return SandboxResult(
                passed=(proc.returncode == 0),
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                elapsed_s=elapsed,
                code=full_code,
            )
        except subprocess.TimeoutExpired as exc:
            elapsed = time.perf_counter() - t0
            return SandboxResult(
                passed=False,
                returncode=-1,
                stdout=(exc.stdout or "") if isinstance(exc.stdout, str) else "",
                stderr="TimeoutExpired",
                elapsed_s=elapsed,
                code=full_code,
                timed_out=True,
            )


@dataclass
class CoverageReport:
    """SWE-Fuzz 方式の行カバレッジ・未到達分岐レポート."""

    passed: bool
    total_lines: int
    covered_lines: int
    coverage_pct: float
    uncovered_lines: list[tuple[int, str]]
    sandbox: SandboxResult

    def format_gaps(self, max_lines: int = 18) -> str:
        if not self.uncovered_lines:
            return f"Line coverage: {self.coverage_pct:.1f}% ({self.covered_lines}/{self.total_lines}) — 未到達行なし"
        rows = [
            f"Line coverage: {self.coverage_pct:.1f}% ({self.covered_lines}/{self.total_lines}) — 未到達コード行 (coverage-gaps):"
        ]
        for ln, txt in self.uncovered_lines[:max_lines]:
            rows.append(f"  L{ln:03d}: {txt}")
        if len(self.uncovered_lines) > max_lines:
            rows.append(f"  ... (+{len(self.uncovered_lines) - max_lines} more uncovered lines)")
        return "\n".join(rows)


def _collect_executable_body_lines(code: str) -> set[int]:
    """AST から関数/メソッド本体内の実行対象行番号（docstring・空行・def宣言を除く）を抽出する."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return set()
    exec_lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            start_idx = 0
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                start_idx = 1
            for stmt in body[start_idx:]:
                for sub in ast.walk(stmt):
                    if isinstance(sub, ast.stmt) and not isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        if getattr(sub, "lineno", None) is not None:
                            exec_lines.add(int(sub.lineno))
    return exec_lines


def measure_code_coverage(
    code: str,
    test_code: str,
    timeout_s: float = 8.0,
) -> CoverageReport:
    """SWE-Fuzz 方式: 隔離サブプロセス内で sys.settrace を使い、実行テスト＋未到達行を同時に計測する."""
    clean_sol = _clean_code_block(code)
    clean_test = _clean_code_block(test_code)
    if clean_test:
        clean_test = f"{clean_test}\n{_AUTO_INVOKE_TEST_FOOTER}"
    sol_lines = clean_sol.splitlines()
    target_lines = _collect_executable_body_lines(clean_sol)

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="frontier_cov_") as tmpdir:
        tmp = Path(tmpdir)
        sol_path = tmp / "solution.py"
        sol_path.write_text(clean_sol + "\n", encoding="utf-8")
        cov_json = tmp / "cov.json"
        runner_path = tmp / "_cov_runner.py"
        runner_src = (
            "import json, sys\n"
            f"TARGET = {str(sol_path.resolve())!r}\n"
            "hit = set()\n"
            "def _tr(frame, event, arg):\n"
            "    if event == 'line' and frame.f_code.co_filename == TARGET:\n"
            "        hit.add(frame.f_lineno)\n"
            "    return _tr\n"
            "ns = {'__name__': '__main__', '__file__': TARGET}\n"
            "sys.settrace(_tr)\n"
            "try:\n"
            "    exec(compile(open(TARGET, encoding='utf-8').read(), TARGET, 'exec'), ns)\n"
            f"    exec(compile({clean_test!r}, '<tests>', 'exec'), ns)\n"
            "finally:\n"
            "    sys.settrace(None)\n"
            f"    open({str(cov_json.resolve())!r}, 'w', encoding='utf-8').write(json.dumps(sorted(hit)))\n"
        )
        runner_path.write_text(runner_src, encoding="utf-8")

        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"

        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(runner_path)],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
                env=env,
            )
            elapsed = time.perf_counter() - t0
            sbx = SandboxResult(
                passed=(proc.returncode == 0),
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                elapsed_s=elapsed,
                code=clean_sol,
            )
        except subprocess.TimeoutExpired as exc:
            elapsed = time.perf_counter() - t0
            sbx = SandboxResult(
                passed=False,
                returncode=-1,
                stdout=(exc.stdout or "") if isinstance(exc.stdout, str) else "",
                stderr="TimeoutExpired",
                elapsed_s=elapsed,
                code=clean_sol,
                timed_out=True,
            )

        executed: set[int] = set()
        if cov_json.is_file():
            try:
                executed = set(json.loads(cov_json.read_text(encoding="utf-8")))
            except Exception:
                executed = set()

    if not target_lines:
        return CoverageReport(
            passed=sbx.passed,
            total_lines=0,
            covered_lines=0,
            coverage_pct=100.0 if sbx.passed else 0.0,
            uncovered_lines=[],
            sandbox=sbx,
        )

    covered = target_lines & executed
    uncovered = sorted(target_lines - executed)
    uncovered_pairs = [
        (ln, sol_lines[ln - 1].rstrip())
        for ln in uncovered
        if 1 <= ln <= len(sol_lines)
    ]
    pct = round(100.0 * len(covered) / max(1, len(target_lines)), 1)
    return CoverageReport(
        passed=sbx.passed,
        total_lines=len(target_lines),
        covered_lines=len(covered),
        coverage_pct=pct,
        uncovered_lines=uncovered_pairs,
        sandbox=sbx,
    )
