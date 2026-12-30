"""Frontier v6.6: 独立候補の合意で「テスト側の誤り」と「実装側の誤り」を分離する選抜器（CodeT 系）.

v6.5 までは Critic の assert を無条件に正しいものとして 35B に修復を強いていたため、
Critic の期待値が誤っていると正しい実装を壊し得た。ここでは
  1. 合成テストを assert 単位まで分解し、候補ごとの合否ベクトルを取る
  2. どの候補も満たさない検査は「テスト側が疑わしい」として修復根拠から外す
  3. 合否ベクトルが同じ候補をまとめ、(候補数 × 通過検査数) が最大の集団から 1 つ選ぶ
隠しテストは一切参照しない。
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from mini_llm.frontier.sandbox import _clean_code_block

_VECTOR_HARNESS = r'''
import ast, json, sys
CAND, SUITES, PROTECTED = json.loads(open("payload.json", encoding="utf-8").read())

def emit(kind, cid, src="", err=""):
    sys.__stdout__.write("\n__CHK__" + json.dumps([kind, cid, src, err], ensure_ascii=False) + "\n")
    sys.__stdout__.flush()

base = {"__name__": "candidate"}
try:
    exec(compile(CAND, "solution.py", "exec"), base)
except BaseException as e:
    emit("fatal", "import", "", f"{type(e).__name__}: {e}")
    raise SystemExit(0)

def has_assert(node):
    return any(isinstance(s, (ast.Assert, ast.Raise)) for s in ast.walk(node))

def run_block(stmts, ns, text, prefix):
    for st in stmts:
        if isinstance(st, (ast.Import, ast.ImportFrom, ast.ClassDef)) or (
            isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef))
        ):
            check = False
        else:
            check = has_assert(st)
        cid = f"{prefix}:L{st.lineno}"
        src = (ast.get_source_segment(text, st) or "").strip()[:400]
        if check:
            emit("start", cid, src)
        try:
            exec(compile(ast.Module(body=[st], type_ignores=[]), "tests.py", "exec"), ns)
        except BaseException as e:
            emit("fail" if check else "setup_error", cid, src, f"{type(e).__name__}: {e}"[:300])
            if not check:
                # 失敗した準備文の変数に古い値が残ると、後続の検査が偽の合格になり得る
                for t in ast.walk(st):
                    if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store):
                        ns.pop(t.id, None)
        else:
            if check:
                emit("pass", cid, src)

def own_nodes(node):
    """入れ子の関数・クラスの中は見ずに、自分のレベルの構文だけを列挙する."""
    for ch in ast.iter_child_nodes(node):
        yield ch
        if not isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            yield from own_nodes(ch)

def flat_ok(fn):
    return not any(isinstance(s, (ast.Return, ast.Yield, ast.Nonlocal, ast.Global)) for s in own_nodes(fn))

def is_main_guard(n):
    return isinstance(n, ast.If) and "__name__" in ast.dump(n.test)

def calls(stmts):
    return {n.value.func.id for n in stmts if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
            and isinstance(n.value.func, ast.Name)}

def used_outside(tree, fn):
    return any(isinstance(s, ast.Name) and s.id == fn.name
               for n in tree.body if n is not fn and not is_main_guard(n) for s in ast.walk(n))

for si, text in enumerate(SUITES):
    try:
        tree = ast.parse(text)
    except SyntaxError:
        continue
    ns = dict(base)
    ns["__name__"] = "tests"
    called = calls(tree.body)
    for n in tree.body:
        if is_main_guard(n):
            called |= calls(n.body)
    fns, top = [], []
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name in PROTECTED:
            continue  # テストが検証対象をダミーで上書きするのを防ぐ
        if (
            isinstance(n, ast.FunctionDef)
            and not n.args.args
            and any(isinstance(s, ast.Assert) for s in ast.walk(n))
            and (n.name.startswith("test") or n.name in called or not used_outside(tree, n))
        ):
            fns.append(n)
        elif is_main_guard(n):
            continue
        else:
            top.append(n)
    names = {f.name for f in fns}
    top = [n for n in top if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                                  and isinstance(n.value.func, ast.Name) and n.value.func.id in names)]
    # 補助関数・import を先に定義してから検査関数を 1 文ずつ展開する
    run_block(top, ns, text, f"S{si}")
    for f in fns:
        if flat_ok(f):
            run_block(f.body, dict(ns), text, f"S{si}.{f.name}")
            continue
        cid = f"S{si}.{f.name}"
        emit("start", cid, f"{f.name}()")
        try:
            loc = dict(ns)
            exec(compile(ast.Module(body=[f], type_ignores=[]), "tests.py", "exec"), loc)
            loc[f.name]()
        except BaseException as e:
            emit("fail", cid, f"{f.name}()", f"{type(e).__name__}: {e}"[:300])
        else:
            emit("pass", cid, f"{f.name}()")
emit("done", "done")
'''


@dataclass
class CheckVector:
    """1 候補の検査ごとの合否."""

    results: dict[str, bool] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    fatal: str = ""
    timed_out: bool = False

    @property
    def passed(self) -> set[str]:
        return {k for k, ok in self.results.items() if ok}


def count_asserts(suite: str) -> int:
    """コメント等の文字列ではなく、構文木上の assert 文を数える."""
    try:
        return sum(isinstance(n, ast.Assert) for n in ast.walk(ast.parse(suite)))
    except SyntaxError:
        return 0


def run_check_vector(
    candidate_code: str, suites: list[str], timeout_s: float = 20.0, protected: list[str] | None = None
) -> CheckVector:
    """候補に全テストを assert 単位で適用する。途中でハングしても、そこまでの結果は失わない."""
    vec = CheckVector()
    with tempfile.TemporaryDirectory(prefix="frontier_vec_") as tmp:
        Path(tmp, "payload.json").write_text(
            json.dumps([_clean_code_block(candidate_code), [_clean_code_block(s) for s in suites], protected or []]),
            encoding="utf-8",
        )
        Path(tmp, "harness.py").write_text(_VECTOR_HARNESS, encoding="utf-8")
        env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
        try:
            out = subprocess.run(
                [sys.executable, "-I", "harness.py"], cwd=tmp, capture_output=True, timeout=timeout_s, env=env
            ).stdout
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout or b""
            vec.timed_out = True
    done = False
    for ln in out.decode("utf-8", "replace").splitlines():
        if not ln.startswith("__CHK__"):
            continue
        try:
            kind, cid, src, err = json.loads(ln[7:])
        except json.JSONDecodeError:
            continue
        if kind == "done":
            done = True
        elif kind == "fatal":
            vec.fatal = err
        elif kind in ("start", "fail", "pass"):
            vec.results[cid] = kind == "pass"
            vec.sources[cid] = src
            if kind == "start":
                vec.errors[cid] = f"Timeout（{timeout_s:.0f}秒以内に終わらない）"
            elif kind == "pass":
                vec.errors.pop(cid, None)
            else:
                vec.errors[cid] = err
        elif kind == "setup_error":
            vec.errors[cid] = f"setup: {err}"
    if not done and not vec.fatal and not vec.timed_out:
        vec.fatal = "harness aborted"
    return vec


@dataclass
class ConsensusResult:
    best: int
    supported: set[str]
    suspect: set[str]
    clusters: list[list[int]]
    vectors: list[CheckVector]

    def supported_failures(self, idx: int) -> list[str]:
        """候補 idx が落とし、かつ別の独立候補は満たしている検査（=修復の根拠にしてよい検査）."""
        return sorted(self.supported - self.vectors[idx].passed)


def select_by_consensus(vectors: list[CheckVector]) -> ConsensusResult:
    """合否ベクトルの一致する候補集団を (人数 × 通過検査数) で順位付けし、代表を選ぶ."""
    if not vectors:
        raise ValueError("候補がありません")
    everything = set().union(*(set(v.results) for v in vectors))
    supported = set().union(*(v.passed for v in vectors))
    groups: dict[frozenset[str], list[int]] = defaultdict(list)
    for i, v in enumerate(vectors):
        if not v.fatal:
            groups[frozenset(v.passed)].append(i)
    if not groups:
        return ConsensusResult(0, set(), everything, [], vectors)
    ranked = sorted(groups.items(), key=lambda kv: (-(len(kv[1]) * len(kv[0])), -len(kv[0]), kv[1][0]))
    return ConsensusResult(
        best=ranked[0][1][0],
        supported=supported,
        suspect=everything - supported,
        clusters=[idx for _, idx in ranked],
        vectors=vectors,
    )
