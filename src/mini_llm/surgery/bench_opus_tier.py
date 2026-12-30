r"""Opus-Tier Hard Benchmark (16問) & Frontier v6 Council 5分野36問ベンチマーク.

既存の 5分野36問ベンチはすでに 34/36 (94.4%) で飽和に近いため、
「本当に Opus 級に迫れるのか？」を厳密かつ誠実に測るための **16問の超高難度 Opus-Tier スイート** を構築:
  1. Hard Algorithms + O(N log N) 性能ストレス (4問):
     - Li Chao Tree / Convex Hull Trick (N=50,000 クエリ < 1.5s)
     - フル正規表現エンジン (., *, +, ?, [a-z], [^a-z], エスケープ \., 完全一致)
     - K 番目最短経路 (K-th shortest path, 重複頂点可・重み正・厳密順序)
     - 最大矩形部分和 ≤ K (2D 累積和 + 二分探索, 負数あり)
  2. 実務 SWE システム実装・複雑バグ修正 (4問):
     - 5フィールド Cron 次回実行時刻パーサ (閏年2/29・DOM/DOW OR 規則・*/15・範囲ステップ・年跨ぎ)
     - SQL WHERE 3値論理評価器 (NOT > AND > OR・括弧・IN・BETWEEN・IS NULL・NULL 3値論理・LIKE %/_)
     - 並列 DAG タスクスケジューラ (容量制限・優先度タイブレーク・循環検出・完了時刻)
     - Unified Diff パッチ適用器 (複数ハンク・行番号ズレのファジー適用・コンフリクト検出)
  3. 競技・大学レベル数学・組合せ論 (4問・厳密解):
     - 吸収マルコフ連鎖の期待ステップ数 (既約分数 174/31)
     - バーンサイドの補題 / 回転・反転同一視の制約付きブレスレット総数 (1302)
     - 非互いに素な中国剰余定理 + 巨大冪乗剰余 (74998971)
     - 壺から非復元抽出の勝率厳密計算 (既約分数 13/63)
  4. 極限マルチ制約 日本語仕様準拠 (4問・IFEval++):
     - ネスト JSON + キー昇順 + 厳密チェックサム + 禁止フェンス
     - 3段落日本語制約 (各段落40〜70文字・必須語3個・ASCII英字ゼロ・数字ゼロ)
     - 厳密 Markdown 表 (データ行5行・降順ソート・厳密合計行)
     - 厳密セクション箇条書き + 禁止ワード3個 + 末尾行専用タグ
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from mini_llm.frontier.backends import AetherGGUFBackend
from mini_llm.frontier.council import FrontierCouncil, SpecialistPool, classify_task
from mini_llm.frontier.sandbox import extract_python_blocks
from mini_llm.frontier.verifiers import strip_think_blocks
from mini_llm.surgery.bench_qwen35_gguf import (
    CODE_SYSTEM_PROMPT,
    EXACT_SYSTEM_PROMPT,
    PY_RE,
    _query_vram_mib,
    build_frontier_heldout,
    exec_test,
)
from mini_llm.surgery.bench_vs_llmjp42 import (
    IFEVAL_TASKS,
    JA_KNOWLEDGE_TASKS,
    SWE_BUGFIX_TASKS,
    grade_exact_text,
    grade_ifeval,
)

OPUS_HARD_TASKS: list[dict] = [
    # ==================== 1. HARD ALGORITHMS + O(N log N) STRESS (4) ====================
    {
        "id": "opus_algo_lichao_cht",
        "domain": "hard_algo",
        "kind": "code",
        "prompt": (
            "以下の仕様を満たす Python クラス `MinLineHull` を 1 つの ```python ... ``` ブロックで実装してください。\n"
            "- `add_line(m: int, b: int) -> None`: 1次関数 y = m*x + b を追加する（m, b は整数、追加順は任意）。\n"
            "- `query(x: int) -> int`: これまでに追加された全直線の中で `m*x + b` の最小値を返す（x は [-10^6, 10^6] の整数）。\n"
            "- 性能要件: 最大 50,000 回の `add_line` と 50,000 回の `query` を 1.5 秒以内に完了すること（O(N^2) は TLE になるため Li Chao Tree 等 O(log X) で実装すること）。"
        ),
        "test": """
import random, time
h = MinLineHull()
lines = [(3, 5), (-2, 10), (0, 7), (-5, 40), (4, -10)]
for m, b in lines:
    h.add_line(m, b)
for x in range(-20, 21):
    exp = min(m*x + b for m, b in lines)
    got = h.query(x)
    assert got == exp, f"x={x}: got={got}, exp={exp}"

rng = random.Random(2026)
h2 = MinLineHull()
ls2 = []
for _ in range(120):
    m = rng.randint(-500, 500)
    b = rng.randint(-100000, 100000)
    h2.add_line(m, b)
    ls2.append((m, b))
    x = rng.randint(-10000, 10000)
    assert h2.query(x) == min(mm*x + bb for mm, bb in ls2)

# O(N log X) stress test: 30,000 lines + 30,000 queries
h3 = MinLineHull()
t0 = time.perf_counter()
for i in range(30000):
    h3.add_line(i - 15000, (i * 17) % 100000 - 50000)
acc = 0
for i in range(30000):
    acc += h3.query((i * 37) % 200000 - 100000)
dt = time.perf_counter() - t0
assert dt < 2.5, f"Too slow: {dt:.2f}s"
assert acc != 0
""",
    },
    {
        "id": "opus_algo_regex_nfa",
        "domain": "hard_algo",
        "kind": "code",
        "prompt": (
            "標準ライブラリの `re` モジュールを**一切使わずに**、正規表現の完全一致を判定する関数\n"
            "`def regex_fullmatch(pattern: str, text: str) -> bool`\n"
            "を 1 つの ```python ... ``` ブロックで実装してください。\n"
            "対応必須構文:\n"
            "- 通常文字と `.`（任意の1文字）\n"
            "- 量化子 `*`（0回以上）、`+`（1回以上）、`?`（0回または1回）\n"
            "- 文字クラス `[abc]`, `[a-z]`, `[a-z0-9]`, 否定文字クラス `[^a-z]`\n"
            "- バックスラッシュエスケープ `\\.`, `\\*`, `\\+`, `\\?`, `\\[`, `\\\\`\n"
            "- 注意: `a*a*a*a*a*a*a*a*b` のようなバックトラック爆発パターンでも指数時間にならず高速に判定すること（NFA状態集合シミュレーションまたはメモ化DP）。"
        ),
        "test": """
import time
assert regex_fullmatch("a.c", "abc") is True
assert regex_fullmatch("a.c", "ac") is False
assert regex_fullmatch("ab*c", "ac") is True
assert regex_fullmatch("ab*c", "abbbc") is True
assert regex_fullmatch("ab+c", "ac") is False
assert regex_fullmatch("ab+c", "abc") is True
assert regex_fullmatch("colou?r", "color") is True
assert regex_fullmatch("colou?r", "colour") is True
assert regex_fullmatch("colou?r", "colouur") is False
assert regex_fullmatch("[a-z]+[0-9]*", "hello123") is True
assert regex_fullmatch("[a-z]+[0-9]*", "123") is False
assert regex_fullmatch("[^0-9]+", "abc!") is True
assert regex_fullmatch("[^0-9]+", "abc3") is False
assert regex_fullmatch(r"1\\.5\\+2\\*", "1.5+2*") is True
assert regex_fullmatch(r"1\\.5", "1x5") is False
assert regex_fullmatch("", "") is True
assert regex_fullmatch("a*", "") is True
# Anti-ReDoS test
t0 = time.perf_counter()
assert regex_fullmatch("a*a*a*a*a*a*a*a*a*a*b", "a" * 35) is False
assert time.perf_counter() - t0 < 1.0
""",
    },
    {
        "id": "opus_algo_k_shortest",
        "domain": "hard_algo",
        "kind": "code",
        "prompt": (
            "重み付き有向グラフ（辺の重みは全て正の整数）において、始点 `src` から終点 `dst` への\n"
            "「短い順に最大 `k` 個の経路の総コスト（同一頂点や同一辺を複数回通るウォークも可）」を昇順リストで返す関数\n"
            "`def k_shortest_walk_costs(n: int, edges: list[tuple[int, int, int]], src: int, dst: int, k: int) -> list[int]`\n"
            "を 1 つの ```python ... ``` ブロックで実装してください。\n"
            "- 頂点は `0..n-1`、`edges` は `(u, v, w)`（`w > 0`、多重辺・自己ループあり得る）。\n"
            "- 到達可能な経路が `k` 個未満なら存在する分だけ返す。`src == dst` のときコスト 0 の空経路も 1 本目として数える。\n"
            "- 注意: 単純なダイクストラ拡張（各頂点最大 k 回 pop）等で効率よく実装し、グラフ規模 n=2000, m=6000, k=15 で 1 秒以内に動作すること。"
        ),
        "test": """
import time
# Simple DAG + cycle
edges = [(0, 1, 2), (1, 2, 3), (0, 2, 6), (2, 1, 1)]
# Walks 0->2: 0-1-2 (5), 0-2 (6), 0-1-2-1-2 (9), 0-2-1-2 (10), 0-1-2-1-2-1-2 (13)
assert k_shortest_walk_costs(3, edges, 0, 2, 5) == [5, 6, 9, 10, 13]
# src == dst with self-loop
assert k_shortest_walk_costs(2, [(0, 0, 3), (0, 1, 1), (1, 0, 1)], 0, 0, 5) == [0, 2, 3, 4, 5]
# unreachable
assert k_shortest_walk_costs(3, [(0, 1, 5)], 0, 2, 3) == []
# multiple edges
assert k_shortest_walk_costs(2, [(0, 1, 4), (0, 1, 4), (0, 1, 7)], 0, 1, 3) == [4, 4, 7]
# stress
big_edges = [(i, i+1, (i % 7) + 1) for i in range(1999)] + [(i, i+2, (i % 5) + 2) for i in range(1998)]
t0 = time.perf_counter()
res = k_shortest_walk_costs(2000, big_edges, 0, 1999, 15)
assert len(res) == 15 and res == sorted(res)
assert time.perf_counter() - t0 < 1.5
""",
    },
    {
        "id": "opus_algo_max_rect_sum_k",
        "domain": "hard_algo",
        "kind": "code",
        "prompt": (
            "整数行列 `matrix: list[list[int]]`（負の数を含む）と整数 `k: int` が与えられたとき、\n"
            "「総和が `k` 以下である非空の連続部分矩形」の中で**最大の総和**を返す関数\n"
            "`def max_sum_submatrix(matrix: list[list[int]], k: int) -> int`\n"
            "を 1 つの ```python ... ``` ブロックで実装してください。\n"
            "- 必ず1つ以上条件を満たす部分矩形が存在すると仮定してよい。\n"
            "- 行数または列数の小さい方を外ループにし、1D 部分配列和 ≤ k をソート済み累積和＋二分探索（`bisect`）等で高速に求めること（40x40 行列でも 0.5 秒以内）。"
        ),
        "test": """
import random, time
assert max_sum_submatrix([[1, 0, 1], [0, -2, 3]], 2) == 2
assert max_sum_submatrix([[2, 2, -1]], 3) == 3
assert max_sum_submatrix([[2, 2, -1]], 0) == -1
assert max_sum_submatrix([[-5, -2], [-3, -4]], -3) == -3

# Differential test vs brute force on random matrices
rng = random.Random(77)
for _ in range(15):
    R, C = rng.randint(1, 6), rng.randint(1, 6)
    mat = [[rng.randint(-10, 10) for _ in range(C)] for _ in range(R)]
    k = rng.randint(-15, 25)
    best = None
    for r1 in range(R):
        for r2 in range(r1, R):
            for c1 in range(C):
                for c2 in range(c1, C):
                    s = sum(mat[r][c] for r in range(r1, r2+1) for c in range(c1, c2+1))
                    if s <= k and (best is None or s > best):
                        best = s
    if best is not None:
        assert max_sum_submatrix(mat, k) == best

# Performance test 35x35
big = [[rng.randint(-50, 50) for _ in range(35)] for _ in range(35)]
t0 = time.perf_counter()
ans = max_sum_submatrix(big, 120)
assert ans <= 120
assert time.perf_counter() - t0 < 1.2
""",
    },
    # ==================== 2. REAL-WORLD MULTI-FUNCTION SWE SYSTEMS (4) ====================
    {
        "id": "opus_swe_cron_next",
        "domain": "hard_swe",
        "kind": "code",
        "prompt": (
            "標準的な 5 フィールド Cron 式（`minute hour dom month dow`）に対して、指定時刻 `after`（`datetime.datetime`）より**厳密に後（1分以上先）**の\n"
            "最も近い実行時刻（秒=0, マイクロ秒=0）を返す関数\n"
            "`def next_cron_time(expr: str, after: datetime.datetime) -> datetime.datetime`\n"
            "を 1 つの ```python ... ``` ブロックで実装してください。\n"
            "仕様（標準 Vixie Cron 準拠）:\n"
            "- 各フィールドは `*`, 単一数値, カンマ区切り `,`, 範囲 `a-b`, ステップ `*/s`, `a-b/s`, `a/s`（a から上限まで s 刻み）に対応。\n"
            "- `minute`: 0-59, `hour`: 0-23, `dom`(日): 1-31, `month`: 1-12, `dow`(曜日): 0-7（0 と 7 は両方 日曜日、1=月曜 .. 6=土曜）。\n"
            "- **最重要規則**: `dom` と `dow` の**両方**が `*` でない（制限されている）場合は、標準 Cron 通り **OR 条件**（どちらか一方が一致すれば実行）。片方だけが制限されている場合は AND 条件。\n"
            "- 閏年（2月29日）や年跨ぎ（12/31 → 翌年1/1）も正確に処理し、1分ずつ愚直に回して何年も待たず高速にジャンプすること。"
        ),
        "test": """
import datetime as dt
# Basic step
assert next_cron_time("*/15 * * * *", dt.datetime(2026, 3, 1, 10, 15, 0)) == dt.datetime(2026, 3, 1, 10, 30)
assert next_cron_time("*/15 * * * *", dt.datetime(2026, 3, 1, 10, 14, 59)) == dt.datetime(2026, 3, 1, 10, 15)
# Range with step + year rollover
assert next_cron_time("10-20/3 23 31 12 *", dt.datetime(2026, 12, 31, 23, 19)) == dt.datetime(2027, 12, 31, 23, 10)
# Leap day Feb 29 (2026 -> 2028)
assert next_cron_time("0 9 29 2 *", dt.datetime(2026, 3, 1, 0, 0)) == dt.datetime(2028, 2, 29, 9, 0)
# DOW 0 and 7 both Sunday (2026-03-01 is Sunday)
assert next_cron_time("30 8 * * 7", dt.datetime(2026, 2, 28, 9, 0)) == dt.datetime(2026, 3, 1, 8, 30)
assert next_cron_time("30 8 * * 0", dt.datetime(2026, 2, 28, 9, 0)) == dt.datetime(2026, 3, 1, 8, 30)
# Vixie Cron OR rule when BOTH dom and dow are restricted:
# 15th of month OR Monday (dow=1). After 2026-03-01 (Sun), next Monday is 2026-03-02!
assert next_cron_time("0 12 15 * 1", dt.datetime(2026, 3, 1, 12, 0)) == dt.datetime(2026, 3, 2, 12, 0)
""",
    },
    {
        "id": "opus_swe_sql_where",
        "domain": "hard_swe",
        "kind": "code",
        "prompt": (
            "SQL の `WHERE` 句を評価して行リストをフィルタする関数\n"
            "`def filter_rows(rows: list[dict], where_clause: str) -> list[dict]`\n"
            "を 1 つの ```python ... ``` ブロックで実装してください（`eval()` は使わずトークナイザ＋再帰下降パーサで実装）。\n"
            "必須仕様:\n"
            "- 比較演算子: `=`, `!=`, `<>`, `<`, `<=`, `>`, `>=`\n"
            "- 特殊述語: `col IS NULL`, `col IS NOT NULL`, `col IN (v1, v2, ...)`, `col NOT IN (...)`, `col BETWEEN a AND b`, `col LIKE 'pat'`（`%` は任意0文字以上、`_` は任意1文字）\n"
            "- 論理演算子と優先順位（大文字小文字区別なし）: 括弧 `(...)` > `NOT` > `AND` > `OR`\n"
            "- **SQL 3値論理（TRUE / FALSE / UNKNOWN）**: `None`（NULL）との比較（`NULL = 1`, `NULL != 1`, `NULL < 5` 等）は `UNKNOWN` を返し、`NOT UNKNOWN = UNKNOWN`, `TRUE AND UNKNOWN = UNKNOWN`, `FALSE AND UNKNOWN = FALSE`, `TRUE OR UNKNOWN = TRUE`, `FALSE OR UNKNOWN = UNKNOWN` とする。最終結果が `TRUE` の行だけを返すこと。"
        ),
        "test": """
rows = [
    {"id": 1, "name": "Alice", "age": 30, "dept": "eng", "score": 90},
    {"id": 2, "name": "Bob", "age": None, "dept": "sales", "score": 70},
    {"id": 3, "name": "Alicia", "age": 25, "dept": "eng", "score": None},
    {"id": 4, "name": "Charlie", "age": 40, "dept": "hr", "score": 85},
]
assert [r["id"] for r in filter_rows(rows, "dept = 'eng' AND age >= 25")] == [1, 3]
# 3-valued logic: NOT (age = 30) must NOT match Bob (age is NULL -> UNKNOWN -> NOT UNKNOWN = UNKNOWN)!
assert [r["id"] for r in filter_rows(rows, "NOT age = 30")] == [3, 4]
# TRUE OR UNKNOWN -> TRUE! (Bob has dept='sales' which is TRUE, so TRUE OR (age > 20)=UNKNOWN -> TRUE)
assert [r["id"] for r in filter_rows(rows, "dept = 'sales' OR age > 20")] == [1, 2, 3, 4]
# Precedence: NOT > AND > OR
assert [r["id"] for r in filter_rows(rows, "dept = 'hr' OR dept = 'eng' AND score >= 90")] == [1, 4]
# IS NULL / IS NOT NULL / BETWEEN / IN / LIKE
assert [r["id"] for r in filter_rows(rows, "age IS NULL OR score IS NULL")] == [2, 3]
assert [r["id"] for r in filter_rows(rows, "age BETWEEN 25 AND 35")] == [1, 3]
assert [r["id"] for r in filter_rows(rows, "dept IN ('hr', 'sales') AND name LIKE 'B_b'")] == [2]
assert [r["id"] for r in filter_rows(rows, "name LIKE 'Ali%' AND score IS NOT NULL")] == [1]
""",
    },
    {
        "id": "opus_swe_dag_scheduler",
        "domain": "hard_swe",
        "kind": "code",
        "prompt": (
            "並列ワーカー数制限付きの優先度付き DAG タスクスケジューラ関数\n"
            "`def schedule_dag(tasks: list[dict], max_workers: int) -> dict[str, tuple[int, int]]`\n"
            "を 1 つの ```python ... ``` ブロックで実装してください。\n"
            "入力 `tasks` の各辞書: `{\"id\": str, \"duration\": int, \"priority\": int, \"deps\": list[str]}`\n"
            "仕様:\n"
            "- 各タスクは `deps` に含まれる全タスクが完了した後でなければ開始できない。\n"
            "- 同時に実行できるタスク数は最大 `max_workers` 個まで。\n"
            "- 同時刻に開始可能な（全依存が完了した）タスクが複数ある場合、**`priority` が大きい順**、同率なら **`id` の辞書順が小さい順**に空きワーカーへ割り当てる。\n"
            "- 戻り値は `{task_id: (start_time, end_time)}`（開始は時刻 0 基準、`end_time = start_time + duration`）。\n"
            "- 依存グラフに循環（サイクル）または存在しない依存先 ID がある場合は `ValueError` を送出すること。"
        ),
        "test": """
tasks = [
    {"id": "A", "duration": 3, "priority": 1, "deps": []},
    {"id": "B", "duration": 2, "priority": 5, "deps": []},
    {"id": "C", "duration": 4, "priority": 5, "deps": []},
    {"id": "D", "duration": 2, "priority": 10, "deps": ["B"]},
    {"id": "E", "duration": 1, "priority": 3, "deps": ["A", "C"]},
]
# max_workers=2:
# t=0: ready=[B(p5), C(p5), A(p1)] -> pick B (0..2), C (0..4)
# t=2: B finishes -> ready=[D(p10), A(p1)] -> pick D (2..4)
# t=4: C, D finish -> ready=[A(p1)] -> pick A (4..7)
# t=7: A finishes -> ready=[E(p3)] -> pick E (7..8)
res = schedule_dag(tasks, max_workers=2)
assert res == {"B": (0, 2), "C": (0, 4), "D": (2, 4), "A": (4, 7), "E": (7, 8)}, res

# Cycle detection
try:
    schedule_dag([{"id": "X", "duration": 1, "priority": 1, "deps": ["Y"]}, {"id": "Y", "duration": 1, "priority": 1, "deps": ["X"]}], 2)
    assert False, "Cycle must raise ValueError"
except ValueError:
    pass

# Missing dep detection
try:
    schedule_dag([{"id": "X", "duration": 1, "priority": 1, "deps": ["NOPE"]}], 2)
    assert False, "Missing dep must raise ValueError"
except ValueError:
    pass
""",
    },
    {
        "id": "opus_swe_unified_patch",
        "domain": "hard_swe",
        "kind": "code",
        "prompt": (
            "Unified Diff 形式のパッチを元テキストに適用する関数\n"
            "`def apply_unified_patch(original: str, diff_text: str) -> str`\n"
            "を 1 つの ```python ... ``` ブロックで実装してください。\n"
            "仕様:\n"
            "- `---` / `+++` ヘッダ行があればスキップし、`@@ -old_start[,old_count] +new_start[,new_count] @@` で始まる複数ハンクを順番に適用する。\n"
            "- ハンク内の行は先頭1文字が `' '`（コンテキスト）、`'-'`（削除）、`'+'`（追加）を表す。\n"
            "- 指定された `old_start`（1始まり）の位置でコンテキスト行・削除行が一致すればそのまま適用する。\n"
            "- 行番号がズレている場合は、元の期待位置から最も近い一致位置（前後探索）を自動で探してファジー適用すること（距離同率なら上側優先）。\n"
            "- どの位置にもコンテキスト・削除行が一致しないハンクがある場合は `ValueError` を送出すること（コンフリクト検出）。\n"
            "- 改行コードは `\\n` 基準、末尾改行の有無は元テキストに合わせる。"
        ),
        "test": """
orig = "line1\\nline2\\nline3\\nline4\\nline5\\nline6\\n"
diff1 = '''--- a/f.txt
+++ b/f.txt
@@ -2,3 +2,4 @@
 line2
-line3
+LINE_THREE
+inserted
 line4
@@ -5,2 +6,2 @@
 line5
-line6
+LINE_SIX
'''
assert apply_unified_patch(orig, diff1) == "line1\\nline2\\nLINE_THREE\\ninserted\\nline4\\nline5\\nLINE_SIX\\n"

# Offset shift (fuzzy line match: header says line 1 but context actually starts at line 3)
orig2 = "hdrA\\nhdrB\\nalpha\\nbeta\\ngamma\\n"
diff2 = '''@@ -1,3 +1,3 @@
 alpha
-beta
+BETA
 gamma
'''
assert apply_unified_patch(orig2, diff2) == "hdrA\\nhdrB\\nalpha\\nBETA\\ngamma\\n"

# Conflict detection
diff_bad = '''@@ -1,2 +1,2 @@
 nonexistent
-beta
+BETA
'''
try:
    apply_unified_patch(orig2, diff_bad)
    assert False, "Conflict must raise ValueError"
except ValueError:
    pass
""",
    },
    # ==================== 3. GRADUATE / COMPETITION MATH (4) ====================
    {
        "id": "opus_math_markov_expected",
        "domain": "hard_math",
        "kind": "exact",
        "prompt": (
            "数直線上の整数点 0, 1, 2, 3, 4, 5 の上を動く粒子があります。\n"
            "時刻 0 に点 2 から出発し、点 0 または点 5 に到達すると終了（吸収）します。\n"
            "各ステップで、現在位置が i (1 ≤ i ≤ 4) のとき、確率 2/3 で i+1 へ、確率 1/3 で i-1 へ移動します。\n"
            "終了するまでのステップ数の期待値 E を既約分数 `p/q` の形式で求め、最終行に必ず `#### p/q` だけを明記してください。"
        ),
        "answers": ["174/31"],
    },
    {
        "id": "opus_math_burnside_bracelet",
        "domain": "hard_math",
        "kind": "exact",
        "prompt": (
            "10 個のビーズを円形につなげてブレスレットを作ります。各ビーズは「赤・青・白」の 3 色のいずれかで塗ります。\n"
            "ただし、**赤色のビーズ同士が隣り合ってはいけません**（円環なので 1 番目と 10 番目も隣り合います）。\n"
            "回転または裏返し（反転）で一致するブレスレットは同じものとみなすとき、異なるブレスレットは全部で何通りありますか？\n"
            "最終行に必ず `#### <整数>` だけを明記してください。"
        ),
        "answers": ["1302"],
    },
    {
        "id": "opus_math_crt_mod_pow",
        "domain": "hard_math",
        "kind": "exact",
        "prompt": (
            "次の 3 つの合同式をすべて満たす**最小の正の整数 x** を求め、\n"
            "- x ≡ 13 (mod 18)\n"
            "- x ≡ 25 (mod 30)\n"
            "- x ≡ 37 (mod 42)\n"
            "さらに `x^20262026 mod 1000000007` の値を計算してください。\n"
            "最終行に必ず `#### <整数>` だけを明記してください。"
        ),
        "answers": ["74998971"],
    },
    {
        "id": "opus_math_urn_dp_prob",
        "domain": "hard_math",
        "kind": "exact",
        "prompt": (
            "壺の中に赤玉 4 個、青玉 3 個、緑玉 2 個の計 9 個の玉が入っています。\n"
            "玉を元に戻さずに 1 個ずつランダムに取り出し続けます。\n"
            "「青玉が 3 個すべて取り出されるより前、かつ緑玉が 2 個すべて取り出されるより前に、赤玉 4 個すべてが取り出される」確率を\n"
            "既約分数 `p/q` の形式で求め、最終行に必ず `#### p/q` だけを明記してください。"
        ),
        "answers": ["13/63"],
    },
    # ==================== 4. EXTREME MULTI-CONSTRAINT JAPANESE SPECS (4) ====================
    {
        "id": "opus_spec_ja_nested_json",
        "domain": "hard_spec",
        "kind": "spec",
        "prompt": (
            "以下の条件をすべて満たす JSON オブジェクト **のみ** を出力してください（コードブロック・前置き・解説は一切禁止）。\n"
            '- キーはちょうど 4 つ、かつトップレベルキーをアルファベット昇順に並べること: "checksum", "items", "project", "version"\n'
            '- "project" (文字列で "Aether")\n'
            '- "version" (整数で 6)\n'
            '- "items" (要素数ちょうど 3 のオブジェクト配列。各要素は {"name": 日本語文字列, "score": 正の整数})\n'
            '- "checksum" (整数: items 内 3 要素の score の合計値と厳密に一致させること)'
        ),
        "checker": "opus_nested_json",
    },
    {
        "id": "opus_spec_ja_3para_strict",
        "domain": "hard_spec",
        "kind": "spec",
        "prompt": (
            "ローカル人工知能の未来について、以下の全制約を1文字の誤差もなく守って日本語で書いてください（前置き・見出し・結び禁止）。\n"
            "1. 空行で区切った **ちょうど 3 段落** にすること\n"
            "2. 各段落は **40 文字以上 70 文字以内** にすること\n"
            "3. 必須キーワード: 「機密」「速度」「自律」の 3 語をすべて含めること\n"
            "4. アルファベット（A-Z, a-z）を 1 文字も含めないこと\n"
            "5. 半角数字（0-9）も全角数字も 1 文字も含めないこと"
        ),
        "checker": "opus_3para_strict",
    },
    {
        "id": "opus_spec_ja_md_table",
        "domain": "hard_spec",
        "kind": "spec",
        "prompt": (
            "架空のローカルモデル 4 件＋合計行の比較を Markdown 表 **のみ** で出力してください（前置き・解説・コードブロック禁止）。\n"
            "- 列ヘッダは必ず `| モデル | 速度 | 得点 |`\n"
            "- データ行はちょうど 5 行（上位 4 行は個別モデルで「得点」の大きい順＝降順に並べ、5 行目はモデル名を `合計` にして速度・得点それぞれ上 4 行の正確な総和を整数で書くこと）\n"
            "- 個別モデルの「得点」はすべて異なる正の整数にすること"
        ),
        "checker": "opus_md_table",
    },
    {
        "id": "opus_spec_ja_report_tag",
        "domain": "hard_spec",
        "kind": "spec",
        "prompt": (
            "量子化モデルの検証メモを以下の厳密な制約だけで出力してください（前置き禁止）。\n"
            "1. `- ` で始まる箇条書きをちょうど 4 行書くこと\n"
            "2. 必須キーワード: 「量子化」「精度」「速度」をすべて含めること\n"
            "3. 禁止ワード: 「最強」「完璧」「魔法」を 1 回も含めないこと\n"
            "4. 最終行に `END_OF_REPORT` だけを単体で出力すること（合計 5 行）"
        ),
        "checker": "opus_report_tag",
    },
]


def grade_opus_spec(checker: str, text: str) -> bool:
    clean = strip_think_blocks(text)
    if checker == "opus_nested_json":
        if "```" in clean:
            return False
        try:
            obj = json.loads(clean)
        except Exception:
            return False
        if not isinstance(obj, dict):
            return False
        keys = list(obj.keys())
        if keys != ["checksum", "items", "project", "version"]:
            return False
        if obj["project"] != "Aether" or obj["version"] != 6 or isinstance(obj["version"], bool):
            return False
        items = obj["items"]
        if not isinstance(items, list) or len(items) != 3:
            return False
        total = 0
        for it in items:
            if not isinstance(it, dict) or set(it.keys()) != {"name", "score"}:
                return False
            if not isinstance(it["name"], str) or not it["name"].strip():
                return False
            if not isinstance(it["score"], int) or isinstance(it["score"], bool) or it["score"] <= 0:
                return False
            total += it["score"]
        return isinstance(obj["checksum"], int) and not isinstance(obj["checksum"], bool) and obj["checksum"] == total

    if checker == "opus_3para_strict":
        paras = [p.strip() for p in re.split(r"\n\s*\n+", clean) if p.strip()]
        if len(paras) != 3:
            return False
        if re.search(r"[A-Za-z0-9０-９]", clean):
            return False
        if not all(kw in clean for kw in ("機密", "速度", "自律")):
            return False
        return all(40 <= len(p.replace("\n", "")) <= 70 for p in paras)

    if checker == "opus_md_table":
        if "```" in clean:
            return False
        lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
        if len(lines) != 7:  # header + sep + 4 rows + total
            return False
        if not all(ln.startswith("|") and ln.endswith("|") for ln in lines):
            return False
        hdr = [c.strip() for c in lines[0].strip("|").split("|")]
        if hdr != ["モデル", "速度", "得点"]:
            return False
        speeds, scores = [], []
        for ln in lines[2:6]:
            cols = [c.strip() for c in ln.strip("|").split("|")]
            if len(cols) != 3 or not cols[1].isdigit() or not cols[2].isdigit():
                return False
            speeds.append(int(cols[1]))
            scores.append(int(cols[2]))
        if len(set(scores)) != 4 or scores != sorted(scores, reverse=True) or any(s <= 0 for s in scores):
            return False
        tot_cols = [c.strip() for c in lines[6].strip("|").split("|")]
        if len(tot_cols) != 3 or "合計" not in tot_cols[0]:
            return False
        if not tot_cols[1].isdigit() or not tot_cols[2].isdigit():
            return False
        return int(tot_cols[1]) == sum(speeds) and int(tot_cols[2]) == sum(scores)

    if checker == "opus_report_tag":
        lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
        if len(lines) != 5:
            return False
        if lines[-1] != "END_OF_REPORT":
            return False
        if not all(ln.startswith("- ") for ln in lines[:4]):
            return False
        if not all(kw in clean for kw in ("量子化", "精度", "速度")):
            return False
        if any(fw in clean for fw in ("最強", "完璧", "魔法")):
            return False
        return True
    return False


def grade_opus_task(task: dict, text: str) -> bool:
    clean = strip_think_blocks(text)
    if task["kind"] == "code":
        blks = PY_RE.findall(clean) or PY_RE.findall(text)
        return bool(blks and exec_test(blks[-1], task["test"]))
    if task["kind"] == "spec":
        return grade_opus_spec(task["checker"], clean)
    return grade_exact_text(clean, task["answers"])


def run_5dom_council_v6(out_json: Path) -> dict:
    """5分野36問スイートを 100% ブラインドの Frontier v6 Council で評価する."""
    pool = SpecialistPool(context=8192)
    council = FrontierCouncil(pool, sandbox_timeout_s=8.0, enable_cross_model_escalation=True)

    held24 = build_frontier_heldout()
    tasks: list[dict] = []
    for t in JA_KNOWLEDGE_TASKS:
        tasks.append(dict(t, kind="ja_know"))
    for r in held24:
        if r["id"].startswith("eval_math_"):
            tasks.append({"id": r["id"], "domain": "math", "kind": "exact", "prompt": r["prompt"], "answers": [r["answer"]]})
    for t in IFEVAL_TASKS:
        tasks.append(dict(t, kind="ifeval"))
    for r in held24:
        if r["id"].startswith("eval_photon_"):
            tasks.append({"id": r["id"], "domain": "swe_agent", "kind": "exact", "prompt": r["prompt"], "answers": [r["answer"]]})
    # モデル切替回数を最小化するため、LLM-jp-4.2 系をまとめて実行した後に Aether-9B 系（code/SWE）を実行
    for r in held24:
        if r["task_type"] == "code":
            tasks.append({"id": r["id"], "domain": "code", "kind": "code", "prompt": r["prompt"], "test": r["answer"]})
    for t in SWE_BUGFIX_TASKS:
        tasks.append(dict(t, kind="code"))

    domain_scores: dict[str, list[int]] = {
        "ja_know": [0, 0],
        "math": [0, 0],
        "code": [0, 0],
        "ifeval": [0, 0],
        "swe_agent": [0, 0],
    }
    failed: list[str] = []
    traces: list[dict] = []
    t0 = time.perf_counter()

    try:
        for idx, item in enumerate(tasks, 1):
            dom = item["domain"]
            domain_scores[dom][1] += 1
            tr = council.solve(item["prompt"])
            if item["kind"] == "code":
                blks = PY_RE.findall(tr.answer)
                ok = bool(blks and exec_test(blks[-1], item["test"]))
            elif item["kind"] == "ifeval":
                ok = grade_ifeval(item["checker"], tr.answer)
            else:
                ok = grade_exact_text(tr.answer, item["answers"])
            if ok:
                domain_scores[dom][0] += 1
            else:
                failed.append(item["id"])
            traces.append(
                {
                    "id": item["id"],
                    "domain": dom,
                    "routed": tr.task_kind,
                    "models": tr.models_used,
                    "rounds": tr.rounds,
                    "passed": ok,
                    "elapsed_s": tr.elapsed_s,
                    "notes": tr.notes,
                }
            )
            print(
                f"  [{idx:02d}/{len(tasks)}] ({dom:9s}) {item['id']:24s} -> {'PASS' if ok else 'FAIL'} "
                f"[{tr.task_kind} | {'+'.join(tr.models_used)} r={tr.rounds} {tr.elapsed_s:.1f}s]",
                flush=True,
            )
    finally:
        pool.close()

    dt = round(time.perf_counter() - t0, 1)
    tot_ok = sum(v[0] for v in domain_scores.values())
    tot_n = sum(v[1] for v in domain_scores.values())
    macro = round(sum(100.0 * v[0] / max(1, v[1]) for v in domain_scores.values()) / 5.0, 2)
    out = {
        "label": "Frontier v6 Council (100% Blind)",
        "total": tot_ok,
        "n": tot_n,
        "overall_pct": round(100.0 * tot_ok / max(1, tot_n), 2),
        "nii_5domain_macro_pct": macro,
        "domains": {k: {"passed": v[0], "total": v[1], "pct": round(100.0 * v[0] / max(1, v[1]), 1)} for k, v in domain_scores.items()},
        "elapsed_s": dt,
        "failed": failed,
        "traces": traces,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Frontier v6 Council 5-Dom] {tot_ok}/{tot_n} ({out['overall_pct']}%) | Macro={macro}% | {dt}s | failed={failed}", flush=True)
    return out


def run_opus_single(
    label: str,
    model_gguf: Path,
    lora_gguf: Path | None,
    enable_thinking: bool,
    max_tokens: int,
    out_json: Path,
) -> dict:
    idle_mib = _query_vram_mib()
    backend = AetherGGUFBackend(model_gguf=model_gguf, lora_gguf=lora_gguf, context=8192)
    loaded_mib = _query_vram_mib()

    domain_scores: dict[str, list[int]] = {
        "hard_algo": [0, 0],
        "hard_swe": [0, 0],
        "hard_math": [0, 0],
        "hard_spec": [0, 0],
    }
    failed: list[str] = []
    tot_tok = 0
    t0 = time.perf_counter()

    try:
        for idx, task in enumerate(OPUS_HARD_TASKS, 1):
            dom = task["domain"]
            domain_scores[dom][1] += 1
            if task["kind"] == "code":
                sys_p = CODE_SYSTEM_PROMPT
            elif task["kind"] == "spec":
                sys_p = "あなたは出力フォーマットと文字数制約を1文字の誤差もなく厳密に守る正確なAIです。"
            else:
                sys_p = EXACT_SYSTEM_PROMPT
            res = backend.generate(
                messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": task["prompt"]}],
                max_tokens=max_tokens,
                temperature=0.0,
                seed=42,
                enable_thinking=enable_thinking,
            )
            tot_tok += res.tokens
            ok = grade_opus_task(task, res.text)
            if ok:
                domain_scores[dom][0] += 1
            else:
                failed.append(task["id"])
            print(f"  [{idx:02d}/16] ({dom:9s}) {task['id']:28s} -> {'PASS' if ok else 'FAIL'} ({res.tokens} tok, {res.elapsed_s:.1f}s)", flush=True)
    finally:
        backend.close()

    dt = round(time.perf_counter() - t0, 1)
    tot_ok = sum(v[0] for v in domain_scores.values())
    out = {
        "label": label,
        "total": tot_ok,
        "n": 16,
        "overall_pct": round(100.0 * tot_ok / 16.0, 2),
        "domains": {k: {"passed": v[0], "total": v[1], "pct": round(100.0 * v[0] / v[1], 1)} for k, v in domain_scores.items()},
        "tokens": tot_tok,
        "elapsed_s": dt,
        "tok_s": round(tot_tok / max(dt, 1e-6), 1),
        "model_vram_mib": max(0, loaded_mib - idle_mib),
        "failed": failed,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[{label} Opus-16] {tot_ok}/16 ({out['overall_pct']}%) | {dt}s | failed={failed}", flush=True)
    return out


def run_opus_council_v6(
    out_json: Path,
    only_ids: list[str] | None = None,
    label: str = "Frontier v6.5 Council (Opus-Slayer Blind)",
    consensus_k: int = 1,
    think_budget: int = 14336,
) -> dict:
    """16問の超高難度 Opus-Tier スイートを 100% ブラインドの Frontier v6 Council で評価する."""
    if consensus_k > 1:
        # 思考予算 + コード 4096 + 修復時の入力が 1 スロットに収まるように確保する
        pool = SpecialistPool(
            context=8192,
            big_context=think_budget + 4096 + 6144,
            big_parallel=min(consensus_k, 3),
            big_reasoning_budget=think_budget,
            big_n_cpu_moe=23,
        )
    else:
        pool = SpecialistPool(context=8192)
    council = FrontierCouncil(
        pool,
        sandbox_timeout_s=8.0,
        enable_cross_model_escalation=True,
        consensus_k=consensus_k,
        think_tokens=(think_budget + 4096) if consensus_k > 1 else 6144,
    )

    # モデル切替を最小化する実行順: hard_spec (LLM-jp-4.2) -> hard_math + hard_algo + hard_swe (Aether-9B/35B)
    ordered = (
        [t for t in OPUS_HARD_TASKS if t["domain"] == "hard_spec"]
        + [t for t in OPUS_HARD_TASKS if t["domain"] in ("hard_math", "hard_algo", "hard_swe")]
    )
    if only_ids:
        wanted = set(only_ids)
        ordered = [t for t in ordered if t["id"] in wanted]
    total_n = len(ordered)
    domain_scores: dict[str, list[int]] = {
        "hard_algo": [0, 0],
        "hard_swe": [0, 0],
        "hard_math": [0, 0],
        "hard_spec": [0, 0],
    }
    failed: list[str] = []
    traces: list[dict] = []
    t0 = time.perf_counter()

    try:
        for idx, task in enumerate(ordered, 1):
            dom = task["domain"]
            domain_scores[dom][1] += 1
            tr = council.solve(task["prompt"])
            ok = grade_opus_task(task, tr.answer)
            if ok:
                domain_scores[dom][0] += 1
            else:
                failed.append(task["id"])
            traces.append(
                {
                    "id": task["id"],
                    "domain": dom,
                    "routed": tr.task_kind,
                    "models": tr.models_used,
                    "rounds": tr.rounds,
                    "passed": ok,
                    "elapsed_s": tr.elapsed_s,
                    "notes": tr.notes,
                    "extracted": tr.extracted,
                    "tests": tr.tests,
                    # 事後採点（分析専用）: solve() 完了後にのみ隠しテストで採点する
                    "candidates": [
                        {**c, "hidden_pass": grade_opus_task(task, f"```python\n{c['code']}\n```")} for c in tr.candidates
                    ],
                }
            )
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.with_suffix(".partial.json").write_text(
                json.dumps(traces, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            for n in tr.notes:
                print(f"      . {n}", flush=True)
            if tr.candidates:
                print("      . hidden(post-hoc)=" + str([(c["stage"], c["hidden_pass"]) for c in traces[-1]["candidates"]]), flush=True)
            print(
                f"  [{idx:02d}/{total_n:02d}] ({dom:9s}) {task['id']:28s} -> {'PASS' if ok else 'FAIL'} "
                f"[{tr.task_kind} | {'+'.join(tr.models_used)} r={tr.rounds} {tr.elapsed_s:.1f}s]",
                flush=True,
            )
    finally:
        pool.close()

    dt = round(time.perf_counter() - t0, 1)
    tot_ok = sum(v[0] for v in domain_scores.values())
    out = {
        "label": label,
        "total": tot_ok,
        "n": total_n,
        "overall_pct": round(100.0 * tot_ok / max(1, total_n), 2),
        "domains": {
            k: {"passed": v[0], "total": v[1], "pct": round(100.0 * v[0] / v[1], 1) if v[1] else 0.0}
            for k, v in domain_scores.items()
            if v[1] > 0
        },
        "elapsed_s": dt,
        "failed": failed,
        "traces": traces,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[{label}] {tot_ok}/{total_n} ({out['overall_pct']}%) | {dt}s | failed={failed}", flush=True)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Opus-Tier 16-Task Hard Benchmark & Frontier v6 Council")
    parser.add_argument("--mode", choices=["5dom-v6", "opus-single", "opus-v6"], required=True)
    parser.add_argument("--model-gguf", default=None)
    parser.add_argument("--lora-gguf", default=None)
    parser.add_argument("--label", default="Model")
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--only-ids", default="", help="Comma-separated task IDs to run (opus-v6 mode)")
    parser.add_argument("--consensus-k", type=int, default=1, help="v6.6: 独立候補数 (>1 で合意選抜)")
    parser.add_argument("--think-budget", type=int, default=14336)
    args = parser.parse_args()

    if args.mode == "5dom-v6":
        run_5dom_council_v6(Path(args.out_json))
    elif args.mode == "opus-single":
        run_opus_single(
            label=args.label,
            model_gguf=Path(args.model_gguf),
            lora_gguf=Path(args.lora_gguf) if args.lora_gguf else None,
            enable_thinking=args.thinking,
            max_tokens=args.max_tokens,
            out_json=Path(args.out_json),
        )
    else:
        only = [s.strip() for s in args.only_ids.split(",") if s.strip()] if args.only_ids else None
        extra = {"label": args.label} if args.label != "Model" else {}
        run_opus_council_v6(
            Path(args.out_json), only_ids=only, consensus_k=args.consensus_k, think_budget=args.think_budget, **extra
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
