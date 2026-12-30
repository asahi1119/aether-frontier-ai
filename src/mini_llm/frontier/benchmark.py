"""Frontier 思考エンジンの本格 12 問難問ベンチマークスイート（全問参照実装で検算可能）.

カテゴリ構成（計 12 問）:
- 動的計画法・最適化 (3問): 重み付き編集距離 / 風船割り区間DP / 最短ウィンドウ部分文字列
- グラフ・データ構造 (3問): 乗り継ぎ回数制限付き最短経路 / O(1) LRUCache / 辞書順最小トポロジカルソート
- パーサ・設計 (3問): eval禁止の四則演算+括弧+単項マイナス評価器 / 正規表現マッチ / JSONパスフラット化
- 数論・探索・デバッグ (3問): 一般の中国剰余定理 / 高速 N-Queens / 重複あり回転ソート配列のバグ修正
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from mini_llm.frontier.engine import FrontierEngine
from mini_llm.frontier.sandbox import extract_python_blocks, run_python_sandbox


@dataclass
class BenchmarkProblem:
    id: str
    category: str
    prompt: str
    test: str
    reference_solution: str


HARD_BENCHMARK: list[BenchmarkProblem] = [
    # --- 1. 動的計画法・最適化 ---
    BenchmarkProblem(
        id="weighted_edit_dist",
        category="DP",
        prompt=(
            "2つの文字列 a, b に対して、挿入コスト=1、削除コスト=1、置換コスト=2（文字が同じなら0）の"
            "重み付き編集距離を返す関数 `weighted_edit_distance(a: str, b: str) -> int` を実装してください。"
        ),
        test=(
            "assert weighted_edit_distance('', '') == 0\n"
            "assert weighted_edit_distance('abc', '') == 3\n"
            "assert weighted_edit_distance('kitten', 'sitting') == 5\n"
            "assert weighted_edit_distance('intention', 'execution') == 8\n"
            "assert weighted_edit_distance('ab', 'ba') == 2\n"
        ),
        reference_solution=(
            "def weighted_edit_distance(a: str, b: str) -> int:\n"
            "    m, n = len(a), len(b)\n"
            "    dp = list(range(n + 1))\n"
            "    for i in range(1, m + 1):\n"
            "        ndp = [i] + [0] * n\n"
            "        for j in range(1, n + 1):\n"
            "            sub = dp[j - 1] + (0 if a[i - 1] == b[j - 1] else 2)\n"
            "            ndp[j] = min(dp[j] + 1, ndp[j - 1] + 1, sub)\n"
            "        dp = ndp\n"
            "    return dp[n]\n"
        ),
    ),
    BenchmarkProblem(
        id="burst_balloons",
        category="DP",
        prompt=(
            "正整数のリスト `nums` が与えられます。i 番目の風船を割ると `nums[i-1] * nums[i] * nums[i+1]` のコインを得ます"
            "（範囲外は 1 とみなす）。すべての風船を割ったときの最大獲得コイン数を返す関数 "
            "`max_coins(nums: list[int]) -> int` を実装してください。"
        ),
        test=(
            "assert max_coins([]) == 0\n"
            "assert max_coins([5]) == 5\n"
            "assert max_coins([3, 1, 5, 8]) == 167\n"
            "assert max_coins([1, 5]) == 10\n"
            "assert max_coins([7, 9, 8, 0, 7, 1, 3, 5, 5, 2, 3]) == 1654\n"
        ),
        reference_solution=(
            "def max_coins(nums: list[int]) -> int:\n"
            "    arr = [1] + [x for x in nums if x > 0] + [1]\n"
            "    n = len(arr)\n"
            "    dp = [[0] * n for _ in range(n)]\n"
            "    for length in range(2, n):\n"
            "        for left in range(0, n - length):\n"
            "            right = left + length\n"
            "            best = 0\n"
            "            lr = arr[left] * arr[right]\n"
            "            for k in range(left + 1, right):\n"
            "                val = dp[left][k] + dp[k][right] + lr * arr[k]\n"
            "                if val > best:\n"
            "                    best = val\n"
            "            dp[left][right] = best\n"
            "    return dp[0][n - 1]\n"
        ),
    ),
    BenchmarkProblem(
        id="min_window_sub",
        category="DP",
        prompt=(
            "文字列 `s` と `t` が与えられます。`t` に含まれるすべての文字（重複個数も含む）を含む "
            "`s` の最短の連続部分文字列を返す関数 `min_window(s: str, t: str) -> str` を実装してください。"
            "存在しない場合は空文字列 `''` を返します（O(|s|+|t|) で実装すること）。"
        ),
        test=(
            "assert min_window('ADOBECODEBANC', 'ABC') == 'BANC'\n"
            "assert min_window('a', 'a') == 'a'\n"
            "assert min_window('a', 'aa') == ''\n"
            "assert min_window('aaflslflsldkalskaaa', 'aaa') == 'aaa'\n"
            "assert min_window('cabwefgewcwaefgcf', 'cae') == 'cwae'\n"
        ),
        reference_solution=(
            "from collections import Counter\n"
            "def min_window(s: str, t: str) -> str:\n"
            "    if not t or not s: return ''\n"
            "    need = Counter(t)\n"
            "    missing = len(t)\n"
            "    left = best_l = 0\n"
            "    best_len = float('inf')\n"
            "    for right, ch in enumerate(s, 1):\n"
            "        if need[ch] > 0: missing -= 1\n"
            "        need[ch] -= 1\n"
            "        if missing == 0:\n"
            "            while left < right and need[s[left]] < 0:\n"
            "                need[s[left]] += 1\n"
            "                left += 1\n"
            "            if right - left < best_len:\n"
            "                best_len = right - left\n"
            "                best_l = left\n"
            "            need[s[left]] += 1\n"
            "            missing += 1\n"
            "            left += 1\n"
            "    return '' if best_len == float('inf') else s[best_l:best_l + best_len]\n"
        ),
    ),
    # --- 2. グラフ・データ構造 ---
    BenchmarkProblem(
        id="cheapest_k_stops",
        category="Graph",
        prompt=(
            "0 から n-1 の都市と有向重み付き辺リスト `flights: list[tuple[int, int, int]]` (from, to, price) が与えられます。"
            "出発地 `src` から目的地 `dst` へ **最大 k 回の中継都市（つまり最大 k+1 本の辺）** で移動する最小コストを返す関数 "
            "`find_cheapest_price(n: int, flights: list[tuple[int, int, int]], src: int, dst: int, k: int) -> int` を実装してください。"
            "到達不可能な場合は -1 を返します。"
        ),
        test=(
            "assert find_cheapest_price(4, [(0,1,100),(1,2,100),(2,0,100),(1,3,600),(2,3,200)], 0, 3, 1) == 700\n"
            "assert find_cheapest_price(4, [(0,1,100),(1,2,100),(2,0,100),(1,3,600),(2,3,200)], 0, 3, 2) == 400\n"
            "assert find_cheapest_price(3, [(0,1,100),(1,2,100),(0,2,500)], 0, 2, 0) == 500\n"
            "assert find_cheapest_price(5, [(0,1,5),(1,2,5),(0,3,2),(3,1,2),(1,4,1),(4,2,1)], 0, 2, 2) == 7\n"
            "assert find_cheapest_price(3, [(0,1,10)], 0, 2, 1) == -1\n"
        ),
        reference_solution=(
            "def find_cheapest_price(n, flights, src, dst, k):\n"
            "    INF = 10**18\n"
            "    dist = [INF] * n\n"
            "    dist[src] = 0\n"
            "    for _ in range(k + 1):\n"
            "        nd = dist[:]\n"
            "        for u, v, w in flights:\n"
            "            if dist[u] + w < nd[v]:\n"
            "                nd[v] = dist[u] + w\n"
            "        dist = nd\n"
            "    return -1 if dist[dst] == INF else dist[dst]\n"
        ),
    ),
    BenchmarkProblem(
        id="lru_cache",
        category="DataStruct",
        prompt=(
            "容量 `capacity` の `LRUCache` クラスを実装してください。\n"
            "- `get(key: int) -> int`: 存在すれば値を返して最新に更新、なければ -1。\n"
            "- `put(key: int, value: int) -> None`: 値を設定・更新し、容量超過時は最も古く使われた要素を削除（`capacity == 0` にも対応）。\n"
            "どちらの操作も O(1) 時間で動作すること。"
        ),
        test=(
            "c = LRUCache(2)\n"
            "c.put(1, 1); c.put(2, 2)\n"
            "assert c.get(1) == 1\n"
            "c.put(3, 3)\n"
            "assert c.get(2) == -1\n"
            "c.put(4, 4)\n"
            "assert c.get(1) == -1\n"
            "assert c.get(3) == 3\n"
            "assert c.get(4) == 4\n"
            "c.put(3, 30); c.put(5, 5)\n"
            "assert c.get(4) == -1 and c.get(3) == 30\n"
            "z = LRUCache(0); z.put(1, 1); assert z.get(1) == -1\n"
        ),
        reference_solution=(
            "from collections import OrderedDict\n"
            "class LRUCache:\n"
            "    def __init__(self, capacity: int):\n"
            "        self.cap = capacity\n"
            "        self.od = OrderedDict()\n"
            "    def get(self, key: int) -> int:\n"
            "        if key not in self.od: return -1\n"
            "        self.od.move_to_end(key)\n"
            "        return self.od[key]\n"
            "    def put(self, key: int, value: int) -> None:\n"
            "        if self.cap <= 0: return\n"
            "        if key in self.od: self.od.move_to_end(key)\n"
            "        self.od[key] = value\n"
            "        if len(self.od) > self.cap: self.od.popitem(last=False)\n"
        ),
    ),
    BenchmarkProblem(
        id="lex_topo_sort",
        category="Graph",
        prompt=(
            "頂点 0..n-1 と有向辺リスト `edges: list[tuple[int, int]]` (u -> v は u が v より先) が与えられます。"
            "すべての依存を満たす **辞書順最小** のトポロジカル順序を返す関数 "
            "`lex_topological_sort(n: int, edges: list[tuple[int, int]]) -> list[int]` を実装してください。"
            "重複辺があっても正しく扱い、閉路がある場合は空リスト `[]` を返します。"
        ),
        test=(
            "assert lex_topological_sort(4, [(1, 0), (2, 0), (3, 1), (3, 2)]) == [3, 1, 2, 0]\n"
            "assert lex_topological_sort(4, [(0, 2), (0, 2), (1, 2)]) == [0, 1, 2, 3]\n"
            "assert lex_topological_sort(3, [(0, 1), (1, 2), (2, 0)]) == []\n"
            "assert lex_topological_sort(5, [(4, 0), (2, 3), (3, 1)]) == [2, 3, 1, 4, 0]\n"
        ),
        reference_solution=(
            "import heapq\n"
            "def lex_topological_sort(n, edges):\n"
            "    adj = [set() for _ in range(n)]\n"
            "    indeg = [0] * n\n"
            "    for u, v in edges:\n"
            "        if v not in adj[u]:\n"
            "            adj[u].add(v)\n"
            "            indeg[v] += 1\n"
            "    h = [i for i in range(n) if indeg[i] == 0]\n"
            "    heapq.heapify(h)\n"
            "    res = []\n"
            "    while h:\n"
            "        u = heapq.heappop(h)\n"
            "        res.append(u)\n"
            "        for v in adj[u]:\n"
            "            indeg[v] -= 1\n"
            "            if indeg[v] == 0:\n"
            "                heapq.heappush(h, v)\n"
            "    return res if len(res) == n else []\n"
        ),
    ),
    # --- 3. パーサ・設計 ---
    BenchmarkProblem(
        id="expr_parser",
        category="Parser",
        prompt=(
            "`eval` や `exec` や `ast` を使わずに、整数と `+`, `-`, `*`, `/`, 括弧 `(...)`, 空白, および単項マイナス（例: `-3`, `-(2+3)`, `2*-3`）を含む"
            "数式文字列を評価する関数 `calc(expr: str) -> int` を実装してください。"
            "除算 `/` は **ゼロ方向への切り捨て**（例: `-7 / 2 == -3`）とします。"
        ),
        test=(
            "assert calc('1 + 2 * 3') == 7\n"
            "assert calc('(1 + 2) * (3 - 5)') == -6\n"
            "assert calc('-(2 + 3) * -4') == 20\n"
            "assert calc('-7 / 2 + 10 / 3') == 0\n"
            "assert calc('14 - 3 / 2 + (-8 / 3) * 2') == 9\n"
            "assert calc('---5 + +3') == -2\n"
        ),
        reference_solution=(
            "def calc(expr: str) -> int:\n"
            "    s = expr.replace(' ', '')\n"
            "    pos = 0\n"
            "    def parse_expr():\n"
            "        nonlocal pos\n"
            "        val = parse_term()\n"
            "        while pos < len(s) and s[pos] in '+-':\n"
            "            op = s[pos]; pos += 1\n"
            "            rhs = parse_term()\n"
            "            val = val + rhs if op == '+' else val - rhs\n"
            "        return val\n"
            "    def parse_term():\n"
            "        nonlocal pos\n"
            "        val = parse_factor()\n"
            "        while pos < len(s) and s[pos] in '*/':\n"
            "            op = s[pos]; pos += 1\n"
            "            rhs = parse_factor()\n"
            "            val = val * rhs if op == '*' else int(val / rhs)\n"
            "        return val\n"
            "    def parse_factor():\n"
            "        nonlocal pos\n"
            "        if s[pos] == '+': pos += 1; return parse_factor()\n"
            "        if s[pos] == '-': pos += 1; return -parse_factor()\n"
            "        if s[pos] == '(':\n"
            "            pos += 1\n"
            "            v = parse_expr()\n"
            "            pos += 1\n"
            "            return v\n"
            "        start = pos\n"
            "        while pos < len(s) and s[pos].isdigit(): pos += 1\n"
            "        return int(s[start:pos])\n"
            "    return parse_expr()\n"
        ),
    ),
    BenchmarkProblem(
        id="regex_match",
        category="Parser",
        prompt=(
            "標準ライブラリ `re` を使わずに、任意の1文字 `.` と直前文字の0回以上繰り返し `*` をサポートする"
            "完全一致正規表現マッチャー `is_match(s: str, p: str) -> bool` を DP（またはメモ化）で実装してください。"
            "長い入力でも指数爆発しないこと。"
        ),
        test=(
            "assert is_match('aa', 'a') is False\n"
            "assert is_match('aa', 'a*') is True\n"
            "assert is_match('ab', '.*') is True\n"
            "assert is_match('aab', 'c*a*b') is True\n"
            "assert is_match('mississippi', 'mis*is*p*.') is False\n"
            "assert is_match('a' * 30 + 'b', 'a*a*a*a*a*a*a*c') is False\n"
        ),
        reference_solution=(
            "from functools import lru_cache\n"
            "def is_match(s: str, p: str) -> bool:\n"
            "    @lru_cache(None)\n"
            "    def dp(i: int, j: int) -> bool:\n"
            "        if j == len(p): return i == len(s)\n"
            "        first = i < len(s) and p[j] in (s[i], '.')\n"
            "        if j + 1 < len(p) and p[j + 1] == '*':\n"
            "            return dp(i, j + 2) or (first and dp(i + 1, j))\n"
            "        return first and dp(i + 1, j + 1)\n"
            "    return dp(0, 0)\n"
        ),
    ),
    BenchmarkProblem(
        id="flatten_json",
        category="Design",
        prompt=(
            "ネストした辞書・リスト構造 `obj` をフラットな辞書 `dict[str, object]` に変換する関数 "
            "`flatten_obj(obj) -> dict` を実装してください。\n"
            "- 辞書のキーは `.` で連結（例: `'a.b'`）。\n"
            "- リスト要素は `[index]` で連結（例: `'a.b[0].c'`、ルートがリストなら `'[0]'`）。\n"
            "- 空の辞書 `{}` や空のリスト `[]` が葉にある場合はそのまま値 `{}` / `[]` として保持する。"
        ),
        test=(
            "assert flatten_obj({'a': {'b': [1, {'c': 2}]}, 'd': []}) == {'a.b[0]': 1, 'a.b[1].c': 2, 'd': []}\n"
            "assert flatten_obj({'x': {}}) == {'x': {}}\n"
            "assert flatten_obj([{'k': 10}, [20, 30]]) == {'[0].k': 10, '[1][0]': 20, '[1][1]': 30}\n"
            "assert flatten_obj({}) == {}\n"
        ),
        reference_solution=(
            "def flatten_obj(obj) -> dict:\n"
            "    out = {}\n"
            "    def rec(val, prefix):\n"
            "        if isinstance(val, dict):\n"
            "            if not val:\n"
            "                if prefix: out[prefix] = {}\n"
            "                return\n"
            "            for k, v in val.items():\n"
            "                nk = f'{prefix}.{k}' if prefix else str(k)\n"
            "                rec(v, nk)\n"
            "        elif isinstance(val, list):\n"
            "            if not val:\n"
            "                if prefix: out[prefix] = []\n"
            "                return\n"
            "            for i, v in enumerate(val):\n"
            "                rec(v, f'{prefix}[{i}]')\n"
            "        else:\n"
            "            out[prefix] = val\n"
            "    rec(obj, '')\n"
            "    return out\n"
        ),
    ),
    # --- 4. 数論・探索・デバッグ ---
    BenchmarkProblem(
        id="general_crt",
        category="Math",
        prompt=(
            "互いに素とは限らない合同式系 `x ≡ r_i (mod m_i)` のリスト `congruences: list[tuple[int, int]]` "
            "(各要素は `(r_i, m_i)`, `m_i > 0`) に対して、最小非負整数解 `(x, M)`（解全体が `x mod M`）を返す関数 "
            "`solve_crt(congruences: list[tuple[int, int]]) -> tuple[int, int] | None` を実装してください。"
            "解が存在しない場合は `None` を返します（空リストなら `(0, 1)`）。"
        ),
        test=(
            "assert solve_crt([]) == (0, 1)\n"
            "assert solve_crt([(2, 3), (3, 5), (2, 7)]) == (23, 105)\n"
            "assert solve_crt([(1, 4), (3, 6)]) == (9, 12)\n"
            "assert solve_crt([(1, 4), (2, 6)]) is None\n"
            "assert solve_crt([(5, 12), (17, 18), (2, 15)]) == (17, 180)\n"
        ),
        reference_solution=(
            "def _egcd(a, b):\n"
            "    if b == 0: return a, 1, 0\n"
            "    g, x, y = _egcd(b, a % b)\n"
            "    return g, y, x - (a // b) * y\n"
            "def solve_crt(congruences):\n"
            "    r0, m0 = 0, 1\n"
            "    for r1, m1 in congruences:\n"
            "        r1 %= m1\n"
            "        g, p, _ = _egcd(m0, m1)\n"
            "        if (r1 - r0) % g != 0:\n"
            "            return None\n"
            "        lcm = m0 // g * m1\n"
            "        step = ((r1 - r0) // g * p) % (m1 // g)\n"
            "        r0 = (r0 + m0 * step) % lcm\n"
            "        m0 = lcm\n"
            "    return (r0, m0)\n"
        ),
    ),
    BenchmarkProblem(
        id="n_queens_fast",
        category="Search",
        prompt=(
            "N×N のチェス盤に互いに攻撃し合わないように N 個のクイーンを置く配置の総数を返す関数 "
            "`total_n_queens(n: int) -> int` をビット演算などで高速に実装してください（n=12 でも 1 秒以内に完了すること）。"
        ),
        test=(
            "assert total_n_queens(1) == 1\n"
            "assert total_n_queens(4) == 2\n"
            "assert total_n_queens(8) == 92\n"
            "assert total_n_queens(10) == 724\n"
            "assert total_n_queens(12) == 14200\n"
        ),
        reference_solution=(
            "def total_n_queens(n: int) -> int:\n"
            "    full = (1 << n) - 1\n"
            "    def dfs(cols, d1, d2):\n"
            "        if cols == full: return 1\n"
            "        avail = full & ~(cols | d1 | d2)\n"
            "        cnt = 0\n"
            "        while avail:\n"
            "            bit = avail & -avail\n"
            "            avail -= bit\n"
            "            cnt += dfs(cols | bit, (d1 | bit) << 1, (d2 | bit) >> 1)\n"
            "        return cnt\n"
            "    return dfs(0, 0, 0)\n"
        ),
    ),
    BenchmarkProblem(
        id="debug_rotated_search",
        category="Debug",
        prompt=(
            "以下の関数は「重複を含む回転ソート配列 `nums` から `target` の有無を bool で返す」つもりで書かれましたが、"
            "複数のバグがあります。すべてのバグを修正した正しい関数 `search_rotated(nums: list[int], target: int) -> bool` を実装してください。\n\n"
            "```python\n"
            "def search_rotated(nums: list[int], target: int) -> bool:\n"
            "    lo, hi = 0, len(nums) - 1\n"
            "    while lo < hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if nums[mid] == target:\n"
            "            return True\n"
            "        if nums[lo] <= nums[mid]:\n"
            "            if nums[lo] <= target < nums[mid]:\n"
            "                hi = mid\n"
            "            else:\n"
            "                lo = mid + 1\n"
            "        else:\n"
            "            if nums[mid] < target <= nums[hi]:\n"
            "                lo = mid + 1\n"
            "            else:\n"
            "                hi = mid\n"
            "    return False\n"
            "```"
        ),
        test=(
            "assert search_rotated([], 1) is False\n"
            "assert search_rotated([1], 1) is True\n"
            "assert search_rotated([2, 5, 6, 0, 0, 1, 2], 0) is True\n"
            "assert search_rotated([2, 5, 6, 0, 0, 1, 2], 3) is False\n"
            "assert search_rotated([1, 0, 1, 1, 1], 0) is True\n"
            "assert search_rotated([1, 1, 1, 1, 1, 1, 1, 1, 1, 13, 1, 1, 1, 1, 1, 1], 13) is True\n"
            "assert search_rotated([3, 1], 1) is True\n"
        ),
        reference_solution=(
            "def search_rotated(nums: list[int], target: int) -> bool:\n"
            "    lo, hi = 0, len(nums) - 1\n"
            "    while lo <= hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if nums[mid] == target: return True\n"
            "        if nums[lo] == nums[mid] == nums[hi]:\n"
            "            lo += 1; hi -= 1\n"
            "        elif nums[lo] <= nums[mid]:\n"
            "            if nums[lo] <= target < nums[mid]: hi = mid - 1\n"
            "            else: lo = mid + 1\n"
            "        else:\n"
            "            if nums[mid] < target <= nums[hi]: lo = mid + 1\n"
            "            else: hi = mid - 1\n"
            "    return False\n"
        ),
    ),
]


def verify_all_reference_solutions() -> list[tuple[str, bool, str]]:
    """全問題のテスト自体にバグがないことを参照実装で事前検算する（PHOTON 研究の鉄則）."""
    results: list[tuple[str, bool, str]] = []
    for prob in HARD_BENCHMARK:
        res = run_python_sandbox(prob.reference_solution, test_code=prob.test, timeout_s=5.0)
        results.append((prob.id, res.passed, res.stderr.strip()))
    return results


@dataclass
class ProblemRunRecord:
    id: str
    category: str
    baseline_pass: bool
    baseline_s: float
    frontier_fast_pass: bool
    frontier_fast_s: float
    frontier_fast_rounds: int
    frontier_deep_pass: bool
    frontier_deep_s: float
    frontier_deep_rounds: int
    frontier_deep_thinking: bool


def run_hard_benchmark(
    engine: FrontierEngine,
    n_candidates: int = 2,
    max_rounds: int = 3,
    save_path: str | Path = "checkpoints/frontier_hard_bench.json",
) -> dict:
    """12 問の難問で Baseline vs Frontier-Fast vs Frontier-Deep (Adaptive Escalation) を厳密比較."""
    print("=" * 84)
    print(f"Frontier 本格難問ベンチマーク（全 {len(HARD_BENCHMARK)} 問: Baseline vs Fast vs Deep Adaptive）")
    print("=" * 84)

    records: list[ProblemRunRecord] = []
    t_all = time.perf_counter()

    for idx, prob in enumerate(HARD_BENCHMARK, 1):
        print(f"\n[{idx:2d}/{len(HARD_BENCHMARK)}] {prob.id} ({prob.category})")

        # 1. Baseline: 単発生成（思考なし・検証なし）
        gen = engine.backend.generate(
            messages=[{"role": "user", "content": prob.prompt}],
            max_tokens=1024,
            temperature=0.0,
            seed=42,
            enable_thinking=False,
        )
        blocks = extract_python_blocks(gen.text)
        b_pass = bool(blocks and run_python_sandbox(blocks[-1], test_code=prob.test).passed)

        # 2. Frontier-Fast: non-thinking + 実行検証＆自己修正 + Best-of-N Early Stop
        fast_res = engine.solve_best_of_n(
            question=prob.prompt,
            n_candidates=n_candidates,
            test_code=prob.test,
            max_rounds=max_rounds,
            early_stop_on_test=True,
            escalate_thinking=False,
        )
        fast_rounds = sum(c.rounds for c in fast_res.candidates)

        # 3. Frontier-Deep: 本来の Adaptive Escalation
        #    Frontier-Fast（non-thinking 検証＋自己修正）で合格していれば即採用し、
        #    Fast でどうしても解けなかった真の難問だけ <think> 深い思考モードへ昇格する
        if fast_res.verified:
            deep_pass = True
            deep_s = fast_res.elapsed_s
            deep_rounds = fast_rounds
            deep_think = False
        else:
            deep_res = engine.solve_best_of_n(
                question=prob.prompt,
                n_candidates=max(n_candidates, 2),
                test_code=prob.test,
                max_rounds=2,
                max_tokens=1536,
                early_stop_on_test=True,
                escalate_thinking=True,
            )
            deep_pass = deep_res.verified
            deep_s = fast_res.elapsed_s + deep_res.elapsed_s
            deep_rounds = fast_rounds + sum(c.rounds for c in deep_res.candidates)
            deep_think = any(c.used_thinking for c in deep_res.candidates)

        rec = ProblemRunRecord(
            id=prob.id,
            category=prob.category,
            baseline_pass=b_pass,
            baseline_s=round(gen.elapsed_s, 2),
            frontier_fast_pass=fast_res.verified,
            frontier_fast_s=round(fast_res.elapsed_s, 2),
            frontier_fast_rounds=fast_rounds,
            frontier_deep_pass=deep_pass,
            frontier_deep_s=round(deep_s, 2),
            frontier_deep_rounds=deep_rounds,
            frontier_deep_thinking=deep_think,
        )
        records.append(rec)
        print(
            f"  Baseline: {'PASS' if b_pass else 'FAIL'} ({rec.baseline_s:5.1f}s) | "
            f"Frontier-Fast: {'PASS' if rec.frontier_fast_pass else 'FAIL'} ({rec.frontier_fast_s:5.1f}s, r={fast_rounds}) | "
            f"Frontier-Deep: {'PASS' if rec.frontier_deep_pass else 'FAIL'} ({rec.frontier_deep_s:5.1f}s, r={deep_rounds}, think={deep_think})"
        )
        # 途中でも結果が失われないよう 1 問ごとに中間保存
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps({"completed": len(records), "total": len(HARD_BENCHMARK), "records": [asdict(r) for r in records]}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    total = len(records)
    summary = {
        "total": total,
        "baseline_pass": sum(r.baseline_pass for r in records),
        "frontier_fast_pass": sum(r.frontier_fast_pass for r in records),
        "frontier_deep_pass": sum(r.frontier_deep_pass for r in records),
        "baseline_avg_s": round(sum(r.baseline_s for r in records) / total, 2),
        "frontier_fast_avg_s": round(sum(r.frontier_fast_s for r in records) / total, 2),
        "frontier_deep_avg_s": round(sum(r.frontier_deep_s for r in records) / total, 2),
        "wall_time_s": round(time.perf_counter() - t_all, 1),
        "records": [asdict(r) for r in records],
    }

    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 84)
    print(
        f"[Hard Benchmark Summary] "
        f"Baseline: {summary['baseline_pass']}/{total} ({summary['baseline_avg_s']}s/問) | "
        f"Frontier-Fast: {summary['frontier_fast_pass']}/{total} ({summary['frontier_fast_avg_s']}s/問) | "
        f"Frontier-Deep: {summary['frontier_deep_pass']}/{total} ({summary['frontier_deep_avg_s']}s/問)"
    )
    print(f"詳細ログ保存先: {out}")
    print("=" * 84)
    return summary
