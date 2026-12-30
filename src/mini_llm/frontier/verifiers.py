"""Frontier v6 Programmatic Constraint Verifier & Differential Fuzz Oracle.

100% ブラインド（隠しテスト一切不使用）で、プロンプト文だけから検証器を自動構築・実行する:
1. ConstraintVerifier:
   日本語/英語プロンプトに含まれる厳密出力制約（JSON・CSV・箇条書き数・段落数・
   文字数範囲・必須語・禁止文字・Markdown表・最終行タグ等）を正規表現＋Pythonで
   プログラム検証し、1文字でも違反があれば具体的な差分診断メッセージを返す。
2. DifferentialFuzzOracle:
   コーディング/SWE問題に対し、モデル自身（またはCriticモデル）に
   「愚直リファレンス実装（Brute-force Oracle）＋ランダムファズテスト＋境界ケース＋大規模N計算量計測」
   を生成させ、Pythonサンドボックスで差分検証・自己修復を回す。
"""

from __future__ import annotations

import ast
import csv
import io
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from mini_llm.frontier.backends import LLMBackend
from mini_llm.frontier.sandbox import (
    CoverageReport,
    SandboxResult,
    _clean_code_block,
    extract_python_blocks,
    measure_code_coverage,
    run_python_sandbox,
)

_THINK_STRIP_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json|csv|markdown|md|text)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def strip_think_blocks(text: str) -> str:
    """<think>...</think>（およびトークン上限で閉じられなかった未完 <think>...）を取り除いた本文を返す."""
    s = _THINK_STRIP_RE.sub("", text or "")
    s = re.sub(r"<think>.*$", "", s, flags=re.DOTALL | re.IGNORECASE)
    return s.strip()


@dataclass
class ConstraintReport:
    """プロンプトから自動抽出された出力制約の検証結果."""

    passed: bool
    checks_run: int
    violations: list[str] = field(default_factory=list)
    detected_constraints: list[str] = field(default_factory=list)

    def feedback_prompt(self) -> str:
        lines = ["あなたの出力は以下の厳密な制約に違反しています（プログラム検証で検出）:"]
        for i, v in enumerate(self.violations, 1):
            lines.append(f"{i}. {v}")
        lines.append(
            "\n上記の違反を**すべて**解消した修正版の最終出力**のみ**を出してください"
            "（余計な謝罪・前置き・解説は一切禁止）。"
        )
        return "\n".join(lines)


class ConstraintVerifier:
    """プロンプト文から一般化された厳密出力制約を自動抽出し、Pythonで機械検証する."""

    @classmethod
    def has_strict_constraints(cls, prompt: str) -> bool:
        """プロンプトに厳密な出力フォーマット/文字数/構造制約が含まれるか判定する."""
        p = prompt or ""
        signals = [
            r"(?:JSON|json)\s*(?:オブジェクト|形式).*?(?:のみ|だけ)",
            r"(?:CSV|csv)\s*形式.*?(?:のみ|だけ)",
            r"ちょうど\s*\d+\s*(?:行|段落|個|つ|文字|列)",
            r"\d+\s*文字以上\s*\d+\s*文字以内",
            r"(?:アルファベット|英字|数字|半角英字).*?(?:1\s*文字も)?含めない",
            r"禁止ワード|含めてはいけない|使用禁止",
            r"Markdown\s*表|マークダウン表",
            r"先頭を\s*[`「\"']([^`」\"']+)[`」\"']\s*にする",
        ]
        return any(re.search(pat, p, re.IGNORECASE) for pat in signals)

    @classmethod
    def verify(cls, prompt: str, response: str) -> ConstraintReport:
        """プロンプトの要求に対して response が全制約を満たすかプログラム検証する."""
        p = prompt or ""
        raw = strip_think_blocks(response)
        violations: list[str] = []
        detected: list[str] = []
        checks = 0

        # 1. JSON オブジェクトのみ制約
        if re.search(r"(?:JSON|json)\s*(?:オブジェクト|形式).*?(?:のみ|だけ)", p, re.IGNORECASE):
            checks += 1
            detected.append("json_only")
            candidate = raw
            no_fence = bool(re.search(r"コード(?:ブロック|フェンス).*?禁止|マークダウン.*?禁止", p))
            if no_fence and "```" in raw:
                violations.append("コードフェンス（```）は禁止されています。生の JSON のみを出力してください。")
            m_fence = _CODE_FENCE_RE.search(raw)
            if m_fence and not no_fence:
                candidate = m_fence.group(1).strip()
            try:
                obj = json.loads(candidate)
                if not isinstance(obj, dict):
                    violations.append(f"JSON オブジェクト（dict）が必要ですが {type(obj).__name__} になっています。")
                else:
                    # キー数制約: 「キーはちょうど N つ」
                    m_keys = re.search(r"キー(?:数)?は(?:ちょうど|必ず)?\s*(\d+)\s*(?:つ|個)", p)
                    if m_keys:
                        checks += 1
                        req_k = int(m_keys.group(1))
                        if len(obj) != req_k:
                            violations.append(
                                f"トップレベル JSON キー数が {len(obj)} 個です（要求: ちょうど {req_k} 個）。"
                            )
                    # 明示キー名チェック: `"key"` (文字列で "val" / 整数で 123 / 要素数ちょうど N)
                    for km in re.finditer(r'"([A-Za-z0-9_]+)"\s*\(([^)]+)\)', p):
                        kname, kspec = km.group(1), km.group(2)
                        checks += 1
                        if kname not in obj:
                            violations.append(f'必須キー "{kname}" が JSON に存在しません。')
                            continue
                        val = obj[kname]
                        m_str = re.search(r'文字列で\s*"([^"]+)"', kspec)
                        if m_str and val != m_str.group(1):
                            violations.append(f'キー "{kname}" の値が {val!r} です（要求: "{m_str.group(1)}"）。')
                        m_int = re.search(r"整数で\s*(-?\d+)", kspec)
                        if m_int and (not isinstance(val, int) or isinstance(val, bool) or val != int(m_int.group(1))):
                            violations.append(f'キー "{kname}" の値が {val!r} です（要求: 整数 {m_int.group(1)}）。')
                        m_arr = re.search(r"要素数(?:ちょうど)?\s*(\d+)", kspec)
                        if m_arr:
                            req_len = int(m_arr.group(1))
                            if not isinstance(val, list) or len(val) != req_len:
                                violations.append(
                                    f'キー "{kname}" は要素数ちょうど {req_len} の配列が必要です（現在: {val!r}）。'
                                )
                    # キーのアルファベット順ソート制約
                    if re.search(r"キー.*?(?:昇順|アルファベット順|ソート)", p):
                        checks += 1
                        keys_list = list(obj.keys())
                        if keys_list != sorted(keys_list):
                            violations.append(
                                f"トップレベルキーがアルファベット昇順ではありません（現在: {keys_list}、正: {sorted(keys_list)}）。"
                            )
                    # checksum == sum(items[i].score) の一般整合チェック
                    if "checksum" in obj and "items" in obj and isinstance(obj["items"], list):
                        scores = [
                            it.get("score")
                            for it in obj["items"]
                            if isinstance(it, dict) and isinstance(it.get("score"), int) and not isinstance(it.get("score"), bool)
                        ]
                        if len(scores) == len(obj["items"]) and scores:
                            checks += 1
                            exp_sum = sum(scores)
                            if obj["checksum"] != exp_sum:
                                violations.append(
                                    f'checksum の値が {obj["checksum"]} ですが、items の score 合計は {exp_sum} です。'
                                )
            except Exception as exc:
                violations.append(f"有効な JSON としてパースできません: {exc}。前置きや解説を削り JSON のみ出力してください。")

        # 2. CSV 厳密制約
        if re.search(r"(?:CSV|csv)\s*形式.*?(?:のみ|だけ)", p, re.IGNORECASE):
            checks += 1
            detected.append("csv_only")
            if "```" in raw:
                violations.append("コードブロック（```）は禁止です。生の CSV 行だけを出力してください。")
            lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
            m_hdr = re.search(r"ヘッダ(?:ー)?は必ず\s*[`\"']([^`\"']+)[`\"']", p)
            if m_hdr:
                checks += 1
                expected_hdr = m_hdr.group(1).strip()
                if not lines or lines[0] != expected_hdr:
                    violations.append(f"1行目のヘッダが {lines[0] if lines else ''!r} です（必須: `{expected_hdr}`）。")
            m_rows = re.search(r"合計(?:ちょうど)?\s*(\d+)\s*行", p)
            if m_rows:
                checks += 1
                req_rows = int(m_rows.group(1))
                if len(lines) != req_rows:
                    violations.append(f"CSV の行数が {len(lines)} 行です（要求: ちょうど {req_rows} 行）。")
            m_commas = re.search(r"各行カンマ(?:ちょうど)?\s*(\d+)\s*個", p)
            if m_commas:
                checks += 1
                req_c = int(m_commas.group(1))
                bad_rows = [i + 1 for i, ln in enumerate(lines) if ln.count(",") != req_c]
                if bad_rows:
                    violations.append(f"カンマ数が {req_c} 個ではない行があります（行番号: {bad_rows}）。")
            if re.search(r"price\s*列は正の整数", p) and len(lines) >= 2:
                checks += 1
                try:
                    reader = list(csv.reader(io.StringIO("\n".join(lines))))
                    hdr = [c.strip() for c in reader[0]]
                    p_idx = hdr.index("price") if "price" in hdr else 1
                    for r_i, row in enumerate(reader[1:], 2):
                        if len(row) <= p_idx or not row[p_idx].strip().isdigit() or int(row[p_idx].strip()) <= 0:
                            violations.append(f"{r_i}行目の price 列が正の整数ではありません（値: {row}）。")
                except Exception as exc:
                    violations.append(f"CSV パースエラー: {exc}")

        # 3. 箇条書き行数＋先頭プレフィックス制約
        m_bul = re.search(r"ちょうど\s*(\d+)\s*行(?:の箇条書き|だけ出力)", p)
        if m_bul and ("箇条書き" in p or "`- `" in p):
            checks += 1
            detected.append("exact_bullets")
            req_n = int(m_bul.group(1))
            lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
            if len(lines) != req_n:
                violations.append(f"行数が {len(lines)} 行です（要求: ちょうど {req_n} 行のみ、前置き・結び禁止）。")
            if "`- `" in p or "先頭を `- `" in p:
                checks += 1
                bad = [i + 1 for i, ln in enumerate(lines) if not ln.startswith("- ")]
                if bad:
                    violations.append(f"先頭が `- ` で始まっていない行があります（行番号: {bad}）。")

        # 4. 段落数（1段落・改行なし / ちょうど N 段落）制約
        if re.search(r"ちょうど\s*1\s*段落|改行なし", p):
            checks += 1
            detected.append("single_paragraph")
            if "\n" in raw.strip():
                violations.append("改行が含まれています。ちょうど 1 段落（改行ゼロ）で出力してください。")
        else:
            m_para = re.search(r"ちょうど\s*(\d+)\s*段落", p)
            if m_para:
                checks += 1
                detected.append("exact_paragraphs")
                req_p = int(m_para.group(1))
                paras = [seg.strip() for seg in re.split(r"\n\s*\n+", raw.strip()) if seg.strip()]
                if len(paras) != req_p:
                    violations.append(
                        f"段落数が {len(paras)} 段落です（要求: 空行で区切ったちょうど {req_p} 段落）。"
                    )
                # 各段落の文字数制約: 「各段落は A 文字以上 B 文字以内」（**太字** 許容）
                m_pchar = re.search(r"各段落(?:は|を)?\s*\*{0,2}\s*(\d+)\s*文字以上\s*(\d+)\s*文字以内", p)
                if m_pchar:
                    lo, hi = int(m_pchar.group(1)), int(m_pchar.group(2))
                    for pi, para in enumerate(paras, 1):
                        checks += 1
                        n_ch = len(para.replace("\n", ""))
                        if not (lo <= n_ch <= hi):
                            diff = f"{lo - n_ch}文字不足" if n_ch < lo else f"{n_ch - hi}文字超過"
                            violations.append(
                                f"第{pi}段落が {n_ch} 文字です（要求: {lo}〜{hi} 文字、{diff}）。"
                            )

        # 5. 全体文字数範囲制約（各段落制約と重複しない場合）
        if not re.search(r"各段落(?:は|を)?\s*\*{0,2}\s*\d+\s*文字以上", p):
            m_chars = re.search(r"(\d+)\s*文字以上\s*(\d+)\s*文字以内", p)
            if m_chars:
                checks += 1
                detected.append("char_range")
                lo, hi = int(m_chars.group(1)), int(m_chars.group(2))
                n_ch = len(raw.strip())
                if not (lo <= n_ch <= hi):
                    diff = f"{lo - n_ch}文字以上長く" if n_ch < lo else f"{n_ch - hi}文字以上短く"
                    violations.append(
                        f"現在の文字数は {n_ch} 文字です（要求: {lo}文字以上 {hi}文字以内）。{diff}調整してください。"
                    )

        # 6. アルファベット / 数字禁止制約
        if re.search(r"(?:アルファベット|英字|A-Z).*?(?:1\s*文字も)?含めない|アルファベット禁止", p, re.IGNORECASE):
            checks += 1
            detected.append("no_ascii_alpha")
            found = sorted(set(re.findall(r"[A-Za-z]", raw)))
            if found:
                violations.append(
                    f"禁止されているアルファベットが含まれています: {''.join(found[:15])}。すべて日本語に言い換えてください。"
                )
        if re.search(r"(?:半角)?数字(?:0-9|（0-9）)?.*?(?:1\s*文字も)?含めない|数字(?:を)?(?:一切)?禁止", p):
            checks += 1
            detected.append("no_digits")
            found_d = sorted(set(re.findall(r"[0-9０-９]", raw)))
            if found_d:
                violations.append(
                    f"禁止されている数字が含まれています: {''.join(found_d[:15])}。漢数字や別の表現に置換してください。"
                )

        # 7. 必須キーワード: 「必ず「A」と「B」」「必須ワード: 「A」「B」」
        kw_matches: list[str] = []
        for m_kw_line in re.finditer(r"(?:必ず|必須(?:キーワード|ワード|単語))[^\n。]*", p):
            for q in re.findall(r"「([^」]{1,24})」", m_kw_line.group(0)):
                if q not in kw_matches:
                    kw_matches.append(q)
        for kw in kw_matches:
            checks += 1
            detected.append(f"kw:{kw}")
            if kw not in raw:
                violations.append(f"必須単語「{kw}」が出力に含まれていません。")

        # 8. 禁止ワード: 「禁止ワード: 「X」「Y」」
        for m_forb in re.finditer(r"(?:禁止(?:ワード|単語|語句)|含めてはいけない)[^\n。]*", p):
            for fw in re.findall(r"「([^」]{1,24})」", m_forb.group(0)):
                checks += 1
                detected.append(f"forbid:{fw}")
                if fw in raw:
                    violations.append(f"禁止ワード「{fw}」が出力に含まれています。除去してください。")

        # 9. 最終行の必須タグ: `末尾行に EXACT_TAG` / `最終行に `...` だけ`
        m_endtag = re.search(r"(?:最終行|末尾行)に\s*[`「]([A-Z0-9_\-:]+)[`」]\s*(?:だけ|のみ)", p)
        if m_endtag:
            checks += 1
            detected.append("closing_tag")
            req_tag = m_endtag.group(1)
            non_empty = [ln.strip() for ln in raw.splitlines() if ln.strip()]
            if not non_empty or non_empty[-1] != req_tag:
                violations.append(f"最終行が `{req_tag}` 単体になっていません（現在の最終行: {non_empty[-1] if non_empty else ''!r}）。")

        # 10. Markdown 表制約
        if re.search(r"Markdown\s*表|マークダウン表", p, re.IGNORECASE):
            checks += 1
            detected.append("markdown_table")
            tbl_lines = [ln.strip() for ln in raw.splitlines() if ln.strip().startswith("|") and ln.strip().endswith("|")]
            if len(tbl_lines) < 3:
                violations.append("有効な Markdown 表（ヘッダ＋区切り行＋データ行）が見つかりません。")
            else:
                # データ行数チェック: 「データ行はちょうど N 行」
                m_drows = re.search(r"データ行(?:は|を)?(?:ちょうど)?\s*(\d+)\s*行", p)
                if m_drows:
                    checks += 1
                    req_dr = int(m_drows.group(1))
                    actual_dr = len(tbl_lines) - 2
                    if actual_dr != req_dr:
                        violations.append(f"Markdown 表のデータ行数が {actual_dr} 行です（要求: ちょうど {req_dr} 行）。")
                # 合計行＋数値降順チェック
                if "合計" in p and re.search(r"合計行", p):
                    checks += 1
                    if "合計" not in tbl_lines[-1]:
                        violations.append("表の最終行が「合計」行になっていません。")
                    elif len(tbl_lines) >= 4:
                        data_rows = [[c.strip() for c in ln.strip("|").split("|")] for ln in tbl_lines[2:-1]]
                        tot_row = [c.strip() for c in tbl_lines[-1].strip("|").split("|")]
                        ncols = len(tot_row)
                        for col_i in range(1, ncols):
                            vals = [int(r[col_i]) for r in data_rows if len(r) > col_i and r[col_i].isdigit()]
                            if len(vals) == len(data_rows) and len(vals) >= 2:
                                checks += 1
                                if tot_row[col_i].isdigit() and int(tot_row[col_i]) != sum(vals):
                                    violations.append(
                                        f"合計行の第{col_i+1}列が {tot_row[col_i]} ですが、上{len(vals)}行の合計は {sum(vals)} です。"
                                    )
                        if re.search(r"降順", p) and ncols >= 2:
                            last_col = [int(r[-1]) for r in data_rows if r[-1].isdigit()]
                            if len(last_col) == len(data_rows) and last_col != sorted(last_col, reverse=True):
                                violations.append(
                                    f"最終列が降順になっていません（現在: {last_col}、降順: {sorted(last_col, reverse=True)}）。"
                                )
                            if re.search(r"すべて異なる", p) and len(set(last_col)) != len(last_col):
                                violations.append(f"最終列の値が重複しています（現在: {last_col}）。すべて異なる正の整数にしてください。")

        return ConstraintReport(
            passed=(len(violations) == 0),
            checks_run=checks,
            violations=violations,
            detected_constraints=detected,
        )


FUZZ_SYNTH_SYSTEM_PROMPT = """あなたは熟練の Python テスト設計者（Spec-Driven TDD & Differential Fuzz Oracle）です。
対象コードの実装本体は書かず、仕様の正しさを徹底検証する **30〜55 行の Python テスト** だけを
1 つの ```python ... ``` ブロックで出力してください（解説文は一切禁止）。

必須要素:
1. 問題文の箇条書き・仕様項目（特殊規則・境界値・例外送出 `ValueError`・3値論理・閏年・優先順位等）ごとに最低 1 つ以上の厳密 `assert` を網羅する
2. 計算や探索問題では小規模入力（N<=8）に対する短い愚直リファレンス関数と 15 件のランダム差分 `assert` を入れる
3. 性能要件（大規模 N・ReDoS 防止等）がある場合は `time.perf_counter()` の計測 `assert` を 1 つ入れる
4. 最後に `print("FUZZ_ORACLE_OK")` を出力。対象関数/クラスは再定義せず直接呼ぶこと。"""


@dataclass
class FuzzVerificationResult:
    passed: bool
    fuzz_code: str
    sandbox: SandboxResult | None
    rounds: int


_API_DEF_RE = re.compile(r"(?:`|\b)(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:\(|:|\b)")
_SPEC_BULLET_RE = re.compile(r"^\s*(?:[-*•・]|\d+[.)])\s+(.+?)\s*$")
_TB_LINE_RE = re.compile(r'File "[^"]*solution\.py", line (\d+)')


def extract_api_contract(prompt: str) -> list[str]:
    """プロンプト文から必須のトップレベル関数名・クラス名を抽出する."""
    names: list[str] = []
    for m in _API_DEF_RE.finditer(prompt or ""):
        name = m.group(1)
        if name not in names and not name.startswith("_"):
            names.append(name)
    return names


def extract_spec_bullets(prompt: str, max_items: int = 16) -> list[str]:
    """問題文から仕様の箇条書き項目を抽出し、網羅テスト設計用のチェックリストを返す."""
    bullets: list[str] = []
    for ln in (prompt or "").splitlines():
        m = _SPEC_BULLET_RE.match(ln)
        if not m:
            continue
        item = m.group(1).strip()
        if len(item) >= 6 and item not in bullets:
            bullets.append(item)
            if len(bullets) >= max_items:
                break
    return bullets


def extract_failing_test_context(
    candidate_code: str,
    fuzz_code: str,
    stderr: str,
    radius: int = 3,
) -> str:
    """Traceback の行番号をサンドボックス連結コードへ逆引きし、失敗箇所の前後行を返す（100%ブラインド）."""
    if not stderr or not candidate_code.strip():
        return ""
    sol = _clean_code_block(candidate_code)
    tc = _clean_code_block(fuzz_code) if fuzz_code and fuzz_code.strip() else ""
    if tc:
        full_code = f"{sol}\n\n# --- Verification Tests ---\n{tc}\n"
        test_start_line = len(sol.splitlines()) + 3
    else:
        full_code = sol
        test_start_line = 10**9

    all_lines = full_code.splitlines()
    hit_lines = [int(m.group(1)) for m in _TB_LINE_RE.finditer(stderr)]
    if not hit_lines:
        return ""

    # テスト側フレームと実装側フレームをそれぞれ最大1箇所ずつ抽出（重複は除去）
    selected: list[tuple[str, int]] = []
    test_hits = [ln for ln in hit_lines if test_start_line <= ln <= len(all_lines)]
    impl_hits = [ln for ln in hit_lines if 1 <= ln < test_start_line]
    if test_hits:
        selected.append(("失敗した検証テスト行（独立ブラインドテスト）", test_hits[-1]))
    if impl_hits:
        selected.append(("エラー発生元の実装行", impl_hits[-1]))
    if not selected:
        clamped = min(max(hit_lines[-1], 1), len(all_lines))
        selected.append(("失敗箇所", clamped))

    sections: list[str] = []
    for title, target_ln in selected:
        lo = max(1, target_ln - radius)
        hi = min(len(all_lines), target_ln + radius)
        snippet = []
        for ln_no in range(lo, hi + 1):
            marker = ">>>" if ln_no == target_ln else "   "
            snippet.append(f"{marker} L{ln_no:03d}: {all_lines[ln_no - 1]}")
        sections.append(f"[{title}]\n```python\n" + "\n".join(snippet) + "\n```")
    return "\n\n".join(sections)


_SCORE_HARNESS_TMPL = r'''
import ast, json, traceback

_CAND_CODE = {cand_code_repr}
_FUZZ_CODE = {fuzz_code_repr}

_ns = {{}}
_passed = 0
_total = 0
_failures = []

try:
    exec(compile(_CAND_CODE, "solution.py", "exec"), _ns)
except BaseException as _e:
    print("__AETHER_SCORE__=" + json.dumps({{"passed": 0, "total": 1, "failures": [f"import/def error: {{type(_e).__name__}}: {{_e}}"]}}, ensure_ascii=False))
    raise SystemExit(0)

try:
    _tree = ast.parse(_FUZZ_CODE, filename="fuzz_tests.py")
except SyntaxError as _e:
    print("__AETHER_SCORE__=" + json.dumps({{"passed": 0, "total": 0, "failures": [f"fuzz SyntaxError: {{_e}}"]}}, ensure_ascii=False))
    raise SystemExit(0)

_fuzz_lines = _FUZZ_CODE.splitlines()

def _src_of(node):
    try:
        seg = ast.get_source_segment(_FUZZ_CODE, node)
        if seg:
            return seg.strip().splitlines()[0][:140]
    except Exception:
        pass
    ln = getattr(node, "lineno", 1)
    if 1 <= ln <= len(_fuzz_lines):
        return _fuzz_lines[ln - 1].strip()[:140]
    return "<stmt>"

def _is_check_stmt(node):
    if isinstance(node, ast.Assert):
        return True
    if isinstance(node, ast.Try):
        # try: fn(...); assert False except ValueError: pass 形式の例外テストを1チェックとして数える
        return any(isinstance(sub, ast.Assert) for sub in ast.walk(node))
    return False

_called_test_fns = set()
for _node in _tree.body:
    if isinstance(_node, ast.Expr) and isinstance(_node.value, ast.Call) and isinstance(_node.value.func, ast.Name):
        if _node.value.func.id.startswith("test_"):
            _called_test_fns.add(_node.value.func.id)

for _node in _tree.body:
    _mod = ast.Module(body=[_node], type_ignores=[])
    if _is_check_stmt(_node):
        _total += 1
        try:
            exec(compile(_mod, "fuzz_tests.py", "exec"), _ns)
            _passed += 1
        except BaseException as _e:
            _failures.append(f"L{{getattr(_node, 'lineno', '?')}}: {{_src_of(_node)}} -> {{type(_e).__name__}}: {{_e}}")
    elif (
        isinstance(_node, ast.Expr)
        and isinstance(_node.value, ast.Call)
        and isinstance(_node.value.func, ast.Name)
        and _node.value.func.id.startswith("test_")
    ):
        _total += 1
        try:
            exec(compile(_mod, "fuzz_tests.py", "exec"), _ns)
            _passed += 1
        except BaseException as _e:
            _failures.append(f"L{{getattr(_node, 'lineno', '?')}}: {{_src_of(_node)}} -> {{type(_e).__name__}}: {{_e}}")
    else:
        try:
            exec(compile(_mod, "fuzz_tests.py", "exec"), _ns)
        except BaseException as _e:
            _total += 1
            _failures.append(f"L{{getattr(_node, 'lineno', '?')}}: {{_src_of(_node)}} -> {{type(_e).__name__}}: {{_e}}")

import inspect as _insp
for _k, _fn in list(_ns.items()):
    if _k.startswith("test_") and callable(_fn) and _k not in _called_test_fns:
        try:
            _sig = _insp.signature(_fn)
            if all(p.default is not _insp.Parameter.empty for p in _sig.parameters.values()):
                _total += 1
                try:
                    _fn()
                    _passed += 1
                except BaseException as _e:
                    _failures.append(f"{{_k}}() -> {{type(_e).__name__}}: {{_e}}")
        except TypeError:
            pass

print("__AETHER_SCORE__=" + json.dumps({{"passed": _passed, "total": _total, "failures": _failures[:8]}}, ensure_ascii=False))
'''


def score_fuzz_assertions(
    candidate_code: str,
    fuzz_code: str,
    timeout_s: float = 8.0,
) -> tuple[int, int, str]:
    """独立サブプロセスでファズテストの各チェック単位を個別採点し、(passed, total, failure_summary) を返す."""
    if not candidate_code.strip() or not fuzz_code or not fuzz_code.strip():
        return 0, 0, ""
    harness = _SCORE_HARNESS_TMPL.format(
        cand_code_repr=repr(_clean_code_block(candidate_code)),
        fuzz_code_repr=repr(_clean_code_block(fuzz_code)),
    )
    with tempfile.TemporaryDirectory(prefix="frontier_score_") as tmpdir:
        script_path = Path(tmpdir) / "score_runner.py"
        script_path.write_text(harness, encoding="utf-8")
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
            for ln in reversed(proc.stdout.splitlines()):
                if ln.startswith("__AETHER_SCORE__="):
                    data = json.loads(ln[len("__AETHER_SCORE__=") :])
                    passed = int(data.get("passed", 0))
                    total = int(data.get("total", 0))
                    fails = [str(f) for f in data.get("failures", [])]
                    summary = "\n".join(f"- {f}" for f in fails[:5])
                    return passed, total, summary
        except subprocess.TimeoutExpired:
            return 0, 1, f"- Timeout after {timeout_s:.1f}s"
        except Exception:
            return 0, 0, ""
    return 0, 0, ""


def _sanitize_fuzz_syntax(code: str) -> str:
    """合成ファズコードの構文を AST 検証し、末尾や単一行の構文エラー行を安全除去して有効なテストだけを残す."""
    cand = _clean_code_block(code)
    if not cand:
        return ""
    lines = cand.splitlines()
    for _ in range(8):
        joined = "\n".join(lines).strip()
        if not joined:
            return ""
        try:
            tree = ast.parse(joined)
            if any(isinstance(n, ast.Assert) for n in ast.walk(tree)) or "def test_" in joined:
                return joined
            return ""
        except SyntaxError as exc:
            bad_ln = exc.lineno or len(lines)
            if 1 <= bad_ln <= len(lines):
                # まずは壊れた1行だけ除去して残りのアサーションが活きるか試す
                trial = lines[: bad_ln - 1] + lines[bad_ln:]
                try:
                    ast.parse("\n".join(trial))
                    lines = trial
                    continue
                except SyntaxError:
                    # 複数行に跨がる未完構文ならその行以降を切り捨てる
                    lines = lines[: bad_ln - 1]
                    continue
            lines.pop()
    return ""


def _extract_fuzz_from_text(raw_text: str) -> str:
    """モデル出力から AST 構文有効な検証テスト Python コードのみを安全抽出する（閉じフェンス途切れも救出）."""
    clean = strip_think_blocks(raw_text)
    blocks = extract_python_blocks(clean) or extract_python_blocks(raw_text)
    if blocks:
        for b in reversed(blocks):
            sanitized = _sanitize_fuzz_syntax(b)
            if sanitized:
                return sanitized
    m_open = re.search(r"```(?:python|py)?\s*\n(.*)", clean, re.DOTALL | re.IGNORECASE)
    if m_open:
        sanitized = _sanitize_fuzz_syntax(m_open.group(1))
        if sanitized:
            return sanitized
    return ""


_TEST_BUG_EXC_RE = re.compile(r"\b(SyntaxError|IndentationError|UnboundLocalError|NameError)\b")
_MISSING_NAME_RE = re.compile(r"name '([A-Za-z_][A-Za-z0-9_]*)' is not defined")


def quarantine_broken_fuzz(
    candidate_code: str,
    fuzz_code: str,
    required_apis: list[str] | None = None,
    stderr: str = "",
) -> tuple[str, str | None]:
    """テストコード自身のバグ（テスト側行で起きた SyntaxError / UnboundLocalError / 非API NameError）を外科切除する.

    candidate_code 側のバグや AssertionError は一切隔離しない（100% ブラインド・不正なし）。
    Returns:
        (sanitized_fuzz_code, quarantine_note_or_None)
    """
    if not fuzz_code or not fuzz_code.strip() or not stderr:
        return fuzz_code, None
    m_exc = _TEST_BUG_EXC_RE.search(stderr)
    if not m_exc:
        return fuzz_code, None
    exc_kind = m_exc.group(1)
    if exc_kind == "NameError":
        m_name = _MISSING_NAME_RE.search(stderr)
        if m_name and required_apis and m_name.group(1) in required_apis:
            # 必須 API 名の未定義は候補コードの契約違反なのでテストバグではない
            return fuzz_code, None

    sol = _clean_code_block(candidate_code)
    tc = _clean_code_block(fuzz_code)
    test_start_line = len(sol.splitlines()) + 3
    hit_lines = [int(m.group(1)) for m in _TB_LINE_RE.finditer(stderr)]
    if not hit_lines:
        return fuzz_code, None
    # 最深フレーム（実際の例外発生箇所）がテスト領域に無いなら実装側のバグ
    deepest = hit_lines[-1]
    if deepest < test_start_line:
        return fuzz_code, None

    rel_line = deepest - test_start_line + 1
    try:
        tree = ast.parse(tc)
    except SyntaxError:
        cleaned = _sanitize_fuzz_syntax(tc)
        return cleaned, f"quarantined_test_syntax_error (L{rel_line})"

    removed_fn: str | None = None
    kept_nodes: list[ast.stmt] = []
    removed_any = False
    for node in tree.body:
        start_ln = getattr(node, "lineno", 0)
        end_ln = getattr(node, "end_lineno", start_ln)
        if start_ln <= rel_line <= end_ln:
            removed_any = True
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                removed_fn = node.name
            continue
        kept_nodes.append(node)

    if not removed_any:
        return fuzz_code, None

    # 削除した test_* 関数の直接呼び出し行も取り除く
    if removed_fn:
        kept_nodes = [
            n
            for n in kept_nodes
            if not (
                isinstance(n, ast.Expr)
                and isinstance(n.value, ast.Call)
                and isinstance(n.value.func, ast.Name)
                and n.value.func.id == removed_fn
            )
        ]

    tc_lines = tc.splitlines()
    rebuilt_parts: list[str] = []
    for n in kept_nodes:
        s_ln = getattr(n, "lineno", 1)
        e_ln = getattr(n, "end_lineno", s_ln)
        rebuilt_parts.append("\n".join(tc_lines[s_ln - 1 : e_ln]))
    rebuilt = _sanitize_fuzz_syntax("\n".join(rebuilt_parts))
    return rebuilt, f"quarantined_test_bug:{exc_kind}@fuzz_L{rel_line}"


def verify_api_contract(code: str, prompt: str) -> list[str]:
    """AST 解析で必須の関数/クラス名がコードに定義されているか 0.1ms で検証する."""
    required = extract_api_contract(prompt)
    if not required or not code.strip():
        return []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"SyntaxError: {exc}"]
    defined = {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    missing = [n for n in required if n not in defined]
    if not missing:
        return []
    return [
        f"プロンプトで指定された必須の関数/クラス名 {missing} が定義されていません（現在定義済み: {sorted(defined)}）。"
        "指定された正確な名前でトップレベルに定義してください。"
    ]


class DifferentialFuzzOracle:
    """モデル自身（または別系統 Critic モデル）に差分ファズテストを合成させ、ブラインド検証を行う."""

    def __init__(self, timeout_s: float = 8.0) -> None:
        self.timeout_s = timeout_s

    def synthesize_fuzz_suite(
        self,
        critic_backend: LLMBackend,
        problem_prompt: str,
        candidate_code: str,
        enable_thinking: bool = False,
        seed: int = 101,
        outsider_mode: bool = False,
        max_tokens: int | None = None,
    ) -> str:
        """問題文から独立した Spec-TDD・差分ファズ・計算量テストを合成する."""
        required_apis = extract_api_contract(problem_prompt)
        spec_bullets = extract_spec_bullets(problem_prompt)
        checklist_block = ""
        if spec_bullets:
            items = "\n".join(f"  [S{i}] {b}" for i, b in enumerate(spec_bullets, 1))
            checklist_block = (
                f"\n【自動抽出された仕様チェックリスト（全項目を網羅すること）】\n{items}\n"
                "※ 各 [Sk] について正常系＋境界/例外系の `assert` を必ず含めること。"
            )

        if outsider_mode:
            api_hint = (
                f"必須 API シンボル: {', '.join(required_apis)}"
                if required_apis
                else "問題文に明記された関数/クラス名をそのまま呼び出すこと"
            )
            user_msg = (
                f"【問題文】\n{problem_prompt}\n"
                f"{checklist_block}\n\n"
                f"【異系統 Outsider Critic 検証ミッション】\n"
                f"あなたは実装コードを見ていない独立テスターです。{api_hint}\n"
                "別系統の大規模モデルが見落としやすい微妙な仕様エッジケース（境界値・3値論理・閏年・優先順位・"
                "例外送出 ValueError・大規模計算量）を厳しく突き、バグを暴く独立 Python テスト（```python ... ``` 1ブロック）を書いてください。\n"
                "テスト対象コードは直前に連結されるため、対象関数/クラスは再定義せず直接呼び出してください。"
            )
        else:
            sig_lines = [
                ln
                for ln in candidate_code.splitlines()
                if ln.lstrip().startswith(("def ", "class ", "from ", "import "))
            ][:20]
            sig_preview = "\n".join(sig_lines) if sig_lines else "(関数定義を確認してください)"
            user_msg = (
                f"【問題文】\n{problem_prompt}\n"
                f"{checklist_block}\n\n"
                f"【テスト対象の関数/クラス定義一覧】\n```python\n{sig_preview}\n```\n\n"
                "上記の仕様だけに基づき、隠れたエッジケース・バグ・計算量超過を暴く独立した検証テスト（```python ... ``` 1ブロック）を書いてください。"
                "テスト対象コードは直前に連結されるため、対象関数/クラスは再定義せず直接呼び出してください。"
            )
        res = critic_backend.generate(
            messages=[
                {"role": "system", "content": FUZZ_SYNTH_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            max_tokens=max_tokens or (2048 if (outsider_mode and enable_thinking) else 1536),
            temperature=0.0,
            seed=seed,
            enable_thinking=enable_thinking,
        )
        fuzz = _extract_fuzz_from_text(res.text)
        # Frontier v6.5: Thinking ON でトークン枯渇して空テストになった場合は No-Think で即座に1回救済する！
        if (not fuzz or ("assert" not in fuzz and "def test_" not in fuzz)) and enable_thinking:
            res2 = critic_backend.generate(
                messages=[
                    {"role": "system", "content": FUZZ_SYNTH_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                max_tokens=2048,
                temperature=0.0,
                seed=seed + 31,
                enable_thinking=False,
            )
            fuzz2 = _extract_fuzz_from_text(res2.text)
            if fuzz2:
                return fuzz2
        return fuzz

    def run_fuzz_check(self, candidate_code: str, fuzz_code: str) -> SandboxResult:
        """候補コードに対して合成ファズスイートをサンドボックス実行する."""
        if not fuzz_code.strip():
            return run_python_sandbox(candidate_code, test_code=None, timeout_s=self.timeout_s)
        return run_python_sandbox(candidate_code, test_code=fuzz_code, timeout_s=self.timeout_s)

    def run_coverage_check(self, candidate_code: str, fuzz_code: str) -> CoverageReport:
        """SWE-Fuzz 方式: 合成ファズテストを実行しつつ未到達コード行（coverage-gaps）を計測する."""
        return measure_code_coverage(candidate_code, fuzz_code, timeout_s=self.timeout_s)

    def synthesize_coverage_gap_tests(
        self,
        critic_backend: LLMBackend,
        problem_prompt: str,
        candidate_code: str,
        cov_report: CoverageReport,
        enable_thinking: bool = False,
        seed: int = 303,
    ) -> str:
        """SWE-Fuzz: 未到達行（coverage-gaps）を狙い撃ちしてバグを暴く追加テストを合成する."""
        numbered = "\n".join(f"L{i:03d}: {ln}" for i, ln in enumerate(candidate_code.splitlines(), 1))
        user_msg = (
            f"【問題仕様】\n{problem_prompt}\n\n"
            f"【現在の対象コード（行番号付き）】\n```python\n{numbered[:3500]}\n```\n\n"
            f"【SWE-Fuzz 未到達カバレッジ報告】\n{cov_report.format_gaps()}\n\n"
            "上記の**未到達行（`L...`）を通る入力・例外ケース・境界条件**を厳しく検証し、"
            "仕様違反があれば `assert` で落とす追加 Python テスト（15〜30行、```python ... ``` 1ブロックのみ）を書いてください。\n"
            "対象関数/クラスは再定義せず直接呼び出し、最後に `print('SWE_FUZZ_GAP_OK')` を出力すること。"
        )
        res = critic_backend.generate(
            messages=[
                {"role": "system", "content": FUZZ_SYNTH_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            max_tokens=1536 if enable_thinking else 1024,
            temperature=0.0,
            seed=seed,
            enable_thinking=enable_thinking,
        )
        clean = strip_think_blocks(res.text)
        blocks = extract_python_blocks(clean) or extract_python_blocks(res.text)
        return blocks[-1] if blocks else ""
