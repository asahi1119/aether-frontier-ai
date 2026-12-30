"""青空文庫のパブリックドメイン作品をダウンロードして学習用テキストに整形するスクリプト.

結合ファイル（data/downloaded/aozora.txt）と同時に、
作家別ファイル（data/downloaded/aozora_by_author/*.txt）も保存するため、
Doc-to-LoRA の作家別重み生成や Theta の作家ブレンド（「夏目漱石 × 宮沢賢治」等）にそのまま使えます。

使い方:
    uv run python scripts/download_aozora.py
"""

from __future__ import annotations

import argparse
import io
import re
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

# パブリックドメイン（著作権消滅済み）の青空文庫テキスト ZIP URL
# (作家名, 作品名, URL)
AOZORA_WORKS: list[tuple[str, str, str]] = [
    ("夏目漱石", "吾輩は猫である", "https://www.aozora.gr.jp/cards/000148/files/789_ruby_5639.zip"),
    ("夏目漱石", "坊っちゃん", "https://www.aozora.gr.jp/cards/000148/files/752_ruby_2438.zip"),
    ("夏目漱石", "こころ", "https://www.aozora.gr.jp/cards/000148/files/773_ruby_5968.zip"),
    ("夏目漱石", "三四郎", "https://www.aozora.gr.jp/cards/000148/files/794_ruby_4237.zip"),
    ("芥川龍之介", "羅生門", "https://www.aozora.gr.jp/cards/000879/files/127_ruby_150.zip"),
    ("芥川龍之介", "蜘蛛の糸", "https://www.aozora.gr.jp/cards/000879/files/92_ruby_164.zip"),
    ("芥川龍之介", "鼻", "https://www.aozora.gr.jp/cards/000879/files/42_ruby_154.zip"),
    ("芥川龍之介", "杜子春", "https://www.aozora.gr.jp/cards/000879/files/43015_ruby_17397.zip"),
    ("芥川龍之介", "地獄変", "https://www.aozora.gr.jp/cards/000879/files/60_ruby_187.zip"),
    ("宮沢賢治", "銀河鉄道の夜", "https://www.aozora.gr.jp/cards/000081/files/456_ruby_145.zip"),
    ("宮沢賢治", "注文の多い料理店", "https://www.aozora.gr.jp/cards/000081/files/43754_ruby_17594.zip"),
    ("宮沢賢治", "風の又三郎", "https://www.aozora.gr.jp/cards/000081/files/462_ruby_716.zip"),
    ("宮沢賢治", "セロ弾きのゴーシュ", "https://www.aozora.gr.jp/cards/000081/files/470_ruby_3987.zip"),
    ("太宰治", "走れメロス", "https://www.aozora.gr.jp/cards/000035/files/1567_ruby_4948.zip"),
    ("太宰治", "人間失格", "https://www.aozora.gr.jp/cards/000035/files/301_ruby_5915.zip"),
    ("太宰治", "斜陽", "https://www.aozora.gr.jp/cards/000035/files/1565_ruby_8220.zip"),
    ("梶井基次郎", "檸檬", "https://www.aozora.gr.jp/cards/000074/files/424_ruby_1982.zip"),
    ("中島敦", "山月記", "https://www.aozora.gr.jp/cards/000119/files/624_ruby_5668.zip"),
    ("夢野久作", "ドグラ・マグラ", "https://www.aozora.gr.jp/cards/000096/files/2093_ruby_28087.zip"),
]


def clean_aozora_text(raw: str) -> str:
    """青空文庫形式のヘッダ・フッタ・ルビ・注記を除去して読みやすい本文にする."""
    parts = re.split(r"-{10,}", raw)
    body = parts[2] if len(parts) >= 3 else raw

    footer_idx = body.find("底本：")
    if footer_idx != -1:
        body = body[:footer_idx]

    body = re.sub(r"《[^》]*》", "", body)
    body = re.sub(r"［＃[^］]*］", "", body)
    body = body.replace("｜", "")

    body = body.replace("\r\n", "\n").replace("\r", "\n")
    body = re.sub(r"\n{3,}", "\n\n", body)
    return body.strip()


def download_all(
    out_path: Path = Path("data/downloaded/aozora.txt"),
    by_author_dir: Path = Path("data/downloaded/aozora_by_author"),
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    by_author_dir.mkdir(parents=True, exist_ok=True)

    texts: list[str] = []
    author_buckets: dict[str, list[str]] = defaultdict(list)

    for author, title, url in AOZORA_WORKS:
        print(f"ダウンロード中: {author}『{title}』 ...")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "mini-llm-corpus-downloader/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                zip_bytes = resp.read()
            with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
                txt_names = [n for n in zf.namelist() if n.lower().endswith(".txt")]
                if not txt_names:
                    print(f"  スキップ（txtなし）: {title}")
                    continue
                raw_bytes = zf.read(txt_names[0])
                raw_text = raw_bytes.decode("cp932", errors="replace")
                cleaned = clean_aozora_text(raw_text)
                if len(cleaned) < 200:
                    print(f"  スキップ（本文短すぎ）: {title}")
                    continue
                texts.append(cleaned)
                author_buckets[author].append(cleaned)
                print(f"  完了: {len(cleaned):,} 文字")
        except Exception as exc:
            print(f"  失敗 ({author}『{title}』): {exc}")

    if not texts:
        raise RuntimeError("作品を1つもダウンロードできませんでした。")

    merged = "\n\n".join(texts) + "\n"
    out_path.write_text(merged, encoding="utf-8")

    for author, works in author_buckets.items():
        author_file = by_author_dir / f"{author}.txt"
        author_file.write_text("\n\n".join(works) + "\n", encoding="utf-8")

    print(f"\n保存完了: {out_path}（合計 {len(merged):,} 文字 / {len(texts)} 作品）")
    print(f"作家別保存先: {by_author_dir}（{len(author_buckets)} 名）")


def main() -> None:
    parser = argparse.ArgumentParser(description="青空文庫パブリックドメイン作品を学習用に取得・整形します。")
    parser.add_argument("--out", type=Path, default=Path("data/downloaded/aozora.txt"))
    parser.add_argument("--by-author-dir", type=Path, default=Path("data/downloaded/aozora_by_author"))
    args = parser.parse_args()
    download_all(out_path=args.out, by_author_dir=args.by_author_dir)


if __name__ == "__main__":
    main()
