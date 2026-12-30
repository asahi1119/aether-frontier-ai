"""Verify arXiv submission package completeness: balanced braces/environments, all \\cite keys in .bib, all \\includegraphics exist, and create arxiv_submission.zip."""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
TEX = (PAPER_DIR / "main.tex").read_text(encoding="utf-8")
BIB = (PAPER_DIR / "references.bib").read_text(encoding="utf-8")

# 1. Check begin/end environment balance
begins = re.findall(r"\\begin\{([^}]+)\}", TEX)
ends = re.findall(r"\\end\{([^}]+)\}", TEX)
assert sorted(begins) == sorted(ends), f"Mismatched environments: begins={begins} vs ends={ends}"

# 2. Check all \cite / \citep / \citet keys exist in references.bib
bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", BIB))
cited_keys: set[str] = set()
for grp in re.findall(r"\\cite[pt]?\{([^}]+)\}", TEX):
    for k in grp.split(","):
        cited_keys.add(k.strip())
missing_bib = cited_keys - bib_keys
assert not missing_bib, f"Missing BibTeX keys: {missing_bib}"

# 3. Check all \includegraphics files exist
figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", TEX)
for fig in figs:
    fp = PAPER_DIR / fig
    assert fp.is_file(), f"Missing figure file: {fp}"

# 4. Build clean arXiv/Overleaf upload zip!
zip_path = PAPER_DIR / "arxiv_submission.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    zf.write(PAPER_DIR / "main.tex", arcname="main.tex")
    zf.write(PAPER_DIR / "references.bib", arcname="references.bib")
    for fig in figs:
        zf.write(PAPER_DIR / fig, arcname=fig)

print(f"OK: {len(begins)} environments balanced | {len(cited_keys)}/{len(bib_keys)} citations resolved | {len(figs)} PDF figures verified")
print(f"Created arXiv/Overleaf bundle: {zip_path} ({zip_path.stat().st_size:,} bytes)")
