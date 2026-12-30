# arXiv / Conference Submission Package: The Spectral–Coordinate Paradox & $\mathrm{S}^2$-Ternary

このディレクトリには、そのまま **arXiv / Overleaf** へアップロードしてコンパイルできる英語論文ソース一式と、生実験データから図表を完全再生成するスクリプトが含まれています。

## ファイル構成
- `main.tex`: 完全英語 LaTeX 論文（Abstract, Theorem/Proposition, Algorithm 1, Tables 1–3, Figures 1–3, Related Work, Limitations）
- `references.bib`: 全引用文献の BibTeX
- `generate_figures.py`: `checkpoints/Paper-SignMagnitude/*.json` から 300 DPI の PDF/PNG 図表 3 枚を完全再現生成
- `figures/fig1_spectral_coordinate_paradox.{pdf,png}`
- `figures/fig2_4b_scale_dominance.{pdf,png}`
- `figures/fig3_u_shaped_optimizer_law.{pdf,png}`

## 図表の再生成コマンド
```powershell
uv run --with matplotlib --with numpy python paper/generate_figures.py
```

## PDF ビルド方法（Overleaf またはローカル TeX Live）
1. Overleaf に `paper/` フォルダ全体（`main.tex`, `references.bib`, `figures/*.pdf`）を ZIP でアップロードして `pdfLaTeX` でコンパイル。
2. ローカル TeX Live 環境の場合:
```bash
cd paper
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```
