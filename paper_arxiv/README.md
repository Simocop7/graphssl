# Manuscript — arXiv / Overleaf source

The whole manuscript, including tables and appendices, is in `main.tex`; references are in
`references.bib`, with the compiled `main.bbl`. `figures/` holds the figures the manuscript uses,
nothing else. The source is generated from `paper_tmlr/` by `paper_tmlr/export_overleaf.py`, and
every number in it comes from the result files in `benchmarks/paper/`.

- **Overleaf:** upload `overleaf.zip`, set the main document to `main.tex` and the compiler to
  XeLaTeX.
- **arXiv:** upload `arxiv-source.zip` (manuscript, bibliography, style files and figures only).
- **Local:** `tectonic main.tex`, or `xelatex main; bibtex main; xelatex main; xelatex main`.

The TMLR style files are included unchanged. Compiling needs no training or result files.
