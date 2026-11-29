# Extended paper — arXiv / Overleaf source

The whole manuscript, including tables and appendices, is in `main.tex`. References are
in `references.bib`; the compiled `main.bbl` is included for reproducibility. The nine PDF
figures are the only figure assets used by the manuscript.

- **Overleaf:** upload `overleaf.zip`, set the main document to `main.tex` and compiler to
  **XeLaTeX**. All paths are local to the project.
- **arXiv:** upload `arxiv-source.zip`, select `main.tex` and **XeLaTeX**. This archive
  contains only manuscript sources, bibliography, required styles and used figures.
- **Local:** `tectonic -k --keep-logs main.tex`, or `xelatex main; bibtex main; xelatex main; xelatex main`.

The manuscript reports the completed label-budget, heterophily and joint-tuning follow-ups.
The 29 November revision adds retrospective validation-only objective selection, audited
initialization replay, a scalar-rescaling control and a common fixed-feature family. These
analyses are explicitly separate from the original decision rules; their raw records and
reproduction instructions are in `benchmarks/paper/attribution/` in the repository.
The original TMLR preprint style is included unchanged. No training is needed to compile.
The authors' names and affiliations are retained from the existing manuscript.

Experiment results and regeneration scripts:
[GraphSSL repository](https://github.com/Simocop7/graphssl).
This package has not been submitted to arXiv.

Technical preparation follows the official
[arXiv TeX guidance](https://info.arxiv.org/help/submit_tex.html) and
[supported engines](https://info.arxiv.org/help/faq/texlive.html).
