# Paper

The evaluation study of `../docs/study.md`, in the TMLR format.

| File | Role |
|---|---|
| `body.tex` | The paper itself, shared by both versions |
| `submission.tex` | Anonymous version for review (TMLR style without options) |
| `arxiv.tex` | Named version for arXiv (TMLR style with the `preprint` option) |
| `preamble.tex` | Packages, title, the `\todo` drafting marker |
| `references.bib` | BibTeX, fetched from arXiv |
| `tmlr.sty`, `tmlr.bst`, `fancyhdr.sty` | Official TMLR style files, unmodified |

Figures and tables are read from `../benchmarks/paper/figures/`, generated from the result
files. From the repository root, `python benchmarks/analyze_propagation.py` recomputes the
paired GCN gains and propagation comparisons, and `python benchmarks/tau_noise_ceiling.py`
enumerates the seed partitions for the ranking figure. The latter reads the per-seed table from
`benchmarks/analyze_factors.py`. Run `make -C paper_tmlr figures` to render the plots and tables
from the saved analyses.

```bash
make          # submission.pdf and arxiv.pdf (tectonic: brew install tectonic)
make figures  # regenerate figures and tables
make check    # fails while a \todo or a de-anonymizing link remains
```

Before submitting: the anonymous version links nothing that names the authors (GitHub, PyPI,
arXiv, the docs site); the code goes in an anonymized supplementary archive.


## Portable versions (29 November 2026)

The maintained extended manuscript is exported to `../paper_arxiv/main.tex`, with **all
prose, equations and tables inline**. The anonymous short author draft is maintained directly
in `../paper_gmllm/main.tex`; its numeric tuning table is refreshed by the exporter. Each
project has its own bibliography and only the figures it actually includes.

From the repository root:

```bash
.venv/bin/python benchmarks/audit_final_paper.py
.venv/bin/python paper_tmlr/export_overleaf.py
tectonic -k --keep-logs paper_arxiv/main.tex
tectonic -k --keep-logs paper_gmllm/main.tex
.venv/bin/python paper_tmlr/export_overleaf.py  # package the final .bbl files
```

`paper_arxiv/arxiv-source.zip` is the minimal arXiv source bundle. Both directories also
contain `overleaf.zip`, ready for **New Project → Upload Project**, with `main.tex` as the
main document and XeLaTeX as compiler. The exporter does not invoke training or probe fitting.
See `FINAL_REVIEW_2026-11-29.md` for the scientific audit and release decisions.

The [GMLLM CFP](https://magic-group-buaa.github.io/WSDM2027_workshop/pages/call.html) requires
at most **five pages including references**, ACM `sigconf`, and double-blind review. It also
prohibits generated prose and permits only light AI editing. Therefore the short PDF is an
explicitly marked author working draft, not a policy-compliant submission. Authors must
independently rewrite it or obtain an explicit exception from the organizers. No paper has
been submitted to arXiv or CMT.
