# Build both versions with tectonic (brew install tectonic) or latexmk.
#   make            submission.pdf (anonymous, TMLR) and arxiv.pdf (named)
#   make figures    regenerate figures and tables from the result files
#   make check      fail if a \\todo or a de-anonymizing link is left in the sources
#   make verify     recompute the numbers of the text from the per-seed result files
LATEX ?= tectonic
PYTHON ?= python3

all: submission.pdf arxiv.pdf

%.pdf: %.tex body.tex preamble.tex references.bib $(wildcard sections/*.tex ../benchmarks/paper/figures/*.pdf ../benchmarks/paper/figures/tab_*.tex)
	$(LATEX) $<

figures:
	cd .. && python benchmarks/analyze_propagation.py && python benchmarks/paper_figures.py && python benchmarks/paper_figures_v2.py

check:
	@! grep -n '\\todo{' body.tex preamble.tex sections/*.tex || { echo "TODO markers left (above)"; exit 1; }
	@! grep -n -E '\\(prov|figslot)\{' body.tex sections/*.tex || { echo "provisional numbers or figure slots left (above)"; exit 1; }
	@! grep -n -i -E "github|pypi|arxiv\\.org|copetti|polimi|simocop|graphssl" body.tex sections/*.tex submission.tex \
		|| { echo "named links in the anonymous sources (above)"; exit 1; }
	@echo "check passed"

clean:
	rm -f *.aux *.bbl *.blg *.log *.out submission.pdf arxiv.pdf

verify:
	cd .. && $(PYTHON) benchmarks/verify_claims.py

audit:
	cd .. && $(PYTHON) benchmarks/audit_final_paper.py


.PHONY: all figures check clean verify audit
