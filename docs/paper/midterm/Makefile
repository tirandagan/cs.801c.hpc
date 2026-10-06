# Makefile for docs/paper/midterm (Task 006, Phase 1).
#
#   make pdf       build main.pdf with latexmk (pdflatex + bibtex)
#   make talk      build talking_track.pdf, the speaker's track for the presentation
#   make figures   regenerate the data figures (Figs. 5 to 7) from the results CSVs
#   make clean     remove every LaTeX build product, main.pdf included
#
# "make pdf" does not depend on "make figures": a figure that does not exist yet is drawn
# as a PENDING FIGURE frame, and the paper still builds.

# TeX Live is not on the default PATH on this Mac. Override with TEXBIN=<dir>.
TEXBIN ?= $(firstword $(wildcard /usr/local/texlive/2026/bin/universal-darwin /Library/TeX/texbin))
ifneq ($(TEXBIN),)
export PATH := $(TEXBIN):$(PATH)
endif

REPO := $(abspath ../../..)
PLOT := $(REPO)/analysis/plot_paper.py

.PHONY: pdf talk figures clean

pdf:
	latexmk -pdf main.tex

# The speaker's track for the presentation. It reads generated/results.tex, so its
# numbers follow the paper's.
talk:
	latexmk -pdf talking_track.tex

# The data figures are written by analysis/plot_paper.py (Task 006, Phase 4) into
# figures/ as results-<n>-<slug>.pdf. Until that script exists there is nothing to
# generate, and this target says so instead of failing.
# The concept figures (Figs. 1 to 4) are not built here: they are exported as PDF from the
# design canvas (Task 006, Phase 2) into figures/ as concept-<n>-<slug>.pdf.
figures:
	@mkdir -p figures
	@if [ -f "$(PLOT)" ]; then \
	    cd "$(REPO)" && uv run --project analysis python -m analysis.plot_paper; \
	else \
	    echo "make figures: analysis/plot_paper.py does not exist yet (Task 006, Phase 4)."; \
	    echo "              Nothing generated; Figs. 5 to 7 stay PENDING in the PDF."; \
	fi

clean:
	latexmk -C main.tex
