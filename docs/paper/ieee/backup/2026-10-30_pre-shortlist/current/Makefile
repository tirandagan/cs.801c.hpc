# Makefile for docs/paper/ieee, the IWBDR-6 paper (Task 010).
#
#   make pdf       build $(DOC).pdf with latexmk (pdflatex + bibtex)
#   make check     page count, page size, fonts, PENDING keys and links (Task 010 section 4)
#   make clean     remove every LaTeX build product, $(DOC).pdf included
#
# DOC is the paper's file name, a shorthand of its title: "Exact Embedding Search With
# Error-Bounded 8-Bit Codes on Graphics Processors, Measured Against a Graph Index".
#
# The numbers and data figures are shared with the midterm paper: the paper reads
# ../midterm/generated/results.tex, and the figures come from ../midterm/figures/. Both are
# written by analysis/make_results_tex.py and analysis/plot_paper.py. A figure that does not
# exist yet is drawn as a PENDING FIGURE frame, and the paper still builds.

DOC := exact_embedding_search_8bit_gpu

# TeX Live is not on the default PATH on this Mac. Override with TEXBIN=<dir>.
TEXBIN ?= $(firstword $(wildcard /usr/local/texlive/2026/bin/universal-darwin /Library/TeX/texbin))
ifneq ($(TEXBIN),)
export PATH := $(TEXBIN):$(PATH)
endif

.PHONY: pdf check clean workflow

pdf:
	latexmk -pdf $(DOC).tex

check: pdf
	@pdfinfo $(DOC).pdf | grep -E '^(Pages|Page size)'
	@printf 'PENDING keys in the log: '; grep -c 'PENDING result key' $(DOC).log || true
	@printf 'PENDING or TODO in the text: '; pdftotext $(DOC).pdf - | grep -c -E 'PENDING|TODO' || true
	@printf 'hyperref loaded: '; grep -c hyperref $(DOC).fls || true
	@pdffonts $(DOC).pdf | awk 'NR > 2 && ($$(NF-4) != "yes" || $$(NF-3) != "yes") { bad++ } END { print "fonts not embedded and subset:", bad + 0 }'

# The workflow figures: workflow_compact.pdf is Fig. 1 of the paper, workflow.pdf and .png the
# full-width version in the README. Their sample comes from analysis/workflow_sample.py; run
# that first if it changed. Rebuild the paper afterwards.
workflow:
	cd figures && latexmk -pdf -interaction=nonstopmode -halt-on-error workflow.tex workflow_compact.tex
	pdftoppm -r 300 -png -singlefile figures/workflow.pdf figures/workflow

clean:
	latexmk -C $(DOC).tex
	cd figures && latexmk -c workflow.tex workflow_compact.tex   # -c keeps the tracked PDFs
