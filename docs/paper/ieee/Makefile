# Makefile for docs/paper/ieee, the IWBDR-6 paper (Task 010; camera-ready version, Task 013).
#
#   make pdf       build $(DOC).pdf with latexmk (pdflatex + bibtex)
#   make check     page count, page size, PDF version, fonts, PENDING keys, links and
#                  attachments: the IEEE Xplore checklist as far as it can be checked here
#   make archive   $(DOC)_source.zip and .tar.gz, the source as one flat set of files that
#                  compiles on its own to the same PDF (Task 013, Phase 6;
#                  make_source_archive.sh)
#   make upload    camera-ready-upload/, the files the conference's final submission
#                  takes: the PDF
#                  and the compressed source (the author named the folder, 2026-11-20)
#   make clean     remove every LaTeX build product, $(DOC).pdf included
#
# DOC is the paper's file name: a shorthand of the camera-ready title, "Certified Rescore Windows
# From Error-Bounded 8-Bit Quantization for Exact Embedding Search on a GPU", the version, and the
# date the camera-ready revision began. The submitted version was exact_embedding_search_8bit_gpu
# (commit 3ddff74, and draft_2026-10-30.pdf).
#
# The numbers and data figures are shared with the midterm paper: the paper reads
# ../midterm/generated/results.tex, and the figures come from ../midterm/figures/. Both are
# written by analysis/make_results_tex.py and analysis/plot_paper.py. A figure that does not
# exist yet is drawn as a PENDING FIGURE frame, and the paper still builds.

DOC := certified_rescore_windows_8bit_gpu_camera_ready-2026-11-19

# TeX Live is not on the default PATH on this Mac. Override with TEXBIN=<dir>.
TEXBIN ?= $(firstword $(wildcard /usr/local/texlive/2026/bin/universal-darwin /Library/TeX/texbin))
ifneq ($(TEXBIN),)
export PATH := $(TEXBIN):$(PATH)
endif

.PHONY: pdf check archive upload clean workflow

pdf:
	latexmk -pdf $(DOC).tex

# IEEE Xplore asks for PDF 1.4 or later, every font embedded or subset, no security
# settings, no bookmarks or links, and no attachments. The conference's camera-ready
# instructions name Acrobat 5.0 compatibility, which is PDF 1.4 (set at the top of
# $(DOC).tex), and a page of 612 x 792 points. Ten pages is the venue's limit.
check: pdf
	@pdfinfo $(DOC).pdf | grep -E '^(Pages|Page size|PDF version|Encrypted)'
	@printf 'PENDING keys in the log: '; grep -c 'PENDING result key' $(DOC).log || true
	@printf 'PENDING or TODO in the text: '; pdftotext $(DOC).pdf - | grep -c -E 'PENDING|TODO' || true
	@printf 'hyperref loaded: '; grep -c hyperref $(DOC).fls || true
	@pdffonts $(DOC).pdf | awk 'NR > 2 && ($$(NF-4) != "yes" || $$(NF-3) != "yes") { bad++ } END { print "fonts not embedded and subset:", bad + 0 }'
	@printf 'Type 3 fonts: '; pdffonts $(DOC).pdf | grep -c 'Type 3' || true
	@printf 'links: '; pdfinfo -url $(DOC).pdf | awk 'NR > 1' | wc -l | tr -d ' '
	@printf 'bookmarks or annotations: '; LC_ALL=C grep -a -c -E '/Outlines|/Annots' $(DOC).pdf || true
	@printf 'attachments: '; pdfdetach -list $(DOC).pdf | head -1

# The source archive: the text, the numbers, the figures and the bibliography as one flat
# set of files, compiled on its own and compared with the paper before the archives are
# written. The script works in a new folder under $$TMPDIR and deletes nothing.
archive: pdf
	sh make_source_archive.sh $(DOC)

# The upload package (BigData 2026 camera-ready instructions, read 2026-11-20). The
# conference's final submission takes two files: the PDF, and the compressed file with
# all the electronic files. The PDF is checked with IEEE PDF eXpress first. PDF eXpress
# takes LaTeX only as a zip; the conference's page says "tar, gzip", so both forms of the
# same files are here.
UPLOAD := camera-ready-upload

upload: check archive
	mkdir -p $(UPLOAD)
	cp -f $(DOC).pdf $(DOC)_source.zip $(DOC)_source.tar.gz $(UPLOAD)/
	@ls -l $(UPLOAD)

# The workflow figures: workflow_compact.pdf is Fig. 1 of the paper, workflow.pdf and .png the
# full-width version in the README. Their sample comes from analysis/workflow_sample.py; run
# that first if it changed. Rebuild the paper afterwards.
workflow:
	cd figures && latexmk -pdf -interaction=nonstopmode -halt-on-error workflow.tex workflow_compact.tex
	pdftoppm -r 300 -png -singlefile figures/workflow.pdf figures/workflow

clean:
	latexmk -C $(DOC).tex
	cd figures && latexmk -c workflow.tex workflow_compact.tex   # -c keeps the tracked PDFs
