#!/bin/sh
# make_source_archive.sh <DOC> -- called by "make archive" from docs/paper/ieee (Task 013,
# Phase 6). Writes <DOC>_source.zip and <DOC>_source.tar.gz: the paper's source as one flat
# set of files that compiles on its own to the same PDF.
#
# What the archive is for (BigData 2026 camera-ready instructions, read 2026-11-20):
#   - the conference's final submission takes two files, the PDF and "the compressed file
#     with all the electronic files, most importantly the source files";
#   - IEEE PDF eXpress converts LaTeX only from "a compressed zip archive" that holds the
#     source file and the image files.
# Every file therefore sits at the top of the archive, with no folder inside it, and
# exactly one of them has a \documentclass.
#
# The paper reads its numbers and four of its figures from ../midterm/, and its sections
# and Fig. 1 from two folders, so this script gathers all of them in one place and points
# the paths at it:
#   <DOC>.tex, macros.tex, 01_...tex to 08_...tex   the text, with full-line comments
#                                                   removed (they are working notes)
#   results.tex                 every \result key, as the paper reads it
#   workflow_sample.tex         the values of the sample query in Fig. 1
#   *.pdf                       the five figures
#   refs.bib, bstctl.bib, <DOC>.bbl   the cited entries only, and the built bibliography
#
# A second copy is then compiled where it stands, with no file of the repository in reach,
# and must give the paper: the same bibliography, the same text and the same rendering of
# every page. The script stops with a message otherwise, and no archive is written.
#
# It works in a new folder under $TMPDIR and deletes nothing. The finished archives
# replace older ones of the same name.
set -eu

DOC="${1:-}"
if [ -z "$DOC" ] || [ ! -f "$DOC.tex" ] || [ ! -f "$DOC.pdf" ] || [ ! -f "$DOC.bbl" ]; then
  echo "usage: make_source_archive.sh <DOC>, in docs/paper/ieee, after the paper is built" >&2
  exit 1
fi

fail() {
  echo "archive: $1" >&2
  exit 1
}

NAME="${DOC}_source"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/ieee_source.XXXXXX")"
STAGE="$WORK/$NAME"
mkdir -p "$STAGE"

# Full-line comments out; further sed expressions may follow.
strip() {
  sed -e '/^[[:space:]]*%/d' "$@"
}

strip \
  -e 's|\\input{\.\./midterm/generated/results}|\\input{results}|' \
  -e 's|\\input{figures/workflow_sample}|\\input{workflow_sample}|' \
  -e 's|\\input{sections/|\\input{|' \
  "$DOC.tex" > "$STAGE/$DOC.tex"
strip -e 's|{\.\./midterm/figures}|{.}|' -e 's|\\figdir/||g' macros.tex > "$STAGE/macros.tex"
for f in sections/*.tex; do
  strip -e 's|{figures/workflow_compact\.pdf}|{workflow_compact.pdf}|' "$f" \
    > "$STAGE/$(basename "$f")"
done
strip figures/workflow_sample.tex > "$STAGE/workflow_sample.tex"
strip ../midterm/generated/results.tex > "$STAGE/results.tex"

cp figures/workflow_compact.pdf "$STAGE/"
for n in $(grep -oh 'paperfig{[^}]*}' sections/*.tex | sed -e 's/paperfig{//' -e 's/}//' | sort -u); do
  cp "../midterm/figures/$n.pdf" "$STAGE/"
done

# The bibliography: the entries the paper cites, in the file's order, with no comments.
awk '
  NR == FNR {
    if ($0 ~ /^\\bibitem\{/) { k = $0; sub(/^\\bibitem\{/, "", k); sub(/\}.*$/, "", k); want[k] = 1 }
    next
  }
  /^@/ { k = $0; sub(/^@[A-Za-z]+\{/, "", k); sub(/,.*$/, "", k); keep = (k in want) }
  keep { print }
  keep && /^\}/ { print ""; keep = 0 }
' "$DOC.bbl" refs.bib > "$STAGE/refs.bib"
strip bstctl.bib > "$STAGE/bstctl.bib"

cat > "$STAGE/README.txt" <<EOF
Source of the camera-ready paper. The main file is
  $DOC.tex

To compile (TeX Live with the IEEEtran conference class):
  pdflatex, bibtex, pdflatex, pdflatex on the main file
  or: latexmk -pdf on the main file
The built bibliography (the .bbl file) is included, so bibtex may be skipped.

Files, all in one folder:
  the main file           title, authors, abstract
  macros.tex              packages and macros
  01_introduction.tex to 08_acknowledgment.tex
                          the text, one file per section
  results.tex             every measured number, as \\defresult{key}{value};
                          the text reads each one with \\result{key}
  workflow_sample.tex     the values of the sample query in Fig. 1
  workflow_compact.pdf    Fig. 1
  concept-3-window.pdf    Fig. 2
  results-7-window-rule.pdf, results-2-window-vs-bits.pdf,
  results-9-wrong-vs-time.pdf
                          Figs. 3, 4 and 5
  refs.bib, bstctl.bib    the bibliography and the IEEEtran control entry
EOF

# Checks on the copy before it is compiled.
if [ -n "$(find "$STAGE" -mindepth 1 -type d)" ]; then
  fail "the copy holds a folder"
fi
if grep -n -F '../' "$STAGE"/*.tex "$STAGE"/*.bib; then
  fail "a path leaves the folder"
fi
if grep -n -E '\\(input|includegraphics)(\[[^]]*\])?\{[^}]*/' "$STAGE"/*.tex; then
  fail "a file is read from a folder"
fi
[ "$(grep -l '\\documentclass' "$STAGE"/*.tex | wc -l | tr -d ' ')" = "1" ] \
  || fail "more than one file has a \\documentclass"
cited="$(grep -c '^\\bibitem' "$DOC.bbl")"
held="$(grep -c '^@' "$STAGE/refs.bib")"
[ "$cited" = "$held" ] || fail "refs.bib holds $held entries and the paper cites $cited"

# Compile a second copy, so that the folder that is archived holds no build product.
BUILD="$WORK/build"
cp -R "$STAGE" "$BUILD"
if ! (cd "$BUILD" && latexmk -pdf -interaction=nonstopmode -halt-on-error "$DOC.tex" > build.log 2>&1); then
  tail -30 "$BUILD/build.log" >&2
  fail "the copy does not compile (log: $BUILD/build.log)"
fi
cmp -s "$DOC.bbl" "$BUILD/$DOC.bbl" || fail "the bibliography differs"
[ "$(pdftotext "$DOC.pdf" - | cksum)" = "$(pdftotext "$BUILD/$DOC.pdf" - | cksum)" ] \
  || fail "the text differs"
[ "$(pdftoppm -r 50 -gray "$DOC.pdf" | cksum)" = "$(pdftoppm -r 50 -gray "$BUILD/$DOC.pdf" | cksum)" ] \
  || fail "the pages differ"
pages="$(pdfinfo "$BUILD/$DOC.pdf" | awk '/^Pages/ { print $2 }')"

cp "$DOC.bbl" "$STAGE/"
(cd "$STAGE" && zip -q -X "../$NAME.zip" ./*)
(cd "$STAGE" && COPYFILE_DISABLE=1 tar -czf "../$NAME.tar.gz" ./*)
mv -f "$WORK/$NAME.zip" "./$NAME.zip"
mv -f "$WORK/$NAME.tar.gz" "./$NAME.tar.gz"

files="$(unzip -l "$NAME.zip" | awk 'END { print $2 }')"
echo "archive: $NAME.zip and .tar.gz, $files files each; the copy compiled to the paper's $pages pages"
echo "archive: staged and compiled in $WORK"
