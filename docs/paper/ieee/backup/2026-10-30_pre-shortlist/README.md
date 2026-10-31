# Backup of the IWBDR-6 paper, 2026-10-30, before the Task 012 shortlist edits

Made at the author's request ("please backup existing paper before changes").

- `current/`: the paper as it stood at about 08:00 EDT on 30 Oct, before any Task 012 shortlist
  edit. It includes the author's uncommitted abstract, the introduction's four subsections,
  Fig. 1's short caption, the §III-A margin sentence and the new title. Also the built PDF
  (10 pages) and a copy of the shared `../midterm/generated/results.tex` before job C4's cut at
  12:00 EDT. Figures are unchanged from commit `7a24b3d` and are not copied.
- `session_start/`: the three files changed in the 29–30 Oct session as they were when it began:
  the main file (commit `7a24b3d` plus the author's then-uncommitted abstract edits, old title)
  and `sections/01_introduction.tex` and `sections/03_method.tex` (as in `7a24b3d`). Every other
  source file was unchanged at that point and matches `current/`.

To restore either state, copy its files over `docs/paper/ieee/` (and `results.tex` over
`docs/paper/midterm/generated/results.tex` if the pre-C4 numbers are wanted) and run `make pdf`.
- `after_shortlist/`: the paper after shortlist items 1–7 and the shortened AI statement, before
  the abstract's takeaway sentence was added (about 11:00 EDT, 30 Oct), with its 10-page PDF.
