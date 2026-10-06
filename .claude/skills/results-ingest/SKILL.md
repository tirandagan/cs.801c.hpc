---
name: results-ingest
description: Ingest the files a JARVIS measurement job (C0, C1 or C2) left in results/. Reads the job log for the validation and placement lines, runs the typed readers on every new CSV, regenerates docs/paper/midterm/generated/results.tex and the data figures, rebuilds the paper and lists the \result keys still PENDING. Use after pull results, the job finished, or when a new results/*_h100.csv appears. Never edits a results file.
---

# Results ingest

Numbers reach the paper along one path only: `bin/vecsim` writes `results/*.csv`, `analysis/`
reads them, `docs/paper/midterm/generated/results.tex` and `docs/paper/midterm/figures/results-*.pdf` are
regenerated, and `main.tex` includes them through `\result{key}`. This skill runs that path once
for the files one job produced and reports what is now defined and what is still PENDING. It
writes nothing under `results/`.

The pipeline is defined in `docs/tasks/006_create_midterm_paper_draft.md` §9 and Phase 4; the
file kinds and the schema in `analysis/config.py`; the meaning of every column in
`docs/tasks/005_build_midterm_benchmark.md` §19 ("Column semantics the code fixed").

## What a job leaves

| File | Kind | Read for the paper |
|---|---|---|
| `results/<stamp>_c0cal_h100.csv` | C0 calibration | yes: the constants of the bytes model and the predictions file's second commit |
| `results/<stamp>_c0pilot_h100.csv` | C0 pilot sweep | **never**: a plumbing check |
| `results/<stamp>_c1cal_h100.csv`, `_c1a_`, `_c1b_` | C1 calibration; the sweep in orders A and B | yes: H1, H2, H6, the `gpu_tree` row |
| `results/<stamp>_c2cal_h100.csv`, `_c2_` | C2 calibration on every device; the shard sweep | yes: H7 |
| `results/slurm-<job>.out`, `.err` | the job log | yes: the gates below |
| `results/logs/gpu-telemetry-<job>.csv` | clocks and temperature through the run | the platform paragraph and drift checks |

One `<stamp>` per job. The readers find the newest file of each kind by name
(`analysis.load_results.newest`) and skip a file that holds a header and no row.

## Procedure

**1. Find the new files.** `git status --short results/` after a pull. Never edit, rename or
delete any of them; a wrong file stays as a record and is simply not read.

**2. Read the job log before any number.**

    grep -n 'VALIDATION\|placement=\|git=\|SWEEP=\|CALIBRATION=\|warning\|error' results/slurm-<job>.out

Gates, in order:
- `VALIDATION=PASS` must precede the timed runs. Without it no timing from this job is read.
- The `git=` line and the `git_commit` column must name a commit, not `<hash>-dirty`. A dirty
  binary's files stay as records and are never quoted; say so and stop.
- `placement=local` or `placement=SPLIT ...`. A split placement excludes that file from the H2
  verdict, because `cpu_simd_omp` did not have 16 GPU-local cores; the other hypotheses still
  read it. Note the allowed core list the log prints.
- `SWEEP=COMPLETE` and `CALIBRATION=COMPLETE` for each file. A file cut short is read for what it
  holds and reported as partial.

**3. Run the typed readers.** From the repository root, for every results file:

    uv run --project analysis python -m analysis.analyze results/<stamp>_<kind>_h100.csv

A `KeyError` names a missing or renamed column: the schema is frozen, so this is a writer bug,
never something to patch around in the reader. A `ValueError` names a bad value or a job column
that changed inside the file. A bound violation stops the read: no timing comes from a run that
failed validation. For a calibration file:

    uv run --project analysis python -m analysis.predict_times results/<stamp>_c0cal_h100.csv

After **C0** this prints the rows of the predictions file's section 8. The author pastes them in
and commits **before C1 is submitted**. A threshold is never changed after the data it judges has
been seen, and any change is logged in that file's section 9. Remind the user of this step; do not
edit the predictions file unless asked.

**4. Regenerate and rebuild.**

    uv run --project analysis python -m analysis.make_results_tex
    uv run --project analysis python -m analysis.make_results_tex --check
    uv run --project analysis python -m analysis.plot_paper
    make -C docs/paper/midterm pdf
    grep -o 'Output written on main.pdf ([0-9]* pages' docs/paper/midterm/main.log

`--check` lists every key the paper uses that nothing defines; those print as red PENDING markers
in the PDF. The page target is 6 to 7 double-column pages; 5 is the course minimum.

**5. Say what is not built yet.** As of 2026-10-05 `make_results_tex` and `plot_paper` define the
offline keys only (90 defined; 48 GPU and platform keys used by the paper but undefined), and
Figs. 5 and 7 are placeholder frames. The GPU half is Task 006, Task 5.1: keys for calibration,
H1, H2, H6, H7 and the platform, computed from `load_results` and `analyze`, with model lines
drawn only from constants in a C0 calibration file. Until that code exists, an ingest of a GPU
file ends after step 3 with the readers' output, and the next action is that task through
`.claude/commands/python_task_template.md` with the `python` agent. Never type a number from the
console into the paper to bridge the gap, and never draw a curve from anything but recorded rows.

**6. Record.** Results files are tracked. Propose one commit for the job's files, the regenerated
`results.tex` and figures, and the status lines of Task 005 §19 and Task 006 that the job changes,
in Conventional Commits form (`docs: record job <id> results`). Commit when the user agrees; push
only when asked.

## Report

One table, a row per file: file, kind, rows, `VALIDATION`, `placement`, `git_commit`, verdict
(read, or not read and why). Then the counts from `--check` (defined, used but undefined), the page
count, and which hypotheses now have data. End with the single next action.

## Never

Edit, rename or delete anything under `results/`. Read a timing from a job without
`VALIDATION=PASS`. Quote a `-dirty` build. Change a threshold after seeing data. Draw a figure from
anything but recorded rows. Fill a missing measurement from the literature. Read
`<stamp>_c0pilot_h100.csv` for the paper.
