# Exact Embedding Search on GPUs

**Bytes moved, error-bounded codes and the rescoring window.** A Stevens CS 810-C (High Performance
Computing) project by Tiran Dagan and Stephane Morcos Douaihy, Fall 2026.

A retrieval system first asks an index for candidates, then scores each candidate exactly from its
full-precision vector. This project measures what that exact scoring costs on NVIDIA H100 GPUs, for
one query against N candidates of 1,536 dimensions, and how an error-bounded 8-bit code changes the
cost. The thesis under test is that, at one query, time is set by the bytes moved across each link
(PCIe, device memory) plus a fixed launch cost. The hypotheses (H1 to H8) were written down and
committed before any timed run.

**Status (2026-10-06).** The offline study on real embeddings has run and its results are in
`results/offline/`. The CUDA benchmark builds on the JARVIS cluster and passes validation on an H100,
but the three measurement jobs (C0 calibration, C1 single-GPU sweep, C2 four-GPU) have not run yet,
so the GPU results in the paper are still marked PENDING. The midterm paper is due about 2026-10-17
and the talk is on 2026-10-20.

## Start here

1. [`docs/README.md`](docs/README.md): the map of every document, which ones are current and which
   are historical records, and a suggested reading order.
2. The paper: [`docs/paper/midterm/`](docs/paper/midterm/). Build it with
   `make -C docs/paper/midterm pdf`, or open the latest snapshot `docs/paper/midterm/draft_2026-10-08.pdf`.
3. The specification: [`docs/spec/spec_v2.md`](docs/spec/spec_v2.md), amended by
   [`docs/spec/spec_v3_delta.md`](docs/spec/spec_v3_delta.md).
4. The pre-registered predictions: [`docs/spec/midterm_predictions.md`](docs/spec/midterm_predictions.md).
5. What is being built and in what order: section 0 of
   [`docs/tasks/006_create_midterm_paper_draft.md`](docs/tasks/006_create_midterm_paper_draft.md).

## What is where

| Folder | What it holds |
| --- | --- |
| `docs/` | Everything to read: course requirements, the specification and predictions, the proposal deck, the paper, literature, research records, cluster notes, task documents. See [`docs/README.md`](docs/README.md). |
| `src/`, `include/`, `Makefile` | The CUDA C++ benchmark (`bin/vecsim`): six implementations, from a one-thread FP64 reference to a four-GPU scan. |
| `jobs/` | SLURM job scripts for JARVIS: `validate`, `c0_calibrate`, `c1_sweep`, `c2_multigpu`. |
| `analysis/` | Python (uv project): the offline study, the typed readers of the result CSVs, and the pipeline that writes the paper's numbers and figures. |
| `results/` | Measured data. One CSV row per timed repetition. These files are lab records and are never edited or deleted. `results/offline/` holds the laptop study. |
| `data/` | The embedding dataset for the offline study. Not in git; re-creatable. |
| `smoke/` | A toolchain check for JARVIS, not part of the benchmark. |
| `.claude/`, `CLAUDE.md` | Instructions and tooling for the Claude Code assistant used on this project (disclosed in the paper's acknowledgment). |

Data flows one way: `bin/vecsim` writes `results/*.csv`, `analysis/` reads them and writes
`docs/paper/midterm/generated/results.tex` and `docs/paper/midterm/figures/*.pdf`, and the paper
reads those. No number is typed into the paper by hand.

## Building and running

```bash
# Benchmark: build on the JARVIS login node, run only through SLURM (sbatch), never on the login node
module load cuda12.8/toolkit
make ARCH=sm_90                   # H100
sbatch jobs/validate.sbatch       # correctness checks and compute-sanitizer

# Analysis and paper: on a laptop, no GPU needed
uv sync --project analysis
uv run --project analysis python -m analysis.make_results_tex   # paper numbers from results/
uv run --project analysis python -m analysis.plot_paper          # paper figures from results/
make -C docs/paper/midterm pdf                                   # needs TeX Live
```

Cluster details (partitions, modules, job scripts) are in [`docs/jarvis/README.md`](docs/jarvis/README.md).
The rules that keep the measurements comparable (identical inputs and compile flags, warmup and
repetition counts, validation before any timing is read) are in `CLAUDE.md` under "Measurement
invariants" and in the specification.
