# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repository is

A graduate HPC course project (Stevens CS 801C) benchmarking exact cosine-similarity scoring of
embedding vectors three ways — CPU serial, GPU serial, GPU parallel — to answer two questions: how
much of the speedup comes from parallel decomposition rather than from GPU hardware alone, and at
what candidate count N the GPU's fixed overhead stops dominating.

**There is no source code yet.** The repo holds the specification and a Claude Code workflow
toolchain (`.claude/commands/`, `.claude/agents/`, `.claude/skills/`). An unscaffolded tree is the
expected state, not an error. Scaffolding is Phase 0 of the roadmap that
`.claude/commands/09_generate_build_order.md` produces at `ai_docs/prep/roadmap.md`.

`ai_docs/docs/tiran_project/cuda_vector_similarity_benchmark_spec_final.md` is the single source of
truth. Every command and agent file cites it by section number. When a `.claude/` document disagrees
with the spec, the spec wins — and several of them do disagree (see "Known stale content" at the
bottom). Some `.claude/` files still cite the old path `ai_docs/docs/cuda_vector_similarity_…`.

## Course requirements and taught principles

**Read `ai_docs/docs/course_slides/course_knowledge_base.md` before implementing any arm, designing
an experiment, or writing the report.** It condenses every CS 801C lecture (HPC intro, GPU
architecture + CUDA, GPU performance, OpenMP, compression) plus the course's grading requirements,
and maps each taught principle onto this benchmark. Never open the `.pptx`/`.pdf` files in that
folder; the Markdown replaces them. When a new deck is added, fold it into that file.

The course's deliverables go beyond the current spec, and the gap is **unresolved**:

- **Midterm**: CUDA on JARVIS **plus an applied data-reduction (compression) technique**. IEEE paper
  of 5 or more double-column pages; 15 + 5 min code-and-results talk.
- **Final**: extend to **multi-node GPU-aware MPI** and add a **multi-core OpenMP CPU arm**. Paper of
  8 or more pages; 30 + 5 min talk.
- Spec §20 lists multi-GPU as out of scope, and the spec has no OpenMP or compression arm. Close the
  gap via `update_spec_workflow.md`, never by ad-hoc code. Any new arm is *added*; CPU serial stays
  the trust anchor.

## The benchmark design (fixed by spec, not open for redesign)

Models the **exact re-ranking stage** after an approximate vector-index lookup. The index (HNSW /
IVF-PQ) is out of scope; the benchmark starts with a candidate set already in hand.

- 1 query vector, N candidates, **1,536 FP32 dimensions** (OpenAI `text-embedding-3-small` size).
- N is a **runtime parameter**, swept across {100, 1,000, 10,000, 100,000}. Never hard-code 100.
- **6 blocks per candidate × 256 threads, one dimension per thread** (1,536 = 6 × 256 exactly, no
  remainder). Grid is 6N first-stage blocks. Indexing: `candidateID = blockIdx.x / 6`,
  `chunkID = blockIdx.x % 6`, `dim = chunkID * 256 + threadIdx.x`.
- **Two kernels, by spec requirement.** Kernel 1: element-wise products plus an 8-level shared-memory
  tree reduction over 256 values, writing 6N partial dots and 6N partial norms to global memory.
  Kernel 2: cross-block reduction of the 6 partials per candidate, then the final cosine division.
  Two kernels exist because separate blocks cannot `__syncthreads()` with one another.
- Shared memory is 2 × 256 FP32 = 2 KiB per block.
- Query norm computed **once** and reused across all candidates (spec §11).
- Named constants only: `DIMS = 1536`, `THREADS_PER_BLOCK = 256`, `BLOCKS_PER_CANDIDATE = 6`.

A strided loop (`i = threadIdx.x + k * blockDim.x`) is **not** this project's design — it is the
pre-revision design and survives in some stale docs.

## Layout

```
src/        main.cpp            CLI parse, data gen, dispatch, validation, console + CSV (thin)
            cpu_serial.cpp      ground-truth reference, one CPU thread
            gpu_serial.cu       <<<1,1>>>, intentionally naive control — off-limits to optimization
            gpu_parallel.cu     run_gpu_parallel() + both kernels
include/    cuda_utils.h        CUDA_CHECK macro, DeviceBuffer
            timing.h            shared event/chrono harness (one copy, not per-implementation)
            data_gen.h          seeded generation + one-time query-norm precompute
            validation.h        scores_match, kRelTolerance, kAbsTolerance
            kernels.h           launch-wrapper declarations
analysis/   uv project: pyproject.toml, benchmark.mplstyle, analyze.py, plot_results.py, config.py
results/    CSV timing outputs — lab records, immutable
report/     report.md + figures/
bin/        built binaries (gitignored); default binary bin/vecsim
Makefile    nvcc; one flags definition shared by all targets
```

`main.cpp` never sees CUDA syntax — each implementation exposes a host-safe `run_*()` launcher
through `include/`. Device code (`__global__`, `<<< >>>`, `__shared__`) never appears in a `.cpp`.
Shared headers guard device-only sections with `#ifdef __CUDACC__`.

`ai_docs/` (the only part that exists today):

- `docs/tiran_project/` — the spec (plus the proposal deck). Revisions are stored **side by side,
  never overwritten** (`..._spec_v2.md`), with an applied-change log in `docs/spec_changelog.md`.
- `docs/course_slides/` — lecture decks (binary, don't read) and `course_knowledge_base.md`, the
  token-cheap summary of course principles and deliverables to read instead.
- `docs/jarvis/` — the JARVIS cluster knowledge base.
- `prep/` — output of the 01–08 pipeline: `project_charter.md`, `project_name.md`,
  `visualization_theme.md`, `presentation_visuals.md`, `cli_and_functionality.md`,
  `output_design.md`, `data_design.md`, `system_architecture.md`, `roadmap.md`, `environment.md`.
- `tasks/` — numbered task docs, `NNN_snake_case.md`, starting at `001`.
- `experiments/` — one dir per experiment, `NNN_short_name/` with a mandatory `rollback.md`,
  `baseline.csv`, optional `notes.md`.
- `diagrams/`.

## Build and run

Development is on macOS with **no local CUDA**; all builds and runs happen on **JARVIS, Stevens'
SLURM cluster** (not the Jarvis Labs cloud), over SSH. Code that only compiled locally does not
exist yet. Python work in `analysis/` is safe locally. `setup_environment.md` owns the
rsync-push / remote-`make` / rsync-pull-`results/` loop; do not duplicate it. The cluster knowledge
base is `ai_docs/docs/jarvis/README.md` (partitions, job scripts, verified module names); read it
before touching anything remote.

JARVIS essentials (verified 2026-09-29): `ssh tdagan@jarvis.stevens.edu` works with the user's SSH
key, no password or MFA prompt (VPN needed off campus). Compile on the login node; **never run the
benchmark there**, only via `sbatch`/`srun`. `nvcc` is absent until `module load cuda12.8/toolkit`
(module names are `cudaXX.Y/toolkit`, 12.0–13.0; the page's `cuda12.2` and the template's
`cuda/12.1` spellings are wrong). GPU partitions the user may use: `gpu-h100sxm` (4× H100 SXM per
node, 72 h cap; use for results) and `gpu-h100` (2× H100 NVL per node, 24 h cap). Every GPU job
needs `#SBATCH --gres=gpu:1`. Login nodes have no `nvidia-smi`; discover `-arch` inside a job.

```bash
make ARCH=sm_XY                 # the build. Never hand-compose nvcc lines for the project build —
                                # it bypasses the shared flag set that makes comparisons fair
make probe                      # bin/device_probe, prints the -arch to use
make validate                   # ./bin/vecsim --validate
make clean                      # rm -rf build bin
make NVCC=/cm/shared/apps/cuda12.8/toolkit/12.8.1/bin/nvcc   # non-interactive ssh lacks nvcc unless the module is loaded

nvcc -O3 -std=c++17 -Iinclude -c src/gpu_parallel.cu -o /dev/null   # single-file syntax check
compute-sanitizer ./bin/vecsim --validate                            # also --tool racecheck/synccheck
```

Target architecture is **discovered, not assumed**: `nvidia-smi --query-gpu=compute_cap --format=csv`
(9.0 → `sm_90`, expected for both H100 partitions), cross-checked against `bin/device_probe`. Every
GPU model, hostname, and CUDA version appearing in `.claude/` (`gpubox`, `sm_75`, `RTX 3080`,
`cuda/12.4`) is a placeholder; the real target is JARVIS as described above and in
`ai_docs/docs/jarvis/`. `ai_docs/prep/environment.md` does not exist yet and should be generated
from that knowledge base.

Flags: `-O3`, `-std=c++17`, `-arch=$(ARCH)`, `-lineinfo`, `-Xcompiler -Wall,-Wextra`. `-G` is banned
from any timed build. `--use_fast_math` is off by default; enabling it is a documented experiment,
never a silent flag change.

Python (`analysis/`, uv-managed — never `pip install`, never bare `python`/`ruff`/`mypy`):

```bash
uv sync
uv run ruff check analysis/ --fix
uv run mypy analysis/                 # strict = true
uv run python analysis/analyze.py results/<file>.csv
uv run python analysis/plot_results.py results/<file>.csv
```

## Who runs what

This boundary is repeated in every agent and command file, and it is the most consequential rule here.

**Claude may run:** `make` / `nvcc -c` compile checks, `./bin/vecsim --validate`,
`compute-sanitizer` on the validate path, one short single-run timing sanity check, `ruff`/`mypy`,
and any analysis of already-recorded CSVs (no constraint there — run it freely).

**User only (👤):** full sweeps, anything whose timings will be quoted in `results/` or the report,
`nsys profile`, `ncu`, `sbatch`, `srun`, and long jobs on shared login nodes. The reason is
machine-state consistency (thermals, contention, clock behavior) and cluster etiquette — an
AI-launched run produces numbers nobody can honestly compare. On clusters: login nodes compile,
compute nodes run; Claude writes the job script, the user submits it.

## Measurement invariants

Violating these invalidates the experiment, not just the code.

- **Identical inputs.** At each sweep point all three implementations consume byte-identical data,
  generated **once in `main.cpp`** from a single `std::mt19937` and passed down. Per-implementation
  regeneration, even with the same seed, is a review finding.
- **Identical compile flags.** Same `-O3`, same `-arch`, same C++ standard, from one flags variable.
  `cpu_serial.cpp` goes through the same `$(NVCC)` front-end as everything else. A CPU baseline built
  at `-O0` is not a measurement error, it is a fabricated conclusion.
- **Instrument matches the claim.** Kernel time and transfer time via `cudaEvent_t` pairs recorded in
  the same stream as the work, with `cudaEventSynchronize(stop)` before `cudaEventElapsedTime`.
  End-to-end via `std::chrono::steady_clock` with `cudaDeviceSynchronize()` before the stop
  timestamp. `system_clock` and `high_resolution_clock` are banned.
- **Kernel 1 and kernel 2 each get their own event pair.** Recorded separately, never merged.
- **Warmup then median.** Run the complete measured path untimed at least once before any timed
  repetition, for every implementation including CPU serial. Report the **median** of the timed reps
  plus min and stddev. Never report the mean alone. Warmup reps never reach the CSV.
- **Correctness gates interpretation.** All three must agree with the CPU reference within FP32
  tolerance before any performance number is read. Tolerance lives in `include/validation.h`:
  `kRelTolerance = 1e-5f`, `kAbsTolerance = 1e-6f`, compared as
  `|ref - got| <= kAbs + kRel * max(|ref|, |got|)`. The absolute floor exists because near-orthogonal
  scores sit near zero, where a pure relative test explodes over harmless last-bit noise. Bit-for-bit
  comparison is explicitly wrong — parallel reductions sum in a different order. Parity must hold at
  **every** sweep point tested, not just N = 100.
- **CPU serial is the trust anchor.** Once it passes, leave it alone. Never adjust the reference to
  make a GPU result pass. Its results must be consumed (checksum or output) or `-O3` will delete the
  loop entirely.
- **GPU serial is the experimental control.** `<<<1,1>>>` looping over N × 1,536. Do not optimize it
  — it isolates "changed the hardware" from "changed the algorithm." If capped at large N because it
  is impractically slow, the cap must be documented in the results and echoed in the run header.
- **Two crossovers, reported separately** (spec §15.2). *Kernel-only* (kernel 1 + kernel 2, no
  transfers) models vectors already resident on the device. *End-to-end* (H2D + kernels + D2H) models
  candidates arriving from a CPU-side index. The gap between them is the PCIe penalty and is a
  headline result.
- **Every CUDA call wrapped in `CUDA_CHECK`**, defined once in `include/cuda_utils.h`. Every launch
  gets `cudaGetLastError()` + `cudaDeviceSynchronize()`. An unchecked error in a benchmark does not
  just crash — it fabricates results. A kernel that never ran because of an invalid launch config
  produces a beautiful 0.00 ms measurement.
- **No silent fallback.** Never fall back to CPU when GPU init fails; a GPU benchmark that quietly
  ran on the CPU reports lies.
- `__syncthreads()` never inside a divergent branch; a barrier between each of the 8 halving stages;
  out-of-range threads contribute `0.0f` rather than returning early past a barrier. Shared array
  length equals the launched `blockDim.x` from one shared constant. Every `cudaMalloc` freed on every
  exit path including the 6N partials buffers. Widen index math: `(size_t)candidateID * dims`.

## Results, CSV, and figures

Flow is `bin/vecsim` → `results/*.csv` → `analysis/` → `report/figures/` → `report/report.md`. The
CSV is the single source of truth; the report and every plot derive from it, never from copy-pasted
console numbers. Results sections are scaffolded as TODO placeholders when `results/` is empty —
never fabricated numbers.

One row per **timed** repetition, never pre-aggregated. Derived quantities (transfer fraction
`(h2d + d2h) / total`, speedups, crossovers) are computed downstream, never stored as raw columns.
Treat the schema as a public interface: never rename or reorder existing columns once any results
file exists, append new ones at the end only, write known-missing values as `0.0` with a documented
meaning rather than blank, and update the writer and all `analysis/` readers in the same change.

Results files are immutable lab records. Every session writes a **new**, chronologically sortable
file (`results/2026-09-15_143210_rtx3080.csv`); blessed baselines are copied to
`results/baseline_<gpu>.csv` and are write-once. Never delete or rewrite a results file to "clean
up" — superseded files stay.

Figures go to `report/figures/` named `[section]-[number]-[slug].png` (`results-1-time-vs-n.png`,
`results-2-speedup-vs-n.png`, `results-3-transfer-fraction.png`, `validation-1-score-error.png`).
All styling comes from a single `plt.style.use(config.STYLE_PATH)` against `analysis/benchmark.mplstyle`
— per-figure `plt.rcParams` edits are banned, style gaps get fixed in the style file so every figure
inherits the fix. `plt.show()` is banned (analysis runs headless over SSH); save via
`fig.savefig(path, dpi=config.FIGURE_DPI, bbox_inches="tight")` at DPI 300. AI-generated imagery is
for report covers and section dividers only, never for data figures.

Python rules: no `Any` types, no `# type: ignore` (fix with stub packages or a scoped
`[[tool.mypy.overrides]]`), relative imports within the package, and fail fast on missing CSV columns
with a `KeyError` listing expected vs found — no legacy-format fallbacks, no guessing column names.

## Workflow

**Planning pipeline.** `.claude/commands/01_…` through `09_…` run in order, each consuming prep
documents written by earlier steps and writing its own into `ai_docs/prep/`. They are interactive
coaching prompts ("HPC Mentor") that draft and then wait for the learner, not batch generators. Do
not skip ahead — 03 needs the charter from 01, 07 needs the CLI blueprint from 05. Step 09 produces
the roadmap that gates all implementation work.

The roadmap's phase chain is fixed: 0 Setup (scaffold, Makefile, `cuda_utils.h`, hello-kernel smoke
build **on the remote GPU machine**) → 1 Data + CPU reference → 2 GPU serial → 3 GPU parallel →
4 Harness + CSV → 5 Analysis + plots → 6 Report. Phases are runnable capabilities, never technical
layers; "Write All Headers", "Kernel Development", and a final "Validation" phase are named
anti-patterns. Task titles use implementation verbs (Create, Implement, Build, Add, Configure), never
QA verbs (Test, Verify, Ensure, Validate).

**Tasks.** Say "create task" and the `task-creator` skill numbers the next file in `ai_docs/tasks/`
and picks the template: `task_template.md` for C++/CUDA (including the CSV writer),
`python_task_template.md` for `analysis/`. Both triage complexity (🟢 simple / 🟡 standard /
🔴 complex) and enforce an approval sequence: create the numbered doc → present **A/B/C** options
(preview / approve / modify) → implement phase by phase waiting for "proceed" → the verbatim
"🎉 Implementation Complete!" message → code review → only then request user benchmark testing.
Never present an implementation plan in chat without a task document. Mark subtasks `✓ <date>` in
real time with file paths, never batched at the end, and get the real date from the `time` tool.
`task_review.md` is the post-hoc checklist.

**Performance changes require a rollback plan.** Before *any* change to kernel logic, launch
geometry, memory layout, compile flags, or the timing harness: classify the change, snapshot baseline
timings to `ai_docs/experiments/NNN_name/baseline.csv` (a 👤 user-run full sweep — "no baseline, no
transformation"), write `rollback.md` with the front-matter status hook
(`planned → applied → rolled-back`, `baseline_commit`, `applied_commits`), verify the baseline commit
exists and the tree is clean, and only then modify code. Revert in reverse order of application, and
revert coupled values atomically (block size ↔ shared-mem size ↔ blocks per candidate;
`cudaMallocHost` ↔ `cudaFreeHost`). `git stash push`, `git restore --source=<hash> -- <file>`, and
`git revert --no-edit` are safe; `git checkout .`, `git reset --hard`, and `rm -rf results/` are
forbidden. Re-validation must state its "within noise" criterion numerically and per sweep point.
Validate after *each individual* optimization, never batch and validate at the end.

**Refactor vs optimize.** `refactor_cuda.md` is performance-neutral by definition: the binary must
produce the same scores, the same validation result, and within-noise identical timings before and
after. Move code, never change what it computes or how it is measured. If a change would alter
measured behavior it is an optimization — route it to `improve_performance.md` with the rollback
protocol. Adding a `.cu` to the Makefile with divergent flags quietly biases every comparison.

**Spec revisions** go through `update_spec_workflow.md`, not ad-hoc edits: store the new version
side by side, build a numbered change inventory (C1, C2, …) categorized 🟢 parameter-only /
🟡 additive / 🔴 breaking, work on a `spec-update/<date>` branch, one commit per change prefixed
`spec-v2 C<n>:`, with `make clean && make` + `--validate` passing after every single one. 🔴 changes
route through `task_template.md`. After merge, sync `project_charter.md` and `roadmap.md`. A
timing-relevant spec change makes every experiment baseline stale — re-baseline before continuing.

**Subagents.** `cuda-cpp-agent` (kernels, memory, error checking, build), `performance-agent`
(timing methodology, profiling, results analysis), `python-agent` (`analysis/`). Prefer them over
generic exploration in their domains.

**Commits** use Conventional Commits (`feat|fix|refactor|style|docs|chore|perf|test`), subject under
50 chars, imperative, lowercase, no trailing period, body wrapped at 72 explaining what and why. One
comprehensive commit per work session is preferred over fragmenting; `git add -p` only for genuinely
unrelated changes. There is no git remote configured.

**Out of scope** (spec §20): the index algorithms, a vector database, pgvector, the embedding model,
a full RAG app, multi-GPU. Post-v1 ideas (warp shuffle, `__constant__` query, block-size sweep, the
§19 pre-normalized variant) belong in `ai_docs/experiments/`, never inline in the roadmap.

## Known stale content in `.claude/`

`.claude/` was inherited from an unrelated Next.js/Drizzle web project (see `614f579`, the pristine
snapshot kept for diffability) and repurposed commit by commit. Commit `26ede37` revised the spec to
1,536 dims / N sweep / two kernels but did not reach every file. Verify against the spec before
trusting any of these:

- **`09_generate_build_order.md` is stale throughout.** It still describes 1,036 dims, 100 blocks
  (one per candidate), a strided loop with "5 passes", a single kernel, hard-coded N = 100,
  mean/min/max instead of median, and pre-revision spec section numbers. Its *phase structure* is
  still valid; its *numbers and kernel design* are not.
- **`dims = 1036`** also survives in `performance-agent.md` (constant, CSV examples, schema table)
  and `python-agent.md`. The correct value is 1,536.
- **Two Makefiles are specified.** `setup_environment.md` mandates a literal scaffold file with
  `ARCH ?= sm_75` and no `-std=c++17` / `-lineinfo`; `cuda-cpp-agent.md` shows a richer flag set with
  both. Use the richer flags; the scaffold's `sm_75` is self-described as a placeholder.
- **Two CSV schemas.** `05_generate_cli_and_functionality.md` has the two-kernel split
  (`impl, candidates, run, h2d_ms, kernel1_ms, kernel2_ms, d2h_ms, total_ms, checksum`);
  `performance-agent.md` calls a different one canonical but predates the two-kernel revision and has
  a single `kernel_ms` plus useful provenance columns (`timestamp, dims, runs, seed, gpu`). The
  merged superset is the sensible resolution — decide it once, then treat it as frozen.
- **Three CLI flag vocabularies** exist across `task_template.md` (`--n`, `--reps`),
  `05_generate_cli_and_functionality.md` (`--impl`, `--sweep`, `--runs`, `--warmup`), and
  `09_generate_build_order.md` (`--mode`, `--runs`). `ai_docs/prep/cli_and_functionality.md` is the
  authority once written; until then prefer the `05_…` spelling. Unknown flags must fail fast.
- **Default seed** is 42 in the CLI docs, 801 in `cuda-cpp-agent.md`. **Default reps** is 5 in the
  CLI docs, 10 in `performance-agent.md`.
- **Is `results/*.csv` tracked?** `09_generate_build_order.md` says gitignore it;
  `performance-agent.md` and `update_spec_workflow.md` require it committed so the report can cite
  it. Tracked is the better reading, but this is undecided.
- `python-agent.md` carries unadapted boilerplate: `black`, B904 exception chaining, and
  `pytest --cov` / `uv run --group lint|test` invocations referencing dependency groups its own setup
  recipe never creates. There is no test suite. The real gates are `uv run ruff check` and
  `uv run mypy`.
- Still generic and un-repurposed: `copy_to_clipboard.md`, `diff.md`, `generate_diagram.md`,
  `pr_review.md`, `worktree.md`. Treat any command mentioning React, Drizzle, or Next.js as
  un-repurposed and flag it rather than following it.
