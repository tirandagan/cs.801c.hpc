# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repository is

A graduate HPC course project (Stevens **CS 810-C**; the repo directory's "801c" is a transposition)
that measures what exact top-K cosine scoring of embedding vectors costs on NVIDIA H100 GPUs, and
how an error-bounded 8-bit code changes that cost. The thesis under test: at one query, time is set
by the bytes moved across each link (PCIe, device memory) plus a launch constant.

**The benchmark source builds on JARVIS and validates on an H100, but no measurement job has
run** (state on 2026-10-05). `src/`, `include/`, `Makefile` and `jobs/` were written on a Mac with
no CUDA. They build with nvcc 12.8 on the login node with zero warnings, and the validate job
passed on a real H100 with clean sanitizer runs. Jobs C0, C1 and C2 are the author's and have not
been submitted. Task 005 section 19 says what is still open and how to continue. `src/` holds two files
beyond the layout below: `gpu_runtime.cu` (the checked runtime wrappers that keep CUDA headers out
of every `.cpp`) and `device_probe.cu`. The offline study
in `analysis/` is real and has run: its results are in `results/offline/` and Task 004 section 12.
The repo also holds the specification, the research record behind it, task documents and a Claude
Code workflow toolchain (`.claude/commands/`, `.claude/agents/`, `.claude/skills/`). `smoke/` is a
JARVIS toolchain check, not the benchmark.

`docs/spec/spec_v2.md` is the single source of
truth (adopted 2026-10-04), read together with spec v3 (`docs/spec/spec_v3_delta.md`, change C13,
approved 2026-10-05). v3 is a delta: it changes §1, §16, §20 and §25 only, to add one offline index
recall comparator and hypothesis H8, and it touches nothing in the GPU benchmark. Spec v1
(`docs/spec/spec_v1.md`, named `…_spec_final.md` until 2026-10-06) sits beside them unchanged as
the record of the original design, and `docs/spec/spec_changelog.md` lists what changed and why. When a
`.claude/` document disagrees with spec v2, spec v2 wins, and most of them do disagree because they
were written against v1 (see "Known stale content" at the bottom).

**Start here:** section 0 of `docs/tasks/006_create_midterm_paper_draft.md` is the task map. It
says which task files to implement and in what order, lists every deviation from the original
proposal, and indexes the research files. Midterm report is due about 2026-10-17; the talk is
2026-10-20. `README.md` (root) and `docs/README.md` are the human-facing maps of the repository,
written for a reader new to it; `docs/README.md` also holds the old→new path
table for the 2026-10-06 reorganization (`ai_docs/` became `docs/`, `report/midterm/` became
`docs/paper/midterm/`), which is how to read the old paths still inside `results/` and git history.

## Course requirements and taught principles

**Read `docs/course/course_knowledge_base.md` before implementing any arm, designing
an experiment, or writing the report.** It condenses every CS 810-C lecture (HPC intro, GPU
architecture + CUDA, GPU performance, OpenMP, compression) plus the syllabus and the course's
grading requirements, and maps each taught principle onto this benchmark. Never open the
`.pptx`/`.pdf` files in `docs/course/slides/`; the Markdown replaces them. When a new deck is added, fold it
into that file.

- **Midterm**: CUDA on JARVIS **plus an applied data-reduction (compression) technique**. IEEE paper
  of 5 or more double-column pages (references at most one column); 15 + 5 min code-and-results talk.
  Spec v2 covers it: the data-reduction arm is the SZ quantizer of §22.
- **Final**: extend to **multi-node GPU-aware MPI** and add a **multi-core OpenMP CPU arm**. Paper of
  8 or more pages; 30 + 5 min talk. Spec v2 stages it without covering it: `gpu_shard` (four GPUs on
  one node) is the shape MPI will distribute, and `cpu_simd_omp` is the OpenMP arm. Multi-node
  execution needs a further spec revision through `update_spec_workflow.md`, never ad-hoc code.
- **Syllabus rules** (deadlines, five grace days, generative-AI policy) are in the knowledge base
  §1. AI use is disclosed in the paper's Acknowledgment and the AI system is cited.

## The benchmark design (fixed by spec, not open for redesign)

Models **exact scoring after an approximate first pass**. The index (HNSW / IVF-PQ) is out of scope;
the benchmark starts with candidates already in hand.

- **One query** (Q = 1), N candidates, **1,536 dimensions**, unit norm (OpenAI
  `text-embedding-3-large` shortened to 1,536, as in the dataset used offline).
- **Two candidate formats:** `fp32` (6,144 bytes per vector) and `int8` (1,536 bytes per vector).
- N is a **runtime parameter**. Sweep: {10^2, 10^3, 10^4}, always labelled *re-rank depth*, and
  {10^5, 3×10^5, 10^6, 3×10^6}, always labelled *exact search over a shard*. Bandwidth claims apply
  to the second regime only. Never hard-code N. `TOP_K = 10`.
- **Six implementations**; the names are the `--impl` values:
  - `cpu_oracle`: one thread, FP64 accumulation. Correctness reference only.
  - `cpu_simd_omp`: `parallel for` over candidates, `simd reduction` over dimensions, 1 and 16
    threads on the GPU's NUMA node. The only speedup denominator.
  - `gpu_warp`: one warp per candidate, eight candidates per 256-thread block, strided register
    accumulation, five `__shfl_down_sync` steps, one launch. The kernel the hypotheses are tested on.
  - `two_stage`: `int8` scan, host selects a window, FP32 rescore of the window with `gpu_warp`.
  - `gpu_shard`: `gpu_warp` over equal shards on 1, 2 or 4 devices, one OpenMP thread per device.
  - `gpu_tree`: spec v1's design, kept unchanged as one ablation row and the talk's code walk.
- **Data reduction** (spec §22): per-dimension centre, bin width Δ = 2ε, 8-bit codes saturated at
  ±127, saturated elements kept exactly in a host side list, scored in the compressed domain with a
  host-prescaled query. Bound: |coarse − exact| ≤ ε‖q‖₁.
- **Hypotheses H1 to H7** and their refutation thresholds live in
  `docs/spec/midterm_predictions.md`, which is committed before any timed job runs.
  **H8** (spec v3) is there too: what a library-built index returns on the offline study's queries.
  It is context for H4, runs on the laptop only, and is committed before any index is built.
- **`gpu_tree` only:** 6 blocks per candidate × 256 threads, one dimension per thread; indexing
  `candidateID = blockIdx.x / 6`, `chunkID = blockIdx.x % 6`, `dim = chunkID * 256 + threadIdx.x`;
  kernel 1 does element-wise products plus an 8-level shared-memory tree reduction and writes 6N
  partial dots and 6N partial norms; kernel 2 combines the six partials and divides. Two kernels
  exist because separate blocks cannot `__syncthreads()` with one another. Query norm computed once.
- Named constants only: `DIMS = 1536`, `WARP = 32`, `WARPS_PER_BLOCK = 8`, `TOP_K = 10`; and for
  `gpu_tree` alone `THREADS_PER_BLOCK = 256`, `BLOCKS_PER_CANDIDATE = 6`.

A strided loop (`for (i = lane; i < DIMS; i += WARP)`) **is** the design of `gpu_warp`. It is still
wrong in `gpu_tree`, which is one dimension per thread. GPU serial (`<<<1,1>>>`) is no longer an
arm: it measured one scalar lane, not "the hardware alone", and its hypothesis could not be refuted.

## Layout

```
src/        main.cpp            CLI parse, data gen, encoding, dispatch, validation, console + CSV (thin)
            cpu_oracle.cpp      FP64 reference, one CPU thread: the trust anchor
            cpu_simd_omp.cpp    SIMD + OpenMP baseline in fp32 and int8: the only speedup denominator
            gpu_warp.cu         one warp per candidate, fp32 and int8: the measured kernel
            gpu_tree.cu         spec v1's 6×256 two-kernel design: ablation row, off-limits to optimization
            gpu_shard.cu        gpu_warp over shards on up to 4 devices
            two_stage.cpp       int8 scan → host select → FP32 rescore of a window
            calibrate.cu        launch constant, copy rates, read bandwidth
include/    cuda_utils.h        CUDA_CHECK macro, DeviceBuffer
            timing.h            shared event/chrono harness, one struct per timed repetition (one copy)
            data_gen.h          seeded generation + one-time query-norm precompute
            quantize.h          8-bit encoder, exception side list
            validation.h        lossless and error-bound predicates
            kernels.h           launch-wrapper declarations
jobs/       validate.sbatch, c0_calibrate.sbatch, c1_sweep.sbatch, c2_multigpu.sbatch
analysis/   uv project: pyproject.toml, benchmark.mplstyle, config.py, offline study, readers, paper pipeline
data/       real embeddings for the offline study (gitignored)
results/    CSV timing outputs: lab records, immutable; results/offline/ for the laptop study
docs/       everything to read: course, spec, proposal, paper, literature, research, jarvis, tasks
            (map: docs/README.md); the paper is docs/paper/midterm/ (LaTeX IEEEtran, figures/ as
            PDF, generated/results.tex)
README.md   the repository's front page, for a reader new to it
bin/        built binaries (gitignored); default binary bin/vecsim
Makefile    nvcc; one flags definition shared by all targets
smoke/      JARVIS toolchain check (Task 002); not the benchmark
```

`main.cpp` never sees CUDA syntax — each implementation exposes a host-safe `run_*()` launcher
through `include/`. Device code (`__global__`, `<<< >>>`, `__shared__`) never appears in a `.cpp`.
Shared headers guard device-only sections with `#ifdef __CUDACC__`.

`docs/` (renamed from `ai_docs/` on 2026-10-06; `docs/README.md` is its map and says which documents
are current, which are frozen records and which are stale). **When a document is added, moved or
retired, update its row in `docs/README.md` in the same change.**

- `course/` — `course_knowledge_base.md`, the token-cheap summary of course principles, the
  syllabus and deliverables, and `slides/`, the lecture decks it replaces (binary, don't read).
- `spec/` — `spec_v1.md`, `spec_v2.md` and `spec_v3_delta.md` **side by side, never overwritten**;
  `spec_changelog.md`; and `midterm_predictions.md`, the pre-registered predictions. The 01–08
  pipeline would write its outputs here too (`project_charter.md`, `cli_and_functionality.md`,
  `roadmap.md`, …); they do not exist, and for the midterm spec v2 and the task documents stand in
  for them.
- `proposal/` — `proposal_deck_v2.html`, the September proposal deck, and `proposal_deck_v2_extract/`
  (its text, speaker notes and figures, since the deck itself is a packed file that cannot be read).
  Task 007 saves deck v3 here.
- `paper/midterm/` — the midterm paper (LaTeX IEEEtran: `main.tex`, `sections/`, `figures/`,
  `generated/results.tex`), the talk script `talking_track.tex`, and `draft_2026-10-05.pdf`, a
  compiled snapshot. `paper/final/` comes later.
- `literature/` — `related_work.md` (every reference checked at source, with a read depth) and
  `verified_refs.bib`. **Cite only entries marked VERIFIED, and only for what their read depth
  supports.**
- `research/2026-10-04_midterm_debate/` — the record behind spec v2: five position papers, four
  debate rounds, the verdict, the approved plan, and a list of corrections found afterwards. A
  record, not instructions; where it disagrees with spec v2 or the dossier, they win.
- `research/2026-10-06_novelty_search/` — the prior-art search: `novelty_report.md` (and PDF), what
  is novel and why an IEEE venue might accept the paper; `README.md`, per-claim verdicts, wording
  fixes, venues and the IEEE papers still to read; six agent reports. Later than the debate record
  and wins where they disagree.
- `research/2026-10-15_index_recall_motivation/` — why the paper scans instead of indexing: the
  H8 pilot (an HNSW index at pgvector's defaults returned a wrong top ten for about a third of the
  queries at 10^5), the published HNSW omission modes (worst-case instances, insertion order,
  post-filtering, points left unreachable by updates), why the needle-in-a-haystack benchmarks
  test the generator and not the retriever, and the hard-query study (H9) proposed for the final.
  The four papers it cites are VERIFIED in `literature/related_work.md` §11, which says what each
  may be cited for; the Introduction's first paragraph is built on them.
- `jarvis/` — the JARVIS cluster knowledge base.
- `tasks/` — numbered task docs, `NNN_snake_case.md`. Task 006 §0 is the task map.
- `experiments/` — one dir per experiment, `NNN_short_name/` with a mandatory `rollback.md`,
  `baseline.csv`, optional `notes.md`.

## Build and run

Development is on macOS with **no local CUDA**; builds and runs happen on **JARVIS, Stevens'
SLURM cluster** (not the Jarvis Labs cloud), over SSH, and every number in the paper comes from
there. A second Linux or WSL machine with an NVIDIA GPU may be used to build and validate, never
for quoted timings; it needs a CUDA toolkit of version 11 or later (`-std=c++17`) and builds with
`make ARCH=sm_XY MARCH=native`. Python work in `analysis/` is safe locally, including the whole
offline study.
The `jarvis-sync` skill (`.claude/skills/jarvis-sync/`) owns the rsync-push / remote-`make` /
rsync-pull loop and never submits a job; the `jarvis` skill owns everything about the cluster itself; `setup_environment.md`'s Phase 4 is its v1 predecessor.
The cluster knowledge base is `docs/jarvis/README.md` (partitions, job scripts, verified
module names); read it before touching anything remote.

JARVIS essentials (verified 2026-09-29): `ssh tdagan@jarvis.stevens.edu` works with the user's SSH
key, no password or MFA prompt (VPN needed off campus). Compile on the login node; **never run the
benchmark there**, only via `sbatch`/`srun`. `nvcc` is absent until `module load cuda12.8/toolkit`
(module names are `cudaXX.Y/toolkit`, 12.0–13.0; the page's `cuda12.2` and the template's
`cuda/12.1` spellings are wrong). GPU partitions the user may use: `gpu-h100sxm` (4× H100 SXM per
node, 72 h cap; use for results) and `gpu-h100` (2× H100 NVL per node, 24 h cap). Every GPU job
needs `#SBATCH --gres=gpu:1` (`gpu:4` for the shard job) and explicit `--cpus-per-task` and `--mem`.
`--gres-flags=enforce-binding` does nothing on JARVIS: jobs bind themselves to the GPU's NUMA node
with `numactl` and fail loudly if the allocation has no cores there. Login nodes have no
`nvidia-smi`; discover `-arch` inside a job.

```bash
make ARCH=sm_XY                 # the build. Never hand-compose nvcc lines for the project build —
                                # it bypasses the shared flag set that makes comparisons fair
make ARCH=sm_XY MARCH=native    # off JARVIS only: MARCH defaults to sapphirerapids, which stops
                                # with an illegal instruction on any other CPU
make probe                      # bin/device_probe, prints the -arch to use
make validate                   # ./bin/vecsim --validate
make clean                      # rm -rf build bin
make NVCC=/cm/shared/apps/cuda12.8/toolkit/12.8.1/bin/nvcc   # non-interactive ssh lacks nvcc unless the module is loaded

nvcc -O3 -std=c++17 -Iinclude -c src/gpu_warp.cu -o /dev/null   # single-file syntax check
compute-sanitizer ./bin/vecsim --validate                        # also --tool racecheck/synccheck
```

Target architecture is **discovered, not assumed**: `nvidia-smi --query-gpu=compute_cap --format=csv`
(9.0 → `sm_90`, expected for both H100 partitions), cross-checked against `bin/device_probe`. Every
GPU model, hostname, and CUDA version appearing in `.claude/` (`gpubox`, `sm_75`, `RTX 3080`,
`cuda/12.4`) is a placeholder; the real target is JARVIS as described above and in
`docs/jarvis/`.

Flags, one variable for every translation unit, CPU arms included: `-O3`, `-std=c++17`,
`-arch=$(ARCH)`, `-lineinfo`, `-Xcompiler -Wall,-Wextra,-march=sapphirerapids,-fopenmp`; link with
`-lgomp`. The binary therefore never runs on the login node. `-G` is banned from any timed build.
`--use_fast_math` is off by default; enabling it is a documented experiment, never a silent flag
change.

Python (`analysis/`, uv-managed — never `pip install`, never bare `python`/`ruff`/`mypy`). The uv
project lives in `analysis/` and its modules run as a package from the repository root:

```bash
uv sync --project analysis
uv run --project analysis ruff check analysis/ --fix
uv run --project analysis mypy analysis/                 # strict = true
uv run --project analysis python -m analysis.analyze results/<file>.csv
```

## Who runs what

This boundary is repeated in every agent and command file, and it is the most consequential rule here.

**Claude may run:** `make` / `nvcc -c` compile checks, `./bin/vecsim --validate`,
`compute-sanitizer` on the validate path, one short single-run timing sanity check, `ruff`/`mypy`,
the offline study on the laptop, and any analysis of already-recorded CSVs (no constraint there —
run it freely).

**User only (👤):** full sweeps, anything whose timings will be quoted in `results/` or the report,
`nsys profile`, `ncu`, `sbatch`, `srun`, and long jobs on shared login nodes. The reason is
machine-state consistency (thermals, contention, clock behavior) and cluster etiquette — an
AI-launched run produces numbers nobody can honestly compare. On clusters: login nodes compile,
compute nodes run; Claude writes the job script, the user submits it. The three measurement jobs
(C0 calibration, C1 single-GPU sweep, C2 four-GPU) are the user's.

**One authorized exception, Task 005 only (2026-10-04):** Claude may submit `jobs/validate.sbatch`,
a job of at most five minutes on one GPU that runs `--validate` and `compute-sanitizer` and nothing
else. Its timings are discarded and never reach `results/` or the paper. The exception does not
extend to any other job or task.

## Measurement invariants

Violating these invalidates the experiment, not just the code.

- **Identical inputs.** At each sweep point every implementation consumes byte-identical data,
  generated **once in `main.cpp`** from a single `std::mt19937`, encoded once outside any timed
  region, and passed down. Per-implementation regeneration, even with the same seed, is a review
  finding. (`gpu_shard` at 10^7 per device fills shards on the device; that path is validated at
  small N against the host-data path and the run header says so.)
- **Identical compile flags.** Same `-O3`, same `-arch`, same C++ standard, same `-march` and
  OpenMP flags, from one flags variable. The CPU sources go through the same `$(NVCC)` front-end as
  everything else. A CPU baseline built at `-O0`, or without the vector and OpenMP flags, is not a
  measurement error, it is a fabricated conclusion.
- **Instrument matches the claim.** Phase times via `cudaEvent_t` pairs recorded in the same stream
  as the work, with `cudaEventSynchronize(stop)` before `cudaEventElapsedTime`. Wall time via
  `std::chrono::steady_clock` with `cudaDeviceSynchronize()` before the stop timestamp.
  `system_clock` and `high_resolution_clock` are banned.
- **Every phase gets its own event pair**, recorded separately, never merged: host-to-device copy,
  each kernel (`gpu_tree`'s two included), device-to-host copy, and each of `two_stage`'s phases.
- **Warmup, then at least 30 timed repetitions** where one is cheap; fewer where it is not, with the
  count in the run header. Run the complete measured path untimed first, for every implementation.
  Report the **median** with an order-statistic 95% interval and the minimum. Never the mean alone,
  never an average of ratios. Warmup reps never reach the CSV. At N ≤ 10^4, batch M launches inside
  one event pair and record M.
- **Calibrate in the binary.** Every job measures the launch constant, the pinned copy rates and the
  read bandwidth itself. Nothing is fitted to the sweep. The smoke test's constants are plumbing
  checks and never appear in the report.
- **Predictions first.** `docs/spec/midterm_predictions.md` is committed before job C0 and again,
  with numbers computed from calibration, before job C1. A threshold is never changed after the data
  it judges has been seen; any change is logged in that file.
- **Correctness gates interpretation.** No timing is read before every arm validates. Predicates live
  in `include/validation.h`. Lossless arms, against `cpu_oracle`:
  `|ref − got| ≤ kAbs + DIMS · u · Σ|q_d c_d|` with `u = 2⁻²⁴`, `kAbs = 1e-6`. The `int8` arm: zero
  violations of `|coarse − exact| ≤ ε‖q‖₁ +` the same term. `two_stage` returns the oracle's top-K,
  and anything called *certified* has recall 1.000. The C++ encoder reproduces the Python reference
  encoder's codes bit for bit. Bit-for-bit comparison of *scores* is explicitly wrong — parallel
  reductions sum in a different order. Validate at N ∈ {100, 1,000, 4,097} and at every sweep point
  tested.
- **`cpu_oracle` is the trust anchor.** Once it passes, leave it alone. Never adjust the reference to
  make a GPU result pass. Its results must be consumed (checksum or output) or `-O3` will delete the
  loop entirely.
- **`cpu_simd_omp` is the only speedup denominator**, and it reads the same format as the GPU arm it
  is compared with. It is bound to the GPU's NUMA node; the allowed core list is logged, and a
  split-socket placement is flagged and excluded from the H2 verdict.
- **`gpu_tree` is the ablation rung.** It is spec v1's design as written. Do not optimize it.
- **Three scopes, derived in analysis and never stored:** `kernel` (kernel time), `resident`
  (kernel + copy of the scores back; the headline), `streamed` (host-to-device copy + kernel + copy
  back). H2 predicts the GPU never wins in the streamed scope at one query; that is a confirmed
  prediction if it holds, not a failure.
- **Every CUDA call wrapped in `CUDA_CHECK`**, defined once in `include/cuda_utils.h`. Every launch
  gets `cudaGetLastError()` + `cudaDeviceSynchronize()`. An unchecked error in a benchmark does not
  just crash — it fabricates results. A kernel that never ran because of an invalid launch config
  produces a beautiful 0.00 ms measurement.
- **No silent fallback.** Never fall back to CPU when GPU init fails; a GPU benchmark that quietly
  ran on the CPU reports lies.
- **Kernel hygiene.** `gpu_warp`: the out-of-range test is per warp, so it is uniform within a warp;
  no shared memory and no barrier. `gpu_tree`: `__syncthreads()` never inside a divergent branch; a
  barrier after each of the 8 halving stages; out-of-range threads contribute `0.0f` rather than
  returning early past a barrier; shared array length equals the launched `blockDim.x` from one
  shared constant. Both: every `cudaMalloc` freed on every exit path, including the 6N partials
  buffers; index math widened as `(size_t)cand * DIMS`.
- **Say what the sources say.** No new algorithm is claimed, and neither is the exactness of the
  answer: a plain full-precision scan has it, and filter-and-refine with a bound is published
  (dossier section 8). "To our knowledge" is scoped to the certified window against code width on
  1,536-d text embeddings at 10^6 rows beside the empirical window, on a GPU, or to SZ3 and SZx at
  a lossy bound on text embeddings. Deterministic quantization-error bounds on text embeddings are
  published (EAHR, CPU); see `research/2026-10-06_novelty_search/README.md` §4. The absence of a streamed crossover is
  "consistent with and extending" the offload-threshold literature, never "replicating" it. A missing
  measurement is reported as not tested, never filled from the literature.

## Results, CSV, and figures

Flow is `bin/vecsim` → `results/*.csv` → `analysis/` → `docs/paper/midterm/generated/results.tex` and
`docs/paper/midterm/figures/*.pdf` → `docs/paper/midterm/main.tex`. The CSV is the single source of truth;
the paper and every plot derive from it, never from copy-pasted console numbers. A number enters the
paper only through a `\result{key}` macro generated from a CSV; an undefined key prints a visible
PENDING marker. Results sections are placeholders while `results/` is empty — never fabricated
numbers, and no synthetic curve is ever drawn.

One row per **timed** repetition, never pre-aggregated. Derived quantities (scopes, ratios,
intervals, model deviations) are computed downstream, never stored as raw columns. The schema is
defined in spec v2 §17 and is a public interface: it freezes when the first results file exists;
after that, never rename or reorder a column, append new ones at the end only, write known-missing
values as `0.0` with a documented meaning rather than blank, and update the writer and all
`analysis/` readers in the same change. Calibration constants go to a separate file.

Results files are immutable lab records. Every job writes a **new**, chronologically sortable file
(`results/2026-10-11_143210_c1_h100.csv`); blessed baselines are copied to
`results/baseline_<gpu>.csv` and are write-once. Never delete or rewrite a results file to "clean
up" — superseded files stay. The offline study writes to `results/offline/`.

Data figures go to `docs/paper/midterm/figures/` as PDF, named `[section]-[number]-[slug].pdf`. All
styling comes from a single `plt.style.use(config.STYLE_PATH)` against `analysis/benchmark.mplstyle`
— per-figure `plt.rcParams` edits are banned, style gaps get fixed in the style file so every figure
inherits the fix. `plt.show()` is banned (analysis runs headless); save via `fig.savefig(path,
bbox_inches="tight")`. The four concept figures are drawn on a design canvas in the author's Stevens
deck style (link in Task 006, Phase 2) and exported as PDF. AI-generated raster imagery is for covers
and section dividers only, never for data figures.

Python rules: no `Any` types, no `# type: ignore` (fix with stub packages or a scoped
`[[tool.mypy.overrides]]`), relative imports within the package, and fail fast on missing CSV columns
with a `KeyError` listing expected vs found — no legacy-format fallbacks, no guessing column names.

## Workflow

**Task order for the midterm.** Task 003 (spec v2, shared names, predictions) → Tasks 004 (offline
study), 005 (benchmark) and 006 phases 1–3 (paper skeleton, figures, text) in parallel → the three
jobs → 006 phases 4–5 (results into the paper). Task 007 (proposal deck v3) needs only Task 003.
Task 001 is superseded and must not be implemented. The 01–09 planning pipeline in
`.claude/commands/` was not run for the midterm; spec v2 and the task documents stand in for the
charter and roadmap, and the pipeline's kernel design and numbers are stale (see the last section).
Task titles use implementation verbs (Create, Implement, Build, Add, Configure), never QA verbs
(Test, Verify, Ensure, Validate).

**Tasks.** Say "create task" and the `task-creator` skill numbers the next file in `docs/tasks/`
and picks the template: `task_template.md` for C++/CUDA (including the CSV writer),
`python_task_template.md` for `analysis/`. Both triage complexity (🟢 simple / 🟡 standard /
🔴 complex) and enforce an approval sequence: create the numbered doc → present **A/B/C** options
(preview / approve / modify) → implement phase by phase waiting for "proceed" → the verbatim
"🎉 Implementation Complete!" message → code review → only then request user benchmark testing.
Never present an implementation plan in chat without a task document. Mark subtasks `✓ <date>` in
real time with file paths, never batched at the end, and get the real date from the `time` tool.
`task_review.md` is the post-hoc checklist.

**Task documents link, they do not repeat.** Point at the research record, the dossier, the spec or
the deck extract instead of restating them. When a new task makes an older, unimplemented task
incorrect, update the older task's status line and say what is stale and what is still useful, and
update the task map in Task 006 §0.1. Write each task so that an agent with no memory of the
session can carry it out from the file and the files it links.

**Performance changes require a rollback plan.** Before *any* change to kernel logic, launch
geometry, memory layout, compile flags, or the timing harness: classify the change, snapshot baseline
timings to `docs/experiments/NNN_name/baseline.csv` (a 👤 user-run full sweep — "no baseline, no
transformation"), write `rollback.md` with the front-matter status hook
(`planned → applied → rolled-back`, `baseline_commit`, `applied_commits`), verify the baseline commit
exists and the tree is clean, and only then modify code. Revert in reverse order of application, and
revert coupled values atomically (block size ↔ shared-mem size ↔ blocks per candidate;
`cudaMallocHost` ↔ `cudaFreeHost`). `git stash push`, `git restore --source=<hash> -- <file>`, and
`git revert --no-edit` are safe; `git checkout .`, `git reset --hard`, and `rm -rf results/` are
forbidden. Re-validation must state its "within noise" criterion numerically and per sweep point.
Validate after *each individual* optimization, never batch and validate at the end. Until job C1
has run there is no baseline to protect; the ablation arms are arms compared inside one job, not
experiments on a baseline. After C0, no kernel is changed except to fix a correctness bug.

**Refactor vs optimize.** `refactor_cuda.md` is performance-neutral by definition: the binary must
produce the same scores, the same validation result, and within-noise identical timings before and
after. Move code, never change what it computes or how it is measured. If a change would alter
measured behavior it is an optimization — route it to `improve_performance.md` with the rollback
protocol. Adding a `.cu` to the Makefile with divergent flags quietly biases every comparison.

**Spec revisions** go through `update_spec_workflow.md`, not ad-hoc edits: store the new version
side by side, build a numbered change inventory (C1, C2, …) categorized 🟢 parameter-only /
🟡 additive / 🔴 breaking, work on a `spec-update/<date>` branch, one commit per change prefixed
`spec-v<n> C<k>:`, with `make clean && make` + `--validate` passing after every single one once
source exists. 🔴 changes route through `task_template.md`. A timing-relevant spec change makes
every experiment baseline stale — re-baseline before continuing. (The v1 → v2 revision predates any
source and was committed as one commit, `a5bb1db`.)

**Subagents** (rewritten against spec v2 on 2026-10-05; the v1 definitions are in git history).
`cuda-cpp` (kernels, memory, error checking, build), `performance` (timing methodology,
calibration, the CSV, interpretation against H1 to H7), `python` (`analysis/`), and
`measurement-auditor` (read-only audit of the measurement invariants; run it before any job script
goes to the user). Prefer them over generic exploration in their domains.

**Skills** beside `task-creator`: `jarvis` (the general JARVIS skill, added 2026-12-02 and shared
at github.com/tirandagan/stevens-jarvis: setup for any user, cluster facts, `jarvis.sh queue`, `why`,
`estimate` and `shop` for getting a job to start within a wait budget; read its playbook before
advising on a pending job), `jarvis-sync` (this project's push, build on the login node, pull logs
and results with the `BUILD_INFO` stamp; never submits) and `results-ingest` (job-log gates, typed
readers, `results.tex`, figures, paper rebuild, PENDING count). All live in `.claude/skills/`.
Project settings for `jarvis` are in `.jarvis.conf` at the root; the username is in `~/.jarvis.conf`.

**Commits** use Conventional Commits (`feat|fix|refactor|style|docs|chore|perf|test`), subject under
50 chars, imperative, lowercase, no trailing period, body wrapped at 72 explaining what and why. One
comprehensive commit per work session is preferred over fragmenting; `git add -p` only for genuinely
unrelated changes. The remote is `origin` (GitHub); work is committed to `main` and pushed only
when the author asks.

**Out of scope** (spec v3 §20): implementing or tuning an index algorithm, a vector database,
PostgreSQL or pgvector as software under test, any comparison of products, the embedding model, a
full RAG app. One library-built index (FAISS) is in scope as an offline recall comparator only
(Task 008, H8); it is labelled as FAISS's, never as pgvector, and it is never timed.
**Deferred to the final:** multi-node execution with GPU-aware MPI,
query batches and the tiled kernel, device-side selection, a library ceiling such as cuBLAS beyond a
link probe, retrieval-quality evaluation with relevance judgements, N = 10^7 on one device, an index
comparator timed on a JARVIS CPU node, queries from outside the corpus. Other
ideas (a packed-integer `__dp4a` scan, a 1-bit popcount scan, a `__constant__` query, a block-size
sweep) belong in `docs/experiments/`, never inline in a task.

## Known stale content in `.claude/`

`.claude/` was inherited from an unrelated Next.js/Drizzle web project (see `614f579`, the pristine
snapshot kept for diffability) and repurposed commit by commit against **spec v1**. Apart from `.claude/agents/` and the
`jarvis-sync` and `results-ingest` skills, nothing in it has been updated for spec v2. Verify
against spec v2 before trusting any of it:

- **Every command and the `task-creator` skill still describe v1's experiment** (the three agents
  were rewritten for v2 on 2026-10-05; `measurement-auditor`, `jarvis-sync` and `results-ingest`
  were written against v2): three arms (CPU serial, GPU serial, GPU parallel), the 6×256 two-kernel
  design as *the* GPU implementation, N up to 100,000, a relative tolerance against a CPU-serial
  reference, two crossovers, `docs/paper/report.md`. Under v2 those are, respectively: six arms,
  `gpu_tree` as an ablation row, N up to 3×10^6, an FP64 oracle with a derived tolerance plus an
  error-bound check, three scopes, and a LaTeX paper.
- The `task-creator` skill and both task templates cite the v1 spec path and v1's constants and
  tolerance in their "Documentation conventions"; follow the workflow they define, not those values.
- **`09_generate_build_order.md` is stale throughout.** It still describes 1,036 dims, 100 blocks
  (one per candidate), a strided loop with "5 passes", a single kernel, hard-coded N = 100,
  mean/min/max instead of median, and pre-revision spec section numbers.
- **`setup_environment.md` specifies a scaffold Makefile** with `ARCH ?= sm_75` and no
  `-std=c++17` / `-lineinfo`. The repository's `Makefile` and the flag set in "Build and run" above
  are the ones to use.
- **CSV schema.** `05_generate_cli_and_functionality.md` gives a v1 schema, superseded by spec v2
  §17 (`kResultsHeader` in `src/main.cpp`, `RESULTS_COLUMNS` in `analysis/config.py`).
- **Three CLI flag vocabularies** exist across `task_template.md` (`--n`, `--reps`),
  `05_generate_cli_and_functionality.md` (`--impl`, `--sweep`, `--runs`, `--warmup`), and
  `09_generate_build_order.md` (`--mode`, `--runs`). Task 005 §9 is the authority until
  `docs/spec/cli_and_functionality.md` exists. Unknown flags must fail fast.
- **Default seed** is 42 in the CLI docs and in Task 005. **Default reps** is 5 in the CLI docs;
  spec v2 requires at least 30 where a repetition is cheap.
- **Is `results/*.csv` tracked?** `09_generate_build_order.md` says gitignore it;
  `update_spec_workflow.md` and the `performance` agent require it committed so the report can cite
  it. Tracked is the better reading, and the pre-registration depends on commit order, but this is
  undecided.
- Still generic and un-repurposed: `copy_to_clipboard.md`, `diff.md`, `generate_diagram.md`,
  `pr_review.md`, `worktree.md`. Treat any command mentioning React, Drizzle, or Next.js as
  un-repurposed and flag it rather than following it.
