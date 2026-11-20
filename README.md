# Certified Rescore Windows From Error-Bounded 8-Bit Quantization for Exact Embedding Search on a GPU

A Stevens CS 810-C (High Performance Computing) project by Tiran Dagan, Fall 2026. The IEEE paper
built from it is co-authored with William Eiers and Xiaodong Yu (School of Computing, Stevens
Institute of Technology).

Retrieval-augmented generation (RAG) hands a language model the stored passages nearest to a
question. Most systems find them with an approximate index such as an HNSW graph, which is fast and
can miss true neighbors with no sign in the result. This project measures the alternative: an
**exact** search of every stored embedding on one NVIDIA H100, in two passes. The first scans every
vector in an **error-bounded 8-bit code**, a uniform scalar quantization like the quantization stage
of the SZ compressor, which gives every row a coarse score with a deterministic error bound. The
second rescores at full precision only the rows the bound cannot exclude (the *certified window*),
so the top K always equals that of a full-precision scan. On one million real 1,536-dimensional text
embeddings the query took a median of 1.12 ms with 1.53 GB of codes on the GPU. A full-precision
scan on the same GPU took 1.77 ms and holds 6.14 GB. The paper claims no new algorithm, and it
measured retrieval, not a language model's answers. Its results are the width of the window, the
cost of the exact query, and what an index returns on the same queries. Every hypothesis was
committed to this repository before the data that judges it existed, and the commit history shows
the order.

**The article:** [`docs/paper/ieee/draft_2026-11-20.pdf`](docs/paper/ieee/draft_2026-11-20.pdf)
(10 pages), the camera-ready draft for the 6th International Workshop on Big Data Reduction
(IWBDR-6) at IEEE BigData 2026. Its source is [`docs/paper/ieee/`](docs/paper/ieee/). The version
submitted on 30 October is [`draft_2026-10-30.pdf`](docs/paper/ieee/draft_2026-10-30.pdf), under the
title "Error-Bounded 8-Bit Codes for Certified Top-10 Embedding Search on a GPU". The earlier
snapshots (`draft_2026-10-28.pdf`, `draft_2026-10-29.pdf`) carry the first title, "Exact Embedding
Search With Error-Bounded 8-Bit Codes on Graphics Processors, Measured Against a Graph Index". The
earlier course paper is
[`docs/paper/midterm/draft_2026-10-08.pdf`](docs/paper/midterm/draft_2026-10-08.pdf).

**Status (2026-11-20).** The paper is being revised for its camera-ready version from the reviews
of the submitted one, and its text is complete. Three things changed. The title is new, and the
workshop chairs have approved the change. The lead result is the pipeline that keeps only the 8-bit codes on
the GPU, set beside a full-precision scan on the same GPU. The submitted paper's comparison of
speed with the index is withdrawn, because the index ran on one CPU core and the query on a GPU.
No new measurement was made for the revision: every number comes from the files already in
`results/`. The record of the changes is
[`docs/tasks/013_build_iwbdr6_camera_ready_paper.md`](docs/tasks/013_build_iwbdr6_camera_ready_paper.md).
Every measurement job has run. The HNSW timing ran on a dedicated node (2026-10-29) and, as a
fallback, on a node shared with other jobs (2026-10-27); the dedicated run is the one reported, as
the rule fixed in advance requires.

## Findings

| What was measured | Result | Where to find it |
| --- | --- | --- |
| HNSW (FAISS, pgvector's default parameter values M = 16, efConstruction = 64) on 999,000 real embeddings and 1,000 held-out queries | At efSearch = 640, sixteen times the default, 105 of 1,000 queries still miss at least one of their ten true nearest neighbors; mean recall never reaches 0.999 on the grid. At the default efSearch = 40, 411 queries miss (an observation: the prediction for that setting was voided by its own recall floor) | [`results/offline/VERDICT_H8.md`](results/offline/VERDICT_H8.md) |
| The 8-bit code's error bound | 0 violations in 9.99 × 10^8 query-row pairs at 999,000 rows | [`results/offline/VERDICT.md`](results/offline/VERDICT.md) (H3) |
| Compression | Fixed ratio of 4, a 75% saving: the corpus shrinks from 6.14 GB to 1.53 GB. Entropy coding would add about 1.3×; SZ3 reaches 4.6 to 5.1× but cannot be scored without decompression | `VERDICT.md` (H5), `results/offline/compress_*` |
| The certified window | A median of 31 rows for the top ten. For K from 1 to 100 the median is 2.0 to 3.3 rows per requested answer, at 10^4 to 10^6 rows; the hardest of 1,000 queries needed 9.4 rows per answer at K = 10 and 10^6 rows. Rescoring the window returned the exact top K for every query at every K. On these queries, which are entries held out of the corpus, a fixed fetch of 1.2 × K rows (rounded up) was also exact | `VERDICT.md` (H4), `results/offline/window_rule_*` (H10) |
| The whole exact query on one H100 NVL, real corpus, K = 10 | With only the codes on the GPU (1.53 GB): median 1.12 ms, of which the full-precision second pass takes 0.016 ms. With a full-precision copy on the GPU as well (7.67 GB): 1.47 ms. A full-precision scan on the same GPU (6.14 GB): 1.77 ms. Each returned the exact top ten for 1,000 of 1,000 queries in every one of 30 repetitions. The pipelines ran in a fixed order, so no ratio is formed between these times. Selecting the window takes 0.048 ms on the GPU and 8.26 ms on one host thread | `results/2026-10-28_123615_c4real_h100.csv`, `..._c4ans_h100.csv` |
| HNSW on one CPU core, time per query | 0.302 ms at the default efSearch = 40, where 411 of 1,000 queries miss; 1.07 ms at efSearch = 200, where 203 miss; 24.1 ms at efSearch = 5,120, where 18 still miss. The index ran on one CPU core and the exact query on one GPU, so these times do not rank the two | `results/2026-10-29_044034_c3*` (dedicated node); `results/2026-10-27_230027_c3b*` (shared node) |
| GPU against a 16-thread CPU scan (in the repository and the submitted paper; not in the camera-ready version) | With data resident, the FP32 scan on an H100 SXM takes 0.042× the CPU's time at 10^6 rows (synthetic data). Below 10^3 to 10^4 rows the CPU scan is faster | `results/2026-10-15_211139_c1*` |
| 8-bit against FP32 scan time | 2.35× faster on an H100 SXM (synthetic data), not the 4× the bytes predict, so that prediction is refuted. On an H100 NVL the 8-bit kernel read its codes at about 45% of the bandwidth calibrated in the same job; what limits it was not profiled | `c1` files (H1), `results/2026-10-28_123615_c4_h100.csv` |

The authoritative numbers are the generated keys in
[`docs/paper/midterm/generated/results.tex`](docs/paper/midterm/generated/results.tex), which both
papers read. Each hypothesis, its refutation rule and any logged departure is in
[`docs/spec/midterm_predictions.md`](docs/spec/midterm_predictions.md).

## How the code works

![The GPU query, step by step: stored fp32 embeddings kept in host memory, the 8-bit code on the GPU, the scan of every row, the certified window and the exact rescore, with one real query's top ten](docs/paper/ieee/figures/workflow.png)

*The query on the GPU, with one real query from the corpus. Box statistics are measured
results for the pipeline that keeps only the 8-bit codes on the GPU (medians over the 1,000
real queries); the sample rows, the query's window and its top ten were computed by
`analysis/workflow_sample.py` and checked against the offline study's records. A one-column
version is Fig. 1 of the article. Colors follow the precision of the data each step handles:
blue for fp32, orange for the 8-bit codes and the coarse scores computed from them. Vector version:
[`workflow.pdf`](docs/paper/ieee/figures/workflow.pdf); source:
[`workflow.tex`](docs/paper/ieee/figures/workflow.tex), rebuilt with
`make -C docs/paper/ieee workflow`.*

**The benchmark binary** (`bin/vecsim`, CUDA C++17, sources in `src/` and `include/`) takes one
query against N candidates. Synthetic data is generated once from a seeded generator in `main.cpp`
and passed to every implementation, so all of them read identical bytes. `--real <dir>` reads the
real corpus instead. The implementations, selected with `--impl`:

| `--impl` | What it does |
| --- | --- |
| `cpu_oracle` | FP64, one thread: the correctness reference |
| `cpu_simd_omp` | SIMD and OpenMP baseline, FP32 or 8-bit; the only speedup denominator |
| `gpu_warp` | One warp per candidate, register accumulation, warp-shuffle reduction; FP32 or 8-bit |
| `two_stage` | 8-bit scan, window selected on the host, FP32 rescore |
| `two_stage_gpu` | 8-bit scan, selection on the device, rescore reading FP32 rows from host memory over PCIe |
| `two_stage_gpu_res` | The same with an FP32 copy of the corpus on the device |
| `gpu_warp_topk` | FP32 scan, then the top K selected on the device |
| `gpu_shard` | `gpu_warp` over equal shards on 1, 2 or 4 GPUs, one OpenMP thread per device |
| `gpu_tree` | The project's first design (six blocks of 256 threads per row, two kernels), kept as an ablation |

Every phase is timed with its own pair of CUDA events, every repetition is one CSV row, each
configuration runs untimed first and then at least 30 times, and each job measures its own launch
constant, copy rates and read bandwidth (`--calibrate`). No timing is read before every
implementation passes validation against the FP64 oracle. `./bin/vecsim --help` lists every flag.

**The analysis** (`analysis/`, a Python package managed with uv) does three things:
- **Offline study on a laptop, no GPU.** `oracle` computes the exact FP64 rankings. Then
  `study_error` (H3), `study_window` (H4), `study_compress` and `study_sz` (H5), `study_ann` (H8,
  FAISS indexes) and `study_window_rule` (H10).
- **Readers.** Typed readers of every results file (`load_results`, `c4_results`, `index_times`),
  `check_answers` (exactness of the GPU's answers on the real queries) and `time_ann` (the
  index timing run inside jobs C3 and C3b).
- **The paper's numbers and figures.** `make_results_tex` writes every number to `results.tex`,
  and `plot_paper` draws every data figure.

## Installing

Clone the repository, then install what the part you need requires.

**GPU benchmark.** Linux, an NVIDIA GPU, a CUDA toolkit of version 11 or later (the paper's runs
used 12.8), GCC with OpenMP and GNU make.

```bash
# Stevens' JARVIS cluster: compile on the login node, run only inside a SLURM job
module load cuda12.8/toolkit
make                                  # defaults: ARCH=sm_90 (H100), MARCH=sapphirerapids

# Any other Linux machine with an NVIDIA GPU
make probe MARCH=native               # builds bin/device_probe and prints arch=sm_XY
make ARCH=sm_XY MARCH=native
```

One flags variable builds every source, the CPU baselines included, so all implementations are
compiled identically. Cluster details are in [`docs/jarvis/README.md`](docs/jarvis/README.md).

**Analysis.** Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --project analysis
```

**Data.** The real corpus is the DBpedia entity set embedded with OpenAI's
`text-embedding-3-large` at 1,536 dimensions (Hugging Face:
`Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M`). It is not in git. This downloads
it (about 8.9 GB), holds out 1,000 queries and writes FP32 shards (about 5.7 GB) to `data/`:

```bash
uv run --project analysis python -m analysis.data_real --rows 1000000
```

`study_sz` also needs the SZ3 and SZx command-line tools built under `data/third_party/`.

**Papers.** TeX Live with `latexmk`, `pdflatex` and `bibtex`.

```bash
make -C docs/paper/ieee pdf           # docs/paper/ieee/certified_rescore_windows_8bit_gpu_camera_ready-2026-11-19.pdf
make -C docs/paper/ieee upload        # docs/paper/ieee/camera-ready-upload/: the PDF and its self-contained source, zipped
make -C docs/paper/midterm pdf
```

## Testing

```bash
# Correctness on a GPU: every implementation against the FP64 oracle at N = 100, 1,000 and 4,097,
# the 8-bit error bound, and the C++ encoder against the Python reference codes bit for bit
make validate                                   # on JARVIS: sbatch jobs/validate.sbatch
compute-sanitizer ./bin/vecsim --validate       # also --tool racecheck and --tool synccheck

# The encoder alone, no GPU needed
./bin/vecsim --golden results/offline/golden_codes_cliprange.bin

# The device pipeline's answers on the real queries, against the FP64 oracle
uv run --project analysis python -m analysis.check_answers

# Analysis code and the paper's numbers
uv run --project analysis ruff check analysis/
uv run --project analysis mypy analysis/                         # strict
uv run --project analysis python -m analysis.make_results_tex --check   # keys the papers use but nothing defines
make -C docs/paper/ieee check                   # pages, page size, PDF version, fonts, PENDING keys, links, attachments
```

A lossless implementation passes when every score is within
`1e-6 + 1536 * 2^-24 * sum|q_j x_j|` of the oracle's; scores are never compared bit for bit, because
parallel reductions add in a different order.

## Running the experiments

The jobs are submitted from the JARVIS login node after a build. Each writes new, timestamped files
to `results/` and never overwrites one.

| Job | Script | What it measures |
| --- | --- | --- |
| validate | `jobs/validate.sbatch`, `jobs/validate_c4.sbatch` | Correctness and sanitizer runs only; timings discarded |
| C0 | `jobs/c0_calibrate.sbatch` | Calibration constants and a pilot |
| C1 | `jobs/c1_sweep.sbatch` | The single-GPU sweep, N = 10^2 to 3 × 10^6: the CPU baselines, the GPU scans and the host pipeline, run twice in shuffled orders |
| C2 | `jobs/c2_multigpu.sbatch` | The shard scan on four GPUs |
| C3, C3b | `jobs/c3_hnsw_time.sbatch`, `jobs/c3b_hnsw_time_shared.sbatch` | FAISS HNSW and IVF time per query on one CPU core of a GPU node, one query per call |
| C4 | `jobs/c4_select.sbatch` | Selection on the device: synthetic sweep, then every real query, 30 repetitions each |

The offline study runs on a laptop, from the repository root:

```bash
uv run --project analysis python -m analysis.oracle --rows 1000000
uv run --project analysis python -m analysis.study_error --rows 1000000
uv run --project analysis python -m analysis.study_window --rows 1000000
uv run --project analysis python -m analysis.study_ann --rows 1000000
uv run --project analysis python -m analysis.study_window_rule --rows 1000000
```

The scripts refuse to overwrite a file in `results/offline/`; move an old file aside to rerun.
After new results arrive, regenerate the papers' numbers and figures:

```bash
uv run --project analysis python -m analysis.make_results_tex
uv run --project analysis python -m analysis.plot_paper
```

## Where things are

```
src/, include/, Makefile   the CUDA C++ benchmark (bin/vecsim)
jobs/                      SLURM job scripts and their run orders; jobs/logs/ holds job logs
analysis/                  Python: offline study, readers, paper numbers and figures (uv project)
results/                   every measured file, one CSV row per timed repetition; never edited
  offline/                 the laptop study: VERDICT.md, VERDICT_H8.md and their CSV/JSON tables
  logs/, slurm-*.out       GPU telemetry and the job logs (validation and placement lines)
data/                      the embedding corpus and third-party tools (not in git)
docs/
  paper/ieee/              the IEEE article: source, dated PDF snapshots, and backup/ (the
                           source before the 30 October revisions)
  paper/midterm/           the course paper, its talk script, and the shared results.tex and figures
  spec/                    the specification (v2 with v3 and v4 deltas) and the pre-registered predictions
  literature/              every reference checked at its source, with what it may be cited for
  research/                research records behind the design decisions
  tasks/                   numbered task documents; Task 006 section 0 is the task map
  jarvis/                  notes on the JARVIS cluster
  course/                  course requirements
smoke/                     a toolchain check for JARVIS, not part of the benchmark
.claude/, CLAUDE.md        instructions and tooling for the AI assistant used on this project
```

[`docs/README.md`](docs/README.md) maps every document, says which are current and which are frozen
records, and suggests a reading order.

Results files are named `<date>_<time>_<kind>_h100.csv`, for example
`2026-10-28_123615_c4real_h100.csv`. The kind names the job and the file: `cal` for calibration
constants, `real` and `ans` for the real-corpus times and answers, and `c3b*` for the index timing
run on a shared node.

## Use of AI

The benchmark code, the analysis and drafts of the papers were written with Anthropic's Claude
models through Claude Code, under the author's direction. The papers disclose this in their
Acknowledgment. `CLAUDE.md` and `.claude/` hold the instructions the assistant worked under.
Correctness rests on the validation above, which every implementation passes before any timing is
read.
