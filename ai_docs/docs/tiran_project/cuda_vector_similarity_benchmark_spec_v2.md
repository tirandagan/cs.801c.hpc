# Exact Embedding Search on GPUs: Benchmark Specification, version 2

**Status:** current source of truth for the midterm. Adopted 2026-10-04.
**Replaces for the midterm:** `cuda_vector_similarity_benchmark_spec_final.md` (v1, commit `c38324a`), which stays beside this file unchanged.
**Change log:** `../spec_changelog.md` (C1 to C12).
**Why it changed:** `../../research/2026-10-04_midterm_debate/50_approved_plan.md` and `40_verdict.md`; the proposal-level before and after is section 0.3 of `../../tasks/006_create_midterm_paper_draft.md`.

Section numbers 1 to 21 match v1. A section marked *retained* is unchanged and is read from v1.
Sections 22 to 26 are new.

| v1 section | In v2 |
|---|---|
| 1 Purpose, 2 Problem | rewritten |
| 3 Mathematics, 4 Why parallelizable | retained; 3 gains the unit-norm note |
| 5 to 12 CUDA mapping, reductions, second kernel, query norm | retained, but they now describe one arm only, `gpu_tree` |
| 13 Memory model | rewritten |
| 14 Implementations | rewritten: six arms |
| 15 Sweep and crossover | rewritten: two regimes, three scopes |
| 16 Hypothesis | rewritten: H1 to H7 |
| 17 Measurements, 18 Validation | rewritten |
| 19 Pre-normalized variant | retired as an option; unit-norm scoring is now part of the reduced arm (§22) |
| 20 Scope, 21 Core question | rewritten |
| – | new: 22 Data reduction, 23 Bytes model, 24 Shard scan, 25 Offline study, 26 Names and build |

---

## 1. Project Purpose

The project measures what exact top-K cosine scoring of embedding vectors costs on a GPU, and how
error-bounded data reduction changes that cost.

The application is semantic retrieval. An approximate first pass (HNSW, IVF-PQ, or a
reduced-precision scan) selects candidates; an exact stage then recomputes full-precision
similarity for them. Production systems call that stage re-ranking or refinement. This project
starts where the candidates are in hand. It does not implement an index.

The thesis under test: **on one H100 at one query, the time of exact scoring is set by the bytes
moved across each link (host to device over PCIe, device memory to the cores) plus a launch
constant. An error-bounded 8-bit code therefore turns a full-precision scan into a reduced scan
plus exact rescoring of a window whose width follows from the error bound and from how tightly the
embeddings' scores cluster.**

No new algorithm is claimed. Bound-based filter-and-refine, the offload threshold and
coarse-then-exact scoring on GPUs are published; the references are in
`../literature/related_work.md`.

---

## 2. Benchmark Problem

- **1 query vector** (Q = 1 throughout the midterm), FP32, unit norm.
- **N candidate vectors**, `DIMS = 1536`, swept as in §15.
- **Two candidate formats:** `fp32` (6,144 bytes per vector) and `int8` (1,536 bytes per vector, §22).
- **Output:** N scores; where a ranking is needed, the `TOP_K = 10` best.

1,536 is the dimension of the real embeddings used in §25: OpenAI `text-embedding-3-large`
shortened to 1,536 dimensions, as published in the dataset
`Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M`. (v1 named
`text-embedding-3-small`; that was an inconsistency with the dataset.)

Two workload regimes are distinguished and always labelled:

| Label | N | What governs GPU time |
|---|---|---|
| re-rank depth | 10^2 to 10^4 | launch constant and cache; published re-rank depths run from tens to about 20,000 |
| exact search over a shard | 10^5 and above | bytes over bandwidth; the regime the thesis is about |

---

## 3. Cosine Similarity Mathematics

*Retained from v1 §3.* Addition: the real embeddings and the synthetic vectors are unit norm, so
cosine similarity equals the dot product. The `fp32` arms still compute the candidate norm and
divide (v1's definition, and the same bytes are read once either way). The `int8` arm estimates the
dot product only; its error bound (§22) is stated for that.

## 4. Why This Workload Is Parallelizable

*Retained from v1 §4.*

## 5 to 12. The tree design

*Retained from v1 §5 to §12*, and now scoped to the arm named `gpu_tree`: 6 blocks per candidate,
256 threads per block, one dimension per thread, an eight-level shared-memory tree reduction with a
barrier after every level, a second kernel that combines the six partials and divides, and the
query norm computed once. It is kept because it is the course's shared-memory design and the code
explained in the talk. It is measured at one N as an ablation row. It is not the kernel the
hypotheses are tested on, because its reduction overhead would be confounded with the bytes
prediction.

---

## 13. Memory Model

Candidates are stored contiguously, candidate-major, in both formats. Index arithmetic is widened:
`(size_t)cand * DIMS`.

| Buffer | Format | Bytes at N = 10^6 | Lives |
|---|---|---|---|
| Host candidates | FP32, pinned | 6.14 GB | host |
| Host codes | int8, pinned | 1.54 GB | host |
| Device candidates or codes | FP32 or int8 | 6.14 GB or 1.54 GB | device global memory |
| Query; prescaled query (§22) | FP32 | 6 KiB each | device global memory |
| Scores | FP32 | 4 MB | device, then host |
| Tree partials (`gpu_tree`, N ≤ 10^5) | FP32 | 2 × 6N values | device global memory |
| Exception side list (§22) | row, dimension, residual | data dependent | host only |

`gpu_warp` (§14) uses registers only: no shared memory, no barrier. A warp's 32 lanes read 32
consecutive 4-byte words, FP32 values or packed groups of four codes, so each load is one 128-byte
transaction.

---

## 14. Benchmark Implementations

| Name | What it is | Formats | Role |
|---|---|---|---|
| `cpu_oracle` | one thread, FP64 accumulation | fp32 input | correctness reference only; never a speedup denominator |
| `cpu_simd_omp` | `parallel for schedule(static)` over candidates, `simd reduction` over dimensions; 1 and 16 threads bound to the GPU's NUMA node | fp32, int8 | the only speedup denominator |
| `gpu_warp` | one warp per candidate, eight candidates per 256-thread block; lane ℓ accumulates elements ℓ, ℓ+32, … in registers; five `__shfl_down_sync` steps; one launch | fp32, int8 | the kernel the hypotheses are tested on |
| `two_stage` | `gpu_warp` int8 scan; N scores to the host; host selects a window of W; W FP32 rows gathered and sent; `gpu_warp` fp32 at N = W; final top-K | int8 then fp32 | H6 |
| `gpu_shard` | `gpu_warp` over g equal shards on g devices, one OpenMP thread per device | fp32, int8 | H7 |
| `gpu_tree` | v1's two-kernel design (§5 to §12) | fp32 | ablation row and talk |

Removed from v1: **GPU serial** (`<<<1,1>>>`). It measured one scalar lane without latency hiding,
not "the hardware alone", and its hypothesis could not be refuted. At most one ablation row may
show `gpu_warp` launched with a single active thread at N ≤ 10^4; it carries no claim.

The strided loop in `gpu_warp` is correct for that arm. v1's statement that a strided loop is "not
this project's design" now applies to `gpu_tree` only.

---

## 15. Sweep and Scopes

**Single-GPU sweep.** Synthetic unit-norm data.
N ∈ {10^2, 10^3, 10^4} (re-rank depth) and {10^5, 3×10^5, 10^6, 3×10^6} (exact search over a shard).
`gpu_tree` runs at N = 10^5 only. `two_stage` runs at N ∈ {10^6, 3×10^6} with W taken from §25.

**Shard sweep (§24).** g ∈ {1, 2, 4}.

**Three scopes**, derived in analysis from the per-phase timings of the same rows, never stored:

| Scope | Sum of | Models |
|---|---|---|
| `kernel` | kernel time | the compute stage alone |
| `resident` | kernel + device-to-host copy of the scores | candidates already on the device; **the headline scope** |
| `streamed` | host-to-device copy + kernel + device-to-host copy, pinned memory | candidates arriving from a CPU-side stage for every query |

v1's "kernel-only" and "end-to-end" crossovers correspond to `kernel` and `streamed`. A crossover
is no longer something to discover; H2 predicts there is none in the streamed scope.

---

## 16. Hypotheses

Predictions and thresholds are committed to `../../prep/midterm_predictions.md` before the sweep
runs (§17). No constant is fitted to the sweep.

| | Prediction | Measured by | Refuted if |
|---|---|---|---|
| H1 | The bytes model (§23) predicts `kernel` and `resident` time at N ≥ 10^5 in both formats; the fp32-to-int8 kernel time ratio approaches 4 there and is near 1 at N ≤ 10^3 | single-GPU sweep | measured time exceeds the model by more than 20% (more than 20% *below* it is a calibration failure, not support), or the 95% interval of the ratio at N ≥ 10^5 has its upper end below 3.0 |
| H2 | In the `streamed` scope the GPU never beats `cpu_simd_omp` at 16 NUMA-local threads, in either format, at any N (consistent with the offload-threshold literature and extending it: that literature has no discrete NVIDIA GPU and no shape near N × 1,536, so this is not a replication) | single-GPU sweep | the GPU is faster at any N with non-overlapping intervals |
| H3 | The coarse score never differs from the exact score by more than δ = ε‖q‖₁; the error's RMS is within 10% of ε/√3 | offline study | any violation, or RMS outside 10% |
| H4 | At N = 10^6 the median certified window for the 8-bit code is at most 100·K, and the window that suffices for 99% of queries is at most 8·K | offline study, with the widths predicted from smaller corpora first | either width is larger |
| H5 | Prediction plus entropy coding gains less than 1.3× over the fixed-rate 8-bit code; SZ3 and SZx at the same ε stay under 6× overall | offline study. If SZ3 and SZx are not run, that clause is reported as not tested: the only published ratio on embeddings is at zero error and cannot stand in | a larger gain |
| H6 | The executed `two_stage` time equals the sum of its phases | single-GPU sweep | they differ by more than 20% |
| H7 | A scan split over g devices follows the single-device model: parallel efficiency T₁/(g·T_g) at fixed total N | shard sweep | the upper end of the efficiency's 95% interval is below 0.8 at g = 4, in either format |

If H4 fails for the 8-bit code, the "certified" claim moves to a 16-bit code and the 8-bit code is
reported with a probabilistic window; this switch rule is committed before the offline study runs
at N = 10^6.

---

## 17. Measurements

**Per repetition.** One CSV row per timed repetition; warmup rows are never written.
Each phase has its own `cudaEvent_t` pair recorded in the stream of the work, read after
`cudaEventSynchronize`. The wall total uses `steady_clock` after `cudaDeviceSynchronize`.

**Repetitions.** Warmup, then at least 30 timed repetitions where one is cheap; fewer where it is
not, with the count in the run header. At N ≤ 10^4, M launches are batched inside one event pair
and M is recorded.

**Summary statistics.** Median, order-statistic 95% interval, minimum. Never the mean alone;
never an average of ratios.

**Calibration.** Every job measures, in the same binary: the launch constant t0 (empty kernel),
the pinned copy rates in both directions, and the read bandwidth B_read with a read-only sum kernel
that uses `gpu_warp`'s access pattern over a buffer much larger than the L2 cache. Constants from
the smoke test are plumbing checks and never appear in the report.

**Pre-registration.** `midterm_predictions.md` is committed twice: before the first job (formulae,
thresholds, the procedure for predicting window widths), and after the calibration job and before
the sweep (numbers computed from the calibrated constants).

**Placement.** CPU arms and the benchmark process are bound to the GPU's NUMA node; the allowed
core list is logged; a split-socket placement is flagged and excluded from the H2 verdict.

**Jobs.** C0: calibration, validation, probes. C1: the single-GPU sweep, run twice in two shuffled
configuration orders. C2: the shard sweep on four devices.

**Results CSV** (frozen when the first file exists; later columns are appended at the end only):

```
timestamp,git_commit,job_id,hostname,gpu_name,cuda_version,seed,cpus_allowed,
impl,format,n,dims,k,window_w,threads,gpus,batch_m,rep,
h2d_ms,kernel1_ms,kernel2_ms,d2h_ms,select_ms,gather_ms,h2d2_ms,rescore_ms,d2h2_ms,total_ms,
checksum,max_abs_err,bound_violations
```

Unused phases are written as `0.0`. `kernel2_ms` is non-zero only for `gpu_tree`; `select_ms`
through `d2h2_ms` only for `two_stage`. Calibration is a separate file:
`constant,value,unit,gpu_index,rep`.

---

## 18. Correctness Validation

Validation gates interpretation: no timing is read before every arm passes.

- **Lossless arms** (`fp32`): against `cpu_oracle`, per candidate,
  `|ref − got| ≤ kAbs + DIMS · u · Σ_d |q_d c_d|` with u = 2⁻²⁴ and `kAbs = 1e-6`. The tolerance is
  derived from the summation error bound, replacing v1's fixed relative tolerance, because the
  sequential FP32 sum v1 used as its reference is the least accurate arm.
- **Lossy arm** (`int8`): `|coarse − exact| ≤ ε‖q‖₁ +` the lossless term, with zero violations
  required.
- **`two_stage`**: returns the oracle's top-K set whenever the window is the certified one; any
  result called certified requires recall 1.000.
- The C++ encoder reproduces the reference encoder's codes (§25) bit for bit on a golden sample.
- Bit-for-bit comparison of scores is never used.

Validated at N ∈ {100, 1,000, 4,097}; 4,097 exercises a partial final block.

---

## 19. Pre-Normalized Vectors

*Retired as an optional optimization.* Unit-norm scoring is the definition of the `int8` arm (§22).

---

## 20. Scope

**In scope for the midterm:** everything in §14 to §18 and §22 to §25; one node; up to four GPUs.

**Deferred to the final:** multi-node execution with GPU-aware MPI; an OpenMP scaling study beyond
the two thread counts; query batches (Q > 1) and the tiled kernel; device-side selection; a library
ceiling such as cuBLAS beyond a link probe; retrieval-quality evaluation with relevance judgements;
N = 10^7 on a single device.

**Out of scope:** the index algorithms; a vector database; PostgreSQL or pgvector; the embedding
model; a complete RAG application.

---

## 21. Core Project Question

> **When exact top-K scoring of 1,536-dimension embeddings runs on a GPU, do the bytes moved per
> link predict its time; how much does an error-bounded 8-bit code reduce it; and how wide a window
> must be rescored at full precision to return the exact answer?**

---

## 22. Data Reduction

The Week 5 SZ quantizer (the interval-of-twice-the-error-bound quantizer of Tao et al., IPDPS 2017), at a fixed rate so that codes can be read with a fixed stride and scored
without decompression.

For candidate x, dimension d, centre μ_d (the mean of dimension d over the corpus, accumulated in
double precision) and a user-set absolute error bound ε:

- bin width Δ = 2ε;
- code k_d = round_half_even((x_d − μ_d)/Δ), saturated to [−127, 127], stored as int8;
- a saturated element is an **exception**: its row, dimension and residual
  x_d − (μ_d + k_d·Δ) are stored in a host side list.

**Scoring in the compressed domain.** With c0 = q·μ and a host-prescaled query q′_d = Δ·q_d, the
device computes coarse = c0 + Σ_d q′_d k_d. After the scores return to the host, each side-list
entry adds q_d times its residual to its row's score, which removes that element's error exactly.

**Bound.** Every non-saturated element is reconstructed within ε, and exceptions are exact, so
for every candidate |coarse − q·x| ≤ ε‖q‖₁ = δ, and δ ≤ ε√DIMS for a unit-norm query. If the
element errors behave as uniform on [−ε, ε], the score error has RMS ε/√3.

**Certified window.** Let c_(K) be the K-th largest coarse score. A candidate whose coarse score
is below c_(K) − 2δ cannot be among the exact top K. The candidates at or above that threshold form
the certified window, of width W_cert; rescoring them at full precision returns the exact top K.
W_99 is the window width that sufficed for 99% of queries in the data.

**What is measured about the code:** bytes per vector and ratio; maximum and RMS score error
against the bounds; exception rate; W_cert and W_99; recall at K before and after rescoring; stage
times; resident capacity per device.

The full SZ pipeline (prediction, variable-rate entropy coding) and off-the-shelf SZ-family
compressors are measured offline as comparators (§25, H5), not run on the device.

---

## 23. The Bytes Model

For N candidates of b bytes per element (b = 4 for `fp32`, 1 for `int8`):

```
T_kernel(N)   = t0 + N · DIMS · b / B_read
T_resident(N) = T_kernel(N) + t_copy(4N bytes, device to host)
T_streamed(N) = T_resident(N) + t_copy(N · DIMS · b bytes, host to device)
```

t0, B_read and the copy rates are the calibrated constants of §17. Nothing is fitted. The ratio of
model to measurement is reported as an outcome, not absorbed into a constant.

---

## 24. Shard Scan on Several GPUs

One node of the `gpu-h100sxm` partition, g ∈ {1, 2, 4} devices. The corpus is split into g equal
shards; one OpenMP thread per device runs `gpu_warp` on its shard and returns its scores. Time is
taken around the parallel region after every device has synchronized, in the `resident` scope.

- **Strong scaling:** total N = 4×10^6, both formats.
- **Weak scaling:** 10^6 per device in both formats, and 10^7 per device for `int8`.

At these sizes shards are filled on the device by a counter-based generator; that path is validated
at small N against the host-data path. A capacity table (vectors that fit per device, by format) is
reported beside the timings. Shards per device are the shape the final project distributes across
MPI ranks.

---

## 25. Offline Study on Real Embeddings

Run on a laptop, before any GPU job, on the real dataset of §2: a 100,000-row slice first, then
the full 1,000,000. Queries are held-out corpus rows (disclosed); ground truth is the FP64 exact
ranking; candidates are true nearest neighbours.

It delivers H3, H4 and H5; the reference encoder and a golden sample of codes; the single ε the GPU
runs (the ε that minimises the median certified window with exceptions counted, chosen on the
100,000-row slice); and the window widths passed to `two_stage`.

No relevance or answer-quality claim is made from it: it measures fidelity to the exact ranking.

---

## 26. Names and Build

**Constants.** `DIMS = 1536`, `WARP = 32`, `WARPS_PER_BLOCK = 8`, `TOP_K = 10`;
`THREADS_PER_BLOCK = 256` and `BLOCKS_PER_CANDIDATE = 6` for `gpu_tree` only.

**Names.** Implementations as in §14. Formats `fp32`, `int8`. Scopes `kernel`, `resident`,
`streamed`.

**Build.** One flags variable for every translation unit, CPU arms included:
`-O3 -std=c++17 -arch=sm_90 -lineinfo -Xcompiler -Wall,-Wextra,-march=sapphirerapids,-fopenmp`.
`-G` and `--use_fast_math` are absent. The target architecture is confirmed inside a job.

**Report.** LaTeX IEEEtran under `report/midterm/`; data figures are PDF generated from CSVs; AI
use is disclosed in the Acknowledgment.
