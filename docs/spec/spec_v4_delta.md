# Exact Embedding Search on GPUs: Benchmark Specification, version 4

**Status:** approved by the author on 2026-10-27 (changes C14 and C15, with the amendment of §17 of
the same day). Changes C16 and C17 were added on 2026-10-28 as amendments to this version: drafted
2026-10-28; 👤 the author approves and commits. Read together with v2 and v3, it is the source of
truth for the IWBDR-6 paper and the final.
**Amends:** `spec_v3_delta.md` and `spec_v2.md`, which stay beside this file unchanged. v1 also stays.
**Change log:** `spec_changelog.md` (C14, C15; C16 and C17 as amendments).
**Why it changed:** on 2026-10-27 the author called the index's time per query "a critical metric"
and asked for it in the paper (C14, built by `../tasks/009_add_hnsw_query_timing_jarvis.md`). The same
day the author asked for a rule that relates the window width to K (C15, built by work package A of
`../tasks/011_build_gpu_selection_pipeline.md`). On 2026-10-28 the author moved device selection into
the IWBDR-6 paper ("DO NOT DEFER the GPU based selection - i want to prove we can get the performance
numbers way down and better than hnsw in terms of wall time"): C16 (selection on the device) and C17
(the real 10^6 corpus on the device, minimal), built by Task 011's fast path (its section 0.5). They
were reserved for a spec v5 and are amendments to v4 instead. Query batches, the tiled kernel,
N = 10^7, the ada-002 set and cuVS Bench are still not in this version; they come with the final.

This file is a delta of v3. Section numbers match v2. A section not printed below is retained.

| v2/v3 section | In v4 |
|---|---|
| 1 to 13 | retained |
| 14 Implementations | three arms added (C16): `two_stage_gpu`, `two_stage_gpu_res`, `gpu_warp_topk` |
| 15 | retained |
| 16 Hypotheses | H1 to H8 retained; H8 gains clause (c), time; H10 added; H11, H12 and H14 added (C16, C17) |
| 17 Measurements | three results files added for job C3; the new arms' meanings of the v2 columns, two file kinds for the real corpus, and a hardware record for job C4 (C16, C17); the GPU schema's columns are untouched |
| 18 Validation | the new arms' checks added (C16, C17) |
| 19 | retained |
| 20 Scope | one deferred item moves into scope, limited as stated (C14); device selection and the real 10^6 corpus on the device move into scope, limited as stated (C16, C17) |
| 21 to 24 | retained |
| 25 Offline study | the window study gains the K and N grid of H10; the index comparator gains a timed run on a JARVIS node |
| 26 | retained |

C14 and C15 touch nothing in the GPU benchmark's source, its build, its job scripts C0 to C2 or the
results CSV schema of v2 §17. C16 and C17 add source files, arms, flags, a job and two file kinds; they
change no column of the v2 schema, no kernel C1 measured and no arm C1 measured.

---

## 14. Implementations

*Retained from v2*, with three arms added (C16, amended into v4 on 2026-10-28). The pipeline arms
share the 8-bit scan with `two_stage`: the same `gpu_warp` kernel, launched through the same wrapper.
They change only what happens to the scores after it.

| `--impl` | What it does |
|---|---|
| `two_stage_gpu` | 8-bit scan; selection on the device; exact FP32 rescore of the window by a kernel that reads the window's rows from the pinned host corpus over PCIe (zero copy); only the window's rows and exact scores return to the host |
| `two_stage_gpu_res` | the same, with an FP32 copy of the corpus on the device, uploaded once and untimed |
| `gpu_warp_topk` | `gpu_warp` `fp32` over all N rows, then the same selection on the device with r = K; the K rows and their scores return |

**Selection on the device.** A radix select finds the r-th largest score over order-preserving 32-bit
keys; one compaction pass then writes the selected rows to a list on the device. The side-list
correction of v2 §22 runs on the device before the selection, entry by entry in the host's order.
- *Certified mode* (`--window 0`): r = K, and the window is every row whose coarse score is at least
  c_(K) − 2δ, as v2 §22 states. The rescore grid has a capacity of X slots (`--capacity X`; 101 in job
  C4, because the largest certified window of the offline sample at 10^6 and K = 10 is 94). If the
  device's count exceeds X, the host launches a second rescore pass over the rest, timed in the same
  repetition and flagged in the row. The certificate, not X, makes the answer exact.
- *Fixed mode* (`--window W`): the W rows with the highest coarse scores, ties to the lower row. That is
  the set `two_stage`'s host selection returns.
- The final top K is chosen on the host over the rescored rows, by exact score and then by row.

**The clock of the new arms.** One repetition is a whole query: the host prescale (q′ = Δq, c0 and
δ = ε‖q‖₁), the query upload, the scan, the selection, the rescore, the copy back and the final top K.
`total_ms` runs from the start of the prescale to the K rows and their scores in host memory. The
frozen `two_stage` keeps v2's clock, which leaves the prescale and the query upload out (both are
untimed setup there), and every comparison of the two says so.

`two_stage`, `gpu_warp` and every other arm job C1 measured are unchanged. They are frozen as the
baseline of experiment 001 (`../experiments/001_device_selection/`).

---

## 16. Hypotheses

H1 to H8 are *retained*, with these additions. H9 is reserved for the hard-query study of the final
(`../research/2026-10-15_index_recall_motivation/README.md` §7). H13 is reserved for the use-case
boundary of the final (Task 011, work package E).

| | Prediction | Measured by | Refuted if |
|---|---|---|---|
| H8 (c) | Measured on one core of the node type that ran the scan, the HNSW index of H8 still returns a wrong top 10 for a stated share of the queries at the effort whose time per query matches the scan's | job C3 (§17), one `gpu-h100sxm` node | as registered in `midterm_predictions.md`, H8 clause (c) |
| H10 | The certified window grows in proportion to K: W_cert/K is about constant over K, and W_cert ≈ K·e^{2δλ} predicts each query's window | offline study (§25) | as registered in `midterm_predictions.md`, H10 |
| H11 | Selection on the device removes the host selection: the selection costs a small fraction of the scan, and the whole query costs little more than the scan | job C4 part 1 (§17), synthetic, N = 10^6, W = 101 | as registered in `midterm_predictions.md`, H11 |
| H12 | The device pipeline returns the exact top 10 for every real query in every repetition | job C4 part 2 (§17), the real 10^6 corpus | as registered in `midterm_predictions.md`, H12 |
| H14 | At the device pipeline's time per query, HNSW returns a wrong top 10 for a stated share of the queries, and its most accurate tested effort takes many times longer | job C4 part 2 beside the run that judges H8 (c) | as registered in `midterm_predictions.md`, H14 |

---

## 17. Measurements

*Retained from v2*, with three file kinds added for job C3. Every one is a new, chronologically named,
immutable file; none is written in the GPU results schema.

| File | One row per | Columns |
|---|---|---|
| `results/<stamp>_c3hnsw_h100.csv` | timed search | `family, effort, rep, query, search_ns` |
| `results/<stamp>_c3acc_h100.csv` | (family, effort, query) of the untimed pass | `family, effort, query, tol_hits, strict_hits, ndis, coarse_ndis` |
| `results/<stamp>_c3cal_h100.csv` | timed null call | `rep, call, null_ns` |

A sidecar `results/<stamp>_c3hnsw_h100.json` records everything that is constant over the job: the
timestamp, the analysis commit, the job id, the host, the CPU model, the pinned core and the cores
allowed, the library's version and build options, each index's parameters, identity hash (the HNSW
graph; the IVF centroids and list sizes) and gate result, the input hashes, the grids, each effort's
untimed median and pass count, and the build seconds (context only).

**Clock and repetitions.** `time.perf_counter_ns` (CLOCK_MONOTONIC on Linux) around the library's
search call alone, one query per call, one FAISS thread, the searching thread pinned to the last core
of the GPU's NUMA node, Python's garbage collector off. One untimed pass of every query at every
effort first, which also records accuracy, and 10 untimed calls of the timed path per effort just
before the first timed pass. Then timed passes, efforts interleaved within each pass, queries in
stored order: 30 passes for every effort whose untimed median is at most 2.5 ms, 10 up to 25 ms, and
3 above 25 ms (efSearch 5,120 and the largest nprobe values may fall there); the sidecar records
each effort's count. The cost of the call itself is measured on its own, 30 passes of 1,000 calls
to an index of one vector, as the analogue of the launch constant. Summaries are those of v2 §17:
the median with its order-statistic 95% interval, and the minimum.

**Fallback run C3b** (amended 2026-10-27, 22:50, before it ran). The same module and grids, the files
of kind `c3b` (`results/<stamp>_c3b{hnsw,acc,cal}_h100.csv`, `results/<stamp>_c3bhnsw_h100.json`), from
`jobs/c3b_hnsw_time_shared.sbatch`: 16 cores of a `gpu-h100sxm` node with no GPU allocated, bound to
the NUMA node holding most of them, the searching thread on the last of those cores, on a node other
jobs may share. Which of C3 and C3b judges H8 (c) is registered in the predictions file, section 9.

*Amended 2026-10-27, before job C3 existed* (change log, C14): the first draft put the job's
provenance in every row. At about 580,000 timed searches that file would be near 110 MB, over the
100 MB a file may have on the repository's host, so the constant columns moved to the sidecar. The
third tier of 3 passes was added so that the job stays within its time limit.

### Job C4: device selection and the real corpus (C16, C17, amended 2026-10-28)

**Part 1, synthetic, in the v2 results schema.** At N ∈ {10^5, 10^6, 3×10^6}: the frozen `two_stage`
at W = 101, `gpu_warp` `fp32` and `int8`, `two_stage_gpu` and `two_stage_gpu_res` at W = 101 (fixed
mode), and `gpu_warp_topk`; 30 timed repetitions, inputs generated once as v2 states. No column is
added. For the new arms the columns mean:

| Column | `two_stage_gpu`, `two_stage_gpu_res` | `gpu_warp_topk` |
|---|---|---|
| `h2d_ms` | query upload | query upload |
| `kernel1_ms` | 8-bit scan | FP32 scan |
| `kernel2_ms` | selection span: one event pair from before the scratch reset to after the last launch (side-list correction when the side list is non-empty, four radix passes, compaction, and in fixed mode the tie pass); no per-launch split | selection span, the tie pass and the gather of the K scores included |
| `d2h_ms` | 0.0: no score leaves the device | 0.0 |
| `select_ms` | host: the prescale of the query and the final top K | host: the query norm and the ordering of the K rows |
| `gather_ms`, `h2d2_ms` | 0.0: the kernel reads the rows itself | 0.0 |
| `rescore_ms` | the rescore, the fallback pass included | 0.0 |
| `d2h2_ms` | the count, the window's rows and their exact scores back | the K rows and their scores back |
| `total_ms` | the whole query, as §14 states | the whole query |
| `window_w` | rows rescored: the device's count | 0 |
| `checksum` | the sum of the K returned rows' exact scores | the same |
| `max_abs_err`, `bound_violations` | the lossless predicate over the rescored rows, plus 1 for a repetition whose answer differs from the configuration's first (the top K against the oracle is reported only: a fixed window on synthetic data carries no recall claim) | the lossless predicate over the K rows, plus 1 for a changed answer, plus 1 for a top K outside the oracle's |

The coarse scores of the pipeline arms never leave the device, so the error bound over all N rows
is not checked in every repetition for them, as it is for `two_stage`. They are the scores of C1's
`gpu_warp` int8 kernel, whose bound `--validate` checks over all N, and `--validate` checks the
device's window against the host's row for row (§18). On synthetic data the side list is empty (no
element reaches the code's range), so part 1 never launches the side-list correction; part 2 does.

The selection is one phase of up to seven operations. CLAUDE.md gives each kernel its own event
pair; this amendment departs from it for the selection span, approved with C16: Task 011's per-launch
telemetry file is cut from the IWBDR-6 fast path, the span is the registered quantity (H11), and the
run header states what it spans. A per-launch breakdown, or one `nsys` run, is the final's.

**Part 2, the real corpus (C17).** The 10^6 corpus of §25 (999,000 rows; N is written as 999,000,
never rounded) and its 1,000 held-out queries, read from `data/shards/` by the binary's real-data
mode (its flag is the one Task 011 section 9 lists, or the one the code review records). The
codes come from the binary's encoder at the committed ε, with the centre computed from the 999,000
rows. For each query in stored order: an untimed warmup, then 30 timed repetitions of each of
`gpu_warp_topk`, `two_stage_gpu_res`, `two_stage_gpu` (certified, capacity 101) and the frozen
`two_stage` (certified, its v2 clock). Two new file kinds, immutable and chronologically named:

| File | One row per | Columns |
|---|---|---|
| `results/<stamp>_c4real_h100.csv` | (arm, query, repetition) | `timestamp,git_commit,job_id,hostname,gpu_name,corpus,impl,n,k,capacity,query,rep,window_w,fallback,kth_coarse,threshold,h2d_ms,kernel1_ms,kernel2_ms,d2h_ms,select_ms,gather_ms,h2d2_ms,rescore_ms,d2h2_ms,total_ms,answer_hash,violations` |
| `results/<stamp>_c4ans_h100.csv` | (arm, query, rank), repetition 0 only | `timestamp,git_commit,job_id,hostname,corpus,impl,query,rank,row,score` |

`answer_hash` is FNV-1a 64 over the K returned rows as little-endian unsigned 32-bit integers in rank
order, written as 16 hexadecimal digits. `row` is the corpus row: the position in the shards
concatenated in the manifest's order, the index the oracle file uses. `fallback` is 1 when the
device's count exceeded the capacity. `kth_coarse` and `threshold` are the K-th coarse score and
c_(K) − 2δ of the certified window (0.0 for `gpu_warp_topk` and for the frozen `two_stage`).
`violations` is the binary's own check of the repetition: returned rows whose FP32 score fails v2's
lossless predicate against FP64 scores of the same rows, plus 1 if the answer differs from the
query's first repetition; nonzero anywhere fails the run, and the checker refuses it.
- *The shard hashes are checked by the job script, not by the binary.* Before the binary runs, the
  job checks every shard and the query file against the manifest through the existing Python code
  (`analysis.time_ann.verify_shards`, the data hashes job C3 used) and stops on a mismatch. This
  departs from Task 011's design, in which the binary checks the hashes itself; the job log records
  the check.
- *In-process cross-check.* At repetition 0 of every query, the answer of each pipeline arm is
  compared with the answer of `gpu_warp_topk` for the same query in the same job, and the count of
  disagreements is printed in the log; stability across repetitions comes from the hash. The registered check against the FP64 oracle runs on the
  laptop from the answers file, under H8's tie rule (`analysis/check_answers.py`).
- The binary's encoder is held to the Python reference by v2's golden-sample check (`--golden`). The
  codes of the 999,000 rows are not hashed against the Python encoder's in this job, so the device's
  window widths are compared with the offline study's as a reported cross-check only.

**Hardware record and calibration.** C4 may run on either H100 partition (`gpu-h100sxm`, H100 SXM;
`gpu-h100`, H100 NVL). The run header and the job log record the GPU model, SM count, memory size,
memory clock and bus width (and the theoretical bandwidth they give), PCIe link generation and width,
power limit, the CPU model, and the driver and CUDA versions. Every C4 run also runs `--calibrate`
(the launch constant, the pinned copy rates and the read bandwidth of v2 §17) into its own
calibration file, so the bytes model can carry the measured phases to hardware that was not run.
Every number from C4 names the GPU it came from.

**Two runs.** C4 is submitted twice: on a whole node (all of its cores, one GPU) and on one GPU with 16
cores of a node other jobs may share. Neither asks for `--exclusive`. The second run's files carry
kinds with a `b` (`c4b`, `c4bcal`, `c4breal`, `c4bans`), as C3b's do, so the two runs never share a
file. Which run judges the timing clauses is registered in the predictions file, section 9.

---

## 18. Validation

*Retained from v2*, with the new arms' checks added to `--validate` at N ∈ {100, 1,000, 4,097}
(C16, C17):
- the device's window equals the host's, row for row as a set, in certified and fixed mode, and with
  the ε/20 encoding that fills the side list;
- the final top K equals the oracle's under v2's top-K check, for all three arms;
- a forced fallback (capacity X = K) returns the same answer as a capacity that holds the window;
- the coarse scores are those of C1's `gpu_warp` int8 kernel, whose error bound `--validate`
  already checks over all N; the device's side-list correction is checked through the window
  equality at ε/20, where most rows carry exceptions;
- two repetitions return identical answers.

Job C4 runs `--validate` and then `compute-sanitizer` (memcheck, racecheck, synccheck, at N = 100)
before anything is timed, and stops if either fails. In part 2, every repetition of every arm is
checked in the binary: the FP32 scores of the ten returned rows against FP64 scores of the same rows
(v2's lossless predicate), and the answer against `gpu_warp_topk`'s on the same query (reported;
the oracle decides, on the laptop). A separate short validate job (`jobs/validate_c4.sbatch`) exists
for use when the queue allows it.

---

## 20. Scope

*Retained from v3*, with one change. "An index comparator timed on a JARVIS CPU node under the
measurement invariants" moves from deferred into scope, limited to this: FAISS `IndexHNSWFlat`
(build A of §25) and `IndexIVFFlat` (1,000 lists), one core, one query per call, the 10^6 corpus,
the held-out queries. Many queries on many cores (throughput) stays deferred with query batches.
Comparing products, pgvector and any database stay out of scope.

*Amended 2026-10-28* (C16, C17). Two more deferred items move into scope, limited to this:
selection on the device for one query at a time (the three arms of §14), and the real 10^6 corpus on
the device with its 1,000 held-out queries (§17, job C4 part 2). Still deferred to the final: query
batches and the tiled kernel, a library ceiling such as cuBLAS beyond a link probe, N = 10^7 on one
device, the ada-002 embedding of the same documents, cuVS Bench, and the second node run of the
zero-error test beyond C4's two submissions. A GPU index (CAGRA or any other) stays out of scope.

---

## 25. Offline Study on Real Embeddings

*Retained from v3*, with two additions.

**Window rule (H10).** The window study of H4 is repeated at K ∈ {1, 2, 5, 10, 20, 50, 100} on the
10^4, 10^5 and 10^6 corpora, with the committed ε, the 8-bit global code and the per-dimension
variant. Per query and K: δ, the K-th coarse score, W_cert, W_cert with exception rows counted,
w_needed, the tail slope λ of the registered procedure (`midterm_predictions.md` §5 step 1) and the
model K·e^{2δλ}. Reported: quantiles of W_cert/K, and the capacity a fixed-size buffer needs for a
stated fallback rate, with its rule-of-three bound. The certificate, not any fixed width, is what
makes an answer exact.

**Index comparator, timed (H8 (c)).** Build A of the HNSW index and the IVF-Flat index are rebuilt in
job C3 on a `gpu-h100sxm` node and searched there as §17 states, at efSearch ∈ {10, 20, 40, 80, 120,
160, 200, 320, 400, 600, 640, 800, 1,280, 2,560, 5,120} (H8's grid, ANN-Benchmarks' grid and the
efforts the window check needed) and nprobe ∈ {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1,000}. The
accuracy beside each time comes from the same build in the same job, under H8's tie rule. "No time"
in v3 §25 now reads: no time except job C3's, and no bytes model applied to the index.
