# Exact Embedding Search on GPUs: Benchmark Specification, version 4

**Status:** approved by the author on 2026-10-27 (changes C14 and C15, with the amendment of §17 of
the same day). Read together with v2 and v3, it is the source of truth for the IWBDR-6 paper and the
final.
**Amends:** `spec_v3_delta.md` and `spec_v2.md`, which stay beside this file unchanged. v1 also stays.
**Change log:** `spec_changelog.md` (C14, C15).
**Why it changed:** on 2026-10-27 the author called the index's time per query "a critical metric"
and asked for it in the paper (C14, built by `../tasks/009_add_hnsw_query_timing_jarvis.md`). The same
day the author asked for a rule that relates the window width to K (C15, built by work package A of
`../tasks/011_build_gpu_selection_pipeline.md`). The later changes of Task 011 (device selection,
real corpora on the device, query batches, N = 10^7) are not in this version; they come with the
final.

This file is a delta of v3. Section numbers match v2. A section not printed below is retained.

| v2/v3 section | In v4 |
|---|---|
| 1 to 15 | retained |
| 16 Hypotheses | H1 to H8 retained; H8 gains clause (c), time; H10 added |
| 17 Measurements | three results files added for job C3; the GPU schema is untouched |
| 18, 19 | retained |
| 20 Scope | one deferred item moves into scope, limited as stated |
| 21 to 24 | retained |
| 25 Offline study | the window study gains the K and N grid of H10; the index comparator gains a timed run on a JARVIS node |
| 26 | retained |

Nothing in v4 touches the GPU benchmark's source, its build, its job scripts C0 to C2 or the results
CSV schema of v2 §17.

---

## 16. Hypotheses

H1 to H8 are *retained*, with these additions. H9 is reserved for the hard-query study of the final
(`../research/2026-10-15_index_recall_motivation/README.md` §7).

| | Prediction | Measured by | Refuted if |
|---|---|---|---|
| H8 (c) | Measured on one core of the node type that ran the scan, the HNSW index of H8 still returns a wrong top 10 for a stated share of the queries at the effort whose time per query matches the scan's | job C3 (§17), one `gpu-h100sxm` node | as registered in `midterm_predictions.md`, H8 clause (c) |
| H10 | The certified window grows in proportion to K: W_cert/K is about constant over K, and W_cert ≈ K·e^{2δλ} predicts each query's window | offline study (§25) | as registered in `midterm_predictions.md`, H10 |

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

---

## 20. Scope

*Retained from v3*, with one change. "An index comparator timed on a JARVIS CPU node under the
measurement invariants" moves from deferred into scope, limited to this: FAISS `IndexHNSWFlat`
(build A of §25) and `IndexIVFFlat` (1,000 lists), one core, one query per call, the 10^6 corpus,
the held-out queries. Many queries on many cores (throughput) stays deferred with query batches.
Comparing products, pgvector and any database stay out of scope.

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
