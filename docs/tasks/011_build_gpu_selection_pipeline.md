# Task 011 – Build the GPU selection pipeline and its use-case map

**Complexity:** 🔴 COMPLEX (all sections of `task_template.md`. It adds device code, three arms, a
real-data mode, new results files, four or five spec changes and three measurement jobs, and it changes what
the final paper can claim)
**Created:** 2026-10-27
**Status:** WP-0 and WP-A approved 2026-10-27 (the author's answer when the IWBDR-6 timeline was raised: "Window rule now, rest later"). **2026-10-28 06:10, the author reversed the deferral of device selection** ("DO NOT DEFER the GPU based selection - i want to prove we can get the performance numbers way down and better than hnsw in terms of wall time"): WP-B and a minimal WP-C move into the IWBDR-6 timeline as the fast path of section 0.5. **Fast path approved 2026-10-28 06:25** with the author's choices: real queries plus synthetic in one job; C4 submitted twice, a whole-node version and a 1-GPU version, neither `--exclusive` (the author asked whether several GPUs could be requested without exclusivity: yes; the `gpu-h100` NVL partition is a different GPU model and is decided at submission, labelled if used); Claude submits the validate job and C4 (deviation recorded in Phase 7); no new scan kernel. WP-D's figure follows from them; WP-E and the rest of WP-C stay with the final. **State 2026-10-28 12:10 EDT:** Phases 0 to 4 done for the fast path (spec C15 to C17 and predictions H10, H11, H12, H14 committed before the data they judge; WP-A run, H10 holds; the device pipeline and the real mode built at `aba9733`); the C4 readers, verdicts, keys and figures built ahead of the data and committed (`6a5c924`). Waiting on job C4 (1216260 whole node, estimated start 22:00 today; 1216261 one GPU, 23:30), then Phase 7.4.
**Spec baseline:** `docs/spec/spec_v2.md` with `docs/spec/spec_v3_delta.md` (both at commit
`6f9dcfd`). WP-A needs spec change **C15**, drafted 2026-10-27 in `docs/spec/spec_v4_delta.md`
beside Task 009's C14. The later work packages need **C16 to C19**, and C20 if D8 B (section 2,
D7), in a spec v5 for the final, routed through `update_spec_workflow.md`.
**Roadmap phase:** final project (syllabus: talk and paper in early December). Not the midterm paper,
and not the IWBDR-6 submission due 2026-10-30 (Task 010), except that work package A runs on the laptop and
could feed it if the author wants.
**Cluster baseline:** `docs/jarvis/09_verified_environment.md`
**Experiment:** `docs/experiments/001_device_selection/` (created in Phase 0)
**Decision record:** the author, 2026-10-27, after asking whether only the top X coarse scores need
to come back and why selection runs on the CPU: "i love the approach. we might need to experiment
what is a sufficient safe minimal window which guarantees a 100% accuracy of top 10. and to be able
to develop a formula or rule of thumb correlating the top # and the window size ... go ahead and
write it up as a task". Then: "freeze the results from the current approach while collecting
telemetry from the revised gpu approach so we can see the reduction in selection handling", "a
complete workflow ... from 8bit calculations, to selection to fp32 accurate cosimilarity to final
scores", "testing on the repeatability, proof of 0 error rate per 1000 runs", "clear comparison to
hnsw/ivf", and a chart of "the cutoff point between # records and performance ... 1M? 10M? ... 1
question ... 100 questions ... 1000 questions ... this would help us suggest the right use cases".
**Depends on:** job C1 (`results/2026-10-15_211139_c1{a,b}_h100.csv`, the frozen baseline); Task
004 (`analysis/study_window.py` and its outputs); Task 008 (HNSW and IVF accuracy, registered run
still waiting for "proceed"); Task 009 (index timing on a JARVIS core, awaiting A/B/C), which work
package D needs.
**Research inputs:** [`2026-10-27_hnsw_window_check/`](../research/2026-10-27_hnsw_window_check/README.md)
(rescoring HNSW's top 31 changes nothing; laptop efSearch times) and
[`2026-10-27_hnsw_benchmark_search/`](../research/2026-10-27_hnsw_benchmark_search/README.md)
(published HNSW benchmarks: §2 ANN-Benchmarks' DBpedia set is our corpus under ada-002, §5 cuVS Bench,
§6 what the GPU rows lack for a recall chart, §7 proposals for Task 009). Their findings are folded in
below (2026-10-27): D5 B, D8, WP-C's query clock, WP-D's grid, metrics and panels, WP-E's Q > 1
conventions. Every source in the second record was read at page-summary depth and none is in
`docs/literature/related_work.md` yet, except Katz's posts.

---

## 0. At a glance

### 0.1 The questions this task answers

| # | Question | Work package | Data |
|---|---|---|---|
| Q1 | How much of the 8-bit pipeline's 11.2 ms is selection handling, and how much of it does moving selection to the GPU remove? | WP-0, WP-B | C1 (frozen) beside job C4 |
| Q2 | How wide must the window be for an exact top K, and does it follow a rule such as W ≈ r·K? | WP-A | offline, laptop |
| Q3 | Does the complete GPU pipeline return the exact top 10 for every real query, every time it runs? | WP-C | job C5, run twice |
| Q4 | At what time per query, and with how many wrong answers, do HNSW and IVF answer the same queries, in our metric and on ANN-Benchmarks' axes? | WP-D | Task 008, Task 009 (or cuVS Bench, D8), C5 |
| Q5 | Below how many records is the GPU not worth it, and what happens at 10^7? | WP-E | C1, C4, job C6 |
| Q6 | What changes with 10, 100 or 1,000 questions at once? | WP-E | job C6 (follow-on task) |

### 0.2 The pipeline this task builds

```
ONCE PER CORPUS (setup, untimed, as in two_stage today)
  host   FP32 corpus ──encode at ε (spec v2 §22)──► 8-bit codes + side list of exceptions
  host → GPU   codes (1,536 B per row) and the side list
  host   FP32 corpus stays in pinned host memory (arm two_stage_gpu_res also copies it to the GPU)

PER QUERY (every step timed)
  host   prescale: q' = Δq, c0 = q·μ, δ = ε‖q‖₁; copy q' and q to the GPU      h2d_ms
  GPU    K1  int8 scan, all N rows: coarse_i = c0 + Σ_d q'_d k_id              kernel1_ms  gpu_warp, unchanged
  GPU    K2  selection: side-list correction                                   kernel2_ms  new
                        radix select of the K-th largest coarse score c_(K)
                        threshold t = c_(K) − 2δ (certified) or the W-th score (fixed W)
                        compact every row at or above t into a window list, count it
  GPU    K3  exact rescore: one warp per window row, FP32 cosine;              rescore_ms  new
             the row is read from pinned host memory over PCIe (or from the GPU's copy)
  GPU → host  count, window rows, exact scores (at most a few KB)              d2h2_ms
  host   count ≤ capacity X ? final top K by exact score : fallback pass       select_ms
  OUT    top K rows and their FP32 cosine scores; exact by the bound of §22
```

`total_ms` clocks one whole query: from the start of the prescale to the K rows and scores in host
memory. That is the unit ANN-Benchmarks and cuVS Bench time ("query in, K IDs out"), and it is what
lets the GPU arms sit on the same chart as the indexes (benchmark search record §6).

Today's `two_stage` (frozen, unchanged by this task) differs after K1: all N coarse scores go to the
host (4 MB), the host selects (10.2 ms at 10^6), gathers the window's FP32 rows into staging, sends
them back, the GPU rescores, and the scores come back.

### 0.3 Work packages, order and who runs what

```
WP-0 freeze baseline (experiment 001) ─┬─► WP-B device pipeline ──► job C4 👤 (telemetry sweep)
                                       │        │
WP-A window rule (laptop, now) ────────┼────────┴─► WP-C real corpus on the GPU ──► job C5 👤 ×2
                                       │                     │
Task 008 Phase 3 + Task 009 (C3 👤) ───┴─────────────────────┴─► WP-D comparison with HNSW and IVF
C1 + C4 ──► WP-E model map now; measured map in job C6 👤 (a follow-on task, split at approval)
```

| WP | Deliverable | Runs where | Rough effort (estimate) |
|---|---|---|---|
| WP-0 | C1 frozen as experiment 001's baseline; rollback plan; host-selection telemetry | laptop | 1 h |
| WP-A | Window-width rule over K and N, from real embeddings | laptop (Claude may run it) | 4–6 h |
| WP-B | Three new arms, device selection, telemetry file, job C4 | JARVIS build; 👤 jobs | 12–20 h |
| WP-C | Query mode: real corpora on the GPU, every query clocked from upload to its K IDs, answers written and checked against the oracle, job C5 twice | 👤 jobs | 8–12 h; +4–6 h for the ada-002 set (D5 B) |
| WP-D | One figure (three panels) and one table: HNSW, IVF and the GPU arms in our metric and on ANN-Benchmarks' axes | laptop, from recorded files | 4–6 h after Task 009; +8–12 h if cuVS Bench is adopted (D8) |
| WP-E | Records × questions map: a model map now, the measured map from job C6 | laptop now; a follow-on task for C6 | 4 h now; 20–30 h in the follow-on task |

### 0.4 What the recorded data already says

**At one query (C1: job 1203713, node g011, commit `f574f18`, 60 timed repetitions per row).**
Medians in ms. The GPU columns are the `resident` scope (kernel plus copying N scores back) and do
not include picking the top 10 from those N scores, which no arm times today.

| N | CPU 16 thr fp32 | CPU 16 thr int8 | GPU fp32 | GPU int8 |
|---|---|---|---|---|
| 10^2 | 0.0046 | 0.0048 | 0.0181 | 0.0176 |
| 10^3 | 0.0154 | 0.0120 | 0.0178 | 0.0178 |
| 10^4 | 0.220 | 0.084 | 0.038 | 0.026 |
| 10^5 | 4.75 | 1.36 | 0.225 | 0.112 |
| 3×10^5 | 22.1 | 7.14 | 0.625 | 0.293 |
| 10^6 | 47.7 | 13.9 | 2.017 | 0.914 |
| 3×10^6 | 143.0 | 41.9 | 5.98 | 2.69 |

So, with the data already on the GPU, the GPU passes 16 CPU threads between 10^3 and 10^4 records
at one query. In the `streamed` scope (corpus copied per query) it loses at every N, as H2
predicted. WP-E fills in the points between and adds Q > 1.

**Host selection (C1, `two_stage`, medians in ms per run; full table in
`docs/experiments/001_device_selection/notes.md`).**

| N | W | run | kernel1 | d2h | select | gather | h2d2 | rescore | d2h2 | total |
|---|---|---|---|---|---|---|---|---|---|---|
| 10^6 | 12 | a, b | 0.822 | 0.088–0.093 | 10.20 | 0.004 | 0.015 | 0.008 | 0.011 | 11.17 |
| 10^6 | 38 | a | 0.822 | 0.088 | 10.22 | 0.015 | 0.020 | 0.008 | 0.010 | 11.20 |
| 10^6 | 38 | b | 0.826 | 0.095 | **25.61** | 0.032 | 0.025 | 0.013 | 0.013 | **26.62** |
| 10^6 | 101 | a, b | 0.822 | 0.088–0.091 | 10.20–10.21 | 0.039 | 0.031 | 0.008 | 0.010 | 11.22 |
| 3×10^6 | 101 | a, b | 2.450 | 0.234 | 19.66–19.70 | 0.061 | 0.034 | 0.010 | 0.012 | 22.48–22.52 |

At 10^6 and W = 101, selection handling (d2h + select + gather + h2d2) is 10.37 ms, 92% of the
total. C1's two runs agree everywhere on the GPU side, but not always on the host side: in run b, at
W = 38 and at W = 100,000, the host selection took 2.5 times as long as in run a, and at 100,000 the
host gather doubled too. Same binary, data and node. Pooling the runs (an earlier draft of this table
did, giving 17.8 ms at W = 38) describes neither run.

**Window widths (offline study, `results/offline/window_rows1000000_chosen_summary.csv`, 10^6 rows,
ε = 6.99×10^-4, 8-bit global code, 1,000 queries).**

| K | W_cert median | p99 | max | median/K | max/K | w_needed max |
|---|---|---|---|---|---|---|
| 10 | 31 | 83 | 94 | 3.1 | 9.4 | 12 |
| 100 | 331.5 | 637 | 765 | 3.3 | 7.7 | 107 |

The median ratio is about the same at K = 10 and K = 100. The worst ratio falls as K grows. Both fit
the model already registered in `midterm_predictions.md` §5: with an exponential score tail of slope
λ, the band of width 2δ below the K-th score holds K·(e^{2δλ} − 1) rows, so W_cert ≈ K·e^{2δλ}. With
the measured median λ = 27.0 and median δ = 0.0216 this gives 32 at K = 10 (observed 31) and 321 at
K = 100 (observed 331.5). The ratio r = e^{2δλ} depends on the query (through δ and λ), on ε, and
weakly on N, but not on K. The author's 9.5·K is the worst query's ratio at K = 10.

On the benchmark's synthetic data the certified window is wide: 66 rows at N = 100, 294 at 1,000 and
777 at 4,097 (`jobs/logs/validate-1193834.out`). Random vectors crowd their scores, so synthetic data
says nothing about real window widths. That is why WP-C runs the real corpus on the GPU.

**What C1's GPU rows cannot show** (benchmark search record §6). They cannot go on a recall-against-
time chart as they stand. No GPU arm has returned IDs for a real query: the data is synthetic and
one query is repeated (`generate_inputs` in `main.cpp`). `gpu_warp`'s clock stops at the scores, and its top 10
is computed outside the clock. The query is on the device before the clock starts, and the sweep's N
is 10^6, not a benchmark's 990,000. None of this makes C1 wrong; its scopes are the spec's. But until
WP-C exists, the GPU's place at "every answer exact" rests on validation, not on a measured run, and
any caption must say so.

**A guarantee and a capacity are different things.** Every query's certified window is exact by
proof (§22): no row below c_(K) − 2δ can be in the exact top K. A fixed size such as 95 is never a
guarantee. It is how much room to reserve so the pipeline seldom needs a second pass. The design
here gets correctness from the certificate on every query and speed from the capacity X: the GPU
counts the certified window, and if the count exceeds X, the host runs a second rescore pass for
the rest. WP-A turns "how big must X be" into a rule with a stated fallback rate.

### 0.5 IWBDR-6 fast path (2026-10-28, on the author's instruction)

**Goal.** Before the IWBDR-6 text freeze, a measured whole-query time (query in, K IDs out) for the
device pipeline on the 1,000 real queries HNSW and IVF answered in job C3, on the node type C3 times
them on, with every answer checked against the oracle. That is the wall-time comparison the author
asked for, measured rather than composed.

**In (one job, C4):**
- WP-B's three arms: `two_stage_gpu_res` (FP32 rows on the device, expected fastest),
  `two_stage_gpu` (zero-copy from pinned host memory) and `gpu_warp_topk` (FP32 scan plus top K on
  the device). Certified mode with capacity X = 101, chosen from the offline maximum of 94 at 10^6
  (section 0.4), not from WP-A, which continues on the laptop. The host fallback pass stays, timed.
- Selection by D2 A (radix select, then compaction); the D2 B cut rule (CUB sort) if it slips.
- Part 1, synthetic, for Q1's phase bars: N ∈ {10^5, 10^6, 3×10^6}, W = 101 only, the frozen
  `two_stage` and `gpu_warp` fp32 and int8 re-measured in the same job beside the three new arms.
- Part 2, real (minimal WP-C): our corpus only (999,000 rows), the 1,000 held-out queries, R = 30,
  each query clocked from the prescale to K IDs on the host; answers written and checked by
  `check_answers.py` on the laptop. One run.
- Spec changes C16 and C17 as amendments to spec v4 (they were reserved for spec v5); predictions
  H11, H12 (one run now; its second run stays with the final) and a new clause against HNSW,
  committed before C4. The author sets every threshold.

**Hardware record (the author, 2026-10-28 06:40: "as long as you document what architecture the run
was executed on, so we can draw conclusion based on various hardware we didnt run it on later in the
article").** C4 may run on either H100 partition (`--partition=gpu-h100sxm,gpu-h100`: H100 SXM or
H100 NVL), and every run records what it ran on: GPU model, SM count, memory size, memory clock and
bus width (theoretical bandwidth), PCIe link generation and width, power limit, CPU model, driver and
CUDA versions, in the run header and the job log. Every C4 run also runs `--calibrate` (launch
constant, pinned copy rates, measured read bandwidth) into its own calibration file, so the bytes
model can carry the measured phase times to hardware that was not run, and the paper labels each
number with the GPU it came from.

**Out (still the final's):** the fixed-W sweep {12, 38, 1,000}, the second C5 run on another node,
`nsys`, the ada-002 set (D5 B), cuVS Bench (D8 B), WP-E, the window rule's capacity default.

**Expected, not measured (estimates for planning only; nothing here enters the paper).** At 10^6:
`two_stage_gpu_res` about 0.9 to 1.0 ms per query (C1's int8 scan is 0.822 ms; selection about
0.03 to 0.1 ms; rescore, copies and the query upload about 0.03 ms); `gpu_warp_topk` about 2.1 ms.
Beside C3b's preliminary HNSW: about 20% of queries wrong at 1 ms (efSearch 200), and 1.8% wrong at
its most accurate setting, 24.5 ms (efSearch 5,120). The comparison is one H100 against one CPU core,
and the paper says so.

**Timeline and cut rule.** Drafts of C16, C17 and the predictions first (the author commits them);
then Phases 3 and 4 of section 11 compressed; build on the login node; validation on a GPU before
`measurement-auditor` and C4. Every H100 on JARVIS was allocated on 2026-10-28 06:00, so the queue,
not the code, is the main risk. If C4 has not run by 2026-10-30 12:00 EDT, the IWBDR-6 paper reports
the quality result only and names device selection as work in progress, with no number.

---

## 1. Task Overview

### Task Title

Build the GPU selection pipeline and its use-case map.

### Goal Statement

After this task the benchmark has a complete GPU pipeline for one query: 8-bit scan, selection on
the GPU, exact FP32 rescoring of the certified window, and the final top K, with only kilobytes
crossing PCIe. It has been measured beside the frozen host-selection pipeline in one job, has
returned the oracle's top 10 for every one of 1,000 real queries in every repetition on two nodes,
and has been placed against HNSW and IVF by time and wrong answers. The task also delivers a rule
for the window size as a function of K, and a map of records × questions that says where the GPU
approach pays off and where it does not.

Not in scope: an index algorithm on the GPU; tuning HNSW or IVF; multi-node MPI (the final's
separate requirement, beyond one device); retrieval quality with relevance judgements; changing any
arm C1 measured.

---

## 2. Strategic Analysis & Solution Options

### D1. Where the rescore reads its FP32 rows

- **A. Pinned host memory, read by the kernel over PCIe (zero-copy) (recommended as the primary
  arm).** Only the 8-bit codes live on the GPU, which keeps the capacity advantage the paper claims
  for the codes (four times as many rows per device). At W = 101 the kernel reads 620 KB over PCIe:
  about 11 µs at C1's measured pinned copy rate if bandwidth-bound. It is likely latency-bound
  instead, and 10 to 30 µs is my estimate.
- **B. A second, FP32 copy of the corpus on the GPU (recommended as an ablation arm).** Fastest
  (the rows sit in HBM), but the device then holds 7.7 GB per 10^6 rows instead of 1.5 GB, which
  gives up the capacity argument. It is the same kernel with a different base pointer, so it costs
  almost nothing to add.
- **C. Host gather and copy, as today.** Needs the window's rows on the host, so one extra round
  trip. It is what the frozen arm does.

### D2. How the GPU selects

- **A. Radix select, then compaction (recommended).** Map each float to an order-preserving
  unsigned key. Find the r-th largest key with 3 or 4 histogram passes over the N scores (r = K for
  the certified window, r = W for a fixed window). Then one pass writes every row at or above the
  threshold to a list through one atomic per warp. It handles any r, so the same kernels serve the
  certified mode, the fixed widths C1 used (12, 38, 101, 1,000) and the FP32 scan's top K.
  It is about 5 or 6 launches, roughly 25 to 50 µs at 10^6 (my estimate: the launch constant is
  4.67 µs and each pass reads 4 MB).
- **B. CUB full sort (`cub::DeviceRadixSort::SortPairsDescending`, ships with the toolkit).** It is
  the least code, but it sorts all N rows to find 10, which I estimate at 0.1 to 0.2 ms at 10^6.
  It is the cut-rule fallback if A slips.
- **C. Per-block top K, then a merge.** Fast for K ≤ 32 but it cannot select a fixed W of 101 or
  1,000, so it serves only one mode. Rejected.

### D3. How the selection phase is timed

`CLAUDE.md` gives every kernel its own event pair. Selection is one phase of several launches.
**Recommended:** record an event before the first selection launch and after each one. The span from
first to last goes to `kernel2_ms` in the results CSV as one phase, and every launch's own interval
goes to a new telemetry file (section 9), one row per launch per repetition. The run header states
the launch count, the way `batch_m` states M today. 👤 One `nsys` run at 10^6 cross-checks the
breakdown.

### D4. Data for the zero-error proof

- **A. The real 10^6 corpus on the GPU (recommended).** The only way to test exactness at real
  window widths and on the queries HNSW and IVF answered. Spec v2 §20 deferred "the real 1M set on
  the device" to the final, which this is.
- **B. Synthetic data only.** The certified window there is hundreds of rows at N = 4,097 and grows
  with N, so it neither tests the real case nor times it.

### D5. How many queries the proof uses

- **A. The 1,000 held-out queries, R = 30 repetitions each, on two nodes (recommended minimum).**
  One mismatch refutes. With zero mismatches, the rule of three puts a per-query failure rate for
  the implementation below 0.3% at 95% confidence. The method itself is exact by proof, so this is
  a test of the code, not of the theorem.
- **B. A plus ANN-Benchmarks' DBpedia set: the same 1,000,000 documents embedded with ada-002
  (recommended if time allows).** Checked by script, not taken from a card: the `_id`s of
  `KShivendu/dbpedia-entities-openai-1M` and of our corpus are the same 1,000,000, in a different
  row order, so rows join by `_id`, never by position (benchmark search record §2). ANN-Benchmarks
  splits it into 990,000 corpus rows and 10,000 held-out queries
  (`train_test_split(test_size=10_000, random_state=42)` in its `datasets.py`). It hosts no file for
  this set, so we rebuild the split and compute our own FP64 oracle. This brings three gains. The
  zero-error test gains 10,000 held-out queries (rule-of-three bound 0.03%). The window rule of WP-A
  gets a second embedding model of the same documents, which tests whether it transfers. And WP-D
  can draw its panel B on the dataset Katz's published pgvector curve uses. The costs: a second ε by
  the registered rule (`midterm_predictions.md` §6), a second oracle on the laptop, and 5.7 GB more
  to push to JARVIS.
- **C. A plus 10,000 of our corpus rows used as queries (not recommended).** Same bound as B, but
  each query is its own top-1 match unless excluded, and these are the easiest in-distribution
  queries there are. B gives held-out queries for the same count.

### D6. Many questions at once (WP-E, measured in a follow-on task)

- **A. A loop of single queries.** No new kernel. Time grows as Q × one query. It is the
  baseline every batched arm must beat.
- **B. A tiled kernel: 8-bit codes against a tile of FP32 queries in shared memory.** Each code is
  read once per tile instead of once per query, and the §22 bound is unchanged because the queries
  stay FP32. Shared-memory tiling is a technique the course teaches. This is the "tiled kernel"
  spec v2 §20 deferred.
- **C. cuBLAS SGEMM for the FP32 scan (library ceiling).** The fastest FP32 scan that exists. The
  8-bit tensor-core path would need an 8-bit query, which changes the bound, so it stays out.
- **Recommended:** A + B + C, with batched selection (one radix select per query, blocks split
  among queries). CPU side: `cpu_simd_omp` with a blocked loop over Q queries, still the only
  speedup denominator. HNSW and IVF side: Task 009's option D, with the core count stated
  explicitly. ANN-Benchmarks forbids threads, but FAISS's batch search spreads queries over OpenMP
  threads, so the default can't be left implicit. Proposed: the same 16 cores on the GPU's NUMA node
  that `cpu_simd_omp`'s 16-thread arm gets.
- **Batch conventions, both reported.** Batch latency (the whole call), and time per query = batch
  time / Q, which is ANN-Benchmarks' `--batch` convention. For the published settings: NVIDIA's
  cuVS blog measured offline throughput with batches of 10,000, and VIBE runs GPU methods with all of
  its queries in one batch. This comes from the benchmark search session's closing notes, which were
  lightly researched and are not in its README. Re-open the sources before relying on them.

### D7. Spec changes (Phase 1)

| Change | Type | What it does |
|---|---|---|
| C15 | 🟡 additive | H10, the window rule (WP-A): K and N grid of the window study, the per-query model. Drafted 2026-10-27 in `spec_v4_delta.md` beside Task 009's C14 |
| C16 | 🟡 additive | Device-side selection into scope: arms `two_stage_gpu`, `two_stage_gpu_res`, `gpu_warp_topk`; §17 meanings of the CSV columns for them; the telemetry file |
| C17 | 🟡 additive | Real corpora on the device (`--data real`: ours, and the ada-002 set if D5 B), the per-query clock, answers files, the oracle check |
| C18 | 🟡 additive | Query batches, the tiled kernel and the cuBLAS ceiling (WP-E, follow-on task) |
| C19 | 🟡 additive | N = 10^7 on one device (WP-E) |
| C20 | 🟡 additive | Only if D8 B: cuVS Bench as an outside cross-check (CPU HNSW, exact GPU library scans at batch 1) in its own labelled file, never in our schema; CAGRA only if the author asks for a GPU-index row |

### D8. Who times the indexes, and the library ceiling

- **A. Task 009's own FAISS module, under this project's measurement rules (recommended for every
  number a verdict rests on).** It uses a monotonic clock (`perf_counter_ns`), a warmup, one row per timed
  search, a median with an interval, accuracy from the same build, and one pinned core on the GPU's
  NUMA node.
- **B. cuVS Bench (NVIDIA RAPIDS), the harness the benchmark search recommends (§5).** It is the
  only maintained harness that runs CPU HNSW (`hnswlib`, `faiss_cpu_hnsw_flat`), exact GPU library
  scans (`cuvs_brute_force`, `faiss_gpu_flat`) and a GPU index (`cuvs_cagra`) on one node, one
  dataset and one timer. Batch 1 in latency mode is one core and one query: `hnswlib`'s
  `num_threads` defaults to 1, and FAISS on the CPU needs `OMP_NUM_THREADS=1`. It reads our corpus
  as `.fbin` plus `groundtruth.neighbors.ibin` and a YAML file. But its timer fails our invariants:
  `high_resolution_clock`, a mean over iterations, no explicit warmup. Its recall is a mean by row
  identity, so the per-query miss count must come from our own untimed FAISS pass. Its brute force
  is FP32 only (no int8) and keeps the top 10 on the device. Install is conda (rapidsai,
  conda-forge) or JARVIS's `apptainer/1.1.9`, a CUDA 12.x or 13.0 build for driver 580.82.07. Four
  questions are open: whether `--benchmark_repetitions` passes through, whether per-query neighbours
  can be exported, whether Google Benchmark's trial runs act as a warmup, and whether conda works on
  JARVIS.
- **Recommended: A for the verdicts, and B as a labelled cross-check if the author wants it.** B
  adds two things A cannot. First, a library ceiling for `gpu_warp_topk`: `cuvs_brute_force` at
  batch 1 is a scan plus a top 10 kept on the device, the same work as `gpu_warp_topk` without its
  copy of K rows. Second, a C++ check that Python adds nothing material to Task 009's HNSW times.
  Its output goes to its own file kind with its own reader, every label says "cuVS Bench's
  measurement", and B starts with a spike on JARVIS that answers the four open questions before
  anything depends on it.

### Recommendation & Rationale

D1 A with B as an ablation; D2 A with B as the fallback; D3 as described; D4 A; D5 A, and B if time
allows; D6 deferred to a follow-on task, with this task fixing its questions, grid and chart; D7 as
listed; D8 A, with B as an optional cross-check. This set answers Q1 to Q4 with measurements in this
task and Q5 to Q6 with a model now and measurements in the follow-on task. It changes no arm C1
measured, so the midterm's numbers stay as recorded.

### Decision Request

The author chooses on D1, D5, D6 and D8 (the rest follow the spec), approves the arm names, and
decides whether WP-E's measurement becomes its own task.

---

## 3. Project Analysis & Current State

### Technology & Architecture

- `src/gpu_warp.cu`: `WarpScanner` owns the device rows, query and score buffers and three event
  pairs; `warp_score_int8_kernel` and `warp_score_fp32_kernel` are frozen after C0.
- `src/two_stage.cpp`: host-only; drives two `WarpScanner`s; `select_window()` uses
  `std::nth_element` and `std::partition` over an index array of N entries refilled each repetition.
- `include/kernels.h`: `TwoStageJob`, `TwoStageView`, `run_two_stage()`; `PinnedBuffer` over
  `cudaMallocHost`.
- `src/main.cpp`: `kResultsHeader` (spec v2 §17), `Impl` enum, `run_two_stage_arm()`,
  `certified_delta()`, the validate path (`two_stage certified window`, `… eps/20 (exceptions)`,
  `… fixed window`).
- `analysis/study_window.py`: W_cert, W_cert counted, w_needed, the registered tail slopes
  (`TAIL_FACTOR = 20`), K ∈ {10, 100}; `analysis/oracle.py`; `analysis/study_ann.py` (H8 tie rule,
  `score_hit`); `analysis/ann_faiss.py`; `analysis/config.py` (`IMPLS`, `ANN_*`).
- Skills: `jarvis-sync` (push, build, pull; never submits), `results-ingest`.

### Current State

C0, C1 and C2 have run; their files are immutable records. No arm selects on the GPU, no arm runs
real embeddings on the GPU, and no arm times the top-K pick after a full scan.

### Existing Utilities Analysis

Reuse, never duplicate: `WarpScanner` for K1 (so the scan kernel is byte-identical to C1's);
`sz8_apply_side_list` as the host reference for the device correction; `select_window` as the host
reference for the device window (same set, row for row); `certified_delta`; `study_window.py`'s
per-query machinery for WP-A; `score_hit` and the oracle files for WP-C; Task 009's FAISS timing
module for WP-D; `analysis/data_real.py`'s download, shard and manifest code for the ada-002 set;
the benchmark search record §6 as the specification of the per-query clock, and its §5 for cuVS
Bench. The rescore kernel's body copies `warp_score_fp32_kernel`'s arithmetic line for line
into the new file, because the frozen kernel may not be refactored into a shared device function.

---

## 4. Context & Problem Definition

### Problem Statement

The 8-bit pipeline reads a quarter of the bytes of the FP32 scan but takes 11.2 ms against 2.02 ms,
because 92% of its time is selection on the host. The midterm chose host selection to save author
time and expected it to cost 0.1 to 1 ms (`docs/research/2026-10-04_midterm_debate/40_verdict.md`,
"Questions nobody answered adequately"). It cost 10.2 ms. The window it needs is set by a bound, but the project has no
rule for reserving room for it, no end-to-end test on real data on the GPU, no timed comparison
with the indexes on one machine, and no statement of when the GPU approach is the wrong tool.

### Success Criteria

- [x] **WP-0.** `docs/experiments/001_device_selection/` holds `rollback.md` (status `planned`,
  `baseline_commit: f574f18`), `baseline.csv` extracted by script from the C1 files (not typed), and
  `notes.md` with the host-selection telemetry of section 0.4. No file in `results/` is touched.
  ✓ 2026-10-27 (Phase 0; `make_baseline.py` writes `baseline.csv` and `baseline_summary.csv`).
- [x] **WP-A.** For K ∈ {1, 2, 5, 10, 20, 50, 100} and N ∈ {10^4, 10^5, 10^6}: per-query W_cert,
  w_needed, δ_q, λ_q and the model K·e^{2δ_qλ_q}; the quantiles of W_cert/K; the capacity X needed
  for a fallback rate of at most 1%, 0.1% and zero in the sample; and a verdict on H10.
  ✓ 2026-10-28: `results/offline/window_rule_rows*` (columns `capacity_0.01`, `capacity_0.001`,
  `capacity_0`, rounded up to a multiple of 32); H10 holds (Phase 2.2).
- [ ] **WP-B.** `--validate` passes for the three new arms at N ∈ {100, 1,000, 4,097} and at every
  timed point. The device window equals the host window row for row in the fixed and certified
  modes, with and without exceptions. A forced fallback (X = K) returns the same answer.
  `compute-sanitizer` (memcheck, racecheck, synccheck) is clean. Zero build warnings.
- [ ] **WP-B.** Job C4 (👤) re-measures `two_stage`, `gpu_warp` fp32 and int8 at C1's points and
  the new arms beside them. Every re-measured C1 median is within the criterion of `rollback.md`
  (proposed: 5% at each point), or the difference is explained before any new number is read.
- [ ] **WP-C.** Job C5 (👤), run twice on different nodes: every one of the 1,000 queries returns the
  oracle's top 10 under H8's tie rule in every repetition. Each query's answer hash is the same in
  every repetition, and the two runs' answer files match bit for bit. Every query's `total_ms`
  covers the prescale through the K IDs on the host. If D5 B, the same holds for the ada-002 set's
  10,000 held-out queries. H12's verdict is recorded.
- [ ] **WP-D.** One figure in three panels and one table, all on one `gpu-h100sxm` node: HNSW
  (efSearch grid of section 6), IVF (nprobe grid) and the GPU arms. Panel B is in ANN-Benchmarks'
  own axes, panel C in H8's registered metric, and both come from the same returned IDs. Built from
  recorded files only. Every label says which machine and which harness produced the number, and no
  published time from another machine sits on a time axis.
- [ ] **WP-E.** A model map over N ∈ {10^2 … 10^7} × Q ∈ {1, 10, 100, 1,000}, computed from C1's
  calibration file and labelled "model", with C1's and C4's measured Q = 1 points on it. The design
  of job C6 is written into a follow-on task (or into this task's Phase 8 if the author keeps it here).
- [ ] Spec changes and every prediction are committed before the job they judge, and `git log`
  shows it. No threshold changes after its data is seen.
- [ ] `measurement-auditor` has reviewed every job script and the changed sources before the author
  submits, and every finding is fixed or answered.
- [ ] `ruff` and strict `mypy` clean. `make_results_tex --check` lists no undefined key the final
  paper uses.

---

## 5. Development Mode Context

- Final-project work. The midterm results and the midterm paper are frozen records.
- After C0 no kernel changes except to fix a correctness bug. This task adds kernels in a new
  translation unit and changes no existing kernel. `WarpScanner` gains one accessor and nothing else.
- Until job C4 reproduces C1's medians within the criterion, nothing new is interpreted.
- The shared working tree has another session's uncommitted changes. Phase 0 checks that `src/`,
  `include/`, `Makefile` and `jobs/` are clean before any code edit, and no step switches branch or
  stashes.

---

## 6. Technical Requirements

### WP-A: window rule (offline, laptop)

- **Module.** A new mode `rule` in `analysis/study_window.py`, or a new
  `analysis/study_window_rule.py` that imports its per-query functions. Output under
  `results/offline/`: `window_rule_rows<N>.csv` (one row per K and query) and
  `window_rule_rows<N>_summary.csv`. The module never overwrites a file.
- **Grid.** K ∈ {1, 2, 5, 10, 20, 50, 100}; N ∈ {10^4, 10^5, 10^6} nominal; the 8-bit global code
  at the committed ε (range fit, 6.99×10^-4); the per-dimension variant as a second row.
- **Per query and K.** δ_q = ε‖q‖₁; c_(K); W_cert; W_cert counted (exception rows always rescored);
  w_needed; λ_q by the registered procedure (`midterm_predictions.md` §5 step 1: slope of ln(rank)
  on score over ranks K to 20·K of the exact scores); the model W_model = K·e^{2δ_qλ_q}; the ratio
  W_cert/K.
- **Queries.** The 1,000 held-out queries of our corpus.
- **Second embedding (if D5 B).** The ada-002 set: 990,000 rows and 10,000 held-out queries,
  ANN-Benchmarks' split rebuilt exactly and checked against its `datasets.py`, sharded with the
  manifest and hash conventions of `analysis/data_real.py` under a separate directory. ε is chosen by
  the registered rule (`midterm_predictions.md` §6) on its own 10^5 slice. The exact top 100 comes
  from `analysis/oracle.py`, cached under `results/offline/` with the corpus named in the file. The
  rule is fitted on our set and then checked on this one: that is the transfer test.
- **Summary.** Per N and K: median, p90, p99 and max of W_cert and of W_cert/K; the smallest
  capacity X (rounded up to a multiple of 32, one warp per row) with fallback rate ≤ 1%, ≤ 0.1% and
  zero in the sample, with its rule-of-three bound; the median and p90 of ln(W_cert/W_model).
- **Figure.** W_cert/K against K, one line per N, median and max bands, the model's prediction
  dotted. Saved as a PDF under the final paper's figures, through `plot_paper.py` and the
  style file.
- **The rule this produces.** In the form W ≈ K·e^{2δλ}, with δ known at query time and λ measured
  once per corpus, and as a capacity table X(K, N) for a chosen fallback rate. Both are reported.
  Neither is a guarantee; the certificate is.

### WP-B: device pipeline (three new arms)

- **`two_stage_gpu`.** The pipeline of section 0.2. K1 through `WarpScanner` (int8), unchanged.
  K2 and K3 in `src/two_stage_gpu.cu`. FP32 rows read zero-copy from the pinned corpus through the
  device pointer that `cudaHostGetDevicePointer` returns. The arm checks `unifiedAddressing` and
  exits loudly if zero-copy is unavailable (no silent fallback).
- **`two_stage_gpu_res`.** The same with an FP32 copy of the corpus on the GPU, uploaded once,
  untimed, like the codes.
- **`gpu_warp_topk`.** `gpu_warp` fp32 over N, then the same selection with r = K on the FP32
  scores, then K rows and scores back. The FP32 scan's time with its top-K pick, so the comparison
  with the pipelines is end to end.
- **Modes.** `--window W` fixed: radix select r = W, then every row strictly above the W-th score,
  then the rows equal to it in ascending row order until W. That is the set `select_window()`
  returns. `--window 0` certified: r = K, threshold c_(K) − 2δ, every row at or above it.
  `--capacity X` (certified only, default from WP-A): the rescore grid has X warps; a warp whose
  slot is at or beyond the device count exits (uniform per warp). If the count exceeds X, the host
  launches a second rescore for slots X to count−1 and copies them back. The fallback is timed in
  the same repetition and flagged in the telemetry.
- **Side list.** Uploaded once. A correction kernel adds q_d × residual to each exception row's
  coarse score in the host's order (`sz8_apply_side_list`) before the radix passes.
- **Final top K.** On the host over at most a few hundred exact scores, ties to the lower row, as in
  `two_stage.cpp`. Timed in `select_ms`.
- **Query upload.** `set_query` is timed in `h2d_ms` for the new arms, because it is per-query work.
  The frozen arm leaves it untimed; comparisons of selection handling exclude it.
- **Validation (in `--validate`).** At N ∈ {100, 1,000, 4,097}: device window equals host window
  row for row (fixed and certified, with the eps/20 exceptions case); final top K equals the
  oracle's under the existing predicates; forced fallback with X = K returns the same answer;
  `gpu_warp_topk` returns the oracle's top K; repeated runs return identical answers.

### WP-C: query mode on real corpora

This is the "query mode" of the benchmark search record §6: corpus and queries loaded from files
once in `main.cpp`, each query clocked from upload to its K IDs on the host, and the IDs written to a
side file. It changes the timing harness, not a kernel, so it falls under the rollback protocol of
experiment 001, spec change C17 and a job the author submits.

- **`--data real:<dir>`.** Reads a shard directory: `data/shards/` (ours), or the ada-002 set's
  directory if D5 B (FP32 `.npy` shards, `queries.npy`, `manifest.json`). The binary checks the
  manifest's hashes before use and stops on any mismatch. A minimal `.npy` reader accepts `<f4`,
  C order, 2-D only, and nothing else. N is the corpus's row count (999,000 for ours, 990,000 for
  the ada-002 set), never rounded to 10^6.
- **The clock.** Per query, `total_ms` runs from the start of the prescale (q', c0, δ) to the K rows
  and scores in host memory. It includes the query upload, every launch, the copy back and the host
  final top K. That is the unit ANN-Benchmarks (`time.time` around `algo.query`) and cuVS Bench
  (`search()` per batch of one) time, measured here with `steady_clock` and a warmup. The phase
  columns still split it.
- **Encoding.** The C++ encoder at the committed ε. It must reproduce the Python encoder's codes for
  the whole corpus: a Python helper writes the sha256 of the 10^6 codes and side list, the binary
  computes the same hash after encoding, and a mismatch stops the run.
- **Run.** For each query in order: warmup, then R timed repetitions (R = 30) of the certified
  `two_stage_gpu`, `two_stage_gpu_res` and `gpu_warp_topk`, and the frozen `two_stage` at its
  default certified window, all on byte-identical inputs.
- **Outputs.** The `c5real` and `c5ans` files of section 9.
- **Check (Python, laptop).** `analysis/check_answers.py` compares every answer with the corpus's
  oracle (`results/offline/oracle_rows1000000_top100.npz` for ours) under H8's tie rule
  (`study_ann.score_hit`), checks that each query's hash is the same over all R repetitions, and
  compares the two runs' answer files byte for byte. Writes `results/offline/answers_c5_check.csv`
  and a one-line verdict per corpus.

### WP-D: comparison with HNSW and IVF

- **Accuracy.** Task 008's registered 10^6 run (HNSW build A, IVF-Flat nlist 1,000), extended to the
  grids below by an untimed pass of the same builds.
- **Grids.** efSearch: the union of H8's grid {10, 20, 40, 80, 160, 320, 640}, ANN-Benchmarks'
  {10, 20, 40, 80, 120, 200, 400, 600, 800} and the efforts the window check needed {1,280, 2,560,
  5,120}, so our curve can be laid over published ones. nprobe: H8's {1 … 128} plus {256, 512,
  1,000}. At 1,000 of 1,000 lists, IVF-Flat scans everything, which gives the curve its exact end.
  Published IVF settings were not researched; that is noted as a gap, not filled.
- **Time.** By D8: Task 009's job C3 on one `gpu-h100sxm` core, its grid extended as above and to
  IVF-Flat. This is one addition to Task 009, to be made there when this task is approved. cuVS
  Bench rows are added only if D8 B is chosen, and labelled.
- **GPU.** C5's per-query rows on the same queries (`two_stage_gpu`, `two_stage_gpu_res`,
  `gpu_warp_topk`, the frozen `two_stage`).
- **The 8-bit arms on the chart.** No library has an int8 counterpart. cuVS Bench's brute force
  (`cuvs_gpu<T>`) accepts `float` or `double` only, and `faiss_gpu_flat` is FP32 too. So the 8-bit
  arms are compared with `gpu_warp_topk` and with the indexes, never with a library int8 scan. Their
  recall, on either metric, is measured on the FP32-rescored top 10 they return; coarse scores
  never reach the chart. Their point needs C5 even more than the FP32 scan's does: the FP32 scan's
  time does not depend on the data, while the pipeline's rescore cost and its exactness depend on the
  window, and the window depends on the data. C1's `two_stage` rows used a fixed `--window` on
  synthetic data.
- **What panel C shows that panel B hides.** In the window-check build (laptop, not a paper number),
  HNSW at efSearch 640 has a mean recall of 0.987, yet 105 of 1,000 queries (10.5%) have a wrong
  top 10 (`../research/2026-10-27_hnsw_window_check/data/summary_effort.csv`). The 8-bit arms'
  point in panel C is the share of queries exact, which the certificate predicts to be 1.000. Both
  points come from one JARVIS node in the paper.
- **Metrics, all from the same returned IDs and per-query rows.**
  - H8's registered metric: share of queries whose top 10 is exact under τ = 9.26e-5 (registered on
    2026-10-05 before any index was built, `midterm_predictions.md` lines 158 to 161).
  - ANN-Benchmarks' "k-nn" recall: per query, a returned row counts if its recomputed distance
    (1 − cosine) is at most the true 10th distance + 1e-3, averaged over queries. That tolerance is
    about ten times τ, so this recall reads at least as high as H8's.
  - ANN-Benchmarks' QPS: 1 / the smallest, over passes, of the mean per-query time in a pass. Our
    summary stays the median with its order-statistic interval. Both are derived in `analysis/`,
    never stored.
  - The 100 hardest queries (VIBE's view: lowest relative contrast) as a separate row of the table.
    That is the same point H8 makes, from an outside group. It sets up H9 for the final.
- **Figure** `results-N-exact-vs-index.pdf`, everything from one node type:
  - Panel A: the harness check against Katz's published recall (pgvector, m 16, efC 256, ef_search
    10 to 800, on the ada-002 set), as a table or one sentence. It needs the ada-002 set (D5 B) and
    Task 009's proposed harness-check line in C14. Accuracy only, never time: Katz used other
    machines, pgvector rather than FAISS, and states neither K nor the query set.
  - Panel B: ANN-Benchmarks' exact axes, k-nn recall against QPS. The exact GPU arms sit at
    recall 1.0, measured by C5.
  - Panel C: share of queries with an exact top 10 against median ms per query, with QPS on a
    right-hand axis. B and C differ only in x. Defence of C: p50 in ms is one of ANN-Benchmarks'
    own plot axes, H8's metric was registered first, and ANN-Benchmarks stores per-query recall but
    plots only its mean.
- **Table.** Per method and effort: median ms with its 95% interval, p99 over queries, QPS, k-nn
  recall, share exact, share exact on the 100 hardest.
- **Captions and threats a reviewer will raise.** Changed axes are not comparable with a published
  chart, which is why panel B exists. Times from other machines never appear. The held-out queries are
  the easy in-distribution case, and VIBE finds every method slows down on out-of-distribution
  queries (OOD queries are deferred). One query at a time undersells both the GPU and HNSW, so the
  scope statement points to WP-E. ANN-Benchmarks' tolerance is looser than ours.

### WP-E: records × questions map

- **Now (laptop).** `analysis/predict_usecase.py`: for each arm, time per query as launches × the
  launch constant + max(bytes moved / bandwidth, operations / rate) + selection, from C1's
  calibration file (`2026-10-15_211139_c1cal_h100.csv`). The arithmetic rate is calibrated by the
  binary in C6, not assumed. Until then the map draws Q = 1 only and labels the Q > 1 lines as
  bytes-model bounds. Measured C1 and C4 points are drawn over the model. Output: a figure of time
  per query against N with one panel per Q, and a crossover table: the N above which each GPU arm
  beats 16 CPU threads, per Q.
- **Job C6 (follow-on task).** N ∈ {10^2, 10^3, 3×10^3, 10^4, 3×10^4, 10^5, 3×10^5, 10^6, 3×10^6, 10^7}
  × Q ∈ {1, 10, 100, 1,000}, K = 10, both scopes. N = 10^7 is synthetic and generated on the device
  (`gpu_shard`'s device-fill path). Its FP32 host copy needs 61 GB pinned, within g011's 503 GB
  with `--mem=160G`. HNSW and IVF appear at real-data N only (10^4, 10^5, 10^6), never on synthetic
  vectors. At Q > 1 they run on the cores D6 states, and every Q > 1 point reports both the batch
  latency and the time per query.

### Non-Functional

- Same `$(NVCCFLAGS)` for the new `.cu` (Makefile object list); no `-G`; no `--use_fast_math`.
- Every CUDA call in `CUDA_CHECK`; `cudaGetLastError()` and a synchronize after every launch in the
  validate path; every allocation freed on every exit path.
- Jobs bind to the GPU's NUMA node exactly as `jobs/c1_sweep.sbatch` does.

### Technical Constraints

- The results schema of spec v2 §17 is frozen: the new arms reuse its columns with the meanings in
  section 9, and everything else goes to new file kinds.
- `CLAUDE.md` lets Claude submit only Task 005's validate job. This task's validate runs are 👤 unless
  the author extends that exception to this task in writing at approval (then a "Deviation from Who
  runs what" block is added here).
- `update_spec_workflow.md` wants a `spec-update/<date>` branch, which is blocked while another
  session has uncommitted work in the shared tree. As for Task 009, the commits go to `main` with the
  prefix `spec-v4 C15:` now and `spec-v5 C16:` … for the final, on the author's word.

---

## 7. Data & Memory Design

### Host/Device Data Layout (N = 10^6; × 10 at 10^7)

| Buffer | Where | Size at 10^6 | Arm |
|---|---|---|---|
| 8-bit codes | device | 1.54 GB | all pipeline arms |
| side list (row, dim, residual) | device + host | tens of entries | pipeline arms |
| FP32 corpus | pinned host | 6.14 GB | all; zero-copy source for `two_stage_gpu` |
| FP32 corpus copy | device | 6.14 GB | `two_stage_gpu_res`, `gpu_warp_topk` |
| coarse or FP32 scores | device | 4 MB | all |
| radix histograms | device | a few KB per pass | all new arms |
| window rows and exact scores | device | 8 MB (capacity N, so compaction can never overflow) | pipeline arms |
| output: count, X rows, X scores | pinned host | ≤ 8 KB at X = 512 | all new arms |

### Allocation Ownership Table

All device memory through `DeviceBuffer`, all pinned memory through `PinnedBuffer`, owned by one
`DeviceSelector` object per arm run (new, in `two_stage_gpu.cu`, host-safe interface in
`kernels.h`). Nothing is allocated inside a timed repetition.

### Transfer Plan

Per query: q' and q to the device (12 KB); count, rows and scores back (≤ 8 KB); for
`two_stage_gpu`, W × 6 KB read by the kernel over PCIe. Nothing else crosses the link.

### 🚨 Experiment Rollback-Plan Protocol

Phase 0. The change is additive (new arms, new file), but it touches `main.cpp`, `kernels.h`,
`gpu_warp.cu` (one accessor) and the Makefile, all of which every measured arm is built from. So C1
is the baseline, `rollback.md` names the files and commits, and job C4's re-measurement of C1's
arms is the "within noise" check.

---

## 8. Kernel & Host Code Design

### Code Placement

- `src/two_stage_gpu.cu` (new): kernels `sz8_correct_kernel`, `radix_histogram_kernel`,
  `radix_choose_kernel` (or a last-block step), `compact_kernel`, `rescore_rows_fp32_kernel`; host
  class `DeviceSelector`; `run_two_stage_gpu()` and `run_gpu_warp_topk()`.
- `include/kernels.h`: host-safe declarations only (`TwoStageGpuJob`, `TopkJob`, a telemetry sink).
- `src/main.cpp`: three `Impl` values, flag parsing, dispatch, validate cases, CSV rows, the real-data
  mode (or a new `src/data_real.cpp` if it grows past a screen). No CUDA syntax.
- `src/gpu_warp.cu`: `void* WarpScanner::device_scores()`. No kernel change.
- `src/two_stage.cpp`: unchanged.

### Kernel Changes

- Rescore: one warp per window slot, eight per block, lane ℓ accumulates elements ℓ, ℓ+32, …,
  five `__shfl_down_sync` steps. That is `warp_score_fp32_kernel`'s arithmetic, so the scores equal
  `gpu_warp` fp32's for the same row bit for bit (a validate check). The row index is read from the
  window list, and the multiply widens as `(size_t)row * DIMS`.
- Radix: keys flipped so larger floats give larger unsigned keys; NaN is impossible because both
  stages check finiteness (as `two_stage.cpp` does in its priming pass). Barriers are never inside a
  divergent branch; shared histogram sizes come from one constant.
- Compaction: `__ballot_sync` and `__popc` per warp, one `atomicAdd` per warp. The list order
  varies from run to run, the set does not, and the final answer is sorted on the host, so the
  answer is deterministic.

### Host-Side Changes

As section 6. The fallback is a second launch of the same rescore kernel over the overflow slots.

### Benchmark Comparability Requirements

K1 is `WarpScanner::launch` itself. All arms of a job consume the same generated or loaded inputs,
encoded once in `main.cpp`. The new arms' rows sit in the same CSV as C1's arms.

---

## 9. CLI & Output Changes

> **As built for the IWBDR-6 fast path (2026-10-28): spec v4 §17 (job C4) and §18 are the authority,
> not the tables below.** The real-data mode is `--real <dir>` (with `--queries`, `--answers`,
> `--capacity`), not `--data real:`; there is no `--telemetry` file; the files are `c4real` and
> `c4ans` (`c4breal`, `c4bans` for the 1-GPU run), with `answer_hash` (FNV-1a 64) and a `violations`
> column, and no `delta` column; `select_ms` of the new arms holds the host prescale and the final top
> K; part 1 runs fixed W = 101 and part 2 certified mode with capacity 101. Section 8's bit-for-bit
> rescore check was not built: the rescore is checked with the lossless predicate against FP64 and
> the window against the host's, row for row.

### New CLI Flags (Task 005 §9 remains the vocabulary; unknown flags still fail)

| Flag | Applies to | Meaning |
|---|---|---|
| `--impl two_stage_gpu` / `two_stage_gpu_res` / `gpu_warp_topk` | new arms | section 6 |
| `--capacity X` | the two pipeline arms, `--window 0` | rescore grid size; default from WP-A |
| `--data synthetic` (default) / `real:<dir>` | all | WP-C |
| `--queries <count>` | `--data real` | first `count` queries in stored order; default all |
| `--telemetry <path>` | new arms | per-launch file; refuses an existing path |
| `--answers <path>` | `--data real` | answers file; refuses an existing path |

### Console Output Changes

One line per configuration with window width, fallback count, selection launches and the selection
span's median. For real data: queries done, mismatches so far (expected 0), hash stability.

### CSV Schema Changes

None to spec v2 §17. Column meanings for the new arms:

| Column | `two_stage_gpu`, `two_stage_gpu_res` | `gpu_warp_topk` |
|---|---|---|
| `h2d_ms` | query upload | query upload |
| `kernel1_ms` | int8 scan | fp32 scan |
| `kernel2_ms` | selection span (all its launches) | selection span |
| `d2h_ms` | 0.0 (no scores leave the device) | 0.0 |
| `select_ms` | host final top K over the window | host ordering of the K rows |
| `gather_ms`, `h2d2_ms` | 0.0 (the kernel reads the rows) | 0.0 |
| `rescore_ms` | rescore, fallback pass included | 0.0 |
| `d2h2_ms` | count, rows and scores back | K rows and scores back |
| `window_w` | rows rescored | 0 |

### New results files (immutable)

| File | One row per | Columns |
|---|---|---|
| `results/<stamp>_c4tel_h100.csv` | launch × repetition × configuration | `timestamp, git_commit, job_id, hostname, impl, n, k, window_w, capacity, rep, step, launch, ms` |
| `results/<stamp>_c5real_h100.csv` | query × repetition × arm | `timestamp, git_commit, job_id, hostname, gpu_name, corpus, impl, n, k, capacity, query, rep, window_w, fallback, kth_coarse, delta, threshold, h2d_ms, kernel1_ms, kernel2_ms, rescore_ms, d2h2_ms, select_ms, total_ms, answer_sha256` |
| `results/<stamp>_c5ans_h100.csv` | query × rank × arm (repetition 0) | `timestamp, git_commit, job_id, hostname, corpus, impl, query, rank, row, score` |
| `results/<stamp>_cuvsbench_h100.*` (only if D8 B) | as cuVS Bench writes it, kept unaltered, plus a sidecar with the harness version, build, config and our node's provenance | its own; read by its own reader, never converted to our schema |

`corpus` names the shard directory's manifest (for example `dbpedia-3large-1536` and
`dbpedia-ada002-1536`), and
`row` is that corpus's row index. Rows of the two corpora are related only through `_id`.

### 🚨 Output Contract Strategy

The three kinds get typed readers in `analysis/load_results.py` that fail fast on a missing column.
`config.IMPLS` gains the three names. `gpu_keys.py` gains the keys of WP-B, WP-C and WP-D under new
groups (`sel.`, `real.`, `cmp.`), and `make_results_tex.py` generates them.

---

## 10. Code Changes Overview

**`src/two_stage.cpp` today (unchanged by this task).** Steps 1 to 3 of every repetition:

```cpp
coarse_scan.launch(n, 1);
coarse_scan.download(coarse.get(), n);                 // 4 MB at 10^6
sz8_apply_side_list(coarse.get(), job.side, job.side_count, job.query);
const std::size_t w =
    select_window(coarse.get(), n, job.window, job.k, job.cert_delta, order);  // 10.2 ms
gather(w);                                             // host memcpy of W rows
rescore_scan.upload(staging.get(), w);
```

**`src/two_stage_gpu.cu` (new, outline).**

```cpp
coarse_scan.launch(n, 1);                              // same WarpScanner, same kernel
selector.select(coarse_scan.device_scores(), n, mode, k, delta, window, capacity);
    // events: correct | radix pass 1..P | compact   -> kernel2_ms span, telemetry rows
selector.rescore(rows_source, query, query_norm);      // capacity warps, slot >= count exits
selector.download();                                   // count, rows, scores
if (selector.count() > capacity) selector.rescore_overflow(...);   // fallback, flagged
final_top_k(selector.rows(), selector.scores(), selector.count(), k, top_k);   // host
```

**`include/kernels.h`.** New `TwoStageGpuJob { codes, rows_host, rows_device_copy, n, query,
query_norm, qscaled, c0, side, side_count, window, capacity, cert_delta, k, warmup, runs }`, a
`TelemetrySink`, and `run_two_stage_gpu()`, `run_gpu_warp_topk()`. `WarpScanner` gains
`void* device_scores();`.

**`Makefile`.**

```make
SRC_CU  = src/gpu_runtime.cu src/gpu_warp.cu src/gpu_tree.cu src/gpu_shard.cu src/calibrate.cu
# becomes
SRC_CU  = src/gpu_runtime.cu src/gpu_warp.cu src/gpu_tree.cu src/gpu_shard.cu src/calibrate.cu \
          src/two_stage_gpu.cu
```

**`analysis/config.py`.**

```python
IMPLS: Final[tuple[str, ...]] = (
    "cpu_oracle", "cpu_simd_omp", "gpu_warp", "two_stage", "gpu_shard", "gpu_tree",
# gains "two_stage_gpu", "two_stage_gpu_res", "gpu_warp_topk"
```

**New:** `jobs/c4_select_sweep.sbatch`, `jobs/c4_order_{a,b}.txt`, `jobs/c5_real.sbatch`,
`analysis/check_answers.py`, `analysis/predict_usecase.py`, the WP-A module, the figures; if D5 B,
the ada-002 source in `analysis/data_real.py` (download, split, shards, manifest); if D8 B, a cuVS
Bench reader and a converter from our shards and oracle to `.fbin` / `.ibin`.
**Modified:** `analysis/load_results.py`, `gpu_keys.py`, `make_results_tex.py`, `plot_paper.py`,
`docs/spec/` (delta, changelog, predictions), Task 006 §0.1, Task 009 (IVF timing note),
`CLAUDE.md` (arm list, out of scope), once the tree is quiet.

---

## 11. Implementation Plan

### Phase 0: Freeze the baseline (WP-0)

- [x] **0.1** `git status -- src include Makefile jobs` is clean; `git cat-file -e f574f18`. ✓ 2026-10-27
- [x] **0.2** ✓ 2026-10-27: `docs/experiments/001_device_selection/` with `rollback.md` (status
  `planned`), `make_baseline.py`, `baseline.csv` (3,060 rows), `baseline_summary.csv` (51 points ×
  2 runs, bands) and `notes.md`. Found while doing it: C1's two runs disagree on the host side at
  W = 38 and 100,000 (notes.md). As planned: `docs/experiments/001_device_selection/`: `rollback.md` (front matter `status:
  planned`, `baseline_commit: f574f18`, `applied_commits: []`; the files touched; the revert order;
  the "within noise" criterion per point, proposed at 5% of C1's median and stated as a number for
  each point); `baseline.csv` written by a short script from the two C1 files (the `two_stage`,
  `gpu_warp` and `cpu_simd_omp` rows at every N); `notes.md` with section 0.4's host-selection
  table, regenerated from `baseline.csv`.

### Phase 1: Spec changes and predictions

- [x] **1.1a** C15 drafted in `docs/spec/spec_v4_delta.md` and `spec_changelog.md` ✓ 2026-10-27. 👤 The author approves and commits `spec-v4 C15:`.
  ✓ 2026-10-27 19:06: C15 committed in `da45fdd`. For the fast path, C16 (device selection, with
  `kernel2_ms` as one span, a stated departure from one event pair per kernel) and C17 (the real
  corpus, shard hashes checked by the job script) were committed as amendments to spec v4 in
  `eb00091` (2026-10-28 08:12), before C4 was submitted.
- [ ] **1.1b** For the final: `spec_v5_delta.md` with C16 to C19, and C20 if D8 B (section 2, D7). Changelog entries. One commit each,
  prefixed `spec-v4 C<k>:`, on the author's word.
- [x] **1.2** Draft for `midterm_predictions.md` (the author sets every threshold and commits before
  the job it judges; proposals here):
  ✓ 2026-10-28 for the fast path. H10 was committed in `da45fdd` (2026-10-27 19:06), before WP-A ran
  (2026-10-28 08:19). H11, H12 and H14 were committed in `613dab2` (08:12), before C4 was
  submitted, with the author's thresholds (07:55). As registered:
  - H11: (a) selection span ≤ 0.1 ms; (b) whole query ≤ 1.2 × the int8 scan; (c) frozen
    `two_stage` ≥ 8 × `two_stage_gpu_res`.
  - H12: exact on every query and repetition, judged across C4's two runs instead of C5.
  - H14 (new, GPU against HNSW): (a) at least 10% of queries wrong for HNSW at the GPU's time;
    (b) HNSW's most accurate setting (efSearch 5,120) at least 10 × the GPU's time.
  - One run judges (rule 4 departure, approved): the whole-node run if it completes by 2026-10-30
    12:00 EDT, otherwise c4b.
  H13 stays with the follow-on task and C6.
  - **H10, window rule** (before WP-A runs at the new K): at N = 10^6, the median W_cert/K for every
    K in {5, 20, 50} is within 25% of its value at K = 10, and W_model predicts W_cert within a factor
    of 2 for at least 90% of queries. Written knowing the K = 10 and K = 100 summaries, and it says
    so.
    ✓ 2026-10-27 drafted as H10 in `docs/spec/midterm_predictions.md` §4, with its §9 entry. 👤 The
    author sets the thresholds and commits it before Phase 2.2 runs.
  - **H11, selection cost** (before C4): at N = 10^6 and W = 101, the selection span of
    `two_stage_gpu` has a median of at most 0.1 ms, and its total is at most 1.2 × the int8 scan
    kernel's median in the same job.
  - **H12, exactness and repeatability** (before C5): every query, every repetition, both runs,
    returns the oracle's top 10 under H8's tie rule, and the two runs' answer files are identical.
    Refuted by one mismatch.
  - **H13, use-case boundary** (before C6, in the follow-on task): the N above which the GPU exact pipeline
    beats 16 CPU threads, per Q, as the model predicts it.

### Phase 2: Window rule (WP-A, laptop; Claude may run it)

- [x] **2.1** The module, `config.py` constants, refusal to overwrite. ✓ 2026-10-28 (on the
  author's "proceed"): `analysis/study_window_rule.py` (new; reuses `study_window`'s exact pass,
  encoder and tail-slope fit), `config.WINDOW_RULE_*`. Tested at 10^4 into the scratchpad first.
- [x] **2.2** Run at 10^4, 10^5, 10^6; if D5 B, the 10,000-row oracle first. ✓ 2026-10-28:
  `results/offline/window_rule_rows{0010000,0100000,1000000}{,_summary}.csv` (1 min 40 s at 10^6);
  the exact top 100 matched the saved oracle at every size. **H10 holds at 10^6:** (a) median
  W_cert/K 3.00, 3.10, 3.25, 3.30 at K = 5, 10, 20, 50 (−3.2%, +4.8%, +6.5% against K = 10; band
  25%); (b) W_model within a factor of 2 of W_cert for 97.5% of the 1,000 queries at K = 10
  (threshold 90%). Largest W_cert/K at 10^6: 20 (K = 1), 9.4 (K = 10), 7.65 (K = 100); at 10^5 one
  query needed 13.6·K at K = 10 (a window of 136), above both the author's 9.5·K and a fixed 101,
  which is why the pipeline counts the certified window and keeps a fallback pass. Capacity at
  10^6, K = 10: 96 for zero fallbacks in the sample (fallback rate below 0.3% at 95%, rule of
  three), so C4's registered 101 needs no change.
- [x] **2.3** The figure and the capacity table; X(K = 10) becomes `--capacity`'s default.
  2026-10-28: the figure is drawn by `study_window_rule --figure PATH` (checked by eye; medians flat
  near 3 × K at every N, the model on top of them, the largest falling from about 20 × K to 6–8 × K);
  its paper copy and `rule.*` keys wait until the C4 keys work in `make_results_tex.py` and
  `plot_paper.py` is finished, to avoid two writers in those files.
  ✓ 2026-10-28, committed in `6a5c924`:
  - `study_window_rule.h10()` and the `H10` dataclass hold the verdict.
  - `make_results_tex.add_rule_keys` writes the `rule.*` keys: per N and K, ratio, ratiomax, wmed,
    wmax and model; the worst case at K = 10; capacity zero and 1%; the rule-of-three bound; and both
    H10 clauses with their verdicts.
  - `plot_paper.draw_rule_figure` writes `docs/paper/midterm/figures/results-7-window-rule.pdf`.
  - Capacity: X(K = 10) at 10^6 is 96 for zero fallbacks in the sample, which is ≤ 101. So
    `--capacity` keeps its default of 101, the value registered for C4.
  - 12:05: `results.tex` regenerated (216 → 546 keys; additions only, no existing key changed) and
    `results-4` and `results-7` drawn. Not committed yet; on disk for the IEEE session.
  - The author asked for the plain reading of the chart to go in the paper (memory
    `window-rule-findings-2026-10`); it was sent to the IEEE session with the key names.
- [ ] **2.4** If D5 B: download `KShivendu/dbpedia-entities-openai-1M`, rebuild ANN-Benchmarks' split,
  confirm the `_id` set equals ours again (the check was a one-off), shard it, choose its ε by the
  registered rule, compute its oracle, and run WP-A's rule on it as the transfer test.
- [x] **2.5** `ruff`, `mypy`. ✓ 2026-10-28: ruff check, ruff format and strict mypy clean on all
  25 files in `analysis/`; `make_results_tex --check` reports 0 undefined keys.

### Phase 3: Device pipeline (WP-B)

- [x] **3.1** `two_stage_gpu.cu` kernels and `DeviceSelector`; `kernels.h`; the accessor; Makefile.
  ✓ 2026-10-28 07:10: `src/two_stage_gpu.cu` (new; the host class is `GpuPipeline`, not
  `DeviceSelector`: one object per arm holds the scan, the selection buffers and the rescore, so the
  real mode can reuse it across 1,000 queries); `include/kernels.h` (`PipelineKind`,
  `PipelineSetup`, `PipelineAnswer`, `GpuPipeline`; hardware fields in `GpuInfo`);
  `src/gpu_warp.cu` (`device_scores()` only, no kernel change); `src/gpu_runtime.cu` (hardware
  fields); `include/data_gen.h` (`query_norm_once`, `query_l1_norm` visible to .cu files, bodies
  unchanged); Makefile (`SRC_CU`). Per-launch telemetry (D3's file) is cut from the fast path: the
  selection span is one event pair, `kernel2_ms`.
- [x] **3.2** The three arms in `main.cpp`; flags; console lines; CSV meanings in the header comment.
  ✓ 2026-10-28 07:10: `Impl` values, `--capacity` (default 101), `run_pipeline_arm`, run-header
  notes and the hardware record (SMs, clocks, bus width, peak bandwidth, L2).
- [x] **3.3** Validate cases of section 6. ✓ 2026-10-28 07:10: per N, for both device pipelines: the
  host's certified window row for row (at ε and ε/20), the oracle's top K, one answer per
  repetition, a forced fallback (capacity K) giving the same answer, the host's fixed window;
  `gpu_warp_topk` against the oracle.
- [x] **3.4** Single-file syntax checks on the Mac; build on the login node through `jarvis-sync`;
  zero warnings. ✓ 2026-10-28 07:14: clean rebuild on the login node, zero compiler warnings (the
  sync script's count of 1 is the SSH banner "WARNING: connection is not using a post-quantum key
  exchange", which its grep counts).
- [ ] **3.5** 👤 Validate job (`jobs/validate.sbatch` with the new cases) and `compute-sanitizer`
  memcheck, racecheck and synccheck. 2026-10-28 07:16: `jobs/validate_c4.sbatch` written; `sbatch
  --test-only` gave a start of 2026-10-30 07:16 (every H100 allocated), so it was not submitted.
  Instead C4 runs `--validate` and the three sanitizers before it times anything, and the author may
  run `make ARCH=sm_XY MARCH=native && ./bin/vecsim --validate` on the desktop GPU meanwhile.

### Phase 4: Real corpus on the GPU (WP-C)

- [x] **4.1** `--data real:<dir>`, the `.npy` reader, the manifest and code-hash checks.
  ✓ 2026-10-28 07:10 as a mode, `--real <dir>` (with `--queries`, `--capacity`, `--answers`):
  `load_real` and a `.npy` reader (`<f4`, C order, 2-D only) in `src/main.cpp`; the shard hashes are
  checked by the job script through `analysis.time_ann.verify_shards` (a departure recorded in spec
  C17); the C++/Python code-hash check is cut from the fast path (the answers are checked against
  the FP64 oracle, which does not depend on the codes).
- [x] **4.2** Answers and per-query files; `check_answers.py`. ✓ 2026-10-28: `run_real` writes
  `<stamp>_c4real_h100.csv` and `<stamp>_c4ans_h100.csv` (`c4b…` for the 1-GPU run); FNV-1a answer
  hash; FP64 check of the returned rows in the binary. `analysis/check_answers.py` (new) and the
  `RealRun` readers in `analysis/load_results.py`, tested on fixtures (pass and fail cases); ruff and
  strict mypy clean. `analysis/analyze.py` gives the three new arms their wall time so it no longer
  stops on part 1's file.
- [x] **4.3** Push `data/shards/` and the oracle files to JARVIS once (shared with Task 009 Phase
  4.2; whichever runs first does it), and the ada-002 shards and oracle if D5 B.
  ✓ Done by Task 009 Phase 4.2 (shards, `query_sample.json`, the 10^6 oracle). C4 checks the shard
  hashes before it reads them (`time_ann.verify_shards`). D5 B is not part of the fast path.
- [ ] **4.4** 👤 A validate-sized real run (`--queries 10`) to exercise every path.
  2026-10-28: folded into C4, which runs a 5-query real smoke run (files to `jobs/logs/`, never
  `results/`) after `--validate` and the sanitizers, and before it times anything. Checked when C4
  runs.

### Phase 5: Basic code validation (AI-only)

- [x] **5.1** `uv run --project analysis ruff check analysis/` and `mypy analysis/`. ✓ 2026-10-28
  (Phase 2.5).
- [ ] **5.2** The grep audit of `task_review.md` §2.3 (unchecked calls, launches, frees). Not run as
  a separate step. `measurement-auditor` (5.3) checked CUDA_CHECK coverage, launch checks and frees,
  but the grep itself is still to do.
- [x] **5.3** `measurement-auditor` on the sources and `c4_select_sweep.sbatch`, `c5_real.sbatch`.
  ✓ 2026-10-28 before submission, on `src/`, `include/` and `jobs/c4_select.sbatch`. The planned
  sweep and real-data scripts became this one script for the fast path. 22 findings, none blocking;
  the should-fix items were applied before `aba9733` (list in 7.1).

### Phase 6: Comprehensive code review (on the author's go-ahead)

- [ ] **6.1** `task_review.md`, measurement questions first: what each event pair spans, that the
  scan kernel is C1's, that the window sets match the host's, that the fallback is timed.

### Phase 7: 👤 Jobs C4 and C5

> **🚨 Deviation from "Who runs what" (2026-10-28 06:25).** `CLAUDE.md` makes `sbatch` the author's
> for every measurement job. For the IWBDR-6 fast path the author chose "Claude submits both": the
> correctness job `jobs/validate_c4.sbatch` (the --validate gate with the new arms, the three
> sanitizers, and a 5-query real-data run whose files go to `jobs/logs/`, never `results/`) and job
> C4, as its two submissions (whole node, and 1 GPU). It is acceptable for the reason given for C3
> in Task 009 Phase 8: the scripts refuse uncommitted binaries and stale builds, bind themselves to
> the GPU's NUMA node and record the hardware, so the numbers do not depend on who typed `sbatch`,
> and the predictions are committed by the author first. The authorization covers these jobs only;
> a resubmission after a failure is reported to the author first.

- [ ] **7.1** 👤 C4 as built (2026-10-28): `jobs/c4_select.sbatch`, submitted twice (`C4_KIND=c4`
  whole node with `jobs/c4_order_a.txt`; `C4_KIND=c4b`, 16 cores, `jobs/c4_order_b.txt`); 18
  configurations at N ∈ {10^5, 10^6, 3×10^6}, W = 101; then the real corpus, 1,000 queries × 4 arms ×
  30 repetitions. The release file `jobs/C4_READY` (one line, `git=<built commit>`, untracked, pushed
  with the tree) is written only after the predictions and the code are committed; a job that starts
  without it stops before measuring. Telemetry, `nsys` and the W ∈ {12, 38, 1,000} grid are the
  final's.
  ✓ 2026-10-28 ~08:20 EDT, submitted by Claude (deviation block above), after `measurement-auditor`
  (22 findings, none blocking; the should-fix items were applied: validate at 200,000 rows and on a
  corpus of identical rows for the tie pass, gating of answer stability and of `gpu_warp_topk`'s top
  K, a `violations` column in `c4real`, a 5-query real smoke run, the binary copied per job, time
  1 h 30) and the commits `eb00091` (spec C16, C17), `613dab2` (predictions H11, H12, H14, the
  fifth commit; thresholds set by the author 07:55) and `aba9733` (code). On JARVIS: built at
  `aba9733` with zero warnings, `jobs/C4_READY` = `aba9733`, `ANALYSIS_INFO` = `aba9733` (32 files
  match). Job **1216260** (`C4_KIND=c4`, 64 cores, 96G) and job **1216261** (`C4_KIND=c4b`, 16 cores,
  64G), both on `gpu-h100sxm,gpu-h100`, pending (Resources / Priority); a test submission of a
  20-minute 1-GPU job an hour earlier had estimated 2026-10-30 07:16.
  2026-10-28 12:07 EDT, `squeue`: 1216260 estimated to start 22:00 today and 1216261 at 23:30, both
  inside the 2026-10-30 12:00 cutoff. Task 009's C3 (1216040) slipped to 2026-10-29 12:45. Until it
  runs, the HNSW side of H14 comes from the run that judges H8 (c) (Task 009), currently C3b's
  preliminary run. Do not push `analysis/` to JARVIS before these jobs start: C3 checks
  `ANALYSIS_INFO` when it starts.
  The plan as first written: two shuffled orders as in C1; `two_stage` (frozen), `gpu_warp` fp32 and int8,
  `two_stage_gpu`, `two_stage_gpu_res`, `gpu_warp_topk` at N ∈ {10^4, 10^5, 3×10^5, 10^6, 3×10^6},
  fixed W ∈ {12, 38, 101, 1,000}, 30 repetitions or more; telemetry on. Compare the re-measured C1
  arms against `baseline.csv` before reading anything new; record in `rollback.md`.
- [ ] **7.2** 👤 One `nsys profile` of `two_stage_gpu` at 10^6, W = 101, to cross-check the
  per-launch telemetry.
- [ ] **7.3** 👤 C5 on one `gpu-h100sxm` node, then again on another node or another of g011's GPUs.
- [ ] **7.4** Pull, ingest, `check_answers.py`, keys, figures: the stacked phase bars (frozen against
  new, at 10^6 and 3×10^6), and H11 and H12's verdicts.
  2026-10-28: the code was built ahead of the data and committed in `6a5c924`. A forked session
  wrote it and this session reviewed it.
  - `analysis/c4_results.py` (new): readers `C4Run`, `read_c4_run`, `judging_c4`; verdicts
    `h11a`, `h11b`, `h11c`, `h12`, `h14a`, `h14b`; `rule_of_three` for a zero-failure bound.
  - `make_results_tex.add_c4_keys` writes the `c4.*`, `hw.*` (the hardware record), `sel.*`,
    `real.*`, `real.h12.*` and `cmp.*` keys.
  - `plot_paper.draw_c4_figures` draws `results-5-gpu-vs-index.pdf` and `results-6-phases.pdf`.
  - `check_answers.py` fails on any `violations` > 0.
  - Tested on fixture C4 files for every case: both runs, one run, a run with violations, runs that
    disagree, an incomplete run. With today's `results/`, the C4 keys are left out (PENDING) and
    the figures are not drawn.
  - The key names were sent to the IEEE session (Task 010 §2 records them).

  Readings the code takes, recorded here so the verdicts can be checked against them:
  - H12's "the two runs agree" is literal: identical answer hashes for every query.
  - The 2026-10-30 12:00 cutoff is America/New_York. The binary's `iso_timestamp` uses local time,
    and JARVIS logs show −04:00.
  - A run with any violation never judges.

  Left to do: when C4 lands, pull, read the job log's validation, sanitizer and smoke lines, then
  run `check_answers.py`, `make_results_tex` and `plot_paper`, and notify the IEEE session.

### Phase 8: Comparison and use-case map (WP-D, WP-E)

- [ ] **8.1** WP-D's untimed accuracy pass over the extended grids (laptop), then the figure and
  table, once Task 008 Phase 3 and Task 009's job C3 (with the extended grids and IVF) exist.
- [ ] **8.1b** Only if D8 B: a cuVS Bench spike on JARVIS (install by conda or Apptainer; answer the
  four open questions of D8), then 👤 one cuVS Bench job on the same node type, ingested by its own
  reader and labelled.
- [ ] **8.2** `predict_usecase.py` and the model map with C1 and C4 points.
- [ ] **8.3** The follow-on task written from section 6's WP-E and D6, or this phase extended, as the author
  decides.

### Phase 9: Documents, from recorded numbers only

- [ ] **9.1** Final paper sections (method: the pipeline and the window rule; results: Q1 to Q5) and
  the talk.
- [ ] **9.2** Research note `2026-10-27_hnsw_window_check/`: a JARVIS column.
- [ ] **9.2b** Before the paper cites ANN-Benchmarks, VIBE, cuVS Bench or NVIDIA's blog: re-open
  each at source, quote what is used, and enter it in `docs/literature/related_work.md` and
  `verified_refs.bib` with its read depth. The benchmark search read them at page-summary depth
  only. Katz's posts are already VERIFIED.
- [ ] **9.3** `CLAUDE.md` (arms, data on the device, out-of-scope list), Task 006 §0.1,
  `docs/README.md`, `rollback.md` to `applied` with the commits.

### Cut rules

- If the radix select is late, the CUB sort takes its place (D2 B), and the paper names it.
- If Task 009's job C3 has not run, WP-D draws accuracy only, and laptop times stay in the research
  note.
- If C6 cannot run before the final paper's freeze, the paper shows the model map with the measured
  Q = 1 points and says Q > 1 was not measured.
- If H12 is refuted, nothing is timed or reported for that arm until the cause is found and fixed,
  and the refutation is reported.
- If the ada-002 set (D5 B) is late, the proof uses our 1,000 queries, panel A is dropped, and panel
  B is drawn on our corpus with a note that it is not ANN-Benchmarks' dataset.
- If the cuVS Bench spike (D8 B) leaves an open question unanswered, cuVS Bench is dropped. No
  verdict depends on it.

---

## 12. Task Completion Tracking

Mark each subtask `✓ YYYY-MM-DD` with file paths as it finishes, never in a batch at the end.
Status moves `Awaiting approval (A/B/C)` → `Approved` → `In progress (Phase X)` → `Implementation
complete, awaiting code review` → `Code review complete, awaiting 👤 benchmark testing` → `Done`.
