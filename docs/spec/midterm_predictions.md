# Midterm predictions and refutation rules

**Status:** first version, written 2026-10-04 before any benchmark code or job exists.
**Belongs to:** spec v2 §16, §17 (`spec_v2.md`); H8 belongs to spec v3 §16, §25 (`spec_v3_delta.md`);
H8 clause (c), H10, H11, H12 and H14 belong to spec v4 §16 (`spec_v4_delta.md`).
**Task:** `../tasks/003_create_spec_v2_midterm_scope.md`, Phase 2.

This file is the pre-registration. It is committed twice, and the order of those commits in
`git log` relative to the results files is the evidence that predictions came first.

| Commit | When | Adds |
|---|---|---|
| First | before job C0 and before the offline study computes any statistic (Task 004, Phase 2). Setting up the project, downloading the data and computing the exact reference ranking may precede it | everything below except section 8 |
| Second | after C0 and after the offline study at 10^4 and 10^5; before job C1 and before the offline run at 10^6 | section 8: calibrated constants, predicted times, predicted window widths, the chosen ε |
| Third | 2026-10-05 or later, before any index is built on any slice of the corpus | H8 in section 4 and its entry in section 9 |
| Fourth | 2026-10-27, before job C3 is submitted and before the window study runs at the new K | H8 clause (c) and H10 in section 4, and their entry in section 9 |
| Fifth | 2026-10-28, before job C4 is submitted. The validate job's short real-corpus run may precede it: its timings are discarded and it checks the device arms against `gpu_warp_topk` only, never against the oracle | H11, H12 and H14 in section 4, and their two entries in section 9 |

No number in this file comes from the smoke test or from the 4,000-row pilot. Both exist; neither
is an input.

---

## 1. Rules

1. **Nothing is fitted to the sweep.** The model's constants come from the calibration step of the
   same binary. The ratio of model to measurement is reported; it is never absorbed into a constant.
2. **One summary per configuration.** The median of the timed repetitions, with a 95% interval
   from order statistics: for n repetitions, the narrowest symmetric pair of order statistics whose
   coverage under Binomial(n, ½) is at least 95% (for n = 30, the 10th and 21st smallest).
3. **Ratios** are ratios of medians. Their 95% interval is a percentile bootstrap over
   repetitions: 10,000 resamples, seed 810.
4. **C1 runs the sweep twice.** Each run is analysed on its own. A hypothesis is confirmed or
   refuted only if both runs give the same verdict; otherwise it is reported as unresolved, with
   both sets of numbers.
5. **Faster than the bound is a calibration failure, not support.** If a measured time is more
   than 20% below the model, the calibration is re-examined and that comparison is reported as
   invalid.
6. **A missing measurement is "not tested".** It is never filled from the literature or from an
   estimate.
7. **Changes after the first commit** are listed in section 9 with the date and the reason. A
   threshold is never changed after the data it judges has been seen.

---

## 2. Constants the model needs

Measured inside every job by the `--calibrate` step, each with at least 30 repetitions:

| Symbol | Meaning | How it is measured |
|---|---|---|
| t0 | launch constant | one empty kernel, event pair around the launch |
| B_h2d, B_d2h | pinned copy rates, bytes per second | copies of 256 MiB and 1 GiB in each direction |
| B_read | read bandwidth from device memory, bytes per second | a read-only sum kernel with the scan's access pattern over at least 4 GiB, far above the L2 cache |

B_read is one number for both formats: the model's claim is that a byte costs the same to read
whatever it encodes.

## 3. The model

For N candidates, `DIMS = 1536`, b bytes per element (4 for `fp32`, 1 for `int8`):

```
T_kernel(N, b)   = t0 + N · DIMS · b / B_read
T_resident(N, b) = T_kernel(N, b) + 4N / B_d2h
T_streamed(N, b) = T_resident(N, b) + N · DIMS · b / B_h2d
```

Deviation of a measurement from the model: D = (T_measured − T_model) / T_model.

---

## 4. Hypotheses

### H1: the bytes model predicts scan time, and 8-bit codes cost a quarter

- **Data:** `gpu_warp`, both formats, N ∈ {10^5, 3×10^5, 10^6, 3×10^6}, scopes `kernel` and `resident`.
- **Prediction (time):** |D| ≤ 0.20 at every one of those points.
- **Prediction (ratio):** R(N) = T_kernel(N, fp32) / T_kernel(N, int8) approaches 4. The model's own
  value, (t0 + 4x)/(t0 + x) with x = N·DIMS/B_read, is written in section 8 for each N.
- **Refuted if** D > 0.20 at any of those points, or the upper end of the interval of R(N) is
  below 3.0 at any N ≥ 10^5.
- **Also registered, not a refutation rule:** R(N) ≤ 1.5 at N ≤ 10^3, where the launch constant
  dominates.
- **What a refutation would mean:** the 8-bit kernel is bound by instructions (unpacking and
  converting four codes per word), not by bytes. The fraction of the bound reached is then the
  result, and the paper says so.

### H2: fed over PCIe, the GPU does not beat a fair CPU at one query

- **Data:** `streamed` scope of `gpu_warp` against `cpu_simd_omp` at 16 threads bound to the
  GPU's NUMA node; both formats; every N of the sweep.
- **Prediction:** at no N and in neither format is the GPU's interval entirely below the CPU's.
- **Refuted if** it is, at any N in either format.
- **Unresolved if** the CPU threads could not be bound to GPU-local cores; the placement is then
  reported and no verdict is given.
- **Wording:** consistent with the offload-threshold literature and extending it to a problem
  shape and hardware that literature does not cover. Not a replication.
- **Not estimated at the midterm:** the thread count at which the CPU overtakes the GPU. Two
  thread counts cannot locate it.

### H3: the error bound holds, and the error is as large as uniform rounding predicts

- **Data:** offline study, at least 10^5 real rows, the chosen ε, every held-out query.
- **Prediction:** zero pairs with |coarse − exact| > ε‖q‖₁; the root-mean-square of
  (coarse − exact) over all pairs within 10% of ε/√3.
- **Refuted if** any violation occurs (that would be a bug or a wrong bound), or the RMS is
  outside 10%.

### H4: a guaranteed-exact answer needs only a small window

- **Data:** offline study at N = 10^6, K = 10, the chosen ε, the 8-bit code.
- **Prediction:** median certified window W_cert ≤ 100·K = 1,000; the window that sufficed for
  99% of queries, W_99, ≤ 8·K = 80.
- **Refuted if** either is larger.
- **Secondary, registered:** the widths predicted in section 8 from the smaller corpora
  (procedure in section 5) are within a factor of 2 of the widths observed at 10^6.
- **If refuted:** the switch rule of section 6 applies.

### H5: beyond fixed-rate 8-bit codes, the rest of the SZ pipeline gains little here

- **Data:** offline study, the 8-bit codes at the chosen ε.
- **Prediction (entropy):** let H be the smallest Shannon entropy, in bits per element, over three
  predictors: none beyond the per-dimension centre, the previous dimension, the previous row.
  Then 8/H < 1.3. The same codes through bitshuffle + zstd also compress by less than 1.3×.
- **Prediction (SZ family):** SZ3 and SZx at the same absolute ε compress the FP32 matrix by less
  than 6×.
- **Refuted if** 8/H ≥ 1.3, or either compressor reaches 6×.
- **Not tested** for the SZ-family clause if SZ3 and SZx are not run. The one published ratio on
  embeddings is at zero error and is not a substitute.
- **Mechanism measured alongside:** lag-1 autocorrelation along dimensions and along rows. The
  expectation is near zero along dimensions, which is why a previous-value predictor cannot help.

### H6: the two-stage time is the sum of its parts

- **Data:** `two_stage` at N ∈ {10^6, 3×10^6}, with the window widths of section 8.
- **Prediction:** |T_executed − T_composed| / T_composed ≤ 0.20 at every point, where T_composed
  is the sum of the seven timed phases.
- **Refuted if** any point exceeds 0.20.
- **Reported, no threshold:** the window width at which the two-stage pipeline stops being faster
  than a single full-precision scan in the `resident` scope.

### H7: four GPUs scan four shards as fast as one scans one

- **Data:** `gpu_shard`, strong scaling at a total of 4×10^6 vectors, g ∈ {1, 2, 4}, both formats,
  `resident` scope.
- **Prediction:** efficiency E(4) = T₁ / (4 · T₄) ≥ 0.8 in both formats.
- **Refuted if** the upper end of the interval of E(4) is below 0.8 in either format.
- **Secondary, registered:** weak scaling at 10^6 per device: T₄(4×10^6) / T₁(10^6) ≤ 1.25.
- **Reported, no threshold:** the 8-bit scan at 10^7 per device (4×10^7 on the node), and the
  number of vectors that fit per device in each format.

### H8: an index at widely used default settings misses neighbours that the certified scan returns

- **Data:** offline study, the 10^6 corpus (999,000 rows), the 1,000 held-out queries, K = 10. An
  HNSW index built with one pinned release of FAISS (`IndexHNSWFlat`, inner product), M = 16,
  efConstruction = 64: the values pgvector documents as its defaults, in another library's
  implementation. efSearch ∈ {10, 20, 40, 80, 160, 320, 640}; 40 is pgvector's default and is the
  headline cell. Build A adds the corpus in stored order; build B adds it in a permutation drawn
  with seed 810. Each query is searched alone.
- **Scoring:** a returned row is a hit if its FP64 score is at least s10 − τ, where s10 is the
  oracle's tenth score and τ = 1e-6 + 1,536 · 2⁻²⁴ = 9.26e-5, the lossless tolerance of section 7
  at its largest for unit-norm vectors. A query *misses* if it has fewer than ten hits. Recall by
  row identity is reported beside it and decides nothing.
- **Gate (no index number is read before it passes):** an exhaustive search of the vectors the
  index itself stores has ten hits for every query, and its FP32 scores agree with the oracle's
  within the section 7 tolerance. For the count of vectors read: an IVF search of every list
  counts exactly the corpus size.
- **Prediction (a), default effort:** at efSearch = 40, at least 10% of the queries miss.
- **Refuted if** the upper end of the 95% Wilson interval of that share is below 10%. A share
  below 10% whose interval still reaches 10% is reported as unresolved.
- **Prediction (b), no effort on the grid is exact:** at every efSearch, 640 included, at least
  one query misses.
- **Refuted if** some efSearch on the grid has no miss.
- **Both builds must give the same verdict** (rule 4, applied to builds). Otherwise the clause is
  unresolved and both sets of numbers are printed. If only build A is run, the verdicts are
  reported as coming from one build.
- **Too bad is an instrument failure, not support** (rule 5, applied to recall). If mean recall at
  efSearch = 40 is below 0.90 in either build, the build is re-examined (metric, parameters, row
  mapping) and (a) is reported as invalid.
- **Reported, no threshold:** full-precision vectors read per query (median, 99th percentile,
  largest) at each effort, as a count and as a share of the corpus; the smallest efSearch whose
  mean recall reaches 0.999, or "not reached"; the score shortfall at rank 10 for the queries that
  miss; an IVF-Flat index with 1,000 lists (pgvector's guidance of rows/1,000; its default is 100)
  at nprobe ∈ {1, 2, 4, 8, 16, 32, 64, 128}, 1 being pgvector's default. That an index reads fewer
  vectors than a scan is true by design, so no threshold is set on it.
- **Not tested:** pgvector itself, any other product, any query from outside the corpus, any time.
- **If the gate fails, or (a) is refuted or invalid:** the paper carries one sentence in its
  threats and no result paragraph.
- **Wording:** "an HNSW index built with FAISS at pgvector's default parameter values". The index
  is not a baseline that the scan beats: the comparator for exactness is the plain `fp32` scan.
  The held-out queries are corpus rows, usually the easy case for an index, so the share is not
  generalised to other queries in either direction.

**H8 observed at 10^6, added 2026-10-27 after the run.** H8 was committed first (`0fff431`,
2026-10-05). Laptop, FAISS 1.15.1, 999,000 rows, 1,000 queries; every gate passed. Sources:
`results/offline/VERDICT_H8.md` and `ann_rows1000000_{hnsw_a,hnsw_b,ivf,summary}.*`.

| Clause | Registered test | Build A | Build B | Verdict |
|---|---|---|---|---|
| (a) | ≥ 10% of queries miss at efSearch 40; recall floor 0.90 | 411 of 1,000 (Wilson 38.1% to 44.2%), recall 0.9031 | 415 (38.5% to 44.6%), recall **0.8974** | **Invalid** (build B below the floor) |
| (b) | some query misses at every efSearch on the grid | fewest 105, at 640 | fewest 103, at 640 | **Holds** |

Reported with no threshold: mean recall 0.999 is not reached on the grid; IVF-Flat misses on 829
queries at nprobe 1 and 132 at nprobe 128. How papers report the invalid clause is the disclosed
departure of section 9, 2026-10-27.

### H8, clause (c): time per query on the node that ran the scan (added 2026-10-27, spec v4 C14)

- **Data:** job C3 on one `gpu-h100sxm` node. Build A of H8 (FAISS `IndexHNSWFlat`, inner product,
  M = 16, efConstruction = 64, stored order) and the IVF-Flat index of H8 (1,000 lists), rebuilt in
  the job on the 10^6 corpus (999,000 rows); the 1,000 held-out queries; K = 10. efSearch ∈ {10, 20,
  40, 80, 120, 160, 200, 320, 400, 600, 640, 800, 1,280, 2,560, 5,120}; nprobe ∈ {1, 2, 4, 8, 16,
  32, 64, 128, 256, 512, 1,000}. One core of the GPU's NUMA node, one FAISS thread, one query per
  call, clocked as spec v4 §17 states. Accuracy comes from the job's own untimed pass under H8's tie
  rule, so each time and its accuracy come from one build on one machine.
- **Reference times,** recorded before this entry (job C1, 1203713, node g011, medians at N = 10^6):
  - T_pipe = 11.22 ms: `two_stage` at W = 101, the executed total. It is a whole query: the 8-bit
    scan, the host selection, the rescoring and the final top 10. W = 101 certifies every query
    of the offline sample (section 8).
  - T_scan = 2.016 ms: `gpu_warp` `fp32`, `resident` scope. It covers the scan and the copy of
    every score, but not the pick of the top 10, so it understates a whole query.
- **Prediction (c1), the headline:** at the largest efSearch on the grid whose median time per
  query does not exceed T_pipe, at least **1%** of the queries miss.
- **Refuted if** the upper end of the 95% Wilson interval of that share is below 1%.
- **Prediction (c2):** at the largest efSearch whose median time does not exceed T_scan, at least
  **5%** of the queries miss. T_scan understates a GPU query, which tilts this clause toward the
  prediction, so it is reported second and the paper says so.
- **Refuted if** the upper end of the 95% Wilson interval of that share is below 5%.
- **Not tested** for a clause whose reference time is below every efSearch's median time.
- **Reported, no threshold:** the median time with its interval, the 99th percentile over queries
  and the minimum at every effort, for HNSW and IVF; the share of queries that miss and the mean
  recall at every effort; the cost of the null call. Also, as an instrument check, the share of
  queries that miss at efSearch 40 beside Task 008's build A on the laptop. If the two differ by
  more than two percentage points, both are printed, the difference is attributed to the x86 and
  ARM builds of the library, and every number names its build. That is not a refutation.
- **Wording:** as for H8. The GPU times are from job C1 on the same node type, not the same job,
  and the paper says so.

### H10: the certified window grows in proportion to K (added 2026-10-27, spec v4 C15)

- **Data:** offline study; the 8-bit global code at the committed ε (section 8), with the
  per-dimension variant reported beside it; K ∈ {1, 2, 5, 10, 20, 50, 100}; the 10^4, 10^5 and
  10^6 corpora; the 1,000 held-out queries.
- **Model, per query:** W_model = K·e^{2δ_q λ_q}, with δ_q = ε‖q‖₁ and λ_q the tail slope of section 5
  step 1 fitted to that query alone over ranks K to 20·K of its exact scores. It is the model of
  section 5 applied per query instead of at the median.
- **Prediction (a), proportional:** at 10^6, the median W_cert/K at K = 5, 20 and 50 is each within
  **25%** of the median W_cert/K at K = 10.
- **Refuted if** any of the three falls outside.
- **Prediction (b), the model holds per query:** at 10^6 and K = 10, W_model is within a factor of
  **2** of W_cert for at least **90%** of the queries.
- **Refuted if** fewer than 90% are.
- **Reported, no threshold:** K = 1 and 2 (the window cannot be narrower than K, so the ratio is
  coarse there); the 90th and 99th percentiles and the largest W_cert/K at every K and corpus size;
  how the median ratio moves with N; the capacity a fixed-size buffer needs (rounded up to a
  multiple of 32) for a fallback rate of at most 1%, at most 0.1% and zero in the sample, with the
  rule-of-three bound of the last; the median of ln(W_cert/W_model).
- **Wording:** the certificate makes every answer exact. A fixed width is a capacity, sized for a
  fallback rate, and is never called a guarantee.

H11, H12 and H14 were added on 2026-10-28 (spec v4 amendments C16 and C17). H13 is reserved for the
use-case boundary of the final (Task 011, work package E). The run of job C4 that judges the timing
clauses (H11, H14) is named in section 9 (2026-10-28, "Which C4 run judges"); every C4 number names
the GPU it came from. The author set the thresholds on 2026-10-28, 07:55, before the fifth commit
and before any device arm had run on a GPU: H11 (b) 1.2 ×, H14 (a) 10%, H14 (b) 10 ×; H11 (a) and
(c) and H12 as proposed.

### H11: selection on the device costs little beside the scan (added 2026-10-28, spec v4 C16)

- **Data:** job C4 part 1 (spec v4 §17), synthetic inputs, N = 10^6, W = 101 (fixed mode for the
  device arms, as for the frozen arm), 30 timed repetitions, all in one run. The device's window is
  the host's set (validated, spec v4 §18), so both pipelines rescore the same 101 rows.
- **Prediction (a), the selection:** the median `kernel2_ms` of `two_stage_gpu_res` (the whole
  selection span: radix passes and compaction, and the side-list correction where the side list is
  non-empty, which on synthetic data it is not) is at most **0.1 ms**.
- **Refuted if** the lower end of its order-statistic 95% interval is above 0.1 ms. A median above
  0.1 ms whose interval still reaches it is reported as unresolved.
- **Prediction (b), the whole query:** the median `total_ms` of `two_stage_gpu_res` is at most
  **1.2 ×** the median `kernel1_ms` of `gpu_warp` `int8` at N = 10^6 in the same run.
- **Refuted if** the lower end of the 95% interval of that ratio of medians (rule 3) is above 1.2.
- **Prediction (c), against the host's selection:** the median `total_ms` of the frozen `two_stage`
  is at least **8 ×** that of `two_stage_gpu_res`.
- **Refuted if** the upper end of the 95% interval of that ratio (rule 3) is below 8.
- **Reported, no threshold:** every phase of the three pipeline arms and of `gpu_warp_topk` at every
  N of part 1 (10^5, 10^6, 3×10^6); `two_stage_gpu` (rows read over PCIe) beside `two_stage_gpu_res`
  (rows on the device); the device memory each arm holds; C1's re-measured arms against experiment
  001's band.
- **Wording:** the frozen arm's clock leaves out the prescale and the query upload, which the new
  arms' clock includes (spec v4 §14), so (c) favours the frozen arm by those microseconds, and the
  paper says so.

### H12: the device pipeline returns the exact top 10 for every real query, every time (added 2026-10-28, spec v4 C17)

- **Data:** job C4 part 2 (spec v4 §17): the 10^6 corpus (999,000 rows), the 1,000 held-out queries,
  K = 10, 30 timed repetitions per query after a warmup; `two_stage_gpu` and `two_stage_gpu_res` in
  certified mode with capacity 101, and `gpu_warp_topk`.
- **Scoring:** H8's tie rule. A returned row is a hit if its FP64 score is at least s10 − τ, with
  τ = 9.26e-5; an answer is right if it has ten distinct hits. The check runs on the laptop from the
  answers file against the offline study's FP64 oracle
  (`results/offline/oracle_rows1000000_top100.npz`), the one H8 is scored against.
- **Prediction:** for each of the three arms, every query's answer at repetition 0 is right, and
  every query's answer hash is the same in all of its repetitions.
- **Refuted by one mismatch:** one wrong answer, or one query whose hash changes between
  repetitions, in any of the three arms. If both C4 runs complete, H12 is judged on both, and their
  answer files must also agree query for query and arm for arm; one disagreement refutes.
- **Reported, no threshold:** the rule-of-three bound on a per-query failure rate when nothing fails
  (3 / 1,000 = 0.3% at 95%, per arm and run); the number of queries whose certified window exceeded
  the capacity (a fallback pass), expected 0 from the offline sample (largest window 94); the
  device's window widths beside the offline study's; the frozen `two_stage`'s answers on the same
  queries; the in-process disagreements with `gpu_warp_topk` printed in the job log.
- **Wording:** the method is exact by proof (spec v2 §22); H12 tests the implementation, not the
  theorem. It says nothing about queries from outside the corpus.

### H14: at the device pipeline's time per query, HNSW returns wrong answers (added 2026-10-28, spec v4 C17)

- **Data:** job C4 part 2 as for H12, beside the HNSW run that judges H8 (c) (job C3, or C3b under
  the rule of section 9, 2026-10-27, 22:50): its build A, its efSearch grid, its times and its own
  untimed accuracy pass under H8's tie rule.
- **The GPU's time:** T_gpu is the median `total_ms` of `two_stage_gpu_res` over all of its timed
  repetitions of all 1,000 queries: a whole query from the prescale to the ten rows on the host. Its
  95% interval is a percentile bootstrap over queries (rule 3's 10,000 resamples and seed 810, each
  resample drawing 1,000 queries with replacement and keeping all of their repetitions), as for
  H8 (c).
- **Prediction (a), at equal time:** at the largest efSearch on the grid whose median time per query
  does not exceed T_gpu, at least **10%** of the queries miss.
- **Refuted if** the upper end of the 95% Wilson interval of that share is below 10%. **Not tested**
  if T_gpu is below every efSearch's median time.
- **Prediction (b), at HNSW's most accurate effort:** the median time per query of HNSW at efSearch
  5,120, the largest on the grid, is at least **10 ×** T_gpu.
- **Refuted if** the upper end of the 95% interval of that ratio is below 10. The interval is a
  percentile bootstrap over queries of the ratio of the two medians, each side resampled on its own
  (10,000 resamples, seed 810).
- **Reported, no threshold:** the same two comparisons with `two_stage_gpu` (rows over PCIe) and
  with `gpu_warp_topk`; IVF-Flat at the same times; HNSW's share of wrong answers at efSearch 5,120;
  the frozen `two_stage` on the same queries.
- **Wording:** one H100 against one CPU core, with the corpus resident in the GPU's memory and the
  index in the host's; both answer one query per call. The HNSW times come from job C3 (or C3b), not
  from C4, on the node type C3 ran on, and the paper says which. No sentence calls the GPU faster
  than HNSW without the hardware beside it. The index is FAISS's, never called pgvector.

---

## 5. How the window width is predicted before it is measured

Done on the 10^4 and 10^5 corpora; written into section 8 before the 10^6 run.

1. For each held-out query, sort the exact scores. Over ranks K to 20·K, regress ln(rank) on
   score. The slope magnitude λ_q says how many times more candidates appear per unit of score
   just below the K-th best.
2. Take the median λ over queries at each corpus size. Extrapolate to 10^6 as a straight line in
   ln N through the two sizes. Two points make a line and no more; that is the stated assumption.
3. Predicted median certified window: W_cert ≈ K · exp(2δ · λ), with δ = ε · median ‖q‖₁.
4. Predicted W_99: K · exp(λ · 2.33 · √2 · ε/√3). The window a query needs is set by how far
   rounding can reorder two scores; √2 · ε/√3 is the RMS of a difference of two score errors and
   2.33 its 99th-percentile multiple. This is a heuristic, registered as one.
5. Both predictions carry the factor-of-2 criterion of H4.

## 6. The single ε the GPU runs, and the switch rule

- **ε:** on the 10^5 slice, sweep ε over a fixed grid of clip multiples c of the pooled
  per-dimension standard deviation σ: the code range ±127 bins of width 2ε is set to reach c·σ,
  so ε = c·σ/254, for c ∈ {3, 4, 5, 6, 7, 8}, with the range-fitted value (zero exceptions) as
  the last point. The chosen ε is the one with the smallest
  median W_cert, with every exception row counted as rescored. Ties go to the larger ε.
- **Primary code:** per-dimension centre, one global bin width. The per-dimension-scale variant is
  swept offline and reported; it is not what the GPU runs.
- **Switch rule:** the 8-bit code carries the word "certified" if H4's first clause holds at
  N = 10^6. If it does not, a 16-bit code takes the certified role, the 8-bit code is reported with
  the probabilistic window W_99, and the paper states that the 8-bit certificate was too loose.
- A result is called certified only if recall against the exact ranking is 1.000 on every query.

## 7. Validation gates (no timing is read before these pass)

- Lossless arms: |ref − got| ≤ 1e-6 + DIMS · 2⁻²⁴ · Σ|q_d c_d| per candidate, against the FP64
  oracle, at N ∈ {100, 1,000, 4,097}.
- 8-bit arm: zero bound violations at the same sizes.
- The C++ encoder reproduces the reference encoder's codes bit for bit on the golden sample.

---

## 8. Second commit: numbers

Filled after C0 and the offline study at 10^4 and 10^5. The calibrated constants and predicted
times below were written on 2026-10-11 from job C0 (job 1198738, commit `92243be`, node `g011`,
`VALIDATION=PASS`, `placement=local`), before job C1 was submitted. They are the output of
`analysis/predict_times.py` on that file, unedited, using the model inputs fixed in section 9 on
2026-10-05.

**Calibrated constants (from `results/2026-10-11_051743_c0cal_h100.csv`, device 0, 30 repetitions each; decimal units, 1 GB = 10^9 bytes)**

| Constant | Median | 95% interval |
|---|---|---|
| t0 | 4.64 µs | 4.61 to 4.70 µs |
| B_h2d | 55.4 GB/s | 55.39 to 55.41 GB/s |
| B_d2h | 55.3 GB/s | 55.34 to 55.35 GB/s |
| B_read | 3.20 TB/s | 3.203 to 3.205 TB/s |

**Predicted times and ratio**

| N | T_kernel fp32 | T_kernel int8 | R(N) | T_resident fp32 | T_resident int8 | T_streamed fp32 | T_streamed int8 |
|---|---|---|---|---|---|---|---|
| 10^5 | 196.4 µs | 52.58 µs | 3.735 | 203.6 µs | 59.81 µs | 11.29 ms | 2.832 ms |
| 3×10^5 | 580.0 µs | 148.5 µs | 3.906 | 601.6 µs | 170.2 µs | 33.87 ms | 8.487 ms |
| 10^6 | 1.922 ms | 484.1 µs | 3.971 | 1.995 ms | 556.4 µs | 112.9 ms | 28.28 ms |
| 3×10^6 | 5.758 ms | 1.443 ms | 3.990 | 5.975 ms | 1.660 ms | 338.6 ms | 84.83 ms |

**Measured in the same file, not inputs of the model**

| Constant | Median | 95% interval |
|---|---|---|
| B_read_int8 | 3.16 TB/s | 3.15 to 3.16 TB/s |
| B_h2d_256MiB | 55.3 GB/s | 55.30 to 55.31 GB/s |
| B_d2h_256MiB | 55.2 GB/s | 55.235 to 55.239 GB/s |
| t0_host | 11.2 µs | 11.1 to 11.2 µs |
| t0_batched | 1.90 µs | 1.89 to 1.90 µs |
| event_floor | 2.82 µs | 2.8160 to 2.8160 µs |

B_read_int8 / B_read_fp32 = 0.985 (section 2 claims one read bandwidth for both formats; a check,
not a registered test).

Model inputs, as rows of the calibration file: t0 = `t0`, B_read = `B_read_fp32` for both formats,
B_h2d = `B_h2d_1GiB`, B_d2h = `B_d2h_1GiB`, each the median on device 0 (section 9, the two entries
of 2026-10-05). Per that section, H1 is judged with the constants of job C1's own calibration file;
this table is the prediction published before C1, and the drift of each constant between the two
jobs is reported.

**Offline inputs and window predictions**

Written 2026-10-04 from the grid runs on the 10^4 and 10^5 corpora (9,897 and 99,000 rows after the
1,000 queries are removed), before any run on the 10^6 corpus. Source files:
`results/offline/window_rows0010000_grid_summary.csv`, `window_rows0100000_grid_summary.csv`, and the
two `window_rows*_tail.json`.

| Quantity | Value |
|---|---|
| Chosen ε and its clip multiple | ε = 0.0006991303342533862, the range-fitted value on the 99,000-row corpus (7.28 pooled σ; σ = 0.024396). Clip 7 and range-fitted tied at a median of 31.0; the rule sends ties to the larger ε |
| Exception rate at that ε | 0 rows on the 99,000-row corpus, by construction. The same ε *value* is used at 10^6, where a few elements may fall outside the range and take the exception path |
| Median λ at 10^4, at 10^5, extrapolated to 10^6 | K = 10: 26.29, 26.59, **26.89**. K = 100: 23.55, 26.78, **30.02** |
| Predicted median W_cert at 10^6 (999,000 rows) | K = 10: **31.9**. K = 100: **365.2**. (δ = ε · median ‖q‖₁ = 0.021574; median ‖q‖₁ = 30.858) |
| Predicted W_99 at 10^6 | K = 10: **10.4**. K = 100: **104.1** |
| Window widths passed to `two_stage` | Set 2026-10-04 from the 10^6 run, K = 10: **12** (the largest window any of the 1,000 queries needed), **38** (median certified window, exception rows counted), **101** (largest certified window, exception rows counted: the fixed width that certifies every query in the sample; the default). For the break-even report of H6, which has no threshold, also 1,000, 10,000 and 100,000 at N = 10^6 |

For orientation only, not part of the registered test: the same formulas give 31.5 and 317.6 for the
median W_cert at 99,000 rows, where 31 and 318.5 were observed, and 10.4 and 103.6 for W_99, where
11 and 105 were observed. A W_99 below K is a formula value; an observed window cannot be below K.

**Observed at 10^6, added 2026-10-04 after the run.** The predictions above were committed first
(`ba72765`). Corpus of 999,000 rows, 1,000 queries, the 8-bit code at the chosen ε. Sources:
`results/offline/window_rows1000000_chosen_summary.csv`, `window_rows1000000_tail.json`,
`error_rows1000000_chosen_summary.csv`.

| Quantity | Predicted | Observed | Observed / predicted |
|---|---|---|---|
| Median W_cert, K = 10 | 31.9 | 31 | 0.97 |
| Median W_cert, K = 100 | 365.2 | 331.5 | 0.91 |
| W_99, K = 10 | 10.4 | 11 | 1.06 |
| W_99, K = 100 | 104.1 | 105 | 1.01 |
| Median λ, K = 10 | 26.89 | 27.00 | 1.00 |
| Median λ, K = 100 | 30.02 | 27.05 | 0.90 |

Also observed: 7 elements in 7 rows fell outside the code range and took the exception path, as
section 8 anticipated. With those rows counted as rescored the median certified window is 38
(K = 10) and 338.5 (K = 100). The largest certified window over the 1,000 queries was 94 (101
counted) and 765 (772 counted); the largest window any query needed was 12 and 107. The certificate
held for every query. H3 at this size: zero violations in 999 million pairs, RMS error 1.00005 of
ε/√3, largest error 11.3% of the bound.

## 9. Changes after the first commit

- **2026-10-04. The second commit is split in two.** Section 8's offline inputs and window
  predictions are committed now, before the offline run at 10^6; its calibrated constants and
  predicted times are committed after job C0, before job C1, as planned. Reason: the offline study
  does not depend on C0, and waiting for C0 would have delayed it for nothing. No threshold changed.
- **2026-10-04. First-commit wording tightened before that commit was made:** it must precede any
  offline statistic, not only the 10^6 run (it did: commit `636869a` precedes every file in
  `results/offline/` except the exact reference rankings).
- **2026-10-04. H5: how it is run, written before any H5 number was computed.** No threshold
  changed. Each point below makes the hypothesis easier to refute, not harder.
  - *Corpus.* H5 names "the 8-bit codes at the chosen ε" and no corpus size. It is measured on the
    10^5 corpus (99,000 rows), where ε was chosen, and again on the 10^6 corpus. The thresholds
    apply at both, and the clause is refuted if either reaches its threshold.
  - *Lossless control.* "bitshuffle + zstd" is run on the codes as stored (two's complement) and
    with the sign folded into the low bit, at zstd levels 3 and 19, on the first 20,000 rows.
    Refuted if any of the four ratios reaches 1.3.
  - *One unregistered extra, reported with no threshold:* the entropy with a separate code table
    for each dimension, which is what a coder conditioned on the dimension index could reach.
  - *Expectation noted before the run.* At the committed ε the pooled σ spans 17.4 bins. A Gaussian
    that wide has an entropy of 6.17 bits, and no distribution of the same variance has more, so
    8/H is expected at about 1.30 or above: at the threshold or just over it. The cause is the
    wide clip range (7.28σ) that the section 6 rule selected for the smallest certified window; it
    leaves the outer codes nearly unused. The threshold stays at 1.3, and a refutation is reported
    as one.
  - These lines were written before the first run of `analysis/study_compress.py` but not yet
    committed when it ran; `git log` shows the actual order.
- **2026-10-05. Which calibration row is "B_read", fixed before any calibration has run.** Section 2
  registers one read bandwidth for both formats. The benchmark's calibration step, as written,
  records two rows: `B_read_fp32` and `B_read_int8`, the same read-only kernel with the access
  pattern of each format's scan. The model uses **`B_read_fp32` for both formats**. `B_read_int8`
  is reported beside it, and the two agreeing is a check of section 2's claim that a byte costs the
  same to read whatever it encodes; it is not a registered test. Using each format's own row would
  let a difference between the two access patterns be absorbed into the constant, when section 2
  says there is none. No threshold changed. The author may replace this choice until job C0 is submitted, not after.
- **2026-10-05. Two corrections from the code review of the offline study, made after the H4 and H5
  data had been seen.** No threshold changed and no verdict changes; both are logged because they
  alter how a registered quantity is computed.
  - *W_99.* The study computed "the window that sufficed for 99% of queries" as the 991st smallest
    of 1,000 per-query widths. The smallest window that covers 99% is the 990th. The summary files
    written on 2026-10-04 keep the earlier, conservative value. The paper and section 8's
    observation use the 990th, recomputed from the per-query files. For the 8-bit code the two are
    the same at every corpus size (11 for K = 10, 105 for K = 100), so H4 is unaffected; fourteen
    of the other 94 rows differ by one or more (the 1-bit code at 10^6: 54 where 55 was recorded).
  - *bitshuffle + zstd.* The first run transposed the bits of the whole 30.7 MB sample at once,
    which puts the eight bit planes 3.8 MB apart, beyond the reach of zstd level 3. Its level-3
    ratio of 1.000 on the codes as stored is therefore an artifact and is not quoted. The second
    run (`compress_rows*_r2.csv`) adds the transposition in 8,192-element blocks, which is what the
    bitshuffle library does, and repeats every earlier row. The registered test is applied to
    every variant in the second file.
- **2026-10-05. Two more choices the registered text left open, fixed before any calibration has
  run.** No threshold changed.
  - *Which copy rate.* Section 2 registers copies of 256 MiB and 1 GiB in each direction and does
    not say which one the model uses. The model uses the **1 GiB rows** (`B_h2d_1GiB`,
    `B_d2h_1GiB`), the larger copy being the closer to a steady rate. Known limit of the model as
    registered: the copy of the scores is 0.4 to 12 MB, far smaller than either calibrated size,
    and a rate alone carries no fixed cost per copy. If that cost matters it will show as a
    positive D in the `resident` scope at the smaller N, and it is reported as such, not absorbed.
  - *Which job's constants judge H1.* D is computed with the constants measured by the
    calibration step of the **same job as the sweep** (job C1's own calibration file), in line
    with rule 1. The table of section 8, computed from job C0, is the prediction published before
    C1, and the drift of each constant between the two jobs is reported. Reason: the two jobs may
    run on different nodes.
  - The author may replace any choice in this entry until job C0 is submitted, not after. C0
    shows the calibration and timings at sizes H1 is judged on, so no choice stays open past it.
  - *The four constants, by name.* The model reads `t0`, `B_read_fp32`, `B_h2d_1GiB` and
    `B_d2h_1GiB` from the calibration file, each as the median over its timed repetitions on device
    0. The 256 MiB rows, `B_read_int8`, `t0_host`, `t0_batched` and `event_floor` are reported
    beside them and enter no registered test.
  - *What is seen before the second commit.* Job C0 ends with a five-repetition pilot of eleven
    configurations (`jobs/c0_pilot.txt`), and several of them fall on points a hypothesis is judged
    at: `gpu_warp` at N = 3×10^6 in both formats (H1, and the GPU side of H2); `cpu_simd_omp` at
    16 threads requested at N = 3×10^6 in both formats (the CPU side of H2, so the whole H2
    comparison at that N is seen; C0 asks for 64 cores and its rows record the thread count that
    ran); `gpu_warp` at N = 1,000 in both formats (the registered ratio at small N); `two_stage`
    at N = 10^6 with windows 101 and 100,000 and at N = 3×10^6 with window 101 (H6; its
    `kernel1_ms` is the `int8` scan of `gpu_warp`, so H1's `int8` kernel time at 10^6 is seen as
    well); also `cpu_simd_omp` at one thread at N = 10^6 in `fp32` and `gpu_tree` at N = 10^5,
    which enter no registered test. The calibration file of the same job is seen too: it is the
    input to section 8, and its two read rates, `B_read_fp32` and `B_read_int8`, bear on H1's
    ratio clause. The pilot rows exist to show that the largest allocations and the four
    implementations job C1 times work on the node. They are seen before section 8 is filled,
    every threshold they bear on is in the first commit, they are in a file named `c0pilot`, and
    no number in the paper is taken from them.
- **2026-10-05. H8 added, before any index was built on any slice of this corpus.** Spec v3,
  change C13 (`spec_changelog.md`). The literature check behind it is section 8 of
  `../literature/related_work.md`: returning the exact top K is not new, and H8 does not say
  it is. H8 is context for H4. No earlier threshold changed. Written knowing:
  - the recorded exact scores: the tenth and the eleventh are within τ for 31 of the 1,000
    queries, within 1e-6 for one (4.8e-7 apart), and never equal; the smallest gap between the
    tenth and the hundredth is 0.043, so the saved top 100 always holds every row the tie rule
    accepts;
  - the recorded 8-bit result: the scan alone misses, by row identity, on 49 of the 1,000 queries
    (recall 0.995), and the certified window on none;
  - one published figure for pgvector's own HNSW: recall 0.968 at ef_search 40 with m = 16 and
    ef_construction = 256 on the ANN-Benchmarks set `dbpedia-openai-1000k-angular` (a blog post of
    2024-03-18; another build parameter, another implementation, another dataset).
  - No index library was installed in `analysis/` when this was written. The pilot on the 10^5
    corpus (build time, build determinism, the counters, the gate) runs after this entry is
    committed, and its recall changes nothing above.
  - The author may change the two thresholds until this entry is committed, not after.
- **2026-10-08. Job C0 resubmitted with 64 cores.** The first submission (job 1197006, 2026-10-07)
  asked for 16 cores, received cores 0-7 and 32-39, and stopped at the binding check because the
  GPU's NUMA node (cores 16-31) had none of them. It stopped before `--validate`, the calibration
  and the pilot, so nothing was validated or timed and no CSV was written; the only files it left
  are `results/slurm-1197006.out` and `.err`, which hold the node probes and the binding failure. `jobs/c0_calibrate.sbatch` now asks for all 64 cores of the node,
  as job C1 does, so the allocation always holds the GPU's own 16. The sentence above that said
  "C0 asks for 16 cores" was changed to match. No threshold and no model choice changed.
- **2026-10-27. H8 clause (c) and H10 added (spec v4, changes C14 and C15).** No earlier threshold
  changed. The thresholds are the author's to set until this entry is committed, not after. Written
  knowing:
  - for (c): one-thread FAISS times on the author's laptop (Apple M5 Pro, the window-check build,
    `../research/2026-10-27_hnsw_window_check/`): median 0.170 ms at efSearch 40 with 41.1% of the
    queries missing, 1.90 ms at 640 (10.5%), 4.00 ms at 1,280 (6.3%), 9.11 ms at 2,560 (3.2%), 23.8 ms
    at 5,120 (1.8%). On that laptop (c1) would land at efSearch 2,560 and (c2) at 640. On these
    numbers both clauses are expected to hold at any plausible core speed: the smallest share on the
    grid is 1.8%, at 5,120, and (c2) would fail only on a core about 4.5 times faster than the
    laptop's. So the two clauses record the size of the gap under registered rules more than they
    test it. A tighter (c1), for example 2.5%, would fail on a core more than about 2.1 times faster.
    The choice is the author's, before the commit. Also known: the window-check
    build's misses are spread over ranks 1 to 10 and need efSearch up to 81,920 to find. Task 008's
    registered 10^6 run finished on 2026-10-27 before this entry was committed, and its results
    were seen: build A misses on 411 queries at efSearch 40 and 105 at 640; build B on 415 and 103;
    H8 (a) is invalid by its recall floor (build B's mean recall 0.8974 against 0.90) and H8 (b)
    holds (`../../results/offline/VERDICT_H8.md`).
  - for H10: at 10^6, K = 10, the median, 99th percentile and largest W_cert are 31, 83 and 94
    (W_cert/K 3.1, 8.3, 9.4); at K = 100 they are 331.5, 637 and 765 (3.3, 6.4, 7.7). The median λ
    is 27.0 at K = 10 and 27.05 at K = 100, and the median δ is 0.0216, so the model at the medians
    gives 32 and 321. No per-query λ and no K other than 10 and 100 had been computed.
- **2026-10-27. H8 (a): a disclosed departure from the registered consequence, decided by the author
  after the 10^6 result was seen.** No threshold, floor, grid or verdict changes.
  - *What was registered.* "If mean recall at efSearch = 40 is below 0.90 in either build, the build
    is re-examined (metric, parameters, row mapping) and (a) is reported as invalid", and "If the gate
    fails, or (a) is refuted or invalid: the paper carries one sentence in its threats and no result
    paragraph."
  - *What happened* (`../../results/offline/VERDICT_H8.md`). Build A: 411 of 1,000 queries miss at
    efSearch 40 (Wilson 38.1% to 44.2%), mean recall 0.9031. Build B: 415 miss (38.5% to 44.6%), mean
    recall 0.8974, below the floor. So (a) is **invalid**, and it stays invalid. (b) holds in both
    builds. The re-examination found the metric, the parameters and build B's row map as registered:
    both sidecars, and a gate that searched each index's own stored vectors through its row map with
    no query differing by row identity (Task 008, Phase 3.2).
  - *The departure,* decided by the author on 2026-10-27 ("go with option 2"): the consequence clause
    is not followed. A paper may carry a result paragraph on H8 on five conditions. (1) It says that
    H8 (a) was registered and was voided by its own registered recall floor, and gives build B's
    recall and the floor. (2) It reports the re-examination and what it found. (3) The miss shares
    of both builds are shown as observed numbers and labelled as not a registered verdict. (4) H8 (b)
    is stated as registered. (5) No sentence says that (a) holds, and the keys say "invalid".
  - *Reason.* The floor applies rule 5 to recall: it exists to catch a broken instrument. The
    re-examination shows the instrument as registered, so the low recall is a property of the index
    at these parameters, not of the measurement. Leaving the observation out would hide a measured
    property of the index; calling it a registered result would misstate the registration. This
    entry records the departure before any text that uses it is written.
- **2026-10-27. H8 clause (c): three clarifications before job C3, from its code review.** Written
  before C3 was submitted; no C3 number existed. No threshold, reference time or grid changed.
  - *Which median.* An effort's "median time per query" is the median over all of its timed searches
    (every timed pass of every query). Its 95% interval is a percentile bootstrap over queries
    (rule 3's 10,000 resamples and seed 810, each resample drawing 1,000 queries with replacement and
    keeping all of their timed rows), because the passes repeat the same queries and rule 2's
    order-statistic interval would treat repeats as independent. The 99th percentile over queries is
    taken over each query's own median across its passes. A clause's matched effort is chosen by the
    point median.
  - *Which node.* "The node that ran the scan" means a node of that type, `gpu-h100sxm`. C1 ran on
    g011; C3 may run on any node of the partition. The sidecar names the host, and the paper says
    whether it was the same one.
  - *What the clock holds.* FAISS's own per-call work is inside it: the Python wrapper's two output
    arrays, and, in the HNSW search, the per-call table of visited nodes. The cost of the call alone
    is measured on its own (the null calls) and reported beside the times, never subtracted.
- **2026-10-27, 22:50. Which run judges H8 (c): job C3, or its fallback C3b.** Registered before C3b
  was submitted and before any C3 or C3b number existed. No threshold changed. Job C3 (1216040, a whole
  `gpu-h100sxm` node with one GPU allocated, as registered) was pending with no start estimate: every
  H100 of both GPU partitions was allocated. The author chose to run a fallback beside it ("both so
  we can have preliminary results"): job C3b, the same code at a whole commit, without a GPU and on
  16 cores of a `gpu-h100sxm` node other jobs share (spec v4 §17 as amended the same day).
  - **H8 (c) is judged on C3** if C3 completes by 2026-10-29 18:00 EDT. Otherwise it is judged on C3b,
    and every C3b number in the paper says "16 cores of a shared `gpu-h100sxm` node, no GPU
    allocated", with a threats sentence on the neighbours' load.
  - If both complete, both are reported; the paper uses the one this rule names and gives the other
    beside it, with the difference between them.
  - C3b's results are preliminary until that cutoff. They may be read and shared, but no threshold,
    reference time, grid or rule above changes because of them.
- **2026-10-28. H11, H12 and H14 added (spec v4 amendments C16 and C17).** No earlier threshold
  changed. The thresholds are the author's to set until this entry is committed, not after. No line
  of the device arms' code had run on a GPU when this was written, and no C4 number existed. Written
  knowing:
  - for H11: job C1's phases of the frozen `two_stage` at N = 10^6, W = 101 (Task 011 §0.4,
    `../experiments/001_device_selection/notes.md`): `kernel1_ms` 0.822, `d2h_ms` 0.088 to 0.091,
    `select_ms` 10.20 to 10.21, `gather_ms` 0.039, `h2d2_ms` 0.031, `rescore_ms` 0.008, `d2h2_ms`
    0.010, total 11.22 ms; `gpu_warp` `int8` `kernel1_ms` 0.822 ms; the two C1 runs disagreed on the
    host's selection at W = 38 (10.2 ms in run a, 25.6 ms in run b). Also Task 011 §0.5's planning
    estimates, which are not measurements: the selection 0.03 to 0.1 ms, and a whole query of
    `two_stage_gpu_res` 0.9 to 1.0 ms. At C1's scan time, (b)'s bound is 0.99 ms, inside that
    estimate, so (b) is a real test and may fail; 1.5 × would allow 1.23 ms. (a)'s 0.1 ms is the top
    of the estimate. (c) holds if the device pipeline takes at most 1.40 ms.
  - for H12: the offline window widths at 10^6 and K = 10 (median 31, 99th percentile 83, largest 94;
    the 2026-10-27 entry above), so a capacity of 101 is expected to need no fallback pass on these
    queries. The method's exactness is proved (spec v2 §22) and was validated at N ≤ 4,097 on
    synthetic data; no device arm had answered a real query.
  - **The author's choices (2026-10-28, 07:55).** H11 (b) kept at 1.2 × (offered 1.5 ×, with the
    note that 1.2 × sits at the edge of the estimate). H14 (a) raised from the proposed 5% to 10%,
    because 5% would hold for almost any GPU time. H14 (b) kept at 10 × (offered 20 ×).
  - for H14: the preliminary HNSW numbers of job C3b (1216060, node g014, shared with another user's
    jobs; Task 009, 8.1b), median time per query and queries that miss out of 1,000: efSearch 160,
    0.861 ms, 227; 200, 1.039 ms, 203; 400, 1.899 ms, 137; 1,280, 5.694 ms, 63; 2,560, 11.350 ms, 32;
    5,120, 24.459 ms, 18 (1.8%). Near 1 ms about 20% of the queries miss. Also C1's 0.822 ms 8-bit
    scan, which bounds T_gpu from below. On these numbers (a) holds for any T_gpu below 11.35 ms
    and is refuted from there (efSearch 2,560: 3.2%, Wilson upper end 4.5%), so (a) records the size
    of the gap more than it tests it, unless the device pipeline is as slow as the host one; a 10%
    threshold would be refuted only from about 5.7 ms (efSearch 1,280: 6.3%). (b) holds if T_gpu is
    at most 2.45 ms; a 20 × bound would need at most 1.22 ms, which the planning estimate meets with
    about 20% to spare. Job C3 had not run; its times may differ from C3b's by the neighbours' load.
    The comparison is one H100 against one CPU core, and H14's wording says so.
- **2026-10-28. Which C4 run judges the timing clauses (H11, H14), and the hardware record.**
  Registered before either C4 run was submitted and before any C4 number existed. C4 is submitted
  twice (spec v4 §17): on a whole node (all of its cores, one GPU), and on one GPU with 16 cores of a
  node other jobs may share. Neither asks for `--exclusive`, and either may land on an H100 SXM
  (`gpu-h100sxm`) or an H100 NVL (`gpu-h100`). The author asked for the hardware to be recorded so
  that the paper can reason about GPUs that were not run.
  - **The timing clauses are judged on the whole-node run** if it completes by 2026-10-30 12:00 EDT.
    Otherwise they are judged on the 1-GPU run, and every number from it is labelled with its node
    sharing and its GPU model.
  - If the judging run is on an H100 NVL, the clauses are judged on it and the paper names the GPU.
    Each run's hardware record (spec v4 §17) and its calibration file are part of the result.
  - Rule 4 asks C1's two runs to agree; they were two orders of one configuration on one node. C4's
    two runs differ in their conditions, so rule 4 is not applied to the timing clauses: the named
    run judges, and the other is reported beside it with the difference. The author approved this
    departure on 2026-10-28, 07:55 ("One run judges"). H12 is judged on every run
    that completes, as its own text says.
  - If neither run has completed by the cutoff, H11, H12 and H14 are "not tested" in the IWBDR-6
    paper (Task 011 §0.5's cut rule), and no estimate stands in for them (rule 6). For the final, the
    whole-node run judges if it exists, otherwise the 1-GPU run.
  - H14 also depends on the run that judges H8 (c); that rule (2026-10-27, 22:50) is unchanged.
- **2026-10-29, 02:34. Job C3 may also run on a `gpu-h100` node.** Logged before any C3 number
  existed; no threshold, grid, reference time or cutoff changed. At 02:31 SLURM estimated C3
  (1216040) would start on 2026-10-31 at 13:00, after the 2026-10-29 18:00 cutoff of the rule of
  2026-10-27, 22:50. On the author's word ("try another h100 partition"), its partition was widened
  with `scontrol update` from `gpu-h100sxm` to `gpu-h100sxm,gpu-h100`; the estimate became
  2026-10-29 12:35. The job, its script, its request (a whole node: 64 cores, 96 GB, one GPU) and the
  binary are unchanged.
  - A `gpu-h100` node (two H100 NVL) has the same CPU model as the `gpu-h100sxm` nodes and as C3b's
    and C4's hosts (Intel Xeon Platinum 8462Y+, 64 cores), so the one-core HNSW and IVF times stay
    on the same processor as the runs they are compared with. The job log and the sidecar name the
    host and partition, and the paper names them.
  - The `gpu-h200` partition was considered and not used: its processor model is not recorded, and
    a different processor would change the CPU times H8 (c) and H14 read.
  - The rule of 2026-10-27, 22:50 is otherwise unchanged: C3 judges H8 (c) if it completes by
    2026-10-29 18:00 EDT, wherever it ran; otherwise C3b judges.
