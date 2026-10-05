# Round 3, answers and votes: Feasibility and approach

> Research-team record, 2026-10-04. This is one member's position at one point in the debate, not a decision.
> The outcome is in `40_verdict.md`; what was approved is in `50_approved_plan.md`. Figures quoted here are
> derivations, estimates or a small pilot, never benchmark results.

# FEAS — Round 3: answers, concessions and votes

All timings below are estimates derived from the smoke-job constants in `09_verified_environment.md` (2,754 GB/s HBM, 55.2 GB/s H2D pinned); none is a benchmark result.

## 1. Answers

**Q-IEEE-to-FEAS-1, Q-LIT-to-FEAS-1, Q-COURSE-to-FEAS-1 (who types the code).** I concede: the 45–55 h were total person-hours with no AI/author split.
- Under the second addendum the unit is author hours; the costing is in M10 and fits 20 h only with the cuts listed there.
- If the author must hand-write every kernel, nothing close to Tier A fits. What fits is `gpu_warp` in FP32 and int8 (about 60 lines), a scalar CPU loop with OpenMP pragmas, and the offline study; the 6×256 arm appears in the talk only.
- If C0 slips past 10-09, the 6×256 sweep dies first. Every hypothesis is tested on `gpu_warp`, and the 6×256 arm at a predicted 25–50% of bandwidth would confound the 32/b test. Build order therefore flips: `gpu_warp` first, 6×256 second.

**Q-IEEE-to-FEAS-2, Q-LIT-to-FEAS-4 (CPU in reduced formats).** Yes: `cpu_simd_omp` reads int8 natively (FP16 is optional).
- My estimate of int8 decode is about 3 uops per 16 elements, roughly 37 GB/s of int8 bytes per core in cache (unverified, measured in C0).
- That is above one core's DRAM share, so the CPU stays DRAM-bound in both formats and the bytes-per-element term cancels.
- I concede my Round 2 M1(c) clause "narrower elements create it" is wrong.
- The verdict depends on thread count instead. A 16-core NUMA domain has about 4 DDR5 channels (about 154 GB/s theoretical), above LIT's 54 GB/s threshold; one thread at roughly 10–15 GB/s is below it.
- The testable form is a break-even thread count p* of about 4–6: the streamed GPU wins only against fewer than p* local threads.

**Q-IEEE-to-FEAS-3 (device-resident scope).** I concede. The spec (lines 1099–1105) already times H2D, kernel 1, kernel 2 and D2H separately in every repetition, so all three scopes are sums over the same CSV row. Device-resident becomes the headline scope at no extra cost.

**Q-IEEE-to-FEAS-4 (placeholders).** I concede the wording and accept IEEE's condition.
- Model lines are drawn only from in-binary C0 constants, dashed, with no markers.
- Measured points are markers with intervals.
- Before C0 the axes are empty and marked PENDING.
- Smoke-constant predictions go in a git-committed predictions file, never in the paper.

**Q-LIT-to-FEAS-2 (what can surprise).** Five things can:
- the int8 kernel ratio (decode-bound or bandwidth-bound);
- `gpu_warp`'s fraction of the HBM bound (the H100 load-concurrency preprint says this is not safely predictable);
- CPU bandwidth under the cores SLURM actually grants, which decides p*;
- the launch and L2 plateau;
- the window width W(b).

The streamed scope needs no sweep of its own, so no hours move. cuBLAS SGEMV gets a link probe only.

**Q-LIT-to-FEAS-3 (re-rank claims).** The paper can claim only non-bandwidth statements at re-rank depth.
- At W ≤ 8,000 the kernel is launch- and L2-bound, so reduction buys nothing in kernel time.
- A streamed re-rank costs W × 6,144 B over PCIe: about 0.89 ms for Das et al.'s M = 8,000 at our dimension.
- Bandwidth claims apply to N ≥ 10^5 only. Unqualified "re-ranking" should leave the title.

**Q-COURSE-to-FEAS-2 (ε sweep tier).** I concede. The offline ε and bit-width sweep moves into the core at about 0.5 author hours. Streamed 10^7, pageable and the `gpu_serial` sweep leave it.

**Q-COURSE-to-FEAS-3 (does "loses by less" satisfy the rubric).** Yes, if the paper leads with GPU-versus-GPU gains: kernel time, load time and vectors per GPU (about 13.7M in FP32 against about 55M in int8). The streamed loss to a fair CPU is reported as a confirmed prediction.

## 2. Round 3 additions

### (a0) Attack on the coordinator's candidate

1. **Prior art sinks the novelty.** I read the VA-file paper text this session.
   - It computes "upper and lower bounds on the distance" from per-dimension approximations, filters, then visits survivors in lower-bound order for an exact result.
   - It uses 8 bits per dimension in its real-data figure, and reports that at N = 500,000 "less than 0.1% (=500) of the vectors remain".
   - With uniform cells the inner-product bound is exactly coarse ± ε‖q‖₁, so the candidate is the VA-file restated.
   - RaBitQ covers the probabilistic fallback: it re-ranks only when the bound cannot exclude a candidate (search summary only; I did not open the paper).
2. **The knob is not continuous.** In a fixed-rate code, bytes depend on bit width, not on ε. "T(ε) has an optimum" collapses to comparing two or three widths.
3. **The saving is small where real data exists.** At N = 10^6 resident, an exact FP32 scan is about 2.2 ms and an int8 scan about 0.56 ms. The two-stage design matters only beyond FP32 capacity (above about 13.7M vectors per GPU), where we have only synthetic data. Timing and window evidence meet only by extrapolation.
4. **Selection costs kernels.** K-th-best selection, band compaction and gather are new kernels. Done on the host, the selection would dominate the scan.
5. **The null is strong.** Plain int8 reportedly retains about 99% without rescoring, so the certificate buys a guarantee, not visible quality.

The coordinator's fear that the bound is too loose at D = 1,536 is probably unfounded. My derivation, to be tested offline: with range-fitted ε on unit-norm data, the bound is about 0.003 × k, where k is the fitted range in per-dimension standard deviations, independent of D. That is about 0.02 at 8 bits (non-vacuous) and about 0.3 at 4 bits (vacuous). It is about 54 times the RMS error.

**What survives:**
- an offline analysis of certified, probabilistic and minimal windows against bit width on real embeddings, labelled as a VA-file-style bound in SZ vocabulary;
- a gather-rescore mode of `gpu_warp` (about 20 lines);
- two-stage time composed from primitives the sweep already measures.

It is M4's fidelity analysis, not a novel algorithm.

### (a) The author's wide-window idea

It is sound, but weaker than it sounds.
- **No baseline window.** The index is out of scope, so there is nothing to widen from. The window must be defined by our own coarse scan.
- **Trivially true when resident.** The whole 10^6 corpus is exactly scorable in about 2.2 ms, so the window is the corpus and there is no trade-off to study.
- **Relevance is unmeasurable in budget.** "More relevant matches" needs judged queries embedded through the OpenAI API and a question-answering evaluation. The midterm can claim fidelity to the exact ranking only.
- **Already published.** Das et al. (arXiv HTML fetched this session, read through a summariser):
  - an FP8 coarse scan runs over the full corpus;
  - a GPU re-rank then scores M = 8,000 candidates (K = 1,000, r = 8) whose FP16 vectors are gathered from host RAM;
  - r is validated empirically, not derived;
  - shards hold 35M documents on H200s;
  - no CPU baseline, PCIe timing or multi-GPU result is reported.

**What makes it science:**
- **Window per latency budget.** Predicted width per millisecond is about 448k FP32 candidates resident, about 9k streamed, and four times each in int8.
- **Window per bit width.** The width needed for the exact top K follows from ε and the measured score-gap distribution.
- **One figure.** Recall against latency with W as the parameter, and production's fixed r marked.

It answers "scale" only partly: it gives a corpus-scale scan and four times the capacity. Multi-GPU remains unanswered unless idea B1 runs.

### (b) Two further ideas

- **B1: four-GPU single-node shard scan** (midterm stretch at about 2 author hours and a separate job; core of the final with MPI). Hypothesis: a resident scan weak-scales at 0.9 efficiency or better, while concurrent pinned loads do not because host memory bandwidth is shared, so reduction's streamed benefit grows with GPU count.
- **B2: link break-even for a real SZ-family GPU compressor** (final; the midterm supplies only the offline ratio). Hypothesis: variable-rate coding pays only on links slower than the decompressor. It is predicted to lose on PCIe at embeddings' ratio and to be open on the network, which is gZCCL's premise.

## 3. Follow-up

- **F-FEAS-to-LIT-1.** Is there a published filter-selectivity or window-versus-bits measurement on unit-norm text embeddings of 1,024 dimensions or more, or a GPU VA-file? If so, H4 is replication.
- **F-FEAS-to-COURSE-1.** If the instructor requires author-written kernels, do you accept the fallback above (`gpu_warp` in two formats plus the offline study)?
- **F-FEAS-to-IEEE-1.** `gres.conf` has no `Cores=` mapping and both smoke jobs got cores split across sockets. If C0 shows the same at 16 cores, is H3 reported as unresolved or re-run at 8 local threads?

## 4. Final vote

**M1 (confidence high).** Thesis: exact scoring is bytes over bandwidth, so reduction sets how wide an exactly scored window a latency budget affords. Tolerances are fixed before C1.
- **H1:** the calibrated model predicts T within ±20% for N ≥ 10^5.
- **H2:** int8 kernel speedup lies in 3–4× at N ≥ 10^5 and is about 1 at N ≤ 10^3.
- **H3:** streamed GPU loses to 16 local threads in every format; p* is about 4–6.
- **H4:** the probabilistic window is within 2× of the minimal window; the certified window is non-vacuous at 8 bits and spans the corpus at 4 bits or fewer.
- **H5:** the previous-dimension predictor raises entropy; lossless gives about 1.1–1.3×; SZ3 and SZx at matched ε stay under 6×.

**M2 (medium).**
- **Drop:** certified window (VA-file), bound-driven re-rank (RaBitQ), coarse-then-exact on GPU (Das et al.), PCIe dominance, and the threshold concept.
- **Claim:** the calibrated model including window predictions, the ε-to-window analysis on real 1,536-dimension embeddings, and the SZ negative result with its mechanism.
- **Tier:** a course paper now.

**M3 (high).** Q = 1.
- **Arms:** FP64 oracle; `cpu_simd_omp` in FP32 and int8 at 1, 2, 4, 8 and 16 threads; `gpu_warp` in FP32 and int8 with gather mode; 6×256 in FP32 at three N values.
- **Sweep:** N from 10^2 to 10^6 plus the residency-knee points; three scopes from one sweep.
- **Deferred:** Q sweep, tiled arm, device top-K, MPI.
- **Cut:** pgvector.

**M4 (high).**
- **Code:** int8 SZ quantizer with Δ = 2ε, R = 127 and a per-dimension-mean predictor, scored in registers.
- **Exceptions:** clipped, with one stored float per candidate (the clipped-residual norm) added to that candidate's bound. This keeps a fixed stride and a valid bound; it is my proposal, untested.
- **Offline:** ε and bit-width sweep (16, 8, 4, 1), predictor comparison, entropy, zstd with bitshuffle, SZ3 and SZx at matched ε if they build.
- **Metrics:** ratio, maximum and RMS score error against the bounds, recall@10, window width.

**M5 (high).** `cpu_simd_omp` is the only denominator. cuBLAS gets a link probe. `gpu_serial` is one row or nothing. Production's fixed r appears as reference marks.

**M6 (medium).** Synthetic data for timing. Real data for fidelity: the 100k slice first, then 1M. Queries are held-out corpus rows with an FP64 oracle. No relevance claims.

**M7 (high).** At least 30 repetitions where cheap; median, order-statistic 95% interval and minimum; launch batching; in-binary calibration; a committed predictions file; two jobs. Core placement is logged and listed as a threat.

**M8 (high).** One element per week, as in LIT's Round 2 list, plus the OpenMP thread sweep for p*.

**M9 (high).** As settled: IEEEtran, six pages, AI-written draft with disclosure. Dissent recorded: disclosure does not obviously cure "cannot share solutions or code in either direction"; ask on 10-06.

**M10 (medium).** The cut line is 20 author hours.

| Author activity | Hours |
|---|---:|
| Approve spec v2 one-pager, flags, predictions | 1.5 |
| Instructor questions on 10-06 | 0.5 |
| Supervise builds and learn the code for the talk | 5.0 |
| Review the offline study | 1.5 |
| Campaigns C0, C1, C2 plus one retry | 2.0 |
| Review results against predictions | 1.0 |
| Revise the draft into own voice | 6.0 |
| Contingency | 2.5 |
| **Total** | **20.0** |

- **Talk:** about 3 h more, after 10-17.
- **Below the line:** B1 (2 h), cuBLAS beyond the probe (0.5 h), FP16 timed (0.25 h), 10^7, Q sweep (4 h or more), device selection kernels (3 h).
- **Cut order if late:** C2, then 6×256, then the thread sweep.

## 5. Consolidated approach

**Thesis.** On an H100, exact embedding scoring costs bytes over bandwidth, so error-bounded reduction determines how wide an exactly scored window a latency budget affords, and its error bound determines how wide that window must be.

**Hypotheses.** H1–H5 above, committed with tolerances before the sweep.

**Midterm experiments.** One sweep at Q = 1, N from 10^2 to 10^6, giving three scopes from per-phase timings. Arms: `gpu_warp` in FP32 and int8 with gather-rescore, 6×256 as the ablation rung, and `cpu_simd_omp` across 1–16 threads. An offline study on real embeddings supplies fidelity, window width, entropy and the SZ comparators. Two-stage time is composed from measured primitives.

**Data reduction.** The SZ quantizer at fixed rate, scored in the compressed domain, with a per-candidate bound and a VA-file-style window, credited as such.

**Course coverage.** Week 1 scale and capacity; week 2 shared memory, barriers and host–device flow; week 3 warps, coalescing and residency; week 4 the OpenMP thread sweep; week 5 the full compression pipeline.

**Biggest risk.** Hours: 2.5 h of contingency absorbs one failed campaign and nothing else. An instructor ruling against AI-written kernels would halve the scope.

## Notes for the caller

- **Memory not updated by me.** This role is read-only. `midterm-paper-decisions-2026-10.md` already holds the second addendum's facts. Round 3 votes are positions, not decisions, and should not be stored as such.
- **Runway connectors.** The claude.ai Runway connectors need authorising in claude.ai connector settings and are unavailable until then; they were not needed.

### Critical Files for Implementation
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/tiran_project/cuda_vector_similarity_benchmark_spec_final.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/CLAUDE.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/jarvis/09_verified_environment.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/course_slides/course_knowledge_base.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/smoke/hello_gpu.cu

Sources:
- [Weber, Schek and Blott, VLDB 1998 (PDF text read)](https://www.vldb.org/conf/1998/p194.pdf)
- [Das et al., arXiv:2608.28968 (HTML fetched)](https://arxiv.org/html/2608.28968)
- [Gao and Long, RaBitQ, SIGMOD 2024 (search summary only)](https://dl.acm.org/doi/abs/10.1145/3654970)
