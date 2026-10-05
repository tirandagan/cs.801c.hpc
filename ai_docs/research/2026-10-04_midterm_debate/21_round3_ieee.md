# Round 3, answers and votes: IEEE publishability and paper craft

> Research-team record, 2026-10-04. This is one member's position at one point in the debate, not a decision.
> The outcome is in `40_verdict.md`; what was approved is in `50_approved_plan.md`. Figures quoted here are
> derivations, estimates or a small pilot, never benchmark results.

# IEEE — Round 3: answers, concessions, votes

**Not done.** I did not update memory: this role is read-only. `midterm-paper-decisions-2026-10.md` already holds the second addendum. Facts for the parent to add are under Notes. I wrote no plan file.

## 1. Answers

**Q-LIT-to-IEEE-1.** I concede. With a DRAM-bound CPU reading the same format, b cancels, and at Q=1 only residency removes the PCIe term. Q creates a crossover only once the CPU turns compute-bound, so H2 is untestable at Q=1. Its replacement is the null: streamed GPU never beats `cpu_simd_omp`.

**Q-LIT-to-IEEE-2, Q-COURSE-to-IEEE-1, Q-FEAS-to-IEEE-1.** I drop the above-ridge half of H1 first. It is deleted from Table IV and stated in Future Work as a prediction for the final. What survives:
- H1 below-ridge (kernel-only ratio);
- H2 as the null;
- H3 and H4, both offline.

Framing 1 survives; Q=1 is where "bytes, not flops" is cleanest.

**Q-LIT-to-IEEE-3.** For FP32 timing, none: Wilkinson's method predicts it, so label that half "replication on an embedding-shaped GEMV". Three results are not predictable from those three papers:
- the int8 kernel's shortfall from 4×, and its cause;
- the window width W under a worst-case bound on 1,536-d embeddings;
- SZ-family ratios on embeddings.

The midterm claims measurements and no novel technique.

**Q-LIT-to-IEEE-4.** Settled by the author: AI drafts, he revises. I concede my Round 2 "author writes every sentence". IEEE requires disclosure "in the acknowledgments section", the system identified and the sections named; its scope explicitly includes code. The syllabus clause on code is still open and needs the instructor's written answer on 10-06.

**Q-COURSE-to-IEEE-2.** I concede: previous-value only is not credible to an FZ-GPU author. All of the following are offline, with no sbatch:
- previous-dimension and per-dimension-mean predictors;
- lag-1 autocorrelation along both axes (dimension and row);
- bitshuffle plus zstd on the codes;
- SZ3 or SZx at matched ε, only if they build in under an hour.

**Q-COURSE-to-IEEE-3.** No, "publishable" is not a midterm goal. I would drop:
- the formal artifact appendix;
- a second dataset or GPU;
- the third campaign.

Reproducibility comes free instead: C0 and C1 both run calibration, and C1 runs the sweep twice in randomized order.

**Q-FEAS-to-IEEE-2.** No fitted constant; the fraction of bound reached (η) is reported as an outcome.
- **Calibrated independently, in-binary:** t0, B_pcie (H2D and D2H), and B_read from a read-only sum kernel (not memcpy).
- **H1 refuted** if the CI upper end of the int8/FP32 kernel-only ratio is below 3.4 (0.85 × 4) at N ≥ 10^5.
- **Kernel-only model refuted** if measured time exceeds prediction by more than 15%. Hong and Kim's 13.3% application error is the anchor.
- **Streamed scope** is about 98% transfer, so it is a check, not a hypothesis.

**Q-FEAS-to-IEEE-3.** One decision differs: `cpu_simd_omp` reading the reduced format. A scalar baseline would grade acceptably; it would not survive review. Everything else publishability asks for is free (committed predictions, named denominators, intervals from existing rows). It gets no dedicated hours.

## 2. (a0) Attack on the coordinator's candidate

1. **It is not new** (all four confirmed from search summaries or the PDF; landing pages not opened except Xiang).
   - VA-file (Weber, Schek, Blott, VLDB'98): scan scalar-quantized approximations, bound each candidate, filter, refine exactly.
   - FEXIPRO (SIGMOD'17, DOI 10.1145/3035918.3064009): exact top-K inner product by sequential scan with integer-approximation upper bounds.
   - Xiang, Tang, Yang (SIGIR'19, DOI 10.1145/3331184.3331376; PDF read): exact inner-product retrieval on CPU-GPU, with transfer reduction and early termination.
   - RaBitQ (DOI 10.1145/3654970): the error bound decides which candidates get exact distances.
   - "Certified window" as a named contribution must go.
2. **The bound is loose** (my derivation, not a measurement).
   - δ = ε‖q‖₁, and ‖q‖₁ ≈ √(2D/π) ≈ 31 at D=1,536. Worst case over RMS is about 54.
   - Range-fitted int8 gives a band 2δ ≈ 0.25·x_max in cosine units; 4-bit gives about 4.5·x_max.
   - So nothing below 8 bits can be certified.
   - "T(ε) has an optimum" collapses to two fixed-rate formats.
3. **The midterm scale does not need it.**
   - 10^6 FP32 vectors are 6.1 GB of 80 GB.
   - From the smoke constants, an FP32 scan is about 2.2 ms and int8 about 0.56 ms (model lines, not results).
   - The gain is at most 4×, the same number as plain int8.
   - Its real value is capacity (about 13M against 55M vectors per GPU), which a 1M corpus cannot show.
4. **Hidden cost.** Finding the K-th best of N coarse scores is not a bytes-over-bandwidth term. Johnson et al. treat k-selection as the hard part.
5. **The certificate is a theorem.** Experiments can only check the implementation, and FP32 rounding must be added to δ.

**What survives.** Keep it as the organizing experiment, relabelled "VA-file-style filter-and-refine under an SZ error bound".
- The error bound then does work: a guaranteed top-K is a preserved quantity of interest, which is the grader's vocabulary.
- The decisive measurement, W_cert against the empirical W_99, is offline numpy.
- It composes from sweeps already planned: scan = device-resident int8 at N ≥ 10^5; rescore = streamed FP32 at N = W ≤ 10^4. That also gives both N regimes one role each.

It answers "improvement to the approach". It answers "scale" only through a capacity table. It does not answer "CUDA innovation".

## 3. (a) The author's wide-window idea

**Verdict: weaker than it sounds as stated.**
- With the same embedding scoring both stages, widening the exact window converges to brute-force top-K. Quality gain is capped at 1 minus first-pass recall.
- Das et al. already score the full corpus coarsely (window = N); I confirmed only the abstract. Quinn et al. already argue exact search helps RAG.
- "More relevant answers" needs a QA or qrels evaluation. That is IR, not HPC, and not in 20 hours. I expect an nDCG difference inside the interval (expectation, not data).

**Converted form, which is sound.** W is the independent variable.
- Recall@10 against the FP64 oracle as a function of W, per bit rate.
- W_99 against W_cert (the looseness ratio).
- The widest window inside a latency budget L: W_max = (L − t0 − T_scan)·B_pcie/(4D), compared with the CPU's.

In this form it joins the mandatory data reduction and stages multi-GPU for the final.

## 4. (b) Two further ideas

- **B1 (midterm, about 1 author hour, same job): packed-integer scan with `__dp4a`.** It does four int8×int8 products plus accumulate per instruction; the CUDA 12.8 Math API lists it (search-confirmed). Hypothesis: int8 reaches the 4× byte ratio only in the integer domain, because byte-to-float decode is instruction-bound. Integer scores are also bit-exact against the CPU. Cost: the query is quantized too, so δ widens.
- **B2 (final): shard-local filter-and-refine over 4 H100s and MPI ranks.** Only in-band candidates cross PCIe and the network. Hypothesis: bytes crossing scale with W, not N. This is the instructor's "multiple GPUs" and his gZCCL line.

## 5. Follow-ups

- **F-IEEE-to-LIT-1.** Does any paper run deterministic-bound filtering on GPU for text embeddings at D ≥ 768, or publish the rank-10 score-gap distribution? If yes, W is replication too.
- **F-IEEE-to-FEAS-1.** Price in author hours: the offline W study on a laptop slice, host selection against Thrust, and the dp4a variant. Which goes if the offline study exceeds 3 hours?
- **F-IEEE-to-COURSE-1.** Does a single-GPU midterm with a capacity table satisfy "appropriate scale", or must a 4-GPU run appear on 10-20?

## 6. Final vote

| Motion | Resolution | Confidence |
|---|---|---|
| **M1** | Thesis as in section 7. H1: int8 ratio ≥ 3.4×. H2: null. H3: error RMS within 10% of ε/√3, max never above ε‖q‖₁. H4: median W_cert(int8) ≤ 100·K at N=10^6, and W_99 ≤ 8K. H5: prediction plus entropy coding under 1.3× over fixed-rate int8. | Medium; H4 may fail |
| **M2** | No novel technique claimed. Timing is replication of Wilkinson; filter-refine is credited to VA-file and FEXIPRO; Das is the production counterpart. Course paper now. | High |
| **M3** | Q=1. Arms: FP64 oracle; `cpu_simd_omp` (FP32, plus int8 if it costs ≤1 author hour); 6×256 FP32; `gpu_warp` FP32, int8 and dp4a. Scan: N ∈ {10^5, 3·10^5, 10^6, 3·10^6} synthetic, kernel-only and device-resident. Rescore: N ∈ {10^2, 10^3, 10^4} streamed-pinned. Cut: FP16 kernel, `gpu_serial`, cuBLAS beyond a link probe, 10^7, pageable, multi-GPU. | Medium |
| **M4** | int8 SZ quantizer (Δ=2ε, per-dimension centre and range, exception rate reported, fixed-stride on device) as the filter stage, with exact FP32 rescoring. Offline on real embeddings: error statistics, W_cert, W_99, recall for r ∈ {1, 2, 4, 8}, a 4–12-bit sweep, plus the entropy study from Q-COURSE-to-IEEE-2. | High |
| **M5** | Round 2 position. | High |
| **M6** | Synthetic for timing. Real slice (≥100k, true neighbours, held-out rows as queries) for everything offline. W at three corpus sizes. | Medium |
| **M7** | ≥30 repetitions, median with order-statistic CI, launch batching, in-binary calibration, tolerances committed before C1, two campaigns. | High |
| **M8** | W2: 6×256. W3: `gpu_warp`, a three-rung table and the dp4a rung. W4: the OpenMP baseline. W5: the full pipeline with the bound in use. W1: the capacity table. | Medium |
| **M9** | The author's choice: AI-written IEEEtran draft, 6 pages. Acknowledgment names system, sections and level, code included; the system is cited. Table IV, `\result{}` macros, model lines only. | High on form |
| **M10** | 20 author hours, below. | Medium |

**Dissent recorded.** M3: the grader named multi-GPU, and a 4-GPU shard run is my first item below the line. M9: the code clause is unresolved.

**M10 cut line (author hours).**

| Item | Hours |
|---|---:|
| Decisions and instructor question (10-06) | 1.5 |
| Offline study, first, by 10-08 | 2.5 |
| Code walkthrough | 4 |
| C0 (10-09) and C1 (10-12), one resubmit | 3 |
| Revising the draft | 5 |
| Talk | 3 |
| Slack | 1 |

Below the line: FP16, cuBLAS, 10^7, a real-data two-stage GPU run, device-side selection, multi-GPU. Minimum viable paper: the offline half, C0 calibration and model lines.

## 7. Consolidated approach

**Thesis.** Exact top-K scoring on a GPU costs bytes moved per link. An error bound turns the full-precision scan into a reduced scan plus exact rescoring of a window whose width is set by the embeddings' score gaps.

**Hypotheses.** H1–H5 above, with thresholds committed before the sweep.

**Experiments.**
- Offline first: quantization error, W_cert against W_99, and the entropy and SZ negative result on real embeddings.
- Then two sbatch campaigns: calibration, then one sweep run twice.
- The sweep gives the int8 and FP32 scan at N ≥ 10^5, the streamed FP32 rescore at N ≤ 10^4, and a fair CPU.
- Total time is composed from measured parts and labelled as such.

**Data reduction.** An SZ-style int8 quantizer scored in the compressed domain, with dp4a as the CUDA-specific rung. Lossy storage, exact ranking.

**Course techniques.** Shared-memory tree, warp shuffle, coalescing, OpenMP reduction, the Week 5 pipeline, and scale-up versus scale-out.

**Biggest risk.** H4 fails and the corpus fits in FP32 anyway, so the paper reads as "int8 is 4× faster", which is the instructor's "too simple". Running the offline study first decides this by 10-08. If H4 fails, the looseness ratio and a probabilistic band become the finding.

## Notes for the calling agent

- **Memory facts to record:**
  - VA-file, FEXIPRO and Xiang et al. close off "certified window" as a novelty claim.
  - The Das et al. abstract does not state M = 8,000, H200 or r = 8; these remain UNVERIFIED from the body.
  - CoRECT (arXiv:2510.19340) benchmarks eight embedding-compression method types up to 100M passages; its abstract has no SZ or error-bound content.
  - `__dp4a` is listed in the CUDA 12.8 Math API.
- Round 3 positions are not decisions.
- The claude.ai Runway connectors need authorizing in claude.ai connector settings and are unavailable until then; they were not needed.

### Critical Files for Implementation
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/tiran_project/cuda_vector_similarity_benchmark_spec_final.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/CLAUDE.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/jarvis/09_verified_environment.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/course_slides/course_knowledge_base.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/tasks/001_batched_query_impact_analysis.md

Sources:
- [Weber, Schek, Blott, VLDB'98 (VA-file)](https://dl.acm.org/doi/10.5555/645924.671192)
- [FEXIPRO, SIGMOD'17](https://dl.acm.org/doi/10.1145/3035918.3064009)
- [Xiang, Tang, Yang, SIGIR'19](https://dl.acm.org/doi/10.1145/3331184.3331376) ([PDF read](https://acm.sustech.edu.cn/btang/pub/SIGIR19_GPUIR.pdf))
- [RaBitQ, SIGMOD'24](https://dl.acm.org/doi/abs/10.1145/3654970)
- [Das et al., arXiv:2608.28968](https://arxiv.org/abs/2608.28968)
- [CoRECT, arXiv:2510.19340](https://arxiv.org/abs/2510.19340)
- [CUDA Math API 12.8, integer intrinsics](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__INT.html)
- [NVIDIA, Mixed-Precision Programming with CUDA 8](https://developer.nvidia.com/blog/mixed-precision-programming-cuda-8/)
- [IEEE conference submission policies (AI disclosure)](https://conferences.ieeeauthorcenter.ieee.org/author-ethics/guidelines-and-policies/submission-policies/)
