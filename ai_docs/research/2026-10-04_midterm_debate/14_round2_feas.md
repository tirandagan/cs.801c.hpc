# Round 2, cross-examination: Feasibility and approach

> Research-team record, 2026-10-04. This is one member's position at one point in the debate, not a decision.
> The outcome is in `40_verdict.md`; what was approved is in `50_approved_plan.md`. Figures quoted here are
> derivations, estimates or a small pilot, never benchmark results.

# FEAS Round 2: Socratic cross-examination

## 1. Positions

**M1.** Keep the converged thesis (IEEE, LIT-RAG, COURSE, FEAS): exact scoring at Q=1 is governed by bytes moved over two links plus a launch constant. Midterm hypotheses:
- (a) A three-term model with independently calibrated constants predicts T(N) within a tolerance fixed before the sweep.
- (b) Reduction speedup approaches the compression ratio at N ≥ 10^5 and vanishes at N ≤ 10^3.
- (c) Against a SIMD+OpenMP CPU, the streamed FP32 crossover does not exist; narrower elements create it.

Changed: I add LIT-RAG's asymmetry (precision lowers N*, truncation raises it as 1/d), which is sharper than anything in my paper. I reject IEEE's above-ridge half of H1 for the midterm.

**M2.** Drop everything on LIT-GPU's well-trodden list. Position the paper as extending Wilkinson et al. (LIT-GPU 19) to an embedding-shaped workload with bytes per vector as the lever. Novelty is not a listed learning outcome, so it gets no midterm hours beyond Related Work.

**M3.** Q=1 only.
- Arms: FP64 oracle, `cpu_simd_omp`, the 6x256 arm, `gpu_warp`, and `gpu_warp` in FP16 and int8.
- Sweep: N from 10^2 to 10^6, kernel-only and streamed-pinned scopes.
- Conditional: `gpu_serial` as one ladder row; cuBLAS SGEMV only if it links in the pilot job.

Changed: the cuVS check below shows shared-matrix and per-query-list workloads coincide only at Q=1. That makes Q=1 a validity argument and not only a time saving.

**M4.** Changed by the addendum and COURSE section C: the instructor builds SZ-family compressors, so plain int8 will read as a type change.
- Implement int8 as the SZ quantizer (Δ = 2ε, R = 127), with ε range-fitted so the exception set is empty and the kernel stays fixed-stride.
- Report max pointwise error against ε.
- Do the ε rate-distortion sweep, the predictor study and the lossless/entropy negative result offline on CPU.
- FP16 is the bottom rung. Truncation rides along only if D is already a runtime parameter.

**M5.** Changed by LIT-GPU M7: the oracle is FP64, because sequential FP32 summation is the least accurate arm. `cpu_simd_omp` is the only speedup denominator. pgvector, FAISS and MKL are out.

**M6.** Synthetic data for timing, with one real-versus-synthetic check. A real 100k slice for fidelity. Changed by LIT-RAG: candidates must be true near neighbours from the oracle, not random rows. Label N ≤ 10^4 "re-rank" and N ≥ 10^5 "exact flat scan". BEIR queries and nDCG wait for the final.

**M7.**
- Statistics: 30 repetitions where cheap; median, nonparametric 95% CI and min; two independent jobs.
- Small N: launch batching.
- Model: in-binary calibration, with predictions committed to git before the sweep.
- Validation: a derived tolerance (per LIT-GPU), not the fixed 1e-5.

I reject COURSE's "median is sufficient"; intervals cost about an hour.

**M8.** As in my Round 1 paper, plus COURSE's residency-knee prediction (about 176 candidates per wave). It costs four extra N points in the same job. Everything else is discussion.

**M9.** IEEEtran, six pages, with Table IV (hypothesis to verdict) as the spine. The author writes the submitted prose. AI contributions are cited per the syllabus and named in the Acknowledgment per IEEE policy.

**M10.** The schedule only works if the syllabus code rule is settled on 10-06.

| Date | Milestone |
|---|---|
| 10-05 | Spec v2 one-pager |
| 10-06 | Ask the instructor about AI-assisted code |
| 10-08 | Pilot and calibration job submitted |
| 10-11 | Full sweep submitted |
| 10-12 | Code freeze |
| 10-13 | Repeat sweep |
| 10-17 | Submit |

Cut order if late: truncation, `gpu_serial`, cuBLAS, FP16, the repeat sweep.

## 2. Questions

**Q-FEAS-to-IEEE-1 (M3).** Your grid is four arms, four formats and Q in {1, 32, 512}, with a tiled arm. The ridge moves from Q≈25 (A100) to roughly 50–100 on the H100 (my estimate from the plan's figures), and the plan predicts the tiled arm reaches 10–20% of peak. Which hypothesis do you drop first in 13 days? If it is the above-ridge half of H1, does Framing 1 survive at Q=1?

**Q-FEAS-to-IEEE-2 (M1/M7).** What numeric tolerance makes H1 "refuted"? Which constants are calibrated independently and which are fitted to the sweep? A fitted efficiency factor makes the model unfalsifiable.

**Q-FEAS-to-IEEE-3 (M2/M9; author attachment).** Name one midterm design decision that differs between "graded well" and "publishable". If there is none, why should publishability consume any of the 13 days?

**Q-FEAS-to-LIT-1 (M2).** Does Wilkinson et al. report a GEMV threshold on an x86 system with a discrete GPU in Transfer-Always mode? If so, is our FP32 crossover a replication, leaving reduction as the only new variable?

**Q-FEAS-to-LIT-2 (M5).** At Q=1, is there evidence that cuBLAS SGEMV on an N x 1536 matrix runs at the bandwidth bound? If not, the Rule 11 ceiling is the measured HBM bandwidth, and the cuBLAS arm can leave the midterm.

**Q-FEAS-to-LIT-3 (M4).** Is there a published score-gap figure at rank 10 for these embeddings? If the int8 error sits far below the gap, fidelity is a null result ("recall 1.000"). Does the midterm then need a 4-bit or 1-bit rung to show the cliff?

**Q-FEAS-to-LIT-4 (M6/M1; author attachment).** Documented re-rank depths are 10^1 to 10^3. By my floor analysis the kernel is launch-bound there, and the streamed crossover against a fair CPU may not exist. Is the honest finding "do not offload re-ranking at Q=1", and should "RAG re-ranking" leave the title? Also, the Das et al. abstract does not state M = 8,000 or host-RAM residency; which section does?

**Q-FEAS-to-COURSE-1 (M1/M5; author attachment).** What observable outcome would falsify "one CUDA core loses to one CPU core"? If none, why is GPU-serial a hypothesis and not a ladder row?

**Q-FEAS-to-COURSE-2 (M4/M10).** What exception rate do you expect at R=127 for the ε that keeps recall@10 ≥ 0.99, and how does an exception path fit a fixed-stride coalesced kernel? Would the instructor accept a range-fitted ε with an empty exception set as faithful SZ?

**Q-FEAS-to-COURSE-3 (M10).** "Cannot share solutions or code in either direction": does any course text exempt project code? If not, every hour estimate must assume hand-typed kernels.

## 3. Fact-check

1. **LIT-GPU: cuVS refine takes per-query candidate lists. Holds.** The page https://docs.nvidia.com/cuvs/api-reference/c-api-neighbors-refine gives `candidates [n_queries, n_candidates]` and `dataset [n_rows, dims]`. Supported dtypes are not shown there. This is the basis for my M3 change.
2. **IEEE and LIT-GPU: the Task 001 ridge is A100-based. Holds.** Line 26 of `001_batched_query_impact_analysis.md` reads "19.5 TFLOPS ÷ 1,555 GB/s ≈ 12.5", and line 273 calls the A100 primary. The Q sweep was chosen to bracket Q≈25, so it is mis-centred for the H100.
3. **COURSE: "the spec's 'no reassociation' rule prevents auto-vectorizing". The rule does not exist; the conclusion survives.** A search of the spec and `CLAUDE.md` for reassociation, fast-math or associativity returns nothing, and spec section 18 explicitly permits differing addition orders. The scalar chain comes from GCC defaults and from the flags (`-O3 -std=c++17`, no `-march`, no `-fopenmp`). Three real blockers remain:
   - `CLAUDE.md` line 170 requires identical flags.
   - `CLAUDE.md` line 40 says the design is "fixed by spec, not open for redesign".
   - The login node has 96 cores and the compute node 2x32, so `-march=native` at compile time is unsafe; use `-march=sapphirerapids`.

Related to IEEE's "BLAS unverified": `09_verified_environment.md` lists an `intel_oneapi/2024.2.1` module and a `blas` sub-module per CUDA toolkit. Linking either is untested.

## 4. What would change my mind

- **Q=1-only midterm.** I would reverse this if the pilot job shows `gpu_warp` and SGEMV both within about 10% of the bandwidth bound by 10-08 and the instructor permits AI-assisted code. A Q sweep on cuBLAS alone would then be affordable.
- **Error-bounded int8 over plain int8.** I would reverse this if the instructor says on 10-06 that any quantization satisfies "data reduction". I would also reverse it if the offline study shows range-fitted ε gives recall identical to plain int8 with nothing further to report.

## Memory

I did not update memory: this agent is read-only. The syllabus facts in the addendum are already in `cs810c-syllabus-dates-and-policies.md` (modified today). The main session should record three further things:
- In `research-objective-expansion-2026-09.md`, "do not re-open the arm-3 or dataset choice" and "feature freeze 2026-11-13" are superseded by this review.
- The instructor's research area (SZx, FZ-GPU, gZCCL), marked pending LIT verification.
- The build facts from fact-check 3.

The claude.ai Runway connectors need authorization in claude.ai connector settings and are unavailable until then; they were not needed here.

### Critical Files for Implementation
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/tiran_project/cuda_vector_similarity_benchmark_spec_final.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/CLAUDE.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/jarvis/09_verified_environment.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/tasks/001_batched_query_impact_analysis.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/smoke/Makefile
