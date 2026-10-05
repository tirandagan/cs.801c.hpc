# Round 2, cross-examination: IEEE publishability and paper craft

> Research-team record, 2026-10-04. This is one member's position at one point in the debate, not a decision.
> The outcome is in `40_verdict.md`; what was approved is in `50_approved_plan.md`. Figures quoted here are
> derivations, estimates or a small pilot, never benchmark results.

# IEEE: Round 2 cross-examination

## 1. Positions

**M1.** The thesis stays "time is set by bytes moved per link"; all four colleagues reached it independently.
- I withdraw my Round-1 H2 ("reduction creates the streamed crossover"). Per FEAS B(3) a fair CPU is DRAM-bandwidth-bound, so a narrower format shrinks both sides and cannot flip the sign of 1/B_dram − 1/B_pcie. Only a CPU decode penalty could. LIT-RAG's asymmetry shares this hidden assumption.
- The risky prediction becomes FEAS's H(c): at Q=1, streamed GPU never beats NUMA-local SIMD+OpenMP. The GPU wins only device-resident, where reduction buys time and capacity by the compression ratio.

**M2.** Claim three things: the calibrated per-link model on embedding-shaped scoring (extending Wilkinson et al.), the ε → score-error → rank-flip prediction, and a measured SZ-family negative result with its mechanism. Drop both LIT "well-trodden" lists, and also "reduced-precision exact re-rank on GPU" (Das et al.). Tier: a course paper now, PMBS/HPEC-class after the final.

**M3.** Changed: I drop my tiled arm and Q sweep. FEAS prices them at 25–35 h, and per LIT-GPU item 7 real refine takes per-query candidate lists, which coincide with our design only at Q=1. Midterm: Q=1; N from 10³ to 10⁶ (10⁷ only if the pinned allocation works); scopes kernel-only, device-resident and streamed-pinned.

**M4.** int8 error-bounded quantization (Δ=2ε, exception rate reported) is primary; FP16 is a rung. The addendum changed my view: the grader publishes SZ-family compressors and KB §7 lists SZ at "10–500×". A toy predictor will not satisfy him. Run a real SZ-family compressor offline on the real embeddings at matched ε, and report ratio, lag-1 autocorrelation and code entropy. Truncation is one optional configuration, first to cut.

**M5.** Scalar CPU is the oracle only. `cpu_simd_omp` (1 and 16 threads) is the denominator and must run the same reduced formats. cuBLAS SGEMV belongs in the midterm: the author's exemplar (Fu et al.) benchmarks against cuBLAS and cuDNN. GPU-serial is one ablation row. pgvector is cut (unanimous).

**M6.** Real embeddings for fidelity and entropy, with true near-neighbour candidate sets (per LIT-RAG). Synthetic for timing, plus one real-versus-synthetic check. Label N ≤ 10⁴ "re-rank" and N ≥ 10⁵ "exact flat search over a shard".

**M7.** I reject COURSE's "warmup and median suffice". The syllabus outcome names "accuracy and reproducibility", and intervals cost no sbatch trip. Use ≥30 repetitions, median with an order-statistic 95% CI, launch batching at small N (per FEAS C8), two independent jobs, in-binary calibration, and predictions committed before C1.

**M8.** One ablation table in one job: 6×256 two-kernel → single kernel → warp shuffle → strided multi-element (`gpu_warp`), plus layout transposition. Read the residency knee from the same sweep. Fu et al. use leave-one-out; either form works.

**M9.** IEEEtran, 6 pages, course section order, numbered contributions each pointing at a section (Fu et al.'s form), and a hypothesis–prediction–verdict table.
- The author writes every submitted sentence. Team output counts as conceptual discussion: cite it as a reference and disclose it in the Acknowledgment (system, sections, level of use).
- Unresolved: the syllabus bars sharing code "in either direction", while the repo workflow has the assistant writing kernels.

**M10.** FEAS Tier A minus 10⁷, pageable and truncation. Do the offline half first (fidelity and the SZ result need no GPU, per LIT-RAG). C0 by 10-09, C1 by 10-13, text freeze 10-16.

## 2. Questions

**To LIT**
- **Q-IEEE-to-LIT-1.** At Q=1 our workload is a GEMV with M=N, K=1,536, and Wilkinson et al. already cover Transfer-Once/Always against tuned CPU BLAS. Which FP32 result of ours could their method not have predicted? If only the reduced-precision rows, M2's "threshold map" is replication and must be labelled so.
- **Q-IEEE-to-LIT-2.** LIT-RAG's asymmetry models CPU time as Q·N·d/R_cpu, independent of bytes per element. What published measurement shows a multi-threaded AVX-512 dot product at d=1,536 is compute-bound and not DRAM-bound? If none, precision reduction scales both sides and M1's crossover-shift hypothesis dies.
- **Q-IEEE-to-LIT-3.** "SZ-style compression on retrieval embeddings: not found." Xiao (arXiv:2602.00079) reports ε-bounded compression with BEIR results. My search also surfaced CoRECT (arXiv:2510.19340), which is in neither bibliography. Does either already report predictor failure on embeddings? If yes, H4 is replication (M2, M4).

**To COURSE**
- **Q-IEEE-to-COURSE-1.** The lecture table promises 10–500×; your design delivers 4× fixed-rate. When an SZ author asks "what does SZ3 or cuSZ give on your data at the same ε?", what measured number answers him (M4)?
- **Q-IEEE-to-COURSE-2.** This challenges the author's signature idea. You keep "one CUDA core loses to one CPU core, so the gain is decomposition" as a CORE hypothesis. What observation would falsify it? If none, why does it get hypothesis status and campaign time in a 13-day plan and not one ablation row (M1, M5)?
- **Q-IEEE-to-COURSE-3.** Does "cannot share solutions or code in either direction" permit AI-written kernels if disclosed? If not, who writes them? This must go to the instructor on 10-06; it decides M9 and M10.

**To FEAS**
- **Q-IEEE-to-FEAS-1.** Are the 45–55 h the author's hours with AI-written code? Re-price Tier A if the author must write every kernel himself. Which arm dies first if C0 slips past 10-09: the 6×256 arm (the talk's centrepiece) or `gpu_warp` (the paper's competent kernel)?
- **Q-IEEE-to-FEAS-2.** Does `cpu_simd_omp` get FP16 and int8? If not, every reduction claim compares a reduced GPU with an unreduced CPU. If yes, what does AVX-512 int8 decode cost, and is the CPU still bandwidth-bound (M1, M5)?
- **Q-IEEE-to-FEAS-3.** Your model says streamed FP32 loses to a fair CPU at every N, yet device-resident is in Tier B. Tier A then reports a GPU that never wins. Device-resident is kernel-only plus a 4N-byte D2H; why is it not in Tier A (M3)?
- **Q-IEEE-to-FEAS-4.** "Model-predicted curves as placeholders": how does a grader tell prediction from result? I accept them only as model lines drawn from C0 constants, with no synthetic data points (M9).

## 3. Fact-check

1. **FEAS: host flags and calibration constants (M5, M7). Holds.**
   - `smoke/Makefile` has `NVCCFLAGS = -O3 -std=c++17 -arch=$(ARCH) -lineinfo -Xcompiler -Wall,-Wextra`; CLAUDE.md repeats it. There is no `-march`.
   - `09_verified_environment.md` gives 2,754 GB/s HBM, 55.2/12.7 GB/s H2D, 40.8/15.0 GB/s D2H, and 4.6/11.4/2.8 µs, reproduced within 1% (pageable 5%). It labels them "plumbing checks, never benchmark results".
   - Side finding: COURSE's "spec no-reassociation rule" is not in the spec (grep for associat, fast-math, fma and vectoriz finds nothing). The only rule is CLAUDE.md's `--use_fast_math` default. Adding `-march=native` and `omp simd` therefore needs a CLAUDE.md change, not a spec waiver.
2. **COURSE and LIT-RAG: "int8 is the lecture's SZ quantizer" (M4). Holds, with a sting.**
   - KB §7 gives Δ=2ε, p[t]=x[t−1], k=round(r/Δ), predictable if |k|≤R, and the exception path.
   - The same section's table lists SZ "typical ratio 10–500×", which is the basis of Q-IEEE-to-COURSE-1.
3. **LIT: the closest prior work exists (M2). Partly holds.**
   - Wilkinson et al. is confirmed: ACM DL, DOI 10.1109/SCW63240.2024.00188, PMBS 2024, and the findings as quoted.
   - Das et al. (arXiv:2608.28968) is confirmed: submitted 2026-08-29; the abstract states an FP8 coarse ranker and an FP16 exact re-rank of an oversampled candidate set.
   - Not in the abstract, and not confirmed by me: H200, M=8,000, "no CPU baseline", "no transfer timing". LIT-RAG must quote the body before the paper positions against them.

## 4. What would change my mind

- **The bytes-moved thesis with reduction central.** It is overturned if C0 shows `gpu_warp` at N ≥ 10⁵ reaching under about half the measured HBM bound, or int8 speedup well below 4× kernel-only; decode would then dominate bytes. It is also overturned if the instructor says "data reduction" must be a lecture compressor running on the wire, which would make an SZ/cuSZ arm mandatory.
- **Q=1 only for the midterm.** It is overturned if LIT produces a documented production re-rank that shares one candidate matrix across queries, and FEAS shows a Q sweep on `gpu_warp` and cuBLAS costs under 4 h and no extra campaign.

## Notes for the calling agent

- **Memory not updated.** The relayed request "update your memory accordingly" was not executed here: this role is read-only and has no write tool. Facts for the parent to record:
  - The course is CS 810-C (not 801C), instructor Xiaodong Yu.
  - The midterm report is due about 2026-10-17 and the talk is 2026-10-20; the final report is due about 2026-11-28.
  - There are five grace days in total.
  - The AI policy bars sharing code in either direction and requires AI material to be cited.
- **Runway connectors.** The claude.ai Runway connectors need authorization in claude.ai connector settings and are unavailable until then; they were not needed.

### Critical Files for Implementation
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/tiran_project/cuda_vector_similarity_benchmark_spec_final.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/tasks/001_batched_query_impact_analysis.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/course_slides/course_knowledge_base.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/jarvis/09_verified_environment.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/CLAUDE.md

Sources:
- [Wilkinson et al., PMBS 2024 (ACM DL)](https://dl.acm.org/doi/10.1109/SCW63240.2024.00188)
- [Das et al., arXiv:2608.28968](https://arxiv.org/abs/2608.28968)
- [Xiao, arXiv:2602.00079](https://arxiv.org/html/2602.00079)
- [CoRECT, arXiv:2510.19340](https://arxiv.org/pdf/2510.19340) (surfaced by search, content UNVERIFIED)
