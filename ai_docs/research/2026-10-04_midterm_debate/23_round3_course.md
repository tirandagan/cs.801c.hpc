# Round 3, answers and votes: Course alignment and submission guidelines

> Research-team record, 2026-10-04. This is one member's position at one point in the debate, not a decision.
> The outcome is in `40_verdict.md`; what was approved is in `50_approved_plan.md`. Figures quoted here are
> derivations, estimates or a small pilot, never benchmark results.

# COURSE: Round 3

## 1. Answers

**Q-IEEE-to-COURSE-2, Q-LIT-to-COURSE-1, Q-FEAS-to-COURSE-1 (GPU-serial).** I concede; I dropped this hypothesis in Round 2. The only falsifying outcome, one GPU thread beating one CPU core, is excluded by the architecture, so the test carries no information. It becomes one ablation row (`gpu_warp` launched with one thread, N ≤ 10^4) and one talk slide, and is the first item cut.

**Q-IEEE-to-COURSE-1 and Q-LIT-to-COURSE-2, first half (SZ comparators).** I concede. No measured number answers him today, and my Round 1 "a host-side control is enough" was wrong for this grader.
- KB §7 lists SZ at "10–500×", so the paper must print SZ3 (and SZx if it builds) ratios at the same absolute ε on the real slice, beside fixed-rate int8 at 4×.
- Pre-registered prediction (my derivation): a predictor correlated ρ with the value changes the rate by ½·log₂(2(1−ρ)) bits, a saving only when ρ > 0.5. Across dimensions ρ is near 0, so SZ-family coding should stay under about 1.3× of fixed-rate int8. It is falsified at 6× overall (LIT's threshold).

**Q-LIT-to-COURSE-2, second half (mean predictor).** I concede: I have no evidence. Subtracting μ_d leaves each dimension's entropy unchanged. It helps only a shared code range, by about ½·log₂(1 + Var(μ_d)/σ²) bits and fewer exceptions. That ratio is one offline numpy line; below 0.1, report a null predictor.

**Q-LIT-to-COURSE-3 (intervals).** Nothing is saved. Conceded in Round 2.

**Q-FEAS-to-COURSE-2 (exceptions).**
- **Expected rate** (derivation: Gaussian components, σ = 1/√1536 ≈ 0.0255, code range ±255ε): at ε = 5×10⁻⁴ about 6×10⁻⁷ per element, roughly one exception per 1,100 vectors. At ε = 4×10⁻⁴ it is about 0.1 per vector. Real tails are heavier and must be measured.
- **Kernel fit:** exceptions never enter the kernel. Saturate the code in place, keep a sparse side list (row, dimension, residual), and add q[dim]·residual to the affected scores after the scan. The pointwise bound then holds everywhere.
- **Range-fitted ε:** a valid bounded code, but the data sets ε, which inverts SZ's contract and cannot be swept. It is my fallback, not my vote.

**Q-IEEE-to-COURSE-3, Q-FEAS-to-COURSE-3 (AI code).** No course text I found exempts project code. KB §1 says only "Project (individual)", and the syllabus sentence covers "solutions or code" without exception. The author has settled this (AI-written, disclosed) and I treat it as binding. Disclosure meets the citation sentence; whether it meets "may not submit … as your own" is the instructor's call. All hours below assume AI-written code the author can explain line by line.

## 2. The coordinator's candidate (a0)

- **The algorithm is published.**
  - The VA-file paper (read this session) scans approximations of 4–8 bits per dimension, bounds each distance, filters, then visits exact vectors, and returns the exact k nearest.
  - FEXIPRO (SIGMOD'17, DOI 10.1145/3035918.3064009, read) builds an integer approximation, derives an upper bound on q·p, and prunes when the bound is below the k-th best; the result is exact top-k.
  - Xiang, Tang and Yang (SIGIR'19, DOI 10.1145/3331184.3331376) do exact inner-product retrieval on CPU-GPU systems; I saw the abstract only, the body is UNVERIFIED.
- **The bound is loose** (my derivation). δ = ε‖q‖₁ ≈ 31ε, against an RMS error of ε/√3, about 54× apart. At int8 (ε = 5×10⁻⁴) the band 2δ ≈ 0.031 in cosine units; at 4 bits it is about 0.5 and prunes nothing.
- **It needs the K-th best coarse score.** That is k-selection, which the project scoped out. By the bandwidth model with smoke constants, FP32 at N = 10⁶ takes about 2.2 ms and int8 saves at most 1.7 ms. A host pass over the 4 MB of scores can consume that.
- **Structurally it is Das et al. with an adaptive r instead of r = 8.**

What survives is a measurement, not an algorithm:
- W_cert(ε) and an empirical W_p(ε) on real 1,536-d embeddings, compared with production's fixed r. Either outcome is informative.
- It applies the grader's own contract (a pointwise ε guaranteeing a quantity of interest; Jiao et al., PVLDB 16(4)) to a ranking. TOPIQ (arXiv:2608.26912) covers the statistical variant.
- It is cheap: offline numpy plus reuse of the int8 and FP32 kernels.

I adopt it in that form. It answers "improvement to the approach". It does not answer "appropriate scale".

## 3. The author's wide-window idea (a)

- **As a quality claim it is weaker than it sounds.** Measuring "more relevant matches" needs an approximate first pass and BEIR judgments, both outside 20 hours. The effect is published (Quinn et al.; Das et al. scan the whole corpus and re-rank 8,000), and Kuffo et al. show exact-recall gains overstate relevance gains.
- **As a cost framing it is strong.** Model prediction, to be tested: the widest exactly scored window in latency L is W_max = (L − t₀)·B/(D·b). With smoke constants, 10 ms covers about 4.5M FP32 or 18M int8 vectors on one resident H100, if the kernel reaches the bandwidth bound. The window is then the whole 1M corpus and no approximate pass is needed.
- **Hypothesis:** the GPU/CPU ratio of W_max equals B_hbm/B_dram, and int8 multiplies it by 4 less decode loss. The measurement is the N sweep read at fixed latency, so it needs no extra experiment.
- **Quality side:** offline recall@10 against W with the reduced code (16, 8, 4, 1 bit) as the first pass. This is the same experiment as W(ε).
- **Instructor:** it turns a kernel into a pipeline with a guarantee, which partly answers "too simple". Multi-GPU stays unanswered.

## 4. Two further ideas (b)

- **B1, compress or scale out** (midterm stretch, final core). One OpenMP host thread per GPU via `cudaSetDevice`, corpus sharded over the node's four H100s. Hypothesis: resident scan throughput scales about 4×, and one GPU with int8 matches four with FP32 in capacity (13M against 52M vectors per 80 GB, derivation). It costs one `--gres=gpu:4` job and 1.5 author hours.
- **B2, on-device band extraction** (final). A score histogram by atomics sets the threshold, then `__ballot_sync`/`__popc` compaction returns only survivors. Hypothesis: selection, not scoring, bounds the pipeline once the scan is int8. GPU selection is published, so this is a design element only.

## 5. Follow-up

- **F-COURSE-to-LIT-1.** Do Xiang et al. or GAIPS (SIGIR'21, DOI 10.1145/3404835.3462997) already run bound-based pruning on the GPU with exact verification? If so, only the ε contract and the measurement remain.
- **F-COURSE-to-FEAS-1.** What does host selection of the K-th coarse score cost at N = 10⁶ against the 1.7 ms saved? If it is larger, must B2 move into the midterm?
- **F-COURSE-to-IEEE-1.** Give the exact Acknowledgment wording and citation for an AI-written draft and AI-written kernels.

## 6. Final vote

**M1 (high).** Thesis: an ε-bounded code lets one GPU rank the whole corpus exactly, because the scan costs bytes over bandwidth and the bound names the few candidates needing full precision.
- H1: at N ≥ 10⁵ scan time follows t₀ + N·D·b/B within 20%; int8 gains at least 3× (falsified below 2.5×).
- H2: zero bound violations; RMS error is ε/√3; W_cert(ε) follows from the score-gap density and is at most 8K at int8 (low confidence).
- H3: scan + select + rescore beats the FP32 scan by at least 1.5× at N = 10⁶.
- H4: the SZ negative result above.

**M2 (high).** Claim no algorithm. Position the work as VA-file-style filter-and-refine under an SZ contract, measured on GPU. It is a course paper.

**M3 (medium).** Q = 1.
- Arms: FP64 oracle, `cpu_simd_omp`, 6×256 (FP32), `gpu_warp` (FP32, FP16, int8), the two-stage pipeline.
- Sweep: N from 10³ to 10⁶ synthetic, plus the real 1M.
- Scopes: resident and streamed-pinned.
- Deferred: Q sweep, tiled arm, device top-K, MPI.

**M4 (high).** int8 SZ quantizer with user-set ε and a side list; FP16 as a rung.
- Offline: bits ∈ {16, 8, 4, 1}; SZ3/SZx, zstd and bitshuffle; code entropy; lag-1 autocorrelation.
- Metrics: ratio, maximum error against ε, score error, W_cert, W_p, recall@10 before and after rescoring, stage times, resident capacity.

**M5 (high).** `cpu_simd_omp` in FP32 and int8 is the denominator. cuBLAS stays only if it links first time. pgvector is out.

**M6 (medium).** Real embeddings for every fidelity and window result, with held-out rows as queries (disclosed). Synthetic for the N sweep.

**M7 (high).** At least 30 repetitions; median with an order-statistic 95% interval; two jobs; in-binary calibration; predictions committed before C1.

**M8 (medium).**
- Week 1: scale up, scale out or compress.
- Week 2: the 6×256 arm.
- Week 3: `gpu_warp` and a three-rung table.
- Week 4: the OpenMP baseline.
- Week 5: the full pipeline including exceptions.

**M9 (settled).** IEEEtran, 6 pages, AI-written draft, disclosed and cited. Dissent: send the instructor a three-line notice before 10-06. It costs ten minutes and removes the largest non-technical risk on 25% of the grade.

**M10 (medium).** Cut line: 20 author hours.

| Item | Hours |
|---|---:|
| Approve spec v2 and predictions | 1.5 |
| Notice to instructor | 0.5 |
| Offline study review | 2 |
| Code walk-through | 4 |
| Three campaigns | 2 |
| Results review | 1.5 |
| Prose revision | 5 |
| Talk | 3 |

- Cut order: GPU-serial, cuBLAS, FP16, B1, the 6×256 arm.
- B1 runs only if C1 lands by 10-11.

## 7. Consolidated approach

**Thesis.** With an error-bounded code, one GPU can exactly rank a window as wide as the corpus; time is bytes over bandwidth, and the bound decides what needs full precision.

**Hypotheses.** H1 to H4 above, each with a stated falsifier, committed before the sweep.

**Midterm experiments.**
- Offline first, with no queue risk: on the real 1M embeddings, measure score error against the bound, certified and empirical window widths, recall against width for four code sizes, and SZ3/SZx ratios at matched ε.
- On the H100: one calibration job, one sweep, one repeat, covering five arms at Q = 1, N to 10⁶, resident and streamed.

**Data reduction.** The lecture's SZ quantizer at int8 with a user-set ε, exceptions kept in a side list, scored in the compressed domain, then exact FP32 rescoring of the certified band.

**Course techniques.** Scale up versus out versus compress, shared memory and barriers, warps and coalescing, OpenMP, and the full compression pipeline.

**Biggest risk.** The instructor asked for scale and named multiple GPUs. This plan delivers a wider window and a guarantee on one GPU. If the four-GPU point is cut, the paper must show the compress-or-scale-out capacity argument and the final's design explicitly.

## Notes for the calling agent

- **Memory not updated by me.** This role is read-only. The memory folder already holds the syllabus facts, the author's decisions and the instructor's research. One fact is worth adding: the "certified window" is VA-file (VLDB'98) plus FEXIPRO-style integer bounds (SIGMOD'17), so it must not be claimed as new.
- **Runway connectors.** The claude.ai Runway connectors need authorizing in claude.ai connector settings; they were not needed here.

### Critical Files for Implementation
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/course_slides/course_knowledge_base.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/tiran_project/cuda_vector_similarity_benchmark_spec_final.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/jarvis/09_verified_environment.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/jarvis/03_partitions_and_queues.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/CLAUDE.md

Sources:
- [Weber, Schek, Blott, VLDB 1998 (VA-file), PDF read](https://khoury.northeastern.edu/home/pandey/courses/cs7800/spring26/papers/sshds.pdf)
- [Li et al., FEXIPRO, SIGMOD 2017, PDF read](https://i2.cs.hku.hk/~nikos/SIGMOD17.pdf)
- [FEXIPRO, ACM DL](https://dl.acm.org/doi/10.1145/3035918.3064009)
- [Xiang, Tang, Yang, SIGIR 2019 (abstract via search only)](https://dl.acm.org/doi/10.1145/3331184.3331376)
- [GAIPS, SIGIR 2021 (title only, UNVERIFIED content)](https://dl.acm.org/doi/10.1145/3404835.3462997)
- [Jiao et al., PVLDB 16(4): 697–710](https://www.vldb.org/pvldb/vol16/p697-liang.pdf)
- [TOPIQ, arXiv:2608.26912](https://arxiv.org/abs/2608.26912)
- [SZ3 repository (command-line tool; build untested)](https://github.com/szcompressor/SZ3)
