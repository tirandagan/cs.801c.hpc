# Round 3, answers and votes: Literature (both scouts, one voice)

> Research-team record, 2026-10-04. This is one member's position at one point in the debate, not a decision.
> The outcome is in `40_verdict.md`; what was approved is in `50_approved_plan.md`. Figures quoted here are
> derivations, estimates or a small pilot, never benchmark results.

# LIT — Round 3

**Not done:** "update your memory accordingly" was not carried out; this role is read-only with no write tool. `midterm-paper-decisions-2026-10.md` already holds the second addendum. Still unrecorded: the prior-art findings below (VA-file, FEXIPRO, Xiao Table 2, Das §6). The claude.ai Runway connectors need authorising in claude.ai connector settings; they were not needed.

## 1. Answers

**Q-IEEE-to-LIT-1 and Q-FEAS-to-LIT-1 (Wilkinson). I concede.** Read from the PDF text:
- **Systems:** DAWN (2× Xeon 8468 + Intel Max 1550) and LUMI (EPYC 7A53 + MI250X) are both x86 with discrete GPUs; Isambard-AI is GH200. Dimensions run 1 to 4,096; iterations 1, 8, 32, 64, 128; the CPU side is full-socket BLAS.
- **Square GEMV:** "At one iteration, and all iterations for Transfer-Always … no offload thresholds are produced" on all systems.
- **Non-square GEMV on DAWN:** "never worth offloading to the GPU."
- **Method:** empirical thresholds only, with no predictive model.

No FP32 outcome of ours lies beyond their method. "No streamed crossover at Q = 1" replicates their result on NVIDIA PCIe Gen5 and a taller shape, and must be labelled replication. What is new: the calibrated model, the reduced formats and the rescoring window.

**Q-IEEE-to-LIT-2. I concede.** I found no measurement showing a multi-threaded AVX-512 dot product is compute-bound. The evidence points the other way:
- Hofmann et al. (DOI 10.1002/cpe.3921) show a SIMD scalar product saturating at memory bandwidth.
- McCalpin's slides give 307.2 GB/s peak DDR5 per Sapphire Rapids socket and about 20 GB/s STREAM per core.

So b cancels, and the crossover-shift hypothesis is dead at Q = 1. Delete it.

**Q-IEEE-to-LIT-3. I concede "not found".**
- **Xiao, Table 2** (7,600 jina-v4 vectors, 2,048-d): SZ3 1.08×, fpzip 1.10×, zstd 1.08×, ZipNN 1.20×. Compressor settings are unstated. BEIR nDCG@10 is unchanged, but only at the float32-epsilon bound.
- **CoRECT:** FP casting, scalar and binary quantization, MRL/PCA, LSH, PQ. It has no prediction, entropy coding or error bound.
- **Neither paper** has a lossy ε sweep, lag-1 autocorrelation or predictor analysis.

H4 becomes "replication plus mechanism."

**Q-COURSE-to-LIT-1.** No evidence requires a gather kernel. In Das §6.2.1 the host gathers and "only the M-candidate FP16 tensor is transferred back to GPU." Cut the Q sweep.

**Q-COURSE-to-LIT-2. I concede.** I can cite no error-bounded-compression source that classes an unbounded prefix cut as a transform. Truncation moves to the workload description.

**Q-COURSE-to-LIT-3.**
- Feng et al. (SC'24) compress DLRM training traffic and report a 1.38× speedup; no ranking metric appears (abstract only read).
- I found no SZx, cuSZ or gZCCL follow-up with a ranking metric (search not exhaustive).
- The M2 claim narrows to lossy ε far above machine epsilon, with the top-K set as the quantity of interest.
- The fifteen survivors: Quinn; Das; Weber (VA-file); Li (FEXIPRO); Gao and Long (RaBitQ); Johnson; Wilkinson; Gregg and Hazelwood; Hoefler and Belli; Di and Cappello (SZ); Yu (SZx); Huang (gZCCL); Xiao; Jiao; and the AI-system citation.

**Q-FEAS-to-LIT-2.** I found no evidence that cuBLAS SGEMV runs at the bandwidth bound on this shape. KBLAS (DOI 10.1145/2818311) once beat cuBLAS GEMV by 50–60% before parts were merged in. The ceiling is the measured HBM bound; cuBLAS stays only if it links first time.

**Q-FEAS-to-LIT-3.** No published score-gap figure exists for these embeddings. The nearest data:
- Qdrant, on this dataset family: binary codes with rescoring at 3× oversampling give recall 0.9826 (100k sample, 100 queries).
- Das: single-pass FP8 gives top-1000 recall of 89–93% at 15–50M documents.

int8 at K = 10 is probably a null result. Add 4-, 2- and 1-bit rungs offline, and K of 100 and 1,000.

**Q-FEAS-to-LIT-4.** Yes: at 10¹–10³ candidates and Q = 1 the honest finding is "do not offload", and Wilkinson agrees. "Re-ranking" leaves the title.
- Das §6.1: H200; FP8 on the GPU; FP16 in host RAM.
- Das §6.2.1: "K=1000, r=8, with M=8000".
- Correction to LIT-RAG: their vectors are 256-d × 3 slots, 35M per shard, not 1,536-d.

## 2. Round 3 additions

**(a0) Coordinator's candidate: the method is not new; the measurement survives.**
- **Prior art (deterministic).** The VA-file (VLDB'98, pp. 194–205) scans scalar-quantized approximations, bounds each distance, and refines only vectors inside the bound; the two-phase detail is from memory. FEXIPRO (SIGMOD'17, DOI 10.1145/3035918.3064009) prunes exact inner-product top-K with integer-approximation upper bounds. Xiang et al. (SIGIR'19, DOI 10.1145/3331184.3331376) move that to CPU-GPU.
- **Prior art (probabilistic).** RaBitQ re-ranks only vectors whose bound allows them into the top K.
- **Flaw (my derivation, unverified).** The worst-case bound ε‖q‖₁ is about 0.8√(3D) ≈ 54 times the RMS error at D = 1,536, whatever ε is. The certified band is about 15 times wider than a 5σ band.
- **FP16 looks better than int8.** FP16 is a pointwise-relative bound, so δ ≤ 2⁻¹¹ ≈ 4.9e-4 for unit vectors. int8 gives δ ≈ 0.012 if the largest component is 0.1 (assumed), 25 times looser. The certified optimum is probably FP16; int8 needs the probabilistic band.
- **Cost.** At N = 10⁶ resident, the model saves under 2 ms against a plain FP32 scan. The gain is capacity and streamed bytes.
- **What survives.** Das states its stage 1 is "not a recall-preserving bound" and reports no r sweep. Certified versus probabilistic window width on 1,536-d embeddings under a bytes model is an open measurement. It is feasible: one numpy study plus kernels already planned.

**(a) Author's wide window: sound, but weaker than it sounds.**
- With the same embedding as scorer, the widest window is the whole shard, which is exact flat search. The quality gain is capped at 1 − recall of the first pass.
- The strong form is published: Quinn et al. argue exact search beats approximate end-to-end. Das runs a full-corpus coarse scan plus 8,000 exact.
- It becomes science as curves: recall@K against W per bytes-per-vector, W*(b) for a recall target, and the widest W inside a latency budget. W* is predicted from ε and the score-gap distribution.
- It answers "too simple" partly: a two-stage pipeline with a guarantee and a model. It does not deliver multiple GPUs by 10-17; the paper must say so and stage it.

**(b) Two further ideas.**
1. **1-bit sign scan with XOR and `__popc`** (192 B per vector), feeding the same rescoring; midterm stretch, about 1.5 author hours. Hypothesis: T(b) = scan(N·b) + rescore(W_b) has an interior minimum in bits per dimension.
2. **Multi-GPU certified top-K** (final). Each rank returns its local K-th coarse score, an `MPI_Allreduce` fixes the global threshold, and each rank compacts its band in-kernel (`__ballot_sync`). Hypothesis: communication is O(K + W), not O(N), so weak scaling is near-ideal.

## 3. Follow-ups

- **F-LIT-to-FEAS-1.** W grows with N. Can the offline study run on the full 1M set (6.1 GB FP32) on the author's laptop, or only 100k?
- **F-LIT-to-COURSE-1.** Did Week 5 teach pointwise-relative bounds, or only absolute ε? That decides whether FP16 can be presented as an error-bound mode.
- **F-LIT-to-IEEE-1.** With VA-file, FEXIPRO and RaBitQ as method prior art, is "measured window width under a bytes model" a numbered contribution or an application note?

## 4. Votes

| Motion | Resolution | Confidence |
|---|---|---|
| M1 | Thesis: exact top-K on a GPU is bandwidth-bound, so the cheapest exact search is a reduced-precision scan plus error-bounded rescoring. H1: scan speedup approaches 32/b for N ≥ 10⁵. H2: W_prob follows from ε/√3 and the gap distribution within a factor of 2; W_cert is at least 10× wider. H3: the certified optimum is FP16, the probabilistic one int8 or lower. H4: no streamed crossover at Q = 1 (replication). | Medium |
| M2 | Drop the certified window as a method, "SZ on embeddings not found", PCIe dominance and the FP32 threshold map. Claim the window measurement, the model and the mechanism. Course paper now. | High |
| M3 | Q = 1; N from 10³ to 10⁶; K of 10 and 100. Arms: FP64 oracle; `cpu_simd_omp` in FP32 and int8; 6×256 in FP32 at N ≤ 10⁵; `gpu_warp` in FP32, FP16 and int8; two-stage scan plus FP32 rescoring at W of rK (r = 2, 4, 8), W_prob and W_cert. Resident scope, plus one streamed sweep. | Medium |
| M4 | Absolute-bound int8 (Δ = 2ε, exceptions sent to rescoring) and relative-bound FP16, scored compressed. Metrics: bytes per vector, scan time, W, recall (1.000 required when certified), max error against ε, total T. Offline: SZ3 at matched ε if it installs in 30 minutes, otherwise cite Xiao; lag-1 and entropy. | High |
| M5 | `cpu_simd_omp` in the same formats; fixed-r oversampling as the production comparator; cuBLAS conditional; no `gpu_serial`, no pgvector. | High |
| M6 | Real 1M embeddings; held-out rows as queries; label the workload "exact search over a shard". | Medium |
| M7 | As in Round 2, plus the certified self-check and predictions committed before C1. | High |
| M8 | W2: 6×256. W3: shuffle kernel. W4: OpenMP baseline. W5: ε, Δ, exceptions, entropy. W1: scale-out staging. | High |
| M9 | IEEEtran, 6 pages, AI draft with disclosure (settled), 15 references. | High |
| M10 | 20 author hours, cut line below. | Medium |

**M10 cut line (author hours).**

| Item | Hours |
|---|---:|
| Plan approval | 1 |
| Offline study | 2 |
| Code review and learning | 4 |
| Three sbatch trips | 2 |
| Analysis review | 1.5 |
| Paper revision | 6 |
| Instructor question and contingency | 1.5 |
| Slack | 2 |

- Talk preparation (about 3 h) falls on 10-17 to 10-20, outside this table.
- Below the line: Q sweep, tiled arm, 10⁷, pageable, BEIR/nDCG, multi-GPU.

**Dissent.** The team's "int8 primary" is wrong for a certified claim. The 1-bit rung is offline-only unless slack remains.

## 5. Consolidated approach

**Thesis.** On one H100, exact top-K over a shard costs bytes over bandwidth, so error-bounded reduction plus a rescoring window is the cheapest exact search.

**Hypotheses.** H1 to H4 above, committed to git before the sweep.

**Experiments.**
1. Offline numpy on the real embeddings, first: score gaps, W_prob and W_cert for FP16, int8, 4-, 2- and 1-bit codes, entropy and lag-1.
2. C0: calibration and pilot.
3. C1: N from 10³ to 10⁶, three formats, two-stage against fixed r of 2, 4 and 8, with `cpu_simd_omp` in the same formats.
4. C2: repeat.

**Data reduction.** SZ vocabulary throughout: absolute ε (int8, exceptions rescored) against pointwise-relative (FP16), scored in the compressed domain; SZ-family ratio as a replicated negative with mechanism.

**Course techniques.** Shared-memory tree (6×256), warp shuffle, OpenMP reduction, the Week 5 pipeline; MPI and `__ballot_sync` compaction staged for the final as multi-GPU certified top-K.

**Biggest risk.** The offline run may show W_cert ≈ N for int8 and recall of 1.000 everywhere at K = 10. The certified story then shrinks to FP16 at 2× and the rest is null. That is known by day 2, before any GPU code, and the low-bit rungs and larger K are the hedge.

### Critical Files for Implementation
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/tiran_project/cuda_vector_similarity_benchmark_spec_final.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/tasks/001_batched_query_impact_analysis.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/course_slides/course_knowledge_base.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/jarvis/09_verified_environment.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/CLAUDE.md

Sources:
- [Wilkinson et al., PMBS 2024 (PDF)](https://conferences.computer.org/sc-wpub/pdfs/SC-W2024-6oZmigAQfgJ1GhPL0yE3pS/555400b481/555400b481.pdf)
- [Das et al., arXiv:2608.28968](https://arxiv.org/abs/2608.28968)
- [Xiao, arXiv:2602.00079](https://arxiv.org/html/2602.00079)
- [CoRECT, arXiv:2510.19340](https://arxiv.org/html/2510.19340)
- [Feng et al., arXiv:2407.04272](https://arxiv.org/abs/2407.04272)
- [Weber, Schek and Blott, VLDB 1998 (dblp)](https://www.vldb.org/dblp/db/conf/vldb/WeberSB98.html)
- [FEXIPRO, SIGMOD 2017](https://dl.acm.org/doi/10.1145/3035918.3064009)
- [Xiang, Tang and Yang, SIGIR 2019](https://dl.acm.org/doi/10.1145/3331184.3331376)
- [RaBitQ, SIGMOD 2024](https://dl.acm.org/doi/abs/10.1145/3654970)
- [Quinn et al., ASPLOS 2025](https://dl.acm.org/doi/10.1145/3669940.3707264)
- [Hofmann et al., arXiv:1604.01890](https://arxiv.org/pdf/1604.01890)
- [McCalpin, Sapphire Rapids bandwidth limits](https://www.ixpug.org/images/docs/ISC23/McCalpin_SPR_BW_limits_2023-05-24_final.pdf)
- [KBLAS, ACM TOMS](https://dl.acm.org/doi/10.1145/2818311)
- [Qdrant, binary quantization with OpenAI embeddings](https://qdrant.tech/articles/binary-quantization-openai/)
