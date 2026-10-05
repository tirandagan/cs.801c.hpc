# Position paper: Course alignment and submission guidelines

> Research-team record, 2026-10-04. This is one member's position at one point in the debate, not a decision.
> The outcome is in `40_verdict.md`; what was approved is in `50_approved_plan.md`. Figures quoted here are
> derivations, estimates or a small pilot, never benchmark results.

# Course-alignment analyst report

Sources read in full: `/Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/course_slides/course_knowledge_base.md` (KB), the spec `/Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/tiran_project/cuda_vector_similarity_benchmark_spec_final.md`, `/Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/tasks/001_batched_query_impact_analysis.md`, and Plan B in `/Users/tirandagan/.claude/plans/i-want-you-to-greedy-grove.md`. Numbers below are derivations or predictions, never measurements.

## A. Submission checklist (midterm)

KB §1 is the only slide-derived statement of requirements.

**Implementation**
1. The application is implemented in CUDA.
2. It is run on Jarvis.
3. Data reduction techniques are applied "to improve performance".

**Report**
4. IEEE conference paper style, double column.
5. Sections: introduction, background, designs/methods, experiment results, related work (the course lists related work last).
6. At least 5 pages including references; references at most 1 column.
7. Due 3 days before the presentation.

**Presentation**
8. 20 minutes: 15 talk + 5 Q&A.
9. Content: code explanation + results demonstration.

**Project-level criteria**
10. Individual work.
11. A workload that "demands" HPC and is "big enough to scale to multiple nodes".

**Where the current baseline fails this list**
- **Item 3 is unmet.** Plan B files reduced precision as experiment E4 and quality item (f), with experiments "never core". One of three mandatory implementation clauses is treated as optional.
- **Item 9 is at risk.** Five arms, a quality half and pgvector cannot be code-explained in 15 minutes.
- **Item 11 is unmet by spec v1.** N ≤ 100k (586 MiB) does not demand HPC; only the corpus-scale expansion does.
- **Item 6 caps citations.** One column holds roughly 15–25 references (my estimate), which bounds the literature ambition.

**Questions for the author (not in the KB)**
1. What is the presentation date? The report is due 3 days earlier.
2. Is there a rubric with weights across implementation, report and talk, and is novelty graded?
3. Which template file (IEEEtran LaTeX or Word)? Is there a maximum length? Is "references ≤ 1 column" a hard cap (the final allows 1 page)?
4. Is a code artifact submitted, and must it build on JARVIS for the grader?
5. Does "results demonstration" mean a live run or figures?
6. What must "apply data reduction to improve performance" demonstrate?
   - Must it be a lecture technique (SZ, Huffman, LZ77), or does any quantization or dimension reduction count?
   - Must it run on the GPU?
   - Does "performance" mean runtime only, or also memory capacity?
   - Is lossy acceptable if error is reported?
7. Was the proposal approved, and was there feedback on scale?
8. For the final, does "multi-node" require at least 2 physical nodes, or do 4 GPUs in one node count?
9. Have decks after Week 5 been released that are not yet in the KB?

The KB §1 parenthetical "data reduction = Week 5 compression material" is the KB author's gloss, not slide text; question 6 settles it.

## B. Technique inventory

Verdicts: CORE = midterm core; ABL = midterm ablation; FINAL = defer; MENTION = discussion only.

| Technique | Wk | How it appears | Prediction it tests | Cost | Verdict |
|---|---|---|---|---|---|
| Scale up / scale out | 1 | Framing: one H100 (up), more GPUs or nodes (out), or shrink the data | Resident N per 80 GB GPU (about 13M FP32 vectors) multiplies by the compression ratio | none | CORE (intro, future work) |
| Flynn's taxonomy | 1 | Labels arms: SISD, SIMD, SIMT, MIMD | None | none | MENTION; decoration beyond one sentence |
| Shared vs distributed memory; MPI, GPU-aware MPI, NCCL, Pthreads | 1 | Future-work design: shard candidates across ranks | None at midterm | none | FINAL; Pthreads and NCCL are decoration |
| SM, CUDA core, SIMT | 2 | GPU-serial control uses one CUDA core; workload is branch-free | H1: one CUDA core loses to one CPU core, so the gain is decomposition | in arms | CORE |
| Grid/block/thread, index idiom, guard, grid sizing | 2 | 6N × 256 mapping; ablation on threads per candidate (1,536 / 256 / 32) | Fewer threads with more work each win, because reduction overhead shrinks | medium | CORE + ABL |
| Host–device flow, PCI bus, `cudaMemcpy` | 2 | Per-phase timing, two crossovers, deployment scopes | H2: crossover N; streamed speedup saturates at a bus-limited constant | in arms | CORE |
| Registers, local, global memory | 2 | Register accumulators; no per-thread arrays (local-memory spill) | None separately | none | CORE (design rule) |
| Constant memory | 2 | `__constant__` query (6 KiB) | Neutral or negative: lanes read different addresses | low | ABL (cheap negative result) |
| Texture memory | 2 | None | None | – | Decoration; omit |
| Shared memory, `__syncthreads()`, RAW/WAR/WAW, uniform-condition rule | 2 | Kernel-1 tree reduction; centrepiece of the code explanation | Correctness gate; performance only via the mapping and warp rows | in arms | CORE |
| Block independence (any order, no inter-block sync) | 3 | The reason kernel 2 exists | Cost of the two-kernel design (`kernel2_ms` plus partials traffic) vs a one-block-per-candidate variant | with mapping ablation | CORE |
| Residency (64 warps per SM) | 3 | 8 blocks of 256 threads per SM; with 132 SMs (plan figure), 1,056 resident blocks = 176 candidates per wave | Kernel time flat below about one wave, linear above; a knee near N of a few hundred | 3–4 extra N points | CORE (analysis) |
| Warps, divergence, predication | 3 | Tree's `if (tid < s)` diverges only for s < 32; quantizer exception path by predication | Too small to isolate | none | MENTION |
| Coalescing, SoA vs AoS | 3 | Candidate-major layout; ablation with dimension-major layout; int8 codes read as packed 32-bit words | Transposed layout slows kernel 1 sharply | low | ABL |
| Bank conflicts, padding | 3 | Sequential-addressing tree is conflict-free; strawman with interleaved addressing | Interleaved variant is slower | low | ABL (optional); padding is decoration without a 2-D tile |
| Warp-level primitives | 3 | `warpReduceSum` tail for the last 5 stages, or one warp per candidate | Fewer barriers, so lower kernel-1 time | low–medium | ABL (strongest on-syllabus); `__ballot_sync` MENTION |
| OpenMP fork/join, `parallel for` | 4 | CPU arm over candidates | Thread scaling saturates at memory bandwidth, well below 64 cores | low code, one job | Tier-2 baseline, else FINAL |
| Schedules | 4 | static vs dynamic vs guided | Uniform iterations: static best, `dynamic,1` worst | low | FINAL |
| Data scoping | 4 | Accumulators declared inside the loop | None | none | MENTION |
| Synchronization constructs | 4 | No shared writes exist | None | – | Decoration now; FINAL only with a top-K merge |
| Reduction clause | 4 | The lecture's `dot_prod` is this inner loop; bridges to GPU tree and warp reductions (same reordering, hence tolerance validation) | Reduction over dimensions loses to parallel-over-candidates (granularity) | low | Discussion now; FINAL ablation |
| "Remove printf before timing" | 4 | Methodology rule | – | none | CORE |
| Lossless vs lossy; LZ77 | 5 | gzip/zstd on raw FP32 as the negative control | Lossless ratio near 1 (the slide's claim, on new data) | low, host | CORE |
| Prediction | 5 | Predictor study: none, previous dimension (lecture), per-dimension mean | The lecture predictor does not lower residual entropy | low, host | CORE |
| Quantization + SZ error bound | 5 | Error-bounded codes; scoring on codes inside the kernel | Kernel and H2D time fall by about the compression ratio; error within bound | medium | CORE |
| Entropy coding, Shannon entropy, compression ratio | 5 | Entropy of the codes; Huffman on host | How far fixed-rate bits sit above the entropy bound | low, host | CORE (analysis) |
| RLE | 5 | No runs to exploit | – | – | Decoration |
| Bitstream/metadata; code taxonomy | 5 | Header counted in the ratio; device format block-block, storage block-variable | – | none | MENTION |

## C. Data reduction

**Why it improves performance here.** At Q = 1 the kernel reads about one byte per flop and the streamed scope is PCIe-bound, so time is governed by bytes moved. A b-bit code should therefore cut both kernel and H2D time by about 32/b. Any shortfall measures decode cost and departure from the bandwidth bound. This makes the mandatory requirement the direct test of the paper's central claim.

**Design, mapped onto the Week 5 pipeline**
- **Quantity compressed:** the candidate matrix. The query stays FP32.
- **Prediction:** per-dimension mean μ_d, residual r = x − μ_d. Compare against "no predictor" and the lecture's previous-sample predictor by residual Shannon entropy.
- **Quantization (the only lossy step):** the user sets ε, Δ = 2ε, k = round(r/Δ), predictable if |k| ≤ R (R = 127 for int8). Otherwise the sample takes the exception path; report the exception rate.
- **Entropy coding:** Huffman on the codes, host-side only. On the device the format stays fixed-rate, because variable-length codes break random access and coalesced fixed-stride reads.
- **Lossless control:** gzip/zstd on raw FP32.

**Where each step happens**
- Compression runs offline on the host; report its throughput.
- Codes cross the wire and stay resident in global memory.
- Decompression is fused into the kernel: q·x′ = q·μ + Δ·Σ q_d·k_d, where q·μ is one constant per query.
- A second variant decodes to FP32 on the device and then runs the unmodified kernel. The pair separates wire benefit from compute benefit.

**Measurements**
- Compression ratio (fixed-rate, and the entropy bound 32/H).
- Compression time and decode cost.
- Maximum element error against ε.
- Score error against the analytic bound. My derivation, to be verified: worst case ε·√D, expected RMS about ε/√3 for a unit-norm query.
- `h2d_ms`, kernel time, end-to-end time, crossover shift, maximum resident N.
- Ranking fidelity: recall@K against the FP32 reference.
- Sweep ε to draw a rate–distortion curve.

Fidelity and entropy need real embeddings. Synthetic vectors make both meaningless.

**What would look like a stretch to the instructor**
- **FP16 alone:** reads as a type change. Keep it as the lowest rung of the ladder.
- **Matryoshka truncation:** dimension reduction from the embedding model, with no quantization, entropy or error bound. Secondary at most.
- **Product quantization:** vector quantization was not taught, and it is the index the project scoped out.
- **Binary codes with rescoring:** on-syllabus as 1-bit quantization, but it rebuilds the first-pass stage.
- **Pre-normalization (§19) and TF32:** not data reduction.
- **cuSZ or nvCOMP on device:** on-syllabus, but a dependency risk for a predicted negative result; the host-side control is enough.

## D. The final

**What the midterm paper should set up**
- **Capacity argument:** one 80 GB GPU holds about 13M FP32 vectors. Beyond that the choice is scale out or compress, which unifies midterm and final.
- **Future-work design:** candidates sharded across ranks, query broadcast, scores or top-K gathered with device pointers.
- **Schema:** add `threads`, `ranks`, `codec`, `error_bound` and `bits` columns before the first recorded run freezes it.
- **Unverified on JARVIS:** hpcx, openmpi and mpich modules exist, but whether any is CUDA-aware is not recorded.

**OpenMP in the midterm: yes, at Tier 2, as a baseline only.**
- A scalar single-thread reference is a strawman; the spec's "no reassociation" rule prevents auto-vectorizing the reduction.
- `parallel for schedule(static)` over candidates is a few lines on the serial source, which is the course's "orthogonal to functionality" point. An inner `omp simd reduction` would vectorize the dot product; `simd` is not in the KB.
- The final requires this arm anyway, so the work is prepaid.
- CPU serial stays the trust anchor. Schedule and thread-scaling studies wait for the final.

## E. Vocabulary

**Use the course's words**
- Week 1: scale up / scale out, shared / distributed memory, GPU-aware MPI.
- Week 2: host / device, PCI bus, grid / block / thread, SM, CUDA core, SIMT, predication, registers / local / shared / global / constant memory, `__syncthreads()` barrier, data race, RAW/WAR/WAW.
- Week 3: warp, resident blocks and residency (not "occupancy"), coherent warps and divergence, coalesced access and the 128 B transaction, SoA / AoS, bank conflict, padding, warp-level primitives.
- Week 4: fork/join, work sharing, schedule, private / shared, reduction, implicit barrier.
- Week 5: data reduction, lossless / lossy, prediction, quantization, entropy coding, error bound ε, bin width Δ = 2ε, quantization code, predictable / exception path, compression ratio, Shannon entropy, rate–distortion.

**Not introduced by the course; define at first use**
- Performance modelling: arithmetic intensity, roofline, ridge point, strong / weak scaling, crossover.
- GPU specifics: occupancy, L1/L2 cache, `cudaEvent` timing, pinned memory, shared-memory tree reduction, TF32, thread-block clusters.
- Libraries and kernels: cuBLAS, GEMM, tiling.
- Retrieval: top-K, recall@K, nDCG, HNSW, IVF-PQ, product / scalar / binary quantization, Matryoshka, re-ranking.

**Stale in Task 001 §6.** It was checked against Week 2 only. Week 3 has since taught warps, coalescing, residency, bank conflicts and warp primitives. It also assumes the A100; the platform is the H100.

## F. Position on motions

- **M1:** The thesis should be that exact scoring at Q = 1 is governed by bytes moved, not flops. The hypotheses are H1 (decomposition, not hardware), H2 (crossover), and H3 (error-bounded quantization buys about the compression ratio in kernel and transfer time at a bounded ranking cost). Data reduction belongs inside the thesis.
- **M2:** Drop "GPU beats CPU" and "quantization preserves recall" as novelty. The candidate angle is SZ-style error-bounded quantization with compressed-domain scoring under one bytes-moved model. Novelty is not known to be graded, and the reference cap is tight.
- **M3:** Cut the scope. Midterm is Q = 1 with CPU serial, GPU serial (capped), the 6×256 arm and the quantized arm, N to 10⁶ or more, plus two or three ablations. Defer the tiled arm, the Q sweep, top-K and filters to the final; drop pgvector.
- **M4:** As section C. One faithful technique with the full Week 5 pipeline, FP16 as a rung, lossless as the negative control.
- **M5:** Keep the GPU-serial control. Add OpenMP at Tier 2. cuBLAS is optional, and at Q = 1 it is a GEMV. pgvector is not a like-for-like baseline and is not required.
- **M6:** Synthetic data for timing. Real embeddings are mandatory for entropy, compression ratio and fidelity. Frame the workload at corpus scale to meet the "demands HPC" criterion.
- **M7:** The course teaches no statistics, so the spec's warmup and median are sufficient. Add the bytes/bandwidth model, the residency-knee prediction, a "falsified if" clause per hypothesis, and NUMA and shared-node threats.
- **M8:** As section B. Texture memory, RLE, locks and padding are decoration.
- **M9:** Use the course's section order, plus conclusion and future work. Keep references within one column and mark result placeholders explicitly.
- **M10:** The critical path is the CPU reference, the harness, the 6×256 arm, the quantized arm and one batched sweep. Put every ablation in the same sbatch submission, because each campaign is a human round trip.

Harness notice for the user: the claude.ai Runway connectors need authorization in claude.ai connector settings before they can be used; this report did not need them.
