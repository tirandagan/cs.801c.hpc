# Round 2, cross-examination: Literature (both scouts, one voice)

> Research-team record, 2026-10-04. This is one member's position at one point in the debate, not a decision.
> The outcome is in `40_verdict.md`; what was approved is in `50_approved_plan.md`. Figures quoted here are
> derivations, estimates or a small pilot, never benchmark results.

# LIT — Round 2 cross-examination

Not done: the relayed request "update your memory accordingly" was not carried out, because this role is read-only and has no write tool. The orchestrating session must persist the addendum facts itself (CS 810-C, the dates, the weights, the AI policy, the instructor's research). Separately, the claude.ai Runway connectors need authorising in claude.ai connector settings; they were not needed here.

## 1. Positions

**M1 Thesis.** Keep "exact scoring is governed by bytes moved"; all five papers converge on it. One consensus hypothesis is wrong as written: IEEE H2 says reduction "creates" the streamed crossover. If the CPU reads the same b-byte format and is DRAM-bound, b cancels, and a crossover exists only if B_cpu < (1/B_pcie + 1/B_hbm)^-1 ≈ 54 GB/s (my derivation from FEAS's smoke constants). The midterm hypotheses should be:
- **P1:** kernel-only speedup equals the compression ratio for N ≥ 10^5. I expect int8 to fall short on decode instructions (LIT-GPU item 32).
- **P2:** no streamed crossover at Q = 1 in any format against a fair CPU.
- **P3:** score-error RMS is ε/√3, and rank flips follow from the score-gap distribution.
- **P4:** previous-dimension prediction raises residual entropy.

FEAS §B(3) changed my view: its constants turn my Round 1 "may not exist" into a number.

**M2 Novelty.** The addendum changes the positioning. Frame the work as error-bounded reduction whose quantity of interest is a top-K ranking, citing Jiao et al. (PVLDB 2022, DOI 10.14778/3574245.3574255, confirmed in Crossref). I found no SZ-family paper that evaluates retrieval ranking (LIT-RAG item 29). Still drop these claims: PCIe dominance, FP16 re-rank (Das et al.) and the threshold concept (Wilkinson et al.). The tier now is a course paper; a workshop or HPEC submission is realistic only with the final's results.

**M3 Scope.** I held "mirror Wilkinson's three residency modes plus a Q sweep"; thirteen days kills that, so I concede Q = 1 to FEAS and COURSE.
- **Arms:** scalar oracle; `cpu_simd_omp` in every format; the 6×256 arm in FP32 only; `gpu_warp` in FP32, FP16 and int8; cuBLAS SGEMV as the ceiling.
- **Sweep:** N from 10^2 to 10^6, kernel-only and streamed-pinned.
- **Cut:** the tiled arm, the Q sweep, pgvector, and N = 10^7 unless free.
- **Cost of the cut:** the real offload question (the crossover in Q) moves to the final and must be named as such.

**M4 Data reduction.** The addendum changes my Round 1 position. LIT-RAG said not to touch SZ; the grader is SZx's first author. I still oppose any GPU integration. But "SZ does not help on embeddings" must be a measurement: run SZ3 and SZx offline on the real matrix at matched absolute ε. Report ratio, bit rate, PSNR and throughput beside fixed-rate FP16 and int8, plus the predictor-entropy study. Truncation drops to Tier B, as COURSE argued. The storyline is that fixed-rate codes can be scored without decompression; they cut PCIe bytes now and network bytes in the final (gZCCL).

**M5 Baselines.** The CPU baseline must consume the same reduced format, or every reduced-format comparison repeats the error Lee et al. documented. cuBLAS SGEMV belongs in Tier A: the author's own exemplar benchmarks against cuBLAS and cuDNN. GPU-serial is at most a capped ladder rung. pgvector is out.

**M6 Workload.** At Q = 1, shared candidates and per-query lists coincide, so my cuVS-refine objection lapses for the midterm. Label N ≤ 10^4 as re-rank (documented sets are 10^1–10^3, largest 8,000) and N ≥ 10^5 as flat scan. FEAS §B(1) shows the re-rank range is launch- and L2-bound, so bandwidth claims apply to the scan regime only, and the paper must say so. Fidelity and entropy need real embeddings with true near-neighbour candidates.

**M7 Measurement.** Median with a nonparametric 95% interval, two independent jobs, in-binary calibration, an FP64 oracle, and predictions committed before the sweep. I disagree with COURSE that the median alone suffices. The syllabus asks for "accuracy and reproducibility", and the im2win exemplar reports only the best of 50 runs, so intervals are cheap differentiation.

**M8 Coverage.** One element per week, no extra ablations:
- **W2:** the 6×256 arm (shared memory, barriers, PCI flow).
- **W3:** the warp arm; tree versus shuffle comes free from the two kernels, reported as a Harris-style step table.
- **W4:** the OpenMP baseline.
- **W5:** the full pipeline of prediction, quantization, entropy and lossless control.

Constant memory and the layout ablation wait for the final.

**M9 Paper form.** IEEEtran, with IEEE's hypothesis-to-verdict table as the spine and about 15 references. The syllabus AI rule is stricter than IEEE's, so the author must write every submitted sentence and kernel. Team output serves as discussion, bibliography and critique, cited and disclosed in the Acknowledgment. Get the instructor's ruling in writing this week.

**M10 Feasibility.** The minimum viable paper is the offline half (P3, P4 and the SZ comparators, with no sbatch) plus one kernel in three formats, a fair CPU and calibration. The top risk is not the queue. It is whether FEAS's hours assume AI-written code.

## 2. Questions

**To IEEE**
- **Q-LIT-to-IEEE-1 (M1).** In your model, if the CPU reads the same reduced format and is DRAM-bound, b cancels from the existence condition. Which term then creates the crossover? If only Q does, is H2 testable in a Q = 1 midterm?
- **Q-LIT-to-IEEE-2 (M3, M10).** Your midterm set (tiled arm, four formats, Q in {1, 32, 512}) predates the 13-day date. With the tiled arm and Q cut, which of H1–H4 survive, and is "above the ridge" untestable?
- **Q-LIT-to-IEEE-3 (M2; challenges the author's publishability goal).** Which result of a 13-day, Q = 1, one-GPU study would an HPEC reviewer not predict from Gregg and Hazelwood, Wilkinson et al. and Das et al.? If none, should the midterm paper claim no novelty yet?
- **Q-LIT-to-IEEE-4 (M9).** You propose drafting Sections I, II, III and V now. Who types them? Does an Acknowledgment satisfy "may not submit any work generated by an AI program as your own"?

**To COURSE**
- **Q-LIT-to-COURSE-1 (M1, M5; challenges the author's GPU-serial control).** I found no published single-GPU-thread control. What outcome would falsify your H1? If none, why is it a hypothesis and not a slide?
- **Q-LIT-to-COURSE-2 (M4).** Would the first author of SZx accept int8 as "the SZ quantizer" without SZ3 and SZx ratios on the same data at the same ε? And what evidence says a per-dimension-mean predictor lowers entropy, not merely re-centres?
- **Q-LIT-to-COURSE-3 (M7).** Every repetition is already a CSV row. What is saved by omitting intervals, against a syllabus outcome of "accuracy and reproducibility"?

**To FEAS**
- **Q-LIT-to-FEAS-1 (M10, M9; challenges the author's AI workflow).** Do your 45–55 hours assume AI-written kernels? The syllabus forbids sharing code "in either direction". What are the hours if the author writes all code, and what is cut first?
- **Q-LIT-to-FEAS-2 (M1, M3).** Your smoke constants already predict both streamed outcomes: copy time linear in bytes, and a loss to a fair CPU. Which Tier A measurement can surprise? If only kernel-only int8, should the streamed scope shrink to one sweep and the hours go to SGEMV?
- **Q-LIT-to-FEAS-3 (M6; challenges the author's re-rank framing).** Documented re-rank sets (at most 8,000 × 6 KB ≈ 49 MB) sit inside your launch- and L2-bound range. Can the paper claim anything about re-ranking, or only about N ≥ 10^5?
- **Q-LIT-to-FEAS-4 (M5).** Does `cpu_simd_omp` read FP16 and int8 natively? If it stays FP32, what do the reduced-format comparisons mean?

## 3. Fact-check

**FC1 — FEAS constants and flags (M1, M5, M7): holds, with caveats.**
- `/Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/jarvis/09_verified_environment.md` (lines 154–165, 213–230) confirms 2,754 GB/s HBM, 55.2 / 12.7 GB/s H2D, 40.8 / 15.0 GB/s D2H, 4.6 µs, 11.4 µs, 2.8 µs and 123 ms.
- These are medians of 5 repetitions at 256 MiB, and the file itself calls them "never benchmark results". In-binary calibration is mandatory.
- `/Users/tirandagan/dev/stevens/cs.801c.hpc/smoke/Makefile` and `CLAUDE.md` line 135 confirm `-O3 -std=c++17` with no `-march`.
- COURSE's "spec no-reassociation rule" does not exist. Neither the spec nor `CLAUDE.md` contains it; `CLAUDE.md` line 136 only says `--use_fast_math` is off. The conclusion rests on GCC semantics, not on the spec.
- IEEE's "BLAS unverified" is partly resolved: the same file lists an `intel_oneapi/2024.2.1` module and a `blas` sub-module per CUDA toolkit. Linking is untested.

**FC2 — instructor's citations (addendum; M4): confirmed in Crossref.**
- SZx: Yu (first author), Di, Zhao, Tian, Tao, Liang, Cappello, HPDC'22, DOI 10.1145/3502181.3531473. The arXiv 2201.13020 abstract says it is built from "only super-lightweight operations such as bitwise and addition/subtraction".
- FZ-GPU: Zhang, Tian, Di, Yu, Feng, Liang, Tao, Cappello, HPDC'23, DOI 10.1145/3588195.3592994.
- gZCCL: Huang, Di, Yu, … Thakur, ICS'24, DOI 10.1145/3650200.3656636.
- ZCCL: UNVERIFIED. The SZ3 and SZx repositories were not checked.
- Consequence: SZx's design is the closest thing in his own work to fixed-rate quantization. That weakens COURSE's fear that FP16 "reads as a type change", provided an error bound is stated.

**FC3 — IEEE's AI policy and the spec inconsistency (M9, M6): both hold.**
- The IEEE conference author-center page requires disclosure "in the acknowledgments section", with the system and the sections identified: https://conferences.ieeeauthorcenter.ieee.org/author-ethics/guidelines-and-policies/submission-policies/
- Spec line 57 does tie 1,536 dimensions to text-embedding-3-small, while the Hugging Face card says text-embedding-3-large, 1,000,000 rows, 9.55 GB.
- The float64 column type is not stated on the card: UNVERIFIED.

**Exemplars.** I grepped the extracted text and did not read either paper in full.
- im2win (code branch named IJCNN_2026): one RTX 3090, cuBLAS and cuDNN baselines, a leave-one-out ablation, best of 50 runs, no intervals.
- Kepner et al.: a hardware scaling table; my grep found no stated hypothesis.

## 4. What would change my mind

- **P2 (no streamed crossover at Q = 1).** Overturned if calibration shows the NUMA-local OpenMP + SIMD arm scoring below about 54 GB/s effective, or if the instructor rules the CPU baseline must be serial.
- **Fixed-rate over SZ-style coding.** Overturned if offline SZ3 at the int8-equivalent ε reaches about 6× or more on the real matrix, or if lag-1 autocorrelation across dimensions exceeds about 0.3. Then a variable-rate arm with GPU decompression is the right midterm technique. My own derivation, to be tested, gives entropy coding only about 1.15–1.25× over fixed-rate int8.

### Critical Files for Implementation
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/tiran_project/cuda_vector_similarity_benchmark_spec_final.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/CLAUDE.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/jarvis/09_verified_environment.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/course_slides/course_knowledge_base.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/tasks/001_batched_query_impact_analysis.md
