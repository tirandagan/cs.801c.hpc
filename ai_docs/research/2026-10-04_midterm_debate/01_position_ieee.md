# Position paper: IEEE publishability and paper craft

> Research-team record, 2026-10-04. This is one member's position at one point in the debate, not a decision.
> The outcome is in `40_verdict.md`; what was approved is in `50_approved_plan.md`. Figures quoted here are
> derivations, estimates or a small pilot, never benchmark results.

# IEEE publishability and paper-craft report

## A. Publishability checklist (criterion — source)

1. **Falsifiable, scoped claims stated up front** — SIGPLAN Empirical Evaluation Checklist ("Clearly stated claims") [S9]; IPDPS 2027 asks for "key insights and contributions with novelty" [S4].
2. **Novelty against named prior work, with its limitations stated** — IPDPS 2027 [S4]; Cluster 2026 ("originality, technical depth and correctness, potential impact") [S5]; Levin and Redell ("Original ideas", "Context") [S8].
3. **Lessons that outlive the artifact** — Levin and Redell ("Lessons", "Choices") [S8]; Cluster accepts experience papers only if lessons and impact are explicit [S5].
4. **Fair base case** — Hoefler-Belli Rule 1 (state whether the base is best serial; give its absolute performance) [S1]; Lee et al. found the GPU advantage fell to 2.5x on average once both sides were tuned [S10].
5. **Upper bounds shown** — Rule 11 [S1]; roofline [S11].
6. **A model that explains or predicts, not just curves** — Rule 11 and the interpretability argument [S1]; Tichy [S12].
7. **Statistics** — Rules 5 to 8: state determinism, give confidence intervals, do not assume normality, compare soundly, consider percentiles [S1]. In their survey only 2 of 95 applicable papers reported CIs.
8. **No averaged ratios** — Rules 3 and 4: summarize costs, not speedups [S1].
9. **All factors, levels and setup documented; timing method reported** — Rules 9 and 10 [S1].
10. **No cherry-picking; subsets justified; negative results reported** — Rule 2 [S1].
11. **Principled workload** (real data, standard benchmark) — SIGPLAN checklist [S9].
12. **Relevant metrics** — SIGPLAN [S9]; the IPDPS "Measurements, Modeling, and Experiments" track names accuracy alongside time [S4].
13. **Reproducibility artifact** — SC26 makes the Artifact Description mandatory, with optional badges [S6]; IPDPS requires a reproducibility appendix after acceptance [S4].
14. **Limitations and threats to validity stated** — IPDPS 2027 [S4].
15. **Form and integrity**:
    - Template: `\documentclass[conference]{IEEEtran}`, US Letter, two columns, 10 pt; no symbols, math or footnotes in title or abstract; captions below figures, heads above tables; bracketed numeric citations [S2][S5].
    - Abstract: one self-contained paragraph of 150 to 250 words, followed by Index Terms [S3].
    - AI-generated text, figures and code are disclosed in the Acknowledgments, naming the system, the sections and the level of use [S13].
    - All IEEE content is CrossCheck-screened [S14].
    - No dual submission; arXiv/TechRxiv preprints are not prior publication [S4][S15].

## B. Blunt assessment

**What gets it rejected today**

- **The v1 hypotheses are not informative.** "Will not necessarily make it faster" (spec section 16) cannot be falsified. A `<<<1,1>>>` kernel being slow and a GPU beating a serial CPU beyond some N are both known before the experiment. Keep the GPU-serial arm for the talk, not as a claim.
- **Strawman baseline.** Scalar serial CPU as the only comparator fails criterion 4. Every speedup quoted against it will be discounted.
- **No kernel novelty.** Exact inner-product scoring is SGEMV/SGEMM. FAISS-GPU already publishes optimized brute-force search with k-selection [S16]. The 6x256 one-dimension-per-thread design is a teaching design, not a contribution.
- **The model is for the wrong machine.** Task 001's ridge (12.5 flop/byte, Q about 25) is computed for an A100; the platform is H100. Recompute from constants measured on JARVIS, not datasheets.
- **"Re-ranking" at N = 10^7 is not re-ranking.** It is flat brute-force search. Either cap the rerank claim at literature-defensible depths or rename the axis honestly.
- **Returning the full Q x N matrix is unrealistic.** Rerank returns top-K, so the device-to-host growth is an artifact of the design. Say so or add top-K later.
- **Statistics.** Median, min and stddev without intervals, a determinism statement or a noise criterion fails criterion 7.
- **One GPU model, one dataset, one embedding model.** Generalization is weak (criterion 3).
- **Data reduction is absent.** That fails the course requirement and leaves out the most interesting science.
- **The expansion is too wide for 5 to 6 pages** and for one human-in-the-loop submitter. The pgvector comparison is apples to oranges (database overhead) and invites attack; cite it as context only.
- **Spec inconsistency.** Section 2 ties 1,536 dimensions to text-embedding-3-small, but the chosen dataset is text-embedding-3-large (native 3,072) shortened to 1,536. The data is already Matryoshka-reduced [S17]. That is an asset, but only if stated.

**What is promising**

- The two-crossover decomposition and the three deployment scopes are a clean factorization.
- AI(Q,N) gives a quantitative prediction.
- cuBLAS as a ceiling satisfies Rule 11.
- Real embeddings with an FP64 oracle and recall/nDCG are the right metrics.
- Byte-identical inputs and one CSV row per repetition make the project artifact-ready.
- Naive versus tiled is a controlled ablation.
- Rerank is where compressed first-pass scores meet full precision, which is the natural home for a fidelity-per-byte question.

## C. Candidate thesis framings

### Framing 1 (recommended; data reduction is central): "Bytes, not flops"

**Research question.** In which regimes is exact scoring governed by bytes moved, so that data reduction is the first-order lever, and when does parallel design take over?

**Model.** T_gpu = t0 + N·b_r/B_pcie (streamed scope only) + max(bytes/B_mem, flops/F). T_cpu = a(Q)·N. Here b_r is bytes per vector under reduction r. The four constants t0, B_pcie, B_mem and F are measured in a separate calibration run.

| | Hypothesis | Measurement that confirms or refutes it |
|---|---|---|
| H1 | Below the ridge Q*, the speedup from reduction r equals its compression ratio (FP16 2x, int8 4x, truncation D/d'), within the measurement interval. Above Q*, FP16 and int8 gains fall toward their flop-rate ratio; truncation stays at D/d'. | Time versus Q for each reduction, tiled arm, kernel-only scope. |
| H2 | The streamed crossover N* = t0 / (a − b_r/B_pcie − k_r) exists only if the denominator is positive. Against a vectorized CPU at Q=1 with FP32 this is genuinely open (my expectation, not a measurement). Reduction or batching creates the crossover and shifts it as predicted. | Streamed-scope N sweeps for each reduction and Q; predicted versus observed N*. |
| H3 | Uniform quantization with step Δ gives cosine-score error with RMS about Δ/√12 for unit-norm queries. Rank flips at K are predicted from the empirical score-gap distribution. | Score-error histograms and recall@K / nDCG@10 against the FP64 oracle. |
| H4 | Lossless coding yields a ratio near 1, and an SZ-style predictor does not help because adjacent dimensions are uncorrelated. A negative result with a mechanism. | Byte entropy and lag-1 autocorrelation, computed offline on the CPU. |

**Contribution bullets.**
- A model with four measured constants that predicts time across N, Q, scope and reduction.
- A time-versus-fidelity Pareto frontier for exact scoring on real embeddings.
- An explained negative result for lossless and predictive coding.
- An open artifact.

### Framing 2: Regime transition (the 2026-09-29 expansion, sharpened)

**Research question.** Does roofline predict the transition from memory-bound to compute-bound in batched scoring, and how much of cuBLAS's performance does a hand-tiled kernel recover?

- **H1:** The transition occurs at the Q* computed from measured B_mem and F, within a stated factor.
- **H2:** The naive batched arm stays flat in throughput per byte for every Q.
- **H3:** The tiled arm reaches a stated fraction of SGEMM above Q*.

Measurements: GFLOP/s versus AI plotted on the roofline. Honest novelty: low, since roofline for GEMM is textbook. This is a methodology or teaching contribution. Data reduction would be bolted on.

### Framing 3: Placement decision

**Research question.** Where should exact rerank run? A break-even surface over (N, Q, residency).

- **H1:** With device-resident data, N* is set by t0/a alone.
- **H2:** The streamed penalty equals the PCIe term.
- **H3:** Reduction shifts the surface by the compression ratio.

This is a subset of Framing 1, which is why I recommend merging it in.

## D. Paper skeleton for the midterm draft

Write in LaTeX IEEEtran from day one: `\documentclass[conference]{IEEEtran}`, IEEEtran.bst, vector PDF figures at column width (3.5 in). Replace the planned `report/report.md`.

**Column budget (6 pages = 12 columns)**

| Section | Columns | Content |
|---|---|---|
| Title, Abstract, Index Terms, I. Introduction | 1.5 | Problem, gap, model, contributions |
| II. Background | 1.0 | Rerank stage, cosine as GEMM, roofline, quantization, the Matryoshka-shortened dataset |
| III. Design and Methods | 4.0 | A: model and hypotheses, with predictions fixed before running (1.0). B: arms and kernels (1.25). C: reduction techniques and the error model (0.75). D: measurement protocol and statistics (1.0). |
| IV. Experimental Results | 3.0 | Calibration, one subsection per hypothesis, threats to validity |
| V. Related Work | 0.75 | Placed late, as the course lists it |
| VI. Conclusion | 0.25 | |
| Acknowledgment (AI disclosure) and References | 1.5 | References at most 1 column: about 15 entries, so choose them deliberately |

**Figures**

- Fig. 1: pipeline and the three scopes (schematic).
- Fig. 2: roofline with predicted AI(Q) and measured points.
- Fig. 3: time versus N (log-log), model lines, measured medians with CIs, crossovers marked.
- Fig. 4: reduction speedup versus Q against the compression-ratio line.
- Fig. 5: fidelity versus bytes per vector (Pareto).

**Tables**

- Table I: platform and software (Rule 9).
- Table II: factors and levels.
- Table III: calibrated constants with CIs.
- Table IV: hypothesis, prediction, observation, verdict. This is the headline table.
- Table V: per reduction: ratio, encode cost, predicted versus measured score error, recall@10.

**Abstract.** Five sentences: context, gap, approach (model plus experiment), findings (placeholders), implication. Give absolute numbers and the base case. No math, symbols or citations.

**Introduction.** Four moves:
1. Rerank is where precision is restored.
2. It is unknown when GPU placement and data reduction pay off.
3. A bytes-moved model answers this.
4. Three or four contribution bullets, each a testable statement tied to a figure or table. Never "we implement X".

**Drafting while results are pending.**
- Write sections I, II, III and V, the threats subsection and all captions now.
- Fix the predictions in section III before any sweep runs.
- Never hand-type a number. Use `\result{key}` macros generated by the analysis script from the CSVs. Undefined keys render as a visible `[PENDING: experiment id]`.
- Pending figures are empty axes marked PENDING. Never use synthetic curves.
- Draft the AI-use Acknowledgment now [S13], and ask the instructor about the course's own AI policy.

## E. Venue tiers (single author, course project)

| Tier | Venue | What it would additionally demand |
|---|---|---|
| 0 (always) | arXiv / TechRxiv preprint [S15]; public repository with a DOI | Nothing beyond the midterm paper |
| 1 (realistic) | IEEE HPEC: 6-page full paper or 2-page extended abstract; prefers "strong, quantitative results"; the 2026 deadline was 14 July, the 2027 date is UNVERIFIED [S7] | The final-project results |
| 1 | IISWC short-paper/poster track: 4 pages [S18] | Same |
| 1 | SC or IPDPS workshops (PMBS at SC; IPDPS 2027 workshops are announced in November 2026) [S19][S4] | Same |
| 1 | HiPC Student Research Symposium: 2 pages (2023 rules; 2026 UNVERIFIED) | Same |
| 2 (stretch) | IISWC tools/benchmark or regular paper: 6 to 10 pages, double-blind [S18] | A second GPU generation, two or more embedding models or datasets, tuned baselines (MKL/OpenBLAS, FAISS-GPU or cuVS), top-K, an artifact, an anonymized repository |
| 2 | ISPASS: 9 pages (2026) [S20] | Same |
| 2 | IEEE CAL: 4 pages including references, "early, high-impact results" [S21] | Same, compressed to one insight |
| 2 | IEEE Access: soundness over novelty; APC about $2,160 (UNVERIFIED from an official page) | Same, plus the fee |
| 3 (not realistic now) | IPDPS main track (2027 paper deadline is 8 October 2026) [S4]; IEEE Cluster (10 pages) [S5]; SC; TPDS | A new technique or a cross-platform insight |

## F. Position on motions

- **M1:** Adopt Framing 1. The thesis is that bytes moved, not flops, govern exact scoring below the ridge, with H1 to H4 fixed before any sweep. Drop "GPU serial versus parallel" as a research question.
- **M2:** Claim the calibrated regime model, the fidelity-per-byte frontier and the explained negative result. Do not claim kernel novelty, GPU-versus-CPU speedup, or the roofline itself. Realistic tier: HPEC, workshop or IISWC short paper.
- **M3:** For the midterm: vectorized CPU, the naive 6x256 arm, the tiled arm and cuBLAS; reductions FP32, FP16, int8 and truncation; N from 10^2 to 10^6; Q in {1, 32, 512}, with 8 and 128 if time allows; kernel-only and streamed scopes. Defer N = 10^7, MPI and FAISS to the final; cut pgvector.
- **M4:** FP16, int8 with Δ chosen from a score-error bound (the SZ quantization stage), and Matryoshka truncation, each as transfer-plus-compute formats. Lossless and predictive coding are an offline negative result. Measure ratio, time and score error, plus recall@K and nDCG@10 against the FP64 oracle.
- **M5:** Scalar serial CPU stays the correctness anchor only. The performance baseline must be vectorized (`-O3 -march=native`) and ideally CPU BLAS plus a minimal OpenMP `parallel for`; BLAS availability on JARVIS is UNVERIFIED. cuBLAS is the ceiling. GPU-serial is a capped, talk-only control.
- **M6:** Real embeddings throughout. Synthetic data is acceptable for timing only after showing timing is data-independent. Label N at or below 10^4 as rerank depth and larger N as flat search.
- **M7:** At least 30 timed repetitions where cheap. Report median, nonparametric 95% CI and min. Noise criterion: CI half-width at most 5% of the median, else add repetitions. Randomize configuration order; use at least two independent jobs; report times, not averaged speedups. Threats: one GPU model, one dataset, full-matrix output.
- **M8:** Design elements: coalescing, shared-memory tiling, barriers, bank-conflict padding, quantization and entropy. Ablations: warp-shuffle versus tree reduction, naive versus tiled. Discussion only: divergence, `__constant__`, OpenMP scheduling.
- **M9:** IEEEtran from day one, the section D outline, and Table IV (hypothesis to verdict) as the spine.
- **M10:** Minimum viable paper is tiled plus cuBLAS plus vectorized CPU, four formats, the small N x Q grid, a 100k real subset, and two sbatch campaigns (calibration and pilot, then the sweep). Critical path: tiled kernel, then the calibration job, then the CSV-to-`\result` pipeline.

## Sources

- [S1] Hoefler and Belli, SC'15, doi:10.1145/2807591.2807644 — rules read from https://htor.inf.ethz.ch/publications/img/hoefler-scientific-benchmarking.pdf
- [S2] IEEE conference template: https://www.overleaf.com/latex/templates/ieee-conference-template/grfzhhncsfqn ; https://www.ieee.org/conferences/publishing/templates.html (the page returned empty on fetch; URL confirmed by search only)
- [S3] https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/structure-your-paper/ (search snippet only, not fetched)
- [S4] https://www.ipdps.org/ipdps2027/2027-call-for-papers.html
- [S5] https://clustercomp.org/2026/papers/
- [S6] https://sc26.supercomputing.org/program/papers/reproducibility-appendices-badges/
- [S7] https://ieee-hpec.org/call-for-papers/
- [S8] Levin and Redell, 1983: https://www.seltzer.com/margo/teaching/CS508.19/background/p264-levin.pdf
- [S9] https://www.sigplan.org/Resources/EmpiricalEvaluation/
- [S10] Lee et al., ISCA 2010, doi:10.1145/1815961.1816021
- [S11] Williams, Waterman and Patterson, CACM 2009, doi:10.1145/1498765.1498785
- [S12] Tichy, IEEE Computer 1998, doi:10.1109/2.675631
- [S13] https://open.ieee.org/author-guidelines-for-artificial-intelligence-ai-generated-text/
- [S14] https://www.ieee.org/publications/rights/cross-check-main (the commonly quoted 30% threshold is UNVERIFIED as official)
- [S15] https://www.ieee.org/content/dam/ieee-org/ieee/web/org/pubs/author_version_faq.pdf
- [S16] Johnson, Douze and Jégou, IEEE Trans. Big Data, doi:10.1109/TBDATA.2019.2921572 ; https://arxiv.org/pdf/1702.08734
- [S17] Kusupati et al., arXiv:2205.13147; the 3,072 native size and Matryoshka shortening were seen only in secondary sources (https://weaviate.io/blog/openais-matryoshka-embeddings-in-weaviate) — UNVERIFIED against OpenAI documentation
- [S18] https://iiswc.org/iiswc2026/cfp.html ; https://iiswc.org/iiswc2026/cfposter.html
- [S19] https://pmbs-workshop.github.io/
- [S20] https://ispass.org/ispass2026/submission.php (search snippet only)
- [S21] https://www.computer.org/digital-library/journals/ca/cfp-ieee-computer-architecture-letters

## Project files read

- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/tiran_project/cuda_vector_similarity_benchmark_spec_final.md (sections 1, 2, 14 to 21)
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/tasks/001_batched_query_impact_analysis.md (in full)
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/course_slides/course_knowledge_base.md (in full)

Note for the user: the claude.ai Runway connectors need authorization in claude.ai connector settings before their tools can be used; they were not needed for this report.
