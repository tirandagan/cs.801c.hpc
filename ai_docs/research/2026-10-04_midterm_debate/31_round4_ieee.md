# Round 4, open motions: IEEE publishability and paper craft

> Research-team record, 2026-10-04. This is one member's position at one point in the debate, not a decision.
> The outcome is in `40_verdict.md`; what was approved is in `50_approved_plan.md`. Figures quoted here are
> derivations, estimates or a small pilot, never benchmark results.

# IEEE — Round 4: open motions M3 and M4

**Not done.** I did not update memory: this role is read-only and has no write tool. I wrote no plan file. Facts for the parent to record are under Notes.

All timings below are my derivations from the smoke constants in `09_verified_environment.md`, with host rates assumed; none is a measurement.

## M3

**(a) FP16 timed kernel: compromise, I trade `__dp4a` for it.**
- **What convinced me:** H1 says time is proportional to bytes. Two formats give one ratio; three (4, 2 and 1 byte per element) test linearity.
- **Why not dp4a:** it also quantizes the query, which widens δ, and it costs about 1 author hour against 0.25.
- **What each side gives up:** I give up dp4a (moved to the final) and the FP16 cut. LIT and COURSE get the timed kernel. FEAS's condition stands: templated kernel, at most 0.25 author hours, otherwise offline only.

**(b) Two-stage: compromise, executed with host selection and no new kernel.**
- **Pipeline:** int8 scan, D2H of scores (already timed), host threshold pass, host gather of W FP32 rows, then the existing FP32 kernel at N = W.
- **Cost:** about 35 harness lines and 0.75 author hours.
- **Points:** synthetic data, N ∈ {10^6, 3·10^6}, W ∈ {80, 10^3, 10^4}, with W taken from the offline study.
- **Check:** the composed sum is printed beside the executed time; agreement within 15% is itself a test.
- **What each side gives up:** LIT and COURSE give up device-side selection and real data on the device. FEAS and I give up "composed only".

The number nobody gave, at N = 10^6:
- The int8 scan saves about 1.67 ms.
- D2H of the 4 MB of scores (about 0.10 ms) and the K-th-best pass (about 0.3–1 ms) are also paid by single-stage FP32, so they cancel.
- The two-stage-only cost is gather plus H2D, about W × 6,144 B × 0.118 ns/B, assuming a 10 GB/s host gather:

| W | Extra cost (ms) |
|---|---:|
| 80 | 0.06 |
| 10^3 | 0.73 |
| 10^4 | 7.3 |

- Break-even is W ≈ 2×10^3, about 0.2% of N.
- COURSE's ≥ 1.5× holds only below roughly W = 10^3.
- FEAS's "would dominate" is wrong for selection and right for the gather at W = 10^4.

**Multi-GPU: accept.** "First stretch item" meets my dissent. Add one rule: if the instructor says on 10-06 that multiple GPUs must appear, the four-GPU shard run goes above the line and the 6×256 sweep becomes talk-only.

**Single-member additions.** I support the thread sweep. K = 100 is offline only. dp4a is withdrawn.

## M4

**(1) Primary format: compromise, a committed rule instead of a vote.**
- LIT and FEAS derive the same number: δ ≈ 0.012 for int8, a band of about 0.025. They differ only on whether W at that band is useful, which the data decide.
- LIT's FP16 figure checks out: relative error is at most 2^-11 per element, so δ ≤ 2^-11·‖q‖‖x‖ ≈ 4.9e-4.
- **Rule, committed before the study:** the certified format is the fewest bytes with median W_cert ≤ 100·K at N = 10^6. If int8 fails, FP16 is certified and int8 is the probabilistic format.
- M3(a) gives either outcome a timing.
- FP16 can be presented as SZ's pointwise-relative mode by citing Di et al. (TPDS 30(2), 2019; search-confirmed). The knowledge base (line 376) has absolute ε only, so the paper says the lecture taught the absolute mode.

**(2) Exceptions: I concede "rate only".** With a user-set ε it breaks the certificate.
- Adopt COURSE's side list, applied on the host to the returned scores (about 10 lines, no kernel change).
- LIT's rule is the fallback.
- FEAS's per-candidate bound is cut: untested, and it complicates the band test.

**(3) ε: I concede to COURSE, within a limit.**
- A range-fitted ε is fitted to the data, so "no violations" tests less.
- ε is user-set and swept offline only. The range-fitted value marks the zero-exception end, and per-dimension range becomes one offline row.
- The kernel runs one ε*: the smallest ε whose side list stays under a committed cap.
- COURSE gives up a GPU ε sweep. Kernel time does not depend on ε.

## Unanswered questions in my area

- **Numbered contribution or application note? (LIT)** Numbered, worded "we measure", on two conditions: W is predicted from ε and the score-gap density before measurement, and W_cert/W_99 is reported at three corpus sizes. Otherwise it is an application note. GAIPS stays UNVERIFIED (ACM returned 403 and the search summary conflated papers), so the claim carries "to our knowledge".
- **Split sockets (FEAS).** Neither option. Commit this rule: the H2 verdict is read at the largest thread count bound to GPU-local cores (`numactl`); split-socket rows are printed, flagged and excluded. The thread sweep already contains that point.
- **Acknowledgment wording (COURSE).** IEEE's text (fetched) requires disclosure "in the acknowledgments section", the system and the sections identified, and "the level at which the AI system was used"; code is in scope. Proposed wording:
  > "Generative AI was used in this work. Claude (Anthropic; [model, version], via Claude Code) [n] produced the first draft of Sections I–VII from the author's outline and results, and generated the benchmark source code and analysis scripts to the author's specification. The experimental design and literature search were developed with the same system. The author approved the design, ran all experiments, checked every reported number against the raw data, revised the text, and is responsible for the content."

  Reference: `[n] Anthropic, "Claude [model, version]," large language model, accessed via Claude Code, Oct. 2026.`
  
  "The author designed the experiments" would be untrue, so the statement does not say it.
- **Does disclosure satisfy the syllabus?** It meets the citation sentence only; the instructor must answer in writing on 10-06. If AI-written kernels are refused, I back FEAS's fallback, because every hypothesis is tested on `gpu_warp`.
- **dp4a price.** Moot, since it is withdrawn.

## Final votes

| Motion | Vote | Confidence |
|---|---|---|
| **M3** | Agreed core. FP16 timed if templated (≤ 0.25 h). Two-stage executed with host selection at six points, composed sum beside it. Thread sweep. Four-GPU run first stretch. dp4a, device selection and real data on device go to the final. | High |
| **M4** | Week 5 quantizer at 8 bits, user-set ε swept offline, host side list. Certified format chosen by the committed W_cert rule; FP16 as the pointwise-relative mode. | High |

## Notes for the calling agent

- **Memory facts to add:**
  - IEEE's AI-disclosure text is confirmed verbatim.
  - Di et al. (DOI 10.1109/TPDS.2018.2859932) is the SZ pointwise-relative citation.
  - GAIPS content is still unverified.
  - Round 4 positions are not decisions.
- **Runway connectors.** The claude.ai Runway connectors need authorizing in claude.ai connector settings and are unavailable until then; they were not needed.

Sources:
- [IEEE conference submission policies (AI disclosure)](https://conferences.ieeeauthorcenter.ieee.org/author-ethics/guidelines-and-policies/submission-policies/)
- [Di, Tao, Liang, Cappello, TPDS 30(2), 2019 (OSTI record)](https://www.osti.gov/pages/biblio/1510064-efficient-lossy-compression-scientific-data-based-pointwise-relative-error-bound)
- [GAIPS, SIGIR 2021 (title and authors only; content UNVERIFIED)](https://www.researchgate.net/publication/353191617_GAIPS_Accelerating_Maximum_Inner_Product_Search_with_GPU)

### Critical Files for Implementation
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/tiran_project/cuda_vector_similarity_benchmark_spec_final.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/jarvis/09_verified_environment.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/course_slides/course_knowledge_base.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/tasks/001_batched_query_impact_analysis.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/CLAUDE.md
