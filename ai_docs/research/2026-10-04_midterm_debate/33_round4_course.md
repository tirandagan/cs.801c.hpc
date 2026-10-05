# Round 4, open motions: Course alignment and submission guidelines

> Research-team record, 2026-10-04. This is one member's position at one point in the debate, not a decision.
> The outcome is in `40_verdict.md`; what was approved is in `50_approved_plan.md`. Figures quoted here are
> derivations, estimates or a small pilot, never benchmark results.

**Not done:** memory was not updated and no plan file was written, because this role is read-only with no write tool. Facts worth recording are under Notes.

## M3

**(a) Timed FP16 kernel: I accept the leading resolution.** FEAS's price of 0.25 author hours convinced me. One condition: if the M4 switch rule below gives FP16 the certified role, its timing becomes core.

**(b) Two-stage arm: compromise.** My arithmetic, from the smoke constants (estimates, not measurements):
- **Saving:** int8 saves 4,608 B / 2,754 GB/s = 1.67 ns per candidate, so 1.67 ms at N = 10^6.
- **Common cost:** returning 4 MB of scores at the measured 40.8 GB/s costs 0.10 ms. The FP32 design pays this too, plus its own top-K pass.
- **Two-stage extra:** a band pass, a host gather, H2D of W × 6,144 B (0.11 ms at W = 1,000) and a second launch. I estimate 0.2–2.4 ms for W between 100 and 1,000.
- **Break-even:** N* is therefore about 1.2×10^5 to 1.4×10^6.

FEAS's worry is material, so I withdraw my registered ≥1.5× at 10^6.

The compromise is an executed pipeline with no new kernels:
- **Driver:** about 40 host lines chaining the int8 scan, D2H, a one-pass host selection and the existing FP32 kernel on W host-gathered rows.
- **Runs:** fixed-W mode on synthetic data, W ∈ {8K, W_99, W_cert} imported from the offline study, at IEEE's scan grid, inside C1.
- **Hypotheses:** executed time matches composed time within 20%, and N* lies in [10^5, 3×10^6].
- **Correctness:** one run on the real 100k slice must return the FP64 oracle's top 10.
- **Selection cost:** C0 times the host pass, which answers FEAS with a number.

What each side gives up:
- **COURSE:** the real 1M set on the device and the ≥1.5× prediction.
- **LIT:** five executed window policies on real data.
- **IEEE and FEAS:** composed-only, at about 1 author hour (my estimate), paid for by dropping `__dp4a`.

**Single-member additions.**
- **`__dp4a`:** below the line. It quantizes the query, contradicting the agreed "query stays FP32", and it is not a taught technique.
- **Thread sweep:** accept; it is Week 4 coverage at no author cost.
- **K = 100:** offline only.
- **Four-GPU shard run:** first stretch item, as in the leading resolution.

## M4

**(1) Primary format: I accept the leading resolution, with a committed switch rule.** If median W_cert(int8) ≤ 100·K at N = 10^6 (IEEE's H4), int8 is the certified format. Otherwise FP16 takes the certified role and int8 becomes the probabilistic arm.

FP16 also fits the lecture's absolute-bound vocabulary (my derivation). Its rounding error is at most 2^-15 ≈ 3.1×10^-5 when |x| < 0.125, a condition to check offline. That gives δ ≈ 9.5×10^-4, against about 0.016 for int8 at ε = 5×10^-4, so LIT's ratio stands. Both formats then sit on one W_cert(ε) curve. The tighter relative bound is cited to SZ's pointwise-relative mode (Liang et al., CLUSTER 2018).

**(2) Exceptions: compromise.** The knowledge base (lines 379–380) says an unpredictable sample "takes the exception path and is stored separately". Reporting the rate alone therefore omits a taught stage and voids the bound for those rows.
- The side list (row, dimension, residual) is built offline.
- It is applied by LIT's rule (exception rows join the rescore list) when those rows number at most W, and by score correction otherwise.
- FEAS's per-candidate float is dropped as untested.
- IEEE's rate is always reported.

**(3) ε: compromise.** At a fixed rate, timing does not depend on ε, so the sweep is offline and free.
- The range-fitted value is the sweep's zero-exception endpoint.
- ε is global, with a per-dimension centre as predictor.
- The GPU runs one ε, chosen by a committed rule: the minimum of W_cert, exception rows included.
- I give up a GPU ε sweep; IEEE gives up per-dimension range, which becomes one offline comparison row.

## Unanswered questions in my area

- **Week 5 relative bounds (LIT):** no. Section 7 of the knowledge base teaches only an absolute bound (ε = 0.02, Δ = 2ε). Present FP16 as in M4 (1).
- **Scale (IEEE):** the documents cannot answer this. Section 1 requires CUDA plus data reduction at the midterm and puts multi-node in the final. The instructor's "for instance, multiple GPUs" is an example. My judgement is that one GPU with N to 3×10^6, a capacity table and a concrete final design meets the midterm. Ask on 10-06.
- **Author-written-kernel fallback (FEAS):** I accept FEAS's fallback and withdraw my Round 2 one. Data reduction only shows on a bandwidth-bound kernel, and warp shuffle is taught (knowledge base lines 229–238).
- **Disclosure against the syllabus sentences:** the memory file records the author's statement "AI-assisted code is fine". That is his account, not the instructor's written word, so the three-line notice still stands.

## Final votes

| Motion | Vote | Confidence |
|---|---|---|
| **M3** | Agreed core; FP16 as free rider, core if the switch fires; executed fixed-W pipeline with host selection, reported beside the composed time; thread sweep in; `__dp4a` out; four-GPU run first stretch | Medium |
| **M4** | int8 primary with the switch rule; user-set global ε swept offline; per-dimension centre; side list by the cheapest valid rule; FP16 as an absolute-ε rung | High |

## Notes for the calling agent

- **Memory facts to add:**
  - KB §7 has no relative-bound mode.
  - Liang et al. (DOI 10.1109/CLUSTER.2018.00036) is the SZ pointwise-relative citation; I confirmed it by search only.
  - My ≥1.5× two-stage prediction is withdrawn in favour of a break-even N*.
- **Runway connectors:** they need authorizing in claude.ai connector settings and are unavailable until then; they were not needed.

### Critical Files for Implementation
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/course_slides/course_knowledge_base.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/jarvis/09_verified_environment.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/tiran_project/cuda_vector_similarity_benchmark_spec_final.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/CLAUDE.md

Sources:
- [Liang et al., IEEE CLUSTER 2018, DOI 10.1109/CLUSTER.2018.00036](https://doi.org/10.1109/CLUSTER.2018.00036)
- [Illinois Experts record of the same paper](https://experts.illinois.edu/en/publications/an-efficient-transformation-scheme-for-lossy-data-compression-wit/)
