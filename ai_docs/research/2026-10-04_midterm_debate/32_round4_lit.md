# Round 4, open motions: Literature (both scouts, one voice)

> Research-team record, 2026-10-04. This is one member's position at one point in the debate, not a decision.
> The outcome is in `40_verdict.md`; what was approved is in `50_approved_plan.md`. Figures quoted here are
> derivations, estimates or a small pilot, never benchmark results.

# LIT — Round 4

**Not done:** memory was not updated, because this role is read-only and has no write tool; the facts to record are under Notes. No plan file was written.

## New evidence this round

**Pilot on the real data.** I fetched 4,000 rows (40 random 100-row chunks) from the Hugging Face rows API and scored 150 held-out queries against the other 3,850 in memory, with FP64 accumulation. It is a pilot, not the offline study: window widths at N = 3,850 do not transfer to 10^6, and the per-dimension fit is in-sample.

| Quantity | Measured |
|---|---|
| Column type; row norm | float64; unit to 1e-7 |
| Component sd; max; excess kurtosis | 0.02552 (= 1/√D); 7.13 sd; 0.35 |
| ‖q‖₁ | mean 30.84 (30.03–31.57) |
| int8 δ, global range-fit (ε = 7.1e-4) | 0.022 |
| int8 δ, per-dimension centre and range | 0.011 |
| int8 score error RMS against ε/√3 | 4.119e-4 against 4.117e-4 |
| int8 worst error; δ/RMS | 9.7% of δ; 53 |
| Exceptions at global ε = 5e-4 | 3.9e-5 per element; 6.0% of vectors |
| Exceptions at global ε = 4e-4 | 3.6e-4 per element; 44% of vectors |
| Exact scores within b of the 10th best | 19 at 0.025; 36.5 at 0.05; 134.5 at 0.1 (fits 10·e^{26b}) |
| W_cert, K = 10 (median / max) | int8 31 / 67; FP16 10 / 13 |
| W_cert, K = 100 (median) | int8 300; FP16 102 |
| Certificate violations | 0 |
| Recall@10 without rescoring | FP16 1.000; int8 0.994; 4-bit 0.945; 1-bit 0.778 |
| Recall@10 at r = 2 | 1.000; 1.000; 1.000; 0.958 (1-bit reaches 1.000 at r = 8) |
| Lag-1 autocorrelation | 0.002 along dimensions; 0.001 along rows |
| Var(μ_d) / mean σ_d² | 0.093 |

**Literature.**
- **Xiang et al. (PDF text read):** four recommender datasets at d = 50, with norm-ordered threshold pruning. It uses neither quantized bounds nor text embeddings.
- **GAIPS:** graph-based approximate search (search summary only).
- **Extended RaBitQ (SIGMOD'25, read through a summariser):** it includes OpenAI-1536 and OpenAI-3072, runs on CPU, and has a probabilistic bound. It reports "4-bit, 5-bit and 7-bit quantization suffices to produce over 90%, 95% and 99% recall … without re-ranking."
- **SZ pointwise-relative mode:** Di et al., TPDS 30(2):331–345.
- **ZCCL:** confirmed as arXiv:2502.18554; a journal venue is not confirmed.

## M4

1. **Primary format: (a) accept int8 primary; I withdraw my dissent.** The pilot's W_cert is about 3K with zero violations. My 54× looseness figure holds (53 measured) but does not matter: width follows the score-tail slope, W/K ≈ e^{2δλ} with λ ≈ 26. I also withdraw my Round 3 hypotheses "W_cert at least 10× W_prob" and "the certified optimum is FP16". The remaining unknown is λ at N = 10^6.
2. **Exceptions: (b) compromise on COURSE's side list.** My "send exception candidates to rescoring" is dead: it would rescore 6–44% of the corpus. The side list keeps one uniform δ. IEEE's reported rate comes free. FEAS gives up the per-candidate bound, which would make the band test non-uniform.
3. **ε: (b) compromise.** Use per-dimension centre and scale (IEEE), with a user-set clip multiple c swept offline (COURSE). Range-fit is the zero-exception endpoint of that sweep. COURSE gives up a single global ε; IEEE gives up range-fit as the only mode.

COURSE's Gaussian exception estimate (6e-7) is about 65× too low on this sample. FP16 stays an offline rung, labelled pointwise-relative from the SZ literature, not from the lecture.

## M3

- **(a) FP16 timed kernel: accept the cut.** It is timed only if the templated kernel makes it free. W_cert(FP16) is about K, so there is no window to time, and int8 holds the certified role.
- **(b) Two-stage: (b) compromise.** Composed timing, FEAS's gather-rescore mode, and host selection logged as its own timed phase (D2H of N scores plus one threshold pass). I give up the executed arm with r and W sweeps; IEEE and FEAS add one CSV phase.
  - A one-stage FP32 top-K pays the same selection, so COURSE's ≥1.5× must compare scan + select against scan + select + rescore.
  - Rescoring 30–70 vectors is launch-bound.
  - No selection measurement exists; my estimate is 0.3–1 ms on the host.
- **Additions.** K = 100 is offline only. I accept the thread sweep. `__dp4a` stays below the line. The four-GPU run is the first stretch item.

## Unanswered questions

- **Published prior work.** I found no deterministic-bound GPU filter-and-refine on embeddings at D ≥ 768, no certified window width, and no score-gap distribution. Recall against bits on 1,536-d OpenAI embeddings is published (Extended RaBitQ), so that half is replication.
- **Week 5 relative bounds.** The knowledge base has the absolute bound only (line 376).
- **Full 1M on the laptop.** It fits: M5 Pro, 24 GB RAM, 227 GB free. The system python3 has no numpy or pyarrow, so environment setup needs the author's approval.
- **Still unverified.** SZ3 and SZx builds; cuBLAS SGEMV against the bandwidth bound.

## Final votes

| Motion | Vote | Confidence |
|---|---|---|
| M3 | Leading resolution: composed two-stage with a timed selection phase and gather-rescore; FP16 timed only if free; K = 100 offline; four-GPU first stretch. | High |
| M4 | int8 primary; per-dimension centre and scale; user-set c swept with range-fit as endpoint; side list; FP16 offline rung; recall 1.000 required when certified. | High |

## Notes for the calling agent

- **Memory facts to record:**
  - the pilot table above, labelled as a 4,000-row pilot;
  - the dataset column is float64;
  - Extended RaBitQ covers recall against bits on OpenAI-1536;
  - Xiang et al. is d = 50 norm pruning;
  - LIT withdrew the FP16-certified dissent.
- **Runway connectors.** The claude.ai Runway connectors need authorising in claude.ai connector settings and are unavailable until then; they were not needed.

### Critical Files for Implementation
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/tiran_project/cuda_vector_similarity_benchmark_spec_final.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/course_slides/course_knowledge_base.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/tasks/001_batched_query_impact_analysis.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/jarvis/09_verified_environment.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/CLAUDE.md

Sources:
- [Dataset schema, Hugging Face datasets-server](https://datasets-server.huggingface.co/info?dataset=Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M)
- [Xiang, Tang and Yang, SIGIR 2019 (PDF)](https://acm.sustech.edu.cn/btang/pub/SIGIR19_GPUIR.pdf)
- [GAIPS, SIGIR 2021 (search summary)](https://www.researchgate.net/publication/353191617_GAIPS_Accelerating_Maximum_Inner_Product_Search_with_GPU)
- [Extended RaBitQ, arXiv:2409.09913](https://arxiv.org/html/2409.09913) ([SIGMOD 2025](https://dl.acm.org/doi/10.1145/3725413))
- [Di et al., TPDS 2019, pointwise relative error bound](https://doi.org/10.1109/TPDS.2018.2859932)
- [ZCCL, arXiv:2502.18554 (dblp)](https://dblp.org/rec/journals/corr/abs-2502-18554.html)
