# Round 4, open motions: Feasibility and approach

> Research-team record, 2026-10-04. This is one member's position at one point in the debate, not a decision.
> The outcome is in `40_verdict.md`; what was approved is in `50_approved_plan.md`. Figures quoted here are
> derivations, estimates or a small pilot, never benchmark results.

# FEAS — Round 4

**Not done.** Memory was not updated and no plan file was written: this role has no write tool. Facts to record are under Notes.

## Facts checked this round

- **Laptop:** 24 GB RAM, 18-core M5 Pro, 227 GiB free. Python 3.14 lacks numpy, pyarrow and zstandard. `uv`, `cmake`, `zstd` and `clang++` are present. No dataset is cached.
- **Dataset (HF datasets-server):** 1,000,000 rows, embedding column `float64` × 1,536, 9.55 GB download, 12.87 GB decoded. The float64 item is now verified.
- **Course knowledge base, lines 376–381:** SZ is taught with an absolute ε only. Pointwise-relative SZ exists in the literature: Di et al., IEEE TPDS 30(2), DOI 10.1109/TPDS.2018.2859932 (search-confirmed).
- **`09_verified_environment.md`:** D2H pinned is 40.8 GB/s.
- **Memory file `midterm-paper-decisions-2026-10.md`:** records the author's statement "AI-assisted code is fine".

## M3

**(a) FP16 kernel: I accept the leading resolution.** It is one template instantiation and 0.25 author hours, and M4(1) may hand FP16 the certified role. It runs at the scan-regime N only, with no CPU FP16 arm.

**(b) Two-stage: compromise.** Run it as an executed, timed arm with host selection, on synthetic data, with W injected from the offline study (rK for r = 2, 4, 8; W_prob; W_cert).
- **Retraction.** I withdraw "host selection would dominate". I could not time it here; this is a derivation from the smoke constants.
  - D2H of 4 MB of scores is about 0.10 ms.
  - One host pass over 10^6 scores is about 0.1 ms vectorised, 0.5 ms scalar.
  - The FP32 arm pays the D2H and one pass too.
  - The predicted two-stage gain at N = 10^6 is about 1.5–2.7× (model line), so COURSE's ≥ 1.5× is a fair registered prediction.
  - C0 measures the pass.
- **What each side gives up.** LIT and COURSE give up device-side selection and real data on the device; one real-slice confirmation run becomes a 0.75 h stretch. IEEE and FEAS give up "composed only" and pay 0.75 author hours for about 50 lines.

**Single-member items.**
- **K = 100:** offline only, free.
- **Thread sweep:** reduced to {1, 4, 16}, zero author hours, first to cut.
- **`__dp4a`:** 1.0 h, because the query must be quantized and needs a second error analysis. Build it only if C0's int8/FP32 kernel ratio is below 3.4.
- **Four-GPU shard run:** first stretch, 2 h.

## M4

**(1) Primary format: compromise by a rule fixed now.** Both δ derivations check arithmetically (int8 δ ≈ 0.012–0.016, FP16 δ ≤ 4.9e-4). The dispute is only how many candidates sit within about 0.03 cosine of the rank-10 score.
- int8 keeps the certified role if median W_cert(int8) ≤ 1,000 at N = 10^6, K = 10.
- Otherwise FP16 takes it and int8 gets the probabilistic band.
- LIT gives up co-primary status in advance; the other three give up cutting the FP16 kernel.
- FP16 is presented through Di et al., not as lecture content.

**(2) Exceptions: I withdraw my clip-and-widen proposal and accept COURSE's side list.** Mine needs per-candidate bounds and a two-array selection. The side list is applied on the host after D2H (about 10 lines, 0.25 h). It is the lecture's exception path and keeps one uniform δ. The rate is reported, as IEEE wants. LIT's "rescore exception rows" is the fallback if under 0.1% of rows are affected.

**(3) ε: compromise, because the kernel need not know.** The coarse score is q·μ + Σ(q_d·Δ_d)·k_d, so the per-dimension centre and bin width fold into a host-prescaled query.
- ε is user-set and swept offline (COURSE), in two variants: global Δ, and Δ_d proportional to σ_d.
- The range-fitted code is the sweep's zero-exception endpoint (IEEE).
- With the side list, bytes are N·D + 12·E(ε), so ε is a real knob at fixed rate.

## Answers in my area

- **Full 1M offline study:** yes. The 6.1 GB of FP32 fits in 24 GB if shards are cast on read and the FP64 oracle is chunked. It needs a `uv` environment, which the author must approve.
- **If the offline study exceeds 3 hours:** cut the SZ3 and SZx builds (cite Xiao), then the predictor variants, then fall back to 100k with one 1M check. On the GPU side the 6×256 sweep shrinks to one N.
- **Host selection against Thrust:** 0.75 h against 1.5 h. Thrust is also a black box in the talk, so it waits for the final.
- **Split cores:** C0 tries the `numactl` binding from the environment note. If it fails, H3 is reported as unresolved at the logged placement.
- **"int8 retains about 99%":** withdrawn. Qdrant's figures are for 384-d and 960-d HNSW sets, not this dataset.
- **AI-written code:** the author's recorded statement settles my M9 dissent. The fallback question is moot unless the instructor says otherwise.

## Final vote

| Motion | Vote | Confidence |
|---|---|---|
| M3 | Agreed core, plus the FP16 template kernel at scan N, plus the executed two-stage arm with host selection and injected W. `__dp4a` is conditional on C0. Stretch order: four-GPU run, then the real-slice run. | High |
| M4 | int8 SZ quantizer with user-set swept ε, prescaled query and host side list. The certified role is decided on 10-08 by the W_cert ≤ 1,000 rule. | High |

**M10 in author hours.**

| Item | Hours |
|---|---:|
| Approvals | 1.5 |
| Multi-GPU question on 10-06 | 0.25 |
| Code walkthrough | 6.25 |
| Offline study | 1.5 |
| C0 and C1 (sweep run twice, randomized) plus one retry | 1.5 |
| Results review | 1.0 |
| Prose revision | 6.0 |
| Contingency | 2.0 |
| **Total** | **20.0** |

## Notes for the calling agent

- **Memory facts to add:**
  - the dataset's embedding column is float64;
  - the laptop is 24 GB with no numpy;
  - "certified window" is VA-file and FEXIPRO prior art;
  - D2H pinned is 40.8 GB/s.
- **Round 4 votes are positions, not decisions.**
- **Runway connectors:** the claude.ai Runway connectors need authorizing in claude.ai connector settings and are unavailable until then. They were not needed.

### Critical Files for Implementation
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/tiran_project/cuda_vector_similarity_benchmark_spec_final.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/jarvis/09_verified_environment.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/course_slides/course_knowledge_base.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/CLAUDE.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/smoke/hello_gpu.cu

Sources:
- [HF datasets-server info, Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M](https://datasets-server.huggingface.co/info?dataset=Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M)
- [Di, Tao, Liang, Cappello, IEEE TPDS 30(2), 2019](https://doi.org/10.1109/TPDS.2018.2859932)
- [Qdrant, scalar quantization article](https://qdrant.tech/articles/scalar-quantization/)
