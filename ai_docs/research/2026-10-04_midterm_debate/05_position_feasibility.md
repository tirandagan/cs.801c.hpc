# Position paper: Feasibility and approach

> Research-team record, 2026-10-04. This is one member's position at one point in the debate, not a decision.
> The outcome is in `40_verdict.md`; what was approved is in `50_approved_plan.md`. Figures quoted here are
> derivations, estimates or a small pilot, never benchmark results.

# Feasibility and approach assessment (Fable 5.1, feasibility role)

Provenance: "measured" means the H100 SXM smoke jobs 1187652 / 1187770 (`/Users/tirandagan/dev/stevens/cs.801c.hpc/smoke/logs/`, summarised in `/Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/jarvis/09_verified_environment.md`). "Estimate" means my back-of-envelope figure, not a result. No benchmark number below is a paper result.

## A. CURRENT STATE

**Exists:**
- Spec v1: `/Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/tiran_project/cuda_vector_similarity_benchmark_spec_final.md`.
- Task 001: `/Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/tasks/001_batched_query_impact_analysis.md`, status still "Awaiting approval".
- Expansion plan: `/Users/tirandagan/.claude/plans/i-want-you-to-greedy-grove.md`.
- JARVIS knowledge base and `smoke/`.
- Empty: `ai_docs/prep/`, `ai_docs/experiments/`. There is no spec v2, charter, `src/`, `analysis/`, `results/` or `report/`.

**The smoke test proves:**
- The rsync → login-node `nvcc 12.8 -arch=sm_90` → `sbatch` on `gpu-h100sxm` → pull-logs loop works.
- cudaEvent timing, CSV row per repetition, and `compute-sanitizer` all work.
- It also yields calibration constants (measured):

| Constant | Value |
|---|---|
| HBM bandwidth | 2,754 GB/s (82% of 3,352 theoretical) |
| H2D pinned / pageable | 55.2 / 12.1–12.7 GB/s |
| D2H pinned / pageable | 40.8 / 14.2–15.0 GB/s |
| Empty-kernel GPU span | 4.6 µs |
| Launch-to-sync on host | 11.4 µs |
| Event-pair floor | 2.8 µs |
| Context creation | 123 ms |
| L2 cache, SMs, free memory | 50 MiB, 132, 78.7 GiB |

- Pinned and device numbers reproduced within 1% across the two jobs; pageable moved 5% with host load.
- Queue wait was about 1 h both times. The fairshare factor fell from 0.985 to 0.283 after about 12 GPU-seconds.

**Not proven:**
- 61 GB pinned allocation (only 4 GiB tested).
- `numactl` on GPU nodes. Both jobs got cores `1-2,32-33` while the GPU is on NUMA node 0, cores 0–15.
- cuBLAS linking, OpenMP host builds, any CUDA-aware MPI module.
- Python tooling on the cluster beyond system 3.9.18.
- Whether Postgres or apptainer services may run in a job.

**Must be built before any result exists:**
- Makefile and `main` with CLI.
- Seeded generator plus a real-data loader.
- Timing harness (events, warmup, repetitions) and CSV writer with provenance.
- CPU reference and validator.
- Every kernel.
- Reduced-precision encoders with their own tolerance gates.
- Sweep sbatch script with NUMA handling.
- Analysis and plot scripts, and the fidelity (recall) script.
- Spec v2, and the paper skeleton.

## B. SOUNDNESS OF THE APPROACH

**(1) What the v1 sweep measures.** Bytes are N × 6,144; times are bytes divided by measured rates.

| N | Candidate bytes | Kernel at HBM bound | H2D pinned | H2D pageable |
|---:|---:|---:|---:|---:|
| 100 | 0.61 MB | 0.22 µs | 11 µs | 48 µs |
| 1,000 | 6.1 MB | 2.2 µs | 0.11 ms | 0.48 ms |
| 10,000 | 61 MB | 22 µs | 1.1 ms | 4.8 ms |
| 100,000 | 614 MB | 223 µs | 11.1 ms | 48 ms |

- Two launches cost at least 9 µs of GPU span, and the event floor is 2.8 µs. At N = 100 and 1,000 the bandwidth-bound work is below both, so those points measure the launch constant.
- N = 10,000 (58.6 MiB) straddles the 50 MiB L2, so warm repetitions partly measure cache. The smoke job showed this: 48 MiB ran at "1,994 GB/s".
- Only N = 100,000 is a clean HBM measurement. v1 therefore has one informative kernel point out of four.
- End-to-end at N = 100,000 with pinned memory is about 98% transfer (11.1 of 11.3 ms).
- End-to-end speedup against a scalar CPU is a constant: about 1.75 µs per candidate (CPU estimate) over 0.111 µs (PCIe), roughly 16× at every N.
- The crossover is N* ≈ T_fixed / (t_cpu − t_gpu). With T_fixed of 40–100 µs and a scalar CPU, N* is 25–60, below v1's first sweep point.
- Research question (b) as written is the ratio of two constants. It becomes science only as a model-validation test: predict N* from independent calibration, then confirm it.

**(2) GPU-serial `<<<1,1>>>`.** It is not a valid control for "hardware alone".
- It measures one in-order scalar lane with no SIMD and no memory-level parallelism against a 4.1 GHz out-of-order core. The plan's own estimate is about 75 µs per candidate (unverified).
- A reviewer will call it a strawman and discount the 10⁴–10⁵× serial-to-parallel ratio.
- A defensible form is a concurrency ladder using the same grid-stride kernel: 1 thread → 1 warp → 1 block → 1 SM's worth → full grid. That gives speedup against active threads and where it saturates at the bandwidth bound.
- It also turns the course's "a GPU needs thousands of threads" into a measured curve. Cap it at N ≤ 10⁴.

**(3) CPU baseline fairness.** This is the weakest point of the proposal.
- The build flags are `-O3 -std=c++17` with no `-march` (smoke `Makefile`; `CLAUDE.md` line 135), so host code is x86-64 baseline SSE2.
- Without `-ffast-math` or `omp simd reduction`, GCC cannot vectorise an FP sum. The "CPU serial" arm is a latency-bound scalar chain, about 1–2 µs per candidate (estimate).
- The node has 2× Xeon 8462Y+ with AVX-512 and 8 DDR5-4800 channels per socket.
- AVX-512 with multiple accumulators: about 30–50× faster in cache, about 3–4× when DRAM-bound (estimates).
- OpenMP over 16 NUMA-local cores adds roughly another 8–15× at large N (estimate).
- The baseline choice therefore moves every reported speedup by 1.5–2 orders of magnitude.
- A NUMA-local OpenMP + AVX-512 CPU plausibly reads DRAM faster than PCIe Gen5 x16 can deliver (63 GB/s ceiling, 55 measured). Against a fair CPU at Q = 1, the streamed end-to-end crossover may not exist at any N.
- That is a better hypothesis than v1's, and it must be tested rather than hidden.

**(4) The 6×256 design as the main arm.** Indefensible as the headline GPU result.
- It uses one multiply-add per thread, eight tree levels, nine barriers, 6N blocks and a second launch. The plan itself predicts 25–50% of peak bandwidth.
- It is defensible only as rung 0 of an ablation ladder, where each rung is a course technique.
- The primary metric should be fraction of the measured bandwidth bound achieved, not speedup over a scalar CPU.
- The headline arm must be a competent kernel, calibrated against cuBLAS.

**(5) Coherence.** The expansion is three papers, not one.
- It is a kernel and roofline characterisation, an exact-versus-HNSW retrieval-quality study, and a precision-fidelity study.
- It carries 20 hypotheses (H1, H2, H-A to H-I plus H-C′, HQ1 to HQ8) and about 525 matrix cells before caps.
- It does not make data reduction a core arm. FP16 is experiment E4 and HQ5. The midterm rubric requires data reduction.
- pgvector is not required by the course, costs 14–17 h by the plan's own estimate, and rests on an unverified permission. The plan's assumptions of a root VM, dollar costs and an A100 cross-run are stale.
- The hand-tiled arm 4 is predicted by the plan to reach 10–20% of peak against cuBLAS at 70–90%. The roofline knee would be a measurement of a vendor library.

**(6) Limits.**
- FP32 corpus: 0.61 / 6.14 / 61.4 GB at N = 10⁵ / 10⁶ / 10⁷. The largest is 57.2 GiB against 78.7 GiB free, so it fits.
- Arm-3 partials at 10⁷ are 480 MB. A Q = 512 score matrix at 10⁷ (20.5 GB) does not fit beside the corpus.
- Host RAM is 503 GB, but the default is 4 GB per core, so `--mem` must be explicit.
- H2D at 10⁷ takes about 1.1 s pinned or 4.8 s pageable.
- CPU scalar at 10⁷ takes about 10–20 s per repetition (estimate).
- A whole Q = 1 sweep is well under 1 h. The 24 h / 72 h caps are irrelevant; queue latency and human round trips are the binding constraint.

## C. RECOMMENDED CHANGES (prioritised)

1. **Make data reduction the thesis variable, not a bolt-on.**
   - Reason: the workload is bandwidth-bound, at about 0.5–1 flop/byte against a ridge the plan puts at 24–48. Bytes moved are the currency on both links, PCIe and HBM.
   - Code: a `--precision {fp32, fp16, int8}` host encoder outside the timed region, with encode time and ratio reported separately.
   - Code: one kernel templated on element type, decoding in registers and accumulating in FP32. Never materialise a decompressed copy on the device.
   - Matrix: precision × N × {kernel-only, streamed} on the best own kernel only.
   - Fidelity: score error and recall@K against FP32 exact on real embeddings, computed offline in numpy, so it needs no sbatch round trip. One validated GPU run cross-checks it.
   - Negative result: an offline lossless ratio (zstd / byte-shuffle) and the entropy of the int8 codes.
   - Cost: about 9 h. It satisfies the rubric.
2. **Fix the CPU baseline.** Add `cpu_simd_omp` (`omp simd reduction` plus `parallel for schedule(static)` over candidates, `-march=native`, threads ∈ {1, 16 NUMA-local}).
   - Keep the scalar arm as the correctness oracle only. Every speedup names its denominator.
   - Cost: about 3 h. It pre-pays the final's OpenMP requirement.
3. **Add a competent kernel (`gpu_warp`).** One warp per candidate, 32 threads × 48 strided dimensions, register accumulation, `__shfl_down_sync` reduction, single launch. About 3 h.
   - Demote the 6×256 design to an ablation baseline.
4. **Midterm at Q = 1.** Defer the Q sweep, tiled arm 4, device top-K and the full roofline to Tier B or the final. Saves about 25–35 h.
5. **Cut pgvector, filters, PRF, MMR and nDCG/BEIR queries from the midterm.** I would drop pgvector entirely.
   - If an external baseline is wanted later, FAISS-GPU Flat needs no root.
   - Use held-out corpus rows as queries (the plan's QS-B), so there is no OpenAI API dependency.
   - Saves about 45 h.
6. **Extend N to 10²–10⁷ on synthetic data.** It is cheap, and only N ≥ 10⁵ is bandwidth-informative.
   - Frame 10²–10⁴ as re-ranking and 10⁵–10⁷ as exact flat search.
   - Do not call 10⁷ a "candidate set".
7. **Replace "crossover discovery" with model validation.** T = T₀ + bytes/B_link + bytes/(η·B_mem).
   - Add a `--calibrate` mode that re-measures T₀, B_link and B_mem in the benchmark binary. Smoke numbers are plumbing checks by repo rule.
   - Write predictions down before the sweep.
8. **Measurement fixes.**
   - Batch M back-to-back launches inside one event pair at small N. The documented event resolution is about 0.5 µs; the measured pair floor is 2.8 µs.
   - Use adaptive repetitions (at least 30 where a repetition costs microseconds).
   - Report median with IQR or a bootstrap CI.
   - Run at least two independent jobs.
   - Log `Cpus_allowed_list` and bind CPU arms to the GPU's NUMA node.
9. **Add cuBLAS SGEMV as a ceiling.** About 3 h; Tier A if time allows, otherwise first in Tier B.
10. **Housekeeping.**
    - `CLAUDE.md` says the design is "fixed by spec, not open for redesign", so spec v2 must precede code.
    - Task 001 cites the A100 (unavailable) and a stale spec path.
    - The spec names 3-small but the dataset is 3-large at 1,536 dimensions.

## D. TIERED PLAN

**Tier A: minimum viable paper, about 2 weeks, 45–55 h.**
- Arms: `cpu_serial` (oracle), `cpu_simd_omp`, `gpu_serial` (N ≤ 10⁴), `gpu_parallel` (spec 6×256), `gpu_warp`, and `gpu_warp` in fp16 and int8.
- Sweep: Q = 1; N ∈ {10², …, 10⁷}; scopes kernel-only and streamed-pinned, with pageable at one N.
- Data: synthetic for timing; a 100k real DBpedia slice for fidelity.
- Campaigns (3, budget 5):
  - C0: 5-minute validate and pilot job, with calibration and a noise estimate.
  - C1: full sweep in one self-contained job of 30 minutes or less.
  - C2: identical rerun on another day or node.
- Hours:

| Work item | Hours |
|---|---:|
| Harness, CLI, CSV, validation | 9 |
| CPU arms | 3 |
| GPU serial and spec arm | 6 |
| `gpu_warp` | 3 |
| Reduction encoders, kernels, gates | 6 |
| Data loader and fidelity script | 4 |
| Analysis and plots | 5 |
| Jobs and debugging | 4 |
| Paper | 10–12 |

- Critical path: harness and oracle → spec arm validated → C0 → `gpu_warp` and precision variants → C1 → analysis → paper.
- Paper sections (introduction, background, related work, model, methods) are drafted from day 1, with predicted curves standing in as labelled placeholders.
- If starved, cut in this order: N = 10⁷, pageable, `gpu_serial`.

**Tier B: about 4 weeks, a further 35–45 h, 2–3 more campaigns.**
- cuBLAS SGEMV/SGEMM ceiling.
- Concurrency ladder.
- Ablation rungs: shared-memory tree versus warp-shuffle tail, and single-kernel versus two-kernel.
- Two-stage reduced scan with FP32 rescore of the top K′, giving recall against K′. This recreates the paper's motivating pipeline.
- SZ-style ε sweep, giving a rate–distortion curve.
- 1M real corpus.
- Q ∈ {1, 8, 32, 128, 512} for `gpu_warp` and cuBLAS only.
- Device-resident scope.

**Tier C: final.**
- GPU-aware MPI, with candidates sharded across ranks (4 H100 per SXM node).
- OpenMP scaling study.
- Hand-tiled arm, device top-K.
- PQ, binary codes or Matryoshka truncation.
- External FAISS or pgvector baseline, if at all.

## E. RISKS

1. **Round-trip latency.** Queue waits run from 1 h to an estimated 10 h, and fairshare decays with use.
   - Mitigation: one self-contained job per campaign; never submit a sweep that has not passed a 5-minute validate job; flush the CSV per repetition; submit C0 by the end of week 1.
2. **Unknown midterm date, with the report due 3 days before the talk.**
   - Mitigation: get the date now; freeze code 7 days before; Tier A must stand alone.
3. **Weak-baseline rejection** (SSE2 scalar CPU, strawman GPU-serial).
   - Mitigation: `cpu_simd_omp`, the cuBLAS ceiling, fraction-of-bound as the primary metric, and named denominators.
4. **Small-N results below the measurement floor, plus L2 residency and NUMA misbinding.**
   - Mitigation: launch batching and at least 30 repetitions.
   - Claim bandwidth behaviour only for N ≥ 10⁵; label N ≤ 10⁴ as launch-bound.
   - Record core placement. Fall back to in-process affinity if `numactl` is absent.
5. **Data reduction arriving late or invalidly.** Lossy arms cannot pass the 1e-5 gate.
   - Mitigation: put `precision` in the CLI and CSV schema from day 1; give lossy arms their own analytic score-error bound and recall gate; compute fidelity offline.
   - Related: 61 GB pinned memory is unverified. Fall back to capping streamed runs at 10⁶.

## F. POSITION ON MOTIONS

- **M1 Thesis.** Exact embedding scoring is bandwidth-bound, so time is set by bytes moved over two links plus a launch constant. Hypotheses:
  - (a) An independently calibrated three-term model predicts T(N) and the crossover within a stated tolerance.
  - (b) Data-reduction speedup approaches the compression ratio (2× and 4×) for N ≥ 10⁵ and vanishes for N ≤ 10³.
  - (c) Against a fair OpenMP + AVX-512 CPU, streamed FP32 GPU scoring does not win at Q = 1.
- **M2 Novelty.** Drop "GPU beats CPU", "parallelism not hardware" and the crossover as a discovery. The only candidates are the calibrated bytes-moved model and reduction on the re-rank stage for 1,536-dimension embeddings on PCIe Gen5 / H100. Realistic tier is workshop or student track. Prior-work citations are the literature role's to confirm.
- **M3 Scope.** Tier A as above: Q = 1, N from 10² to 10⁷, two scopes. Q sweep, tiled arm and top-K go to the final.
- **M4 Data reduction.** FP16 and int8 scalar quantisation, decoded in registers, measured in storage, transfer and HBM traffic. Metrics are ratio, time per scope, score error and recall@K. Lossless is an offline negative result. Binary-plus-rescore and the ε sweep are Tier B.
- **M5 Baselines.** Scalar CPU as oracle, `cpu_simd_omp` as the speedup denominator, cuBLAS as ceiling, GPU-serial as the first ladder rung. pgvector is out.
- **M6 Workload.** Synthetic for timing, with one real-versus-synthetic timing check at 10⁵. Real DBpedia slice with corpus-row queries for fidelity. Ask the literature role for defensible re-rank sizes.
- **M7 Measurement.** Launch batching, adaptive repetitions, median with IQR/CI, at least two jobs, in-binary calibration, the analytic model. Threats: shared node, NUMA, L2, one GPU model, pinned-only.
- **M8 Coverage.**
  - W2: grid/block/shared memory/`__syncthreads` in the spec arm, and the PCI flow in the streamed scope.
  - W3: coalescing, warps, shuffle, residency in `gpu_warp` and the ablation.
  - W4: `parallel for`, static schedule, reduction in the CPU baseline.
  - W5: quantisation, error bound, ratio, entropy, lossless versus lossy.
  - W1: framing, with MPI in the final.
  - `__constant__`, texture and divergence are discussion only.
- **M9 Paper form.** IEEEtran conference, about 6 pages. Results are explicit placeholders plus model-predicted curves labelled as predictions. Defer to the paper-form role.
- **M10 Feasibility.** Tier A is achievable in 2 weeks only if the Q sweep, tiled arm, pgvector and top-K are cut now and C0 is submitted within a week.

**Sources**
- cudaEvent resolution of about 0.5 µs: https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html
- PCIe 5.0 x16 at about 63 GB/s: https://pciesimulator.com/pcie-5-0-speed/
- Xeon 8462Y+ (32 cores, 8-channel DDR5-4800, AVX-512): https://www.cpu-monkey.com/en/cpu-intel_xeon_platinum_8462y_plus

These three were confirmed from search summaries; I did not fetch the pages. All CPU per-candidate times, the OpenMP bandwidth figure and the plan's 75 µs GPU-serial figure are UNVERIFIED estimates.

Note for the user: the claude.ai Runway connectors (Runway and runway.team) need authorisation in the claude.ai connector settings and are unavailable until then. They were not needed for this task.
