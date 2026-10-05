# Task 001 – Batched-Query (Option A) Impact Analysis

**Complexity:** 🔴 COMPLEX (planning/analysis task – deliverable is documents, not code)
**Created:** 2026-09-15
**Status:** Superseded 2026-10-04, never implemented. **Do not implement.** Replaced by Tasks 003 to 007; the task map is section 0 of `006_create_midterm_paper_draft.md`
**Spec baseline:** `ai_docs/docs/cuda_vector_similarity_benchmark_spec_final.md` (commit `26ede37`)

> **Why this task is no longer correct.** It assumed the three-arm premise of spec v1 and extended it
> with a query-batch sweep and a tiled kernel. The 2026-10-04 research debate replaced that scope
> (`ai_docs/research/2026-10-04_midterm_debate/40_verdict.md`, motion M3): the midterm runs at
> Q = 1, the tiled arm and the Q sweep wait for the final, and the roofline figures below
> (19.5 TFLOPS, 1,555 GB/s, ridge at Q ≈ 25) were computed for an A100 while the platform is the
> H100. Section 4's document-impact list predates the course knowledge base and the syllabus.
>
> **Still useful:** §5 (analysis of proposal deck v2, including the ways it already contradicted
> the spec) and §6 (course vocabulary; written against Week 2 only, so warps, coalescing, residency
> and bank conflicts are missing from it).

---

## 1. Task Overview

### Task Title

**Title:** Assess the full impact of adopting batched queries (Option A) on the benchmark design, every repository document, and the proposal slide deck

### Goal Statement

**Goal:** The project currently scores **1 query vector** against N candidates. We have decided to adopt **Option A: batch the queries**, scoring **Q query vectors** against N candidates so the workload becomes GEMM-shaped and data reuse, arithmetic intensity, and shared-memory tiling become measurable rather than theoretical. This task produces a complete, evidence-based impact assessment: what changes in the benchmark design, which of the 30+ documents in this repository carry assumptions that break, what the new experiment matrix costs in user GPU time, and exactly how the proposal deck must be revised. **No code is written in this task.** Its output is the decision record that the spec revision, charter regeneration, and deck rebuild all depend on.

---

## 2. Why Option A, and What It Actually Changes

### The motivating defect in the current design

The current workload reads 6,144 bytes per candidate and performs roughly 6,144 floating-point operations on them (1,536 fused multiply-adds for the dot product, 1,536 for the candidate norm). That is about **1 flop per byte**. The A100's machine balance is 19.5 TFLOPS ÷ 1,555 GB/s ≈ **12.5 flops per byte**. The benchmark is therefore pinned more than an order of magnitude below the roofline ridge point and is purely **bandwidth-bound**. Every optimization the project might study (shared memory, tiling, occupancy) is invisible against a memory wall.

With Q queries and ideal reuse, arithmetic intensity becomes:

```
AI(Q, N) = 2·Q·N·D flops / (4·D·(Q+N) bytes) = Q·N / (2·(Q+N))   flops per byte
```

At N = 100,000 this gives:

| Q | AI (flops/byte) | Regime on A100 (ridge ≈ 12.5) |
|---:|---:|---|
| 1 | 0.50 | Deeply bandwidth-bound |
| 8 | 4.00 | Bandwidth-bound |
| **25** | **12.50** | **Ridge point – predicted transition** |
| 32 | 16.0 | Just compute-bound |
| 128 | 63.9 | Compute-bound |
| 512 | 255 | Strongly compute-bound |

**This yields a new, falsifiable, quantitative prediction the current project cannot make: the kernel transitions from memory-bound to compute-bound near Q ≈ 25.** That is the intellectual payoff of Option A and it should become a headline result.

### 🚨 The hard finding: Option A dissolves three defining elements of the current spec

This must be understood before approving. Done *properly*, Option A does not extend the current kernel; it replaces it.

| Current spec element | Fate under a properly tiled batched kernel |
|---|---|
| **§5–§6:** 6 blocks per candidate × 256 threads, one dimension per thread, `candidateID = blockIdx.x / 6` | **Dissolved.** A tiled kernel maps threads to output-matrix tiles, not to input dimensions. |
| **§8:** 8-level shared-memory tree reduction over 256 values | **Dissolved.** Each thread accumulates its dot product in a register across the K-loop; there is nothing to tree-reduce. |
| **§9–§10:** A second kernel, required because separate blocks cannot `__syncthreads()` | **Dissolved as stated.** With the full D = 1,536 reduction inside one block's loop, no cross-block reduction is needed. |

The naive way to "just add Q" is to launch **6NQ** blocks, one 6-block group per (query, candidate) pair. That preserves every spec element above, but it re-reads each candidate from global memory Q times, so it achieves **zero reuse and stays bandwidth-bound** — it does not deliver Option A's benefit at all.

### ✅ Recommended resolution: make the tension the experiment

Rather than choosing between them, **keep both and add a fourth arm.** The naive batched kernel becomes the control that demonstrates *why* tiling matters, exactly mirroring how GPU serial is the control that demonstrates why parallelism matters. The project's own philosophy — each arm isolates one factor — extends cleanly:

| Arm | Design | Isolates |
|---|---|---|
| 1. CPU serial | One core, sequential over Q × N × D | Reference point |
| 2. GPU serial | `<<<1,1>>>` | Effect of changing hardware alone |
| 3. GPU parallel, naive batched | 6NQ blocks × 256 threads, one dim per thread, two-kernel reduction (**current spec design, unchanged**) | Effect of parallel decomposition |
| 4. **GPU parallel, tiled (NEW)** | Shared-memory tiled over the Q × N output matrix, candidates reused across queries | **Effect of data reuse / arithmetic intensity** |

This preserves every pedagogical element of the current spec (they all live on in arm 3), preserves the existing hypothesis and both crossover definitions, and adds the roofline dimension on top. **Arm 3 versus arm 4 at fixed Q is the new headline comparison.**

It also preserves the spec's "two kernels required" teaching point, though for a different reason: arm 4 still needs a small **candidate-norm precompute kernel** (norms are query-independent and must be computed once, not Q times) feeding the tiled scoring kernel.

### Sketch of the arm-4 tiled kernel (design intent, not final)

```
Block computes a TILE_Q × TILE_N tile of the Q × N score matrix.
  TILE_Q = 32, TILE_N = 32, 256 threads as 16×16, each thread owns a 2×2 micro-tile.
  Loop k over D in chunks of TILE_D = 32:
      cooperatively load queries[TILE_Q][TILE_D] and candidates[TILE_N][TILE_D] to shared
      __syncthreads()
      accumulate 2×2 register dot products over the chunk
      __syncthreads()
  Divide accumulated dots by (queryNorm[q] × candidateNorm[c]) and write 2×2 scores.

Shared memory: 2 × 32 × 32 × 4 B = 8 KiB per block.
Occupancy check: 8 resident blocks/SM × 8 KiB = 64 KiB, under the A100's 164 KiB/SM cap,
so the 2,048-thread-per-SM limit still binds and full occupancy remains reachable.
```

---

## 3. Benchmark-Design Impact

### 3.1 Data and output shape

| Quantity | Now (Q = 1) | Under Option A |
|---|---|---|
| Query buffer | 6 KiB | Q × 6 KiB (3.1 MB at Q = 512) |
| Candidate buffer | up to 586 MiB | unchanged |
| Query norms | 1 scalar, precomputed once (§11) | Q scalars, precomputed once |
| Candidate norms | computed inline per candidate | **must be precomputed once and reused across all Q** (new requirement) |
| Score output | N floats (400 B at N = 100) | **Q × N floats (204.8 MB at Q = 512, N = 100k)** |

### 3.2 🚨 The transfer story inverts

This is the most consequential measurement change and it directly affects the spec §15.2 crossover analysis.

Today D2H is 400 bytes and utterly negligible; H2D dominates. Under Option A, **H2D grows as (Q + N) × D while D2H grows as Q × N**, so D2H grows far faster:

| Q | H2D (N = 100k) | D2H (N = 100k) | D2H as % of H2D |
|---:|---:|---:|---:|
| 1 | 614.4 MB | 0.0004 MB | 0.00007% |
| 128 | 615.2 MB | 51.2 MB | 8.3% |
| 512 | 617.5 MB | 204.8 MB | 33.2% |

**Consequence:** the end-to-end crossover (§15.2) becomes a function of *both* N and Q, and the "PCIe penalty" narrative must be re-derived. Previously derived crossover reasoning does not carry over.

**Open design decision (needs your call):** return the full Q × N matrix, or select top-K on the device and return only Q × K?
- *Full matrix* — simpler, honest, and the D2H growth is itself a finding. **Recommended for v1.**
- *Device-side top-K* — realistic for production, but top-K selection is an entirely separate parallel algorithm (bitonic sort or radix select) and is a project in its own right. **Recommend deferring to `ai_docs/experiments/` as a follow-on.**

### 3.3 Memory footprint and hard limits

- **Arm 4 (tiled):** candidates 586 MiB + scores 205 MB + queries 3 MB ≈ 800 MB at Q = 512, N = 100k. Comfortable on a 40 GB A100.
- **Arm 3 (naive batched) has a scaling problem arm 4 does not.** Its partial-dot buffer is 6NQ floats = **1.23 GB** at Q = 512, N = 100k (the partial-*norm* buffer stays 6N, since norms are query-independent). At Q = 4,096 this reaches 19.7 GB and becomes impractical.
- **Hard CUDA limit:** arm 3 needs 6NQ blocks. `gridDim.x` max is 2,147,483,647, so at N = 100,000 arm 3 **cannot launch beyond Q ≈ 3,500**. This is a documented ceiling, not a bug.

### 3.4 🚨 Experiment-matrix explosion and required caps

Adding a Q sweep multiplies the run matrix. With Q ∈ {1, 8, 32, 128, 512} (chosen to bracket the predicted Q ≈ 25 ridge point):

**4 arms × 4 N values × 5 Q values = 80 configurations**, times ~12 runs each (2 warmup + 10 timed).

Two arms become prohibitively slow and **must be capped**:

- **GPU serial (arm 2):** at Q = 1, N = 100k it already processes 153.6M element pairs on a single thread (order of seconds). Cost scales linearly in Q, so Q = 512 would take **tens of minutes per repetition**. *Recommendation: cap arm 2 at Q = 1, or at Q ≤ 8, and document the cap in the results per spec §15.1.*
- **CPU serial (arm 1):** at Q = 512, N = 100k the reference does 157 GFLOP, roughly **30 s per repetition** on one core, so ~6 minutes for one configuration. *Recommendation: reduce repetitions at the largest (Q, N) corners, or cap, and document.*

**This is the single largest practical cost of Option A and it lands on 👤 user GPU time.** A cap policy must be decided before the first sweep, not discovered during it.

### 3.5 Occupancy numbers must be recomputed

The charter's Step 3 predictions rest on "864 resident blocks = 144 candidates per wave," derived for 256-thread blocks using 2 KiB of shared memory. That figure holds for **arm 3 only**. Arm 4 uses 8 KiB per block and a different thread-to-output mapping, so its wave arithmetic must be derived separately. Both belong in the revised charter.

### 3.6 What does *not* change

Worth stating plainly, because it bounds the work:
- Dimensionality stays 1,536 FP32.
- The N sweep {100, 1,000, 10,000, 100,000} stays.
- Both crossover definitions (§15.2) stay, now parameterized by Q.
- The correctness gate (1e-5, compared against CPU serial) stays; only the comparison count grows to Q × N.
- Hypothesis 1 (decomposition, not hardware) and Hypothesis 2 (overhead crossover) both stay intact. Option A **adds** Hypothesis 3 (reuse/arithmetic intensity); it does not invalidate the first two.
- Scope exclusions stay: still single-GPU, still no index, still no vector database.

---

## 4. Repository Document Impact

### 4.1 Evidence

Grep across all `*.md` for the assumptions Option A touches:

| Assumption pattern | Files containing it |
|---|---:|
| `1,536` / `1536` (and stale `1036`) | 25 |
| `6N` / `6 blocks` / `BLOCKS_PER_CANDIDATE` | 22 |
| `one dimension per thread` | 15 |
| `kernel1_ms` / `kernel2_ms` / `impl,candidates` CSV schema | 15 |
| `query norm` / `queryNorm` | 13 |
| `second reduction` / `cross-block` | 17 |

**Blast radius: all 3 agent files, 23 of 29 command files, `CLAUDE.md`, the spec, and the deck.**

### 4.2 🟢 The timing is as good as it will ever get

**There is no source code yet.** `src/`, `include/`, `analysis/`, `results/`, and the `Makefile` do not exist; Phase 0 of the roadmap has not started. There are no recorded results to invalidate, no figures to regenerate, and no kernels to refactor. Every cost below is documentation cost.

**Had this decision arrived after Phase 3, it would have required rewriting `gpu_parallel.cu`, the data generator, the validator, the CSV writer, every analysis script, and re-running every sweep.** Deciding now is worth flagging as the single biggest risk avoided.

### 4.3 Document-by-document plan

| Document | Change | Effort |
|---|---|---|
| `ai_docs/docs/..._spec_final.md` | 🔴 **New side-by-side `..._spec_v2.md` via `update_spec_workflow.md`.** Affects §1–§2 (Q in the problem statement), §3 (Q norms), §5–§10 (new arm-4 mapping alongside the existing one), §11 (candidate-norm precompute), §13 (layouts, Q × N output), §14 (fourth arm), §15 (Q sweep, inverted transfer story, caps), §16 (Hypothesis 3), §17 (new measurements), §18 (Q × N validation), §20–§21 (scope, core question). Add a new section on arithmetic intensity and the roofline. | High |
| `ai_docs/prep/project_charter.md` | Does not exist yet — Steps 1–8 live only in conversation. **Regenerate under Option A rather than write it twice.** End Goal, Hypothesis (add H3), Three→Four Implementations, Success Criteria, and Scope all shift. | Medium |
| `CLAUDE.md` | "The benchmark design (fixed by spec)" section, the layout tree (new `.cu` for arm 4), measurement invariants, CSV schema, and the "Known stale content" list. | Medium |
| `.claude/commands/05_…cli_and_functionality.md` | Canonical CSV schema and CLI flags — needs `--q`, and the `queries` column. | Medium |
| `.claude/commands/06_…output_design.md`, `07_…data_design.md`, `08_…system_design.md` | Geometry, layouts, console/CSV design all assume Q = 1. | Medium |
| `.claude/commands/09_generate_build_order.md` | Already stale (1,036 dims, 100 blocks, single kernel). Now also needs a phase for arm 4. **Rewrite rather than patch.** | High |
| `.claude/agents/{cuda-cpp,performance,python}-agent.md` | All three carry geometry and CSV schema; two still say 1,036 dims. | Medium |
| `.claude/commands/{task_template,task_review,improve_performance,refactor_cuda,experiment_rollback_plan,generate_report,python_task_template}.md` | Embedded geometry examples, CSV samples, quality gates referencing the 6-blocks mapping. | Medium |
| `.claude/commands/{bugfix,cleanup,cleanup_python,diff,pr_review,gpu_env_debugging,generate_diagram,git_workflow_commit,update_spec_workflow}.md` | Incidental mentions only; light touch. | Low |
| `ai_docs/docs/Project Proposal Presentation…v2.html` | See section 5. | High |

### 4.4 CSV schema change

```csv
# Current (canonical, from 05_generate_cli_and_functionality.md)
impl,candidates,run,h2d_ms,kernel1_ms,kernel2_ms,d2h_ms,total_ms,checksum

# Proposed under Option A — `queries` inserted after `candidates`
impl,candidates,queries,run,h2d_ms,kernel1_ms,kernel2_ms,d2h_ms,total_ms,checksum
```

Notes: `checksum` becomes the sum over all Q × N scores. Arm 4 records its candidate-norm precompute in `kernel1_ms` and the tiled scoring kernel in `kernel2_ms`, keeping the two-column split meaningful across arms. Because no results file exists yet, **inserting rather than appending the column is safe exactly once — now.** After the first recorded run the schema freezes per `CLAUDE.md`.

---

## 5. Proposal Slide Deck – Recommendations

### 5.1 🚨 The deck is already wrong, independent of Option A

Reviewing the 8 slides against the **current** spec (commit `26ede37`) surfaced three pre-existing defects that must be fixed regardless of whether Option A is adopted:

1. **"Scaling out" slide says "one block per candidate."** The current spec is **6 blocks per candidate**. The speaker notes on the same slide contradict the slide body by correctly describing six partials combining.
2. **"Experiments" speaker notes say "256 threads per block, so each thread covers about six dimensions."** That is the **pre-revision strided-loop design**. The current spec is one dimension per thread, 1,536 = 6 × 256 exactly.
3. **"Cosine similarity" slide says each dimension contributes "three independent products — Aᵢ Bᵢ, Aᵢ², Bᵢ²."** Spec §11 precomputes the query norm once, so each thread contributes **two** products. Under Option A it stays two, with candidate norms also precomputed.

Also stale: "a small candidate set, say 20 or 100" predates the sweep to 100,000, and the Experiments slide carries only Hypothesis 1, missing the crossover hypothesis (§16).

### 5.2 ⚠️ Practical constraint: the deck is a bundled artifact

`Project Proposal Presentation - Tiran Dagan v2.html` is 658 KB and is **not hand-editable in any reasonable sense**. It is a HyperFrames bundle: line 376 is a 551 KB gzipped-base64 JavaScript bundle map, and line 388 is the entire 86 KB slide document stored as a single backslash-escaped JSON string. Editing means patching escaped HTML inside a JSON string inside a bundle.

**Recommendation: regenerate the deck through `/04_generate_presentation_visuals` (or the `hyperframes` skill) from updated source content rather than patching the artifact.** Budget this as authoring, not editing.

### 5.3 Slide-by-slide recommendations (8 slides → 11)

| # | Slide | Recommendation | Effort |
|---|---|---|---|
| 1 | Cover | Subtitle now covers batched scoring and throughput, not just "the cosine-similarity step." | 🟢 Low |
| 2 | Indexing | **No change.** Describes offline embedding creation, unaffected by Q. | ✅ None |
| 3 | Cosine similarity | Fix "three independent products" → **two** (both norms precomputed once). Pre-existing defect. | 🟢 Low |
| 4 | Retrieval | Redraw for **Q query vectors** against the index, not one. Diagram change. | 🟡 Medium |
| 5 | Two jobs | Update "say 20 or 100" → N sweep to 100,000. Add that real systems serve **batches** of queries, which motivates Q. | 🟡 Medium |
| 6 | CUDA mapping | **Split into two slides.** 6a keeps the existing 6-blocks × 256-threads, one-dim-per-thread mapping (now arm 3). 6b is **new**: the tiled mapping, showing one candidate tile in shared memory being reused across a tile of queries. This is the single most important new visual. | 🔴 High |
| 7 | Scaling out | Fix "one block per candidate" → six. Then extend from a 1-D grid over candidates to a **2-D grid over the Q × N output matrix**. | 🟡 Medium |
| — | **NEW: Roofline / arithmetic intensity** | **Strongly recommended.** Plot AI versus Q against the A100's 12.5 flop/byte ridge, marking the predicted Q ≈ 25 transition. This is the intellectual core of Option A and the deck currently has no equivalent. | 🔴 High |
| 8 | Experiments | Add Hypothesis 2 (crossover) and Hypothesis 3 (reuse). Show **four** arms. Show the N × Q matrix and state the caps on arms 1 and 2 honestly. | 🔴 High |
| — | **NEW: Expected results** | Optional. Sketch the predicted curves: arm 3 flat in AI, arm 4 rising until it saturates. Sets up the defense. | 🟡 Medium |

**Net: 2 slides unchanged, 5 revised, 2 new, 1 split.**

---

## 6. Course Vocabulary Alignment (CS 801C Week 2)

Source: `ai_docs/docs/week2-gpu-arch-cuda.pptx` — 66 slides, credited to "Nvidia intro to cuda, CMU 15-642." Everything below is checked against the full deck text, not assumed.

### 6.1 Terms the course has established — the project must use these exact words

| Course term | Course's own definition | Where it lands in our project |
|---|---|---|
| **Streaming Multiprocessor (SM)** | "fundamental processing unit of a GPU, like a mini multi-core processor" | Occupancy arithmetic; 108 SMs on the A100 |
| **CUDA core** | "refer to the FP32 unit"; "each CUDA thread maps to a CUDA core" | Arm 3's one-dimension-per-thread mapping |
| **Host / Device** | "The CPU and its memory" / "The GPU and its memory" | Every `run_*()` launcher boundary |
| **PCI Bus** | The three-step flow: copy in → execute, caching on chip → copy out | H2D/D2H timing split; the §3.2 transfer inversion |
| **Grid / Block / Thread** | Grid maps to the device; block maps to an SM; multiple blocks per SM | Launch geometry for arms 3 and 4 |
| **`gridDim` / `blockIdx` / `blockDim` / `threadIdx`** | Built-in dimension and index variables | Index math in both parallel kernels |
| **SIMT vs SIMD** | "scalar instructions and multiple threads sharing an instruction stream"; divergence "handled using predication" | Why the workload suits the GPU |
| **Registers / Local / Shared / Global / Constant / Texture** | Six-level taxonomy with fast/slow annotations | Memory-model section of spec v2 |
| **`__global__` / `__device__` / `__host__` / `__shared__`** | Function and variable qualifiers | Host/device translation-unit split |
| **`cudaMalloc` / `cudaFree` / `cudaMemcpy`** | "Similar to the C equivalents" | Allocation ownership table |
| **`__syncthreads()`** | Barrier; "All threads must reach the barrier"; "In conditional code, the condition must be uniform across the block" | Our no-divergent-barrier rule, in the course's own words |
| **Data race / RAW, WAR, WAW hazards** | Motivating the barrier | Reduction correctness argument |
| **Canonical index idiom** | `int index = threadIdx.x + blockIdx.x * blockDim.x;` | Use this spelling |
| **Bounds guard** | `if (index < n)` | Use this spelling |
| **Grid sizing** | `(N + M - 1) / M` | Use this spelling |

### 6.2 🟢 Two strong alignments worth exploiting

**The course teaches on the A100.** Slide 3 is literally titled "Real NVIDIA A100 Architecture." Our primary target is the machine the syllabus is built around, so A100-specific figures (108 SMs, 2,048 resident threads per SM) are on-syllabus rather than exotic. This retroactively strengthens the Step 7 decision to make the A100 primary and the Windows card secondary.

**The course already teaches our arm-4 tiling pattern.** The 1D stencil example (slides 55–66) is structurally identical to the tiled kernel, and its motivating sentence is the data-reuse argument in the course's own words — slide 56: *"Input elements are read several times... each input element is read seven times."*

| Stencil (slides 58–63) | Arm 4 tiled kernel |
|---|---|
| Read `blockDim.x + 2*radius` elements global → shared | Read candidate tile + query tile global → shared |
| `__syncthreads()` | `__syncthreads()` |
| Compute `blockDim.x` outputs from shared | Accumulate TILE_Q × TILE_N register dots from shared |
| Write outputs to global | Write the score tile to global |

**Arm 3 reads each candidate Q times from global memory; arm 4 reads it once into shared memory and reuses it across a tile of queries.** That is the stencil's argument, scaled up. The presentation should say so explicitly — it connects the project's most novel element to material the entire class has already seen.

**Bonus tie-in:** the course teaches `__constant__` memory as "Read only, per grid, Cached – Fast if good reuse." The query vector is read-only and reused by every candidate, making a `__constant__`-query variant a natural experiment the class would immediately recognize. Currently parked as a post-v1 idea in `CLAUDE.md`; worth promoting to a named experiment.

### 6.3 ⚠️ Terms our documents use that the course has NOT introduced

Checked against all 66 slides. **None of the following appear anywhere in week 2:**

| Term we use | Status in week 2 | Required action |
|---|---|---|
| **warp** | Absent. SIMT is taught, but the warp is never named. | Define on first use |
| **L1 / L2 cache** | Absent. The memory model lists registers/local/shared/global/constant/texture with no cache hierarchy. | Define on first use; never assume |
| **occupancy** | Absent. Closest is slide 17: "GPU needs 1000s of threads for full efficiency." | Define, and anchor it to that sentence |
| **coalesced memory access** | Absent, yet spec §13.2 depends on it | Define on first use |
| **parallel / tree reduction** | Absent. The shared-memory worked example is the stencil, not a reduction. | **Spec §8 assumes this. Must be built from first principles in the deck.** |
| **CUDA events (`cudaEvent_t`) timing** | Absent | Explain in the methodology section |
| **arithmetic intensity / roofline** | Absent | The new roofline slide must build it from scratch |

**Implication:** the audience knows thread/block/grid, SM, CUDA core, shared memory, `__syncthreads()`, and the six-level memory hierarchy. It does **not** know warp, cache levels, occupancy, coalescing, reductions, or roofline. Each needs a one-line definition at first use. This is a presentation-design constraint, not a nicety — and it revises the §5.3 plan, where the tree-reduction slide can no longer assume prior knowledge.

### 6.4 Required changes across implementation, documentation, and slides

**Implementation (from Phase 0 onward):**
- Use the course's exact index idiom and bounds-guard spelling rather than equivalent-but-different forms
- Keep `__syncthreads()` out of divergent branches, and cite the course's own rule in the comment
- Size shared arrays from `blockDim.x`, matching the stencil's pattern
- Comment kernels in course vocabulary (SM, CUDA core, shared memory, global memory) so a classmate can read them

**Documentation:**
- Add a report glossary that separates course-taught terms from terms this project introduces
- Spec v2 should mark where it goes beyond week-2 material instead of silently assuming it

**Slides (revises the §5.3 plan):**
- Slide 6a: relabel using the course's exact hierarchy language — grid → block → thread, block maps to an SM, thread maps to a CUDA core
- Slide 6b: **open by referencing the 1D stencil** and its "read seven times" reuse argument
- Reduction content must now be taught, not assumed, since the course used the stencil instead
- The memory-hierarchy visual should use the course's six-level taxonomy so it matches what the class was shown
- Add a one-line definition on first use of: warp, L1/L2, occupancy, coalescing, reduction, arithmetic intensity

---

## 7. Second-Order Consequences & Risks

### 🚨 Red flags

- **The spec's signature design elements do not survive arm 4 intact.** Mitigated by the four-arm structure (§2), which preserves all of them in arm 3. **If that mitigation is rejected, Option A becomes a rewrite of the project's identity, not an extension.**
- **Experiment matrix grows ~5×, landing on 👤 user GPU time.** Cap policy for arms 1 and 2 must be fixed in the spec before the first sweep.
- **The end-to-end crossover analysis (§15.2) must be re-derived** because D2H stops being negligible. Any crossover intuition formed so far is void.
- **Spec change is 🔴 breaking** and must go through `update_spec_workflow.md`: side-by-side `_v2` file, numbered change inventory (C1, C2, …), `spec-update/<date>` branch, one commit per change.

### ⚠️ Yellow flags

- Deck regeneration is authoring work, not editing (§5.2).
- Arm 4 adds a translation unit and a second parallel implementation to maintain.
- `09_generate_build_order.md` needs a rewrite, not a patch — it was already stale before this change.
- The charter (Steps 1–8, agreed in conversation) is not yet written to disk and must be regenerated rather than written twice.

### 🟢 Green flags

- **Zero code written yet.** No kernels to rewrite, no results to invalidate, no figures to regenerate.
- **The CSV schema can still be changed by insertion** rather than append-only, because no results file exists.
- Hypotheses 1 and 2, the N sweep, the correctness gate, and every scope exclusion survive untouched.
- Single-GPU scope is preserved, so spec §20's multi-GPU exclusion still holds and the project does not need cluster multi-node access.

---

## 8. Success Criteria

- [ ] Every assumption Option A breaks is enumerated with the evidence that it breaks (done: §2, §3, §4.1)
- [ ] Every affected repository document is listed with a specific change and an effort estimate (done: §4.3)
- [ ] The slide deck has a concrete, slide-by-slide revision plan (done: §5.3, revised by §6.4)
- [ ] Project vocabulary is reconciled against the course syllabus (done: §6)
- [ ] Open decisions are surfaced explicitly rather than silently assumed (done: §9)
- [ ] User approves the four-arm structure, the Q sweep values, and the cap policy
- [ ] Follow-on tasks are created for spec v2, charter regeneration, and deck rebuild

---

## 9. 👤 Open Decisions Requiring Your Input

1. **Four-arm structure** — adopt the naive-batched + tiled pair (§2), or replace arm 3's design outright with tiling?
2. **Q sweep values** — is {1, 8, 32, 128, 512} right? It brackets the predicted Q ≈ 25 ridge point, and Q = 1 preserves exact comparability with everything agreed so far.
3. **Output shape** — full Q × N score matrix (recommended for v1), or device-side top-K?
4. **Cap policy** — cap GPU serial at Q = 1 or Q ≤ 8? Reduce CPU serial repetitions at the largest corners?
5. **Deck timing** — rebuild the deck now, or after spec v2 is settled? (Recommended: after, so it is authored once.)

---

## 10. Code Changes Overview

**No code changes required.** This is a planning and analysis task. No `src/`, `include/`, `analysis/`, or `Makefile` files exist yet, and none are created here. The deliverables are this impact assessment and the follow-on document tasks it authorizes.

---

## 11. Implementation Plan

### Phase 1: Impact Analysis (this document) ✅
- [x] **Task 1.1:** Analyze benchmark-design impact ✓ 2026-09-15
  - Details: Arithmetic-intensity model, Q ≈ 25 ridge point, three dissolved spec elements, four-arm mitigation
- [x] **Task 1.2:** Analyze transfer/memory/limit impact ✓ 2026-09-15
  - Details: D2H inversion table, arm-3 partials at 1.23 GB, `gridDim.x` ceiling at Q ≈ 3,500
- [x] **Task 1.3:** Map repository document blast radius ✓ 2026-09-15
  - Details: Grep evidence across all `*.md`; 3 agents, 23 of 29 commands, `CLAUDE.md`, spec, deck
- [x] **Task 1.4:** Review deck against current spec and produce slide plan ✓ 2026-09-15
  - Files: `ai_docs/docs/Project Proposal Presentation - Tiran Dagan v2.html`
  - Details: Found 3 pre-existing defects; 8 → 11 slide plan; flagged bundled-artifact constraint
- [x] **Task 1.5:** Surface open decisions ✓ 2026-09-15
- [x] **Task 1.6:** Reconcile project vocabulary against the course syllabus ✓ 2026-09-15
  - Files: `ai_docs/docs/week2-gpu-arch-cuda.pptx` (66 slides)
  - Details: Built the course-term table; found the course teaches on the A100 and that its 1D stencil is structurally identical to arm 4's tile; found that warp, L1/L2, occupancy, coalescing, reduction, CUDA-event timing, and roofline are **not** taught in week 2 and must be defined on first use

### Phase 2: Decisions (👤 USER)
- [ ] **Task 2.1:** Resolve the five open decisions in §9

### Phase 3: Spec Revision (follow-on task)
- [ ] **Task 3.1:** Run `update_spec_workflow.md` — create `..._spec_v2.md` side by side, numbered change inventory, `spec-update/2026-09-15` branch

### Phase 4: Downstream Document Sync (follow-on tasks)
- [ ] **Task 4.1:** Regenerate the charter under Option A via `01_generate_project_charter.md`
- [ ] **Task 4.2:** Update `CLAUDE.md`, the three agents, and the affected command files
- [ ] **Task 4.3:** Rewrite `09_generate_build_order.md` (stale before this change; add an arm-4 phase)

### Phase 5: Deck Rebuild (follow-on task)
- [ ] **Task 5.1:** Regenerate the deck via `04_generate_presentation_visuals.md` per the §5.3 plan as revised by §6.4 (course vocabulary, stencil framing, define-on-first-use terms)

---

*Task Template Version: 2.0 · Created 2026-09-15*
