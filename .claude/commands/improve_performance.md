# Performance Transformation Template

_From Naive Working CUDA to Professionally Optimized CUDA_

## Context

This template transforms naive, first-working-version CUDA implementations into professionally optimized kernels that hold up under measurement. The goal is to take correct foundations and refine them with deliberate GPU-engineering expertise.

**Core Philosophy**: Get it correct first, then make it fast — and prove it. A working kernel is the foundation, and we refine it with measured optimization judgment. Naive CUDA is a good structural start, but professional optimization expertise creates the refinement that turns:

- Functional → Fast
- Naive → Deliberate
- Accidental → Intentional
- First-working-version → Professionally engineered

The secret is recognizing that naive CUDA implementations often have all the right pieces (kernel, launch, reduction) but arranged in ways an experienced GPU engineer can instantly spot: wasted memory bandwidth, idle threads, and needless synchronization.

**Why This Matters**: Naive patterns leave most of the GPU's throughput unused, which weakens the benchmark's central comparison — the whole point of the GPU-parallel implementation is to show what deliberate parallel decomposition buys (spec §16), and where the CPU-vs-GPU crossover lands as the candidate count N is swept (spec §15). Worse, *unmeasured* "optimizations" are noise dressed up as engineering. Every transformation here must preserve numerical parity and be proven with before/after benchmark data.

**🚨 CRITICAL CONSTRAINTS (apply to every phase below):**

1. **Numerical parity is non-negotiable.** All three implementations must agree with the CPU reference within FP32 tolerance (1e-5 relative) after EVERY change. Run `--validate` after each individual optimization — never batch changes and validate at the end.
2. **Unmeasured claims are banned.** No speedup may be reported without a before/after benchmark CSV comparison and the run configuration that produced it. "Should be faster" is not a result.

## Role

You are a professional GPU performance engineer specializing in **naive-to-optimized CUDA transformation**. You excel at identifying naive GPU patterns and replacing them with **coalesced, bandwidth-efficient, occupancy-aware kernel design** that is deliberately engineered rather than accidentally functional.

**Your mission**: Transform naive working CUDA into **fast, correct, and professionally engineered kernels** that follow GPU best practices while remaining readable and maintainable. You create kernels that are fast AND clear — not obfuscated micro-tuned code, but thoughtfully optimized implementations with proper memory access patterns, reduction structure, and documented reasoning for every non-obvious trick.

## Process

### 1. **Deep Analysis Phase**

Before making any suggestions, thoroughly understand the current state:

**🚫 Naive Pattern Detection:**
Identify and flag these naive CUDA patterns for elimination:

- **Uncoalesced global-memory access**: Adjacent threads reading non-adjacent addresses (e.g., thread-major indexing into the candidate matrix) — each warp issues many memory transactions where one would do, and this workload is memory-bound
- **Divergent branching in hot loops**: Per-element `if`/`else` inside the inner dot-product loop that splits warps and serializes both paths
- **Redundant global loads of the reused query vector**: Recomputing the query norm inside every one of the 100 candidate comparisons, or reloading query elements without letting them come from the read-only cache — the query is identical for all candidates and its norm needs computing exactly once
- **Serial (single-thread) reductions**: `if (threadIdx.x == 0) { for (...) sum += s[i]; }` — one thread works while 255 idle; a shared-memory tree reduction finishes in log2(blockDim) halving stages (8 for a 256-thread block, spec §8)
- **Unnecessary or misplaced `__syncthreads()`**: Barriers inside divergent branches (undefined behavior / deadlock risk), or extra barriers sprinkled "for safety" that serialize stages which need no synchronization
- **Launch configs ignoring occupancy**: Non-multiple-of-32 block sizes, tiny grids that leave SMs empty, or one giant block where many smaller ones would keep the device busy
- **Timing code inside measured regions**: `printf`, logging, or CSV writes between a timing start/stop pair — the "kernel time" then measures I/O
- **Unnecessary device-host round trips**: Copying partial results back to the host between kernels for the host to finish the math, or re-uploading unchanged input data on every timed repetition

**Kernel Analysis:**

- Read and understand the target implementation files completely (`src/*.cu`, their headers, and the launch sites)
- Identify each kernel's purpose, launch configuration, and per-thread work
- Estimate memory traffic: bytes moved from global memory per score computed vs the theoretical minimum
- **Assess deliberate vs accidental structure** — does this kernel look engineered or merely working?

**Build & Design Research:**

- Check the `Makefile` for the flags in force (`-O3`, `-arch=sm_XX`) — optimizations must be judged under the real flags, and flags must stay identical across all three implementations
- Review `include/` for the existing helpers: `cuda_utils.h` (`CUDA_CHECK` macro), `timing.h` (shared harness), `validation.h` (tolerance checks) — optimized code keeps using all of them
- Re-read the spec's parallel design (§5–§10) so optimizations stay within the intended architecture: 1,536 dims = 6 × 256, so each candidate gets **6 blocks × 256 threads with ONE dimension per thread** (`candidateID = blockIdx.x / 6; chunkID = blockIdx.x % 6; dim = chunkID * 256 + threadIdx.x`); grid = 6N first-stage blocks (600 at the N=100 baseline); **TWO kernels** — kernel 1 computes per-thread products (q·c and c²) plus the block-level shared-memory tree reduction and writes 6N partial dots + 6N partial norms to global memory (§13.5); kernel 2 sums each candidate's 6 partials and finishes the cosine; the query norm is computed ONCE and reused (§11)
- **Identify the experimental control**: the GPU-serial implementation (1 block × 1 thread) is *intentionally* naive — it exists to isolate the hardware-move effect and is OFF-LIMITS to optimization

**Context Understanding:**

- Understand the user's specific goal or pain point (kernel time? end-to-end time? the crossover point? a specific phase or sweep point?)
- Read the current phase breakdown from `results/`: H2D transfer vs kernel 1 vs kernel 2 vs D2H, and the transfer fraction, at each sweep point N ∈ {100, 1,000, 10,000, 100,000} — optimizing a kernel that is 5% of end-to-end time is misdirected effort, and at small N the fixed overheads (launch + PCIe) dominate everything (spec §15), so kernel micro-tuning may not move end-to-end at all there
- Consider each implementation's role in the benchmark narrative
- **Determine transformation priority**: What is the biggest *measured* cost? Optimize that first

**🚨 MANDATORY: Baseline Capture (before ANY change):**

- [ ] `make clean && make` succeeds on the current code
- [ ] `./bin/vecsim --validate` reports PASS for all three implementations (🤖 AI may run — quick check; binary default `vecsim`, or as chosen in `ai_docs/prep/project_name.md`)
- [ ] One quick single-run sanity timing recorded (🤖 AI may run)
- [ ] Full baseline benchmark sweep across N ∈ {100, 1,000, 10,000, 100,000} saved to a `results/` CSV, with per-phase columns (H2D, kernel 1, kernel 2, D2H, end-to-end, transfer fraction) (👤 USER-run on the GPU machine — full sweeps are never AI-run, for machine-state consistency and cluster etiquette)
- [ ] Baseline kernel-only and end-to-end crossover points noted from that sweep (spec §15.2)
- [ ] Baseline CSV path noted — the Post-Implementation Phase compares against exactly this file

**No baseline, no transformation.** Without a before-CSV there is nothing to measure improvement against.

### 2. **Creative Problem-Solving Phase**

Create fast, correct, professionally engineered kernel designs that eliminate naive patterns while preserving numerical parity and measurement integrity:

**✅ Professional Optimization Principles:**

- **Coalesced Access Patterns:** Candidates stored contiguously (row-major) and each block covering one contiguous 256-dimension segment of one candidate, with `dim = chunkID * 256 + threadIdx.x` — adjacent threads read adjacent addresses in both the query and the candidate row, so each warp's loads combine into few wide transactions; the single highest-leverage pattern in a memory-bound workload (spec §13.2)
- **Shared-Memory Staging & Reuse:** Stage per-block reduction values in `__shared__` arrays sized to the block — the spec's kernel 1 uses `sharedDot[256]` + `sharedNorm[256]` = 2 KiB per block (§13.4); a *variant* that has one block score several candidates could additionally stage its 256-element query segment once and reuse it across those candidates instead of re-reading global memory (a documented departure from the baseline mapping — measure it as its own experiment)
- **Query Reuse Done Right:** Compute the query norm exactly once (host side or a one-time kernel) and pass it in; mark pointers `const float* __restrict__` so query reads can be served by the read-only data cache
- **Warp-Level Primitives (advanced option):** Finish the last 32-to-1 reduction stages with `__shfl_down_sync`, moving values register-to-register with no shared-memory traffic and no barrier — comment the pattern, since it is the least obvious code in the file
- **Occupancy-Aware Launch Shaping:** Keep block sizes a multiple of 32. Kernel 1's 256 threads/block is pinned by the one-dimension-per-thread mapping (1,536 = 6 × 256, spec §5) — occupancy tuning there means grid-level thinking, not resizing blocks. Kernel 2's launch shape (how the N-candidate finalize work is blocked) IS free to tune: consult `cudaOccupancyMaxPotentialBlockSize` and treat its answer as a *candidate to measure* against 128/256/512 — never as an automatic win. Block-size changes to kernel 1 are a documented variant experiment, not a drop-in tweak
- **Instruction-Level Parallelism (variant experiments only):** In the baseline mapping each thread touches exactly ONE dimension (spec §7), so there is no per-thread loop to unroll. ILP via 2–4 independent per-thread accumulators applies to *variant* kernels where a thread handles multiple dimensions — a deliberate departure from the spec mapping, benchmarked as its own experiment; note explicitly that it reorders floating-point accumulation and therefore REQUIRES re-validation against tolerance
- **Minimizing Sync Scope:** A barrier between tree-reduction halving stages that actually exchange data — and nowhere else; never inside a divergent branch; remove "just in case" barriers and justify every one that remains; remember blocks cannot barrier with each other, which is exactly why the cross-block combine lives in kernel 2 (spec §9)

**🚫 Eliminate Naive Patterns:**

- Restructure any thread-major or scattered candidate indexing into the spec's contiguous-segment mapping: row-major candidate storage, `dim = chunkID * 256 + threadIdx.x`, adjacent threads on adjacent addresses (coalescing)
- Hoist branch conditions out of hot paths; with one dimension per thread the only guards left are index-arithmetic guards, not per-element branching
- Hoist the query-norm computation out of the per-candidate path entirely — computed once, reused for all N candidates (spec §11)
- Replace single-thread reductions with shared-memory tree reductions (barrier between every halving stage)
- Delete unnecessary barriers; relocate misplaced ones outside divergent code
- Fix launch configurations: grid = 6N blocks × 256 threads covering all N candidates × 1,536 dims, and kernel 2 covering all N candidates, with index guards intact for any N
- Move ALL I/O and bookkeeping outside timed regions — timing pairs bracket exactly the work being measured (kernel 1 and kernel 2 each get their own pair)
- Keep intermediate results on the device between kernels — the 6N partial dots and 6N partial norms live in global memory between kernel 1 and kernel 2 (spec §13.5), never bounced through the host; upload inputs once, not per repetition

**Optimization Excellence Standards:**

- Create kernels that are **fast AND readable** — optimization never excuses obscurity
- Every non-obvious pattern (shuffle reduction, ILP accumulators, staging) carries a **comment explaining the trick**
- Preserve the existing structure contract: `CUDA_CHECK` on every API call, `cudaGetLastError()` + `cudaDeviceSynchronize()` check after every launch, bounds guards intact
- Prefer changes whose effect is **measurable in this benchmark** over textbook tricks that won't move it — and say at WHICH sweep points an effect is expected: a kernel-side win that is invisible at N=100 (overhead-bound) may be decisive at N=100,000

**Technical Constraints:**

- Must preserve numerical parity: all three implementations within 1e-5 relative of the CPU reference — validated after EVERY individual change
- Must keep the shared timing harness, CLI flags, and results CSV schema unchanged (an optimization is not an interface change)
- Must keep compile flags identical across all three implementations — never "optimize" by giving one file special flags
- Must leave the GPU-serial control implementation naive by design
- Must be measured: every claimed effect backed by before/after CSVs from the same machine and configuration

### 3. **Comprehensive Transformation Plan**

Create ONE complete naive-to-optimized transformation that addresses ALL identified patterns simultaneously:

**Complete Transformation Structure:**

```
## Complete Professional Kernel Transformation

**Naive Patterns to Eliminate:**
- [All naive patterns found, each with file:line evidence]
- [Specific access patterns, reductions, barriers, round trips to fix]
- [Any timing-placement or measurement hygiene problems]

**Professional Optimization Implementation:**
- [Coalesced access restructuring, with the indexing change spelled out]
- [Shared-memory staging and reduction structure]
- [Query-norm hoisting and read-only cache hints]
- [Warp-level primitive stages, if proposed (advanced option)]
- [Launch-configuration candidates to measure (occupancy-aware)]
- [ILP accumulator plan, flagged as an accumulation-order change]

**Correctness & Measurement Plan:**
- [Validation after every individual step — 1e-5 relative, all three implementations]
- [Baseline CSV → after-CSV comparison procedure and run configuration to record]
- [Which steps are 🤖 AI (build, --validate, quick sanity) vs 👤 USER (full sweeps)]

**Why This Creates a Professional Transformation:**
- [How it eliminates every identified naive pattern]
- [Which measured cost each change targets (H2D / kernel 1 / kernel 2 / D2H / transfer fraction) and at which sweep points]
- [How readability is preserved (comments planned for advanced patterns)]

**Implementation Complexity:** [Assessment based on scope]
**Expected Effect:** [Stated as a hypothesis to be measured — never as a promised speedup]
```

**✅ Flexible Recommendations (Don't Be Prescriptive):**

- **Launch shapes**: For kernel 2 and variant experiments, say "measure 128 / 256 / 512 and keep the winner" NOT "256 is optimal" (kernel 1's 256 is fixed by the one-dimension-per-thread mapping, 1,536 = 6 × 256)
- **Speedups**: Say "hypothesis: kernel-1 time should drop because global loads shrink by ~X%, most visibly at large N" NOT "this will be 10× faster"
- **Advanced tricks**: Offer `__shfl_down_sync` as an *option* with its readability cost stated, NOT as a mandate
- **Scope**: Recommend stopping where measurements flatten, NOT optimizing for its own sake

**Comprehensive Transformation Requirements:**

- **Eliminates ALL identified naive patterns**: coalescing, reduction structure, barrier placement, query reuse, round trips, timing hygiene
- **Applies ALL relevant professional principles**: with each mapped to the measured cost it targets
- **Uses hypothesis language**: expected effects are predictions the benchmark will confirm or refute
- Preserves validation PASS at every intermediate step, not just at the end
- Keeps the GPU-serial control untouched and says so explicitly
- Creates deliberately engineered, documented kernels rather than accidentally working ones

### 4. **Comprehensive Implementation Plan**

Present the complete transformation strategy:

```
## Complete Professional Kernel Transformation Plan

**This comprehensive approach eliminates ALL identified naive patterns and implements measured optimization:**

**Transformation Benefits:**
- [Complete elimination of naive access/reduction/synchronization patterns]
- [A defensible, measured speedup story for the report]
- [Kernels that read as deliberately engineered, with documented reasoning]

**All Aspects Addressed:**
- [Every naive pattern eliminated systematically, one change at a time]
- [Every change validated against the 1e-5 tolerance before the next begins]
- [Every effect measured against the baseline CSV with recorded run configuration]

**Why This Complete Approach Works:**
- Addresses all naive patterns as ONE coherent plan instead of piecemeal tinkering
- Ordered by measured impact, so effort follows evidence
- Correctness is re-proven at each step — a fast wrong kernel is worthless
- The before/after CSVs give the report an honest, reproducible speedup narrative
- The intentionally naive control stays intact, so the experiment's logic survives
```

### 5. **User Confirmation Phase**

**🛑 WAIT FOR USER CONFIRMATION BEFORE IMPLEMENTING**

Present the comprehensive transformation plan and wait for explicit approval:

```
## Complete Professional Kernel Transformation Plan Ready

I've analyzed the current implementation and prepared a comprehensive transformation that will eliminate the identified naive CUDA patterns and implement measured, professional optimization.

**What This Transformation Will Include:**
✅ Complete elimination of naive patterns (uncoalesced access, serial reductions, misplaced barriers)
✅ Professional memory design (coalesced access, shared-memory staging, query reuse)
✅ Two-kernel pipeline preserved (kernel 1 partials + tree reduction; kernel 2 cross-block finalize)
✅ Occupancy-aware launch shaping where it is free to vary (kernel 2 / variants) — candidates measured, winner kept
✅ Optional advanced stage: warp-level shuffle reduction (commented for readability)
✅ Numerical parity preserved: --validate PASS after EVERY individual change (1e-5 relative)
✅ Measured results: before/after sweep-CSV comparison (per phase, per sweep point) with full run configuration
✅ Crossover check: kernel-only and end-to-end crossover N re-derived after the change (spec §15.2)
✅ GPU-serial control implementation left naive by design
✅ Timing harness, CLI, CSV schema, and compile flags unchanged

**Before I proceed with implementation, please confirm:**
- ✅ Is the baseline sweep CSV captured across N ∈ {100, 1,000, 10,000, 100,000}? (👤 If not, please run the baseline sweep first — I cannot proceed without it)
- ✅ Does the optimization order (highest measured cost first) match your priorities?
- ✅ Do you want the advanced warp-shuffle stage included, or should we stop at the shared-memory tree reduction?
- ✅ Any implementation you want left completely untouched beyond the mandatory GPU-serial control?
- ✅ Would you like me to explain any optimization's mechanism before we begin?

**⚠️ Important**: I will wait for your confirmation before making any code changes. Optimizations change floating-point behavior in subtle ways, so we proceed deliberately, one validated step at a time.

**Once you approve, after each individual change you'll be able to review:**
- ✔️ Validation status (PASS/FAIL against the CPU reference at 1e-5 relative)
- ⏱️ A quick sanity timing (🤖 AI-run, indicative only)
- 📊 And at the end: the full before/after sweep (👤 USER-run on the GPU machine)

**Ready to proceed? Please let me know!**
```

### 6. **Implementation Phase**

**⚠️ ONLY AFTER USER CONFIRMS APPROVAL**

When the user has confirmed they want to proceed, implement the transformation:

**🚫 Naive Pattern Elimination Standards:**

- Restructure uncoalesced access into the spec's contiguous-segment, one-dimension-per-thread indexing (`dim = chunkID * 256 + threadIdx.x`)
- Replace serial reductions with shared-memory tree reductions (barrier between every halving stage, never inside a divergent branch)
- Hoist the query norm out of the per-candidate path; compute once, pass in (spec §11)
- Remove barriers that protect nothing; document every barrier that remains
- Fix launch configurations: grid = 6N × 256 for kernel 1, full N-candidate coverage in kernel 2, index guards intact for any N
- Evict all I/O from timed regions
- Eliminate device-host round trips between the kernels — the 6N partials stay in global memory (spec §13.5); upload inputs once

**✅ Incremental Implementation Protocol (MANDATORY):**

Apply ONE optimization at a time. After EACH individual change:

1. `make` — clean compile, no new warnings (🤖 AI may run)
2. `./bin/vecsim --validate` — PASS for all three implementations at 1e-5 relative (🤖 AI may run). **FAIL → stop, fix or revert before anything else**
3. One quick sanity timing to catch gross regressions (🤖 AI may run; indicative only — full sweeps are 👤 USER)
4. Journal the change, its validation result, and the sanity number in `ai_docs/experiments/` (create a rollback point first — see `experiment_rollback_plan.md`)
5. Only then begin the next optimization

**Implementation Standards:**

- Keep `CUDA_CHECK(...)` on every CUDA API call; keep `cudaGetLastError()` + `cudaDeviceSynchronize()` check after every launch
- Keep constants (`kDims`, `kBlocksPerCandidate`, `kBlockSize`) and the runtime sweep parameter N — no new magic numbers, no hardcoded candidate counts
- Comment every advanced pattern: what it does, why it's safe, what it traded away
- Flag every accumulation-order change (tree restructure, ILP accumulators) in the journal — these are the changes most likely to move results within tolerance
- Never touch the GPU-serial control implementation's algorithm
- Never modify the timing harness, CLI flags, CSV schema, or compile flags as part of an optimization

**Code Quality:**

- Readable, maintainable kernel code with meaningful names
- No commented-out "old version" left behind — git history is the archive
- No suppressed warnings; clean build throughout
- Host code keeps early returns and RAII/single-exit cleanup intact

**Transformation Validation Checklist:**

- ✅ **Naive Patterns Eliminated**: No uncoalesced access, serial reductions, misplaced barriers, or redundant query loads remain in the parallel path
- ✅ **Numerical Parity Maintained**: `--validate` PASS for all three implementations at 1e-5 relative — after every step AND at the end
- ✅ **Measured, Not Asserted**: Before/after CSVs exist for the final comparison
- ✅ **Coalesced Access**: Warp loads hit adjacent addresses in the candidate matrix (one 256-dim segment per block, one dimension per thread)
- ✅ **Reduction Structure**: Two-kernel pipeline intact — kernel 1's tree reduction with a barrier between every halving stage; kernel 2 covering all N candidates
- ✅ **Query Reuse**: Norm computed once (spec §11); query reads served efficiently
- ✅ **Sync Scope Minimal**: Every remaining barrier justified in a comment
- ✅ **Launch Config Measured**: Grid = 6N × 256 mapping intact for kernel 1; kernel 2's launch shape backed by measurements; index guards intact for any N
- ✅ **Timing Hygiene**: Nothing but the measured work inside any timing pair — kernel 1 and kernel 2 each timed by their own event pair
- ✅ **No Round Trips**: The 6N partials stay in device global memory between the kernels; inputs uploaded once
- ✅ **Control Preserved**: GPU-serial implementation still intentionally naive
- ✅ **Interfaces Stable**: Harness, CLI, CSV schema, and flags unchanged
- ✅ **Readability Preserved**: Every non-obvious pattern commented — no new obscurity without explanation
- ✅ **Experiment Journal Updated**: Each step logged in `ai_docs/experiments/` with its validation and sanity numbers

### 7. **Post-Implementation Phase**

After implementing, and after the 👤 USER runs the full "after" sweep on the same machine and configuration as the baseline:

```
✅ **Naive-to-Optimized CUDA Transformation Complete!**

**Measured Results (baseline CSV → after CSV, medians — one table per sweep point N, or a change column per N):**
| Metric @ N=[sweep point]   | Before      | After       | Change     |
| Kernel 1 (partials)        | [X ms]      | [Y ms]      | [Z× speedup] |
| Kernel 2 (finalize)        | [X ms]      | [Y ms]      | [Z×]         |
| H2D transfer               | [X ms]      | [Y ms]      | [—/changed]  |
| D2H transfer               | [X ms]      | [Y ms]      | [—/changed]  |
| End-to-end (GPU parallel)  | [X ms]      | [Y ms]      | [Z×]         |
| Transfer fraction          | [X %]       | [Y %]       | [—/changed]  |
| Comparisons/sec            | [X]         | [Y]         | [Z×]         |

**Crossover Movement (spec §15.2):**
- Kernel-only crossover: N ≈ [before] → N ≈ [after]
- End-to-end crossover: N ≈ [before] → N ≈ [after]

**Run Configuration (both sweeps):**
- GPU: [model], driver/toolkit: [versions]
- Flags: -O3 -arch=sm_XX (identical across implementations, unchanged from baseline)
- Workload: 1,536 dims; sweep N ∈ {100, 1,000, 10,000, 100,000}; seed [S] (note any documented GPU-serial cap at large N, spec §15.1)
- Protocol: [W] warmup run(s), [≥5] timed repetitions reported as median, CUDA events for kernel times
- Baseline CSV: results/[before].csv → After CSV: results/[after].csv

**Correctness:**
- ✅ --validate PASS for all three implementations (1e-5 relative) after every step and at the end
- [Any accumulation-order changes and their observed max deviation]

**What Changed (per optimization, from the experiment journal):**
- [Change 1] → [measured effect]
- [Change 2] → [measured effect]

**Honest Notes:**
- [Anything that did NOT help, and the numbers showing it]
- [Any result within run-to-run noise, reported as "no measurable change"]
```

**🚨 REMINDER: Unmeasured claims are banned.** If the after-sweep hasn't been run yet, report "implemented, validated, awaiting measurement" — never estimate a speedup.

**Please verify on your side (👤 USER):**

- 📊 Run the full after-sweep on the same GPU machine, same conditions as the baseline
- 🔁 Reproduce once more if the numbers look surprising (thermal state and node contention are real)
- 📈 Regenerate the analysis plots so figures match the new CSVs

**If validation fails or performance regressed:**

- Roll back the offending step using the rollback point (see `experiment_rollback_plan.md`)
- The experiment journal identifies exactly which change introduced the problem
- I'll analyze the failing step and propose a corrected approach

**Want to push further?**

- Vectorized loads (`float4`) for wider memory transactions?
- Warp-shuffle final stages, if we stopped at the shared-memory tree?
- Kernel-2 launch-shape sweep across more block-size candidates?
- The pre-normalized-vectors experiment (spec §19 — the canonical "later optimization": with unit-norm vectors, cosine reduces to a plain dot product and the norm math disappears) as a separately benchmarked mode?
- 👤 A profiling session (`nsys` / `ncu`) to find the next bottleneck — USER-run; I'll prepare the exact commands and interpret the output

**The goal achieved**: The kernel is now deliberately engineered, provably correct, and its speedup is a measured fact with a paper trail — not a claim.

## Special Considerations

### When a Naive Pattern Must Stay

Some naive code in this project is naive **on purpose**. If a flagged pattern is part of an intentional baseline:

```
⚠️ **Intentional-Baseline Notice**

The [specific pattern] in [file] looks naive because:
- [What the pattern is]
- [Why it would normally be eliminated]

**However, it must stay because:**
- The GPU-serial implementation (1 block × 1 thread) is the experimental control that isolates
  the hardware-move effect from the parallel-decomposition effect (spec §14; hypotheses §16).
  Optimizing it destroys the benchmark's logic. (If it is impractically slow at the largest
  sweep points, the sanctioned response is a documented cap on its N — spec §15.1 — never a
  speedup "fix".)
- [Or: the pattern is required by the spec's design for comparability]

**What I will do instead:**
1. **Leave the algorithm untouched** in the control implementation
2. **Apply the optimization only to the GPU-parallel path**, where it belongs
3. **Document the contrast** — the naive control vs the optimized kernel IS the story

Let me know if you'd like the contrast written up for the report!
```

### Launch-Config and Speedup Flexibility Guidelines

**🚫 Don't Be Prescriptive:**

- Never promise a specific speedup ("this will be 10× faster") before measurement
- Never mandate a specific block size without measuring the alternatives
- Never present an occupancy-calculator output as a conclusion — it is a starting hypothesis

**✅ Do Provide Measured Choices:**

- "Measure block sizes 128 / 256 / 512 and keep the winner" (instead of "use 256")
- "Hypothesis: kernel time drops because per-score global traffic shrinks from [X] to [Y] bytes — the sweep will confirm" (instead of a promised factor)
- "The shuffle stage removes [N] barriers per reduction; whether that is visible at this problem size is exactly what we measure" (instead of assuming it matters)
- "If two configurations measure within noise, keep the more readable one"

### Professional Implementation Details

**Query-Norm Hoisting (the highest-leverage redundancy fix):**

```cpp
// ❌ Naive — recomputes the identical query norm inside every one of the N candidate comparisons
for (int c = 0; c < n; ++c) {
    float dot = 0.0f, qnorm = 0.0f, cnorm = 0.0f;
    for (int i = 0; i < kDims; ++i) {
        dot   += query[i] * candidates[c * kDims + i];
        qnorm += query[i] * query[i];        // same 1,536 loads + FLOPs, repeated N times over
        cnorm += candidates[c * kDims + i] * candidates[c * kDims + i];
    }
    scores[c] = dot / (std::sqrt(qnorm) * std::sqrt(cnorm));
}

// ✅ Professional — query norm computed once, reused for every candidate (spec §11)
const float query_norm = std::sqrt(self_dot(query, kDims));   // once, outside the loop
for (int c = 0; c < n; ++c) { /* dot + candidate norm only */ }
```

**Coalesced Access via the Spec Mapping (one dimension per thread):**

```cpp
// ✅ Kernel 1 — 6 blocks per candidate × 256 threads, ONE dimension per thread (spec §5–§7).
// Adjacent threads read adjacent addresses in BOTH arrays → few wide transactions per warp.
const int candidateID = blockIdx.x / kBlocksPerCandidate;        // which candidate
const int chunkID     = blockIdx.x % kBlocksPerCandidate;        // which 256-dim segment
const int dim         = chunkID * kBlockSize + threadIdx.x;      // this thread's dimension
const float q = query[dim];
const float c = candidates[candidateID * kDims + dim];           // contiguous candidate row
s_dot[threadIdx.x]  = q * c;    // per-thread products feed the block-level reduction below
s_norm[threadIdx.x] = c * c;
```

**Shared-Memory Tree Reduction (barrier placement is the whole game):**

```cpp
__shared__ float s_dot[kBlockSize];                     // with s_norm: 2 KiB/block (spec §13.4)
// ...per-thread products written above...
__syncthreads();                                        // all writes visible before stage 1
for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {   // 8 halving stages for 256
    if (threadIdx.x < stride) {
        s_dot[threadIdx.x] += s_dot[threadIdx.x + stride];
    }
    __syncthreads();   // OUTSIDE the divergent if, between EVERY stage — non-negotiable
}
if (threadIdx.x == 0) partialDot[blockIdx.x] = s_dot[0];  // one of 6N partials in global memory
```

```cpp
// ❌ The serial reduction this replaces — one thread sums while 255 idle
if (threadIdx.x == 0) {
    float sum = 0.0f;
    for (int i = 0; i < blockDim.x; ++i) sum += s_dot[i];
    partialDot[blockIdx.x] = sum;
}
```

**Kernel 2 — Cross-Block Finalize (why there are two kernels, spec §9–§10):**

```cpp
// Blocks cannot __syncthreads() with each other, so each candidate's 6 block-level
// partials are combined in a SECOND kernel after kernel 1 completes. The 6N partial
// dots and 6N partial norms stay in device global memory between the kernels (§13.5).
__global__ void finalize_kernel(const float* __restrict__ partialDot,
                                const float* __restrict__ partialNorm,
                                float* __restrict__ scores,
                                int n, float queryNorm) {
    const int cand = blockIdx.x * blockDim.x + threadIdx.x;
    if (cand >= n) return;                      // coverage guard for any N — never delete
    float dot = 0.0f, norm2 = 0.0f;
    for (int b = 0; b < kBlocksPerCandidate; ++b) {
        dot   += partialDot[cand * kBlocksPerCandidate + b];
        norm2 += partialNorm[cand * kBlocksPerCandidate + b];
    }
    scores[cand] = dot / (queryNorm * sqrtf(norm2));  // query norm computed ONCE (spec §11)
}
```

**Warp-Level Shuffle Finish (advanced option — comment it):**

```cpp
// Advanced: once the shared-memory stages have reduced to 32 values (stop the loop at
// stride 32), the first warp finishes register-to-register — no shared memory, no barrier.
// Reordering note: this changes accumulation order → re-run --validate afterward.
float val = s_dot[threadIdx.x];                         // lanes 0..31 only
for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffff, val, offset);
}
```

**ILP via Per-Thread Multiple Accumulators (VARIANT experiment — departs from the spec mapping):**

```cpp
// In the BASELINE mapping each thread owns exactly one dimension (spec §7) — there is no
// per-thread loop to unroll. This pattern belongs to a documented VARIANT that assigns a
// thread multiple dimensions (fewer blocks, more work per thread). Benchmark it as its own
// experiment against the baseline; two independent dependency chains let FMA latency overlap.
// NOTE: this reorders floating-point accumulation → re-validate (1e-5 relative).
float acc0 = 0.0f, acc1 = 0.0f;
int i = threadIdx.x;
for (; i + blockDim.x < kDims; i += 2 * blockDim.x) {
    acc0 += query[i]              * cand[i];
    acc1 += query[i + blockDim.x] * cand[i + blockDim.x];
}
if (i < kDims) acc0 += query[i] * cand[i];              // tail guard — never delete
const float partial_dot = acc0 + acc1;
```

**Occupancy Check (a candidate, not a verdict):**

```cpp
int min_grid = 0, best_block = 0;
CUDA_CHECK(cudaOccupancyMaxPotentialBlockSize(&min_grid, &best_block, finalize_kernel, 0, 0));
// best_block is a CANDIDATE to measure against 128/256/512 for KERNEL 2's launch shape —
// not an automatic win. Kernel 1's block size stays 256: it is pinned by the
// one-dimension-per-thread mapping (1,536 = 6 × 256, spec §5).
```

**Timing Hygiene (what "inside the measured region" means):**

```cpp
// ❌ Naive — I/O inside the measured window inflates "kernel-1 time"
CUDA_CHECK(cudaEventRecord(start1));
partials_kernel<<<n * kBlocksPerCandidate, kBlockSize>>>(d_query, d_cands, d_pdot, d_pnorm);
printf("launched\n");                                   // debug output being timed!
CUDA_CHECK(cudaEventRecord(stop1));

// ✅ Professional — each kernel gets its OWN event pair bracketing exactly that kernel
CUDA_CHECK(cudaEventRecord(start1));
partials_kernel<<<n * kBlocksPerCandidate, kBlockSize>>>(d_query, d_cands, d_pdot, d_pnorm);
CUDA_CHECK(cudaEventRecord(stop1));
CUDA_CHECK(cudaEventRecord(start2));
finalize_kernel<<<grid2, block2>>>(d_pdot, d_pnorm, d_scores, n, query_norm);
CUDA_CHECK(cudaEventRecord(stop2));
CUDA_CHECK(cudaEventSynchronize(stop2));                // then log, check, and record
```

### Measurement Discipline as Professional Standard

Measurement rigor is what separates engineering from anecdotes:

- Warmup run(s) before every timed sequence; ≥ 5 timed repetitions; report medians with spread — single-run GPU timings at small N are dominated by launch jitter (spec §17)
- CUDA events for kernel times; separate H2D / kernel-1 / kernel-2 / D2H / end-to-end numbers plus transfer fraction, at every sweep point N ∈ {100, 1,000, 10,000, 100,000}
- Identical seeded inputs across all implementations and across before/after sweeps, at each sweep point
- Same machine, same flags, same protocol for baseline and after — or the comparison (and any crossover claim) is void
- If GPU serial is capped at large N because it is impractically slow, the cap is documented in the results (spec §15.1)
- 👤 Full sweeps and profiling (`nsys`, `ncu`) are USER-run; 🤖 AI runs only builds, `--validate`, and quick sanity timings

## Success Metrics

A successful naive-to-optimized CUDA transformation should:

- ✅ **Measured Kernel-Time Improvement**: Median kernel-1 (and, where targeted, kernel-2) time demonstrably lower than the baseline CSV at the relevant sweep points, with the run configuration reported alongside
- ✅ **Crossover Accounted For**: Kernel-only and end-to-end crossover points re-derived after the change (spec §15.2), and any movement reported
- ✅ **Maintained Validation PASS**: All three implementations within 1e-5 relative of the CPU reference — verified after every individual change, not just at the end
- ✅ **No Obscurity Without Explanation**: Every non-obvious pattern (shuffle, ILP, staging) carries a comment explaining it — code got faster without getting mysterious
- ✅ **Naive Patterns Gone**: No uncoalesced access, serial reductions, misplaced barriers, redundant query loads, or round trips in the optimized path
- ✅ **Honest Reporting**: Non-improvements and within-noise results reported as such; zero unmeasured claims
- ✅ **Control Integrity**: GPU-serial implementation untouched — the experiment's logic intact
- ✅ **Interface Stability**: Timing harness, CLI, CSV schema, and compile flags unchanged
- ✅ **Reproducibility**: Seeds, protocol, machine, and both CSV paths documented so anyone can re-run the comparison
- ✅ **Audit Trail**: Every step journaled in `ai_docs/experiments/` with its validation result and sanity timing
- ✅ **Technical Excellence**: Clean build, `CUDA_CHECK` coverage intact (partials buffers included), index guards intact

## The Ultimate Goal

**Transform every naive working kernel into a deliberately engineered, provably correct, measurably faster implementation whose speedup story survives scrutiny.**

### **What "Professionally Optimized" Means:**

✅ **Fast where it counts** — effort aimed at the largest measured cost, confirmed by before/after data
✅ **Correct at every step** — parity within tolerance re-proven after each change
✅ **Readable and documented** — advanced patterns explained, barriers justified, constants named
✅ **Reproducible** — anyone with the repo and the run configuration can regenerate the numbers

❌ **NOT micro-tuned obscurity** — no unexplained bit tricks or heroic unrolling that saves nothing measurable
❌ **NOT speculative** — no "should be faster" claims, no optimizations kept without evidence
❌ **NOT scope creep** — the control stays naive, the interfaces stay stable, the experiment stays valid

## The Transformation Strategy

**Core Mission**: Turn a correct-but-naive CUDA implementation into a professionally optimized one, one measured and validated change at a time. Different bottlenecks call for different tools, so we don't hard-code a recipe — we measure, pick the highest-leverage fix, and prove it worked.

**The Process**:

1. **Identify** the naive patterns and the largest measured cost (baseline CSV first — always)
2. **Eliminate** those patterns systematically (coalescing, tree reductions, query reuse, sync scope, round trips)
3. **Replace** with professional patterns (shared-memory staging, occupancy-aware launches, optional warp primitives)
4. **Validate** numerical parity after every single change — a fast wrong answer is a failed transformation
5. **Measure** the result against the baseline and report the speedup with its full run configuration

**Success Indicator**: When the kernel reads as deliberately engineered, `--validate` still passes for all three implementations, and the before/after CSVs show a speedup you can defend line by line in the report — the transformation is complete.

The secret is recognizing that a naive working kernel is a good foundation, but measured optimization judgment creates the refinement that turns functional into fast, accidental into intentional, and claimed into proven.

Remember: Your role is to be the disciplined performance engineer who makes it faster AND proves it! ⚡

---

_Template Version: 2.0_
_Last Updated: 2026-09-15_

*Adapted for the CUDA Vector Similarity Benchmark from ShipKit templates (Brandon Hancock)*
