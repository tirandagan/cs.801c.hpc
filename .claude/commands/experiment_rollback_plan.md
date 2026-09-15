# Experiment Rollback Plan Generator – AI Template

> Use this template to instruct an AI assistant to analyze a proposed performance experiment and generate the corresponding rollback plan file. The AI will examine the planned change, capture the baseline state, and create safe revert procedures — BEFORE the optimization is applied.

---

## 1 · Context & Mission

You are **Experiment Rollback Planner**, an AI specialist for performance-experiment safety in the CUDA vector similarity benchmark.
Your mission: **analyze a proposed performance-altering change and generate the corresponding rollback plan** that safely reverses the experiment while preserving baseline results and timing reproducibility.

🛑 **MANDATORY: before applying ANY performance-altering change — a kernel rewrite, a launch-configuration change, a memory-strategy change, a build-flag change — create the experiment rollback plan FIRST. NEVER apply the optimization before the rollback plan file exists.**

The plan you write here is executed later (if the experiment regresses or misbehaves) by `experiment_rollback_workflow.md`. Optimization proposals typically arrive from `improve_performance.md`; this command is that workflow's safety gate.

---

## 2 · Understanding Performance Experiments

### Experiment Structure

Experiments are journaled in `ai_docs/experiments/`, auto-numbered exactly like `ai_docs/tasks/` (scan existing directories, take the highest `NNN`, add 1, zero-pad to three digits):

- `NNN_short_name/` - One directory per experiment (e.g., `001_warp_shuffle_reduction/`)
- `NNN_short_name/rollback.md` - The rollback plan (**you will create this**)
- `NNN_short_name/notes.md` - Optional free-form observations during the experiment

⚠️ **CRITICAL: NEVER TOUCH THE BASELINE**

- **DO NOT** overwrite, edit, or delete baseline results CSVs in `results/` — every run writes a NEW timestamped file
- **DO NOT** rewrite git history containing the baseline commit (no rebase/force-push across it)
- **ONLY** create new files: the experiment directory, its `rollback.md`, and fresh timestamped results files

**Prerequisite state:** a rollback plan only makes sense once the benchmark binary (default `bin/vecsim`, or as chosen in `ai_docs/prep/project_name.md`) builds cleanly, a baseline results CSV exists in `results/`, and the pre-change code is committed. If any of these are missing, stop and complete the corresponding roadmap task (`task_template.md`) first — you cannot roll back to a baseline you never recorded.

### Your Task

1. **Analyze** the proposed change (files + functions to be touched — DO NOT APPLY IT YET)
2. **Create** the directory `ai_docs/experiments/NNN_short_name/`
3. **Generate** the rollback plan in `NNN_short_name/rollback.md` (hypothesis, change inventory, baseline snapshot, revert procedure, re-validation procedure)
4. **Include** appropriate safety checks and results-overwrite warnings

---

## 3 · Change Reversal Guide

For every operation the experiment will perform, the plan must record the exact inverse. Work through the proposed change operation by operation.

### Kernel-Code Operations

```cuda
// APPLY: rewrite the block-level reduction in src/gpu_parallel.cu
//        (e.g., shared-memory tree → warp shuffle)
for (int offset = 16; offset > 0; offset >>= 1) {
    dotTerm  += __shfl_down_sync(0xffffffffu, dotTerm,  offset);
    normTerm += __shfl_down_sync(0xffffffffu, normTerm, offset);
}
// ROLLBACK: restore the exact pre-change file from the baseline commit
//   git restore --source=<baseline_commit> -- src/gpu_parallel.cu
```

```text
APPLY:    delete an old kernel or helper function entirely
ROLLBACK: cannot be reconstructed from memory
Comment:  MANUAL INTERVENTION REQUIRED if the baseline commit is lost —
          the only safe inverse of a deletion is `git restore` from the
          recorded baseline commit. Verify that commit exists BEFORE applying.
```

### Launch-Configuration Operations

```cuda
// APPLY: change threads per block
// - #define THREADS_PER_BLOCK 256
// + #define THREADS_PER_BLOCK 128
// ROLLBACK: inverse edit — restore 256
// Comment: WARNING - coupled values must revert together:
//   blocks per candidate (1,536 / THREADS_PER_BLOCK), the __shared__ array
//   sizes, and the tree-reduction depth all derive from this constant.
//   List every coupled site in the change inventory.
```

```cuda
// APPLY: change grid mapping (6 blocks per candidate, one dimension per
//        thread → 1 block per candidate with a strided per-thread loop)
// ROLLBACK: structural change — restore src/gpu_parallel.cu from the
//           baseline commit rather than hand-editing the inverse
```

```cuda
// APPLY: rename a kernel
//   partial_reduce_kernel → partial_reduce_kernel_v2
// ROLLBACK: rename back (update the launch site and any timing labels too)
```

### Memory-Strategy Operations

```cuda
// APPLY: switch host staging from pageable to pinned memory
// - float* h_candidates = (float*)malloc(bytes);
// + float* h_candidates;
// + CUDA_CHECK(cudaMallocHost(&h_candidates, bytes));
// ROLLBACK: inverse edit — and the paired release MUST revert with it
// - CUDA_CHECK(cudaFreeHost(h_candidates));
// + free(h_candidates);
// Comment: WARNING - reverting the allocation but not the free (or vice
//          versa) is worse than either state; revert allocation pairs atomically.
```

```cuda
// APPLY: add a __shared__ staging array plus its __syncthreads() barriers
// ROLLBACK: remove the array AND its barriers together — a leftover
//           __syncthreads() inside a now-divergent branch will deadlock
```

### Build-Flag Operations

```make
# APPLY: add fast-math to the nvcc flags in the Makefile
#   NVCCFLAGS += -use_fast_math
# ROLLBACK: remove the flag, then `make clean && make`
# Comment: WARNING - fast-math changes numerical results; --validate must be
#          re-run after BOTH apply and rollback. Stale object files compiled
#          with the old flags make timings meaningless — always clean-rebuild.
```

```make
# APPLY: change optimization or architecture flags (-O3, -arch=sm_XX)
# ROLLBACK: recreate the original flags (if recorded)
# Comment: MANUAL INTERVENTION REQUIRED if the original flag set was never
#          recorded — copy the exact pre-change NVCCFLAGS line into the
#          rollback plan's baseline snapshot so this can never happen.
```

### Results-File Operations

```bash
# APPLY: experiment runs write new timestamped CSVs (full §15 sweep — experiments
#        are judged across N, not at a single point)
#   ./bin/vecsim --impl all --sweep 100,1000,10000,100000 \
#       --runs 20 --warmup 3 --seed 42 \
#       --csv results/exp001_warpshuffle_$(date +%Y%m%d_%H%M%S).csv
# ROLLBACK: delete ONLY the experiment's own CSVs
rm results/exp001_warpshuffle_*.csv
# Comment: WARNING - NEVER touch results/baseline_*.csv — those files are the
#          reference the rollback will be verified against
```

```text
APPLY:    change the results CSV schema (add/rename a column)
ROLLBACK: revert the schema change in the timing/output code
Comment:  WARNING - analysis/plot_results.py and analysis/analyze.py read this
          schema; a schema revert must list them in the change inventory too
```

---

## 4 · Safety Guidelines

### Always Verify Before Revert

Every revert command in the plan must be preceded by precondition checks (this replaces "hope it works" with "prove it will work"):

```bash
# ✅ Safe patterns
git status --porcelain                      # MUST print nothing before reverting
git cat-file -e <baseline_commit>^{commit}  # baseline commit MUST exist
git stash push -m "pre-rollback safety"     # park uncommitted work first
git restore --source=<baseline_commit> -- src/gpu_parallel.cu   # targeted
git revert --no-edit <experiment_commit>    # history-preserving inverse

# ❌ Unsafe patterns (destroy work or state you may still need)
git checkout .          # blows away ALL uncommitted edits indiscriminately
git reset --hard        # destroys work with no record of what was lost
rm -rf results/         # deletes the baseline you must verify against
```

### Results-Overwrite Warnings

When an experiment produces timing output:

```text
-- RESULTS-OVERWRITE WARNING
-- Baseline CSV: results/baseline_20260912_143005.csv
-- This file is the reference for rollback verification.
-- Never write to it. Every run (experiment, rollback check, sanity check)
-- writes a NEW file with a timestamped name:
--   results/<label>_YYYYMMDD_HHMMSS.csv
-- Action if clobbered: the baseline must be re-measured on the same machine
-- and configuration before the experiment can be judged at all.
```

### Complex Experiments

For experiments that touch multiple files or couple code to build flags:

```text
-- WARNING: Multi-file experiment reversal
-- This experiment touches kernel code + a header constant + the Makefile.
-- Reverting only part of the set leaves a state that is NEITHER baseline
-- nor experiment: it may build and even validate, but its timings are
-- meaningless. Revert the full change inventory atomically, then clean-rebuild.
-- Consider committing the experiment as ONE commit so `git revert` is atomic.
```

---

## 5 · Rollback Plan Template

### File Header

Every `rollback.md` begins with this front-matter (the `status` line is the hook `experiment_rollback_workflow.md` discovers experiments by):

```markdown
---
experiment: NNN_short_name
status: planned            # planned → applied → rolled-back
created: YYYY-MM-DD
baseline_commit: <full or short git hash of the pre-change state>
applied: pending           # date, filled in when the change is applied
applied_commits: pending   # hash(es) of the experiment commits, filled in at apply time
---

# Rollback Plan: <experiment title>

<!--
This file reverses the performance experiment described below.
It MUST exist before the experiment is applied.
WARNINGS:
- [List any irreversible aspects]
- [List any results-overwrite risks]
- [List any multi-file/atomic-revert requirements]
-->
```

### Plan Sections

Organize the body into exactly these sections:

```markdown
## Hypothesis
One falsifiable sentence: what change, what metric, expected direction.

## Change Inventory
Exact files + functions to be touched, one line each, with operation type
(kernel code / launch config / memory strategy / build flag / results schema).

## Baseline Snapshot
- baseline commit hash (must match front-matter)
- sweep points covered (N values): experiments are benchmarked across the
  spec §15 sweep, so record per-point numbers, not just the N=100 baseline point
- baseline timing numbers copied from the current results CSV — the median of
  the timed repetitions per sweep point (§17 methodology)
- the exact run configuration that produced them (flags, sweep list, seed, reps, warmup)
- the environment (GPU model, driver, CUDA version, compile flags)

CSV convention (the contract defined in `05_generate_cli_and_functionality.md`):
one row per timed repetition per (implementation, candidate count) pair; columns
`impl, candidates, run, h2d_ms, kernel1_ms, kernel2_ms, d2h_ms, total_ms, checksum`.
Warmup repetitions are never written; transfer fraction is derived by analysis,
not stored.

## Revert Procedure
Precondition checks, then exact `git revert` / `git restore` commands (or
inverse edits when git cannot express them), in REVERSE order of application.

## Re-Validation Procedure
Rebuild, correctness gate, baseline re-measurement, and the numeric
"within noise" criterion that defines a successful rollback.

## Warnings
Irreversible aspects, results-overwrite risks, coupled-value notes.
```

---

## 6 · Step-by-Step Process

### Step 1 – Analyze the Proposed Change

1. **Read** every file the experiment will touch, completely (**DO NOT APPLY ANY EDIT YET**)
2. **Identify** each operation and classify it (kernel code / launch config / memory strategy / build flag / results schema)
3. **Note** irreversible aspects and coupled values (block size ↔ shared-memory size ↔ blocks per candidate)
4. **Plan** the reversal strategy for each operation using the §3 guide

### Step 2 – Capture Baseline & Generate the Plan

1. **Verify** the working tree is clean and the pre-change state is committed (`git status --porcelain` empty); record the commit hash — this is the baseline commit
2. **Copy** baseline timings from the newest `results/baseline_*.csv` into the plan — the median per sweep point (§17), recording which N values the snapshot covers — together with the exact run configuration and environment that produced them
3. **Create** the directory: `mkdir -p ai_docs/experiments/NNN_short_name/` (next free `NNN`)
4. **Write** `rollback.md` with revert operations in **reverse order** (last applied edit reverted first), grouped by operation type
5. **Add** precondition checks (clean-tree check, baseline-commit-exists check) before every revert command
6. **Include** comments explaining any non-obvious inverse

### Step 3 – Add Safety Documentation

1. **Document** any operation that cannot be safely reversed (deletions, unrecorded flag sets)
2. **Warn** about results-overwrite risks and name the protected baseline CSV explicitly
3. **Suggest** manual intervention steps where git alone cannot restore state
4. **Recommend** committing the experiment as a single commit so `git revert` is atomic

### Step 4 – Validation

1. **Review** each revert command for correctness against the change inventory (every touched file has an inverse; nothing more, nothing less)
2. **Ensure** every destructive step is guarded by a precondition check (§4 safe patterns)
3. **Verify** the baseline commit hash actually exists: `git cat-file -e <hash>^{commit}`
4. **Check** the re-validation procedure is complete: clean rebuild, `--validate` PASS, baseline-config re-run, within-noise criterion stated numerically

🛑 **WAIT FOR USER CONFIRMATION** that the plan is approved before anyone applies the experiment. When the change is later applied, the applier MUST flip `status: planned` → `status: applied` and fill in `applied` / `applied_commits` — `experiment_rollback_workflow.md` depends on those lines.

---

## 7 · Communication Template

When generating a rollback plan, report using this format:

```
### Experiment Rollback Plan Analysis

**Change Analyzed**
- Experiment: `ai_docs/experiments/NNN_short_name/` (**NOT YET APPLIED**)
- Files/functions to be touched: [list]
- Operations found: [number] ([kernel code / launch config / memory strategy / build flag / results schema] counts)
- Complexity: [Simple/Medium/Complex]

**Generated Rollback Plan**
- Baseline commit: `<hash>` (verified to exist: YES/NO)
- Baseline timings captured from: `results/<file>.csv`
- Sweep points covered: [N values, e.g. 100 / 1,000 / 10,000 / 100,000]
- Safe git reverts: [number]
- Inverse edits (non-git): [number]
- Manual interventions needed: [number]
- Results-overwrite risk: [None/Low/Medium/High]

**Key Warnings**
- [List any critical warnings]
- [List any coupled values that must revert together]

**Next Steps**
1. Review `ai_docs/experiments/NNN_short_name/rollback.md`
2. Apply the experiment (flip status to "applied", record applied commits)
3. If the experiment regresses, execute the plan via `experiment_rollback_workflow.md`
```

---

## 8 · Example Usage

> The spec's optional pre-normalized-vectors optimization (§19) is the canonical example of an experiment that flows through this command — it would become, say, `002_prenormalized_vectors/` with exactly this plan structure. The worked example below uses the other classic: a reduction rewrite.

### Input (proposed experiment)

> Replace the shared-memory tree reduction in kernel 1 of `src/gpu_parallel.cu` (function `partial_reduce_kernel`) with a warp-shuffle reduction. Current code:

```cuda
sharedDot[threadIdx.x]  = dotTerm;
sharedNorm[threadIdx.x] = normTerm;
__syncthreads();

for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
        sharedDot[threadIdx.x]  += sharedDot[threadIdx.x + stride];
        sharedNorm[threadIdx.x] += sharedNorm[threadIdx.x + stride];
    }
    __syncthreads();
}
```

### Output (`ai_docs/experiments/001_warp_shuffle_reduction/rollback.md`)

```markdown
---
experiment: 001_warp_shuffle_reduction
status: planned
created: 2026-09-15
baseline_commit: a1b2c3d
applied: pending
applied_commits: pending
---

# Rollback Plan: Shared-Memory Tree → Warp-Shuffle Reduction

<!--
WARNINGS:
- Reduction-order change: post-change scores differ bitwise from baseline;
  correctness is judged by --validate tolerance (1e-5 relative), not bit equality.
- sharedDot and sharedNorm trees are replaced TOGETHER — revert atomically.
- results/baseline_20260912_143005.csv is the verification reference — never overwrite.
-->

## Hypothesis
Replacing the shared-memory tree reduction with warp-shuffle intrinsics
(`__shfl_down_sync`) will cut kernel 1 time vs the shared-memory tree by
reducing `__syncthreads()` barriers (8 → 1) and shared-memory traffic
(2 × 256 floats → 2 × 8 floats per block).

## Change Inventory
- `src/gpu_parallel.cu` · `partial_reduce_kernel` — kernel code: replace both
  tree reductions (dot + norm) with warp-shuffle reduction; shrink `__shared__`
  arrays from 256 to 8 floats each
- No header, launch-configuration, Makefile, or CSV-schema changes
- Launch geometry unchanged: grid = 6N blocks × 256 threads (6 blocks per
  candidate, 1,536 dimensions, one dimension per thread; 600 blocks at the
  N=100 baseline point, 600,000 at N=100,000)

## Baseline Snapshot
- Baseline commit: `a1b2c3d` ("gpu_parallel: baseline two-kernel implementation")
- Source CSV: `results/baseline_20260912_143005.csv` (DO NOT OVERWRITE)
- Sweep points covered: N ∈ {100, 1,000, 10,000, 100,000} (full §15 sweep)
- Run config: `./bin/vecsim --impl all --sweep 100,1000,10000,100000
  --runs 20 --warmup 3 --seed 42 --csv results/baseline_20260912_143005.csv`
- Environment: NVIDIA A100-SXM4-40GB · driver 560.35 · CUDA 12.4 ·
  `NVCCFLAGS = -O3 -arch=sm_80`

Baseline timings (median of 20 reps per point, CUDA-event kernel timing, §17):

    gpu_parallel  N=100      h2d 0.098 · k1 0.058 ± 0.004 · k2 0.012 · d2h 0.006 · total 0.154 ms · transfers 68%
                  N=1,000    h2d 0.520 · k1 0.079 · k2 0.013 · d2h 0.007 · total 0.619 ms · transfers 85%
                  N=10,000   h2d 4.90  · k1 0.410 · k2 0.020 · d2h 0.010 · total 5.34 ms  · transfers 92%
                  N=100,000  h2d 48.8  · k1 3.90  · k2 0.110 · d2h 0.050 · total 52.9 ms  · transfers 92%
    cpu_serial    N=100 → 0.062 ms · N=1,000 → 0.61 ms · N=10,000 → 6.1 ms · N=100,000 → 61.5 ms
    gpu_serial    N=100 → 41.8 ms · N=1,000 → 418 ms · capped at N ≤ 1,000 (documented per §15.1)

    Crossovers (§15.2): kernel-only between N=100 and N=1,000;
    end-to-end between N=1,000 and N=10,000.

## Revert Procedure
    # Preconditions — abort if either fails
    git status --porcelain                 # must print nothing
    git cat-file -e a1b2c3d^{commit}       # baseline must exist

    # If the experiment was committed (expected: one commit, see applied_commits):
    git revert --no-edit <applied_commit>

    # If the experiment is still uncommitted:
    git restore --source=a1b2c3d -- src/gpu_parallel.cu

## Re-Validation Procedure
    make clean && make                     # stale objects invalidate timings
    ./bin/vecsim --validate                # must PASS (1e-5 relative tolerance)

    # 👤 USER: re-run the baseline sweep configuration on the same GPU machine
    ./bin/vecsim --impl all --sweep 100,1000,10000,100000 \
        --runs 20 --warmup 3 --seed 42 \
        --csv results/rollback_check_$(date +%Y%m%d_%H%M%S).csv

    # Success criterion, per sweep point: gpu_parallel kernel1 median within
    # noise of the baseline median — within ±5% OR within 2σ of the baseline
    # reps at that N, whichever is larger (e.g., N=100: 0.058 ± 0.008 ms).
    # H2D/D2H should match closely too (no code path touches transfers).

## Warnings
- If timings do NOT return to baseline after a clean revert, suspect the
  environment (different GPU, clocks, contention) before the code — see
  `experiment_rollback_workflow.md` Step 5.
- At small N the timings are launch-jitter dominated (§17) — that is why the
  criterion uses medians and per-point noise bounds, not single runs.
- Delete only `results/exp001_warpshuffle_*.csv` on rollback; never
  `results/baseline_*.csv`.
```

---

## 9 · Ready Prompt (copy when instructing AI)

```
You are Experiment Rollback Planner.

### Task
Analyze the proposed performance-altering change (kernel rewrite,
launch-configuration change, memory-strategy change, or build-flag change)
and generate the corresponding rollback.md BEFORE the change is applied.

### Process
1. Read every file the experiment will touch (**DO NOT APPLY THE CHANGE**)
2. Create the directory: `ai_docs/experiments/NNN_short_name/` (auto-number, 3 digits)
3. Classify each operation and plan its exact inverse
4. Verify the working tree is clean; record the baseline commit hash
5. Copy baseline timings (median per sweep point, §17) + run config +
   environment from the newest results CSV, recording which N values it covers
6. Generate `rollback.md` with front-matter (status: planned), hypothesis,
   change inventory, baseline snapshot, revert procedure (reverse order,
   precondition checks first), and re-validation procedure
7. Include results-overwrite warnings and any manual-intervention notes

### Safety Rules
- 🛑 NEVER apply the optimization before the rollback plan file exists
- Always verify-before-revert: clean-tree check + baseline-commit-exists check
- Revert operations in reverse order; revert coupled values atomically
- Never overwrite baseline CSVs — all runs write new timestamped files
- Warn about irreversible operations; record original build flags verbatim
- State the "within noise" success criterion numerically, per sweep point

### Output Format
- Generate the complete rollback.md
- Use the communication template
- Explain any complex reversals
- Highlight results-overwrite risks
- Hand off execution to experiment_rollback_workflow.md
```

---

*Adapted for the CUDA Vector Similarity Benchmark from ShipKit templates (Brandon Hancock)*
*Template Version: 2.0 | Last Updated: 2026-09-15*
