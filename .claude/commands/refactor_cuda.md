---
description: Systematically analyze and refactor C++/CUDA benchmark code — extract kernels into their own translation units, centralize error checking and constants, and keep the shared timing harness identical across all three implementations, without changing measured behavior
---

# CUDA Refactoring Workflow

> **Instructions:** This command performs a structure-only refactor of the benchmark code. Refactoring here is **performance-neutral by definition**: the binary must produce the same scores, the same validation result, and (within noise) the same timings before and after. If a change would alter measured behavior, it is an optimization, not a refactor — route it to `improve_performance.md` instead.

**Prime directive:** move code, never change what it computes or how it is measured.

---

## Step 1: Analyze the Target Code 🤖 AI TASK

1. Identify the refactor targets (user-specified files, or default to `src/` + `include/` + `Makefile`).
2. Read every target file **completely** before proposing anything.
3. Build a findings table of structural smells:

| # | Smell | What to look for | Typical evidence |
|---|-------|------------------|------------------|
| 1 | **Monolithic `main.cpp` mixing concerns** | Argument parsing, data generation, device allocation, kernel launches, timing, CSV output all in one file | One 500+ line `main()` with phase comments instead of functions |
| 2 | **Repeated timing boilerplate** | Each implementation carries its own copy of event creation / warmup / repetition loop / stat aggregation | Three near-identical `cudaEventCreate` blocks that can drift apart |
| 3 | **Unchecked CUDA calls** | Raw `cudaMalloc` / `cudaMemcpy` / launches with no `CUDA_CHECK(...)`, no post-launch `cudaGetLastError()` + `cudaDeviceSynchronize()` check | Silent failures that surface as wrong scores later |
| 4 | **Magic numbers** | Literal `1536`, `6`, `256` for dimensions, blocks-per-candidate, block size — or a hardcoded candidate count where the runtime sweep parameter N belongs | The same literal repeated in host code, kernels, and validation |
| 5 | **Host/device entanglement** | Kernel definitions living next to unrelated host orchestration; device code compiled inside the main translation unit | `__global__` functions in the same file as CSV writing |
| 6 | **Fragile cleanup paths** | `cudaFree` missing on early-error returns; frees scattered and easy to skip | Leaks reported by `compute-sanitizer` (👤 USER-run) |

4. Report findings as: **File | Smell # | Evidence (file:line) | Proposed destination**.
5. Capture the pre-refactor reference (🤖 AI may run): build the current code, record `--validate` status and ONE quick single-run sanity timing — Step 5 compares against these.

---

## Step 2: Propose the Refactoring Plan 🤖 AI TASK

Present ONE plan covering all findings, mapped onto the project layout (`src/`, `include/`), with before/after snippets for each move. Standard moves:

### 2a. Extract kernels into their own `.cu` files

**Before** (both kernels buried in `src/main.cpp`):

```cpp
// src/main.cpp — device code tangled with orchestration
__global__ void partials_kernel(const float* q, const float* c,
                                float* partialDot, float* partialNorm) { /* ... */ }
__global__ void finalize_kernel(const float* partialDot, const float* partialNorm,
                                float* scores, int n, float queryNorm) { /* ... */ }

int main(int argc, char** argv) {
    // ...parsing, data gen, timing, launches, CSV output...
}
```

**After** (one implementation per translation unit, declared in a shared header). Note the GPU-parallel implementation is a TWO-kernel pipeline (spec §8–§10): kernel 1 computes per-thread products and the block-level shared-memory tree reduction; kernel 2 does the cross-block reduction and the final cosine. Both kernels and their launch wrapper live together in `src/gpu_parallel.cu`:

```cpp
// include/kernels.h — shared declarations (N is a runtime sweep parameter)
void run_gpu_parallel(const float* h_query, const float* h_candidates,
                      float* h_scores, int n_candidates);

// src/gpu_parallel.cu — kernel 1 (partials), kernel 2 (finalize), launch wrapper
__global__ void partials_kernel(const float* __restrict__ q,
                                const float* __restrict__ c,
                                float* __restrict__ partialDot,
                                float* __restrict__ partialNorm) { /* unchanged body */ }
```

### 2b. Adopt `CUDA_CHECK` everywhere

**Before:**

```cpp
cudaMalloc(&d_candidates, 100 * 1536 * sizeof(float));            // unchecked + magic numbers + hardcoded N
partials_kernel<<<600, 256>>>(d_query, d_candidates, d_pdot, d_pnorm);  // launch never verified
```

**After:**

```cpp
CUDA_CHECK(cudaMalloc(&d_candidates,                              // include/cuda_utils.h
                      static_cast<size_t>(n) * kDims * sizeof(float)));
partials_kernel<<<n * kBlocksPerCandidate, kBlockSize>>>(         // grid = 6N blocks
    d_query, d_candidates, d_pdot, d_pnorm);
CUDA_CHECK(cudaGetLastError());          // launch-configuration errors
CUDA_CHECK(cudaDeviceSynchronize());     // asynchronous execution errors
```

The same treatment applies to kernel 2 and to the 6N-element partials buffers (`d_pdot`, `d_pnorm`) that carry block-level results through global memory between the kernels (spec §13.5) — they are device allocations like any other and every one of their `cudaMalloc` / `cudaMemcpy` / `cudaFree` calls goes through `CUDA_CHECK`.

### 2c. Constants in one header

```cpp
// include/benchmark_constants.h — the ONLY place these numbers live
constexpr int kDims              = 1536;  // dimensions per embedding vector (matches the embedding size)
constexpr int kBlockSize         = 256;   // threads per block (GPU parallel, kernel 1)
constexpr int kBlocksPerCandidate = kDims / kBlockSize;   // = 6 contiguous 256-dim segments
// The candidate count N is NOT a constant: it is a runtime CLI parameter,
// swept over {100, 1,000, 10,000, 100,000} (spec §15). Grid size = N * kBlocksPerCandidate.
```

Every literal `1536` / `6` / `256` in host code, kernels, and validation is replaced by these names, and every hardcoded candidate count by the runtime N. The spec's index arithmetic stays exactly as written (§6): `candidateID = blockIdx.x / kBlocksPerCandidate; chunkID = blockIdx.x % kBlocksPerCandidate; dim = chunkID * kBlockSize + threadIdx.x` — one dimension per thread.

### 2d. RAII-or-single-exit-path cleanup for device allocations

**Option A — RAII wrapper** (preferred for new host code):

```cpp
// include/cuda_utils.h
struct DeviceBuffer {
    float* ptr = nullptr;
    explicit DeviceBuffer(size_t n) { CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(float))); }
    ~DeviceBuffer() { cudaFree(ptr); }               // destructor must not throw
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};
```

**Option B — single exit path** (acceptable for C-style code): all `cudaFree` calls collected under one `cleanup:` label that every return path reaches. Never a mix of both styles in one function.

Whichever style is chosen, the memory-ownership story must cover EVERY device allocation the GPU-parallel pipeline makes: the query, the N×`kDims` candidate matrix, the scores — and the two 6N-element partials buffers (partial dots and partial norms) that live in global memory between kernel 1 and kernel 2 (spec §13.5). The partials buffers are the ones most often leaked, because they belong to neither kernel alone.

### 2e. Separate the timing harness from the implementations

Move warmup, the ≥ 5 median-reported repetitions, cudaEvent kernel timing, and the H2D / kernel-1 / kernel-2 / D2H / end-to-end phase splits (plus the derived transfer fraction, spec §17) into `include/timing.h` so that **all three implementations are timed by the exact same code path at every sweep point**. An implementation receives the harness; it never owns a private copy of it. This is what keeps cross-implementation comparisons — and the crossover analysis built on them (spec §15) — honest.

### Plan format

For each move: **What moves | From → To | Why | Risk (what could change behavior) | How we verify it didn't**.

---

## Step 3: Approval Gate 🛑 WAIT FOR USER CONFIRMATION

Present the plan and STOP.

- ✅ Does the plan match the layout you want (`src/` + `include/` split)?
- ✅ Any file you want left untouched (e.g., mid-experiment code)?
- ✅ Comfortable with RAII vs single-exit for cleanup?

**Do not edit any file until the user explicitly approves.**

**Large-refactor escalation:** If the plan touches all three implementations plus the harness, or spans more than ~3 modules, offer to create a numbered task document in `ai_docs/tasks/` using `task_template.md` so the refactor gets phased execution, its own checklists, and review gates. Analysis-script refactors (`analysis/`) route to `python_task_template.md` instead.

---

## Step 4: Apply Incrementally 🤖 AI TASK

**⚠️ ONLY AFTER USER APPROVAL**

1. **One module at a time.** Complete a single move (e.g., extract `gpu_serial.cu`) before starting the next.
2. **Rebuild after each move:** `make` (quick compile check — AI may run this). Fix breakage immediately; never stack a second move on a broken build.
3. **Keep moves mechanical.** Copy bodies verbatim; only names, includes, and file boundaries change. Resist "while I'm here" edits — log improvement ideas for a follow-up task instead.
4. **Update the `Makefile` with each move** so every new `.cu`/`.cpp` compiles with the SAME flags as the rest (`-O3`, same `-arch=sm_XX`). A new translation unit silently picking up different flags corrupts the benchmark.
5. Keep increments commit-sized, with messages like `refactor: extract gpu_parallel kernel into src/gpu_parallel.cu (no behavior change)`.

---

## Step 5: Re-Validate 🤖 AI TASK (sweep is 👤 USER)

1. **Full clean rebuild:** `make clean && make` — zero errors, no new warnings.
2. **Numerical parity:** run the benchmark binary (default `vecsim`, or as chosen in `ai_docs/prep/project_name.md`) in quick validate mode:

   ```bash
   ./bin/vecsim --validate
   ```

   All three implementations must PASS against the CPU reference within 1e-5 relative — identical to before the refactor. Any parity change means the refactor altered computation: stop and find the accidental edit.
3. **Timing neutrality:** run ONE quick single-run sanity timing (AI may run this) and compare against the pre-refactor sanity number captured in Step 1. Refactoring must be performance-neutral unless the user stated otherwise. **If timings shift beyond run-to-run noise, FLAG IT prominently** — likely causes: flags diverged for a new translation unit, an inlining boundary changed, or timed regions moved. Do not hand-wave it away.
4. **Confirmation sweep:** the full benchmark sweep to regenerate `results/` CSVs is 👤 USER-run on the GPU machine (machine-state consistency and cluster etiquette). List the exact commands for the user.
5. **Self-check the diff:** flags identical across all three implementations; CSV schema unchanged; CLI flags unchanged; no bounds guard or `__syncthreads()` moved.

---

## Refactoring Anti-Patterns ❌ NEVER DO THESE

- **❌ Changing algorithms while moving code** — "extracted the kernel and also improved the loop" is two changes; the second one invalidates the first one's safety.
- **❌ Reordering FP accumulation and calling it a no-op** — restructuring a reduction or splitting an accumulator changes floating-point results. It may still pass tolerance, but it must be declared, validated, and reviewed — never smuggled into a refactor.
- **❌ Breaking flag consistency** — adding a `.cu` file to the Makefile with different `-O3`/`-arch=sm_XX` flags than its siblings quietly biases every comparison.
- **❌ Shrinking or growing a timed region while relocating code** — moving an allocation or copy across a timing boundary changes what H2D / kernel-1 / kernel-2 / D2H mean for one implementation only, and silently shifts the measured crossover points.
- **❌ "Fixing" the intentionally naive GPU-serial implementation** — its 1 block × 1 thread design is the experimental control (spec §14; hypotheses §16); tidying its structure is fine, touching its algorithm is not.
- **❌ Renaming CLI flags or CSV columns mid-refactor** — interface changes ripple into `analysis/` scripts and docs; do them as their own coordinated change.
- **❌ Deleting index guards as "cleanup"** — kernel 2's `cand < n` coverage guard and kernel 1's index arithmetic checks look redundant right up until a launch configuration or sweep point changes.

---

## Post-Refactor Quality Checklist ✅

- [ ] `make clean && make` passes; no new warnings
- [ ] `--validate` PASS for all three implementations (1e-5 relative, unchanged)
- [ ] Quick sanity timing within noise of pre-refactor baseline — or the shift is flagged and explained
- [ ] Every CUDA API call goes through `CUDA_CHECK(...)`; every launch followed by `cudaGetLastError()` + `cudaDeviceSynchronize()` check
- [ ] Every `cudaMalloc` paired with `cudaFree` — including the 6N partial-dot/partial-norm buffers between the two kernels (RAII or single exit path)
- [ ] All dimension/blocks-per-candidate/block-size literals replaced by `benchmark_constants.h` names; candidate count N stays a runtime sweep parameter
- [ ] Both GPU-parallel kernels live in `src/gpu_parallel.cu` with declarations in `include/`
- [ ] One shared timing harness times all three implementations identically (H2D / kernel-1 / kernel-2 / D2H / end-to-end + transfer fraction, per sweep point)
- [ ] Identical compile flags across all three implementations
- [ ] No dead code left behind by the moves (empty stubs, orphaned declarations, unused includes)
- [ ] 👤 USER notified of the exact commands for the confirmation sweep

---

_Template Version: 2.0_
_Last Updated: 2026-09-15_

*Adapted for the CUDA Vector Similarity Benchmark from ShipKit templates (Brandon Hancock)*
