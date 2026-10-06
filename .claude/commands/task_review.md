# Task Review Checklist (CUDA Vector Similarity Benchmark)

> **Note:** This checklist is tailored for the **CUDA Vector Similarity Benchmark**. All C++/CUDA code lives in `src/` with shared headers in `include/`, the Python analysis scripts live in `analysis/` (uv-managed), timing CSVs land in `results/`, and the built benchmark binary is `bin/vecsim` (default name `vecsim`, or as chosen in `docs/spec/project_name.md`). Path references throughout this document reflect this structure.

Use this checklist to verify implementation quality before marking a task complete. Run through each section systematically. Build/run commands execute on the machine where the project builds (the GPU box or cluster — see `setup_environment.md`).

---

## 1. Build Integrity

### 1.1 Clean Build With Zero Warnings
```bash
# Full rebuild, capturing every diagnostic
make clean && make 2>&1 | tee /tmp/build.log
grep -icE "warning|error" /tmp/build.log    # must print 0
```

**Check for:**
- [ ] `make clean && make` succeeds from scratch
- [ ] Zero compiler warnings with `-Wall -Wextra` on host code (`-Xcompiler "-Wall -Wextra"` through nvcc)
- [ ] No new warnings introduced relative to the pre-task build

### 1.2 Consistent Flags Across All Three Implementations
```makefile
# ❌ Bad - per-file drift makes the comparison unfair
gpu_serial.o:   NVCCFLAGS = -O0 -arch=sm_75
gpu_parallel.o: NVCCFLAGS = -O3 -arch=sm_89

# ✅ Good - one flag set shared by every implementation
NVCCFLAGS = -O3 -std=c++17 -arch=sm_75 -lineinfo -Xcompiler "-Wall -Wextra"
CXXFLAGS  = -O3 -std=c++17 -Wall -Wextra
```

**Check for:**
- [ ] Same `-O3` optimization level for cpu_serial, gpu_serial, and gpu_parallel
- [ ] Same `-arch=sm_XX` for both `.cu` files, matching the target GPU's compute capability
- [ ] Same C++ standard everywhere; `-lineinfo` present so sanitizer/debugger reports show file:line
- [ ] The task did not silently change any Makefile flag (diff the Makefile)

---

## 2. CUDA Error-Checking Coverage

### 2.1 Every API Call Through `CUDA_CHECK`
```cpp
// ❌ Bad - unchecked call; a failure here surfaces as garbage 200 lines later
cudaMalloc(&d_candidates, numCandidates * dims * sizeof(float));

// ✅ Good - every CUDA API call wrapped (macro in include/cuda_utils.h)
CUDA_CHECK(cudaMalloc(&d_candidates, numCandidates * dims * sizeof(float)));
CUDA_CHECK(cudaMemcpy(d_candidates, h_candidates, bytes, cudaMemcpyHostToDevice));
```

**Check for:**
- [ ] Every `cudaMalloc`, `cudaMemcpy`, `cudaFree`, `cudaEvent*`, `cudaDeviceSynchronize` call is wrapped
- [ ] The macro reports file, line, and `cudaGetErrorString(err)` before exiting
- [ ] No error result silently discarded or assigned to an unused variable

### 2.2 Post-Launch Checks After Every Kernel
```cpp
// ❌ Bad - kernel launches are asynchronous; errors vanish silently
cosineKernel1<<<grid, block>>>(d_query, d_candidates, d_scores, numCandidates, dims);

// ✅ Good - catch launch-configuration errors AND asynchronous execution errors
cosineKernel1<<<grid, block>>>(d_query, d_candidates, d_scores, numCandidates, dims);
CUDA_CHECK(cudaGetLastError());          // invalid launch config, bad arguments
CUDA_CHECK(cudaDeviceSynchronize());     // illegal memory access during execution
```

**Check for:**
- [ ] `cudaGetLastError()` checked immediately after every `<<<...>>>` launch
- [ ] A synchronization-based check follows before results are consumed
- [ ] **Both kernels** of the parallel implementation (kernel 1 AND kernel 2) have post-launch checks
- [ ] The GPU serial implementation has identical coverage

### 2.3 Grep Audit
```bash
# Any hit here is an unchecked CUDA API call - must be empty
grep -n "cudaMalloc\|cudaMemcpy\|cudaFree\|cudaEvent\|cudaDeviceSynchronize" src/*.cu | grep -v "CUDA_CHECK"
```

**Check for:**
- [ ] The audit grep returns nothing (definitions inside `cuda_utils.h` itself are the only exception)

---

## 3. Memory Correctness

### 3.1 Allocation/Free Pairing
```cpp
// ✅ Good - every cudaMalloc has exactly one matching cudaFree on every exit path,
//           INCLUDING the 6N-partials buffers that live between kernel 1 and kernel 2
CUDA_CHECK(cudaMalloc(&d_query,       dims * sizeof(float)));
CUDA_CHECK(cudaMalloc(&d_candidates,  (size_t)numCandidates * dims * sizeof(float)));
CUDA_CHECK(cudaMalloc(&d_partialDot,  6 * (size_t)numCandidates * sizeof(float)));  // §13.5
CUDA_CHECK(cudaMalloc(&d_partialNorm, 6 * (size_t)numCandidates * sizeof(float)));  // §13.5
CUDA_CHECK(cudaMalloc(&d_scores,      numCandidates * sizeof(float)));
// ... kernel 1 → partials → kernel 2 ...
CUDA_CHECK(cudaFree(d_query));
CUDA_CHECK(cudaFree(d_candidates));
CUDA_CHECK(cudaFree(d_partialDot));
CUDA_CHECK(cudaFree(d_partialNorm));
CUDA_CHECK(cudaFree(d_scores));
```

```bash
# Counts must match per file
grep -c "cudaMalloc" src/gpu_parallel.cu
grep -c "cudaFree"   src/gpu_parallel.cu
```

**Check for:**
- [ ] `cudaMalloc`/`cudaFree` counts match in each translation unit
- [ ] The **partials buffers (6N partial dots + 6N partial norms, i.e., 6N×2 floats)** are allocated once, sized from N, and freed — they are the kernel-1 → kernel-2 handoff in global memory (§13.5)
- [ ] cudaEvents are destroyed (`cudaEventDestroy`) after use
- [ ] Host buffers use `std::vector<float>` (or paired new[]/delete[]) — no host leaks
- [ ] Byte counts always include `sizeof(float)` — never raw element counts passed as bytes

### 3.2 Sanitizer Clean
```bash
# Zero errors, zero leaks required (quick --validate mode keeps this fast)
compute-sanitizer --tool memcheck ./bin/vecsim --validate
compute-sanitizer --tool memcheck --leak-check full ./bin/vecsim --validate
```

**Check for:**
- [ ] `compute-sanitizer` reports 0 errors
- [ ] Leak check reports no unreleased device allocations
- [ ] Run covers a code path that executes BOTH GPU implementations

---

## 4. Kernel Correctness

### 4.1 Grid Mapping & Bounds Guards (6 Blocks per Candidate, One Dimension per Thread)
```cpp
// ❌ Bad - treats the grid as one block per candidate; with a 6N-block grid this
//          misreads blockIdx.x as a candidate index and covers only dims 0-255
__global__ void cosineKernel1(const float* query, const float* candidates,
                              float* partialDot, float* partialNorm, int dims) {
    int cand = blockIdx.x;      // WRONG - the grid is 6N blocks, not N
    int dim  = threadIdx.x;     // WRONG - ignores which 256-dim chunk this block owns
    float q = query[dim];
    // ...
}

// ✅ Good - spec mapping (§5-§6): grid = 6N blocks × 256 threads, ONE dimension per
//          thread (1,536 = 6 × 256); out-of-range threads contribute zero instead of
//          early-returning, so every thread still reaches the reduction barriers
__global__ void cosineKernel1(const float* __restrict__ query,
                              const float* __restrict__ candidates,
                              float* __restrict__ partialDot,    // 6N entries
                              float* __restrict__ partialNorm,   // 6N entries
                              int numCandidates, int dims) {
    int candidateID = blockIdx.x / 6;                // which candidate this block serves
    int chunkID     = blockIdx.x % 6;                // which 256-dim segment of it
    int dim         = chunkID * 256 + threadIdx.x;   // ONE dimension per thread

    float dotTerm = 0.0f, normTerm = 0.0f;
    if (candidateID < numCandidates && dim < dims) { // guard by zeroing, not returning
        float q  = query[dim];
        float cv = candidates[(size_t)candidateID * dims + dim];
        dotTerm  = q * cv;
        normTerm = cv * cv;
    }
    // ... block-level shared-memory reduction below writes
    //     partialDot[blockIdx.x] / partialNorm[blockIdx.x] ...
}
```

**Check for:**
- [ ] Grid sized as **6N blocks** (`6 * numCandidates`) × 256 threads — 600 at the N=100 baseline, 600,000 at N=100,000
- [ ] Chunk arithmetic exact: `candidateID = blockIdx.x / 6`, `chunkID = blockIdx.x % 6`, `dim = chunkID * 256 + threadIdx.x` (spec §5–§6) — swapped `/`/`%` reads another candidate's dimensions
- [ ] Out-of-range threads contribute zero instead of early-returning past a barrier
- [ ] Candidate row offset computed with a widened type (`(size_t)candidateID * dims`) — no int overflow at N = 100,000 (153.6M elements)
- [ ] Kernel 2's grid covers **all N candidates** with its own bounds guard (`idx < numCandidates`)

### 4.2 `__syncthreads()` Correctness
```cpp
// ❌ Bad - barrier inside a divergent branch: threads that skip the branch
//          never reach it → deadlock/undefined behavior
for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
        sharedDot[threadIdx.x] += sharedDot[threadIdx.x + stride];
        __syncthreads();                       // WRONG
    }
}

// ✅ Good - every thread reaches the barrier between every reduction stage
sharedDot[threadIdx.x]  = dot;
sharedNorm[threadIdx.x] = cnorm;
__syncthreads();                               // all partials written before reducing

for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
        sharedDot[threadIdx.x]  += sharedDot[threadIdx.x + stride];
        sharedNorm[threadIdx.x] += sharedNorm[threadIdx.x + stride];
    }
    __syncthreads();                           // barrier OUTSIDE the divergent branch
}
```

```cpp
// ✅ Good - after the last barrier, thread 0 publishes this block's PARTIAL results
if (threadIdx.x == 0) {
    partialDot[blockIdx.x]  = sharedDot[0];    // 6 partials per candidate land in
    partialNorm[blockIdx.x] = sharedNorm[0];   // global memory for kernel 2 (§13.5)
}
```

**Check for:**
- [ ] No `__syncthreads()` inside a divergent branch (`if (threadIdx.x < ...)` bodies, early returns)
- [ ] A barrier separates the accumulation phase from the reduction, and every reduction stage from the next (8 halving stages for 256 threads, §8)
- [ ] Only thread 0 writes the block's partial dot/norm to the global partials buffers after the last barrier
- [ ] **Kernel 2** sums exactly each candidate's 6 partials (offset `candidateID * 6`) and computes the final cosine — the division happens ONLY in kernel 2 (§10)
- [ ] Query norm computed **once** and reused across all N candidates (§11) — never recomputed per candidate

### 4.3 Shared-Memory Sizing
```cpp
// ✅ Good - shared arrays sized to the block, consistently with the launch
constexpr int THREADS_PER_BLOCK    = 256;
constexpr int BLOCKS_PER_CANDIDATE = 6;      // 1,536 dims = 6 x 256
__shared__ float sharedDot[THREADS_PER_BLOCK];
__shared__ float sharedNorm[THREADS_PER_BLOCK];   // 2 x 256 x 4 B = 2 KiB per block (§13.4)
// launch: cosineKernel1<<<BLOCKS_PER_CANDIDATE * numCandidates, THREADS_PER_BLOCK>>>(...)
```

**Check for:**
- [ ] Shared array length equals the launched `blockDim.x` (one constant used in both places)
- [ ] Reduction assumes a power-of-two block size only if the block size IS a power of two
- [ ] If `extern __shared__` is used, the launch's third parameter supplies the right byte count

---

## 5. Numerical Parity

### 5.1 Three Implementations vs CPU Reference
```bash
./bin/vecsim --validate
# Expected: per-candidate scores from GPU serial and GPU parallel each within
# 1e-5 RELATIVE tolerance of the CPU serial reference, with a PASS/FAIL summary
```

**Check for:**
- [ ] All three implementations agree with the CPU reference within **1e-5 relative** tolerance for every candidate (tolerance documented before performance is interpreted, §18)
- [ ] **Parity holds at every sweep point** the run covers — N ∈ {100, 1,000, 10,000, 100,000} — not just the N=100 baseline
- [ ] Validation reports the worst-case candidate and its error, not just PASS
- [ ] Any tolerance change is documented and justified (it is part of the experiment's contract)

### 5.2 Identical Seeded Inputs
```cpp
// ❌ Bad - each implementation generates its own random data
// ✅ Good - one seeded generation, shared by all three implementations
std::vector<float> query      = generate_query(seed, dims);
std::vector<float> candidates = generate_candidates(seed, numCandidates, dims);
// cpu_serial, gpu_serial, gpu_parallel all consume THESE buffers
```

**Check for:**
- [ ] Data generated once per run from the CLI-controlled seed (`--seed`)
- [ ] No implementation re-generates or mutates the shared input
- [ ] The same seed reproduces the same scores across runs and machines

### 5.3 Relative, Not Bitwise, Comparison
```cpp
// ❌ Bad - parallel reductions reorder FP32 additions; bitwise equality is impossible by design
if (gpuScore != cpuScore) fail();

// ✅ Good - relative tolerance with a small absolute floor for near-zero scores
float denom = std::max(std::fabs(cpuScore), 1e-12f);
bool ok = std::fabs(gpuScore - cpuScore) / denom < 1e-5f;
```

**Check for:**
- [ ] Comparison is relative (with a near-zero floor), never `==`
- [ ] The comparison logic lives in `include/validation.h` and is used by every code path

---

## 6. Timing Methodology

### 6.1 Warmup, Repetitions, and Median
**Check for:**
- [ ] A documented number of warmup runs executes before timing (first-touch/context costs excluded)
- [ ] At least 5 timed repetitions per implementation per sweep point, all recorded
- [ ] The reported statistic is the **median** of the repetitions (spec §17) — single-run GPU timings at small N are dominated by launch jitter
- [ ] Warmup runs are excluded from every reported statistic

### 6.2 cudaEvent Timing for Kernel Time
```cpp
// ✅ Good - events bracket ONLY the kernel; sync on the stop event before reading
cudaEvent_t start, stop;
CUDA_CHECK(cudaEventCreate(&start));
CUDA_CHECK(cudaEventCreate(&stop));

CUDA_CHECK(cudaEventRecord(start));
cosineKernel1<<<grid, block>>>(d_query, d_candidates, d_scores, numCandidates, dims);
CUDA_CHECK(cudaEventRecord(stop));
CUDA_CHECK(cudaEventSynchronize(stop));

float kernel1_ms = 0.0f;
CUDA_CHECK(cudaEventElapsedTime(&kernel1_ms, start, stop));
// ... a second event pair brackets kernel 2 the same way → kernel2_ms ...
CUDA_CHECK(cudaEventDestroy(start));
CUDA_CHECK(cudaEventDestroy(stop));
```

**Check for:**
- [ ] Kernel time measured with cudaEvents, not host clocks
- [ ] `cudaEventSynchronize(stop)` called before `cudaEventElapsedTime`
- [ ] Events bracket only the kernel — no H2D/D2H copies inside the event pair
- [ ] **Kernel 1 and kernel 2 each get their own event pair** — their times are recorded separately (spec §17), never lumped into one "kernel time"

### 6.3 Synchronize Before Stopping Host Timers
```cpp
// ❌ Bad - launch returns immediately; this measures launch overhead, not the kernel
auto t0 = std::chrono::steady_clock::now();
cosineKernel1<<<grid, block>>>(...);
auto t1 = std::chrono::steady_clock::now();          // WRONG - nothing has finished

// ✅ Good - device work is complete before the host timer stops
auto t0 = std::chrono::steady_clock::now();
cosineKernel1<<<grid, block>>>(...);
CUDA_CHECK(cudaDeviceSynchronize());
auto t1 = std::chrono::steady_clock::now();
```

**Check for:**
- [ ] Every host-timed region containing GPU work synchronizes before the stop timestamp
- [ ] End-to-end GPU time includes H2D + kernel 1 + kernel 2 + D2H, consistently defined across runs

### 6.4 H2D / Kernel-1 / Kernel-2 / D2H / Total Split
**Check for:**
- [ ] Host-to-device transfer, **kernel 1**, **kernel 2**, device-to-host transfer, and end-to-end total are measured separately **at every sweep point** (spec §17)
- [ ] **Transfer fraction** (share of end-to-end time spent in transfers) computed and recorded per N
- [ ] The components approximately sum to the total (discrepancies explained)
- [ ] CPU serial uses the same repetition/median scheme so comparisons are like-for-like
- [ ] Derived metrics computed from these measurements: comparisons/sec, speedup vs CPU serial and vs GPU serial, and **both crossover points** — kernel-only and end-to-end (§15.2)

---

## 7. Reproducibility

### 7.1 Seed Control
**Check for:**
- [ ] `--seed` CLI flag controls data generation, with a documented default
- [ ] The same seed → identical inputs → identical scores (within FP determinism on one machine)

### 7.2 Configuration Echoed Into Results
```
# ✅ Good - every results file self-describes the run
# gpu: RTX 4090 (sm_89), driver 550.54, toolkit 12.4
# seed: 42, dims: 1536, sweep: 100,1000,10000,100000, reps: 10, warmup: 2
```

**Check for:**
- [ ] GPU model, driver, toolkit version, seed, sizes, repetition counts recorded with the results
- [ ] Build flags (or a build identifier) captured so numbers can be traced to a binary

### 7.3 CSV Completeness
**Check for:**
- [ ] One row per (implementation, N, repetition) with: impl, candidates (N), run index, seed, h2d_ms, kernel1_ms, kernel2_ms, d2h_ms, total_ms, comparisons/sec
- [ ] CPU-serial rows leave GPU-only columns empty by a documented convention — no other blank or placeholder cells; units in the header
- [ ] If GPU serial was capped at large N (§15.1), the cap is documented in the results, not left as silent gaps
- [ ] CSVs land in `results/` where `analysis/` scripts expect them

---

## 8. Analysis Scripts (analysis/)

### 8.1 Lint and Type-Check Clean
```bash
# From analysis/
uv run ruff check .      # 0 errors
uv run mypy .            # 0 errors
```

**Check for:**
- [ ] `uv run ruff check` passes with 0 errors
- [ ] `uv run mypy .` passes with 0 errors
- [ ] Modern annotation syntax (`dict[str, float]`, `X | None`) throughout

### 8.2 No `Any` Types
```python
# ❌ Bad - avoid Any
def load_results(path) -> Any: ...

# ✅ Good - real analysis-stack types
from pathlib import Path
import pandas as pd
from matplotlib.figure import Figure

def load_results(path: Path) -> pd.DataFrame: ...
def plot_speedup(df: pd.DataFrame, output: Path) -> Figure: ...
```

**Check for:**
- [ ] `grep -rn ": Any\|-> Any\|Any]" analysis/ --include="*.py"` returns nothing
- [ ] pandas/matplotlib/pathlib/dataclass types used instead of `Any`

### 8.3 Plots Regenerate From CSVs
```bash
# From analysis/
uv run python plot_results.py    # reads results/*.csv, rewrites report figures
uv run python analyze.py         # reproduces summary tables
```

**Check for:**
- [ ] Scripts run cleanly against the current `results/` CSVs with no manual editing
- [ ] Figures/tables derive entirely from the CSVs — no numbers typed into the scripts
- [ ] Sweep figures regenerate: **log-log time-vs-N**, **speedup-vs-N** (both crossover definitions), and the two crossover annotations (§15.2, §17)
- [ ] Styling comes from `analysis/benchmark.mplstyle`, not inline overrides

---

## 9. Code Quality

### 9.1 No TODO/FIXME in Completed Work
```bash
grep -rn "TODO\|FIXME\|XXX\|HACK" src/ include/ analysis/ --include="*.cu" --include="*.cpp" --include="*.h" --include="*.py"
```

**Check for:**
- [ ] No leftover markers in the changed files (open questions become tasks in `docs/tasks/`, not comments)

### 9.2 No Stray Debug Output
```cpp
// ❌ Bad - printf inside a TIMED kernel: skews every measurement it touches
__global__ void cosineKernel1(...) {
    printf("thread %d\n", threadIdx.x);   // remove before measuring
}

// ✅ OK - the final results table printed once from main.cpp
```

**Check for:**
- [ ] `grep -n "printf(" src/*.cu` shows no device-side prints
- [ ] No per-iteration prints inside timing loops; intentional output (results table, validation summary) only

### 9.3 No Commented-Out Code
```cpp
// ❌ Bad - dead code
// cosineKernelOld<<<grid, block>>>(...);

// ✅ Good - remove it entirely, git has history
```

### 9.4 Consistent Naming
- **Files:** snake_case (`gpu_parallel.cu`, `cuda_utils.h`, `plot_results.py`)
- **Functions/kernels:** one convention project-wide (e.g., `cosine_kernel` or `cosineKernel` — never mixed)
- **Constants:** SCREAMING_SNAKE_CASE (`THREADS_PER_BLOCK`, `DEFAULT_SEED`)
- **Device pointers:** `d_` prefix; host buffers `h_` prefix where ambiguity exists
- **Types/structs:** PascalCase (`TimingResult`, `RunRecord`)
- **Python:** snake_case functions/variables, PascalCase dataclasses

**Check for:**
- [ ] New code follows the existing conventions; no convention drift introduced

---

## 10. Docs & Results

### 10.1 Results Regenerated After Changes
**Check for:**
- [ ] If any timed code path changed, `results/` CSVs were re-collected (👤 USER runs full sweeps — machine-state consistency and cluster etiquette; AI runs at most a quick single-run sanity check)
- [ ] Figures and tables in `docs/paper/` regenerated from the fresh CSVs (`analysis/` scripts, Section 8.3)
- [ ] Stale numbers do not survive anywhere (report text, README examples)

### 10.2 Docs Current
**Check for:**
- [ ] README build/run instructions match the actual Makefile targets and CLI flags
- [ ] `docs/paper/report.md` narrative matches the regenerated figures (both §16 hypotheses framed: parallel decomposition delivers the win, AND the CPU wins below a measurable crossover N)
- [ ] Any design deviation from the spec is noted where the spec is referenced

---

## 11. Repo Hygiene

### 11.1 No Build Artifacts Committed
```bash
git status --porcelain | grep -E "\.o$|^\?\?* bin/|__pycache__" && echo "ARTIFACTS FOUND" || echo "clean"
```

**Check for:**
- [ ] No `.o` files, `bin/` binaries, or `__pycache__/` directories tracked or staged
- [ ] No sanitizer/profiler log files accidentally added

### 11.2 .gitignore Honored
**Check for:**
- [ ] `.gitignore` covers `bin/`, `*.o`, `__pycache__/`, `.venv/`
- [ ] Intentional outputs (results CSVs, report figures) follow the project's documented policy on committing them

---

## 12. Final Verification

Before marking complete, verify:

**Commands (run on the GPU build machine, from the project root):**
```bash
make clean && make                                            # zero warnings
./bin/vecsim --validate                                       # parity within 1e-5 relative
compute-sanitizer --tool memcheck ./bin/vecsim --validate     # zero errors, zero leaks
grep -n  "cudaMalloc\|cudaMemcpy\|cudaFree" src/*.cu | grep -v CUDA_CHECK    # must be empty
grep -rn "TODO\|FIXME" src/ include/                          # must be empty
git status --porcelain | grep -E "\.o$|^\?\?* bin/"           # must be empty
```

```bash
# From analysis/ (safe to run anywhere, including this macOS machine):
uv run ruff check .                                           # 0 errors
uv run mypy .                                                 # 0 errors
grep -rn ": Any\|-> Any\|Any]" . --include="*.py"             # must be empty
uv run python plot_results.py && uv run python analyze.py     # figures/tables regenerate
```

```bash
# 👤 USER-run only (never the AI): full candidate-count sweep runs
# (N ∈ {100, 1,000, 10,000, 100,000}) / cluster submission,
# required only if a timed code path changed
```

**C++/CUDA (src/, include/):**
- [ ] Clean build, zero warnings, consistent `-O3`/`-arch` across all three implementations
- [ ] Every CUDA API call `CUDA_CHECK`-wrapped; post-launch checks after both kernels (and GPU serial)
- [ ] `cudaMalloc`/`cudaFree` paired — including the 6N-partials buffers; sanitizer clean
- [ ] 6N-block grid mapping correct (`candidateID = blockIdx.x / 6`, `chunkID = blockIdx.x % 6`, `dim = chunkID*256 + threadIdx.x`); barriers outside divergent branches; shared memory sized to the block; kernel 2 covers all N; query norm computed once (§11)
- [ ] All three implementations within 1e-5 relative of the CPU reference on identical seeded inputs, at every sweep point
- [ ] Warmup + median of ≥ 5 reps; cudaEvent timing per kernel; sync before every host-timer stop; H2D/kernel-1/kernel-2/D2H/total + transfer fraction recorded per sweep point (§17)

**Python (analysis/):**
- [ ] ruff and mypy pass with 0 errors
- [ ] No `Any` types introduced
- [ ] Plots and tables regenerate from the `results/` CSVs (including time-vs-N and crossover figures)
- [ ] Modern Python syntax used (`dict`, `list`, `|` union), pathlib for all file locations

**Both:**
- [ ] No TODOs, commented-out code, or stray debug output
- [ ] Results/figures/docs regenerated and current
- [ ] No build artifacts committed

---

## Quick Reference: Common Mistakes

| Mistake | Fix |
|---------|-----|
| Timed kernel without synchronizing before stopping the host timer | Use a cudaEvent pair, or `cudaDeviceSynchronize()` before the stop timestamp |
| Unchecked CUDA API call | Wrap every call in `CUDA_CHECK(...)` |
| Kernel launch errors silently swallowed | `CUDA_CHECK(cudaGetLastError())` + sync check after every `<<<...>>>` |
| `__syncthreads()` inside `if (threadIdx.x < stride)` | Move the barrier outside the divergent branch, one per reduction stage |
| Wrong chunk arithmetic (`/`/`%` swapped, or `dim = candidateID * 256 + threadIdx.x`) | Reads another candidate's dims — use `candidateID = blockIdx.x / 6; chunkID = blockIdx.x % 6; dim = chunkID * 256 + threadIdx.x` (§5–§6) |
| Grid sized as N blocks instead of 6N | Launch kernel 1 with `6 * numCandidates` blocks × 256 threads — one dimension per thread |
| Kernel 2's grid doesn't cover all N candidates | Size its grid from N with an `idx < numCandidates` guard — silent missing scores otherwise |
| Query norm recomputed for every candidate | Compute it once and reuse across all N candidates (§11) |
| Expecting bit-identical GPU vs CPU scores | Compare with 1e-5 **relative** tolerance — reductions reorder FP32 adds |
| Each implementation generates its own random data | One seeded generation shared by all three implementations |
| First timed run includes warmup/context-creation cost | Discard warmup run(s), then report the median of ≥ 5 repetitions (§17) |
| Shared array length ≠ `blockDim.x` | One `THREADS_PER_BLOCK` constant used in both declaration and launch |
| Only total time recorded for GPU runs | Record H2D / kernel-1 / kernel-2 / D2H / total + transfer fraction separately, per sweep point (spec §17) |
| Debug `printf` left inside a timed kernel | Remove it before measuring — it skews every recorded time |
| `cudaMalloc` without matching `cudaFree` | Pair every allocation — including the 6N-partials buffers; verify with `compute-sanitizer --leak-check full` |
| Element count passed where bytes expected | Always `count * sizeof(float)` in cudaMalloc/cudaMemcpy |
| `Any` type in analysis scripts | Use `pd.DataFrame`, `Figure`/`Axes`, `Path`, or a `@dataclass` run record |

---

*Template Version: 2.0 | Last Updated: 2026-09-15*

*Adapted for the CUDA Vector Similarity Benchmark from ShipKit templates (Brandon Hancock)*
