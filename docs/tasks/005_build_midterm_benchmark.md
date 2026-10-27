# Task 005 – Build the midterm benchmark

**Complexity:** 🔴 COMPLEX (sections 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 13, 14, 15, 18 of `task_template.md`; 5, 12, 16, 17 are followed as workflow, not repeated here)
**Created:** 2026-10-04
**Status:** In progress since 2026-10-04. The source for phases 1 to 3 and the job scripts (Task 4.2) is written, **builds on JARVIS with zero warnings and validates on a real H100** (2026-10-05, commit `867e339`, job 1193398: 64 checks, none failed; `compute-sanitizer` clean). Not yet done: the two validation changes from Task 004's review, a read-through of the three measurement job scripts, the Python readers (Task 4.1), and the author's jobs C1 and C2. **Job C0 ran on 2026-10-11** (job 1198738, commit `92243be`: 64 checks, none failed; placement local; calibration and pilot complete; see section 19). Start at [section 19](#19-handover-state-on-2026-10-04-and-how-to-continue). Validate-only job deviation authorized, see section 2
**Spec baseline:** `docs/spec/spec_v1.md` (commit `c38324a`); this task implements spec v2 from Task 003
**Roadmap phase:** roadmap not yet generated; covers what would be phases 0 to 4
**Cluster baseline:** `docs/jarvis/09_verified_environment.md` (probe 2026-09-29, smoke jobs 1187652 and 1187770)
**Decision record:** `docs/research/2026-10-04_midterm_debate/50_approved_plan.md`, `40_verdict.md` (M3, M5, M7)
**Depends on:** Task 003 (names, CSV schema, quantizer); Task 004 supplies the golden code sample, the ε and the window widths

---

## 1. Task Overview

### Task Title

**Title:** Build the midterm benchmark: fair CPU baseline, warp-per-candidate GPU scan in FP32 and int8, two-stage rescoring, four-GPU shard scan, and the spec's tree kernel as an ablation rung

### Goal Statement

**Goal:** After this task one binary, `bin/vecsim`, can run every arm of spec v2 on JARVIS, time
each phase separately, calibrate the three constants the bytes model needs inside the same binary,
and write one CSV row per timed repetition. Three job scripts exist for you to submit (C0, C1, C2).
Nothing in this task produces a number for the paper; it produces the instrument.

---

## 2. Strategic Analysis

The arms, sweep and protocol were decided in the approved plan. Two points still need a decision.

**🚨 Deviation from "Who runs what" (authorized by the author, 2026-10-04, this task only).**
`CLAUDE.md` reserves every `sbatch` for you. Debugging a kernel through you would cost a round trip
of an hour or more each time, out of a 20-hour budget. You authorized Claude to submit **one kind
of job: `jobs/validate.sbatch`**, at most five minutes on one GPU, running `--validate` and
`compute-sanitizer` only. Its timings are discarded and never reach `results/` or the paper. C0,
C1 and C2 stay yours, as does anything whose numbers are quoted. This follows the pattern Task 002
set and does not extend to any other task.

**What the unit-norm assumption buys.** Real embeddings are unit-norm, so cosine equals the dot
product. The FP32 arm still computes the candidate norm (it reads the same bytes once and keeps
v1's definition of cosine); the int8 arm estimates the dot product only, which is what the error
bound is stated for. Both are documented in the run header.

---

## 3. Project Analysis & Current State

No `src/`, `include/`, `Makefile`, `jobs/` or `results/` exists. The smoke test is the only
compiled code, and three of its pieces are lifted rather than rewritten:

| Reused from | What | Goes to |
|---|---|---|
| `smoke/hello_gpu.cu:25` | `CUDA_CHECK` macro | `include/cuda_utils.h` |
| `smoke/hello_gpu.cu:167-199`, `238-261` | empty-kernel launch timing; one event pair per phase with `cudaEventSynchronize` | `include/timing.h`, `--calibrate` |
| `smoke/hello_gpu.sbatch` | provenance and telemetry block, `Cpus_allowed_list` logging | `jobs/*.sbatch` |

Known from the smoke jobs and still to be respected: `--gres-flags=enforce-binding` is a no-op on
JARVIS, both jobs received cores split across sockets, and `numactl` on GPU nodes is unverified.

---

## 4. Context & Problem Definition

### Problem Statement

The paper's claims are about bytes per link. They can only be tested if (a) the GPU kernel is
competent enough to reach the bandwidth bound, (b) the CPU baseline is vectorized, multi-threaded
and reads the same reduced format, (c) the model's constants are measured in the same binary and
job as the sweep, and (d) small-N timings are not swallowed by the launch constant.

### Success Criteria

- [ ] `make ARCH=sm_90` on the login node builds every translation unit under one flags variable with zero warnings
- [ ] `--validate` passes for every arm at N ∈ {100, 1,000, 4,097}: lossless arms within a derived FP32 tolerance of the FP64 oracle; `int8` with zero bound violations; `two_stage` returning the oracle's top-K
- [ ] The C++ encoder reproduces Task 004's golden codes bit for bit
- [ ] `--calibrate` writes `t0`, `B_pcie` (both directions) and `B_read` (FP32 and int8) to a calibration CSV
- [ ] Results CSV matches Task 003's schema exactly; `analysis/` reads it and fails loudly on a missing column
- [ ] `jobs/c0_calibrate.sbatch`, `jobs/c1_sweep.sbatch`, `jobs/c2_multigpu.sbatch` exist, each self-contained, each logging core placement and binding to the GPU's NUMA node
- [ ] `compute-sanitizer` is clean on the validate path

---

## 6. Technical Requirements

### Functional

- One input set per sweep point, generated once in `main.cpp` from a single `std::mt19937`, encoded once outside any timed region, and handed to every arm
- Warmup, then ≥ 30 timed repetitions where a repetition is cheap (fewer, stated in the run header, where it is not); warmup rows never reach the CSV
- Launch batching at N ≤ 10^4: M back-to-back launches inside one event pair, M recorded in the row
- `cpu_simd_omp` runs at 1 and 16 threads, bound to the GPU's NUMA node; split-socket placement is logged and flagged
- `two_stage` prints the composed sum of its phases beside the executed total
- `gpu_shard` runs g ∈ {1, 2, 4} devices with one OpenMP thread per device
- Unknown flags fail fast; a GPU initialisation failure aborts, never falls back to the CPU

### Non-Functional

- Every CUDA call through `CUDA_CHECK`; every launch followed by `cudaGetLastError()` and a synchronize before the stop timestamp; every allocation freed on every exit path
- `-G` and `--use_fast_math` absent; `steady_clock` only on the host
- Each job finishes in under 45 minutes of wall time and flushes the CSV per repetition

### Constraints

- Login nodes compile only. Timed runs are 👤 yours, via `sbatch`
- No kernel is tuned after C0 except to fix a correctness bug; a performance change after results exist goes through the rollback protocol

---

## 7. Data & Memory Design

| Buffer | Type | Size at N = 3×10^6 | Owner | Freed in |
|---|---|---|---|---|
| Host candidates | FP32, pinned | 18.4 GB | `main.cpp` | `main.cpp` |
| Host codes | int8, pinned | 4.6 GB | `main.cpp` | `main.cpp` |
| Device candidates or codes | FP32 or int8 | 18.4 GB or 4.6 GB | `run_*()` | `run_*()` |
| Query, prescaled query | FP32 | 6 KiB each | `run_*()` | `run_*()` |
| Scores | FP32 | 12 MB | `run_*()` | `run_*()` |
| Tree partials (`gpu_tree` only, N ≤ 10^5) | FP32 | 2 × 6N floats | `run_gpu_tree()` | `run_gpu_tree()` |

Candidates are stored candidate-major. A warp's 32 lanes read 32 consecutive FP32 values, or 32
consecutive 32-bit words holding four codes each, so every load is one 128-byte transaction.
Index math is widened: `(size_t)cand * DIMS`.

Jobs request `--mem=64G` and `--cpus-per-task=16` explicitly (the default is 4 GB per core).
`gpu_shard` at 10^7 codes per device fills its shards on the device with a counter-based generator,
because 61 GB of host data would dominate the job; that path is validated at small N against the
host-data path, and the run header says so.

**Rollback protocol.** It does not fire: there is no existing, baselined code to transform. The
ablation rungs are arms compared inside one job, not experiments on a baseline. The first results
file becomes the baseline for anything that follows.

---

## 8. Kernel & Host Code Design

`main.cpp` never sees CUDA syntax; each arm exposes a host-safe `run_*()` through `include/`.

- **`gpu_warp`** (`src/gpu_warp.cu`). Blocks of 256 threads, eight warps, one candidate per warp. Lane ℓ accumulates elements ℓ, ℓ+32, … in registers, then five `__shfl_down_sync` steps reduce the warp and lane 0 writes the score. No shared memory, no barrier, one launch. The out-of-range test is per warp, so it is uniform within a warp.
- **`gpu_warp` in int8.** Same mapping over 384 words per candidate, 12 per lane; each word is unpacked to four codes and multiplied by four prescaled query values.
- **`gpu_tree`** (`src/gpu_tree.cu`). Spec v1 §5 to §12 unchanged: 6 blocks × 256 threads per candidate, eight-level shared-memory tree with a barrier after every level, second kernel for the six partials. FP32, N ≤ 10^5.
- **`two_stage`** (`src/two_stage.cpp`). int8 scan, copy N scores to the host, select, gather W FP32 rows from the pinned host buffer, copy to the device, `gpu_warp` FP32 at N = W, copy back. W comes from `--window`.
- **`gpu_shard`** (`src/gpu_shard.cu`). One OpenMP thread per device, each with its own buffers and events; wall time is taken around the parallel region after every device has synchronized.
- **`cpu_simd_omp`** (`src/cpu_simd_omp.cpp`). `parallel for schedule(static)` over candidates, `simd reduction` over dimensions, FP32 and int8.
- **`cpu_oracle`** (`src/cpu_oracle.cpp`). FP64 accumulation, single thread, results consumed by a checksum.
- **Calibration** (`src/calibrate.cu`). Empty-kernel launch for `t0`; pinned copies for `B_pcie`; a read-only sum kernel with `gpu_warp`'s access pattern over a buffer far larger than the 50 MiB L2 for `B_read`.

**Validation predicates** (`include/validation.h`). Lossless: `|ref − got| ≤ kAbs + DIMS·u·Σ|q_d c_d|`
with u = 2⁻²⁴ and the sum taken by the oracle. Lossy: `|coarse − exact| ≤ ε‖q‖₁ +` the lossless
term. Bit-for-bit comparison is never used.

---

## 9. CLI & Output

```
bin/vecsim --impl <name> --format fp32|int8 --sweep <list> | --n <N>
bin/vecsim --sweep-file <path>   # one configuration per line; C1 uses two shuffled orders
           [--runs 30] [--warmup 2] [--seed 42] [--k 10] [--window W] [--threads T]
           [--gpus G] [--batch M] [--eps E] --csv <path>
bin/vecsim --validate            # every arm against the oracle, timings discarded
bin/vecsim --calibrate --csv <path>
```

The results and calibration schemas are Task 003's, unchanged. Files are named
`results/YYYY-MM-DD_HHMMSS_<job>_h100.csv` and never rewritten.

---

## 10. Code Changes Overview

Everything is new except the flags line, which changes relative to the smoke test.

**Flags, before** (`smoke/Makefile`):
```make
NVCCFLAGS  = -O3 -std=c++17 -arch=$(ARCH) -lineinfo -Xcompiler -Wall,-Wextra
```
**Flags, after** (`Makefile`, one variable for every translation unit):
```make
NVCCFLAGS  = -O3 -std=c++17 -arch=$(ARCH) -lineinfo \
             -Xcompiler -Wall,-Wextra,-march=sapphirerapids,-fopenmp
LDLIBS     = -lgomp
```

**`gpu_warp`, FP32 core (planned):**
```cpp
const size_t cand = (size_t)blockIdx.x * WARPS_PER_BLOCK + threadIdx.x / WARP;
const int    lane = threadIdx.x % WARP;
float dot = 0.0f, nn = 0.0f;
if (cand < n) {
    const float* c = cands + cand * DIMS;
    for (int i = lane; i < DIMS; i += WARP) { const float x = c[i]; dot += q[i] * x; nn += x * x; }
}
for (int off = WARP / 2; off > 0; off >>= 1) {
    dot += __shfl_down_sync(0xffffffffu, dot, off);
    nn  += __shfl_down_sync(0xffffffffu, nn,  off);
}
if (lane == 0 && cand < n) scores[cand] = dot / (qnorm * sqrtf(nn));
```

**`gpu_warp`, int8 inner loop (planned):**
```cpp
const uint32_t* w = reinterpret_cast<const uint32_t*>(codes + cand * DIMS);
for (int j = lane; j < DIMS / 4; j += WARP) {
    const uint32_t v = w[j]; const float* s = qscaled + 4 * j;
    acc += s[0] * (int8_t)(v) + s[1] * (int8_t)(v >> 8) + s[2] * (int8_t)(v >> 16) + s[3] * (int8_t)(v >> 24);
}
```

### Detailed preview (requested at the A/B/C step, 2026-10-04)

Planned code, shown before implementation. Names may shift slightly when compiled; structure will not.

**Error checking, lifted unchanged** from `smoke/hello_gpu.cu:25-34` into `include/cuda_utils.h`:
```cpp
#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n",                \
                         cudaGetErrorName(err_), __FILE__, __LINE__,            \
                         cudaGetErrorString(err_));                             \
            std::exit(EXIT_FAILURE);                                            \
        }                                                                       \
    } while (0)
```

**One timed repetition equals one CSV row** (`include/timing.h`). The smoke test's `RepTiming` grows
one field per phase; an RAII pair replaces its raw event array:
```cpp
struct PhaseTimes {
    double h2d_ms = 0, kernel1_ms = 0, kernel2_ms = 0, d2h_ms = 0;                    // every GPU arm
    double select_ms = 0, gather_ms = 0, h2d2_ms = 0, rescore_ms = 0, d2h2_ms = 0;    // two_stage only
    double total_ms = 0;                                  // steady_clock, after cudaDeviceSynchronize()
};
class EventPair {                                         // recorded in the stream of the work it times
    cudaEvent_t a_, b_;
public:
    EventPair()  { CUDA_CHECK(cudaEventCreate(&a_)); CUDA_CHECK(cudaEventCreate(&b_)); }
    ~EventPair() { cudaEventDestroy(a_); cudaEventDestroy(b_); }
    void start() { CUDA_CHECK(cudaEventRecord(a_)); }
    void stop()  { CUDA_CHECK(cudaEventRecord(b_)); }
    double ms()  { float m = 0; CUDA_CHECK(cudaEventSynchronize(b_));
                   CUDA_CHECK(cudaEventElapsedTime(&m, a_, b_)); return m; }
};
```

**Quantizer** (`include/quantize.h`, host only). Codes must match Task 004's reference bit for bit,
so it rounds half to even like `np.rint` (not `lround`) and accumulates the centres in double;
residuals may differ from the reference in the last bit:
```cpp
struct Sz8Exception { uint32_t row; uint16_t dim; float residual; };   // x - (centre + k*delta)
struct Sz8Code {
    std::vector<int8_t>       codes;    // N x DIMS, candidate-major
    std::vector<float>        centre;   // per-dimension mean
    float                     eps = 0, delta = 0;                     // delta = 2 * eps
    std::vector<Sz8Exception> side;     // saturated elements, sorted by row
};
inline int8_t quantize_one(float x, float centre, float delta, float* residual) {
    const long k  = static_cast<long>(std::nearbyint((x - centre) / delta));   // half to even
    const long ks = std::clamp(k, -127L, 127L);
    *residual = (k == ks) ? 0.0f : x - (centre + static_cast<float>(ks) * delta);
    return static_cast<int8_t>(ks);
}
// Query side, once per query:  c0 = q . centre,  qscaled[d] = delta * q[d]
// Device:                      coarse = c0 + sum_d qscaled[d] * k[d]
// Host, after D2H:             coarse[row] += q[dim] * residual  for each side-list entry
```

**Launch and timing sequence** for `gpu_warp` (`src/gpu_warp.cu`), showing where each event pair sits:
```cpp
const unsigned blocks = static_cast<unsigned>((n + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
const auto wall0 = Clock::now();
h2d.start(); CUDA_CHECK(cudaMemcpy(d_cands, h_cands, bytes, cudaMemcpyHostToDevice)); h2d.stop();
k1.start();
for (int m = 0; m < batch_m; ++m)                       // batch_m > 1 only at N <= 10^4
    warp_score_fp32<<<blocks, WARPS_PER_BLOCK * WARP>>>(d_cands, d_q, qnorm, n, d_scores);
CUDA_CHECK(cudaGetLastError());
k1.stop();
d2h.start(); CUDA_CHECK(cudaMemcpy(h_scores, d_scores, n * sizeof(float), cudaMemcpyDeviceToHost)); d2h.stop();
CUDA_CHECK(cudaDeviceSynchronize());
t.total_ms = ms_between(wall0, Clock::now());
t.h2d_ms = h2d.ms(); t.kernel1_ms = k1.ms() / batch_m; t.d2h_ms = d2h.ms();
```

**Calibration of the read bandwidth** (`src/calibrate.cu`): the same access pattern as the scan, with
no arithmetic to hide behind, over a buffer far larger than the L2 cache:
```cpp
__global__ void read_sum_u32(const uint32_t* w, size_t words, uint32_t* out) {
    const size_t warp_id = (size_t)blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
    const int    lane    = threadIdx.x % WARP;
    uint32_t acc = 0;
    for (size_t j = warp_id * WORDS_PER_WARP + lane; j < (warp_id + 1) * WORDS_PER_WARP && j < words; j += WARP)
        acc += w[j];
    for (int off = WARP / 2; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) out[warp_id] = acc;
}
```

**The spec's tree kernel, kept as written in v1** (`src/gpu_tree.cu`), for the ablation row and the talk:
```cpp
__global__ void tree_partials(const float* cands, const float* q, size_t n, float* pdot, float* pnorm) {
    __shared__ float sdot[THREADS_PER_BLOCK], snorm[THREADS_PER_BLOCK];
    const size_t cand  = blockIdx.x / BLOCKS_PER_CANDIDATE;
    const int    chunk = blockIdx.x % BLOCKS_PER_CANDIDATE, tid = threadIdx.x;
    const int    dim   = chunk * THREADS_PER_BLOCK + tid;
    float x = 0.0f, qd = 0.0f;
    if (cand < n) { x = cands[cand * DIMS + dim]; qd = q[dim]; }   // out of range contributes 0
    sdot[tid] = qd * x;  snorm[tid] = x * x;
    __syncthreads();
    for (int s = THREADS_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) { sdot[tid] += sdot[tid + s]; snorm[tid] += snorm[tid + s]; }
        __syncthreads();                                           // outside the branch, every level
    }
    if (tid == 0 && cand < n) { pdot[blockIdx.x] = sdot[0]; pnorm[blockIdx.x] = snorm[0]; }
}
// Kernel 2: one thread per candidate adds its six partials and divides (blocks cannot synchronize with each other).
```

**Fair CPU baseline** (`src/cpu_simd_omp.cpp`), the course's `parallel for` and `reduction`:
```cpp
#pragma omp parallel for schedule(static)
for (size_t c = 0; c < n; ++c) {
    const float* x = cands + c * DIMS;
    float dot = 0.0f, nn = 0.0f;
    #pragma omp simd reduction(+ : dot, nn)
    for (int d = 0; d < DIMS; ++d) { dot += q[d] * x[d]; nn += x[d] * x[d]; }
    scores[c] = dot / (qnorm * std::sqrt(nn));
}
```

**Two-stage pipeline** (`src/two_stage.cpp`), every phase timed on its own:
```cpp
scan_int8(codes, qscaled, c0, n, coarse, t);              // kernel1_ms, d2h_ms: N coarse scores on the host
apply_side_list(coarse, side, q);                         // inside select_ms
auto idx = top_w_indices(coarse, n, window_w);            // select_ms: one nth_element pass
gather_rows(h_cands, idx, staging);                       // gather_ms: W FP32 rows into pinned staging
rescore_fp32(staging, q, qnorm, window_w, exact, t);      // h2d2_ms, rescore_ms, d2h2_ms
const double composed = t.kernel1_ms + t.d2h_ms + t.select_ms + t.gather_ms
                      + t.h2d2_ms + t.rescore_ms + t.d2h2_ms;   // printed beside t.total_ms (H6)
```

**Shard scan** (`src/gpu_shard.cu`), one OpenMP thread per device:
```cpp
#pragma omp parallel num_threads(gpus)
{
    const int dev = omp_get_thread_num();
    CUDA_CHECK(cudaSetDevice(dev));
    Shard s = make_shard(dev, n_per_gpu, format);         // allocate and fill, untimed
    #pragma omp barrier
    #pragma omp single
    wall0 = Clock::now();
    scan_shard(s);                                        // per-device event pair inside
    CUDA_CHECK(cudaDeviceSynchronize());
    #pragma omp barrier
    #pragma omp single
    wall1 = Clock::now();
}
```

**Validation predicates** (`include/validation.h`):
```cpp
constexpr float kUnitRoundoff = 5.9604645e-8f;            // 2^-24
constexpr float kAbsTolerance = 1e-6f;
inline bool lossless_ok(double ref, float got, double sum_abs_terms) {
    return std::fabs(ref - got) <= kAbsTolerance + DIMS * kUnitRoundoff * sum_abs_terms;
}
inline bool bound_ok(double exact, float coarse, double eps, double q_l1, double sum_abs_terms) {
    return std::fabs(exact - coarse) <= eps * q_l1 + kAbsTolerance + DIMS * kUnitRoundoff * sum_abs_terms;
}
```

**Job script core** (`jobs/c1_sweep.sbatch`), binding to the GPU's NUMA node as
`09_verified_environment.md` prescribes, failing loudly otherwise:
```bash
#SBATCH --partition=gpu-h100sxm --gres=gpu:1 --cpus-per-task=16 --mem=64G --time=00:45:00
module load cuda12.8/toolkit
BUS=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader | head -1 | tr 'A-F' 'a-f')
NODE=$(cat /sys/bus/pci/devices/${BUS#0000}/numa_node)
grep Cpus_allowed_list /proc/self/status
numactl --cpunodebind="$NODE" --membind="$NODE" true || { echo "no cores on NUMA node $NODE"; exit 3; }
srun numactl --cpunodebind="$NODE" --membind="$NODE" ./bin/vecsim --calibrate --csv "$CAL"
srun numactl --cpunodebind="$NODE" --membind="$NODE" ./bin/vecsim --sweep-file jobs/c1_order_a.txt --csv "$OUT"
srun numactl --cpunodebind="$NODE" --membind="$NODE" ./bin/vecsim --sweep-file jobs/c1_order_b.txt --csv "$OUT"
```

---

## 11. Implementation Plan

### Phase 1: Harness, oracle and CPU arms
**Goal:** `bin/vecsim --validate` passes for the CPU arms and a results row can be written

- [ ] **Task 1.1:** Create the build — `Makefile` (shared flags, `make probe`, `make validate`, `make clean`)
  - Written 2026-10-04, not yet run: `Makefile`. `MARCH` is a variable beside `ARCH` (default `sapphirerapids`), see section 19
- [ ] **Task 1.2:** Create the shared headers — `include/cuda_utils.h`, `timing.h`, `data_gen.h`, `quantize.h`, `validation.h`, `kernels.h`
  - Written 2026-10-04, not compiled: all six, in `include/`
- [ ] **Task 1.3:** Create `src/main.cpp` — CLI, generation, encoding, dispatch, validation, console header, CSV writer
  - Written 2026-10-04, not compiled: `src/main.cpp`, and `src/gpu_runtime.cu` (not in the plan: the checked wrappers for device discovery, pinned memory and synchronization that let `main.cpp` stay free of CUDA headers)
- [ ] **Task 1.4:** Implement `src/cpu_oracle.cpp` and `src/cpu_simd_omp.cpp`
  - Written 2026-10-04, not compiled with the project flags: both files
- [ ] **Task 1.5:** Add the golden-code check against Task 004's sample
  - Written 2026-10-04: `analysis/export_golden.py` turns the `.npz` sample into a flat binary the C++ can read, `results/offline/golden_codes_cliprange.bin` (64 vectors, the 99,000-row centre, the chosen ε); `vecsim --golden <path>` compares codes byte for byte and needs no GPU. Not yet run through the real build

### Phase 2: Warp kernel, calibration and two-stage
**Goal:** the headline arm validates in both formats

- [ ] **Task 2.1:** Implement `src/gpu_warp.cu` (FP32, int8) with its launch wrapper and launch batching
  - Written 2026-10-04, not compiled: `src/gpu_warp.cu`
- [ ] **Task 2.2:** Implement `src/calibrate.cu` and `--calibrate`
  - Written 2026-10-04, not compiled: `src/calibrate.cu`, `src/device_probe.cu` (for `make probe`)
- [ ] **Task 2.3:** Implement `src/two_stage.cpp` with per-phase timing and the composed sum
  - Written 2026-10-04, not compiled: `src/two_stage.cpp`. Window widths from Task 004: 12, 38, 101 (default 101)

### Phase 3: Shard scan and tree kernel
**Goal:** the scale arm and the ablation rung exist

- [ ] **Task 3.1:** Implement `src/gpu_shard.cu` (one OpenMP thread per device, device-side fill at large N)
  - Written 2026-10-04, not compiled: `src/gpu_shard.cu`
- [ ] **Task 3.2:** Implement `src/gpu_tree.cu` (spec v1 two-kernel design)
  - Written 2026-10-04, not compiled: `src/gpu_tree.cu`

### Phase 4: Readers and job scripts
**Goal:** results can be read, and jobs can be submitted

- [ ] **Task 4.1:** Create `analysis/load_results.py` and `analysis/analyze.py` — typed loader, expected columns from `config.py`, median, order-statistic interval, minimum, derived scopes
  - Written 2026-10-05 and tested on stand-in files only, since no real result file exists: `analysis/load_results.py` (typed readers for the results and calibration files), `analysis/analyze.py` (median, order-statistic interval, minimum, the three scopes), `analysis/predict_times.py` (the section 8 table of the predictions file from a calibration file), `analysis/gpu_keys.py` (the paper's keys for H1, H2, H6, H7, calibration and platform, defined only when the result files are present), and two more figures in `analysis/plot_paper.py`. `ruff` and strict `mypy` pass on 18 files. The box stays open until the readers have run on a real file from job C0
- [ ] **Task 4.2:** (written 2026-10-04, never submitted: the four scripts, the shuffled orders `jobs/c1_order_a.txt` and `c1_order_b.txt`, and two files beyond the plan, `jobs/c0_pilot.txt` and `jobs/c2_order.txt`) Create `jobs/validate.sbatch`, `jobs/c0_calibrate.sbatch`, `jobs/c1_sweep.sbatch`, `jobs/c2_multigpu.sbatch` — provenance block from the smoke test, NUMA binding with a loud failure if the allocation has no local cores, randomized configuration order in C1 with the sweep run twice, `--gres=gpu:4` for C2

### Phase 5: Basic code validation (AI-only)
- [ ] **Task 5.1:** `make clean && make ARCH=sm_90` on the login node, zero warnings; `uv run ruff check` and `uv run mypy` on the readers
  - ✓ 2026-10-05 the build half: clean tree at `867e339`, nvcc 12.8.93 + GCC 13.1.0 on `l002`, zero warnings, zero errors. The readers (Task 4.1) do not exist yet
- [ ] **Task 5.2:** Static review: index widening, per-warp guard, `CUDA_CHECK` coverage, free on every exit path, no device syntax in any `.cpp`
- [x] ✓ 2026-10-05 (job 1193398 on `g014`: 64 checks, 0 failed; memcheck, racecheck and synccheck clean; log in `jobs/logs/validate-1193398.out`) **Task 5.3:** `--validate` and `compute-sanitizer` through `jobs/validate.sbatch` (submitted by Claude only if you authorize the deviation in section 2; otherwise 👤)

### Phase 6: Comprehensive code review
- [ ] **Task 6.1:** Present "Implementation Complete!" and wait
- [ ] **Task 6.2:** Review against `task_review.md`

### Phase 7: 👤 User benchmark testing
- [ ] **Task 7.1:** 👤 Submit **C0** (`sbatch jobs/c0_calibrate.sbatch`): calibration, validate, `numactl` and cuBLAS link probes, host-selection timing. Target 2026-10-08
- [ ] **Task 7.2:** Second commit of `docs/spec/midterm_predictions.md` with numbers computed from C0's constants. **Must precede 7.3**
- [ ] **Task 7.3:** 👤 Submit **C1** (single-GPU sweep, twice, randomized). Target 2026-10-11
- [ ] **Task 7.4:** 👤 Submit **C2** (four GPUs). Target 2026-10-12, code freeze the same day
- [ ] **Task 7.5:** 👤 Pull `results/`; confirm row counts and that no configuration is missing

---

## 13. File Structure

```
Makefile
include/  cuda_utils.h  timing.h  data_gen.h  quantize.h  validation.h  kernels.h
src/      main.cpp  cpu_oracle.cpp  cpu_simd_omp.cpp  gpu_warp.cu  gpu_tree.cu
          gpu_shard.cu  two_stage.cpp  calibrate.cu
jobs/     validate.sbatch  c0_calibrate.sbatch  c1_sweep.sbatch  c2_multigpu.sbatch
analysis/ load_results.py  analyze.py        (added to Task 004's project)
results/  (written by jobs; immutable)
```

---

## 14. Potential Issues

| Issue | Consequence | Handling |
|---|---|---|
| `numactl` absent on GPU nodes | CPU arm reads across sockets; H2 unreadable | C0 probes it; fall back to in-process affinity; if neither works H2 is reported as unresolved at the logged placement |
| `-march=sapphirerapids` binary on a different CPU | illegal instruction | never run on the login node; C0 confirms the node model |
| 18.4 GB pinned allocation fails | streamed scope capped | cap streamed runs at 10^6 and record the cap in the run header |
| int8 kernel instruction-bound, ratio well below 4 | H1 refuted | that is a result; report it with the fraction of the bound reached |
| Four-GPU node not allocatable in time | no H7 | C2 is submitted as early as the shard arm validates; cut order puts strong-scaling points first |
| Device-side fill differs from host data | unvalidated shard path | validated at small N against the host path; stated in the paper |

---

## 15. Build & Run Configuration

```bash
module load cuda12.8/toolkit          # or NVCC=/cm/shared/apps/cuda12.8/toolkit/12.8.1/bin/nvcc
make ARCH=sm_90                       # login node, compile only
sbatch jobs/c0_calibrate.sbatch       # 👤 partition gpu-h100sxm, --gres=gpu:1, --cpus-per-task=16, --mem=64G
```

`-arch` is confirmed inside C0 from `nvidia-smi --query-gpu=compute_cap`.

---

## 18. Second-Order Consequences

- **The 6×256 design stops being the headline.** It is measured at one N and explained in the talk. The paper says so and credits it as the course's shared-memory design.
- **A fair CPU baseline may win.** H2 predicts the streamed GPU never beats it at Q = 1. The paper is written so that this is a confirmed prediction, not a failure.
- **The schema is frozen by the first file C0 writes.** Any column forgotten now is appended at the end later, never inserted.
- **`.claude/` agents and commands still describe v1.** They will give stale advice (three arms, `kRelTolerance` against a CPU serial reference) until repurposed; this task follows spec v2 where they disagree.
- **The final project inherits this code.** `gpu_shard`'s shard-per-device structure is the shape the GPU-aware MPI version needs, and `cpu_simd_omp` is the OpenMP arm the final requires.

---

## 19. Handover: state on 2026-10-04 and how to continue

**What exists.** `Makefile`, six headers in `include/`, ten sources in `src/` (about 3,300 lines,
`main.cpp` is 1,800 of them), the job scripts and sweep-order files in `jobs/`, the golden-code
exporter and its exported sample. Phases 1 to 3 and Task 4.2 are written; Task 4.1 (the Python
readers) and phases 5 to 7 are not started.

**What has been checked, on a Mac with no CUDA (2026-10-04 to 10-05).**

- A clang syntax pass with zero diagnostics: every `.cu` in CUDA mode against stub headers, host
  and device side, and every `.cpp` as C++17 with OpenMP, all with `-Wall -Wextra`.
- The unmodified sources built against a small CPU emulation of the CUDA subset they use (launches
  run as fibers, with `__syncthreads`, the shuffle intrinsics, the runtime API and four fake
  devices; only the `<<< >>>` syntax was rewritten mechanically). On it
  `vecsim --validate --golden` at N = 100, 1,000 and 4,097 reported 94 checks, 0 failed: both warp
  kernels, the tree kernel, `two_stage` returning the oracle's top K, `gpu_shard` on 1, 2 and 4
  emulated devices on both data paths, launch batching. Rebuilt from the repository's sources and
  re-run independently on 2026-10-05 with the same result.
- AddressSanitizer and UBSan clean on that build at N = 100 and 257.
- Six deliberate bugs in scratch copies were each caught by `--validate` (wrong byte shift, short
  stride, barrier inside a branch, early return before a barrier, skipped side list, altered fill
  hash).
- The C++ encoder reproduces the reference codes bit for bit on two samples (no exceptions, and 434
  exceptions).
- The CSV header and rows match spec v2 section 17: 31 fields, in order.

The emulator and stubs lived in a session scratch directory and are not in the repository.

**First real build, 2026-10-05.** Commit `867e339` was copied to `~/cs801c/` on JARVIS and built
on login node `l002` with `module load cuda12.8/toolkit && make`: nvcc 12.8.93 over GCC 13.1.0,
every translation unit under the one flag set (`-arch=sm_90`, `-march=sapphirerapids`), **zero
warnings and zero errors**, `bin/vecsim` and `bin/device_probe` linked. None of the failures
predicted below occurred at compile or link time. The binary was not run on the login node.

**First run on a GPU, 2026-10-05.** `jobs/validate.sbatch` was submitted by Claude under the
section 2 deviation as job **1193398** and ran at 04:05 on node `g014` (one H100 80GB, driver
580.82.07), three hours after submission. It took five seconds. The log is
`jobs/logs/validate-1193398.out`.

- `--validate` at N = 100, 1,000 and 4,097: **64 checks, 0 failed, `VALIDATION=PASS`**. Every
  implementation in both formats, launch batching, the exception path at ε/20, `two_stage` with
  the certified window returning the oracle's top 10 (recall 1.000), and `gpu_shard` on one device
  on both data paths with `device_fill_mismatch_bytes=0`.
- Golden codes: the C++ encoder, built with GCC on x86, reproduces the Python reference on all 64
  rows (`code_mismatches=0`).
- `compute-sanitizer`: memcheck 0 errors, racecheck 0 hazards, synccheck 0 errors.

**What that run did not cover.**

- `gpu_shard` on 2 and 4 devices: the job held one GPU. Job C2 validates them before it times.
- CPU placement. The job's 16 cores were 16-21, 26-27 and 52-59, and only eight of them (52-59)
  are on the GPU's NUMA node (cores 48-63). The binary reported `placement=SPLIT` and says such a
  run is excluded from the H2 verdict. If job C1 gets a split allocation again, H2 comes out
  unresolved. This needs a decision before C1: ask for the whole node, or accept eight local
  threads and say so.
- On synthetic data the certified window is a large share of N (777 of 4,097), because random
  vectors have scores packed far closer together than real embeddings. This is expected and is
  why the timed `two_stage` runs take their window width from the real-data study.

**How the tree gets to JARVIS.** The repository is not cloned there. Use the `jarvis-sync` skill's
script and nothing else, because it writes the `BUILD_INFO` file that carries the commit, with a
`-dirty` mark when build inputs are uncommitted:

```bash
.claude/skills/jarvis-sync/scripts/sync.sh all      # push the tree, then make on the login node
.claude/skills/jarvis-sync/scripts/sync.sh pull     # jobs/logs/ and new results/ files back
.claude/skills/jarvis-sync/scripts/sync.sh status   # the queue, read-only
ssh tdagan@jarvis.stevens.edu 'cd ~/cs801c && sbatch jobs/validate.sbatch'   # the one job Claude may submit
```

**Where the first real build is most likely to fail, in order:** nvcc's front end on `.cu` files
with `-Xcompiler -march=sapphirerapids,-fopenmp` (the error would name an intrinsics header); GCC
warnings that clang does not raise, against the zero-warning criterion; the OpenMP `single` and
`barrier` pragmas inside `gpu_shard.cu` (the region can move to a `.cpp`, since `WarpScanner` is
host-safe); overloads of `__shfl_down_sync` and `atomicAdd` on `unsigned int`; a rounding
difference between the device fill and the host copy (`device_fill_mismatch_bytes` above 0); the
link step with `-lgomp`.

**Decisions taken while writing, all of which the author can overrule:**

- `MARCH` is a Makefile variable beside `ARCH`, default `sapphirerapids`. The flag set is still one
  variable for every translation unit. Reason: a binary built with `-march=sapphirerapids` stops
  with an illegal instruction on any other CPU, and a second machine is now in play.
- Default `--eps` is Task 004's committed value, 0.0006991303342533862. Window widths for
  `two_stage` are 12, 38 and 101 (default 101), from the 10^6 offline run; the C1 order files add
  1,000, 10,000 and 100,000 at N = 10^6 for H6's break-even report. Source:
  [predictions file, section 8](../spec/midterm_predictions.md).
- Two sources beyond the planned layout: `src/gpu_runtime.cu` (checked wrappers for device
  discovery, pinned memory and synchronization, so that no `.cpp` includes a CUDA header) and
  `src/device_probe.cu`. Two job files beyond the plan: `jobs/c0_pilot.txt`, `jobs/c2_order.txt`.
- CLI additions to section 9: `--golden <path>` (encoder against Task 004's reference codes, no GPU
  needed); `--validate --n <N>` to narrow sizes for sanitizer runs (it then prints
  `VALIDATION_REDUCED_SIZES`, not `VALIDATION`); `--window 0` selects the certified window.
- `--validate` also encodes at ε/20 so that the exception side list is exercised: the default ε
  leaves it empty on synthetic data, and at ε/3 a skipped side list went unnoticed.
- Timed modes refuse to run if the binary's `ARCH` differs from the device.
- The job scripts run the binary directly, not through `srun`, because a step does not inherit
  `--cpus-per-task` and the OpenMP arm would get one core. Binding uses the allocation's GPU-local
  cores (`numactl --physcpubind --membind`, else `taskset`). C0 continues with a loud warning when fewer than 16 are local; C1 stops (`MIN_LOCAL_CORES` defaults to 16 there). C1 writes one file per shuffled
  order so each run can be analysed alone.

**Column semantics the code fixed where spec v2 section 17 is silent** (Task 4.1's readers and the
paper's scopes depend on these; they are also documented beside the header string in `main.cpp`):

- The query is uploaded once per configuration, outside every phase.
- `kernel1_ms` is per launch (the span divided by `batch_m`); `total_ms` is the raw wall time. The
  automatic batch is 100 at N ≤ 10^4 on launching arms.
- CPU arms: `kernel1_ms` equals `total_ms`; `gpus` is 0.
- `gpu_shard`: `kernel1_ms` and `d2h_ms` are the slowest device's; `total_ms` is the wall time
  around the region and is what H7 uses; `n` is the total. Timed shard runs always fill on the
  device; the host-data path exists only inside `--validate`.
- `two_stage`: the codes are resident, so `h2d_ms` is 0.0. `select_ms` includes the side-list
  correction and the final top K, so the seven phases cover the pipeline.
- For the 8-bit scan arms the side-list correction runs after the clock and is not timed.
- `checksum` is the sum of the returned scores.

**Open before job C0.** The calibration file holds two read-bandwidth rows, `B_read_fp32` and
`B_read_int8`, plus `t0_host`, `t0_batched` and `event_floor`. The predictions file registers one
B_read for both formats, so which row the model uses has to be fixed before any calibration data
exists; see its section 9.

**From the code review of Task 004, applied 2026-10-05 before any measurement job.**

- `certified_delta` in `include/validation.h` now enlarges ε‖q‖₁ by 1 + 127.5·2⁻²², because the
  FP32 encoder can miss ε by that relative amount. It already allowed for FP32 evaluation of the
  coarse score on the device.
- The near-tie rule needed no change: `check_top_k` already accepts a returned row outside the
  oracle's set when its exact score is within the lossless tolerance of the oracle's K-th score,
  and reports "tie within rounding" where it does.

**Job scripts read through, 2026-10-05.** `c0_calibrate`, `c1_sweep` and `c2_multigpu` were read
line by line after the validate job proved the shared parts on the cluster. One change:
`c1_sweep.sbatch` now asks for all 64 cores of the node and stops with fewer than 16 GPU-local
cores, because a 16-core allocation was split across sockets in job 1193398 and would leave H2
unresolved. The script's header gives the command for a smaller allocation. C0 and C2 keep 16
cores: neither decides H2.

**Second validate job.** Job **1193834** was submitted with these changes in place. The tree was
then committed as `b4966b5`, pushed to the cluster with the `jarvis-sync` script and rebuilt, so
the binary now carries `git_commit=b4966b5` and the queued job validates exactly the binary the
measurement jobs will use. The compile showed no compiler warning. The sync script printed
`warnings=1` because it counts the word in the SSH login banner; that is a defect of the script's
counter, not of the build.

**What the CSVs do not carry** (found while writing the readers; decided to leave the schema as
spec v2 section 17 has it): the GPU's local CPU list, so the placement behind H2 is read from the
job's SLURM log in `results/`; device memory, so the capacity figures also come from the log; and
ε, which is the default in every planned run. Keep each job's `results/slurm-<job>.out` with its
CSVs, since the analysis needs both.

**Audit before C0 (2026-10-05, `measurement-auditor`, commit `b4966b5`).** No finding in `src/`,
`include/` or the `Makefile`. The results header equals spec v2 section 17 column for column, the
two C1 order files hold the same 52 configurations, and they and `c2_order.txt` cover what H1, H2,
H6 and H7 need. What it found, and what was done:

| Finding | Done |
|---|---|
| The copy-rate rows the model reads were not registered. Blocks C0 | Entered in the predictions file, section 9, with the four constants by name. **It must be committed before C0 is submitted** |
| A missing golden file only printed a note, so timing could go ahead with the encoder gate skipped | The three measurement scripts now stop |
| Nothing stopped a job whose binary was stale, built from uncommitted sources, or relabelled through `VECSIM_GIT_COMMIT` | The three scripts unset the variable and stop unless `build/build_info.h` holds a clean commit equal to `BUILD_INFO`'s |
| C1's new 16-local-cores stop was skipped when the GPU's NUMA node could not be read | Fixed: it stops in that case too |
| Which job's calibration judges H1 was fixed only in code | Entered in the predictions file, section 9, with the disclosure that C0's pilot rows are seen first |
| C2 is not bound to a NUMA node | Left so on purpose: four GPUs sit on more than one node, H7 is read in the `resident` scope where the host only launches and copies 4 bytes per vector, and each device's PCI address is logged. C2's copy rates depend on that placement and are not compared with C0's or C1's |

A second and a third pass over those script edits added two more stops. Each script stops when
the binary is older than `build/build_info.h` or `build/flags.stamp`, or when `flags.stamp` is
missing; the Makefile rewrites a stamp only when the commit or the flags change, so a finished
build never trips it. C1's core check stops on a `MIN_LOCAL_CORES` that is not a whole number of at
least 1, and on fewer GPU-local cores than that. Both were exercised under bash with scratch files
on 2026-10-05. The third pass also widened the pilot disclosure in the predictions file, section
9, to name every registered point C0 previews. The passes set two rules of procedure:

- **Commit everything, then `sync.sh all`, then submit.** The `-dirty` mark only watches
  `Makefile`, `src/` and `include/`. Uncommitted job scripts or an uncommitted predictions file
  would push as a clean commit, and the job's rows would then name a commit that holds neither.
- **No push and no build between `sbatch` and the end of the job.** The scripts read `BUILD_INFO`,
  the binary and the order files when the job starts, not when it is submitted.

Left as they are: the once-a-second `nvidia-smi` sampler is not pinned away from the measurement
cores (the median absorbs an occasional slow repetition), and the model prices the copy of the
scores by a rate with no fixed cost per copy (a limit logged in the predictions file).

Three things the paper has to say, and now does: for `gpu_shard` the clock starts once every thread
is ready, not before the threads are created; H6 compares the wall time of the pipeline with the
sum of its seven timed phases, so it measures the time spent between phases; and the query upload
and the host's side-list correction are outside every timed phase of the scan.

**Job C0, 2026-10-11.** The first submission, job 1197006 (2026-10-07), asked for 16 cores, got
cores outside the GPU's NUMA node and stopped at the binding check before anything was validated or
timed; commit `92243be` made C0 ask for all 64 cores. The resubmission, job **1198738**, was
submitted 2026-10-08 and ran 2026-10-11 05:17 on `g011` after about 66 hours in the queue. Its log,
`results/slurm-1198738.out`: binary built from `92243be` (clean), bound with `numactl` to cores
16-31 on NUMA node 1 (`placement=local`), `VALIDATION=PASS` (64 checks, none failed),
`CALIBRATION=COMPLETE`, `SWEEP=COMPLETE` for the pilot, `validate_rc=0 calibrate_rc=0 pilot_rc=0`.
Files: `results/2026-10-11_051743_c0cal_h100.csv` (300 rows; the input to section 8 of the
predictions file) and `results/2026-10-11_051743_c0pilot_h100.csv` (a plumbing check, never quoted),
plus `results/logs/gpu-telemetry-1198738.csv`. `analysis.predict_times` and `make_results_tex` read
the calibration file; the paper now defines the eight `cal.*` keys. Next: the predictions file's
second commit, then `sync.sh all`, then job C1.

**Jobs C1 and C2, submitted 2026-10-15.** On the author's instruction ("you can submit them"),
Claude ran `sbatch jobs/c1_sweep.sbatch` (job 1203713) and `sbatch jobs/c2_multigpu.sbatch`
(job 1203714) from `~/cs801c` over ssh, with the binary built from `f574f18`, the commit that
holds the section 8 predictions. The scripts were unchanged since the measurement audits. This
is the one time a measurement job was submitted by Claude rather than by the author, and it is
recorded here so the run header's `job_id` can be traced to it.

**Jobs C1 and C2 ran on 2026-10-15** (1203713 and 1203714, both on g011, commit `f574f18`), pulled
and ingested on 2026-10-20. C1: `VALIDATION=PASS`, `placement=local` (CPUs 16-31), calibration and
both sweep orders complete, 1,560 rows each. C2: `VALIDATION=PASS`, `placement=SPLIT` (the
allocation was cores 0-7 and 32-39; C2 holds no CPU rows, so this excludes nothing), 390 rows.
Verdicts from the readers: H1 refuted (R(10^6) = 2.35 against a model 3.97; the fp32 kernel is
within 1.2% of the bytes model at every shard size, the int8 kernel 70% above it), H2 unresolved
(order A holds, order B refuted at N = 3×10^5 in both formats, where the 16-thread CPU rows of that
order were two to four times slower than in order A), H6 holds (executed within 0.2% of the sum),
H7 holds (efficiency 0.95 fp32, 0.89 int8). The paper now defines 168 keys; only the H8 keys of
Task 008 are pending.

Two defects of the record, found on these files and left in place (results files are immutable):

- **`cpus_allowed` is cut at its first `-`.** The column and the run header hold `16` where the
  process's list was 16-31 (C1) and `0` for 0-7,32-39 (C2). `read_cpus_allowed()` in `main.cpp`
  reads `/proc/self/status` whole, so the cause is not yet known. The job log's `bind_command=`
  line and the binary's own `placement=` verdict carry the list, and `analysis/gpu_keys.py`
  reads those instead (`read_placement`, 2026-10-20). Find and fix the cause before the final;
  the schema does not change.
- **Order B's 16-thread CPU rows at N = 3×10^5 are noisy** (fp32 median 53.7 ms against 14.3 ms
  in order A, int8 35.7 ms against 4.2 ms), and order A's int8 row at 3×10^6 (97 ms, minimum
  41.9 ms). The job had the whole node; the cause is not recorded. This is what makes H2
  unresolved under rule 4.

The platform table of the paper is now read from the C1 job log (`read_log_facts`), and `cap.*`
from the device memory in the run header.

**To continue on a machine with CUDA.** The build commands are in the comment at the top of the
`Makefile`. In short:

```bash
# JARVIS login node (compile only; never run the binary there)
module load cuda12.8/toolkit && make

# any other Linux machine or WSL with an NVIDIA GPU
make probe MARCH=native                 # prints arch=sm_XY
make ARCH=sm_XY MARCH=native && make validate
./bin/vecsim --golden results/offline/golden_codes_cliprange.bin    # host only
compute-sanitizer --tool memcheck ./bin/vecsim --validate --n 100   # also racecheck, synccheck
```

Requirements on that machine: a CUDA toolkit of version 11 or later (`nvcc` accepts `-std=c++17`
only from 11.0), which in turn needs a GPU that toolkit still targets, and GCC with OpenMP. A card
of the GTX 600 or 700 generation cannot build this: the last toolkit that targets it is 10.2.

**Then, in order:** fix what the first build reports; `--validate` at N ∈ {100, 1,000, 4,097};
`compute-sanitizer` on the validate path (Task 5.3, through `jobs/validate.sbatch` on JARVIS, which
Claude may submit under the section 2 deviation); the static review of Task 5.2; Task 4.1; then
the author's three jobs.
