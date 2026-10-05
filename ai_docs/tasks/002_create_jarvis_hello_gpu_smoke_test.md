# Task 002 – Create a JARVIS hello-GPU smoke test (CUDA C++ + SLURM)

**Complexity:** 🟢 SIMPLE (sections 1, 4, 10, 11 of `task_template.md`, plus a telemetry plan)
**Created:** 2026-09-29 · **Revised:** 2026-09-29 (telemetry and provenance added after review)
**Status:** Complete — two jobs run and compared (2026-10-01); committed (`e2de9d0`, `2a60e1d`, `4920b74`). Still correct; Task 005 reuses its `CUDA_CHECK` macro, per-phase event timing and job-script provenance block
**Spec baseline:** `ai_docs/docs/cuda_vector_similarity_benchmark_spec_final.md` (commit `26ede37`)
**Cluster baseline:** `ai_docs/docs/jarvis/09_verified_environment.md` (probe 2026-09-29)

---

## 1. Task Overview

### Task Title

**Title:** Create a self-contained CUDA C++ hello-GPU application, build it on the JARVIS login node, submit it as a one-GPU SLURM batch job, monitor the job to completion, and report the performance and hardware telemetry the GPU node returned.

### Goal Statement

**Goal:** Nothing has ever been compiled or run on JARVIS for this project. Before Phase 0 of the
roadmap scaffolds the real benchmark, we need one end-to-end proof that the whole loop works:
rsync → `module load cuda12.8/toolkit` → `nvcc` on the login node → `sbatch` on an H100 partition →
`slurm-<jobid>.out` back on the Mac. The application is deliberately trivial (device query, a
few microbenchmarks around one vector-add kernel) so the job finishes in well under a minute and
backfills quickly.

The revision adds a second goal: **use the job as a hardware census.** Every number the benchmark
will later report depends on facts we have only assumed so far: compute capability, HBM and PCIe
bandwidth, clock behaviour, NUMA placement, launch latency, context-creation cost, how the node is
shared. The smoke job captures all of them at negligible cost, so the two headline questions of the
project (how much speedup is decomposition vs hardware, and where the GPU's fixed overhead stops
dominating) get their first empirical anchors before a line of benchmark code exists. Its output
also closes the open questions in the JARVIS playbook (in-job `nvidia-smi`, `/local` scratch, pinned
allocation limits).

### 🚨 Deviation from "Who runs what"

`CLAUDE.md` reserves `sbatch`/`srun` for the user (👤). The user explicitly requested in this task
that Claude submit and monitor the job. The deviation is acceptable here because:

- the job's timings are **never** quoted in `results/` or the report; they are a smoke-test readout;
- the job is ~30 s of GPU time with `--time=00:05:00`, so cluster etiquette is respected;
- the user's "B) Proceed" approval below is the authorization for **this task only**. Every real
  benchmark sweep remains 👤 user-run.

---

## 4. Context & Problem Definition

### Problem Statement

The repository has no source code, no Makefile, and no record of a successful CUDA build or GPU
job on JARVIS. Every cluster fact so far was gathered read-only on the login node, which has no
`nvidia-smi` and no GPU. Any Phase 0 scaffolding that assumes `-arch=sm_90`, working module names
inside a batch job, or a particular SLURM request shape is an untested assumption until one job has
run. Beyond that, the benchmark's measurement invariants (clock consistency, identical machine
state, transfer-vs-kernel split) presuppose knowledge of the node that we do not have: whether the
GPU is shared, whether the job lands on the GPU's NUMA socket, what PCIe generation is negotiated,
whether clocks throttle. A tiny application plus a well-instrumented job script is the cheapest
way to obtain that knowledge, and it establishes the telemetry pattern every later sweep job reuses.

### Success Criteria

- [ ] `smoke/hello_gpu.cu` compiles cleanly on the login node with the project's flag set
      (`-O3 -std=c++17 -arch=sm_90 -lineinfo -Xcompiler -Wall,-Wextra`) under `cuda12.8/toolkit`.
- [ ] A batch job on `gpu-h100sxm` (fallback `gpu-h100`) with `--gres=gpu:1` reaches COMPLETED with exit code 0.
- [ ] The `.out` file contains every item in the telemetry plan (section 5) that is marked **must**,
      plus `PASS` from the host-side vector-add check for every size tested.
- [ ] Program timings are warmup-then-median (5 timed reps, min and stddev alongside), one CSV row
      per timed rep, matching the project's measurement style; nothing pre-aggregated in the CSV.
- [ ] The three raw records (`slurm-<id>.out`, `slurm-<id>.err`, `hello_gpu-<id>.csv`,
      `gpu-telemetry-<id>.csv`) are pulled back to `smoke/logs/` unmodified.
- [ ] A "First GPU job" section is appended to `ai_docs/docs/jarvis/09_verified_environment.md`
      with the verified facts, and the corresponding open questions in `07_project_playbook.md`
      and `README.md` are resolved.
- [ ] The chat report states, with numbers: GPU identity, measured HBM and PCIe bandwidth vs
      theoretical, launch latency, context-init cost, clock/thermal behaviour, node-sharing state,
      queue wait vs the `--test-only` estimate.
- [ ] No hand-composed `nvcc` line: the smoke build has its own tiny Makefile with one flags
      variable, mirroring the future project Makefile.

---

## 5. Telemetry & Provenance Plan

Three layers, each with a different collector. **Must** items gate success; **nice** items are
captured if the tool is present and skipped with a printed note otherwise.

### 5.1 Node and job provenance (job script, before the program runs)

| Item | How | Why it matters to the benchmark |
|---|---|---|
| **must** hostname, date, job id, partition, node list | `hostname`, `date -Is`, `$SLURM_*` | Every results file needs to name its node; SXM vs NVL nodes differ |
| **must** CPUs and memory actually granted | `$SLURM_CPUS_PER_TASK`, `$SLURM_MEM_PER_NODE`, `nproc`, `cat /sys/fs/cgroup/cpuset.cpus.effective` (fallback v1 path), `grep Cpus_allowed_list /proc/self/status` | The CPU-serial arm runs on whatever cores the cgroup gives; pinning and NUMA follow from this |
| **must** CPU model, base/max MHz, L2/L3, NUMA layout | `lscpu` (filtered) | Needed to contextualise the CPU-serial baseline and the report's hardware table |
| **must** GPU→CPU affinity | `nvidia-smi topo -m`, `cat /sys/class/pci_bus/…/local_cpulist` via `nvidia-smi --query-gpu=pci.bus_id` | If the job's cores are on the far socket, H2D/D2H crosses the inter-socket link and the PCIe-penalty headline is inflated |
| **must** GPU static facts | `nvidia-smi --query-gpu=index,uuid,name,compute_cap,memory.total,driver_version,vbios_version,pcie.link.gen.max,pcie.link.gen.current,pcie.link.width.max,pcie.link.width.current,clocks.max.sm,clocks.max.mem,power.limit,ecc.mode.current,compute_mode,persistence_mode,mig.mode.current --format=csv` | Compute cap fixes `-arch`; PCIe gen×width fixes the transfer ceiling (Gen5 x16 ≈ 63 GB/s); ECC and MIG state change bandwidth and capacity; compute_mode says whether another process can share the GPU |
| **must** GPU dynamic state before and after | `nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw,pstate,utilization.gpu,utilization.memory,clocks_throttle_reasons.active --format=csv` | Establishes idle clocks vs boost clocks; a non-zero throttle mask before we start means the node is not quiet |
| **must** other tenants on the node/GPU | `squeue -w $SLURMD_NODENAME -o "%i %u %C %b %T"`, `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv`, `uptime` | Contention is the main threat to comparable timings on a shared cluster; we need to know whether "alone on the GPU" is achievable |
| **must** toolchain | `nvcc --version`, `gcc --version`, `uname -r`, `cat /etc/rocky-release`, `module list` | Results provenance; `CLAUDE.md` requires flags and versions recorded |
| **must** source/binary identity | `sha256sum hello_gpu.cu bin/hello_gpu`; local git `HEAD` written to `smoke/BUILD_INFO` at rsync time | Ties a log to the exact code that produced it |
| **must** `/local` scratch and `ulimit -l` on the compute node | `df -h /local`, `ulimit -l` | Open questions 2 and 3 in the playbook |
| nice | `numactl -H`, `free -g`, `cat /proc/meminfo | grep Huge` | Host memory topology for the 10⁷-candidate corner |

### 5.2 In-program telemetry (`hello_gpu`, printed as `key=value` lines and a CSV)

| Item | How | Why |
|---|---|---|
| **must** runtime vs driver CUDA version | `cudaRuntimeGetVersion`, `cudaDriverGetVersion` | A 12.8 runtime on an older driver fails at first launch; better to know now |
| **must** device properties | `cudaDeviceProp`: name, major.minor, `multiProcessorCount`, `clockRate`, `memoryClockRate`, `memoryBusWidth`, `l2CacheSize`, `totalGlobalMem`, `sharedMemPerBlock`, `sharedMemPerMultiprocessor`, `maxThreadsPerMultiProcessor`, `regsPerBlock`, `asyncEngineCount`, `concurrentKernels`, `ECCEnabled`, `computeMode`, `pciBusID/pciDeviceID`; `cudaMemGetInfo` | Theoretical HBM bandwidth = 2 × memClock × busWidth/8 gives the roofline ceiling; SM count and shared-mem limits fix occupancy for the 6×256 geometry; `asyncEngineCount` says whether H2D/D2H can overlap; free memory bounds the largest N |
| **must** `-arch` recommendation | `sm_<major><minor>` printed once | The value the project Makefile gets |
| **must** context-creation cost | `steady_clock` around the first `cudaFree(0)` | This is the largest fixed GPU overhead; it must sit *outside* every timed region in the benchmark, and knowing its size explains why warmup is mandatory |
| **must** kernel launch latency | median of 200 empty-kernel launches + `cudaDeviceSynchronize`, events around each | Direct input to the "at what N does fixed overhead stop dominating" question |
| **must** event timer floor | `cudaEventElapsedTime` across two back-to-back records with no work | Resolution floor for reading small kernel times honestly |
| **must** vector add at three sizes: 1 MiB, 16 MiB, 256 MiB per buffer | events for H2D / kernel / D2H, `steady_clock` end-to-end, 1 warmup + 5 timed reps, median/min/stddev; effective GB/s = 3·bytes / kernel_ms | 1 MiB is launch-bound, 256 MiB is bandwidth-bound; the ratio of measured to theoretical HBM bandwidth is the first roofline data point |
| **must** pageable vs pinned host memory at 256 MiB | same path with `malloc` vs `cudaMallocHost` (`cudaFreeHost` paired) | Quantifies the PCIe ceiling the end-to-end crossover depends on; the project's own `cudaMallocHost` decision needs this |
| **must** host-side verification | every element checked, `PASS`/`FAIL`, non-zero exit on `FAIL` | A kernel that never ran gives a beautiful 0.00 ms |
| nice | one-shot large pinned allocation probe (4 GiB `cudaMallocHost`, freed immediately, time recorded) | Open question 3: whether ~61 GB pinned staging is plausible on a compute node |
| nice | `cudaDeviceGetAttribute(cudaDevAttrClockRate)` sampled before and after the 256 MiB reps | Cross-check against the `nvidia-smi` sampler |

CSV written by the program to `logs/hello_gpu-<jobid>.csv`, one row per **timed** rep:

```
timestamp,job_id,gpu_name,compute_cap,size_bytes,host_mem,rep,h2d_ms,kernel_ms,d2h_ms,total_ms,checksum
```

`host_mem ∈ {pageable,pinned}`. Warmup reps never reach the file. Derived quantities (GB/s,
medians) are computed by the reader, never stored, so the file follows the project's CSV rules.

### 5.3 Continuous GPU sampler (job script, background, whole run)

```bash
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,utilization.memory,clocks_throttle_reasons.active \
           --format=csv -lms 250 > logs/gpu-telemetry-$SLURM_JOB_ID.csv &
SAMPLER=$!
… srun ./bin/hello_gpu …
kill $SAMPLER
```

Why: a 250 ms trace of clocks, power and throttle reasons across the run shows whether the GPU
boosted, whether it ever throttled, and how long it takes to ramp from idle. The same sampler goes
into every future sweep job, where a clock dip mid-sweep would otherwise be invisible.

### 5.4 Scheduler telemetry (login node, after completion)

| Item | How | Why |
|---|---|---|
| **must** submit / start / end, queue wait, elapsed, node, exit code, MaxRSS, AllocTRES | `sacct -j <id> --format=JobID,State,ExitCode,Submit,Start,End,Elapsed,NodeList,MaxRSS,AllocTRES -P` | Queue wait is the real cost model on JARVIS; comparing it with the `sbatch --test-only` estimate tells us how much to trust that estimate when planning sweeps |
| **must** fairshare before and after | `sshare -u tdagan -U` | Shows how much one small job moves the user's priority |
| nice | `seff <id>` if installed | CPU/memory efficiency summary |

### 5.5 Optional tool-chain check (second job step, same job)

`compute-sanitizer --tool memcheck ./bin/hello_gpu --quick` (1 MiB size only). Verifies the
sanitizer is available under the module and works on the cluster; it is the tool `CLAUDE.md`
prescribes for every `--validate` build later. Skipped with a note if the binary is absent.

---

## 10. Code Changes Overview

All files are new. Nothing under `src/`, `include/`, or the project `Makefile` is created yet; the
smoke test lives in its own `smoke/` directory so Phase 0 can scaffold the real layout without
inheriting decisions from this task. The `CUDA_CHECK` macro, the event/`steady_clock` pattern and
the CSV discipline here are the preview of `include/cuda_utils.h`, `include/timing.h` and the
project CSV writer.

### `smoke/hello_gpu.cu` (new, ~260 lines)

```cpp
// hello_gpu.cu — JARVIS smoke test and hardware census.
// Device query, context-init cost, launch latency, vector add at three sizes with pageable and
// pinned host memory. Deliberately trivial; its numbers are plumbing checks, never benchmark results.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <cuda_runtime.h>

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

constexpr int    kThreadsPerBlock  = 256;
constexpr int    kWarmupReps       = 1;
constexpr int    kTimedReps        = 5;
constexpr int    kLaunchLatencyReps = 200;
constexpr size_t kSizesBytes[]     = {1u << 20, 16u << 20, 256u << 20};   // per buffer

__global__ void empty_kernel() {}

__global__ void vector_add(const float* a, const float* b, float* c, size_t n) {
    size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

struct RepTiming { float h2d_ms, kernel_ms, d2h_ms; double total_ms; double checksum; };

// print_versions()            runtime/driver version
// print_device_properties()   cudaDeviceProp block + theoretical HBM GB/s + arch=sm_XY line
// measure_context_init()      steady_clock around cudaFree(0)
// measure_launch_latency()    median of kLaunchLatencyReps empty launches
// measure_event_floor()       cudaEventElapsedTime with no work between records
// run_vector_add(size, pinned, csv)  warmup + timed reps; verify; append CSV rows; return medians
// probe_large_pinned()        optional 4 GiB cudaMallocHost, timed, freed
// main(argc, argv)            argv[1] = CSV path, "--quick" = 1 MiB only (sanitizer step)
//                             every cudaMalloc / cudaMallocHost freed on every exit path
//                             every launch followed by cudaGetLastError() + cudaDeviceSynchronize()
//                             exit code non-zero if any verification FAILs
```

Output contract (stdout): a `=== device ===` block of `key=value` lines, a `=== overhead ===`
block (`context_init_ms`, `launch_latency_us_median`, `event_floor_us`), then one aligned table per
size/host-memory combination with `median / min / stddev` for `h2d_ms kernel_ms d2h_ms total_ms`
and `kernel_GBps h2d_GBps d2h_GBps`, then `RESULT=PASS|FAIL`.

### `smoke/Makefile` (new)

```make
NVCC      ?= nvcc
ARCH      ?= sm_90
NVCCFLAGS  = -O3 -std=c++17 -arch=$(ARCH) -lineinfo -Xcompiler -Wall,-Wextra

bin/hello_gpu: hello_gpu.cu
	@mkdir -p bin
	$(NVCC) $(NVCCFLAGS) $< -o $@

clean:
	rm -rf bin
```

### `smoke/hello_gpu.sbatch` (new)

```bash
#!/bin/bash
#SBATCH --job-name=hello_gpu
#SBATCH --partition=gpu-h100sxm      # chosen by `sbatch --test-only` estimate; gpu-h100 is the fallback
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G                    # 3 × 256 MiB buffers + a 4 GiB pinned probe
#SBATCH --gres=gpu:1
#SBATCH --time=00:05:00
#SBATCH --output=logs/slurm-%j.out
#SBATCH --error=logs/slurm-%j.err
set -o pipefail
module load cuda12.8/toolkit
section() { echo; echo "=== $1 ==="; }

section job;        echo "host=$(hostname) date=$(date -Is) job=$SLURM_JOB_ID partition=$SLURM_JOB_PARTITION nodes=$SLURM_JOB_NODELIST cpus=$SLURM_CPUS_PER_TASK mem=$SLURM_MEM_PER_NODE"
section cpuset;     nproc; cat /sys/fs/cgroup/cpuset.cpus.effective 2>/dev/null || grep Cpus_allowed_list /proc/self/status
section cpu;        lscpu | grep -E 'Model name|^CPU\(s\)|Thread|Core|Socket|NUMA|MHz|L2|L3'
section toolchain;  nvcc --version | tail -1; gcc --version | head -1; uname -r; cat /etc/rocky-release; module list 2>&1
section identity;   cat BUILD_INFO; sha256sum hello_gpu.cu bin/hello_gpu
section limits;     ulimit -l; df -h /local 2>/dev/null || echo "/local: not present"; free -g
section gpu_static; nvidia-smi --query-gpu=index,uuid,name,compute_cap,memory.total,driver_version,vbios_version,pcie.link.gen.max,pcie.link.gen.current,pcie.link.width.max,pcie.link.width.current,clocks.max.sm,clocks.max.mem,power.limit,ecc.mode.current,compute_mode,persistence_mode,mig.mode.current --format=csv
section topology;   nvidia-smi topo -m
section tenants;    uptime; squeue -w "$SLURMD_NODENAME" -o "%i %u %C %b %T %M"; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
section gpu_before; nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw,pstate,utilization.gpu,utilization.memory,clocks_throttle_reasons.active --format=csv

nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,utilization.memory,clocks_throttle_reasons.active --format=csv -lms 250 > logs/gpu-telemetry-$SLURM_JOB_ID.csv &
SAMPLER=$!

section run;        srun ./bin/hello_gpu logs/hello_gpu-$SLURM_JOB_ID.csv; RC=$?
kill $SAMPLER 2>/dev/null

section gpu_after;  nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw,pstate,clocks_throttle_reasons.active --format=csv
section sanitizer;  command -v compute-sanitizer >/dev/null && srun compute-sanitizer --tool memcheck ./bin/hello_gpu /dev/null --quick || echo "compute-sanitizer not found"
section exit;       echo "hello_gpu_rc=$RC"; exit $RC
```

### `smoke/README.md` (new, short)

Purpose, the loop (rsync up, remote make, `--test-only`, sbatch, `sacct`, rsync logs down), the
log-file naming, and the statement that these timings are not results.

### `smoke/BUILD_INFO` (generated at push time, tracked)

`git rev-parse --short HEAD`, dirty flag, and push timestamp, written by the rsync step so the
log can name the exact source revision.

### `.gitignore`

No change needed: `bin/` is already ignored, so `smoke/bin/` is covered. `smoke/logs/` is tracked
on purpose (small, and it is the evidence for the environment doc).

---

## 11. Implementation Plan

### Phase 1: Write the application and build files (local, macOS)

- [x] **Task 1.1:** Create `smoke/hello_gpu.cu` per sections 5.2 and 10 (CUDA_CHECK on every call,
      launch checks, all device and pinned allocations freed on every path, events + `steady_clock`,
      warmup then median/min/stddev, per-rep CSV rows, host verification, `--quick` mode). ✓ 2026-09-29
      - `smoke/hello_gpu.cu` (389 lines). Clock, memory-clock and bus-width read through
        `cudaDeviceGetAttribute` because the matching `cudaDeviceProp` fields are deprecated in
        CUDA 12.x. First kernel launch timed separately (`first_launch_ms`) to expose the one-time
        lazy-module-loading cost that the 200-launch median hides. ✓
- [x] **Task 1.2:** Create `smoke/Makefile` with the single `NVCCFLAGS` variable. ✓ 2026-09-29 (`smoke/Makefile`, 12 lines)
- [x] **Task 1.3:** Create `smoke/hello_gpu.sbatch` per section 10 and `smoke/README.md`; create `smoke/logs/`. ✓ 2026-09-29
      - `smoke/hello_gpu.sbatch` (85 lines, `bash -n` clean); GPU NUMA node and local CPU list read from sysfs via the PCI bus id. `smoke/README.md` (29 lines). `smoke/logs/` created. ✓
- [x] **Task 1.4:** Local static check only (no CUDA on macOS): re-read against the CUDA quality
      gates in `CLAUDE.md` (bounds guard, widened index math, no early return past a barrier, paired frees). ✓ 2026-09-29
      - Host-side type check: `clang++ -std=c++17 -Wall -Wextra -fsyntax-only` against a host stub of
        the CUDA runtime API, clean. Real `nvcc` compile happens in Phase 2. Every `cudaMalloc` and
        `cudaMallocHost` has a paired free on the single return path; every launch is followed by
        `cudaGetLastError()` and a synchronize. ✓

### Phase 2: Push and compile on the JARVIS login node

- [x] **Task 2.1:** Write `smoke/BUILD_INFO`, then
      `rsync -avz --exclude bin --exclude logs smoke/ tdagan@jarvis.stevens.edu:~/cs801c/smoke/` ✓ 2026-09-29
      - `BUILD_INFO`: `git=e2de9d0` (clean; user committed the smoke files), pushed 18:22:12 EDT. ✓
- [x] **Task 2.2:** `ssh tdagan@jarvis.stevens.edu 'cd ~/cs801c/smoke && module load cuda12.8/toolkit && make ARCH=sm_90'`
      (compile on the login node is allowed; nothing is executed there). ✓ 2026-09-29
      - nvcc at `/cm/shared/apps/cuda12.8/toolkit/12.8.1/bin/nvcc`; zero warnings; `cuobjdump` shows `sm_90` cubins.
      - sha256 `hello_gpu.cu` 9bc56241…61f0f2, `bin/hello_gpu` 9830dc21…bde43c (1,028,632 B). ✓
- [x] **Task 2.3:** Record `sshare -u tdagan -U` (fairshare before). ✓ 2026-09-29
      - 18:22:50 EDT: RawUsage 0, FairShare 0.985423. ✓
- [x] **Task 2.4:** Dry-run both partitions with `sbatch --test-only hello_gpu.sbatch` and
      `--partition=gpu-h100`; pick the earlier estimated start and record both estimates. ✓ 2026-09-29
      - Queue: gpu-h100sxm 5 R / 16 PD (g013 mixed, rest allocated); gpu-h100 4 R / 16 PD (all allocated).
      - Estimate at 18:22:58: **gpu-h100sxm start 19:22:58 on g013** (~1 h); gpu-h100 start 04:12:09 next day on g001 (~9 h 49 m).
      - Chosen: gpu-h100sxm (script default, no change). ✓

### Phase 3: Submit and monitor (authorized deviation, see section 1)

- [x] **Task 3.1:** `sbatch hello_gpu.sbatch` from `~/cs801c/smoke`; record the job id and submit time. ✓ 2026-09-29
      - **Job 1187652**, submitted 18:23:40 EDT to gpu-h100sxm; PENDING (Priority). ✓
- [x] **Task 3.2:** Poll `squeue -j <id> -o "%T %M %R %N"` at an interval matched to the estimate
      (minutes when close, longer when far); stop when the job leaves the queue. ✓ 2026-09-29
      - PENDING (Priority → Resources) from 18:23:40; RUNNING on g013 at 19:23:24 (estimate was 19:22:58,
        26 s early); left queue 19:23:30. Queue wait 59 m 44 s, elapsed 6 s.
      - Monitor lessons: macOS limits SSH ControlPath to 104 bytes (use a short relative path), and the
        monitor shell is zsh, which does not word-split `$VAR`; run poll loops as explicit bash scripts. ✓
- [x] **Task 3.3:** `sacct -j <id> --format=JobID,State,ExitCode,Submit,Start,End,Elapsed,NodeList,MaxRSS,AllocTRES -P`
      and `sshare -u tdagan -U` (fairshare after); `seff <id>` if present. ✓ 2026-09-29
      - COMPLETED 0:0 for batch, step 0 (hello_gpu) and step 1 (compute-sanitizer). AllocTRES cpu=4, gpu=1, mem=16G, billing=20.
      - Fairshare RawUsage 0 → 119, FairShare factor unchanged at 0.985423. `seff` is installed
        (`/cm/shared/apps/slurm/current/bin/seff`): CPU efficiency 20.8 %, memory 7.89 MB of 16 GB.
      - Saved as `smoke/logs/sched-1187652.txt`. ✓
- [x] **Task 3.4:** `rsync -avz tdagan@jarvis.stevens.edu:~/cs801c/smoke/logs/ smoke/logs/` ✓ 2026-09-29
      - `slurm-1187652.out` (7,468 B), `.err` (empty), `hello_gpu-1187652.csv` (20 rows = 4 × 5, no warmups),
        `gpu-telemetry-1187652.csv` (19 samples, 19:23:25.1–19:23:29.6). ✓

### Phase 4: Report

- [x] **Task 4.1:** Chat report with numbers: node and tenants, GPU identity (name, cc, VRAM,
      driver, PCIe gen×width, ECC, compute mode), NUMA placement of the job's cores vs the GPU,
      measured vs theoretical HBM bandwidth at 256 MiB, pageable vs pinned PCIe bandwidth, launch
      latency, context-init cost, event floor, clock/temperature/throttle trace summary, queue wait
      vs `--test-only` estimate, elapsed, fairshare delta. ✓ 2026-09-29 (delivered in chat with the Phase 3 recap)
- [x] **Task 4.2:** Append a "First GPU job (2026-09-29, job <id>)" section to
      `ai_docs/docs/jarvis/09_verified_environment.md`; resolve the answered open questions in
      `07_project_playbook.md` and `README.md`; note anything that should change the Phase 0 plan
      (e.g. NUMA binding flags for the sweep job, `--mem` semantics, pinned-memory feasibility). ✓ 2026-09-29
      - `ai_docs/docs/jarvis/09_verified_environment.md`: new section "First GPU job (2026-09-29, job 1187652)"
        (scheduling, GPU, host, NUMA placement, measured table, clocks, tools).
      - `README.md` and `07_project_playbook.md`: answered questions moved out of "Still open"; new open
        question on GPU-local binding (`--gres-flags=enforce-binding`); `--mem` marked verified in the sweep row.
      - `cheat_sheet.md`: `seff` marked installed. ✓
      - Phase 0 inputs: request GPU-local cores for timed sweeps; pinned host memory for timed transfers,
        allocated outside timed regions; expect launch-latency-bound kernels at N = 100.
- [x] **Task 4.3:** Present the 🎉 Implementation Complete message and offer the code review. ✓ 2026-09-29

### Code Review (2026-09-29)

Findings, all fixed in `smoke/` and compiled clean on the login node (`hello_gpu.cu` sha256 39a0c390…a3b3cd):

1. **Context creation was not measured.** `cudaSetDevice(0)` ran before the timed `cudaFree(nullptr)`
   and had already created the primary context, so job 1187652 reported 0.016 ms. Fixed: the timed
   region now wraps `cudaSetDevice(0)` + `cudaFree(nullptr)` as the first context-creating calls, and
   driver initialisation (`cudaGetDeviceCount`) is timed separately as `driver_init_ms`.
2. **Mislabelled metric.** Events around an empty kernel measure its GPU-side span, not the host's
   launch cost. Renamed to `empty_kernel_gpu_span_us_*`; the host round trip is `launch_to_sync_host_us_median`.
   `09_verified_environment.md` wording corrected.
3. **Sanitizer errors could not fail the job.** Step 1's exit code was ignored. Now
   `--error-exitcode 99`, captured as `SAN_RC`, and the job exits non-zero if either step fails.
4. **CSV checksum truncated** to 6 significant digits (`1.02979e+11`). CSV stream now uses
   `std::setprecision(12)`; timings keep full event resolution too.
5. **README dirty check** ignored untracked files. Now matches the check used for the real push.

Passed: `CUDA_CHECK` on every API call; `cudaGetLastError()` after every launch followed by a
synchronize; every `cudaMalloc`/`cudaMallocHost` paired with `cudaFree`/`cudaFreeHost` on the single
return path; widened index math; bounds guard; warmups excluded from the CSV; one flags variable;
no `-G`. No barrier or shared memory, so the `__syncthreads` gates do not apply.

Noted for Phase 0, not a defect here: the 1 MiB reps started within ~0.5 s of the GPU leaving its
345 MHz idle clock, and the 250 ms sampler cannot show whether they ran at full clock. The benchmark's
warmup should run long enough to reach boost clocks, and every sweep job should keep the sampler.

### Verification

- [ ] `make ARCH=sm_90` clean on the login node (same flag set the project will use)
- [ ] Job state COMPLETED, exit code 0:0, `RESULT=PASS` for every size/host-memory combination, `.err` empty apart from module noise
- [ ] `nvidia-smi` compute_cap in the log matches the `arch=` line the program prints
- [ ] `hello_gpu-<id>.csv` has exactly 5 rows per (size, host_mem) combination, no warmup rows
- [ ] `gpu-telemetry-<id>.csv` has samples spanning the whole `run` section

**Time Estimate:** ~1 h of work plus queue wait (last probe estimated ≈ 1 h 20 min on `gpu-h100sxm`).

### What this task does NOT do

- No project `Makefile`, `src/`, or `include/` (Phase 0 of the roadmap owns those).
- No benchmark numbers: every timing here is a plumbing or hardware-census reading and is never copied into `results/`.
- No `nsys`/`ncu`, no interactive `srun` shell, no multi-GPU.

### Phase 5: Second run and comparison (user-approved 2026-09-29)

- [x] **Task 5.1:** Add `#SBATCH --gres-flags=enforce-binding`; push; rebuild (up to date,
      `hello_gpu.cu` 39a0c390…a3b3cd, `bin/hello_gpu` e22c6b0b…b1a7b, sbatch e1601df8…2a663).
      `BUILD_INFO` = `2a60e1d-dirty` (review fixes uncommitted). ✓ 2026-09-29
- [x] **Task 5.2:** Dry run at 20:43:45: gpu-h100sxm 5 R / 21 PD, estimate 07:28:47 next day on g013;
      gpu-h100 estimate 04:12:09 on g001. The same SXM estimate without the binding flag, so the flag
      does not delay scheduling. Chose gpu-h100sxm for a like-for-like comparison with job 1187652. ✓ 2026-09-29
- [x] **Task 5.3:** Submitted **job 1187770** at 20:44:06 EDT. ✓ 2026-09-29
- [x] **Task 5.4:** Monitor, collect `sacct`/`sshare`/`seff`, pull logs. ✓ 2026-10-01
      - Started 21:42:51 on g013 (wait 58 m 45 s, ~9 h 46 m earlier than the dry-run estimate), elapsed 6 s,
        COMPLETED 0:0 for batch, hello_gpu and compute-sanitizer steps. FairShare 0.985 → 0.283.
      - Watcher lost DNS for `jarvis.stevens.edu` from 21:32 on 2026-09-29 until 08:43 on 2026-10-01
        (Mac offline); the job was unaffected. Logs in `smoke/logs/*-1187770.*`, `sched-1187770.txt`. ✓
- [x] **Task 5.5:** Compare with job 1187652: context/driver init, binding result (cpuset vs GPU
      `local_cpulist`), bandwidths, launch figures, clocks; update `09_verified_environment.md`. ✓ 2026-10-01
      - Comparison table and findings in `09_verified_environment.md` ("Second GPU job").
      - `enforce-binding` is a no-op: gres.conf has no `Cores=`. Context creation ≈ 123 ms.
        Pinned and device-side figures reproduce within 1 %; pageable transfers moved 5 %.
      - Remaining measurement gap: `driver_init_ms` is still not a valid reading (driver initialised
        during the version query). Not worth a third job; documented.
