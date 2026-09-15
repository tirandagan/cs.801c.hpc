# GPU Environment & Runtime Debugging Guide

## Overview

This guide provides comprehensive troubleshooting steps and CLI commands for debugging the CUDA development environment and runtime failures for the vector similarity benchmark — on a remote Linux GPU host or a university cluster reached over SSH from your Mac. Use it after (or during) `setup_environment.md`, and any time `make`, the benchmark binary (default `vecsim`, or as chosen in `ai_docs/prep/project_name.md`), or a cluster job misbehaves.

**Execution note:** All diagnostic commands below are safe to run at any time (the AI assistant may run them directly, or via `ssh <host> '<command>'`). Long benchmark sweeps, profiling sessions (`nsys`, `ncu`), and anything submitted to a cluster scheduler (`sbatch`/`srun`) remain 👤 user-run steps — benchmark runs must be controlled by the user for machine-state consistency (thermal state, contention) and cluster etiquette.

## Quick Diagnostic Commands

### 1. GPU Visibility and Driver State

```bash
# The single most important command -- run this first, always
nvidia-smi

# Machine-readable one-liner for logs and CSVs
nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total,memory.used,utilization.gpu,temperature.gpu --format=csv
```

**How to read `nvidia-smi` output:**

```
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 560.35.03              Driver Version: 560.35.03      CUDA Version: 12.6     |
|-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|=========================================+========================+======================|
|   0  NVIDIA GeForce RTX 3080        Off |   00000000:01:00.0 Off |                  N/A |
| 30%   41C    P8             21W /  320W |     312MiB /  10240MiB |      0%      Default |
+-----------------------------------------+------------------------+----------------------+
```

- **Driver Version** (top left): the installed kernel driver. This is the hard ceiling for everything else.
- **CUDA Version** (top right): the **maximum CUDA runtime this driver supports** — NOT the toolkit you have installed. A machine can show `CUDA Version: 12.6` and have no `nvcc` at all.
- **Memory-Usage**: `used / total` VRAM. At the N=100 baseline the workload is under 1 MiB (100 candidates × 1,536 dims × 4 bytes ≈ 600 KiB), but the candidate-count sweep tops out at ~586 MiB of candidate data at N=100,000 (spec §13.2, §15.1) — so check `memory.free` covers the largest sweep point, and treat other high usage as someone else's process.
- **GPU-Util**: instantaneous utilization. Non-zero at idle means a competing process — bad for timing runs.
- **Temp / Perf**: temperature and performance state (`P0` = full clocks, `P8` = idle). Sustained high temperature causes clock throttling and noisy benchmark numbers (see Advanced section).
- **Processes table** (bottom, not shown above): every PID currently holding the GPU. Should be empty (or only `Xorg`) before a timing session.

### 2. Toolkit Version vs Driver-Supported Version

```bash
# Toolkit (compiler) version -- what your binaries will REQUIRE
nvcc --version
# Look for the line: "Cuda compilation tools, release 12.4, V12.4.131"

# Driver-supported max runtime -- what the machine can PROVIDE
nvidia-smi --query-gpu=driver_version --format=csv,noheader
nvidia-smi | grep "CUDA Version"

# The rule: toolkit release (nvcc) must be <= the CUDA Version nvidia-smi reports.
# If nvcc says 12.6 and nvidia-smi says CUDA Version: 11.8, your binaries will not run (see Issue 1).
```

### 3. PATH and Library Path

```bash
# Is nvcc reachable, and from where?
which nvcc
echo $PATH

# Which CUDA runtime libraries does the dynamic linker know about?
ldconfig -p | grep -i cuda
ldconfig -p | grep libcudart

# What is LD_LIBRARY_PATH right now?
echo $LD_LIBRARY_PATH

# What does the built binary actually link against?
ldd bin/vecsim | grep -i cuda
```

A typical healthy install has `nvcc` at `/usr/local/cuda/bin/nvcc` (a symlink to `/usr/local/cuda-XX.X/`) and `libcudart` under `/usr/local/cuda/lib64/`. If `which nvcc` prints nothing, go to Issue 2.

### 4. Compile-and-Run Device Probe

The fastest end-to-end test of driver + toolkit + hardware together. Create, compile, and run this minimal probe (ten lines of logic):

```cpp
// probe.cu -- minimal CUDA sanity probe.  Build & run:  nvcc probe.cu -o probe && ./probe
#include <cstdio>
#include <cuda_runtime.h>
int main() {
    int n = 0;
    cudaError_t err = cudaGetDeviceCount(&n);
    if (err != cudaSuccess) { printf("FAIL: %s\n", cudaGetErrorString(err)); return 1; }
    cudaDeviceProp p;
    for (int i = 0; i < n; ++i) {
        cudaGetDeviceProperties(&p, i);
        printf("GPU %d: %s (sm_%d%d, %.1f GiB, %d SMs)\n", i, p.name,
               p.major, p.minor, p.totalGlobalMem / 1073741824.0, p.multiProcessorCount);
    }
    return n == 0;
}
```

```bash
# Expected output (example):
# GPU 0: NVIDIA GeForce RTX 3080 (sm_86, 9.8 GiB, 68 SMs)
nvcc probe.cu -o probe && ./probe
```

- **Compiles but prints `FAIL: ...`** → runtime/driver problem (Issues 1 or 3), not a compiler problem.
- **Does not compile** → toolkit/PATH problem (Issue 2).
- **Prints a GPU line** → environment is healthy; note the `sm_XY` value, it is your `-arch` target.

### 5. System Identification

```bash
# Kernel and architecture
uname -a

# Distribution and version (drives which install instructions apply)
cat /etc/os-release

# Host compiler nvcc will delegate to (must be a version this toolkit supports)
gcc --version

# Was the driver built for the RUNNING kernel? (breaks silently after kernel updates)
dkms status 2>/dev/null | grep -i nvidia
```

### 6. Cluster Module System (SLURM / Lmod sites)

```bash
# What CUDA toolkits does the site provide?
module avail cuda

# What is loaded in THIS shell right now?
module list

# Load a specific version (match what you compiled with!)
module load cuda/12.4

# Show what a module actually changes (PATH, LD_LIBRARY_PATH, CUDA_HOME)
module show cuda/12.4
```

On clusters, `module load` is the supported way to get `nvcc` — do not hand-edit `PATH` to point into `/opt/...` toolkit trees. Remember that **login nodes usually have no GPU**: `nvcc` works there but `nvidia-smi` and `./probe` fail until you are on a compute node (see Issue 4).

## Common Issues and Solutions

### 1. Driver/Toolkit Version Mismatch

#### Symptoms

```
CUDA driver version is insufficient for CUDA runtime version
cudaGetDeviceCount failed: insufficient driver
cudaErrorInsufficientDriver (error 35)
```

#### Why This Happens

Every CUDA binary carries a runtime requirement stamped by the **toolkit that compiled it** (`nvcc --version`). The **installed kernel driver** supports runtimes only up to the "CUDA Version" that `nvidia-smi` reports. Three version numbers are in play:

```
1. Driver version            (nvidia-smi, top left)   -- installed kernel module
2. Driver's max CUDA runtime (nvidia-smi, top right)  -- ceiling the driver supports
3. Toolkit version           (nvcc --version)         -- what your binary requires
```

The rule is simply: **(3) must be <= (2)**. Drivers are backward compatible — a driver reporting `CUDA Version: 12.6` happily runs binaries built with toolkits 11.x and 12.0–12.6. The error above means the binary was built with a toolkit **newer** than the driver's ceiling: e.g., you compiled with `nvcc` 12.6 on a machine whose old driver only supports 11.8.

#### Debugging Commands

```bash
# The two numbers to compare
nvcc --version | grep release
nvidia-smi | grep "CUDA Version"

# On clusters: which toolkit module is loaded vs what the compute node's driver supports
module list
srun --gres=gpu:1 nvidia-smi | grep "CUDA Version"

# Confirm the binary is the problem (probe compiled with same toolkit will fail identically)
nvcc probe.cu -o probe && ./probe
```

#### Solutions

```bash
# Option A (preferred on machines you administer): upgrade the driver
# Ubuntu example -- installs the current driver branch, then reboot
sudo apt-get update && sudo apt-get install -y cuda-drivers
sudo reboot

# Option B (no sudo / clusters): compile with an OLDER toolkit that the driver supports
module avail cuda                 # find one <= the driver's CUDA Version
module load cuda/11.8
make clean && make                # ALWAYS clean -- stale objects carry the old requirement

# Option C (datacenter GPUs only): the forward-compatibility package
# 'cuda-compat-XX-X' lets newer runtimes run on older datacenter drivers (Tesla/A100/H100 class).
# Not available for GeForce cards -- prefer A or B.
```

**⚠️ CRITICAL:** After changing toolkit or driver versions, always `make clean && make`. Object files compiled against the old toolkit will otherwise be linked into the new binary and reintroduce the mismatch (see Recovery Procedures).

### 2. `nvcc: command not found` / PATH & LD_LIBRARY_PATH Setup

#### Symptoms

```
nvcc: command not found
make: nvcc: No such file or directory
error while loading shared libraries: libcudart.so.12: cannot open shared object file
```

#### Debugging Commands

```bash
# Is a toolkit installed at all? (PATH problem vs install problem)
ls /usr/local/ | grep cuda
ls /usr/local/cuda/bin/nvcc

# On clusters -- is it behind a module?
module avail cuda

# What PATH does your CURRENT shell have?
echo $PATH | tr ':' '\n' | grep -n cuda

# The killer comparison: interactive vs non-interactive SSH shell (see gotcha below)
ssh gpubox 'echo $PATH'          # non-interactive -- often MISSING the cuda entry
ssh gpubox                        # then run: echo $PATH   -- interactive, has it
```

#### Solutions

```bash
# Machines you administer: add the standard exports (adjust version to your install)
export PATH=/usr/local/cuda/bin${PATH:+:${PATH}}
export LD_LIBRARY_PATH=/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}

# Persist them -- but READ THE GOTCHA BELOW before choosing where in ~/.bashrc they go

# Clusters: never hand-edit PATH; load the module instead
module load cuda/12.4
# ...and put that module load line inside every job script, not only your login shell

# Belt-and-braces fix that works everywhere: give make the full path
make NVCC=/usr/local/cuda/bin/nvcc
# (The project Makefile uses `NVCC ?= nvcc`, so this override always wins.)
```

**⚠️ CRITICAL: The Non-Interactive SSH Shell Gotcha**

`ssh gpubox` works and `nvcc` is found — but `ssh gpubox make` (the exact form your Mac-side sync loop uses) fails with `nvcc: command not found`. This is not flakiness; it is shell startup behavior. `ssh host command` runs a **non-interactive** shell, which either skips `~/.bashrc` entirely (some distros) or hits the interactivity guard at the **top** of `~/.bashrc` and returns before ever reaching exports appended at the bottom.

```bash
# ❌ WRONG - exports appended at the BOTTOM of ~/.bashrc (below the interactivity guard)
#    Interactive ssh works; `ssh gpubox make` fails with "nvcc: command not found"
case $- in
    *i*) ;;
      *) return;;              # non-interactive shells stop reading HERE...
esac
# ... 100 lines of prompt/alias setup ...
export PATH=/usr/local/cuda/bin:$PATH        # ...so this line never runs over plain ssh

# ✅ CORRECT - exports at the TOP of ~/.bashrc, ABOVE the guard
export PATH=/usr/local/cuda/bin${PATH:+:${PATH}}
export LD_LIBRARY_PATH=/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}
case $- in
    *i*) ;;
      *) return;;
esac
```

```bash
# ✅ ALSO CORRECT - force a login shell for one-off remote builds (reads ~/.profile)
ssh gpubox 'bash -lc "cd ~/cs.801c.hpc && make"'

# ✅ ALSO CORRECT - bypass PATH entirely in the build command
ssh gpubox 'cd ~/cs.801c.hpc && make NVCC=/usr/local/cuda/bin/nvcc'
```

The same trap exists on clusters: a `module load cuda` in your interactive `.bashrc` is **not** in effect inside `sbatch` job scripts. Put `module load cuda/X.Y` inside every job script.

### 3. No CUDA-Capable Device / Wrong `-arch=sm_XX`

#### Symptoms

```
no CUDA-capable device is detected            (cudaErrorNoDevice, error 100)
NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.
no kernel image is available for execution on the device   (error 209)
```

These are two different problems that look similar:

- **Errors 100 / "couldn't communicate"** = the machine (or this shell) cannot see a working GPU at all: driver not loaded, kernel updated without a driver rebuild, you are on a GPU-less login node, or `CUDA_VISIBLE_DEVICES` is set to nothing.
- **Error 209 ("no kernel image")** = the GPU is fine, but your binary contains **no machine code for this GPU's architecture**. You compiled with `-arch=sm_90` and the card is an `sm_86` — the binary physically lacks a runnable kernel image. (Compiling for an *older* arch usually still works, because `nvcc -arch=sm_XX` also embeds PTX that the driver JIT-compiles forward — at the cost of a slow first launch.)

#### Debugging Commands

```bash
# Is the driver loaded and a GPU present?
nvidia-smi
lspci | grep -i nvidia
dkms status | grep -i nvidia          # "installed" for the RUNNING kernel? (uname -r)

# Is something masking the device from this process?
echo $CUDA_VISIBLE_DEVICES            # empty string "" hides ALL GPUs; unset is fine

# Find the GPU's actual compute capability (three equivalent ways)
nvidia-smi --query-gpu=name,compute_cap --format=csv
./probe                               # from Quick Diagnostics #4 -- prints sm_XY
nvcc --list-gpu-arch                  # what THIS toolkit can target

# What arch was the binary actually built for?
cuobjdump --list-elf bin/vecsim | head
```

#### Solutions

```bash
# Wrong -arch: rebuild for the real architecture reported above
make clean && make ARCH=sm_86         # the project Makefile takes ARCH=sm_XX

# On clusters with mixed GPU generations: build one image per arch you might land on
# (or target the oldest one and accept PTX JIT on newer nodes)
nvcc -gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 ...

# On a login node: there is no GPU here by design -- get a compute node first
srun --gres=gpu:1 --pty nvidia-smi

# Driver not loaded after a kernel update: rebuild/reinstall the driver (see Recovery)
sudo apt-get install --reinstall cuda-drivers && sudo reboot

# Accidentally masked device
unset CUDA_VISIBLE_DEVICES
```

**Why `-arch` matters for the benchmark:** the wrong value doesn't only cause error 209 — an older-than-necessary arch silently runs through JIT-compiled PTX, distorting the first timed repetition. Set `ARCH=sm_XY` to the exact value the probe prints, and record it in `ai_docs/prep/environment.md` so every run of the three implementations (CPU serial, GPU serial, GPU parallel) is compiled identically.

### 4. Remote-Access & Cluster Issues

#### Symptoms

```
Permission denied (publickey).
ssh: connect to host ... port 22: Operation timed out
squeue shows my job PENDING forever
the terminal garbles / Ctrl-C doesn't work in remote interactive programs
edits made on the Mac aren't in the build on the remote
```

#### Debugging Commands

```bash
# From the Mac: verbose SSH shows exactly which keys were offered and why they failed
ssh -v gpubox 2>&1 | grep -E "Offering|Authentications|denied"

# Key inventory on the Mac
ls -l ~/.ssh/id_ed25519 ~/.ssh/id_ed25519.pub
ssh-add -l

# On the cluster: why is my job pending? (REASON column is the answer)
squeue -u $USER
squeue -j <jobid> --start          # scheduler's estimate of start time
sinfo -p gpu                       # are any GPU nodes idle at all?
```

#### Solutions

```bash
# --- SSH key setup (run on the Mac) ---
ssh-keygen -t ed25519 -C "tiran@mac"           # accept default path; passphrase recommended
ssh-copy-id gpubox                              # or paste the .pub line into remote ~/.ssh/authorized_keys

# ~/.ssh/config entry so every command below can say just "gpubox"
cat >> ~/.ssh/config << 'EOF'
Host gpubox
    HostName gpu.example.edu
    User tiran
    IdentityFile ~/.ssh/id_ed25519
EOF

# The end-to-end access test
ssh gpubox nvidia-smi

# Interactive remote programs need a TTY -- force one with -t
ssh -t cluster 'srun --partition=gpu --gres=gpu:1 --pty bash'

# --- Mac -> remote sync (choose ONE and stick to it) ---
# rsync push (fast inner loop; excludes generated dirs)
rsync -avz --delete --exclude '.git' --exclude 'bin' --exclude 'build' --exclude '.venv' \
    ~/dev/stevens/cs.801c.hpc/ gpubox:~/cs.801c.hpc/

# ...then build remotely (note bash -lc, per the Issue 2 gotcha)
ssh gpubox 'bash -lc "cd ~/cs.801c.hpc && make"'

# ...and pull timing CSVs back for analysis/ scripts on the Mac
rsync -avz gpubox:~/cs.801c.hpc/results/ ~/dev/stevens/cs.801c.hpc/results/

# git push/pull alternative (better history, slower inner loop)
git add -A && git commit -m "wip: kernel bounds guard" && git push
ssh gpubox 'bash -lc "cd ~/cs.801c.hpc && git pull && make"'

# --- SLURM basics ---
sinfo                                           # partitions and node states
srun --partition=gpu --gres=gpu:1 --pty bash    # interactive GPU shell (short tests only)
sbatch job.sh && squeue -u $USER                # batch submission + status
scancel <jobid>                                 # kill a job
```

A minimal `sbatch` script skeleton for benchmark runs (👤 user-run — the AI assistant prepares it but never submits it):

```bash
#!/bin/bash
#SBATCH --job-name=vecsim
#SBATCH --partition=gpu              # check real partition names with: sinfo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=results/slurm-%j.out

module load cuda/12.4                # MUST match the module used to compile
cd "$SLURM_SUBMIT_DIR"
./bin/vecsim --csv results/run_${SLURM_JOB_ID}.csv
```

**"Why is my job pending?"** — decode the `REASON` column from `squeue`:

- `(Resources)` — normal queueing; no GPU node is free yet. Check `squeue -j <id> --start`.
- `(Priority)` — jobs ahead of you outrank you. Requesting less `--time` often lets the backfill scheduler slot you in sooner.
- `(QOSMaxGRESPerUser)` / `(AssocGrpGRES)` — you've hit a per-user GPU cap; wait or cancel an old job.
- `(PartitionTimeLimit)` / `(PartitionConfig)` — your request exceeds what the partition allows (e.g., `--time` too large, wrong partition). Fix the `#SBATCH` lines; the job will never start as-is.
- `(ReqNodeNotAvail)` — a named node is down/reserved; drop node-specific constraints.

**Cluster etiquette:** compile on login nodes, run on compute nodes. Never execute `./bin/vecsim` timing runs on a shared login node — results are garbage under contention and admins will notice.

### 5. Runtime Failures (Out-of-Memory, Illegal Memory Access)

#### Symptoms

```
out of memory                                   (cudaErrorMemoryAllocation, error 2)
an illegal memory access was encountered        (error 700)
misaligned address                              (error 716)
CUDA_CHECK failure at src/gpu_parallel.cu:88 -- but line 88 is a cudaMemcpy?!
scores are all 0.0 / NaN with no error at all
```

#### Debugging Commands

```bash
# --- Out of memory: is it really full, and whose fault is it? ---
nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv

# Size the expectation to the sweep point (spec §13.2, §15.1): ~606 KiB at the N=100
# baseline, but ~586 MiB of candidates (plus ~4.6 MiB of 6N-partials buffers) at N=100,000.
# OOM at N=100 is a leak (cudaMalloc in a repetition loop without cudaFree, including the
# partials buffers between the two kernels). OOM at N=100,000 can be real capacity on a
# crowded GPU -- verify memory.free >= ~700 MiB before blaming the code.

# --- Illegal memory access: localize it, then let the sanitizer name it ---
CUDA_LAUNCH_BLOCKING=1 ./bin/vecsim --validate
compute-sanitizer --tool memcheck ./bin/vecsim --validate

# Rebuild with line info first so the sanitizer reports SOURCE LINES, not just offsets
make clean && make EXTRA_NVCC_FLAGS=-lineinfo   # the project Makefile's debug hook
```

**Why the error appears on the "wrong" line:** kernel launches are asynchronous. The launch returns immediately, and error 700 from the kernel surfaces at the **next** CUDA API call — typically the `cudaMemcpy` or `cudaDeviceSynchronize` after it, which is where `CUDA_CHECK` fires. `CUDA_LAUNCH_BLOCKING=1` forces every launch to complete before returning, so the failing check moves to the actual kernel. It slows execution — use it for debugging, never for timed runs.

**`compute-sanitizer` walkthrough** — example output and how to read it:

```
========= COMPUTE-SANITIZER
========= Invalid __global__ read of size 4 bytes
=========     at similarity_kernel(const float *, const float *, float *)+0x1a0
=========     by thread (255,0,0) in block (599,0,0)
=========     Address 0x7f2c44096000 is out of bounds
=========     and is 4 bytes after the nearest allocation of size 614400 bytes
=========
========= ERROR SUMMARY: 1 error
```

Interpretation, line by line:

- **`Invalid __global__ read of size 4 bytes`** — a read of one `float` from global memory, outside any allocation.
- **`at similarity_kernel(...)`** — which kernel (with `-lineinfo`, this line also shows `src/gpu_parallel.cu:NN`).
- **`by thread (255,0,0) in block (599,0,0)`** — the *last* thread of the *last* block. Edge threads faulting is the signature of an off-by-one or a missing bounds guard in the index math.
- **`4 bytes after the nearest allocation of size 614400 bytes`** — 614,400 bytes is exactly the candidate matrix at the N=100 baseline (100 × 1,536 floats × 4 bytes; it scales with the sweep's N). The thread read one element past its end: the dimension/candidate index computed from `blockIdx.x`/`threadIdx.x` walked off the buffer.

#### Solutions

```bash
# OOM from a leak: pair every cudaMalloc with cudaFree, then prove it clean
compute-sanitizer --leak-check full ./bin/vecsim --validate
# Expected final line: "LEAK SUMMARY: 0 bytes leaked in 0 allocations"

# OOM from a crowded shared GPU: identify and wait out (or politely ask about) the owner
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv

# Illegal access: fix the index math the sanitizer pointed at -- typical repairs:
#   * add the bounds guard:            if (dim < 1536 && candidateID < N) { ... }   // any sweep N
#   * fix the block decomposition:     candidateID = blockIdx.x / 6; chunkID = blockIdx.x % 6;
#   * size shared memory to the block: __shared__ float sharedDot[256];  // == blockDim.x
# Then re-run compute-sanitizer until: "ERROR SUMMARY: 0 errors"
```

**Silent wrong answers (0.0 / NaN, no error):** usually a missing `cudaGetLastError()` + `cudaDeviceSynchronize()` after the launch (the kernel never ran and nobody noticed), or a `__syncthreads()` placed inside a divergent branch corrupting the shared-memory reduction. Every kernel launch in this project must be followed by both checks — that is a project quality gate, and `bugfix.md` / `task_template.md` are the escalation paths once the environment itself is ruled out.

## Advanced Debugging Techniques

### 1. Thermal and Clock Inspection (Benchmark-Variance Killer)

```bash
# Live per-second dashboard: SM/mem utilization, temperature, power, clocks
nvidia-smi dmon -s pucm
# Columns: pwr temp sm mem ... mclk pclk -- watch pclk (core clock) during a run

# Current vs maximum clocks, plus WHY they differ
nvidia-smi -q -d CLOCK
nvidia-smi -q -d PERFORMANCE | grep -E -A 12 "Clocks (Event|Throttle) Reasons"
```

**Why this matters for the benchmark:** if `SW Thermal Slowdown: Active` appears, the GPU is running below its rated clocks and your kernel times inflate mid-session. Symptoms in the data: repetition 1 is fast, repetitions 8–10 drift slower, or morning runs beat afternoon runs. Countermeasures: fixed warmup runs before the ≥ 5 timed repetitions (medians reported, per spec §17), cooling pauses between the three implementations, and recording clock/temperature into every results CSV (see Preventive Monitoring) so drift is visible in `analysis/` plots instead of silently poisoning speedup ratios.

### 2. `cuda-gdb` Quick Intro

```bash
# Debug build: -G (device debug, disables optimization) + -g (host debug)
nvcc -G -g -arch=sm_86 src/gpu_parallel.cu src/main.cpp -Iinclude -o bin/vecsim_dbg

cuda-gdb ./bin/vecsim_dbg
(cuda-gdb) break similarity_kernel          # break at kernel entry
(cuda-gdb) run --validate
(cuda-gdb) info cuda kernels                # what's on the device
(cuda-gdb) cuda block 599 thread 255        # jump to the suspect edge thread
(cuda-gdb) print threadIdx.x
(cuda-gdb) print candidate[candidateID * 1536 + dim]
(cuda-gdb) continue
```

Use `-G` builds only for correctness hunting — `-G` disables device optimizations and makes timings meaningless. Never report numbers from a `-G` binary.

### 3. `-lineinfo`: Line Numbers Without the Slowdown

```bash
# Adds source-line mapping for compute-sanitizer and profilers, keeps -O3 semantics
nvcc -O3 -lineinfo -arch=sm_86 ...
```

`-lineinfo` is the everyday choice: sanitizer reports show `src/gpu_parallel.cu:42` instead of raw offsets, and (unlike `-G`) performance stays close enough to production that a debug rebuild doesn't invalidate your mental model. Reasonable to leave on for all development builds; strip for the final recorded runs if you want maximum-clean flags — but then keep flags identical across all three implementations.

## Preventive Monitoring

### 1. Pre-Benchmark Environment Check Script

Run this before **every** timing session — it catches nine out of ten "why are today's numbers different" mysteries before they reach the CSV:

```bash
cat > check_env.sh << 'EOF'
#!/bin/bash
# Pre-benchmark environment check -- run before every timing session
set -u
FAIL=0

echo "=== 1. GPU visible ==="
if ! nvidia-smi > /dev/null 2>&1; then
    echo "❌ nvidia-smi failed -- no driver or no GPU (see gpu_env_debugging.md Issue 3)"
    exit 1
fi
nvidia-smi --query-gpu=name,driver_version,compute_cap,temperature.gpu,clocks.sm,memory.used,memory.free --format=csv
FREE_MIB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
if [ "$FREE_MIB" -lt 700 ]; then echo "⚠️  Only ${FREE_MIB} MiB VRAM free -- the N=100,000 sweep point needs ~586 MiB of candidate data (spec §13.2)"; FAIL=1; fi

echo "=== 2. Toolkit on PATH ==="
if ! command -v nvcc > /dev/null 2>&1; then
    echo "❌ nvcc not found (see gpu_env_debugging.md Issue 2)"; FAIL=1
else
    nvcc --version | grep release
fi

echo "=== 3. Competing GPU processes ==="
PROCS=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)
if [ -n "$PROCS" ]; then
    echo "⚠️  GPU is busy -- timing runs will be contaminated:"; echo "$PROCS"; FAIL=1
else
    echo "✅ GPU idle"
fi

echo "=== 4. Throttle state ==="
nvidia-smi -q -d PERFORMANCE | grep -E -A 12 "Clocks (Event|Throttle) Reasons" | grep -E "Active|Reasons" | head -12

echo "=== 5. Binary freshness ==="
if [ -x bin/vecsim ]; then
    STALE=$(find src include -newer bin/vecsim \( -name '*.cu' -o -name '*.cpp' -o -name '*.h' \) 2>/dev/null)
    if [ -n "$STALE" ]; then echo "⚠️  sources newer than bin/vecsim -- run make:"; echo "$STALE"; FAIL=1
    else echo "✅ bin/vecsim up to date"; fi
else
    echo "⚠️  bin/vecsim not built yet"; FAIL=1
fi

if [ $FAIL -eq 0 ]; then echo "✅ Environment check passed -- safe to benchmark"
else echo "❌ Fix the items above before recording numbers"; exit 1; fi
EOF
chmod +x check_env.sh
```

### 2. Pin Toolkit Versions

```bash
# Record the versions once (setup_environment.md Phase 6 writes them to ai_docs/prep/environment.md)
nvcc --version | grep release
nvidia-smi --query-gpu=driver_version --format=csv,noheader

# Machines you administer: hold the packages so `apt upgrade` can't silently move them mid-project
sudo apt-mark hold cuda-toolkit-12-6 cuda-drivers

# Clusters: pin the exact module in job scripts -- never `module load cuda` (unversioned)
module load cuda/12.4
```

Comparing a speedup measured under toolkit 12.4 against one measured under 12.6 is comparing two different compilers. Pin once, record it, and rebuild everything if a change is ever forced (see Recovery).

### 3. Record GPU State into Results CSVs

Make every timing row self-describing, so anomalies can be diagnosed weeks later from the CSV alone:

```bash
# Capture alongside each run; append (or join) to the timing rows in results/
GPU_STATE=$(nvidia-smi --query-gpu=name,driver_version,clocks.sm,temperature.gpu --format=csv,noheader)
echo "gpu_state,$GPU_STATE" >> results/run_$(date +%Y%m%d_%H%M%S).csv
```

Recommended metadata columns for the benchmark CSVs: `gpu_name`, `driver_version`, `toolkit_version`, `arch` (`sm_XY`), `sm_clock_mhz`, `temp_c`, `hostname`. The `analysis/` plotting scripts can then facet or annotate by machine state instead of averaging apples with throttled oranges.

## Recovery Procedures

### 1. Rebuild After a Toolkit Upgrade

```bash
# Objects compiled by the old toolkit MUST NOT be linked by the new one
cd ~/cs.801c.hpc
make clean                 # removes build/ objects and bin/
make ARCH=sm_86            # full rebuild under the new toolkit

# Verify what the fresh binary requires and targets
nvcc --version | grep release
cuobjdump --list-elf bin/vecsim | head
```

### 2. Clear Stale Object Files

Symptoms of staleness: linker errors after switching toolkits or branches, `-arch` changes that "don't take", binaries that still show the old behavior after an edit.

```bash
# Normal path
make clean && make

# If objects have escaped the build directory (e.g., from ad-hoc `nvcc -c` experiments)
find . -name '*.o' -not -path './.git/*' -delete
find . -name 'probe' -o -name 'a.out' | xargs -r rm -v
make
```

### 3. Driver Reinstall Pointers (Nuclear Option)

When `nvidia-smi` reports `couldn't communicate with the NVIDIA driver` after a kernel update, or the driver stack is inconsistent beyond repair:

```bash
# Ubuntu/Debian route: purge then reinstall from the NVIDIA repo, then reboot
sudo apt-get purge -y 'nvidia-*' 'cuda-drivers*'
sudo apt-get autoremove -y
sudo apt-get update && sudo apt-get install -y cuda-drivers
sudo reboot

# After reboot, verify the full chain bottom-up
nvidia-smi && nvcc --version && ./probe
```

Pointers for the non-apt cases:

- **Runfile installs:** uninstall with `sudo /usr/local/cuda-XX.X/bin/cuda-uninstaller` (toolkit) and `sudo nvidia-uninstall` (driver) before installing a new runfile — mixing runfile and package-manager installs is the classic path to an inconsistent stack.
- **DKMS/kernel updates:** `dkms status` should list the nvidia module as `installed` for `uname -r`; if not, `sudo dkms autoinstall` then reboot.
- **Nouveau conflicts (fresh machines):** the open-source `nouveau` driver must be blacklisted; the NVIDIA installer offers to do it — accept, regenerate initramfs, reboot.
- **Clusters:** you cannot and should not do any of this — report the node to the HPC helpdesk with the `nvidia-smi` error text and the node name (`hostname`), and use a different node meanwhile (`sinfo`, `--exclude=<badnode>`).

## Getting Help

### 1. Useful Documentation Links

- [CUDA Toolkit Documentation](https://docs.nvidia.com/cuda/) — installation guides per distro, compiler reference
- [compute-sanitizer User Manual](https://docs.nvidia.com/compute-sanitizer/) — memcheck, racecheck, leak-check tools
- [cuda-gdb Documentation](https://docs.nvidia.com/cuda/cuda-gdb/) — device-side debugging
- [SLURM Documentation](https://slurm.schedmd.com/documentation.html) — `sbatch`, `srun`, job reason codes

### 2. Support Channels

- NVIDIA Developer Forums (CUDA Programming and Performance section)
- Stack Overflow with the `cuda` tag
- Your university HPC center's helpdesk / documentation site (cluster-specific module names, partitions, and quotas live there, not in this guide)

### 3. Emergency Contacts

- Course instructor / TA: [Your contact info]
- Cluster or system administrator: [Your contact info]
- Owner of the remote GPU machine: [Your contact info]

---

## Troubleshooting Checklist

When debugging issues, work through this checklist:

- [ ] Check GPU visibility and driver state with `nvidia-smi`
- [ ] Compare `nvcc --version` against the driver's supported "CUDA Version"
- [ ] Verify `which nvcc`, `$PATH`, and `ldconfig -p | grep cuda`
- [ ] Compile and run the 10-line device probe; note the reported `sm_XY`
- [ ] Confirm the build's `ARCH=sm_XX` matches the probe's compute capability
- [ ] Test the non-interactive path explicitly: `ssh <host> 'echo $PATH'` and `ssh <host> make`
- [ ] On clusters: `module list` in the shell AND in the job script; run GPU work on compute nodes only
- [ ] Run `compute-sanitizer` on `--validate` mode until it reports 0 errors, 0 leaks
- [ ] Use `CUDA_LAUNCH_BLOCKING=1` to localize async kernel errors before blaming an API call
- [ ] Run `./check_env.sh` (throttle state, competing processes, binary freshness) before every timing session
- [ ] Record GPU model, driver, toolkit, arch, and clocks into the results CSV for every run

Remember: most issues are version mismatches, PATH/environment setup in non-interactive shells, or a wrong `-arch` target. Start with `nvidia-smi` and the probe before diving into complex debugging.

---

*Template Version: 2.0*
*Last Updated: 2026-09-15*
*Adapted for the CUDA Vector Similarity Benchmark from ShipKit templates (Brandon Hancock)*
