# 09 · Verified Environment (live probe, 2026-09-29)

← [README](README.md) · These facts were collected read-only over SSH on the JARVIS login node
(`hostname` → `l002`) on 2026-09-29 and override the SharePoint page wherever they differ.
Re-probe after cluster maintenance; commands are listed so it can be repeated.

## Access

- `ssh tdagan@jarvis.stevens.edu` authenticates with the user's SSH public key: **no password, no
  OKTA prompt** (BatchMode works). `jarvis.stevens.edu` → 155.246.125.20; the session landed on
  login node `l002`, so there is more than one login node behind the name.
- VPN is still required off campus (not re-tested).
- sshd prints a "not using a post-quantum key exchange" warning from newer OpenSSH clients; harmless.

## OS, compilers, modules

| Item | Verified value |
|---|---|
| OS | Rocky Linux 9.3 (Blue Onyx) |
| SLURM | 23.02.5 (`slurm/slurm/23.02.5` module), Bright Cluster Manager 10 (`cluster-tools/10.0`) |
| Default gcc | gcc 13.1.0 at `/cm/local/apps/gcc/13.1.0/bin/gcc` (modules also: `gcc11/11.3.0`, `gcc11/11.5.0`, `gcc/12.1.0`, `intel_oneapi/2024.2.1`) |
| `nvcc` | **not on PATH** until a toolkit module is loaded |
| CUDA modules | `cuda12.0/toolkit/12.0.1`, `cuda12.1/toolkit/12.1.1`, `cuda12.2/toolkit/12.2.2`, `cuda12.4/toolkit/12.4.1`, `cuda12.8/toolkit/12.8.1`, `cuda13.0/toolkit/13.0.2` (each also has `blas`, `fft`, `nsight`, `profiler` sub-modules; `cudnn9.1-cuda12.2`, `nccl2-cuda12.2-gcc11`) |
| Example | `module load cuda12.8/toolkit` → `nvcc` 12.8.93 at `/cm/shared/apps/cuda12.8/toolkit/12.8.1/bin/nvcc` |
| Python | system `python3` = 3.9.18; module `python/3.11.10` (loading it still reported 3.9.18 on the login shell — **verify** `python3.11` binary name); also `python39`, `jupyter/15.5.0` |
| Python for `analysis/` (2026-10-27, Task 009) | `~/.local/cpython-3.12.9`: python-build-standalone 20250311, sha256 `16417562…3d60` checked against the release's published file; `~/cs801c/analysis/.venv` from it, with the exact wheels of `analysis/uv.lock` installed by `pip --require-hashes --only-binary :all:` (`sync.sh setup-python`). On the login node FAISS 1.15.1 reports `OPTIMIZE DD AVX2 AVX512 AVX512_SPR AVX512_VPOPCNT`; the job records what the compute node loads |
| Containers | `apptainer/1.1.9` **module** exists (not on PATH by default); no `singularity` |
| Build tools | `make` 4.x `/usr/bin/make`, `cmake` `/usr/bin/cmake` and `cmake/3.30.0` module, `git`, `rsync` present; **`uv` absent** (install into `$HOME` with the official installer, or use `pip --user`) |
| `uv` on the GPFS home: do not use (2026-10-27) | `uv` 0.6.6 installed in `~/.local/bin` downloads Python, unpacks part of it into `~/.local/share/uv/python/.temp`, then one thread blocks in the filesystem: the process becomes a zombie that `timeout` and `kill -9` cannot remove, holding `.lock`, so every later `uv` waits forever. Reproduced in a fresh install directory. `curl`, `tar` and `pip` on the same filesystem work (the tarball unpacked in 8 s). Leftovers: `~/.local/share/uv/python{,-b}` and two zombie processes from that evening |
| Network | Outbound HTTPS works from the login node: huggingface.co and pypi.org both returned 200 |
| Pinned memory | `ulimit -l` = unlimited (large `cudaMallocHost` allocations should be allowed; confirm on a compute node) |

Note: the SharePoint page's `module load cuda12.2` and the template's `module load cuda/12.1`
are both wrong as written; the real names are `cudaXX.Y/toolkit`. For this project use
`module load cuda12.8/toolkit` (newest 12.x; 13.0 is also available but untested with the course
material).

## Partitions (from `sinfo` and `scontrol show partition`)

| Partition | MaxTime | Nodes | GRES | Notes |
|---|---|---|---|---|
| gpu-h100 | 1-00:00:00 | g[001-004] | `gpu:h100:2` | QoS `queue_gpu_h100` priority 100; AllowGroups `xiss,jarvis-admins,jarvis-users-h100`; OverSubscribe=NO; DefMemPerNode=UNLIMITED |
| gpu-h100sxm | 3-00:00:00 | g[011-014] | `gpu:h100:4` | QoS `queue_gpu_h100sxm` priority 100; same AllowGroups; OverSubscribe=NO |
| gpu-h200 | 1-00:00:00 | g[211-213] | `gpu:h200:4` | QoS priority 100 |
| gpu-l40s | 1-00:00:00 | g[101-102], g[201-203] | `gpu:l40s:4` | QoS priority 100 |
| compute (default `*`) | 3-00:00:00 | c[010-038] | — | QoS priority 400 |
| compute-short | 1-00:00:00 | c[010-038] | — | QoS priority **500** (highest of the open queues) |
| compute-long | 7-00:00:00 | c[010-038] | — | QoS priority 100 |
| compute-hf | 3-00:00:00 | c[101-103] | — | priority 100 |
| compute-v2 | 3-00:00:00 | b[005-010] | — | priority 100 |
| bigmem | **14-00:00:00** (page says 72 h) | b[001-004] | — | priority 100 |
| preemptable | 1-00:00:00 | b[001-010], c[007-009,101-103] | — | **not on the page**; MaxNodes=1, PreemptMode=REQUEUE, DefMemPerCPU=4000, priority 50 — jobs can be requeued when higher-priority work arrives |
| davidson-dev / davidson-prod | — | c[007-009] / c[001-006] | — | priority 600, Davidson group only |

State snapshot at probe time: all four `gpu-h100` nodes and three of four `gpu-h100sxm` nodes were
**allocated**; one SXM node was `mixed`. Expect queue waits; submit batch jobs rather than waiting
for an interactive shell.

The user's SLURM association: account `user`, QoS `normal`, no per-user MaxJobs/MaxSubmit/TRES
limits; fairshare 0.985 (no usage yet). `sshare -u tdagan` shows the current fairshare factor.

## GPU nodes (from `scontrol show node`)

| Node | CPUs | Cores/socket × sockets | RealMemory | GRES | Billing weight |
|---|---|---|---|---|---|
| g001 (gpu-h100) | 64 | 32 × 2 | 257,440 MB (~251 GB) | gpu:h100:2 | 96 |
| g011 (gpu-h100sxm) | 64 | 32 × 2 | 515,487 MB (~503 GB) | gpu:h100:4 | 128 |
| g211 (gpu-h200) | 96 | 48 × 2 | 1,547,827 MB (~1.5 TB) | gpu:h200:4 | 160 |

`ThreadsPerCore=1` (no SMT), `TmpDisk=0` as configured (the page's 850 GB `/local` scratch is not
declared to SLURM; **verify** `df -h /local` inside a job). At probe time another user's job held
`cpu=64,mem=250G,gres/gpu=2` on g001 and `cpu=64,mem=250G,gres/gpu=4` on g011, i.e. whole nodes.
Because `OverSubscribe=NO` applies to CPUs, a job asking for all 64 cores blocks the node even if it
uses one GPU; request `--cpus-per-task=16` and `--gres=gpu:1` so nodes can be shared.

## Storage

- `$HOME` = `/home/tdagan` on `/mmfs1` (GPFS): 1.2 PB total, 460 TB used, 704 TB free at probe time.
- `quota -s` reports nothing (no per-user quota visible); top-level dirs `/mmfs1/{apps,home,projects,temp,davidson,...}`.
- `nvidia-smi` is **not installed on the login node**; GPU inspection only inside a job.

## Re-probe commands

```bash
ssh tdagan@jarvis.stevens.edu 'hostname; module avail 2>&1 | grep -i cuda; sinfo -o "%P %l %D %T %G"; scontrol show partition gpu-h100sxm; scontrol show node g011; sshare -u tdagan -U'
```

## Second probe (2026-09-29 18:03 ET) — scheduler, defaults, load

- **Login node l002:** 96 cores, 251 GB RAM, 46 users logged in, load ≈ 7–8, up 113 days. Fine
  for compiles; a serial CPU timing run here would be meaningless (and forbidden).
- **Default modules on login:** `slurm/slurm/23.02.5`, `gcc/13.1.0`. System `/usr/bin/cmake`
  (3.20.2) is **broken** ("Could not find CMAKE_ROOT"); use `module load cmake/3.30.0` if cmake is
  ever needed (this project uses plain `make`).
- **Groups:** `tdagan` is in `jarvis-users`, `jarvis-students`, `jarvis-users-h100` (the H100
  partitions' AllowGroups) plus campus AD groups. Home is `/home/tdagan` (11 KB used, fresh).
- **Scheduler config:** `SelectType=select/cons_tres`, `CR_CORE_MEMORY` (nodes are shared at core +
  memory granularity), `sched/backfill`, `priority/multifactor`, `preempt/partition_prio`,
  **`DefMemPerCPU=4000`** MB. So a job with `--cpus-per-task=16` gets 64 GB RAM by default; the
  10⁷-candidate sweep (61 GB corpus + pinned staging) must request memory explicitly, e.g.
  `--mem=160G` on `gpu-h100sxm` (node has ~503 GB).
- **Queue pressure at probe time:** gpu-h100 4 running / 16 pending; gpu-h100sxm 5 running /
  16 pending; gpu-l40s 9 / 53; gpu-h200 2 / 12. Pending H100 jobs mostly request the full 24 h.
  `sbatch --test-only` (dry run, nothing submitted) for a 1-GPU, 16-core, 1-hour job estimated
  start **≈ 1 h 20 min** later on `gpu-h100sxm` (g013) and **≈ 10 h** later on `gpu-h100` (g001).
  Short jobs backfill well: keep `--time` honest and small.
- **Job history:** one earlier job by the user (id 1173673, gpu-h100, CANCELLED, 0 s) from
  2026-09-15; nothing else.
- **Software trees:** `/cm/shared/apps` holds the CUDA toolkits (12.0, 12.1, 12.2, 12.4, 12.8,
  13.0, 13.1, `cuda-latest`), cudnn, hpcx/openmpi/mpich, matlab; `/mmfs1/apps` holds ansys, comsol,
  gaussian, intel_oneapi, java, cmake, gcc, git-lfs, gsl, hdf5, netcdf and a `modulefiles` dir.

## First GPU job (2026-09-29, job 1187652)

The smoke test in `smoke/` ran on `gpu-h100sxm` with `--gres=gpu:1 --cpus-per-task=4 --mem=16G
--time=00:05:00`. Raw records: `smoke/logs/*-1187652.*`; design: `docs/tasks/002_create_jarvis_hello_gpu_smoke_test.md`.
These numbers are hardware facts and plumbing checks, never benchmark results.

### Scheduling

- Submitted 18:23:40, started 19:23:24 on **g013**, ended 19:23:30. Queue wait 59 m 44 s; the
  `sbatch --test-only` estimate (19:22:58) was 26 s off. The second job showed this was luck: see below.
- `sacct`: batch, step 0 and step 1 all COMPLETED 0:0. AllocTRES `billing=20,cpu=4,gres/gpu=1,mem=16G`.
- `--mem=16G` is granted per node as requested (`SLURM_MEM_PER_NODE=16384`).
- Fairshare RawUsage 0 → 119 for a 6 s job; FairShare factor unchanged at 0.985423.
- `seff` is installed (`/cm/shared/apps/slurm/current/bin/seff`).
- The node was quiet: one other user's 1-CPU, no-GPU job; no other GPU processes; load 0.07.

### GPU (H100 SXM node g013)

| Item | Value |
|---|---|
| Model | NVIDIA H100 80GB HBM3 (SXM), 81,559 MiB, compute capability **9.0 → `sm_90`** |
| SMs / L2 / shared per SM | 132 / 50 MiB / 228 KiB (48 KiB per block default) |
| Max clocks | SM 1,980 MHz, memory 2,619 MHz, 5,120-bit bus → 3,352 GB/s theoretical |
| Driver / runtime | 580.82.07 (supports CUDA 13.0); toolkit 12.8 runtime works against it |
| PCIe | Gen 5 x16 max and current |
| State | ECC on, persistence on, MIG off, compute mode Default, power limit 700 W |
| Copy engines | `asyncEngineCount = 5` |
| Profiling counters | **Admin only**: `RmProfilingAdminOnly: 1` (read on g012, 2026-10-20), so `ncu` and `nsys --gpu-metrics-devices` are refused (`ERR_NVGPUCTRPERM`) unless HPC support changes it. `nsys` CUDA tracing needs no counters. Nsight Compute 2025.3.1 and Systems 2025.3.2 come from `cuda13.0/nsight/13.0.2` (`/cm/shared/apps/cuda13.0/visual-tools/13.0.2/bin/`); `cuda12.8` has no nsight module |

### Host (g013)

| Item | Value |
|---|---|
| CPU | 2× Intel Xeon Platinum 8462Y+, 32 cores per socket, no SMT, max 4.1 GHz |
| NUMA | 4 nodes: 0–15, 16–31, 32–47, 48–63 |
| RAM | 503 GB total, 471 GB available |
| `/local` | **Exists**: NVMe, 1.4 TB, 1.3 TB free (purge policy still unknown) |
| `ulimit -l` | unlimited on the compute node |

**NUMA placement matters.** SLURM gave the job cores `1-2,32-33`. The GPU sits on NUMA node 0
(local CPUs 0–15), so half the cores were on the far socket. For timed sweeps request GPU-local
cores. `--gres-flags=enforce-binding` does **not** work here (second job below); bind inside the
job instead, and check `Cpus_allowed_list` against the GPU's `local_cpulist` in every job log.

### Measured (median of 5 timed reps after 1 warmup)

| Measurement | Result |
|---|---|
| HBM bandwidth, 256 MiB vector add (3 buffers) | 2,754 GB/s = 82 % of theoretical |
| H2D pageable / pinned, 256 MiB | 12.7 / 55.2 GB/s |
| D2H pageable / pinned, 256 MiB | 15.0 / 40.8 GB/s |
| Empty-kernel GPU span between two events | 4.6 µs median, 4.1 µs min |
| Launch-to-sync round trip for an empty kernel (host `steady_clock`) | 11.4 µs; this is the real per-launch cost seen by the host |
| `cudaEvent` timer floor | 2.8 µs |
| First kernel launch (lazy module load) | 0.13 ms |
| 4 GiB `cudaMallocHost` | succeeded in 929 ms |

At 1 MiB the kernel reaches only 260 GB/s (launch-bound). The 16 MiB figure (1,994 GB/s) is
inflated by the 50 MiB L2 and is not an HBM number. Context-creation cost was **not** measured
correctly in this job (earlier device-query calls had already created the context); the second job
measured it after the fix.

### Clocks and thermals (250 ms `nvidia-smi` sampler)

Idle at 345 MHz (throttle reason `0x1` = GPU idle), full 1,980 MHz within ~0.5 s of the first work,
held for the whole run with no throttle reasons. 23–24 °C, 113 W peak.

### Tools

`compute-sanitizer --tool memcheck` works under `cuda12.8/toolkit`: 0 errors. It inflates launch
latency to ~28 µs, so sanitizer runs are never timing runs.

## Second GPU job (2026-09-29, job 1187770) and comparison

Same node (g013), same partition and request, plus `#SBATCH --gres-flags=enforce-binding`, and the
code-review fixes from task 002 (`BUILD_INFO` = `2a60e1d-dirty`). COMPLETED 0:0, `RESULT=PASS`,
sanitizer 0 errors with its exit code now captured (`sanitizer_rc=0`).

### Scheduling

- Submitted 20:44:06; `--test-only` estimated a start at **07:28 next day**; it actually started at
  **21:42:51** (wait 58 m 45 s), about 9 h 46 m early. **`sbatch --test-only` is an upper bound**:
  it assumes every running job uses its full time limit. Plan around it, but do not trust it.
- Fairshare: RawUsage 119 → 222; the FairShare factor fell from **0.985 to 0.283** after roughly 12
  GPU-seconds over two jobs. The factor ranks users relative to each other, so the first non-zero
  usage costs a lot; usage decays with a 14-day half-life (`PriorityDecayHalfLife`). Expect lower
  priority for sweeps submitted soon after test jobs.

### `--gres-flags=enforce-binding` is a no-op on JARVIS

The job again received cores `1-2,32-33` while the GPU is on NUMA node 0 (cores 0–15). The cause is
in `/cm/shared/apps/slurm/var/etc/slurm/gres.conf`: entries list only `File=/dev/nvidiaN`, with no
`Cores=` mapping, so SLURM has no GPU-to-core affinity to enforce. `TaskPlugin=task/cgroup,task/affinity`.
Workaround for timed sweeps (**verify** `numactl` exists on GPU nodes): read the GPU's NUMA node
inside the job and bind to it, failing loudly if the allocation has no cores there:

```bash
NODE=$(cat /sys/bus/pci/devices/$BUS/numa_node)
srun numactl --cpunodebind=$NODE --membind=$NODE ./bin/vecsim ...
```

Alternatively ask support@stevens.edu to add `Cores=` to gres.conf.

### Run-to-run comparison (medians)

| Measurement | Job 1187652 | Job 1187770 | Change |
|---|---|---|---|
| Context creation (`cudaSetDevice` + `cudaFree(0)`) | not measured | **123.4 ms** | first valid reading |
| Empty-kernel GPU span | 4.61 µs | 4.67 µs | +1 % |
| Launch-to-sync host round trip | 11.35 µs | 11.52 µs | +1 % |
| Event timer floor | 2.78 µs | 2.82 µs | +1 % |
| First kernel launch | 0.127 ms | 0.137 ms | +8 % |
| HBM bandwidth, 256 MiB kernel (pinned run) | 2,754 GB/s | 2,739 GB/s | −0.5 % |
| H2D pinned, 256 MiB | 55.2 GB/s | 55.2 GB/s | 0 % |
| D2H pinned, 256 MiB | 40.8 GB/s | 40.8 GB/s | 0 % |
| H2D pageable, 256 MiB | 12.7 GB/s | 12.1 GB/s | −5 % |
| D2H pageable, 256 MiB | 15.0 GB/s | 14.2 GB/s | −5 % |
| Kernel, 1 MiB | 12.1 µs | 12.0 µs | 0 % |
| 4 GiB `cudaMallocHost` | 929 ms | 937 ms | +1 % |
| Node load average at start | 0.07 | 2.38 | |
| GPU clock at start | 345 MHz (idle) | 1,980 MHz | |

Reading the comparison:

- **Pinned transfers and device-side numbers reproduce to within 1 %.** Pageable transfers moved by
  5 % with host load, because the driver stages pageable copies through a CPU memcpy. This is a
  second reason, besides 4× bandwidth, to time transfers from pinned memory.
- **Context creation (≈123 ms) dwarfs everything else in a small-N run.** It is about 10,000× the
  1 MiB kernel time and must sit outside every timed region; the benchmark's warmup absorbs it.
  `driver_init_ms` read 0.008 ms because driver initialisation had already happened in the earlier
  version query, so the true first-CUDA-call cost is at least 123 ms. Under `compute-sanitizer` it was 151 ms.
- **The clock ramp did not affect results.** Job 1187652 started from a 345 MHz idle GPU, job
  1187770 from a GPU already at 1,980 MHz, and the 1 MiB kernel took the same 12 µs in both. The
  GPU boosts faster than the 250 ms sampler can show; one warmup rep was sufficient here.

## Re-probe (2026-12-02 23:13 ET, login node l001)

Read-only, while building the `jarvis` skill. Differences from 2026-09-29:

- Login landed on `l001` (155.246.125.23); the name is round-robin over several login nodes.
- `gpu-h200` has `AllowGroups=xiss,jarvis-admins,jarvis-users-h100`: the H100 group opens it too.
  SLURM accepts a job to a partition the user cannot use and leaves it pending with the reason
  `uid N not in group permitted to use this partition` (six such jobs were in the SXM queue).
- Priority weights: FairShare 100,000, Partition 10,000, Age 1,000 (`PriorityMaxAge` 7 days), QoS
  1,000, JobSize 1,000. `OverTimeLimit=0`, `KillWait=30`, `MinJobAge=300`, `JobRequeue=1`,
  `SchedulerParameters=preempt_youngest_first`. Association: no per-user limits; the caps are the
  partition QoS (`QOSMaxWallDurationPerJobLimit` on a `--time` above the cap).
- Load: gpu-h100 5 R / 55 PD, gpu-h100sxm 14 R / 119 PD, gpu-l40s 16 R / 52 PD (g201 drained,
  "reseat"), gpu-h200 6 R / 156 PD, compute-short 0 R / 2 PD. Every H100 GPU in use; 16 to 20
  idle cores and 125 to 290 GB free on each SXM node. This account's fairshare: 0.150.
- `sbatch --test-only` of the 16-core, 1-GPU, 5-minute validate job: `gpu-h100sxm` 09:12 next day
  (10 h), `gpu-h100` 03:49 (4.6 h), `gpu-l40s` 20:08 next day, `gpu-h200` two days; 4 cores, 2 h
  or 8 h, `--time-min` and 64 cores all gave the same SXM time (the wait was GPU-bound); the same
  script with no `--gres` started **now** on `compute-short` and on a `gpu-h100sxm` node.
  `--test-only` with `--partition=gpu-h100sxm,gpu-h100` reported the SXM estimate only: it reports
  the first partition of a list.
- `/etc/profile.d/modules.sh` exists (the fix for `module: command not found` over ssh);
  `numactl` is `/usr/bin/numactl`; `ssh-copy-id` works from macOS (OpenSSH 10.2).
