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
| Containers | `apptainer/1.1.9` **module** exists (not on PATH by default); no `singularity` |
| Build tools | `make` 4.x `/usr/bin/make`, `cmake` `/usr/bin/cmake` and `cmake/3.30.0` module, `git`, `rsync` present; **`uv` absent** (install into `$HOME` with the official installer, or use `pip --user`) |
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
