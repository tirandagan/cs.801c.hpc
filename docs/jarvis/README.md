# JARVIS Knowledge Base (Stevens HPC cluster)

Working notes for using **JARVIS**, the Stevens Institute of Technology HPC/AI cluster, for the
CS 810-C CUDA vector-similarity benchmark (earlier notes say "801C"; the remote directory is still named `~/cs801c`). Everything here was transcribed from Stevens IT's
SharePoint documentation, the public Research Computing Services (RCS) site, an IT access email,
and the job template in this folder on **2026-09-29**. Source URLs and retrieval notes are in
[sources.md](sources.md). Anything not backed by a source is marked **verify on login node**.

> **Naming caution.** JARVIS ("Just A Rather Very Intelligent System") is Stevens' own on-premises
> SLURM cluster in the Hoboken library data center. It is *not* the commercial "Jarvis Labs" GPU
> cloud. There is no hourly cost, no root access, and jobs are governed by SLURM partitions with
> 24 h / 72 h wall-time limits and fairshare scheduling.

## What JARVIS is (from the IT page)

JARVIS is a powerful HPC and Artificial Intelligence (AI) cluster, free to all Stevens faculty,
staff, students working on departmental or sponsored research that require large-scale computing
resources. Built on DELL hardware and HPC management software, Kalray Pixstor storage, InfiniBand
networking (up to 100 Gb HDR, plus 400 Gb NDR), the SLURM scheduler on Rocky Linux, with Intel CPUs
and NVIDIA GPUs (L40S, H100 NVL, H100 SXM, H200). 70+ servers, 4,000+ cores, 29 TB memory,
~500 FP32 TFLOPS CPU, ~2 PFLOPS GPU, 1.2 PB production + 1 PB archive storage.

## Quick facts

| Item | Value |
|---|---|
| Login host | `jarvis.stevens.edu` (login node only; head node and compute nodes are admin-only) |
| Login | `ssh tdagan@jarvis.stevens.edu` — the user's SSH public key is installed, so no password/OKTA prompt (verified 2026-09-29); VPN required off campus |
| OS / scheduler | Rocky Linux, SLURM (Bright Cluster Manager) |
| Modules | Real names are `cudaXX.Y/toolkit` (12.0, 12.1, 12.2, 12.4, 12.8, 13.0); use `module load cuda12.8/toolkit`. `nvcc` is not on PATH otherwise. Page/template spellings are wrong |
| H100 partitions you have | `gpu-h100` (H100 NVL, 2 GPUs/node, 24 h max) and `gpu-h100sxm` (H100 SXM, 4 GPUs/node, 72 h max) |
| Other GPU partitions | `gpu-l40s` (all users, 24 h), `gpu-h200` (limited, 24 h) |
| GPU request line | `#SBATCH --gres=gpu:1` (mandatory for GPU jobs; up to `gpu:4` on g01X SXM nodes) |
| Home / project data | `/mmfs1` (Pixstor GPFS); `/home` → `/mmfs1/home` |
| Node-local scratch | `/local` (850 GB SSD per compute node) |
| Support | support@stevens.edu · 201-216-5500 · https://support.stevens.edu/ · RCS lead Hammad Ali hali3@stevens.edu |

## The operational companion: the `jarvis` skill

`.claude/skills/jarvis/` (added 2026-12-02; shared at github.com/tirandagan/stevens-jarvis) turns
these notes into a procedure and a tool: `jarvis.sh setup` (any user's key login), `check`,
`queue`, `why`, `estimate`, `shop` (dry-run alternatives when a job will not start within the wait
budget), `history`, and a job-script template. Its `references/` condense files 01 to 09 and add
what the twelve jobs and the 2026-12-02 re-probe taught (priority weights, H200 access by the same
group, the no-GPU lever, `--test-only` on a partition list). This folder stays the record with
sources; the skill is what to run.

## Topic files

1. [01_access_and_login.md](01_access_and_login.md) — prerequisites, access request, VPN/OKTA, SSH clients, login node
2. [02_hardware_and_nodes.md](02_hardware_and_nodes.md) — compute nodes, node table, storage, networking
3. [03_partitions_and_queues.md](03_partitions_and_queues.md) — every SLURM partition with limits; the four GPU partitions; the IT email on H100 queues
4. [04_submitting_jobs.md](04_submitting_jobs.md) — `srun` interactive sessions, `sbatch` scripts, modules, monitoring, output files, the annotated template
5. [05_storage_and_data_transfer.md](05_storage_and_data_transfer.md) — file systems, scratch policy, moving data
6. [06_best_practices_and_support.md](06_best_practices_and_support.md) — cluster etiquette, troubleshooting, contacts, policies
7. [07_project_playbook.md](07_project_playbook.md) — how *this* benchmark project should use JARVIS; open questions
8. [08_duckute.md](08_duckute.md) — the secondary CPU-only cluster (DuckUte), incl. its fuller SLURM walkthrough
9. [09_verified_environment.md](09_verified_environment.md) — facts verified live on the login node (modules, partitions, node specs, limits)
10. [sources.md](sources.md) — provenance
11. [commands_demo.sh](commands_demo.sh) — the job-submission template supplied by the user
12. [cheat_sheet.md](cheat_sheet.md) — everyday SLURM commands: job status, resources, output, accounting, cancel

## Project quick-start (one H100, one job)

```bash
# 1. connect (VPN on if off campus; OKTA prompt follows the password)
ssh tdagan@jarvis.stevens.edu

# 2. look before you leap
sinfo -p gpu-h100,gpu-h100sxm      # node states / limits
module avail cuda                   # exact CUDA module names on this cluster
squeue -u $USER                     # anything of yours already running?

# 3. minimal single-GPU batch script (see 04_submitting_jobs.md for the full annotated version)
cat > job.sh <<'SB'
#!/bin/bash
#SBATCH --job-name=vecsim
#SBATCH --partition=gpu-h100sxm     # or gpu-h100 (24 h cap) for short runs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
module load cuda12.8/toolkit        # verified module name
nvidia-smi --query-gpu=name,compute_cap,memory.total,clocks.sm --format=csv
srun ./bin/vecsim --validate
SB
sbatch job.sh
```

Rules that matter most for this project: never run the benchmark on the login node (compile there,
run via SLURM); always include `--gres`; keep `--time` under the partition cap; discover the GPU
architecture inside the job rather than assuming it (see [07_project_playbook.md](07_project_playbook.md)).

## Open questions

Most first-login questions were answered by a live probe on 2026-09-29, and the in-job questions by
the first GPU job (1187652) the same evening; see [09_verified_environment.md](09_verified_environment.md).

Answered by job 1187652: H100 SXM (`gpu-h100sxm`) is compute capability 9.0 → `-arch=sm_90`, 80 GB
HBM3; `/local` exists on g013 (1.4 TB NVMe); a 4 GiB `cudaMallocHost` succeeds on a compute node.

Still open:

- `nvidia-smi` on `gpu-h100` (H100 NVL, expected 9.0 and ~94 GB); not yet run there.
- `/local` purge policy at job end.
- Whether ≈61 GB of pinned memory succeeds (only 4 GiB tested).
- Whether `numactl` exists on GPU nodes for in-job NUMA binding (`--gres-flags=enforce-binding` is a no-op here: gres.conf has no `Cores=`; job 1187770).
- Whether a user-space Postgres or an `apptainer` container may run inside a job for the pgvector baseline (ask support@stevens.edu).

## Corrections to earlier project assumptions

Earlier session notes assumed "Jarvis" meant Jarvis Labs (cloud, per-hour billing, root VM, A100
available). All of that is wrong for Stevens JARVIS: scheduling is SLURM with fairshare, no root,
no A100 (the GPU choices are L40S, H100 NVL, H100 SXM, H200), and pgvector for the quality baseline
must run in user space or a container rather than as a system service.
