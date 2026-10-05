# 07 · Project Playbook — running the CS 810-C benchmark on JARVIS

> **Read with spec v2 (2026-10-04).** The cluster facts and the edit → rsync → compile → `sbatch` →
> pull loop below are current. The experiment they were written for is not: the example sweep job,
> the "all arms, N ≤ 10⁷" row and every mention of a pgvector baseline predate spec v2. The jobs to
> run are C0, C1 and C2 as defined in `ai_docs/tasks/005_build_midterm_benchmark.md`; the remote
> directory is still `~/cs801c`.

← [README](README.md) · This file is *derived* guidance: it combines the JARVIS rules in files
01–06 with this repository's `CLAUDE.md` invariants. Items marked **verify** have not been confirmed
on the cluster yet.

## The loop

```
edit on macOS  ──rsync──▶  ~/cs801c on /mmfs1 (login node)
                              │  make ARCH=sm_90  (compile on the login node — allowed)
                              ▼
                       sbatch job.sh  ──▶  gpu-h100sxm node runs bin/vecsim
                              │
results/*.csv  ◀──rsync──     ┘  (results are immutable lab records; new file per session)
```

1. **Connect.** The user's SSH key is installed, so `ssh tdagan@jarvis.stevens.edu` needs no
   password or OKTA (verified 2026-09-29). An optional multiplexing entry in `~/.ssh/config` on the
   Mac keeps rsync loops fast:

   ```
   Host jarvis
       HostName jarvis.stevens.edu
       User <short-AD-username>
       ControlMaster auto
       ControlPath ~/.ssh/cm-%r@%h:%p
       ControlPersist 4h
   ```

   Replace `<short-AD-username>` with `tdagan`. VPN must be on when off campus.

2. **Sync code up** with `rsync -avz --delete --exclude .git --exclude bin --exclude build ./ jarvis:~/cs801c/`
   (the definitive exclude list belongs in `setup_environment.md`).

3. **Build on the login node.** Compiling is not a "job"; the FAQ rule is about *running*. `nvcc`
   is not on PATH until `module load cuda12.8/toolkit` (verified). For non-interactive builds:

   ```bash
   ssh tdagan@jarvis.stevens.edu 'cd ~/cs801c && module load cuda12.8/toolkit && make ARCH=sm_90'
   # or, without modules:
   ssh tdagan@jarvis.stevens.edu 'cd ~/cs801c && make ARCH=sm_90 NVCC=/cm/shared/apps/cuda12.8/toolkit/12.8.1/bin/nvcc'
   ```

   Host compiler is gcc 13.1.0 by default (`gcc11`, `gcc/12.1.0` modules exist if nvcc 12.8 objects).

4. **Discover, don't assume, the architecture.** Inside a job:

   ```bash
   nvidia-smi --query-gpu=name,compute_cap,memory.total,clocks.max.sm,clocks.max.mem --format=csv
   ./bin/device_probe
   ```

   Both H100 NVL (`gpu-h100`) and H100 SXM (`gpu-h100sxm`) should report compute capability 9.0 →
   `-arch=sm_90`. Record the GPU name in the results file name and the `gpu` CSV column.

5. **Submit, then pull results.** `sbatch job.sh`, watch with `squeue -u $USER`, then
   `rsync -avz jarvis:~/cs801c/results/ ./results/`. Never edit a results file after the fact.

## Recommended job shapes

| Purpose | Partition | Request | Time |
|---|---|---|---|
| Smoke build + `--validate` | gpu-h100 | `--gres=gpu:1 --cpus-per-task=8` | `00:15:00` |
| One sweep for the record (all arms, N ≤ 10⁷) | gpu-h100sxm | `--gres=gpu:1 --cpus-per-task=16 --mem=200G` (`--mem` is per node, verified in job 1187652; SXM nodes have 512 GB); add in-job NUMA binding, see open question 5 | `≤ 72:00:00`, plan for hours not days |
| Interactive debugging (`compute-sanitizer`, `nsys`) | gpu-h100 | `srun --partition=gpu-h100 --gres=gpu:1 --cpus-per-task=8 --time=01:00:00 --pty bash` | 1 h |

Sweep job skeleton (user-run, per `CLAUDE.md` "Who runs what"):

```bash
#!/bin/bash
#SBATCH --job-name=vecsim-sweep
#SBATCH --partition=gpu-h100sxm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=results/slurm-%j.out
#SBATCH --error=results/slurm-%j.err
#SBATCH --mail-type=END,FAIL
module load cuda12.8/toolkit               # verified module name
cd ~/cs801c
nvidia-smi --query-gpu=name,compute_cap,memory.total,clocks.sm,clocks.mem,temperature.gpu --format=csv
srun ./bin/vecsim --validate
srun ./bin/vecsim --sweep --runs 10 --warmup 2 --out results/$(date +%Y-%m-%d_%H%M%S)_h100sxm.csv
nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu --format=csv
```

(The exact CLI flags are owned by `ai_docs/prep/cli_and_functionality.md` once written; the
`--sweep/--runs/--warmup` spelling follows `05_generate_cli_and_functionality.md`.)

## How JARVIS changes the earlier platform assumptions

| Earlier assumption (Jarvis Labs cloud) | Reality on Stevens JARVIS |
|---|---|
| Per-minute billing, ~$1 per sweep | Free; fairshare priority. Cost model → queue-wait and wall-time caps |
| Root VM, Docker, persistent disk | No root. Modules only; user-space installs under `$HOME`; `apptainer/1.1.9` module exists (permission to run services inside a job: ask support) |
| A100 available for a cross-run | No A100. Second GPU class is L40S (open) or H200 (limited) |
| One H100 SXM | Two H100 variants: NVL (2/node, 24 h) and SXM (4/node, 72 h). Use SXM for the record |
| Clocks not lockable in a container | Same, plus a shared node: record clocks/temperature before and after each sweep, and note `squeue` load |
| Postgres + pgvector installed with apt | Needs a user-space Postgres build/binary or a container image run under a job (**verify** which is permitted); otherwise run the pgvector baseline on a local machine and state the host difference |

## Time-limit sanity for the sweep design

- GPU-serial cap (`Q = 1, N ≤ 10⁵`, ~7.5 s per rep) and CPU-serial cap (`Q·N ≤ 10⁶` plus `Q = 1`
  at 10⁷, ~20 s per rep) keep a full sweep at well under an hour of GPU time; the 24 h / 72 h caps
  are not a constraint. Queue wait is.
- Validation at the 10⁷ corner runs on the job's CPUs (`--cpus-per-task=16` is enough for the
  parallel-over-pairs oracle).

## Open questions

Answered by the 2026-09-29 probe (see [09_verified_environment.md](09_verified_environment.md)):
module names, gcc/cmake/git/python availability, partition limits and QoS, node CPU/RAM/GRES,
absence of per-user job limits, outbound HTTPS (Hugging Face and PyPI reachable), `ulimit -l`
unlimited, `apptainer` module present, `uv` absent.

Answered by the first GPU job (1187652, 2026-09-29): H100 SXM is compute capability 9.0 with
80 GB HBM3 and 1,980 / 2,619 MHz max clocks; `/local` exists (1.4 TB NVMe); a 4 GiB pinned
allocation succeeds; `--mem` is granted per node as requested; `seff` is installed.

Still open (need a job on a GPU node or a support ticket):

1. `nvidia-smi` inside a job on `gpu-h100` (H100 NVL): VRAM (expected ~94 GB), max clocks.
2. `/local` purge policy on GPU nodes (SLURM declares `TmpDisk=0`).
3. Pinned allocations of ~61 GB (4 GiB verified).
4. Whether a user-space Postgres, or an `apptainer` image, may run inside a job for the pgvector baseline.
5. GPU-local CPU binding: jobs 1187652 and 1187770 received cores `1-2,32-33` while the GPU is on
   NUMA node 0 (cores 0–15). `--gres-flags=enforce-binding` is a no-op because gres.conf has no
   `Cores=`. Bind inside the job with `numactl --cpunodebind/--membind` to the GPU's NUMA node
   (**verify** `numactl` is installed on GPU nodes), or ask support to add `Cores=` to gres.conf.
