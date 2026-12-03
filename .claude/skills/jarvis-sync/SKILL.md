---
name: jarvis-sync
description: Push the benchmark tree to JARVIS (~/cs801c on the login node), build it there with the project Makefile, pull jobs/logs/ and new results/ files back, or show the user's queue. Use when the user says push to jarvis, build on jarvis, pull results, pull logs, sync, or after editing src/, include/, the Makefile or jobs/. Never submits a job.
---

# JARVIS sync

> **Cluster knowledge lives in the `jarvis` skill** (`.claude/skills/jarvis/`, shared at
> github.com/tirandagan/stevens-jarvis): login and key setup for any user, partitions and limits,
> the wait budget and the shopping of alternatives when a job will not start in time, job-script
> patterns, troubleshooting. This file keeps only what is specific to this repository: the
> `BUILD_INFO` commit stamp, the C3 analysis push and the Python environment. For queue questions
> use `jarvis.sh queue`, `why`, `estimate` and `shop` from the `jarvis` skill.

The Mac has no CUDA. Every build and every run happens on JARVIS, Stevens' SLURM cluster, and the
loop is always the same: edit here, push, compile on the login node, the user submits a job, pull
what the job wrote. This skill owns that loop. It replaced the Phase 4 sync instructions of
`.claude/commands/setup_environment.md` on 2026-10-05. The cluster facts are in
`docs/jarvis/README.md` and `07_project_playbook.md`; the current state of the build is in
`docs/tasks/005_build_midterm_benchmark.md` §19.

## Facts the script encodes

| Item | Value |
|---|---|
| Host | `jarvis.stevens.edu`; the user is `JARVIS_USER` (`~/.jarvis.conf`, written by `jarvis.sh setup`; this author is `tdagan`); SSH key, no password or MFA; VPN off campus. `sync.sh` reads `JARVIS_HOST` as `user@host` |
| Remote directory | `~/cs801c` on `/mmfs1`. Not a git clone: `BUILD_INFO` (`git=<short>[-dirty]`, `pushed=<time>`) carries the commit into the binary's `git_commit` column |
| Pushed | `Makefile`, `include/`, `src/`, `jobs/` (without `jobs/logs/`), `results/offline/golden_codes_cliprange.bin` |
| Pushed for job C3 (`push-analysis`, added 2026-10-27 for Task 009) | `analysis/` (without `.venv/` and caches), `jobs/c3_hnsw_time.sbatch`, `data/shards/` (5.7 GB, sent once, then only changes), `results/offline/query_sample.json` and `oracle_rows1000000_top100.{npz,json}`, and `ANALYSIS_INFO` (`git=<short>[-dirty]` for `analysis/` and the C3 script; job C3 refuses a dirty or missing stamp) |
| Python on JARVIS (`setup-python`) | Not `uv`: `uv` 0.6.6 hung on the GPFS home on 2026-10-27 (its extraction thread blocked; the process became an unkillable zombie holding `~/.local/share/uv/python/.lock`). Instead: python-build-standalone CPython 3.12.9 (20250311, the build `uv` would install) in `~/.local/cpython-3.12.9`, checked against its published sha256; `analysis/.venv` from it; the exact wheels of `analysis/uv.lock`, exported by `uv export` on the Mac, installed with `pip --require-hashes --only-binary :all:`. FAISS 1.15.1 then loads its AVX512_SPR build. Downloads and installs only; nothing heavy runs on the login node |
| Compiler | `module load cuda12.8/toolkit`, then `make`. The Makefile defaults `ARCH=sm_90 MARCH=sapphirerapids` are the ones the paper's numbers are built with. Fallback for a shell without `module`: `make NVCC=/cm/shared/apps/cuda12.8/toolkit/12.8.1/bin/nvcc` |
| Criterion | zero warnings; the script counts them |
| Pulled | `jobs/logs/` (validate job output) and `results/` new files only (`--ignore-existing`, `offline/` excluded). Results are immutable lab records; a local file is never overwritten |
| Never | `sbatch`, `srun`, `salloc`, `nsys`, `ncu`, running `bin/vecsim` on the login node |

## Commands

Run from anywhere inside the repository; the script finds the root itself.

    .claude/skills/jarvis-sync/scripts/sync.sh push      # tree + BUILD_INFO to ~/cs801c
    .claude/skills/jarvis-sync/scripts/sync.sh build     # make on the login node; prints warnings, build_info.h, binary hashes
    .claude/skills/jarvis-sync/scripts/sync.sh all       # push, then build
    .claude/skills/jarvis-sync/scripts/sync.sh pull      # jobs/logs/ and new results/ files back
    .claude/skills/jarvis-sync/scripts/sync.sh status    # squeue and the last day of sacct, read-only
    .claude/skills/jarvis-sync/scripts/sync.sh push-analysis  # analysis/, shards, oracle, ANALYSIS_INFO (job C3)
    .claude/skills/jarvis-sync/scripts/sync.sh setup-python   # Python 3.12.9 + locked wheels + import check (login node)

`MAKE_ARGS="ARCH=sm_90"` passes Makefile variables through; the defaults are right for JARVIS.
`JARVIS_HOST` and `JARVIS_DIR` point the script at another account or directory.

## Procedure

1. **After editing** `src/`, `include/`, `Makefile` or `jobs/`: run `all` and read the whole
   output. A warning fails the zero-warning criterion; fix it and run `all` again. Never
   hand-compose an nvcc line for the project build; the single-file syntax check
   (`nvcc -O3 -std=c++17 -Iinclude -Ibuild -c src/<file>.cu -o /dev/null`) is the only exception,
   and it also needs a machine with nvcc.
2. **Dirty tree.** `push` warns when `Makefile`, `src/` or `include/` has uncommitted or untracked
   changes, because the binary would stamp `git_commit=<hash>-dirty` and the measurement jobs must
   be built from a committed tree. A dirty push is fine for a compile check. Before the user
   submits C0, C1 or C2: commit, then `all` again.
3. **Jobs are the user's.** When the build is clean, give the user the exact line for the login
   node, for example `cd ~/cs801c && sbatch jobs/c1_sweep.sbatch`, and say what the job writes
   (see the `results-ingest` skill's table). Do not run it. The one exception, Task 005 §2: Claude
   may submit `jobs/validate.sbatch` (five minutes, one GPU, `--validate` and `compute-sanitizer`,
   output under `jobs/logs/`, nothing under `results/`). Do that by hand with
   `ssh tdagan@jarvis.stevens.edu 'cd ~/cs801c && sbatch jobs/validate.sbatch'` so the
   authorization is visible in the transcript, never through this script.
4. **While a job waits or runs:** `status` when asked. Do not poll in a loop; queue waits on
   `gpu-h100sxm` have been hours.
5. **When the user says a job finished:** `pull`, then `git status --short results/ jobs/logs/`.
   For a results file, invoke the `results-ingest` skill. For a validate job, read
   `jobs/logs/validate-<job>.out`: the lines that matter are `VALIDATION=`, `code_mismatches=`,
   `placement=`, and the final `validate_rc= memcheck_rc= racecheck_rc= synccheck_rc=`.

## When something fails

- `ssh` hangs or asks for a password: VPN, or the key. `docs/jarvis/01_access_and_login.md`.
- `nvcc: command not found`: the module did not load; the script falls back to the toolkit path.
  If that path is gone, run `module avail cuda` on the login node and update the fallback here and
  in `docs/jarvis/09_verified_environment.md`.
- An intrinsics-header or `-march=sapphirerapids` error names the host compiler. `gcc --version`
  on the login node; `gcc11` and `gcc/12.1.0` modules exist. Record what was needed in Task 005 §19.
- Anything else: `.claude/commands/gpu_env_debugging.md`, then the task document.
