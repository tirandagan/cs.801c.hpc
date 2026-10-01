# JARVIS SLURM cheat sheet

← [README](README.md) · Everyday commands for watching and inspecting jobs on JARVIS (SLURM 23.02.5).
Run them on the login node after `ssh tdagan@jarvis.stevens.edu`, or wrap any one from the Mac:
`ssh tdagan@jarvis.stevens.edu 'squeue -u tdagan'`.

Set the job id once per shell so the commands below paste as-is:

```bash
JOB=1187652        # replace with your job id (printed by sbatch: "Submitted batch job <id>")
```

## Is it running yet?

```bash
squeue -u tdagan                               # all your jobs: ST = PD pending, R running, CG completing
squeue -j $JOB --start                         # scheduler's estimated start time and node
squeue -j $JOB -o "%i %T %M %l %R %S %N"       # id, state, elapsed, limit, reason, start, node
sprio -j $JOB                                  # priority score broken into its factors
```

The reason column says why a job waits. `Priority` means other jobs rank ahead of yours.
`Resources` means you are next in line and waiting for a GPU to free up.

## Full detail on one job

```bash
scontrol show job $JOB                         # node, CPUs, memory, GPU, time limit, output paths, reason
scontrol show job $JOB | grep -E 'JobState|RunTime|TimeLimit|NodeList|TRES|StdOut'
```

Works only while the job is queued or running, and for a few minutes after it ends. After that, use `sacct`.

## Live resource use while it runs

```bash
sstat -j $JOB.0 --format=JobID,AveCPU,MaxRSS,MaxVMSize    # CPU and memory of the running step
srun --jobid=$JOB --overlap nvidia-smi                     # view the job's GPU from inside its allocation
srun --jobid=$JOB --overlap --pty bash                     # shell on the job's node, inside its allocation
```

`--overlap` shares the job's existing allocation instead of requesting new resources. It only works
while the job is running.

## Output as it is written

```bash
tail -f ~/cs801c/smoke/logs/slurm-$JOB.out     # path comes from #SBATCH --output in the script
cat ~/cs801c/smoke/logs/slurm-$JOB.err
```

## After it finishes

```bash
sacct -j $JOB --format=JobID,State,ExitCode,Submit,Start,End,Elapsed,NodeList,MaxRSS,AllocTRES -P
sacct -u tdagan -S today                       # every job you ran today
seff $JOB                                      # CPU and memory efficiency summary
```

`sacct` lists the batch script and each `srun` step on separate lines. Exit code `0:0` means success.
The number after the colon is the signal that killed the process.

## Cluster and queue state before submitting

```bash
sinfo -p gpu-h100sxm,gpu-h100                  # node states: idle, mix, alloc, drain
squeue -p gpu-h100sxm -t PD | wc -l            # pending jobs on a partition
sbatch --test-only hello_gpu.sbatch            # dry run: predicted start time, submits nothing
sshare -u tdagan -U                            # your fairshare; it drops as you use GPU time
```

The job ids printed by `--test-only` are placeholders; nothing is queued. The predicted start is an upper bound: it
assumes every running job uses its full time limit. Job 1187770 was predicted to start 10 h out and
started after 59 min.

## Changing or stopping a job

```bash
scancel $JOB                                   # cancel one job
scancel -u tdagan                              # cancel all of yours
scontrol update JobId=$JOB TimeLimit=00:10:00  # shorten a pending job's limit; only admins can raise it
scontrol hold $JOB                             # keep a pending job from starting
scontrol release $JOB                          # let it start again
```

## JARVIS-specific notes

- **The login node has no GPU and no `nvidia-smi`.** To see a GPU, use `srun --overlap` into a
  running job, or put the command in the batch script.
- **A shorter `--time` starts sooner.** The backfill scheduler slots short jobs into gaps ahead of
  long ones, which is why the smoke test asks for 5 minutes.
- **`--gres-flags=enforce-binding` does nothing on JARVIS.** gres.conf has no GPU-to-core mapping.
  Bind inside the job with `numactl` instead (see `09_verified_environment.md`).
- **Fairshare drops sharply after your first jobs.** Two 6-second jobs took the factor from 0.985 to
  0.283; usage decays with a 14-day half-life.
- **Never run the benchmark on the login node.** Compile there; run through `sbatch` or `srun`.
- **`seff` is installed** (verified in job 1187652). **Not yet confirmed:** whether
  `srun --overlap` is permitted; it is standard for SLURM 23.02.

See [04_submitting_jobs.md](04_submitting_jobs.md) for job scripts and
[03_partitions_and_queues.md](03_partitions_and_queues.md) for partition limits.
