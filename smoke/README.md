# JARVIS smoke test

A trivial CUDA program plus a SLURM job script that prove the build-and-run loop works on JARVIS
and record a hardware census of the node. Its timings are plumbing checks and are never copied
into `results/`. Design and telemetry rationale: `ai_docs/tasks/002_create_jarvis_hello_gpu_smoke_test.md`.

## Loop

    # 1. push (writes BUILD_INFO first)
    printf 'git=%s%s\npushed=%s\n' "$(git rev-parse --short HEAD)" "$(git diff --quiet HEAD && [ -z "$(git status --porcelain smoke)" ] || echo -dirty)" "$(date -Is)" > smoke/BUILD_INFO
    rsync -avz --exclude bin --exclude logs smoke/ tdagan@jarvis.stevens.edu:~/cs801c/smoke/

    # 2. build on the login node (compile only; never run here)
    ssh tdagan@jarvis.stevens.edu 'cd ~/cs801c/smoke && module load cuda12.8/toolkit && make ARCH=sm_90'

    # 3. estimate, submit, watch
    ssh tdagan@jarvis.stevens.edu 'cd ~/cs801c/smoke && sbatch --test-only hello_gpu.sbatch'
    ssh tdagan@jarvis.stevens.edu 'cd ~/cs801c/smoke && sbatch hello_gpu.sbatch'
    ssh tdagan@jarvis.stevens.edu 'squeue -u tdagan -o "%i %T %M %R %N"'
    ssh tdagan@jarvis.stevens.edu 'sacct -j <id> --format=JobID,State,ExitCode,Submit,Start,End,Elapsed,NodeList,MaxRSS,AllocTRES -P'

    # 4. pull the records
    rsync -avz tdagan@jarvis.stevens.edu:~/cs801c/smoke/logs/ smoke/logs/

## Files a job leaves in `logs/`

- `slurm-<id>.out` / `.err`  — provenance sections plus the program's console output
- `hello_gpu-<id>.csv`       — one row per timed repetition, no derived columns
- `gpu-telemetry-<id>.csv`   — 250 ms clock / power / temperature / throttle trace across the run
