# 04 · Submitting and Monitoring Jobs

← [README](README.md) · Source: JARVIS SharePoint page "Submitting Jobs on JARVIS H100 Queue",
Research Computing FAQs, DuckUte page, user template `commands_demo.sh`, IT email (retrieved
2026-09-29).

## Two ways to use a compute node

"There are two ways to use a compute node, whether a CPU node or GPU node: interactive (`srun`) or
batch (`sbatch`)."

### Interactive session on an H100 node (verbatim)

To request an interactive session on a H100 GPU node using srun:

```bash
$ srun --partition=gpu-h100 --nodes=1 --ntasks=1 --cpus-per-task=64 --gres=gpu:2 --time=01:00:00 --pty bash
```

Or if you wanted to allocate half an H100 node (32 cores and 1 GPU), allowing others to share resources:

```bash
$ srun --partition=gpu-h100 --nodes=1 --ntasks=1 --cpus-per-task=32 --gres=gpu:1 --time=01:00:00 --pty bash
```

Explanation (verbatim):

- `srun`: Runs an interactive job on an allocated node.
- `--partition=gpu-h100`: Requests a node from the GPU partition.
- `--nodes=1`: Allocates an entire node.
- `--ntasks=1`: Runs a single task.
- `--cpus-per-task=64`: Requests all 64 CPU cores.
- `--gres=gpu:2`: Allocates both H100 GPUs.
- `--time=01:00:00`: Limits the session to 1 hour. You can adjust this.
- `--pty bash`: Starts an interactive Bash shell on the allocated node.

Once inside the interactive session, you can run commands as needed, such as checking the GPUs with:

```bash
$ module load cuda12.2   # cuda12.0, 12.1, and 12.4 are also available
$ nvidia-smi
```

or running your program manually:

```bash
$ module list            # see if CUDA is already loaded
$ module load cuda12.2   # if you need to load it
$ ./my_gpu_program
```

"However, you may not always be able to get an interactive session in a timely manner, as other
people may be using the resources. What you ought to do is once you have your program ready to go,
is to submit a batch job."

### Batch script — `h100-sample.sh` (verbatim from the page)

```bash
#!/bin/bash

#SBATCH --job-name=my_gpu_job
#SBATCH --partition=gpu-h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:2
#SBATCH --time=01:00:00 # Set desired wall time. Max runtime is 1 day for the h100 partition, 3 days for h100sxm.
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
#SBATCH --mail-user=jhong8@stevens.edu
#SBATCH --mail-type=BEGIN,END,FAIL # Get email notifications for job start, end, and failure

# Load any required modules
module load cuda12.2 # Adjust as needed

# Activate virtual environment (if using one)
source ~/myenv/bin/activate

# Run your GPU job
srun ./my_gpu_program
```

Submit it:

```bash
$ sbatch h100-sample.sh
```

"Once your job is submitted, it will go into the queue. If there are no other jobs ahead of yours,
it will run right away, but if the system is busy (use `sinfo` to check) and the partition full, it
will wait until resources are available, and then run."

### Anatomy of a job (FAQ / DuckUte pages)

A job consists of two parts:

1. **Resource requests** — the amount of computing resources (CPUs, GPUs, memory, expected run time,
   etc.) that the job will need to successfully run.
2. **Job steps** — tasks that must be executed.

A submission script is a shell script whose first comments, if prefixed with `#SBATCH`, are
interpreted by Slurm as resource requests and submission options. The submission script itself is a
job step; other job steps are created with the `srun` command.

Minimal CPU example (FAQ; requests one task, one CPU, 10 minutes, 2 GB, in `compute-short`):

```bash
#!/bin/bash
#
#SBATCH --job-name=test
#
#SBATCH --time=10:00
#SBATCH --partition=compute-short
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=2G

srun hostname
srun sleep 60
```

> **Slurm directives must be at the top of the script.** Slurm will ignore all `#SBATCH` directives
> after the first non-comment line. Always put your `#SBATCH` parameters at the top of your batch
> script.

`sbatch submit.sh` returns the job id: `Submitted batch job 4796`.

## The user's template — `commands_demo.sh` (in this folder), annotated

```bash
#!/bin/bash
# 1. Slurm Resource Configuration
#SBATCH --job-name=gpu_demo
#SBATCH --partition=gpu-h100          # or gpu-h100sxm (72 h cap, 4 GPUs/node) per the IT email
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64            # whole node; use 32 (h100) / 16 (h100sxm) to share the node
#SBATCH --gres=gpu:2                  # MANDATORY for GPU jobs; gpu:1 is enough for this benchmark
#SBATCH --time=01:00:00               # ≤ 24 h on gpu-h100, ≤ 72 h on gpu-h100sxm
#SBATCH --output=slurm-%j.out         # %j = job id
#SBATCH --error=slurm-%j.err
#SBATCH --mail-user=your_email@stevens.edu   # optional
#SBATCH --mail-type=BEGIN,END,FAIL

# 2. Set Up the Software Environment
module load cuda/12.1                 # the IT page writes `module load cuda12.2`; run `module avail cuda`
source ~/myenv/bin/activate           # only if a Python venv is needed (analysis runs locally for us)

# 3. Move to the Project Directory
cd ~/your_project

# 4. Run the Program
srun python main.py                   # for this project: srun ./bin/vecsim ...
```

**Module names, resolved (probe 2026-09-29):** neither `cuda12.2` nor `cuda/12.1` is a valid
module name. The toolkit modules are `cuda12.0/toolkit`, `cuda12.1/toolkit`, `cuda12.2/toolkit`,
`cuda12.4/toolkit`, `cuda12.8/toolkit`, `cuda13.0/toolkit`. Use `module load cuda12.8/toolkit`
(gives `nvcc` 12.8.93 at `/cm/shared/apps/cuda12.8/toolkit/12.8.1/bin/nvcc`). See
[09_verified_environment.md](09_verified_environment.md).

## Monitoring (verbatim guidance, FAQ)

You can use the Slurm commands `squeue`, `sinfo`, and `scontrol` to check the status of your jobs,
the availability of nodes, and the configuration of the cluster.

```bash
sinfo                    # partitions, time limits, node states (drain / mix / idle / alloc)
squeue -u $USER          # your jobs: JOBID PARTITION NAME USER ST TIME NODES NODELIST(REASON)
squeue                   # everyone's jobs
scontrol show job <id>   # full job record (see 08_duckute.md for a complete example)
scancel <id>             # cancel
```

After submitting, the job enters the queue in the **PENDING** state. When resources become available
and the job has sufficient priority, an allocation is created and it moves to **RUNNING**. If the
job completes correctly it goes to **COMPLETED**, otherwise **FAILED**.

Example `squeue` output from the FAQ:

```
JOBID  PARTITION  NAME      USER      ST  TIME     NODES  NODELIST(REASON)
4796   compute-l  cpu_test  username  R   7:48:16  16     c[019-034]
4813   gpu-l40s   gpu_test  username  R   33:10    1      g101
```

## Output files

The scheduler automatically creates an output file containing the result of the commands run in
the script. It is named `slurm-<jobid>.out` by default, customizable via `--output` / `--error`
(`%j` expands to the job id). Read it with `cat slurm-4796.out`.

## Tips specific to this benchmark

- Put `nvidia-smi --query-gpu=name,compute_cap,memory.total,clocks.sm,clocks.mem,temperature.gpu --format=csv`
  at the top of every job so the CSV provenance (GPU model, clocks) is in the `.out` file.
- Use `srun` inside the batch script for the benchmark binary (as the page does) so SLURM accounts
  for the step; a bare `./bin/vecsim` also works on the allocated node.
- `--cpus-per-task` matters for the CPU-serial arm only for pinning; the CPU arm is single-threaded.
  16 cores is plenty and leaves the SXM node shareable.
- Email notifications (`--mail-type=END,FAIL`) are the cheapest way to know a multi-hour sweep finished.
