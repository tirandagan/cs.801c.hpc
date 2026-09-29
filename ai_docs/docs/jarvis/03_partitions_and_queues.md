# 03 · Partitions (Queues) and Limits

← [README](README.md) · Source: JARVIS SharePoint page "Working on JARVIS → Queue Details" and
"Submitting Jobs on JARVIS H100 Queue"; IT access email to the user (retrieved 2026-09-29).

## Queue details (Fairshare enabled) — verbatim table

| Name | Purpose | Limits per job / user (run time, priority) | Valid resources (nodes) | Valid users |
|---|---|---|---|---|
| bigmem | Jobs that utilize high memory | Runtime/j: 72 hours | b[001-004] | All |
| compute | Standard compute jobs | Runtime/j: 72 hours; Priority: Medium | c[010-038] | All |
| compute-hf | High frequency compute jobs | Runtime/j: 72 hours | c[101-103] | All |
| compute-long | Long-term compute jobs, one week | Runtime/j: 168 hours; Priority: Low | c[010-038] | All |
| compute-short | Quick compute jobs, one day or less | Runtime/j: 24 hours; Priority: High | c[010-038] | All |
| compute-v2 | Standard compute jobs on faster CPU | Runtime/j: 72 hours; Priority: Medium | b[005-010] | All |
| davidson-dev | Reserved for Davidson Development | Runtime/j: Unlimited; Priority: Highest | c[007-009] | Davidson |
| davidson-prod | Reserved for Davidson Production | Runtime/j: Unlimited; Priority: Highest | c[001-006] | Davidson |
| gpu-h100 | H100 GPU Jobs | Runtime/j: 24 hours | g[001-004] | Limited |
| gpu-h200 | H200 GPU Jobs | Runtime/j: 24 hours | g[211-213] | Limited |
| gpu-l40s | L40S GPU Jobs | Runtime/j: 24 hours; Priority: Medium | g[101-102], g[201-203] | All |
| gpu-h100sxm | H100 SXM GPU Jobs | Runtime/j: 72 hours | g[011-014] | Limited |

"Fairshare enabled" means priority decays with recent usage by you/your account; there is no
dollar cost. The `compute*` partitions share the same node pool with different time caps and
priorities (short = high priority, long = low priority).

### Live corrections (probe 2026-09-29, see [09_verified_environment.md](09_verified_environment.md))

- `bigmem` MaxTime is actually **14 days**, not 72 h.
- There is an extra **`preemptable`** partition (b[001-010], c[007-009,101-103]; 24 h; MaxNodes=1;
  PreemptMode=REQUEUE; priority 50) not documented on the page.
- GRES strings: `gpu:h100:2` (gpu-h100), `gpu:h100:4` (gpu-h100sxm), `gpu:h200:4`, `gpu:l40s:4`.
- QoS priorities: compute-short 500 > compute 400 > everything else 100 > preemptable 50
  (davidson 600). OverSubscribe=NO on the GPU partitions; DefMemPerNode unlimited.
- Access to the H100 partitions is by Linux group `jarvis-users-h100` (AllowAccounts=ALL).

## The four GPU partitions (verbatim from "Submitting Jobs")

There are currently four GPU partitions on Jarvis that can be used. They are

- **gpu-h100**, mentioned above. There are four nodes. Each node has 2x32 core CPUs, 256GB of RAM,
  and 2 H100 GPUs. Max runtime for a job is 24 hours.
- **gpu-h100sxm**. There are four nodes. Each node has 2x32 core CPUs, 512GB of RAM, and 4 H100 GPUs.
  Max runtime for a job is 72 hours.
- **gpu-l40s**. There are two nodes. Each node has 2x32 core CPUs, 256GB of RAM, and 4 L40S GPUs.
  Max runtime for a job is 24 hours.
- **gpu-h200**. There are 3 nodes. Each node has 2x48 core Intel(R) Xeon(R) 6747P @ 2.7GHz and 4 H200
  GPUs. Max runtime for a job is 24 hours.

The batch-script comment on the same page: "Max runtime is 1 day for the h100 partition, 3 days for
h100sxm."

## IT email granting H100 queue access (verbatim, received by the user)

> You have been granted access to the queues with H100 GPUs in the HPC Cluster "JARVIS." To get
> started with submitting your jobs to these queues, please specify the name of the queue as either
> "gpu-h100" or "gpu-h100sxm" in your SBATCH script. Here's how you can do it:
>
> ```
> #SBATCH --partition=gpu-h100      # Partition (queue) name
> ```
> or
> ```
> #SBATCH --partition=gpu-h100sxm   # Partition (queue) name
> ```
>
> Since you're planning to use GPUs, it's crucial to include a line for generic consumable
> resources. You can achieve this by adding the following line to your script:
>
> ```
> #SBATCH --gres=gpu:1
> ```
>
> This line requests one GPU for your job, but feel free to adjust the number as per your
> requirements. Just to give an idea, each of the H100 SXM nodes g01X can provide you with up to 4
> NVIDIA H100 SXM GPUs. So, if you're looking to take full advantage of all available GPUs on node
> g011, you'll need to modify your SBATCH script to include this line:
>
> ```
> #SBATCH --gres=gpu:4
> ```

## Choosing a partition for this project

| Need | Partition | Why |
|---|---|---|
| Timed sweeps for `results/` (single GPU, hours) | `gpu-h100sxm` | 72 h cap; H100 SXM is the full-bandwidth part the roofline numbers assume; 512 GB host RAM covers a 61 GB pinned corpus |
| Quick validate / smoke builds | `gpu-h100` | 24 h cap is irrelevant for minutes-long jobs; may queue faster if SXM nodes are busy |
| Cross-GPU comparison point | `gpu-l40s` (all users) or `gpu-h200` (limited) | L40S is an Ada part with GDDR6 (much lower bandwidth) — a legitimate second data point if A100 is unavailable |
| CPU-serial reference at large N | any `compute*` | The CPU arm does not need a GPU node; but the measurement invariants require identical inputs and flags, so prefer running all arms on the same node in one job |

Never quote timings from `gpu-h100` and `gpu-h100sxm` in the same table without labelling the GPU:
the NVL and SXM parts differ in memory bandwidth and clocks.

## Checking partition state

```bash
sinfo                                   # all partitions, time limits, node states
sinfo -p gpu-h100sxm -o "%P %a %l %D %T %N"
squeue -p gpu-h100sxm                   # who is queued/running there
scontrol show partition gpu-h100sxm     # limits, QoS, per-user caps (verify on login node)
scontrol show node g011                 # GRES count, CPUs, memory of one SXM node
```

The FAQ's sample `sinfo` output (older snapshot) showed `gpu-h100 up 1-00:00:00 4 drain* g[001-004]`
and `gpu-l40s up 1-00:00:00 1 mix g101`; node states `drain`, `mix`, `idle`, `alloc` are normal SLURM
states — check before submitting a long job.
