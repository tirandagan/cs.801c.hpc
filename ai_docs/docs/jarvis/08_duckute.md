# 08 · DuckUte — the secondary (CPU-only) cluster

← [README](README.md) · Source: DuckUte SharePoint page, public RCS site (retrieved 2026-09-29).
Kept in full because its SLURM walkthrough and `scontrol` example are more complete than JARVIS's,
and it is the fallback for CPU-only work when JARVIS queues are busy.

## What it is (verbatim)

DuckUte is a High-Performance Computing (HPC) Linux cluster built on the free open source OpenHPC
platform. It provides provisioning tools, resource management, I/O clients, development tools, and
a variety of scientific libraries. DuckUte is free for all campus researchers.

The HPC cluster "DuckUte" runs on Rocky Linux operating system with OpenHPC 3.x and Slurm resource
manager. It currently consists of a head node (`duckute.stevens.edu`) and 46 compute nodes grouped
by the type of CPU (8-core, 10-core, 12-core and 20-core).

Supported CPUs: 8-core Intel(R) Xeon(R) CPU E5-2680 0 @ 2.70GHz; 10-core Intel(R) Xeon(R) CPU
E5-2680 v2 @ 2.80GHz; 12-core Intel(R) Xeon(R) CPU E5-2680 v3 @ 2.50GHz; 20-core Intel(R) Xeon(R)
Gold 6148 CPU @ 2.40GHz. The cluster is built from the old VLE hardware and currently consists of
the three HPE Gen8/9 Blade servers located in Datacenter (Hoboken).

Public RCS site adds: 31 shared mixed CPU compute nodes (8/10/12-core E5-2680 with 251 GB RAM),
1,152 total CPUs, up to 100 TB storage, 10 Gb interconnects; software C, C++, Python, R, Matlab,
Silo, Valgrind; additional software on request. **NVIDIA GPUs (Quadro K3100M, GRID K2, GRID K1) are
no longer available in DuckUte.**

Links: OpenHPC https://openhpc.community/ · OpenHPC 3.x https://github.com/openhpc/ohpc/wiki/3.x ·
Slurm https://slurm.schedmd.com/

## Getting started (verbatim)

To start using DuckUte, you will need: an active Stevens account; an SSH client; some familiarity
with Unix/Linux command-line environments, and notions of shell scripting.

Request access via the HPC Access Request Form (https://support.stevens.edu/support/catalog/items/156).
Once granted, log in with your Stevens credentials:

```bash
ssh user_name@duckute.stevens.edu      # provide your Stevens password when prompted
```

## How to submit a job (verbatim)

DuckUte uses SLURM as the job scheduler and resource manager (`sbatch`, `srun`, `squeue`, `scancel`).
A typical job consists of resource requests and job steps; a submission script is a shell script
whose first `#SBATCH` comments are interpreted by Slurm.

Example requesting one task with one CPU for 10 minutes, 2 GB of memory, in the default partition:

```bash
#!/bin/bash
#
#SBATCH --job-name=test
#
#SBATCH --time=10:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=2G
srun hostname
srun sleep 60
```

Slurm directives must be at the top of the script; Slurm ignores all `#SBATCH` directives after the
first non-comment line. Save as `submit.sh` (e.g. with `vi`) and submit:

```
$ sbatch submit.sh
Submitted batch job 1377
```

## Monitoring (verbatim examples)

```
[user@threehead~]$ sinfo
PARTITION AVAIL TIMELIMIT NODES STATE NODELIST
all*      up    1-00:00:00    1 alloc c24-1
all*      up    1-00:00:00   29 idle  c16-[1-16],c20-[1-7],c24-[2-7]
long      up    14-00:00:0    1 alloc c24-1
long      up    14-00:00:0   29 idle  c16-[1-16],c20-[1-7],c24-[2-7]
cpu16     up    7-00:00:00   16 idle  c16-[1-16]
cpu20     up    7-00:00:00    7 idle  c20-[1-7]
cpu24     up    7-00:00:00    1 alloc c24-1
cpu24     up    7-00:00:00    6 idle  c24-[2-7]
```

```
[user@threehead ~]$ squeue
JOBID PARTITION NAME    USER ST TIME  NODES NODELIST(REASON)
172   cpu24     JobName user R  6:38  1     c24-1
```

Job states: PENDING → RUNNING → COMPLETED (or FAILED). Output file `slurm-<jobid>.out`
(`$ cat slurm-172.out`).

Full job record:

```
[user@threehead ~]$ scontrol show job 172
JobId=172 JobName=Job172
UserId=user(16586540) GroupId=domain users(16777217) MCS_label=N/A
Priority=1 Nice=0 Account=ses QOS=normal
JobState=RUNNING Reason=None Dependency=(null)
Requeue=1 Restarts=0 BatchFlag=1 Reboot=0 ExitCode=0:0
RunTime=00:17:51 TimeLimit=5-00:00:00 TimeMin=N/A
SubmitTime=2024-12-04T15:26:28 EligibleTime=2024-12-04T15:26:28
AccrueTime=2024-12-04T15:26:28
StartTime=2024-12-04T15:26:28 EndTime=2024-12-09T15:26:28 Deadline=N/A
SuspendTime=None SecsPreSuspend=0 LastSchedEval=2024-12-04T15:26:28 Scheduler=Main
Partition=cpu24 AllocNode:Sid=threehead:640781
ReqNodeList=(null) ExcNodeList=(null)
NodeList=c24-1
BatchHost=c24-1
NumNodes=1 NumCPUs=24 NumTasks=24 CPUs/Task=1 ReqB:S:C:T=0:0:*:*
ReqTRES=cpu=24,mem=1M,node=1,billing=24
AllocTRES=cpu=24,mem=1M,node=1,billing=24
Socks/Node=* NtasksPerN:B:S:C=0:0:*:* CoreSpec=*
MinCPUsNode=1 MinMemoryNode=0 MinTmpDiskNode=0
Features=(null) DelayBoot=00:00:00
OverSubscribe=OK Contiguous=0 Licenses=(null) Network=(null)
Command=/home/CAMPUS/user/command.slurm
WorkDir=/home/CAMPUS/user/workdir
StdErr=/home/CAMPUS/user/log.err
StdIn=/dev/null
StdOut=/home/CAMPUS/user/log.out
Power=
```

## File transfer, best practices, support (verbatim)

- Transfer with SSH/SCP clients: PuTTY, WinSCP, FileZilla, MobaXTerm.
- Best practices: same five rules as JARVIS (appropriate partition/resources; scratch for temp
  files; modules, no unpermitted installs; parallel-programming best practices; respect policies).
- Support: duckute-support@stevens.edu or a ticket via https://support.stevens.edu/ .

## Node naming convention (verbatim)

All compute nodes are named `[Type of node][Number of CPU cores]-[Number of node]`: "c" for
CPU-only; number of CPU cores 16, 20 or 24; sequential node number in the group. Example: `c20-7`
is the seventh compute node with 2×10-core Intel Xeon E5-2680 v2 @ 2.80GHz.
