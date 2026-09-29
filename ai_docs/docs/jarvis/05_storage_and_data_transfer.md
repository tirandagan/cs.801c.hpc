# 05 · Storage and Data Transfer

← [README](README.md) · Source: JARVIS SharePoint page "Storage Details", Research Computing FAQs,
DuckUte page (retrieved 2026-09-29).

## File systems (verbatim)

| Area | Path | Size / medium | Purpose |
|---|---|---|---|
| Clustered Storage (Pixstor GPFS) | `/mmfs1` | 1.2 PB of SAS/SATA/SSD disks | Project Data and `/home` (`/home` is a symlink to `/mmfs1/home`) |
| Local Scratch | `/local` | 850 GB of SSD on each compute node | temporary files during a job |
| Local Head Node storage | `/cm/shared` | 800 GB | cluster-shared software area (Bright Cluster Manager convention) |
| Archive | — | 1 PB | "archive storage" (no path published; ask support) |

Both the application and storage networks run over the same InfiniBand fabric (100 Gb HDR /
400 Gb NDR), so `/mmfs1` is fast enough for streaming a multi-GB candidate corpus into a job.

## Policy (verbatim best practices)

- "Use the scratch space for temporary files and data. Do not store large or permanent files on the
  home directory, as this will affect the backup and recovery of the cluster."
- Quotas and purge policy for `/local` and `/mmfs1` are **not published** on the pages read —
  **verify on login node** (`quota -s`, `df -h /mmfs1`, `mmlsquota` if available) before staging the
  1 M-row (6 GB) or synthetic 10 M-row (61 GB) corpus.

## Transferring files (verbatim)

"You can use the Secure Shell (SSH) protocol to transfer files to and from the cluster. SSH is a
secure and encrypted method of remote access and file transfer. You can use SSH clients such as
PuTTY, WinSCP, or FileZilla and MobaXTerm to connect to the cluster and transfer files via SCP."

From macOS the equivalent command-line tools are `scp`, `sftp`, and `rsync` over SSH:

```bash
# push the project (excludes are illustrative; the real list lives in setup_environment.md)
rsync -avz --exclude .git --exclude bin --exclude build ./ <user>@jarvis.stevens.edu:~/cs801c/

# pull results
rsync -avz <user>@jarvis.stevens.edu:~/cs801c/results/ ./results/
```

Every new SSH connection triggers password + OKTA MFA, so multiplex connections (see
[07_project_playbook.md](07_project_playbook.md)).

## Data-staging pattern for this project

1. Keep code and the immutable `results/*.csv` under `/mmfs1/home/<user>/…` (backed up, shared with
   compute nodes).
2. Stage large input corpora once under a project directory on `/mmfs1` (e.g. `~/cs801c/data/`),
   never regenerate them per job (the identical-inputs invariant).
3. Inside a job, copy the corpus to `/local` only if a measurement is sensitive to GPFS read
   latency (the H2D timing starts from host RAM, so normally unnecessary).
4. Never rely on `/local` surviving past the job.
