# 01 · Access and Login

← [README](README.md) · Source: JARVIS SharePoint page "Getting Started" section, Research Computing
FAQs, public RCS site (retrieved 2026-09-29; see [sources.md](sources.md)).

## Prerequisites (verbatim list from the JARVIS page)

- An Active Stevens Account.
- VPN must be enabled before connecting to the cluster from off campus.
- Granted access to JARVIS. Please see the instructions for how to request access to JARVIS above.
- An OKTA multi-factor authentication.
- An SSH client. To work with the cluster, you will need to have an SSH client on your computer.

## Requesting access

- Submit the **HPC Access Request Form** on the Stevens Support Portal:
  https://support.stevens.edu/support/catalog/items/156
- Who can use it (FAQ): "HPC clusters are available to all faculty, staff, and students at the
  Stevens Institute of Technology. It is free to use for anyone conducting scientific research at
  Stevens. Any faculty member can request access for their lab members doing active research to get
  an account with a base storage allocation on the global, shared pool of resources. **Students need
  their sponsors' approval.**" The public RCS FAQ adds: include the faculty research sponsor on the form.
- JARVIS is described as "available for sponsored or departmental research"; DuckUte is the
  general-purpose free cluster (see [08_duckute.md](08_duckute.md)).
- GPU queues are gated separately. The `gpu-h100`, `gpu-h100sxm` and `gpu-h200` partitions are
  marked **Limited** users; access is granted by IT (the user of this repo has been granted both H100
  queues, see [03_partitions_and_queues.md](03_partitions_and_queues.md)). The public FAQ: "L40S GPUs
  are available on JARVIS and H100 can be made available based on requirements. Submit a support
  ticket for more information."
- Locked out of your Stevens account: "Submit a research computing ticket or wait until the session
  lock-out period expires."

## SSH client resources (from the page)

JARVIS HPC cluster runs on the latest Rocky Linux operating system, which natively supports the
Secure Shell or SSH protocol for all connections over the network.

- **Linux** (Ubuntu, SUSE, CentOS, Kali, …): the built-in terminal can be used; typically no
  additional SSH client is required. Advanced clients add X11 server, multiple tabs, GUI.
- **macOS**: built-in Terminal. Advanced clients optional.
- **Windows**: PowerShell or Command Prompt have a built-in SSH client; Windows-optimized clients
  are also listed.

Tested SSH clients:

| Client | URL |
|---|---|
| PuTTY | https://www.chiark.greenend.org.uk/~sgtatham/putty/latest.html |
| MobaXterm | https://www.mobatek.net/ |
| Terminator | https://github.com/gnome-terminator/terminator |

To use cluster applications in GUI mode you need an X server on the client side. Linux usually has
X11 by default; Windows and macOS need to install it:

| X server | URL |
|---|---|
| Xming X Server for Windows | https://sourceforge.net/projects/xming/ |
| XQuartz for macOS | https://www.xquartz.org/ |

"It may be beneficial for you to also have a remote file manager, such as WinSCP. Uploading and
downloading the large files to and from JARVIS may be easier, more convenient and user-friendly
than by using the other tools."

## Login node details (from the page)

JARVIS cluster has a **login node, head node and compute nodes**. Users only need to interact with
the login node. While all the jobs are running in the compute nodes and managed by the software in
the head node, access to these subsystems is restricted to administrators only.

**DNS:** `jarvis.stevens.edu`

Login examples:

```powershell
C:\Users\username> ssh username@jarvis.stevens.edu
```

```bash
[username@computername ~]$ ssh username@jarvis.stevens.edu
```

When the connection is established, you will have to type in your Stevens account password and
confirm your identity by OKTA MFA.

**Access Method — SSH with short AD credentials:** if the login account is `user123@stevens.edu`,
log in with `user123`.

Then you will reach the command line, where you can load applications, set up and run the jobs.

| Count | Cores/node | Processor, GPU | Mem | Disks, Type, Usable | Tag |
|---|---|---|---|---|---|
| 1 | 32 | Intel(R) Xeon(R) Silver 4314 CPU @ 2.40GHz | 128 GB | 1x, SSD, 960 GB | login |

## This user's access (verified 2026-09-29)

- Username: `tdagan`. The user's SSH public key is installed on JARVIS, so
  `ssh tdagan@jarvis.stevens.edu` opens a shell with **no password and no OKTA prompt** (BatchMode
  works, which is what lets Claude Code run remote `make`/`--validate` and read-only probes).
- The name resolves to 155.246.125.20 and lands on one of several login nodes (`l002` observed).
- VPN is still required from off campus.
- Member of the `jarvis-users-h100` group (the AllowGroups of both H100 partitions).

## Rules tied to login

- **"Do not run jobs on the login node, they should be scheduled via slurm."** (FAQ best practices).
  Compiling and editing on the login node is the normal workflow; benchmark runs go through
  `srun`/`sbatch` (see [04_submitting_jobs.md](04_submitting_jobs.md)).
- With key authentication there is no per-session MFA cost; an SSH `ControlMaster` entry is still
  a convenience for rsync loops (see [07_project_playbook.md](07_project_playbook.md)).
