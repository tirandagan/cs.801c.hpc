# 06 · Best Practices, Policies, and Support

← [README](README.md) · Source: Research Computing FAQs, RCS Resources home, public RCS site,
DuckUte page (retrieved 2026-09-29).

## Best practices for using the HPC cluster (verbatim, FAQ)

- Use the appropriate partition and resources for your job. Do not request more resources than you
  need, as this will affect the performance and efficiency of the cluster.
- **Do not run jobs on the login node, they should be scheduled via slurm.**
- Use the scratch space for temporary files and data. Do not store large or permanent files on the
  home directory, as this will affect the backup and recovery of the cluster.
- Use the modules system to load and unload the software and libraries that you need for your job.
  Do not install software on the cluster without permission, as this will affect the security and
  compatibility of the cluster.
- Use the best practices for parallel programming and optimization. Do not run serial or inefficient
  code on the cluster, as this will affect the speed and quality of your results.
- Respect the policies and rules of the cluster. Do not abuse or misuse the cluster, as this will
  affect the availability and reliability of the cluster.

Interpretation for this project: the CPU-serial and GPU-serial arms are *deliberately* serial
controls; that is legitimate benchmark methodology, but keep their caps tight (documented in the
spec) so a `<<<1,1>>>` kernel never occupies an H100 node for hours.

## Troubleshooting a failed job (verbatim steps, FAQ)

1. Look for any obvious issues in job files — in application output/error files; in job
   output/error files.
2. Check for behaviors in job metric portals.
3. Reach out to point of contact with: behavior observed; location of error files and what error
   lines may be important; Job ID of problem job.
4. Escalate to application vendor or IT point of contact.

## Cost and priority model

- "This service is provided free of charge, based on a fair share usage to ensure equitable access
  for all users."
- "Researchers have the option to request priority access to the cluster for a fee. Priority access
  provides enhanced resource allocation and faster job execution times. This option is particularly
  useful for resource-intensive computation and is recommended for all funded projects."
- GPU H100/H200 queues are access-controlled ("Limited"); L40S is open to all.

## Software policy

- The HPC cluster offers widely-used research software and compilers; IT assists with installation
  of non-standard software but "will not purchase licenses for researchers, we will only host
  previously purchased software."
- Additional software needs → submit a support ticket: https://support.stevens.edu/support/tickets/new
- Do not install software without permission (best practices). User-space installs under `$HOME`
  (e.g. `uv`, a Python venv, a from-source Postgres for the pgvector baseline) are the usual grey
  zone on academic clusters — **ask support before running any persistent service** on a node.

## Contacts

| Who | How |
|---|---|
| Client Support Services (all JARVIS technical support) | support@stevens.edu · phone 201-216-5500 · Stevens Support Portal & Attila Chat https://support.stevens.edu/ |
| HPC Access Request Form | https://support.stevens.edu/support/catalog/items/156 |
| General support / software request ticket | https://support.stevens.edu/support/tickets/new |
| Research Computing Services (RCS) lead | Hammad Ali, Senior Director Infrastructure Services — hali3@stevens.edu |
| DuckUte support | duckute-support@stevens.edu |
| RCS internal resources (SharePoint) | https://stevens0.sharepoint.com/sites/IT_Intranet/SitePages/Research-Computing-Services-Resources.aspx |
| RCS public site | https://www.stevens.edu/page-chapter/research-computing |
| Slurm documentation | https://slurm.schedmd.com/documentation.html |

## Research Computing Services (RCS) — what else exists

From the public RCS page: computing (JARVIS, DuckUte), storage services (on-prem and cloud, data
lifecycle planning, backups, retention), hosting services (on-prem data center, 24/7 monitoring),
software & licensing, consulting (grant writing, onboarding, security best practices; hardware
hosting/installation at a cost), workshops & training with vendor partners, and a CUI environment
(Microsoft Azure GCC High) for controlled-unclassified / DoD compliance work.

Governance: the Research Computing Committee (co-chairs Hammad Ali and Jason Rabinovitch, ME)
advises strategy, reviews resource allocation and proposals, and develops standards including a
chargeback model. Computer Science members include Philippos Mordohai, Zining Zhu, Jonggi Hong,
Zhaozhuo Xu, and Xiaodong Yu.

"Onboarding and Training Sessions — Check back here for a schedule of available training sessions
and HPC user meetings." (RCS Resources home; no schedule posted as of 2026-09-29.)
