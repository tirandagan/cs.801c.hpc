# Sources and provenance

All content in this folder was captured on **2026-09-29** by reading the pages below in the user's
signed-in Chrome session (Stevens SSO) via Claude in Chrome, plus public pages via direct fetch.
SharePoint pages are behind Stevens login; the URLs will not open without it.

| # | Source | URL | Captured | Notes |
|---|---|---|---|---|
| 1 | JARVIS (SharePoint, IT Intranet) | https://stevens0.sharepoint.com/sites/IT_Intranet/SitePages/JARVIS.aspx | Full text incl. the three collapsed sections (Getting Started; Working on JARVIS; Submitting Jobs on JARVIS H100 Queue) | Authority for node counts, queues, H100 job examples |
| 2 | Research Computing Services Resources (SharePoint home) | https://stevens0.sharepoint.com/sites/IT_Intranet/SitePages/Research-Computing-Services-Resources.aspx | Full text | Free fair-share vs paid priority; newsletter links |
| 3 | DuckUte (SharePoint) | https://stevens0.sharepoint.com/sites/IT_Intranet/SitePages/DuckUTE.aspx | Full text | Reproduced in 08_duckute.md |
| 4 | Research Computing FAQs (SharePoint) | https://stevens0.sharepoint.com/sites/IT_Intranet/SitePages/Research-Computing-FAQs.aspx | Full text | Older node counts than #1; best practices, contacts |
| 5 | Research Computing Services (public) | https://www.stevens.edu/page-chapter/research-computing | Full text | Services portfolio, governance, public FAQ |
| 6 | RCS newsletter "Launching Soon" (2024-06-03) | https://t.e2ma.net/webview/dj4des/2c326b0cd865be3d26cb134de40cbb82 | Full text | Launch specs (46 servers) |
| 7 | RCS newsletter "Now Available" (2024-06-28) | https://t.e2ma.net/webview/djo9js/72199e29f69bc3ab6af1934798cfb45d | Full text | "Additional H100 GPUs anticipated Fall" |
| 8 | RCS Update (2024-12-03) | https://t.e2ma.net/message/xeum5s/lxkmlph | **Not captured** — HTTP 404 | Ask IT for a copy if needed |
| 9 | Research Computing Services Finder | https://research-computing.vercel.app/ | **Not captured** — Chrome site permission was declined for this domain | Re-read on request |
| 10 | IT email granting H100 queue access | (user's mailbox; pasted into chat) | Verbatim in 03_partitions_and_queues.md | Partition names, `--gres` rule, 4 GPUs per g01X node |
| 11 | `commands_demo.sh` | this folder | User-supplied job template | Annotated in 04_submitting_jobs.md |
| 12 | HPC Access Request Form | https://support.stevens.edu/support/catalog/items/156 | Link only (login required) | |
| 14 | Live probe of the login node over SSH (2026-09-29) | `ssh tdagan@jarvis.stevens.edu` | Read-only commands (`module avail`, `sinfo`, `scontrol`, `sacctmgr`, `sshare`, `curl -I`) | Recorded in 09_verified_environment.md; overrides the page where they differ |
| 13 | Slurm documentation | https://slurm.schedmd.com/documentation.html | Link only | Referenced by the FAQ and DuckUte pages |

## Known inconsistencies between sources

- **H100 node hosts:** the JARVIS node table lists `gpu-h100` on Xeon Platinum 8358 / 1 TB; the
  compute-details list and the H100 job section say Xeon Platinum 8462Y+ / 2×32 cores / 256 GB.
- **L40S node count:** node table 2 + 3 nodes (g101–g102, g201–g203); the job section says "two nodes".
- **Cluster size:** FAQ says "over 50 compute nodes"; JARVIS page says 70+ servers (FAQ is older).
- **CUDA module names:** page `cuda12.2` (+12.0/12.1/12.4); user template `cuda/12.1`; **actual** `cudaXX.Y/toolkit` (12.0–13.0).
- **bigmem limit:** page 72 h; SLURM 14 days. **preemptable** partition exists but is undocumented.
- **GPU availability wording:** public FAQ "L40S available … H100 can be made available based on
  requirements" vs the current page listing H100 NVL, H100 SXM and H200 partitions.

Where sources disagree, the JARVIS page (#1) wins for cluster facts, and anything unresolved is
marked **verify on login node** in the topic files.

## Not from any source (derived guidance)

`07_project_playbook.md` and the "Tips" / "Why it matters" call-outs in other files are this
project's own interpretation, combining the cluster rules with `CLAUDE.md`'s measurement
invariants. GPU product details (NVL 94 GB vs SXM 80 GB, sm_90) are NVIDIA public specs, not
Stevens documentation.
