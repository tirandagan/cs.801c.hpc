# 02 · Hardware, Nodes, Storage, Networking

← [README](README.md) · Source: JARVIS SharePoint page ("Technical Specifications", "Working on
JARVIS → Technical Notes"), RCS newsletters, Research Computing FAQs (retrieved 2026-09-29).

## Cluster summary (JARVIS page)

- 70+ servers with 4,000+ cores
- 29 TB of memory
- Around 500 FP32 TFLOPS of computational power
- Around 2 petaflops of GPU power
- HDR 100 GB/s and NDR 400 GB/s InfiniBand interconnects
- 1.2 PB of production storage and 1 PB of archive storage
- CPU, NVIDIA L40S, H100 and H200 GPU and High Frequency nodes
- Hardware and HPC management software from DELL; Kalray Pixstor storage; SLURM on Rocky Linux;
  Bright Cluster Manager (FAQ). Located in the data center in the Library basement, Hoboken, NJ.

## Compute details (verbatim list)

- 1 Login Node (jarvis.stevens.edu)
- 1 Head Node
- 2nd Head Node (Coming Soon)
- 42 Dual Socket Intel Xeon Platinum 8358 CPU @ 2.60GHz Nodes (2688 cores total)
- 6 Dual Intel(R) Xeon(R) Gold 6444Y @ 3.6GHz Nodes (384 total)
- 2 Dual Socket Intel(R) Xeon(R) Platinum 8462Y+ quad NVIDIA L40S GPU Nodes
- 3 Dual Intel(R) Xeon(R) Platinum 8462Y+ @ 4.1GHz quad NVIDIA L40S GPU Nodes
- 4 Dual Socket Intel(R) Xeon(R) Platinum 8462Y+ dual NVIDIA **H100 NVL** GPU Nodes
- 4 Dual Socket Intel(R) Xeon(R) Platinum 8462Y+ quad NVIDIA **H100 SXM** GPU Nodes
- 3 Dual Intel(R) Xeon(R) 6747P @ 2.7GHz NVIDIA H200 GPU Nodes
- 3 Dual Socket Intel(R) Xeon(R) Gold 6444Y 4.00 GHz Nodes

## Node table (verbatim)

| Count | Cores/node | Total cores | Processor / Graphics | Mem / node | Disks, type, usable | Tag |
|---|---|---|---|---|---|---|
| 4 | 64 | 256 | Intel Xeon Platinum 8358 CPU @ 2.60GHz | 1.0 Ti | 2x, SAS SSD, 960 GB | bigmem |
| 38 | 64 | 2432 | Intel Xeon Platinum 8358 CPU @ 2.60GHz | 256 GB | 2x, SAS SSD, 960 GB | compute |
| 3 | 32 | 96 | Intel(R) Xeon(R) Gold 6444Y 4.00 GHz | 512 GB | 892.8 GB | compute-hf |
| 6 | 64 | 384 | Intel(R) Xeon(R) Gold 6444Y @ 3.6GHz | 512 GB | 894.3 GB | compute-v2 |
| 4 | 64 | 256 | Intel Xeon Platinum 8358 CPU @ 2.60GHz / H100 | 1 TB | 2x, SAS SSD, 960 GB | gpu-h100 |
| 2 + 3 | 32 + 64 | 256 | Intel Xeon Platinum 8358 CPU @ 2.60GHz / L40s (4) **+** Intel(R) Xeon(R) Platinum 8462Y+ @ 4.1GHz / L40s (4) | 256 / 256 GB | 2x, SAS SSD, 960 GB | gpu-l40s |
| 4 | 32 | 128 | Intel(R) Xeon(R) Platinum 8462Y+ | 512 GB | NVMe SSD, 1.5 TB | gpu-h100sxm |
| 3 | 96 | 288 | Intel(R) Xeon(R) 6747P @ 2.7GHz | 1.5 TB | NVMe SSD, 1.6 TB | gpu-h200 |

Note the page is internally inconsistent about the H100 hosts: the node table lists the `gpu-h100`
hosts as Xeon Platinum 8358 with 1 TB, while the compute-details list and the "Submitting Jobs"
section describe them as Xeon Platinum 8462Y+ with 2×32 cores and 256 GB. Treat CPU model and RAM
of the H100 nodes as **verify on login node** (`scontrol show node g001`, `g011`).

### GPU nodes as described in the "Submitting Jobs" section

| Partition | Nodes | CPUs / node | RAM / node | GPUs / node | Max runtime |
|---|---|---|---|---|---|
| gpu-h100 | 4 (g001–g004) | 2 × 32 cores | 256 GB | 2 × H100 (NVL) | 24 h |
| gpu-h100sxm | 4 (g011–g014) | 2 × 32 cores | 512 GB | 4 × H100 SXM | 72 h |
| gpu-l40s | 2 (+3 newer) (g101–g102, g201–g203) | 2 × 32 cores | 256 GB | 4 × L40S | 24 h |
| gpu-h200 | 3 (g211–g213) | 2 × 48 cores (Xeon 6747P @ 2.7 GHz) | 1.5 TB (table) | 4 × H200 | 24 h |

### Why the H100 variant matters for this project

- **H100 NVL** (gpu-h100): PCIe form factor, 94 GB HBM3, lower power and clocks than SXM; 2 per node.
- **H100 SXM** (gpu-h100sxm): 80 GB HBM3, 3.35 TB/s, full 132-SM part; 4 per node, NVLink between them.
  Both are compute capability 9.0 (`sm_90`). Bandwidth-bound kernels will time differently on the two
  parts, so record which partition every results file came from and never mix them in one sweep.
  (GPU model details are NVIDIA public specs, not from the Stevens page; confirm with `nvidia-smi`.)

## Storage details (verbatim)

- **Clustered Storage** — 1.2 PB of SAS/SATA/SSD disks; Pixstor GPFS filesystem `/mmfs1`; used for
  Project Data and `/home` (`/home` is a symlink to `/mmfs1/home`).
- **Local Scratch** — 850 GB of SSD on each compute node, mounted at `/local`.
- **Local Head Node storage** — 800 GB at `/cm/shared`.

See [05_storage_and_data_transfer.md](05_storage_and_data_transfer.md) for usage policy.

## Networking details (verbatim)

- **Application Network** — InfiniBand (IB), 100 Gb HDR and 400 Gb NDR.
- **Storage Network** — uses the same IB network above.

## History (for context)

- June 2024 newsletters: JARVIS launched with 46 servers, 2,752 cores, 14 TB memory, >150 TFLOPS,
  HDR 100 InfiniBand, 1.2 PB storage, "integrated GPUs"; "Additional H100 GPUs are anticipated to
  arrive in Fall semester."
- The Research Computing FAQs page still says "over 50 compute nodes … 2 NVIDIA L40S GPU nodes, and
  4 NVIDIA H100 GPU nodes (available based on requirements)" and "100Gbps connectivity" — older than
  the current JARVIS page, which is the authority on node counts.
