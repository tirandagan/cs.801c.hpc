# Agent 2: GPU cost models, offload and CPU-vs-GPU characterization (2026-10-06)

Scope: prior art for contribution 1 (per-link bytes model of one-query exact scoring, t0 and
bandwidths calibrated in the binary, H100, FP32 and int8) and hypothesis H2 (a GPU fed over PCIe
does not beat a 16-thread vectorized CPU at one query, streamed scope).

## How records were resolved

- Resolvers used this session: arXiv API (export.arxiv.org), OpenAlex (works, DOI lookups, venue
  filters, cited-by lists), Crossref, doi.org redirects (for Xplore document numbers), publisher
  PDFs (vldb.org, conferences.computer.org, arxiv.org/pdf), WebFetch of arXiv HTML.
- dblp (dblp.org and the uni-trier mirror) and Semantic Scholar returned HTTP 429 or reset for the
  whole session, so no record below rests on them. OpenAlex also rate-limited a few late calls;
  those were retried or replaced.
- Read depth: [F] full text opened and the quoted sentence found in it (for [F] items the quote was
  checked in pdftotext output unless noted "via HTML"); [A] abstract read; [M] metadata only.

## Verdict in one paragraph

Nothing found makes contribution 1 or H2 non-novel as worded, but four records narrow them.
(1) Mageirakos et al. 2026 (ETH, arXiv 2605.15957) already ran an exact flat (ENN) scan on an H100
over PCIe 5.0 with data starting on the host and report it "a tie with cpu on most queries": that is
the closest prior evidence for H2 (closeness 4). It differs in ways that leave H2 a narrower,
controlled test: SQL+VS query batches rather than Q = 1, pageable memory (~24 GB/s), the CPU side of
that figure is the 72-core Grace CPU of a GH200, FAISS flat kernels, FP32 only, no bytes model.
(2) The bytes-scanned model of retrieval itself is published: RAGO (ISCA 2025) models each scan as
max(compute, bytes / B_mem) with microbenchmark-calibrated per-core throughput and bandwidth (CPU,
ScaNN), and TPU-KNN (NeurIPS 2022) states that scoring one query against stored vectors is level-2
BLAS and memory-bandwidth bound, t >= O(lambda W D / beta). (3) A per-interconnect transfer plus
compute cost model across PCIe 3/4/5, NVLink and H100/GH200 exists for relational analytics
(MaxBench, PVLDB 2025), fitted rather than calibrated independently. (4) The LLM decode literature
establishes that weight-only quantized GEMV at batch 1 speeds up by close to the byte ratio (MARLIN,
PPoPP 2025: ~3.9x for 4-bit vs FP16 on A10), while an H100 thin-GEMM measurement shows FP8 giving no
gain over BF16 at M = 8 (Kim et al. 2025), so a byte-ratio speedup on H100 is not automatic. No
record found tests a per-link bytes model, with t0 and per-link bandwidths measured inside the
benchmark binary, against exact embedding scoring on an H100 in FP32 and int8 at one query.

Recommended wording: contribution 1 is "a test of the per-link bytes model, calibrated in-binary,
for one-query exact embedding scoring on H100 in FP32 and int8", not "a new model". H2 is
"consistent with and extending" Wilkinson et al. 2024 and Mageirakos et al. 2026, isolated at Q = 1
with pinned copies, a NUMA-bound 16-thread SIMD CPU and an int8 arm.

## Main table (resolved records)

Closeness: 5 = would make one of our claims not novel; 1 = background only.

### A. Closest to H2 (GPU over PCIe vs CPU for exact / vector search)

**A1. Mageirakos, V., André, J., Kabić, M., Wu, B., Chronis, Y., Alonso, G. "To GPU or Not to GPU:
Vector Search in Relational Engines." arXiv:2605.15957 (preprint, 2026-05-15).** [F]
- What: extends TPC-H with 1,024/1,152-d embeddings (Vec-H), builds an engine (MaxVec) that runs
  SQL+VS on CPU and/or GPU, and measures GPU-resident (gpu), copy-per-query (copy-i, copy-di) and
  hybrid strategies on H100-PCIe 5.0 (AMD EPYC 9124, 16 cores), GH200 (Neoverse V2, 72 cores,
  NVLink-C2C) and DGX Spark. Includes exhaustive search: "The exhaustive operator computes distances
  between every query embedding vector and every data vector ... i.e., it is an exact nearest
  neighbor search (100% recall)."
- Key quotes (pdftotext of v1): "For ENN, the copy-di strategy using nvlink is 4x-19x faster than
  cpu. When pcie is used for ENN, the performance is a tie with cpu on most queries, with Q11, Q13,
  Q18 winning by 1.4x-3.7x." Figure 4 caption: "All bars run on GH200 except pcie, which runs on the
  H100 system. cpu and pgvector execute on the GH200 CPU". "Unless otherwise noted, all host-side
  data ... resides in non-pinned (pageable) memory." "HtoD when issuing a single cudaMemcpy call on a
  flat contiguous array of embeddings (Flat/ENN) reaches ~24 GB/s on non-pinned PCIe 5.0 and ~417
  GB/s on NVLink-C2C." With pinning, "ENN and CAGRA HtoD rise from ~24 GB/s to near peak ~55 GB/s on
  PCIe 5.0." Key insight: "With current data-owning vector indexes, executing vector search on a GPU
  does not pay off, even with fast interconnects, unless the vector index is GPU resident". The
  batch-size micro-benchmark (Fig. 8) covers IVF1024 and CAGRA on GH200 only, not ENN on PCIe.
- OVERLAP: H2, partial-to-substantial. Same question (does a streamed exact scan on an H100 over
  PCIe beat a CPU?), same answer (mostly a tie). Not covered: Q = 1 isolated, pinned copies in the
  ENN comparison, a 16-thread NUMA-bound SIMD CPU (their CPU in that figure is a 72-core Grace), int8,
  any analytic per-link model, three scopes. Also relevant to contribution 4 (none) and the
  "resident" scope (gpu strategy beats cpu 2x-69x). Must be cited.
- Closeness: **4** (H2); 2 (contribution 1).

**A2. Wilkinson, F., Cockrean, A., Lin, W.-C., McIntosh-Smith, S., Deakin, T. "Assessing the GPU
Offload Threshold of GEMM and GEMV Kernels on Modern Heterogeneous HPC Systems." SC24-W, pp.
1481-1495, doi:10.1109/SCW63240.2024.00188.** Already credited; new detail only. [F]
- Quote: "Given a much higher data-to-compute ratio compared to square GEMMs, it is often thought
  that offloading GEMV computations to the GPU is not worthwhile. At one iteration, and all
  iterations for Transfer-Always (mimicking an application with low data re-use), we can see from
  Table IV that this is true for all systems as no offload thresholds are produced."
- New for the paper: the three systems are DAWN (Intel Max 1550), LUMI (MI250X) and Isambard-AI
  (GH200). No x86 + NVIDIA H100 PCIe node was tested, so H2 on an H100 with a PCIe host link and a
  Sapphire Rapids CPU is an extension, and the abstract's "GEMV can benefit from GPU acceleration"
  applies to Transfer-Once with many iterations, i.e. the resident scope, not H2's streamed scope.
- OVERLAP: H2 framing (already "consistent with"). Closeness 3 (known).

**A3. Jiang, W., Zeller, M., Waleffe, R., Hoefler, T., Alonso, G. "Chameleon: A Heterogeneous and
Disaggregated Accelerator System for Retrieval-Augmented Language Models." PVLDB 18(1), 2024,
doi:10.14778/3696435.3696439 (arXiv:2310.09949).** [F via HTML]
- What: FPGA vector search accelerators plus GPUs for LLM inference; compares with CPU-only and
  hybrid CPU-GPU IVF-PQ search.
- Quotes: "the hybrid CPU-GPU solution shows little or even negative improvements compared to the
  CPU-only solution (0.91~1.42x), because the search performance is limited by the slow PQ code scan
  process on CPU." "the inter-processor bandwidth is way lower than the GPU memory bandwidth."
- OVERLAP: H2 (weak; ANN with PQ, not exact, not Q = 1 isolated). Closeness **2**.

**A4. Kuffo, L., Krippner, E., Boncz, P. A. "PDX: A Data Layout for Vector Similarity Search."
Proc. ACM Manag. Data (SIGMOD) 3(3), 2025, pp. 1-26, doi:10.1145/3725333.** [A]
- What: dimension-major block layout for CPU exact and approximate search; "beats SIMD-optimized
  distance kernels on standard horizontal vector storage (avg 40% faster)".
- OVERLAP: H2's CPU denominator (a stronger CPU scan than row-major SIMD exists). None on
  contribution 1. Closeness **2**. Worth one sentence: H2 is conservative if the CPU arm is
  row-major.

**A5. Kuffo, L., Boncz, P. "Bang for the Buck: Vector Search on Cloud CPUs." DaMoN '25,
arXiv:2505.07621.** [A]
- What: vector search across cloud CPU microarchitectures; "in an IVF index on float32 vectors, AMD's
  Zen4 gives almost 3x more queries per second (QPS) compared to Intel's Sapphire Rapids".
- OVERLAP: H2 CPU side (the Sapphire Rapids result is not portable to other CPUs). Closeness **2**.

**A6. Vellaisamy, P., Labonte, T., Chakraborty, S., Turner, M., Sury, S., Shen, J. P.
"Characterizing and Optimizing LLM Inference Workloads on CPU-GPU Coupled Architectures." ISPASS
2025, pp. 49-61, doi:10.1109/ISPASS64960.2025.00015 (Xplore 11096369).** [A]
- What: LLM inference on PCIe A100/H100 vs GH200; low-batch latency is CPU/launch bound; metric
  "Total Kernel Launch and Queuing Time".
- OVERLAP: the t0 term and low-batch launch-bound regime on H100 PCIe (LLM, not retrieval).
  Closeness **2**.

**A7. Dazzi, P., Guglielmo, W., Nardini, F. M., Perego, R., Trani, S. "Exact Nearest-Neighbor
Search on Energy-Efficient FPGA Devices." arXiv:2510.16736 (2025).** [A]
- What: exact kNN on FPGA in a streamed-dataset throughput mode and an in-memory one-query latency
  mode; beats CPU competitors.
- OVERLAP: the streamed vs resident distinction for exact search, on FPGA. Closeness **2**.

**A8. He, F. et al. "Ascend-RaBitQ: Heterogeneous NPU-CPU Acceleration of Billion-Scale Similarity
Search with 1-bit Quantization." arXiv:2605.16007 (2026).** [A]
- What: coarse 1-bit scan on NPU, "host CPU fine re-ranking on full-precision vectors" to avoid
  moving raw vectors across the device link.
- OVERLAP: method (two_stage places the FP32 rescore on the GPU after a host gather; this paper
  argues the opposite placement for the same transfer reason). H2-adjacent. Closeness **2**.

### B. Closest to contribution 1 (bytes / roofline models of scoring; transfer models)

**B1. Jiang, W., Subramanian, S., Graves, C., Alonso, G., Yazdanbakhsh, A., Dadu, V. "RAGO:
Systematic Performance Optimization for Retrieval-Augmented Generation Serving." ISCA 2025,
doi:10.1145/3695053.3731093 (arXiv:2503.14649).** [F]
- What: RAG serving optimizer; retrieval simulated with a calibrated analytic model of ScaNN on CPU
  servers.
- Quotes: "the total bytes to scan per query is approximately: B_retrieval ~ N_dbvec * B_vec *
  P_scan/100". "The execution time of each scan operator is determined by the maximum of compute time
  and memory access time: T_op = max(D/P_comp(Q), D/B_mem)". "we benchmark the maximum achievable
  per-core throughput and memory bandwidth by running open-source ScaNN ... We then calibrate the
  retrieval performance model using internal production datasets". It also uses brute-force kNN for
  small databases: "The retrieval time is minimal (0.01% to 0.4% of the end-to-end latency) even when
  using brute-force search due to small database (1K-100K vectors".
- OVERLAP: contribution 1, partial. The bytes-scanned, bandwidth-bound model of retrieval with
  microbenchmark-calibrated parameters is published. Not covered: GPU, per-link decomposition (PCIe
  H2D, device read, D2H), launch constant, int8 vs FP32 on H100, a refutable test against measured
  sweeps. Closeness **3**.

**B2. Chern, F., Hechtman, B., Davis, A., Guo, R., Majnemer, D., Kumar, S. "TPU-KNN: K Nearest
Neighbor Search at Peak FLOP/s." NeurIPS 2022, doi:10.52202/068431-1127 (arXiv:2206.14286).** [F]
- What: brute-force kNN on TPU guided by a roofline extended with an instruction-throughput bound;
  rooflines for V100, A100, TPU v3/v4 and Skylake.
- Quotes: "Level 2 BLAS represents scoring a query with consecutively stored data points. Level 3
  BLAS expresses batched query-database distance computation". "Remark 1. Distance computations in
  compressed domain searches are memory bandwidth bounded. In our model, the runtime is lower bounded
  by: t >= O(lambda W D / beta)."
- OVERLAP: contribution 1, partial: the claim that one-query scoring and compressed-domain scoring
  are bytes-bound is stated as a roofline bound. No measurement at one query, no host link, no
  launch constant, no H100. Closeness **3**.

**B3. Kabić, M., Wu, B., Dann, J., Alonso, G. "Powerful GPUs or Fast Interconnects: Analyzing
Relational Workloads on Modern GPUs." PVLDB 18(11), 2025, pp. 4350-4363,
doi:10.14778/3749646.3749698.** [F]
- What: MaxBench, relational analytics on RTX3090/A100/H100/GH200 over PCIe 3/4/5 and NVLink, with a
  cost model.
- Quotes: "B(s) = B_max * s/(s + s0)"; "T_q,comm(s) = s / B(s)"; "Observe that the latency is ignored
  in this formula. In our experiments, the latency was in the range 0.8-1.2 us across all tested
  interconnects". Compute cost per query and GPU is a fitted slope and intercept ("the operators cost
  model is defined as an ordered pair of matrices (A, B) ... slope matrix ... intercept matrix").
- OVERLAP: contribution 1 method, partial: a per-interconnect transfer-plus-compute model on H100
  PCIe 5.0 and GH200 exists (note s/B(s) = (s + s0)/B_max, the same latency-plus-bandwidth form). It
  is fitted, for SQL analytics, not vector scoring. Closeness **3** (method), 1 (H2).

**B4. Frantar, E., Castro, R. L., Chen, J., Hoefler, T., Alistarh, D. "MARLIN: Mixed-Precision
Auto-Regressive Parallel Inference on Large Language Models." PPoPP 2025,
doi:10.1145/3710848.3710871 (arXiv:2408.11743).** [F via HTML]
- What: 4-bit weight x FP16 activation GEMM kernels that stay memory-bound up to batch 16-32.
- Quotes (abstract): "batchsizes up to 16-32 can be supported with close to maximum (4x)
  quantization speedup"; body (via HTML): "MARLIN obtains speedups of approximately 3.9x relative to
  FP16 on an inference-optimized NVIDIA A10 GPU". GPUs: A10, A100, RTX 3090, A6000; no H100, no int8.
- OVERLAP: contribution 1's int8 half, partial in principle: "speedup tracks the byte ratio for a
  bandwidth-bound matrix-vector product at batch 1" is established for LLM weights. Not covered:
  H100, int8 vs FP32, embedding scan with a host link and top-K. Closeness **3** (principle).

**B5. Kim, J., Lee, J., Park, G., Kim, B., Kwon, S. J., Lee, D., Lee, Y. "An Inquiry into Datacenter
TCO for LLM Inference with FP8." arXiv:2502.01070 v4 (2025).** [F]
- What: thin GEMM (decode-like, M << K, N) throughput on Gaudi 2/3 and H100/H200.
- Quote: "FP8 and BF16 throughputs for the NVIDIA GPUs are nearly identical, failing to reflect the
  expected performance gains from lower precision. In contrast, Gaudi HPUs exhibit an FP8 throughput
  approximately double that of BF16".
- OVERLAP: contribution 1 (cautionary): halving bytes on H100 did not halve time for small thin
  GEMMs (K = N = 2048 operands are small; a t0-dominated regime). Supports measuring rather than
  assuming the int8 gain, and the t0 term. Closeness **2**.

**B6. Boyer, M., Meng, J., Kumaran, K. "Improving GPU Performance Prediction with Data Transfer
Modeling." IPDPSW (AsHES) 2013, pp. 1097-1106, doi:10.1109/IPDPSW.2013.236 (Xplore 6650995).** [A]
- What: extends a GPU performance model with a data-usage analyzer and "a performance model of the
  PCIe bus"; "the inclusion of data transfer time reduces the error in the predicted GPU speedup from
  255% to 9%."
- OVERLAP: contribution 1 method lineage (transfer term in GPU speedup prediction). Closeness **2**.
  Author PDF at cs.virginia.edu returned 403.

**B7. van Werkhoven, B., Maassen, J., Seinstra, F. J., Bal, H. E. "Performance Models for CPU-GPU
Data Transfers." CCGrid 2014, pp. 11-20, doi:10.1109/CCGrid.2014.16 (Xplore 6846436).** [A]
- What: "an analytical performance model that includes PCIe transfers and overlapping computation
  and communication".
- OVERLAP: contribution 1 method lineage (streamed scope with overlap). Closeness **2**.

**B8. Gómez-Luna, J., González-Linares, J. M., Benavides, J. I., Guil, N. "Performance models for
asynchronous data transfers on consumer Graphics Processing Units." JPDC 72(9), 2012, pp.
1117-1126, doi:10.1016/j.jpdc.2011.07.011.** [M]
- OVERLAP: transfer-model lineage. Closeness **1-2**.

**B9. Fujii, Y., Azumi, T., Nishio, N., Kato, S., Edahiro, M. "Data Transfer Matters for GPU
Computing." ICPADS 2013, pp. 275-282, doi:10.1109/ICPADS.2013.47 (Xplore 6808184).** [A]
- What: characterizes DMA vs I/O read-write transfer methods and their latency.
- OVERLAP: background for the copy terms. Closeness **1**.

**B10. Jarmusch, A., Chandrasekaran, S. "Microbenchmark-Driven Analytical Performance Modeling
Across Modern GPU Architectures." arXiv:2605.04178 (2026).** [A]
- What: microbenchmark-calibrated analytic models for B200 and MI300A; "Validation yields 1.31% MAE
  on B200 (21 kernels) ... while naive roofline baselines exceed 95% error on the same kernels."
- OVERLAP: contribution 1 method (calibrate from microbenchmarks, then predict). Not retrieval, not
  H100 measured. Closeness **2**.

**B11. Sharma, A. "TileMaxSim: IO-Aware GPU MaxSim Scoring with Dimension Tiling and Fused Product
Quantization." arXiv:2606.26439 (2026).** [A]
- What: roofline analysis of ColBERT MaxSim on H100; "reaches 80.2% of peak HBM bandwidth"; fused PQ
  "cutting HBM I/O by up to ~31x"; reports 469x over a CPU engine on the same node.
- OVERLAP: contribution 1, weak: bytes-bound framing of retrieval scoring on H100, but multi-vector,
  batched, GPU-resident, no host link. Closeness **2**.

**B12. Pony, R. et al. "FLASH-MAXSIM: IO-Aware Fused Kernels for Late-Interaction Retrieval."
arXiv:2605.29517 v3 (2026).** [A] IO-aware exact MaxSim; "A separate INT8 path trades exactness for
halved index storage". Closeness **1**.

**B13. Sharma, A. "GPUSparse: GPU-Accelerated Learned Sparse Retrieval with Parallel Inverted
Indices." arXiv:2606.26441 (2026).** [A] Exact sparse scoring on H100, "reaches 62.6% of H100 peak
HBM bandwidth". Closeness **1**.

### C. Older GPU kNN (asked for by name)

**C1. Kato, K., Hosino, T. "Solving k-Nearest Neighbor Problem on Multiple Graphics Processors."
CCGrid 2010, pp. 769-773, doi:10.1109/CCGRID.2010.47 (Xplore 5493389; arXiv:0906.0231).** [F]
(arXiv v3) All-pairs kNN as an N-body problem plus a GPU partial sort on two GTX280s; "a full
bandwidth is achieved"; baseline is "a single core implementation on a latest CPU". No performance
model, no transfer accounting. OVERLAP: contribution 4 weakly (multi-GPU); none on 1/H2. Closeness
**1**.

**C2. Barrientos, R. J., Millaguir, F., Sánchez, J. L., Arias, E. "GPU-based exhaustive algorithms
processing kNN queries." J. Supercomputing 73(10), 2017, pp. 4611-4634,
doi:10.1007/s11227-017-2110-y.** [M] Closeness **1**.

**C3. Barrientos, R. J., Riquelme, J. A., Hernández-García, R., Navarro, C. A., Soto-Silva, W. E.
"Fast kNN query processing over a multi-node GPU environment." J. Supercomputing 78(2), 2022, pp.
3045-3071, doi:10.1007/s11227-021-03975-2.** [M] Multi-node GPU kNN; relevant to contribution 4 and
the final's MPI arm, not to 1/H2. Closeness **1**.

**C4. Gowanlock, M. "Hybrid KNN-join: Parallel nearest neighbor searches exploiting CPU and GPU
architectural features." JPDC 2021, doi:10.1016/j.jpdc.2020.11.004.** [M] CPU-GPU work split for
kNN self-joins (many queries). Closeness **1**.

### D. RAG / vector-search characterization (2023-2026)

**D1. Shen, M., Umar, M., Maeng, K., Suh, G. E., Gupta, U. "Towards Understanding Systems Trade-offs
in Retrieval-Augmented Generation Model Inference." arXiv:2412.11854 (2024).** [F via HTML]
Retrieval on CPU only ("we use 32 cores of an Intel Xeon Silver 4316"), HNSW-SQ, IVF-PQ, IVF-SQ;
"retrieval search is typically run on general-purpose CPUs as opposed to memory-limited AI
co-processors like GPUs." No analytic model, no PCIe discussion. Closeness **1**.

**D2. Shen, M. et al. "Hermes: Algorithm-System Co-design for Efficient Retrieval-Augmented
Generation At-Scale." ISCA 2025, pp. 958-973, doi:10.1145/3695053.3731076.** [A] Distributed,
hierarchical retrieval across nodes. Closeness **1**.

**D3. Cheng, R. et al. "Characterizing the Dilemma of Performance and Index Size in Billion-Scale
Vector Search and Breaking It with Second-Tier Memory." arXiv:2405.03267 (2024).** [A] SSD vs
RDMA/CXL second-tier memory for ANN indexes. Closeness **1**.

**D4. Wang, Y. et al. "NDSEARCH: Accelerating Graph-Traversal-Based Approximate Nearest Neighbor
Search through Near Data Processing." ISCA 2024, doi:10.1109/ISCA59077.2024.00035.** [A] Closeness
**1**.

**D5. Jang, J., Choi, H., Bae, H., Lee, S., Kwon, M., Jung, M. "CXL-ANNS: Software-Hardware
Collaborative Memory Disaggregation and Computation for Billion-Scale Approximate Nearest Neighbor
Search." USENIX ATC 2023, pp. 585-600.** [A] (usenix.org page). Journal version: ACM TOS 2024,
doi:10.1145/3639471 [M]. Closeness **1**.

**D6. Ren, Z., Doekemeijer, K., Apparao, P., Trivedi, A. "Storage-Based Approximate Nearest
Neighbor Search: What are the Performance, Cost, and I/O Characteristics?" IISWC 2025, pp. 407-422,
doi:10.1109/IISWC66894.2025.00041 (Xplore 11242094).** [A] The only ANN characterization in IISWC
2023-2025 by OpenAlex venue filter. Closeness **1**.

**D7. Liang, N., Wenz, F., Giceva, J., Wu Wills, L. "Athena: A Plug-and-Play Advisor for
Retrieval-Augmented Generation using VectorDB." IISWC 2025, pp. 28-41,
doi:10.1109/IISWC66894.2025.00013 (Xplore 11241995).** [A] End-to-end RAG benchmarking across
embedding models, vector DBs, index/search algorithms. Closeness **1** (full text could raise it if
it times a flat index on CPU vs GPU; see IEEE list).

**D8. Ockerman, S. et al. "Exploring Distributed Vector Databases Performance on HPC Platforms: A
Study with Qdrant." SC'25 Workshops, pp. 575-581, doi:10.1145/3731599.3767404.** [A] and
**Ockerman, S. et al. "When More Cores Hurts: The Vector Database Scaling Paradox in HPC."
arXiv:2606.08950 (2026).** [A] Vector databases on Polaris and other supercomputers; CPU, ANN.
Context for contribution 4 and the HPC-venue framing. Closeness **1**.

**D9. Chen, Y. et al. "ALGAS: A Low-Latency GPU-Based Approximate Nearest Neighbor Search System."
IPDPS 2025, pp. 199-209, doi:10.1109/IPDPS64566.2025.00026 (Xplore 11078499).** [A] Small-batch
GPU graph ANN. Closeness **1**.

**D10. Peng, Z., Zhang, M., Li, K., Jin, R., Ren, B. "Speed-ANN." arXiv:2201.13007 (2022).** [A]
Intra-query CPU parallelism: "offers faster search latency than highly-optimized GPU
implementation". ANN, not exact. Closeness **1**.

### E. Interconnect / Hopper characterization (background for calibration)

- **Fusco, L., Khalilov, M., Chrapek, M., Chukkapalli, G., Schulthess, T., Hoefler, T.
  "Understanding Data Movement in Tightly Coupled Heterogeneous Systems: A Case Study with the Grace
  Hopper Superchip." arXiv:2408.11556 (2024).** [A] Closeness 1.
- **Schieffer, G., Wahlgren, J., Ren, J., Faj, J., Peng, I. "Harnessing Integrated CPU-GPU System
  Memory for HPC: a first look into Grace Hopper." ICPP 2024, doi:10.1145/3673038.3673110.** [A]
  Closeness 1.
- **Luo, W., Fan, R., Li, Z., Du, D., Wang, Q., Chu, X. "Benchmarking and Dissecting the Nvidia
  Hopper GPU Architecture." IPDPS 2024, doi:10.1109/IPDPS57955.2024.00064 (Xplore 10579250).** [M]
  Hopper memory microbenchmarks; a citable cross-check for the in-binary B_read. Closeness 1.

### F. Cross-scope flags for the lead (outside contribution 1 / H2)

- **Sun, B., Chen, L., Chowdhury, A. A., Ma, X., Yang, C.-H., Xia, M., Zawad, S., Di, S. et al.
  "LAM: Efficient Lossy Agent Memory Framework With A Retrieval-Score Error Bound."
  arXiv:2609.32256 (2026-09-26).** [A] From the SZ group (Sheng Di). "a deterministic deduplication
  rule with a substitution bound on retrieval scores - a bound on score perturbation, not a
  certificate of unchanged ranking". It bounds score error from deduplication, not from
  quantization, and states it does not certify ranking. Relevant to contribution 2's framing
  ("error-bounded lossy reduction with a retrieval-score bound") and the "to our knowledge" scope.
  Closeness to contribution 2: **2**. The agent covering contributions 2/3 should check it.
- Ascend-RaBitQ (A8) bears on the two_stage placement decision.

## IEEE full text needed (author has access)

1. **Xplore 6650995**, Boyer et al., IPDPSW 2013. Check: the exact form of the PCIe model (latency
   + bytes/bandwidth? pinned vs pageable?), whether its parameters are measured by microbenchmark on
   the target machine (precedent for "calibrated, not fitted"), and whether any example is a
   scan-like kernel. Would change wording of "calibrated in-binary" only.
2. **Xplore 6846436**, van Werkhoven et al., CCGrid 2014. Check: whether the model has a fixed
   per-transfer latency term plus bandwidth, how parameters are obtained, and whether it predicts
   "GPU never wins with transfers" cases (H2 precedent).
3. **Xplore 11241995**, Liang et al. (Athena), IISWC 2025. Check: whether a flat/exact index is
   timed on CPU vs GPU at one query, and whether any bytes model is used. If yes, it moves to
   closeness 3 for H2.
4. **Xplore 11096369**, Vellaisamy et al., ISPASS 2025. Check: measured kernel launch and queueing
   constants on H100 PCIe, usable as an external cross-check of t0.
5. **Xplore 11242094**, Ren et al., IISWC 2025. Low priority: confirm no flat-index CPU-GPU timing.

(Wilkinson et al. SC24-W was read in full from conferences.computer.org; Kato & Hosino from arXiv.)

## UNVERIFIED leads and grey literature (not in the main table)

- **Banerjee, A. "GPU-Resident Top-K for Agentic RAG..." Towards Data Science, 2026-06-19** (blog;
  read via WebFetch, not peer-reviewed). One query per iteration, custom CUDA top-K on a GTX 1080
  vs a CPU brute-force baseline on an i7-8700K, N in {10k ... 1M}, D in {384, 768, 1024}; "GPU-
  resident path runs the retrieval hop up to 8.57x faster than a CPU brute-force baseline". Same
  shape as our resident scope on old hardware with a weak CPU. Not citable as evidence; a reviewer
  may know it. Closeness 2.
- WebSearch summaries quoted "single-query 1M dataset with 1536 dimensions, CPU latency ~2-3 ms
  while GPU (including transfer) ~5 ms" from geosurge.ai / hyper.ai pages: unsourced aggregator text,
  not resolved to any paper. Do not cite.
- NVIDIA/RedHat "Machete" mixed-input GEMM on H100 (blog, 2024) and PyTorch GemLite blog: vendor
  blogs reporting weight-only speedups on Hopper; not peer-reviewed, not resolved as papers.
- Shen et al. 2412.11854 may have a later venue; only Hermes (ISCA 2025) was found as the published
  follow-on.
- RAGO's Fig./Sec. text was read in arXiv v2; the ISCA camera-ready was not compared.

## Searches that found nothing close (absence evidence)

Run 2026-10-06 against OpenAlex (full-text search, year-filtered), arXiv API, WebSearch:
1. "launch overhead bandwidth model embedding similarity scoring GPU calibrated" (OpenAlex
   2018-2026): no retrieval paper with an in-binary or calibrated t0 + bytes/B model.
2. "int8 fp32 exact similarity search GPU memory bandwidth speedup" (OpenAlex 2018-2026): only
   TileMaxSim and unrelated ML compression papers.
3. "dot product kernel H100 memory bound single vector many candidates top-k" (OpenAlex 2022-2026):
   nothing on embedding scoring.
4. "site:arxiv.org exact cosine similarity scoring GPU H100 int8 fp32 bytes model launch overhead
   PCIe one query embeddings top-k" (WebSearch): only MaxSim kernels, HAKARI-Bench (quality
   benchmark), an old binary-code GPU top-K paper (arXiv 2008.02002, not resolved further).
5. "GPU vs multi-core CPU single query exact nearest neighbor AVX-512 OpenMP embeddings latency
   comparison H100 Sapphire Rapids" (WebSearch): no H100 vs Sapphire Rapids exact-scan study.
6. "performance model flat index exact search GPU memory bandwidth bytes per query latency
   prediction H100 embeddings" (WebSearch): InSituANN (known), Das et al. (known), Fantasy
   (arXiv 2512.02278, multi-node ANN, no model), GPUSparse.
7. "H100 weight-only quantization GEMV batch size 1 speedup memory bandwidth INT8 W8A16" and two
   variants (WebSearch, OpenAlex): no peer-reviewed paper measuring int8 (or FP8) weight-only GEMV vs
   a 16/32-bit baseline on H100 and comparing to the byte ratio; MARLIN (A10/A100, int4) and Kim et
   al. (H100 thin GEMM, no FP8 gain) are the nearest.
8. "cuVS paper brute-force GPU vector search benchmark latency batch size" (WebSearch): cuVS has
   docs and bench tooling, no paper found.
9. IISWC 2023-2026 by venue filter with "vector", "retrieval", "nearest neighbor", "embedding": only
   Ren et al. and Athena are vector/RAG papers.
10. IEEE CAL 2022-2026 ("vector search", "nearest neighbor", "retrieval augmented"): Cosmos (CXL ANN),
    CABANA (AMX query batching), PLUG (PIM graph ANN); none on exact GPU scoring or cost models.
11. ISPASS 2022-2026 (OpenAlex venue filter): no vector-search paper indexed; only Vellaisamy et al.
    (LLM). OpenAlex coverage of ISPASS may be incomplete.
12. TPDS 2020-2026 ("vector search GPU", "nearest neighbor GPU", "similarity search GPU"): nothing
    relevant.
13. IPDPS 2022-2026 ("nearest neighbor search", "vector search"): ALGAS, a 2026 GPU graph-ANN paper,
    SelB-k-NN on AI processors; no exact-scan cost model.
14. HPEC 2020-2026 ("nearest neighbor", "vector search embedding"): nothing relevant.
15. SC workshops: Ockerman et al. (Qdrant on Polaris) only; no PMBS vector-search paper found by
    WebSearch.
16. Works citing Wilkinson et al. 2024 (OpenAlex cited-by): one 2026 LNCS simulation paper; no
    follow-up offload-threshold study of vector search.
17. Works citing Boyer et al. 2013 (60, OpenAlex cited-by, scanned by title): none on similarity
    search or embeddings.
18. "GPU offload threshold CPU crossover problem size data transfer" (OpenAlex 2024-2026) and "PCIe
    NVLink-C2C transfer bandwidth latency H100 GH200 microbenchmark": GH200 characterizations and an
    LLM ISPASS paper only.
19. "vector database workload characterization" and "characterization vector search CPU GPU"
    (OpenAlex 2023-2026): FusionANNS, ParaGraph, SVFusion, Ockerman 2026; all ANN systems, none
    with a calibrated per-link model of exact scoring.

## Suggested positioning lines for the paper

- Cite Mageirakos et al. 2026 next to Wilkinson et al. 2024 for H2: "Mageirakos et al. found an
  exact flat scan streamed to an H100 over PCIe 5.0 ties a 72-core CPU on most SQL+VS queries; we
  isolate one query with pinned copies, a NUMA-bound 16-thread SIMD CPU and an int8 arm."
- Cite RAGO and TPU-KNN for "scoring is bandwidth-bound" and say what is added: the per-link
  decomposition with a launch constant, measured inside the binary rather than fitted, and its test
  on an H100 in two formats. Cite MaxBench for per-interconnect cost models in analytics.
- Cite MARLIN for byte-ratio speedups of quantized GEMV and Kim et al. 2025 for the H100 thin-GEMM
  counterexample, which motivates measuring the int8 gain instead of assuming bytes ratio = speedup.
