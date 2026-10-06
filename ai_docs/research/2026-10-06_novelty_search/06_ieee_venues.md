# Agent 6: IEEE venues, IEEE exemplars, pre-registration, IEEE AI policy

Date of search: 2026-10-06. Scope: which IEEE venues fit the draft "Exact Embedding Search on GPUs:
Bytes Moved, Error-Bounded Codes and the Rescoring Window", what they expect of a measurement
paper, which 2023-2026 IEEE papers a reviewer would compare it against, pre-registration
precedents, and IEEE's generative-AI disclosure rule.

## 0. Method and source limits

- Venue facts come from each venue's own CFP page, fetched in this session (quoted below).
- Paper records were resolved through Crossref (`api.crossref.org`), Semantic Scholar by DOI
  (abstracts), arXiv (abstracts and full PDFs) and DOI redirects (to get Xplore document numbers).
- Blocked or exhausted in this session, so not used beyond what is stated:
  - IEEE Xplore pages return HTTP 418 / bot challenge: no Xplore full text or Xplore abstract pages.
  - DBLP search API sits behind a bot wall ("Making sure you're not a bot").
  - OpenAlex daily quota was exhausted after about 10 queries (`x-ratelimit-remaining: 5`), so
    OpenAlex was used only for the first venue scans (IISWC, ISPASS, HPEC, CLUSTER, IPDPS, HiPC,
    SC24-W, CAL with a title/abstract filter, 2023-2026).
  - Semantic Scholar keyword search returned HTTP 429 throughout; only its by-DOI endpoint worked.
- Read depth: [F] full text opened and the statement found; [A] abstract read; [M] metadata only.

## 1. Venue fit

### 1.1 Summary table

| Venue | Edition checked | Deadline (next) | Length | Review | Measurement / negative-result stance (from the CFP) | Fit |
|---|---|---|---|---|---|---|
| IEEE HPEC | 30th, 14-18 Sep 2026 (virtual) | 2026 closed (14 Jul 2026, extended). 2027 CFP not posted | Full paper 6 pp. excl. refs and acknowledgments (+$200/page); extended abstract 2 pp. | "non-anonymous single-blind" | Topics include "Case Studies and Benchmarking of Applications", "General Purpose GPU Computing", "Performance Engineering for AI". Student-paper award. Xplore "subject to meeting IEEE Xplore's scope and quality requirements" | High for C1, C4, H2; next chance mid-2027 |
| IEEE IPDPS | 41st, 1-5 Jun 2027 | Abstract 1 Oct 2026 (passed), paper 8 Oct 2026 (firm) | 10 pp. + unlimited refs | double-anonymous, two rounds | Track "Measurements, Modeling, and Experiments": "experiments and performance-oriented studies in the practice of parallel and distributed computing". Accepted papers need "a computational result reproducibility appendix" | Good track, but deadline in 2 days and GPU jobs not run |
| IPDPS 2027 workshops | not posted | page says proposals were solicited "before September 2026"; list not yet published | varies | varies | n/a | Unknown; check Jan 2027 |
| IEEE CLUSTER | 28th, 22-25 Sep 2026 | 2026 closed (7 May 2026). 2027 CFP not posted | 10 pp. excl. refs | dual-anonymous | "papers reporting experiences are also welcome, but they must clearly describe the lessons learned and the resulting impact, along with the utility of the approach in comparison to previous work". Area 1 lists "Cluster benchmarks", "Application-level performance and energy modeling and measurement" | Good for the final (MPI) version, 2027 |
| HiPC (IEEE) | 33rd, 16-19 Dec 2026, Bengaluru | Main closed (8 Jul 2026). Poster track due 8 Oct 2026 (2 pp., IEEE Xplore workshop proceedings). Student Research Symposium closed 30 Sep 2026 | main: not stated on page read; poster 2 pp. | main double-blind | Themes: HPC, AI systems, hardware/accelerators, edge, quantum. Seven workshops (EduHiPC, AI-SPC, ACMS, RISCV-HPC, ROCS, Federated HPC, HARVEST-India), none on data reduction or retrieval | Low |
| IEEE ISPASS | 2026 held 26-28 Apr 2026 | 2026 deadline was 12 Dec 2025; 2027 CFP not posted (expect about Dec 2026) | not stated on SIGARCH CFP page | not stated | "ISPASS welcomes tool and benchmark paper submissions" (open-source expected); topics include accelerators/GPUs, HPC, performance methodology | Medium; top-tier bar |
| IEEE IISWC | 27-29 Sep 2026, Boulder | Main closed (21 May 2026); short-paper/poster track closed (3 Aug 2026, 4 pp. in proceedings). 2027 not posted | 10 pp. excl. refs; tool/benchmark papers 6-10 pp. | double-blind | Characterization of emerging workloads; "benchmark methodologies and suites"; optional artifact evaluation | High topical fit (IISWC 2025 ran two vector-DB characterization papers); next chance ~May 2027 |
| SC26 workshops (PMBS26) | 15 Nov 2026, Chicago | Full papers closed (9 Aug 2026); short papers closed (26 Aug 2026) | full 8 pp., short 4 pp. (refs and AD/AE appendices excluded) | double anonymous | SC Reproducibility Initiative AD/AE appendix asked for; "Benchmarking and performance analysis of novel hardware" | High for C1/H2; next chance SC27 (Aug 2027) |
| DRBSD (SZ community) | Last edition DRBSD-11, 17 Nov 2025 at SC25 | **Not in SC26's list of 50 workshops**; drbsd.github.io still shows DRBSD-11 as most recent | DRBSD-11: full 10 pp. incl. refs, short 6 pp. | ≥3 reviewers | Topics: "accuracy-guaranteed" reduction, "metrics to measure reduction quality" | Ideal topically, but no 2026 edition found |
| IEEE BigData 2026 main | 14-17 Dec 2026, Phoenix | Closed (21 Aug 2026) | 10 pp. incl. refs, no appendix | single-blind | "Big Data Benchmarks", "High Performance/Parallel Computing Platforms for Big Data" | n/a this year |
| **IWBDR-6 @ IEEE BigData 2026** | 6th Int'l Workshop on Big Data Reduction | **30 Oct 2026 (AoE)**; notification 13 Nov; camera-ready 20 Nov | short 6 pp. / full 10 pp., incl. refs, IEEE 2-column | single-blind, ≥3 reviews | Topics: "Lossy and lossless compression methods", "Accuracy-guarantee data reduction methods", "mathematical methods with provable error bounds"; AI/ML data explicitly in scope. Chairs Jiannan Tian (Oakland U.), Daoce Wang (U. Nebraska Omaha). Virtual presentation allowed. Published in IEEE BigData 2026 proceedings | **Highest fit for C2, C3; deadline reachable** |
| BPOD @ BigData 2026 | 9th Workshop on Benchmarking, Performance Tuning and Optimization for Big Data and Big Models | 16 Oct 2026 (extended) | full 10 / short 6 pp. | not stated | benchmarking studies, performance models, RAG listed | Medium |
| Data and Model Efficiency for Scalable AI @ BigData 2026 | 1st edition | 29 Oct 2026 | full 10 / short 5 pp. incl. refs | single-blind | quantization, "retrieval-efficient RAG systems" | Medium |
| AdHD @ BigData 2026 | 11th Workshop on Advances in High Dimensional Big Data | not shown on page read | not shown | not shown | "Retrieval-Augmented Generation (RAG) and vector search at scale" | Medium; check deadline |
| IEEE DCC 2027 | 37th, Snowbird, 23-26 Mar 2027 | **9 Oct 2026** (extended from 2 Oct) | 10 pp. TOTAL incl. refs; posters get a 1-page summary in proceedings | single-blind | Topics include "information retrieval employing compression techniques", quantization theory, "scientific data" | Good for C3 alone; deadline in 3 days |
| CCGrid 2027 (IEEE/ACM) | 24-27 May 2027, Dallas-Fort Worth | abstract 24 Nov 2026, paper **1 Dec 2026** | 10 pp. incl. refs (+2 purchasable) | double-blind | Track 5 "Performance Modeling, Analysis, and Optimization" (benchmarking, performance studies); Track 3 "Systems for AI/ML". Follows IEEE AI-text guidance | Good; reachable |
| IEEE ICDE 2027 research, EAB category | 17-21 May 2027, Copenhagen | Round 2: **11 Nov 2026** | 12 pp. excl. refs and the AI acknowledgement; no appendix | single-blind | "Experimental, Analysis, and Benchmark (EAB)" papers: "providing fundamentally new insights into the strengths and weaknesses of existing methods, or new ways to evaluate existing methods"; EAB "MUST provide all artifacts". "Vector data" and "Benchmarking, performance modeling" are listed topics | Exact category; A*/top-tier bar (stretch) |
| ICDE 2027 workshops | n/a | proposals due 15 Oct 2026; CFPs later | n/a | n/a | n/a | Check Dec 2026 |
| IEEE CAL | rolling | rolling | 4 pp. incl. figures, tables, refs | journal | Topics explicitly include "independent validation of previously published results" and "analysis of unsuccessful techniques", "workload characterization", "performance evaluation" | Option for H2 as a short letter |
| IEEE Access | rolling | rolling | no limit (<20 pp. recommended) | "binary decision process" (accept/reject) | Accepts "non-trivial theoretical or experimental negative or null result that does not support a hypothesis"; APC $2,160; 4-6 weeks to publication | Safe fallback; APC cost |
| IEEE TPDS | rolling | rolling | not found on CFP page | not stated | Scope includes "performance measurements of multiple-processor systems", "performance modeling and evaluation"; DataPort encouraged | Journal extension later |
| IEEE TBDATA | rolling | rolling | regular 12 pp. (up to 18 with overlength charges), short 8, comments 2 | not stated on CFP page | Areas include "big data performance analyses", "big data infrastructure". SZ3 (Liang et al. 2023) and FAISS-GPU (Johnson et al. 2021) appeared here | Journal extension later |

Sources: ieee-hpec.org/call-for-papers; ipdps.org/ipdps2027/2027-call-for-papers.html and
2027-workshops.html; clustercomp.org/2026/papers/; hipc.org/papers, /workshops, /call-for-posters,
/student-research-symposium; sigarch.org/call-contributions/ispass-2026; iiswc.org/iiswc2026/cfp.html
and cfposter.html; pmbs-workshop.github.io and /submit.html; drbsd.github.io;
sc26.supercomputing.org/2026/04/a-gold-standard-sc26-welcomes-50-workshops-to-chicago/;
bigdataieee.org/BigData2026/calls/papers and /program/workshops; mercury-hpg.github.io/IWBDR-6;
bdal.umbc.edu/bpod/bpod-2026; efficientaiworkshop.github.io; sites.google.com/view/adhdbigdata2026;
datacompressionconference.org/information-for-authors and /call-for-papers; easychair.org/cfp/ccgrid27;
icde2027.github.io/cf-research-papers.html and important-dates.html;
computer.org/digital-library/journals/ca/cfp-ieee-computer-architecture-letters;
ieeeaccess.ieee.org/about, /authors/submission-guidelines, /about/article-processing-charges;
computer.org/digital-library/journals/td/cfp-parallel-distributed-systems;
computer.org/digital-library/journals/bd/cfp-ieee-transactions-on-big-data.

### 1.2 Notes per venue

- **DRBSD gap.** The SC26 announcement lists every workshop with proceedings; none is on data
  reduction or compression (grep of the page for "reduc", "compress", "DRBSD" found nothing). The
  SZ community's 2026 IEEE outlet appears to be **IWBDR-6 at IEEE BigData 2026**, chaired by a
  cuSZ author. SZ-family work also appeared at DCC (poster) and CCGrid in 2026 (EmbdC, below).
- **SC workshop proceedings publisher alternates**: SC24-W was IEEE (DOI prefix 10.1109/scw63240.2024),
  SC23-W and SC25-W were ACM (10.1145/3624062, 10.1145/3731599). Whether SC26-W/SC27-W are IEEE was
  not verified.
- **Vector-database / RAG systems workshops 2026-2027.** None found at an IEEE venue with a
  systems/HPC slant. Found: "The 1st Workshop on Vector Databases" at ICML 2025 (non-IEEE, no 2026
  edition announced); AdHD @ IEEE BigData 2026 lists "RAG and vector search at scale"; SC26 has "AI on
  HPC: Performance Engineering, Challenges and Opportunities" (closed). IPDPS 2027 and ICDE 2027
  workshop lists are not yet published.

### 1.3 What these venues say they expect of a measurement contribution

- CLUSTER 2026: experience papers "must clearly describe the lessons learned and the resulting impact,
  along with the utility of the approach in comparison to previous work."
- IPDPS 2027: track for "experiments and performance-oriented studies"; reviewers judge "originality,
  correctness, technical strength, significance, demonstrated or potential impact"; accepted papers
  must carry a reproducibility appendix.
- ICDE 2027 EAB: contribution "lies in providing fundamentally new insights into the strengths and
  weaknesses of existing methods, or new ways to evaluate existing methods"; all artifacts mandatory.
- ISPASS: tool and benchmark papers welcome, open-sourced before the conference.
- IISWC 2026: optional artifact evaluation "to promote the reproducibility of experimental results".
- PMBS26 / SC26: AD/AE appendix "describing the details of their software environments and
  computational experiments to the extent that an independent person could replicate their results".
- IEEE CAL: welcomes "independent validation of previously published results" and "analysis of
  unsuccessful techniques".
- IEEE Access: "non-trivial theoretical or experimental negative or null result that does not support
  a hypothesis. Provided that the research question posed is meaningful and the study is rigorously
  conducted, this type of article has value".

Reading for the draft: an H2 result framed as a confirmed negative ("the GPU never wins streamed at
Q = 1") is explicitly welcome at CAL and Access, and fits IPDPS/PMBS/HPEC benchmarking tracks if the
paper states lessons and compares with prior offload studies. Every HPC venue above expects an
artifact or reproducibility appendix; the repository already has what that needs.

## 2. IEEE exemplars, 2023-2026

Contributions: C1 per-link bytes model + H2; C2 certified vs empirical rescoring window; C3 what
prediction / entropy coding / SZ3 / SZx add on embeddings; C4 four-GPU shard scan. Already-credited
works are not repeated, except where a new detail was found.

### E1. Zheng, Zeng, Liu, Chi, Yang, Tong. "Distance Comparison Operations are not Silver Bullets in Vector Similarity Search: A Benchmark Study on their Merits and Limits." IEEE ICDE 2026. DOI 10.1109/ICDE65706.2026.00156; arXiv:2604.02801. Xplore 11629324. [F] (arXiv)
- What: benchmark (EAB-type) of 8 distance-comparison-operation methods (FDScanning, PDScanning,
  PDScanning+, ADSampling, DADE, DDCres/pca/opq) on 10 datasets including an "OpenAI" 1,536-d text set
  (2,321,096 vectors), on CPUs with/without SIMD and an RTX 3090 GPU inside IVF and HNSW indexes.
- Quotes: "their unstable performance, which can be slower than a full-dimensional scan, leads us to
  conclude that recent algorithmic advancements in DCO are not yet ready for production deployment."
  "Compared to CPU without SIMD, DCO methods can improve their QPS by up to 3.0–4.3× on GPU ... this
  advantage drops to roughly 1.1–2.2×, when compared to CPU with SIMD enabled." "Simple scanning based
  algorithms are exact, while the others trade slight accuracy for efficiency."
- OVERLAP: partial with framing of C1/H2 (GPU vs SIMD CPU, a SIMD baseline shrinks the GPU gain) and
  with C2's theme (bound-based pruning vs the exact full scan). No certified window, no per-link bytes
  model, batched queries not Q = 1, no PCIe/streamed scope, consumer GPU. **Closeness 3.** This is the
  IEEE paper a data-engineering reviewer would compare against; cite it.

### E2. Agarwal, Di, Huang, Huang, Gopalakrishnan, Underwood, Zhao, Liang, Li, Cappello. "SZOps: Scalar Operations for Error-bounded Lossy Compressor for Scientific Data." SC24-W (IEEE), pp. 260-269, 2024. DOI 10.1109/SCW63240.2024.00042. Xplore 10820650. [A]; companion preprint HoSZp, arXiv:2408.11971 [F]
- What: an SZ-family compressor that "supports ... efficient computations (including negation, scalar
  addition, scalar multiplication, mean, variance, etc.) on the compressed data without the complete
  decompression step, which is the first attempt to the best of our knowledge." HoSZp (same authors,
  arXiv) uses quantization with bin 2ε, a Lorenzo predictor and "Blockwise Fixed-length byte Encoding",
  and adds a Hadamard product and "Bivariate Homomorphic Reductions" (covariance of two compressed
  arrays), i.e. a sum of products computed on codes.
- OVERLAP: partial with the method claim that fixed-rate SZ codes are "scored in place"
  (compressed-domain arithmetic on SZ quantization codes is published). Not on embeddings, no top-K,
  no bound on a ranking, no certified window, CPU. **Closeness 3** for the method framing; the draft
  must cite SZOps and must not imply compressed-domain computation on SZ codes is new.

### E3. Jiang, Yang, Liu, He, Di, Jin. "EmbdC: Error-Bounded Lossy Video Embedding Compression for On-Device LLM Inference." IEEE/ACM CCGrid 2026, pp. 126-135. DOI 10.1109/CCGrid68966.2026.00022 (Xplore 11619056); poster version DCC 2026, p. 441, DOI 10.1109/DCC66757.2026.00068 (Xplore 11510456). [A]
- What: error-bounded lossy compression of video-LLM intermediate embeddings sent edge→cloud; "an
  average compression ratio of 21.91× and reduces the time to first token (TTFT) by 3.68×". DCC
  abstract: "no compression solution exists to address the high dimensionality and unique layout of
  these embeddings."
- OVERLAP: partial with C3 (SZ-community error-bounded compression applied to embeddings). Different
  data (video-token embeddings, not unit-norm text embeddings), different use (transmission, not
  retrieval scoring), no ranking bound. **Closeness 3 for C3** until the full text shows which
  pipeline stages (prediction, entropy coding) they use and whether they measure what each adds.

### E4. Naraparaju, Zhao, Hu, Zhao, Guo, Tallent. "Shifting Between Compute and Memory Bounds: A Compression-Enabled Roofline Model." SC24-W (IEEE), 2024. DOI 10.1109/SCW63240.2024.00047. Xplore 10820637. [A]
- What: a roofline variant in which compression (low precision, sparse formats, ZFP compressed arrays)
  changes bytes moved and arithmetic intensity, shown on matrix-multiply kernels.
- OVERLAP: partial with C1's idea that a code width changes bytes per element and so the time of a
  bandwidth-bound kernel. GEMM, no PCIe link terms, no calibration-inside-binary, no retrieval.
  **Closeness 2.**

### E5. Jin. "Sum Reduction with OpenMP Offload on NVIDIA Grace-Hopper System." SC24-W (IEEE), pp. 1006-1013, 2024. DOI 10.1109/SCW63240.2024.00140. Xplore 10820651. [A]
- What: measured reduction kernels reach "89% to 95% of the peak GPU memory bandwidth"; CPU+GPU
  co-execution in unified-memory mode.
- OVERLAP: partial with C1 (bandwidth-bound reduction, achieved fraction of peak); no retrieval, no
  PCIe-attached H100, no int8. **Closeness 2.**

### E6. Wilkinson, Cockrean, Lin, McIntosh-Smith, Deakin. "Assessing the GPU Offload Threshold of GEMM and GEMV Kernels on Modern Heterogeneous HPC Systems." SC24-W (IEEE), pp. 1481-1495. DOI 10.1109/SCW63240.2024.00188. Xplore 10820690. [A] (already credited)
- New detail from the abstract that matters for H2's wording: "contrary to conventional wisdom, GEMV
  can benefit from GPU acceleration, especially on SoC-based systems." H2 should be scoped to a
  PCIe-attached H100 and say that coherent CPU-GPU packages (Grace Hopper) are outside it.

### E7. Luo, Fan, Li, Du, Wang, Chu. "Benchmarking and Dissecting the Nvidia Hopper GPU Architecture." IEEE IPDPS 2024, pp. 656-667. DOI 10.1109/IPDPS57955.2024.00064. Xplore 10579250. [A]
- What: microbenchmark characterization of Hopper (latency/throughput vs Ada and Ampere, DPX, DSM,
  FP8 tensor cores). Exemplar of an IPDPS characterization paper; a source of comparison constants for
  the calibrated H100 read bandwidth. **Closeness 1.**

### E8. Ren, Doekemeijer, Apparao, Trivedi. "Storage-Based Approximate Nearest Neighbor Search: What are the Performance, Cost, and I/O Characteristics?" IEEE IISWC 2025, pp. 407-422. DOI 10.1109/IISWC66894.2025.00041. Xplore 11242094. [A]
- What: characterization of vector databases (Milvus etc.) with SSD-resident indexes; "We report 22
  observations and 3 key findings"; open traces on Zenodo.
- OVERLAP: none on contributions; it is the format exemplar for an IISWC characterization paper
  (observation/finding structure, released traces). **Closeness 2** (same workload class, CPU/SSD ANN).

### E9. Liang, Wenz, Giceva, Wills. "Athena: A Plug-and-Play Advisor for Retrieval-Augmented Generation using VectorDB." IEEE IISWC 2025. DOI 10.1109/IISWC66894.2025.00013. Xplore 11241995. [A]
- What: end-to-end RAG benchmarking framework; "larger embeddings may enhance retrieval accuracy, but
  also increase the latency of embedding creation and indexing". **Closeness 1-2.**

### E10. Kim, Mahajan. "VectorLiteRAG: Latency-Aware and Fine-Grained Resource Partitioning for Efficient RAG." IEEE HPCA 2026. DOI 10.1109/HPCA68181.2026.11408552. [A]
- What: system that partitions an index between CPU and GPU; "CPU-only vector search incurs high
  latency on large, high-dimensional indices, co-locating the retriever and the LLM on the GPU leads to
  resource sharing that can create resource contention." **Closeness 2** (CPU-vs-GPU placement
  framing relevant to H2; ANN system, not a measurement of exact scoring).

### E11. Cho et al. "Q-VESA: Accelerating Quantization-Aware Vector Search for Fast Retrieval in Prompt Engineering." IEEE Transactions on Computers, 2025 (early access). DOI 10.1109/TC.2025.3644935. Xplore 11303310. [A]
- What: low-precision HNSW search on RAG datasets with "precision partitioning techniques that enable
  mixed-precision computations during graph traversal" while preserving recall; ASIC accelerator.
- OVERLAP: partial with C2 (quantized scoring with recall kept), but ANN graph search and no
  deterministic bound. **Closeness 2.**

### E12. Kim, Ji, Kang, Lee, Kim, Kim. "CABANA: Cluster-Aware Query Batching for Accelerating Billion-Scale ANNS With Intel AMX." IEEE CAL 2025. DOI 10.1109/LCA.2025.3596970. Xplore 11120372. [A]
- What: IVF fine search framed as "compute-intensive GEMV operations", batched to GEMM on AMX.
  Exemplar of a 4-page CAL letter on vector search. **Closeness 1.**

### E13. Wang, HoseinyFarahabady, Zomaya. "GPU-Accelerated Approximate Nearest Neighbor Search via PCA-Augmented Graph Indexing for Vector Databases." IEEE IPDPS 2026, pp. 251-263. DOI 10.1109/IPDPS65963.2026.00032. Xplore 11575371. [A]
- What: PCA-reduced graph search on CPU and GPU with "a two-stage remapping and reranking strategy in
  the original feature space".
- OVERLAP: partial with the two-stage pattern (reduced first pass, full-precision rerank), no bound,
  no certification. **Closeness 2.**

### E14. Venkatasubba, Khan, Singh, Simhadri, Vedurada. "BANG: Billion-Scale Approximate Nearest Neighbour Search Using a Single GPU." IEEE TBDATA 2025. DOI 10.1109/TBDATA.2025.3581085. Xplore 11045134. [A]
- What: compressed vectors on GPU, graph on host; sharded GPU approaches deliver "poor performance on
  large datasets due to high data traffic over the low-bandwidth PCIe interconnect".
- OVERLAP: partial with C1 (PCIe traffic dominates) and C4 (shards). ANN, not exact. **Closeness 2.**

### E15. Chen, Buluç, Yelick, Owens. "Accelerating Multi-GPU Embedding Retrieval with PGAS-Style Communication for Deep Learning Recommendation Systems." SC24-W (IEEE), pp. 1262-1273. DOI 10.1109/SCW63240.2024.00167. [A]
- What: multi-GPU embedding-table lookup (DLRM) on "a 4 GPU NVLink-connected system", 1.97× weak and
  2.63× strong scaling over NCCL collectives. Lookups, not similarity scoring. **Closeness 1-2 for C4.**

### E16. Moreno, Forster. "Bigger Is Not Always Better: Controlled Evaluation of Embedding Compression for Cybersecurity Question Answering." IEEE Access 2026. DOI 10.1109/ACCESS.2026.3714239. Xplore 11611898. [A]
- What: PCA plus SQ/PQ/OPQ "for exhaustive dense retrieval using Faiss", Success@1/10 with 1% and 10%
  degradation tolerances, index size and latency.
- OVERLAP: partial with C2 (recall of an exhaustive scan over scalar-quantized embeddings), empirical
  only, no bound, no rescoring certification. **Closeness 2.**

### E17. Fallin, Azami, Di, Cappello, Burtscher. "Fast and Effective Lossy Compression on GPUs and CPUs with Guaranteed Error Bounds" (PFPL). IEEE IPDPS 2025. DOI 10.1109/IPDPS64566.2025.00083. Xplore 11078470. [A]
- What: error-bounded compressor compatible across CPU/GPU, "423 GB/s on an RTX 4090 GPU". A
  comparator C3 does not test; a reviewer from this community may ask why SZ3/SZx and not PFPL.
  **Closeness 1-2.**

### E18 (lower relevance, metadata or short abstract)
- Wu, Lv. "Hybrid Scalar-Product Compression (HSPC)..." IEEE Access 2026, DOI 10.1109/ACCESS.2026.3713412 [A]: SQ+PQ hot/cold, SIFT1M. Closeness 1.
- Jiang, Chen. "An Experimental Study of GPU-Based Graph ANN Search Algorithms." ICDE Workshops 2025, DOI 10.1109/ICDEW67478.2025.00016, Xplore 11108154 [M] (no abstract available). Closeness 1-2.
- Chen et al. "ALGAS: A Low-Latency GPU-Based ANN Search System." IPDPS 2025, pp. 199-209, DOI 10.1109/IPDPS64566.2025.00026 [M]. Closeness 1.
- Jeong et al. "CALL: Context-Aware Low-Latency Retrieval in Disk-Based Vector Databases." HiPC 2025, DOI 10.1109/HiPC66333.2025.00026 [A]. Closeness 1.
- Groh et al. "GGNN: Graph-Based GPU Nearest Neighbor Search." IEEE TBDATA 2023, pp. 267-279, DOI 10.1109/TBDATA.2022.3161156 [M]. Closeness 1.
- Wilkins, Di, Calhoun, Li, Kim, Underwood. "FedSZ: Leveraging Error-Bounded Lossy Compression for Federated Learning Communications." IEEE ICDCS 2024, pp. 577-588, DOI 10.1109/ICDCS60910.2024.00060 (also IPDPSW 2024 poster) [M]. SZ applied to ML data. Closeness 1.
- Fujita, Boku, Yoshida, Shirai, Tsuji. "GPU-CPU Shared Memory Performance Analysis on NVIDIA GH200." IEEE CLUSTER Workshops 2025, DOI 10.1109/ClusterWorkshops65972.2025.11164213 [A]. Context for scoping H2 to PCIe. Closeness 1.

### Exemplar summary
No IEEE paper 2023-2026 was found that (a) times exact Q = 1 scoring on an H100 against a
NUMA-bound SIMD CPU with a calibrated per-link bytes model, (b) certifies a rescoring window from a
deterministic quantization bound on text embeddings, or (c) measures what SZ prediction and entropy
coding add on embeddings. The nearest IEEE neighbours are E1 (benchmark framing, ICDE 2026), E2
(compressed-domain arithmetic on SZ codes), E3 (SZ-community compression of embeddings) and E4
(compression-aware bytes/roofline model).

## 3. Pre-registration in HPC / systems / performance evaluation

Finding: **no precedent found in a peer-reviewed HPC, parallel-computing or computer-architecture
venue** of hypotheses and refutation thresholds registered before measurement. Precedents exist in
neighbouring computing fields.

Precedents (resolved at source):
- Registered Reports tracks run by IEEE-affiliated software-engineering conferences with the Springer
  journal EMSE: ESEM ("to prevent HARKing (hypothesizing after the results are known) for empirical
  studies"; conf.researchr.org/track/esem-2024/esem-2024-registered-reports), MSR 2027 (Stage 1 due
  13/20 Nov 2026; 2027.msrconf.org/track/msr-2027-registered-reports), and **IEEE ICSME 2026**
  ("Only confirmatory studies will be considered for IPA [In-Principal Acceptance]"; Stage 1 reports
  "will not be published in the ICSME 2026 proceedings"; conf.researchr.org/track/icsme-2026/icsme-2026-registered-reports). [F of track pages]
- Ernst, N. A., Baldassarre, M. T. "Registered reports in software engineering." Empirical Software
  Engineering 28(2), art. 55, 2023. DOI 10.1007/s10664-022-10277-5. [M]
- Cockburn, Gutwin, Dix. "HARK No More: On the Preregistration of CHI Experiments." CHI 2018, pp. 1-12.
  DOI 10.1145/3173574.3173715. [M]
- NeurIPS 2020 and 2021 Workshops on Pre-registration in Machine Learning, PMLR vol. 148 (2021) and
  vol. 181 (2022), eds. Bertinetto, Henriques, Albanie, et al. [M, PMLR pages read]
- Antunes, B., Hill, D. "Reproducibility, Replicability, and Repeatability: A survey of reproducible
  research with a focus on high performance computing." Computer Science Review, 2024; arXiv:2402.07530
  [F]: "Pre-registering studies, blinding observers during data collection and analysis, and reporting
  all results regardless of their significance are strategies that can improve the objectivity of
  scientific research." A recommendation inside an HPC survey, not an HPC study that pre-registered.
- Hill, M. D. "Increasing Your Research Impact," SIGARCH Computer Architecture Today blog, 12 Aug 2019
  [F]: "computer architects are particularly prone to the pitfall of running experiments first and
  developing hypotheses after"; recommends "devising experiments that seek to falsify hypotheses". Does
  not mention pre-registration.
- Vasilev, D. "GoldenFloat: A Phi-Derived Static-Split Floating-Point Family..." arXiv:2606.05017
  (2026) [F]: a section "Pre-Registration of Open Hypotheses ... authored 2026-05-31 before any"
  measurement, with a falsification threshold (δ = 0.005 bits-per-byte). Single-author preprint with
  several errata; weak precedent, not peer reviewed.

Negative evidence:
- SC26 Reproducibility Initiative page: AD/AE appendices and ACM badges only; no mention of
  pre-registration, hypotheses or registered reports.
- Keahey et al., "Report on Challenges of Practical Reproducibility for Systems and HPC Computer
  Science," arXiv:2505.01671 (2025) [F]: no occurrence of "pre-registration", "registered report" or
  "HARK".
- No HPC/architecture venue CFP checked above (HPEC, IPDPS, CLUSTER, HiPC, ISPASS, IISWC, PMBS,
  BigData, CCGrid, ICDE, DCC) mentions pre-registration.

Implication for the draft: "seven hypotheses with refutation thresholds committed to git before any
timed job ran" can be presented as uncommon practice in HPC measurement papers, citing the SE
registered-report tracks and the CHI/NeurIPS precedents as the model. The wording should be
"pre-registered in the repository (commit hash, date)", not "registered report", since no venue
reviewed the protocol at Stage 1. Claiming it is the first in HPC is not supported by an exhaustive
search; "uncommon in HPC venues; we found no precedent in the venues we checked" is.

## 4. IEEE policy on generative-AI use and disclosure

IEEE Author Center, "Submission Policies" (conferences.ieeeauthorcenter.ieee.org/author-ethics/
guidelines-and-policies/submission-policies/), same text on the journals page and on open.ieee.org
(posted 16 Apr 2024):

> "The use of content generated by artificial intelligence (AI) in an article (including but not
> limited to text, figures, images, and code) shall be disclosed in the acknowledgments section of any
> article submitted to an IEEE publication. The AI system used shall be identified, and specific
> sections of the article that use AI-generated content shall be identified and accompanied by a brief
> explanation regarding the level at which the AI system was used to generate the content."
>
> "The use of AI systems for editing and grammar enhancement is common practice and, as such, is
> generally outside the intent of the above policy. In this case, disclosure as noted above is
> recommended."

Peer-review side (journals page): "Information or content contained in or about a manuscript under
review shall not be processed through a public platform (directly or indirectly) for AI generation of
content for a review."

Venue-specific restatements found: CLUSTER 2026 CFP reprints the IEEE text verbatim; HiPC 2026 poster
CFP adds "The sections of the paper that use AI-generated text should have a citation to the AI system
used"; ICDE 2027: "Generative AI tools and technologies, such as ChatGPT, may not be listed as
authors", AI acknowledgement is mandatory and excluded from the page limit, and authors "should
mention tools (including LLMs) that were used for data processing, filtering, visualisation, and
facilitating or running experiments"; IPDPS 2027: "Tools like Grammarly or other AI assistants may be
used to improve the submission presentation. However, authors will be held accountable for the
accuracy of all information presented as well as for the contributions"; CCGrid 2027 points to the
IEEE guidance.

Implication: an Acknowledgment that says only "AI assistance was used" does not meet the IEEE rule. It
must name the system and **list the sections** (and code, figures) where AI-generated content appears,
with the level of use. ICDE additionally expects tools used to run experiments to be named.

## 5. Ranked shortlist

1. **IWBDR-6 at IEEE BigData 2026** (deadline 30 Oct 2026; 10 pp. incl. refs; single-blind; IEEE
   Xplore). The audience is the error-bounded compression community the paper borrows from; the CFP
   names "accuracy-guarantee data reduction methods" and "provable error bounds" and includes AI/ML
   data. C2 and C3 are finished offline results, so a paper centred on the certified window and the
   SZ ablation can go in on time, with C1/C4 GPU numbers added if jobs C0-C2 run by late October.
   Remote presentation allowed. Expect reviewers to ask for SZOps (E2) and EmbdC (E3) to be cited.
2. **IEEE HPEC 2027** (CFP not yet posted; the 2026 deadline was 14 Jul). GPU computing, "performance
   engineering for AI" and "case studies and benchmarking" are explicit topics; 6-page format; single
   blind; student-paper award. Best home for the full GPU paper (C1, C4, H2 negative result) after the
   final adds multi-node MPI and the OpenMP arm, which also matches the course's final deliverable.
3. **CCGrid 2027, Track 5 Performance Modeling, Analysis, and Optimization** (paper 1 Dec 2026;
   10 pp. incl. refs; double-blind). Reachable after the GPU jobs run; IEEE-co-sponsored and the venue
   where the SZ community put EmbdC in 2026. Alternates: ICDE 2027 EAB (11 Nov 2026) is the exact
   paper category and E1 is its comparator, but it is an A* venue with a 12-page bar and mandatory
   artifacts; IEEE CAL (4 pp., rolling) for H2 alone as an "analysis of unsuccessful techniques"
   letter; IEEE Access as a rolling fallback that accepts negative results (APC $2,160).
   Not recommended now: IPDPS 2027 (8 Oct) and DCC 2027 (9 Oct) deadlines are this week.

## 6. IEEE full text needed (Xplore document numbers)

| Xplore | Paper | What to check |
|---|---|---|
| 10820650 | SZOps, SC24-W 2024 (E2) | Whether it computes inner products or weighted sums of compressed data with an uncompressed vector, any GPU path, and whether it states error bounds on such results. If yes, the "scored in place" method claim needs rewording |
| 11619056 | EmbdC, CCGrid 2026 (E3) | Which SZ stages (predictor, quantizer, entropy/lossless coder) are used on embeddings and whether they report what prediction or entropy coding adds; whether any similarity/retrieval accuracy is measured. Bears directly on C3 |
| 11510456 | EmbdC, DCC 2026 poster (E3) | Same, short version |
| 10820637 | Compression-enabled roofline, SC24-W (E4) | Whether the model includes host-device link terms or a launch constant, and whether constants are calibrated or fitted. Bears on C1 novelty wording |
| 11611898 | Moreno & Forster, IEEE Access 2026 (E16) | Whether the exhaustive SQ8 scan is rescored and whether recall@10 after rescoring is reported (C2 overlap). IEEE Access is open access; may be readable when signed in |
| 11108154 | Jiang & Chen, ICDEW 2025 | Whether a GPU brute-force baseline and transfer costs are measured |
| 11629324 | Zheng et al., ICDE 2026 (E1) | Published version vs arXiv v1 (read in full here); confirm no added Q=1 or PCIe analysis |

## 7. Negative searches (nothing close found)

- OpenAlex, IEEE DOIs, 2023-2026, title/abstract any of "vector search" | "vector database" |
  "nearest neighbor" | "similarity search" | "retrieval-augmented" | "embedding retrieval" |
  "dense retrieval", per venue prefix: IISWC (2 hits: E8, E9), ISPASS (0 relevant), HPEC (8 hits, all
  RAG-for-code or unrelated), CLUSTER (0), IPDPS/IPDPSW (ANN systems only: E13, ALGAS), HiPC (CALL
  only), SC24-W (E15 and a kNN-graph construction paper), CAL (CXL/AMX/PIM ANN letters).
- OpenAlex: `"nearest neighbor search" GPU characterization` → 0 IEEE results.
- Crossref container-title scans of ISPASS, IISWC, HPEC, CLUSTER for "retrieval augmented generation",
  "vector search nearest neighbor embedding", "quantization similarity" → no exact-scan or quantized-scan
  characterization.
- Crossref prefix 10.1109: "brute-force k nearest neighbor search GPU top-k selection", "GPU top-k
  selection", "quantized embedding retrieval GPU inner product", "exhaustive flat index vector search
  GPU CPU comparison", "retrieval augmented generation retrieval latency GPU CPU", "embedding
  quantization int8 binary retrieval recall rescoring", "top-k similarity search GPU kernel",
  "multi-GPU vector search sharding billion-scale", "distributed vector search MPI nearest neighbor",
  "performance model data transfer PCIe kernel launch overhead GPU" → only the exemplars above.
- Crossref: "error-bounded compression vector database embeddings similarity search" → nothing IEEE.
- WebSearch: "exact brute-force vector search GPU vs CPU cost RAG retrieval measurement 2025 IEEE",
  "int8 OR scalar quantization embedding similarity search GPU evaluation IEEE rescoring rerank",
  "CPU versus GPU offload break-even PCIe transfer measurement H100 characterization IEEE" → no IEEE
  paper beyond those listed.
- Pre-registration: WebSearch "pre-registration HPC experiments hypotheses reproducibility",
  "preregistration performance evaluation benchmarking computer systems", "ICPE registered report",
  "computer architecture systems pre-registration sigarch sigops" → no HPC/architecture precedent.
- DRBSD 2026: drbsd.github.io, SC26 workshop list, WebSearch "DRBSD-12" / "DRBSD 2026" → none.

## 8. UNVERIFIED leads

- "Should We Preregister Experiments in Computer Vision?" ICCV 2019 workshop call
  (conferences.visionbib.com/2019/prereg-iccv-10-19-call.html), seen only as a search result title.
- "The OOM Wall for Pairwise Similarity Materialization: Evidence on H100 and an Ultrametric Memory
  Primitive," SSRN 2026, DOI 10.2139/ssrn.5979134 (Crossref title only; not IEEE; not read).
- KVComp (arXiv:2509.00579) and PackKV (arXiv:2512.24449): SZ-style error-controlled quantization of
  LLM KV caches; arXiv metadata shows no venue; not IEEE as far as resolved.
- DeepEBC (cuSZp on LLM weights) resolved to SCA/HPCAsia 2026 Workshops (ACM), DOI
  10.1145/3784828.3784832; not IEEE, not read.
- IEEE TPDS page limits and review model: not found on the CFP page read.
- ISPASS 2026/2027 page limit and review model: ISPASS site frames would not load; SIGARCH CFP did not
  state them.
- Whether SC26-W proceedings are published by IEEE (pattern suggests yes; not verified).
