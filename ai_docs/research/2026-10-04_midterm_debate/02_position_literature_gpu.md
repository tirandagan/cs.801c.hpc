# Position paper: Literature scout, GPU / HPC systems

> Research-team record, 2026-10-04. This is one member's position at one point in the debate, not a decision.
> The outcome is in `40_verdict.md`; what was approved is in `50_approved_plan.md`. Figures quoted here are
> derivations, estimates or a small pilot, never benchmark results.

# Literature scout report: GPU / HPC systems lens

Verification tags: **[P]** = I opened the page or PDF and read it; **[I]** = DOI, venue and authors confirmed through a publisher or index listing, landing page not opened. Anything weaker is marked UNVERIFIED or WEAK. No benchmark numbers are mine; all are as stated by the sources.

## 1. Annotated bibliography

### Bucket 1: GPU exact / brute-force similarity

1. **Garcia, Debreuve, Barlaud**, "Fast k nearest neighbor search using GPU," CVPR Workshops (CVGPU) 2008. arXiv:0804.1448 [P]; DOI 10.1109/CVPRW.2008.4563100 (resolves to IEEE Xplore doc 4563100; title not read there). CUDA brute-force kNN, "up to a factor of 120" over CPU. Relation: the "GPU brute force beats CPU" result is 18 years old.
2. **Garcia, Debreuve, Nielsen, Barlaud**, "K-nearest neighbor search: fast GPU-based implementations and application to high-dimensional feature matching," ICIP 2010, pp. 3757–3760. DOI 10.1109/ICIP.2010.5654017 [I]. Two brute-force implementations, one hand-written CUDA and one on CUBLAS. Relation: our hand kernel versus cuBLAS comparison was published in 2010.
3. **Johnson, Douze, Jégou**, "Billion-scale similarity search with GPUs," IEEE Trans. Big Data 7(3):535–547, 2021. arXiv:1702.08734 [P, §5.1 read]; DOI 10.1109/TBDATA.2019.2921572 [I].
   - Exact search uses "optimized GEMM routines in the cuBLAS library" for the −2⟨x,y⟩ term, with norms added in a fused k-selection kernel.
   - The problem is tiled over query batches, with pinned-memory buffering "to overlap CPU to GPU copy with GPU compute."
   - k-selection runs at up to 55% of theoretical peak and is 8.5x faster than the prior GPU state of the art; hardware was 4 Titan X.
   - Relation: this is the standard design. It treats k-selection, not distance computation, as the hard part, and we omit top-K.
4. **Douze et al.**, "The Faiss library," arXiv:2401.08281 [P]; IEEE Trans. Big Data, DOI 10.1109/TBDATA.2025.3618474 [I]. Describes the trade-off space of vector search and the library's design. Relation: cite for exact (flat) search as the accuracy reference and as the library baseline.
5. **Li, Amenta**, "Brute-Force k-Nearest Neighbors Search on the GPU," SISAP 2015, LNCS 9371, pp. 259–270. DOI 10.1007/978-3-319-25087-8_25 [I]. Modifies MAGMA's matrix multiply for squared distances, plus a truncated merge sort. Relation: the GEMM formulation again.
6. **Yu, Huang, Austin, Xiao, Biros**, "Performance optimization for the k-nearest neighbors kernel on x86 architectures," SC'15. DOI 10.1145/2807591.2807601 [I]. GSKNN embeds distance evaluation and neighbour selection inside the GEMM loop levels. Relation: this is what a serious CPU baseline looks like; a scalar serial arm is not one.
7. **NVIDIA cuVS documentation** (vendor docs, no paper) [I]: brute-force index https://docs.rapids.ai/api/cuvs/stable/indexes/bruteforce/ and refine API https://docs.nvidia.com/cuvs/api-reference/c-api-neighbors-refine.
   - Brute force supports float32 and float16.
   - Refine computes exact distances between each query and that query's own n_candidates, then keeps k.
   - Relation: refine is the operation the project claims to model, and its input is per-query candidate lists, not a shared N×D matrix.
8. **Parameswaran**, "Evaluating Exact Cosine Similarity Search on Torch GPU vs FAISS for Large-Scale Embedding Retrieval," ResearchGate preprint, Oct 2025, https://www.researchgate.net/publication/396416723 [I; not peer-reviewed; WEAK]. Relation: the question "exact cosine via a cuBLAS matmul" is already being asked informally.

### Bucket 2: GPU ANN with refine or transfer content

9. **CAGRA**: Ootomo et al., ICDE 2024, pp. 4236–4247, DOI 10.1109/ICDE60146.2024.00323, arXiv:2308.15136 [I]. Reports 33–77x over HNSW in large batch at 90–95% recall, and reports single-query and large-batch separately.
10. **SONG**: Zhao, Tan, Li, ICDE 2020, DOI 10.1109/ICDE48307.2020.00094 [I]. Graph search on GPU with fixed-memory data structures.
11. **GGNN**: Groh, Ruppert, Wieschollek, Lensch, IEEE Trans. Big Data 9(1):267–279, DOI 10.1109/TBDATA.2022.3161156 [I].
12. **BANG**: Karthik V. et al., arXiv:2401.11324 [P]; IEEE TBD version at ieeexplore.ieee.org/document/11045134 [I]. Keeps PQ-compressed vectors on the GPU because sharding suffers "high data traffic over the low-bandwidth PCIe interconnect"; ends with a re-rank stage; A100. Relation: data reduction used precisely to avoid PCIe.
13. **FusionANNS**: Tian et al., USENIX FAST'25, https://www.usenix.org/conference/fast25/presentation/tian-bing, arXiv:2409.16576 [I]. GPU filters on PQ codes; CPU re-ranks raw vectors with "heuristic re-ranking."
14. **RUMMY**: Zhang et al., USENIX NSDI'24, https://www.usenix.org/conference/nsdi24/presentation/zhang-zili-pipelining [I]. Reordered pipelining to overlap host-to-device transfer with GPU compute.
15. **Milvus**: Wang et al., SIGMOD 2021, DOI 10.1145/3448016.3457550 [I]. Above a batch-size threshold ("e.g., 1000") everything runs on the GPU; below it a CPU/GPU hybrid (SQ8H) runs. Relation: a production offload threshold in Q.

### Bucket 3: CPU-versus-GPU methodology and break-even

16. **Gregg, Hazelwood**, "Where is the data? Why you cannot debate CPU vs. GPU performance without the answer," ISPASS 2011, pp. 134–144. DOI 10.1109/ISPASS.2011.5762730 [I]. Shows memory transfer can make a kernel take 2–50x longer than the GPU processing time alone, and argues results must state where the data resides. Relation: our kernel-only versus end-to-end split is this paper's thesis, not ours.
17. **Lee et al.**, "Debunking the 100X GPU vs. CPU myth," ISCA 2010. DOI 10.1145/1815961.1816021 [I]. With both sides optimised, GTX280 versus Core i7 960 narrows to 2.5x on average. Relation: speedup over an unoptimised CPU baseline is the classic reviewer rejection.
18. **Vuduc et al.**, "On the limits of GPU acceleration," HotPar 2010. https://dl.acm.org/doi/10.5555/1863086.1863099 [I]. With equal tuning effort, two quad-core sockets roughly match one or two GPUs.
19. **Wilkinson, Cockrean, Lin, McIntosh-Smith, Deakin**, "Assessing the GPU Offload Threshold of GEMM and GEMV Kernels on Modern Heterogeneous HPC Systems," SC-W (PMBS) 2024. DOI 10.1109/SCW63240.2024.00188 [P, pp. 1–5 read].
   - Their GPU-BLOB benchmark finds the minimum dimensions at which offload wins, with GPU times including data movement.
   - It covers three residency modes (Transfer-Once, Transfer-Always, unified shared memory), iteration counts {1, 8, 32, 64, 128}, pinned memory, and a 0.1% checksum margin.
   - Systems: Xeon 8468 + Intel Max 1550, EPYC + MI250X, and GH200. Dimensions go up to 4,096.
   - Findings: the threshold is "highly dependent on problem shape and number of consecutive BLAS calls"; GEMV can benefit from offload.
   - Relation: this is the closest prior work. Our second research question is a special case of it.
20. **van Werkhoven, Maassen, Seinstra, Bal**, "Performance models for CPU-GPU data transfers," CCGrid 2014, pp. 11–20. DOI 10.1109/CCGrid.2014.16 [I]. Analytical model of PCIe transfers with overlapped compute and communication.
21. **Boyer, Meng, Kumaran**, "Improving GPU Performance Prediction with Data Transfer Modeling," IPDPSW 2013. DOI 10.1109/IPDPSW.2013.236 [I].
22. **Lustig, Martonosi**, "Reducing GPU offload latency via fine-grained CPU-GPU synchronization," HPCA 2013, pp. 354–365. DOI 10.1109/HPCA.2013.6522332 [I]. Launch and transfer overheads are "large and unpredictable."
23. **Fujii et al.**, "Data Transfer Matters for GPU Computing," ICPADS 2013, pp. 275–282. DOI 10.1109/ICPADS.2013.47 [I].
24. **Harris**, "How to Optimize Data Transfers in CUDA C/C++," NVIDIA blog, 2012-12-04. https://developer.nvidia.com/blog/how-optimize-data-transfers-cuda-cc/ [P]. Pinned 5.77 GB/s versus pageable 2.31 GB/s host-to-device on a laptop GPU; recommends batching small transfers.
25. **Hoefler, Belli**, "Scientific benchmarking of parallel computing systems: twelve ways to tell the masses when reporting performance results," SC'15. DOI 10.1145/2807591.2807644 [I]. Rules on reporting the absolute base-case time, confidence intervals, not assuming normality, and full disclosure of the setup.
26. **Kalibera, Jones**, "Rigorous benchmarking in reasonable time," ISMM 2013. DOI 10.1145/2464157.2464160 [I]. How to choose repetition counts and report effect-size confidence intervals.

### Bucket 4: reduction and summation order

27. **Harris**, "Optimizing Parallel Reduction in CUDA," NVIDIA Developer Technology. https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf [P]. Seven kernels over 2^22 ints, 8.054 ms down to 0.268 ms, 30.04x cumulative, with a step-speedup table (divergence, bank conflicts, sequential addressing, unrolling, multiple elements per thread). Relation: our 8-level shared-memory tree is his kernel 3; the step-attribution table is a format to copy.
28. **Luitjens**, "Faster Parallel Reductions on Kepler," NVIDIA blog, 2014-02-13. https://developer.nvidia.com/blog/faster-parallel-reductions-kepler/ [P]. Shuffle-based warp reduction replaces shared-memory sequences; measured on a K20X.
29. **Higham**, "The Accuracy of Floating Point Summation," SIAM J. Sci. Comput. 14(4):783–799, 1993. DOI 10.1137/0914050 [I]. Analyses five summation methods; none is uniformly best. Relation: it underpins tolerance-based validation.
30. **Whitehead, Fit-Florea**, "Precision & Performance: Floating Point and IEEE 754 Compliance for NVIDIA GPUs." https://developer.download.nvidia.com/assets/cuda/files/NVIDIA-CUDA-Floating-Point.pdf [I]. Works a dot-product example showing FMA makes CPU and GPU results differ.

### Bucket 5: performance models

31. **Williams, Waterman, Patterson**, "Roofline," CACM 52(4):65–76, 2009. DOI 10.1145/1498765.1498785 [I].
32. **Ding, Williams**, "An Instruction Roofline Model for GPUs," PMBS 2019. DOI 10.1109/PMBS49563.2019.00007 [I]. Adds instruction throughput, strided access, bank conflicts and predication; applied to cuBLAS among others.
33. **Yang, Kurth, Williams**, "Hierarchical Roofline analysis for GPUs," Concurrency and Computation: Practice and Experience 32(20), 2020. DOI 10.1002/cpe.5547 [I]. Per-memory-level rooflines on NVIDIA GPUs, extended to reduced precision and Tensor Cores. Relation: the citation for "FP16 changes the roofline."
34. **Hong, Kim**, "An analytical model for a GPU architecture with memory-level and thread-level parallelism awareness," ISCA 2009. DOI 10.1145/1555754.1555775 [I]. 5.4% error on micro-benchmarks, 13.3% on applications.
35. **Volkov**, "Understanding Latency Hiding on GPUs," UC Berkeley PhD thesis, UCB/EECS-2016-143. https://www2.eecs.berkeley.edu/Pubs/TechRpts/2016/EECS-2016-143.pdf [I]. The occupancy reference.
36. **Manjunath, Ramachandra M**, "Concurrency Response of Plain Global Loads on the NVIDIA H100," arXiv:2608.15764, Aug 2026 [P; preprint]. On H100 SXM5, plain-load bandwidth peaks at about 2 loads in flight per thread and falls about 35% by 8. Relation: on our exact hardware, datasheet bandwidth is not a safe roofline input.

### Bucket 6: speedup decomposition and reduction-versus-crossover

37. **Han, Qu**, "Decomposing Runtime, Kernel, and Quantization Speedups via a Matched FP16 Intermediate," arXiv:2607.11368, July 2026 [P; preprint]. Attributes a 2.58x LLM-serving speedup using a matched intermediate stack. Relation: an attribution-by-matched-control method, but in a different domain.

**Negative finding.** Several targeted searches found none of the following:
- A paper using a single-thread-on-GPU (`<<<1,1>>>`) control to split a speedup into hardware and parallelisation parts. Only forum posts exist. The nearest published forms are step-attribution ladders (items 27, 17, 37).
- A paper reporting separate kernel-only and end-to-end crossovers specifically for exact similarity scoring. Item 19 does it for generic BLAS.
- A paper measuring how lower precision or fewer dimensions moves the CPU/GPU offload threshold together with ranking fidelity.

These searches were not exhaustive; I did not check IEEE Xplore full text.

## 2. Comparison table

| Prior work | What they did | What we do differently | Cite them for |
|---|---|---|---|
| Johnson et al. (3) | Exact search as cuBLAS GEMM plus fused k-select, query tiling, pinned overlap | Small-N re-score regime, cosine at D = 1,536, threshold analysis; no k-select | Standard formulation; why SGEMM is the ceiling arm |
| Garcia et al. 2010 (2) | Hand CUDA versus CUBLAS brute force | Same comparison on H100, with a model and controls | Precedent; drop any novelty claim on the kernel |
| Wilkinson et al. (19) | Offload threshold for GEMM/GEMV, three residency modes, dimensions ≤ 4,096, no x86 + PCIe NVIDIA system | Embedding-shaped problem (N up to 10^7, K = 1,536, small Q), H100 over PCIe, data reduction as a threshold lever, fidelity | Threshold definition; residency modes; iteration sweep |
| Gregg & Hazelwood (16) | Showed transfer can dominate; demanded data-location reporting | Apply it and model it for one workload | The two-crossover framing |
| Lee et al. (17) | Optimised both sides; gap fell to 2.5x | We must do the same on the CPU side | CPU baseline fairness |
| cuVS refine (7) | Production exact re-rank of per-query candidates | Characterise and model it rather than ship it | Workload definition |

## 3. Gap analysis

**Well-trodden (a reviewer will say "known"):**
- GPU beats CPU for brute-force similarity (2008).
- Exact scoring as GEMM, and BLAS beating hand kernels (2010, 2017).
- Transfer dominating small problems (2011).
- The offload-threshold concept with residency modes and call-count sweeps (2024).
- Tree and shuffle reductions (2007, 2014).
- Shared-memory tiling: it is course material, and cuBLAS does it better.

**Under-explored:**
- The threshold map for embedding-shaped scoring on a discrete-PCIe H100. This shape and scale sit outside item 19's grid.
- How bytes per vector (FP16, int8, truncation) moves both crossovers, predicted by a model and reported jointly with ranking fidelity. Libraries support FP16 (item 7) and systems use compression to avoid PCIe (items 12, 13), but nobody found has measured the threshold shift.
- The single-GPU-thread control. It is new but scientifically weak. One GPU thread measures scalar per-lane speed without latency hiding, not "GPU hardware." It works as one rung of an attribution ladder, not as a headline.

**Two structural problems my evidence exposes:**
- **Workload mismatch.** The Q×N shared-candidate design is brute-force flat search (items 1–5). Real re-ranking takes per-query candidate lists (item 7), where candidates are not reused across queries and the reuse argument behind the tiled arm and the Q ≈ 25 ridge does not apply.
- **Wrong GPU in the ridge calculation.** Task 001 computes the ridge from A100 figures (19.5 TFLOPS, 1,555 GB/s) while the platform is H100. Item 36 suggests using a measured bandwidth, not a datasheet one.

**What credible papers in this area include that ours also needs:**
- A cuBLAS SGEMM/SGEMV arm and ideally FAISS-GPU flat.
- A vectorised multi-threaded CPU baseline (BLAS or OpenMP + SIMD), not only scalar serial.
- Real datasets and a batch-size sweep, with single-query and batched results reported separately.
- An explicit data-residency statement and pinned versus pageable as a factor.
- Confidence intervals and the absolute base-case time.
- An empirical roofline.
- Top-K (k-selection), which exact-search papers treat as integral; returning the full Q×N matrix will be questioned.

Energy does not come up in any of the similarity-search abstracts I read; it is optional.

## 4. Position on motions

- **M1.** Re-centre the thesis on the offload threshold: "where does exact embedding re-scoring cross over on an H100, and how do residency and bytes per vector move that point?" Test it with a three-term model (fixed launch latency, bytes over PCIe bandwidth, bytes over memory bandwidth) whose predictions can fail. Demote "decomposition versus hardware" to a supporting ladder.
- **M2.** Drop every claim in the "well-trodden" list. Claim the embedding-shaped threshold map on H100, the data-reduction shift with fidelity, and the model. Position explicitly as extending item 19 to a retrieval workload. Realistic tier is a workshop (PMBS-class, HPEC, IPDPS workshops); main track is unlikely.
- **M3.** Keep the 6×256 two-kernel arm at Q = 1 only, as the course-technique arm. The cuBLAS arm is mandatory. The tiled arm is optional and should be expected to lose to cuBLAS. Mirror item 19's three residency modes. Decide the shared-candidate versus per-query-list question before building anything. Defer N = 10^7 and pgvector.
- **M4.** FP16 exact scoring already exists in libraries, so the novelty is the threshold shift, not the format. Item 33 supports the reduced-precision roofline argument. A lossless negative result is fine.
- **M5.** Add an `-O3 -march=native` SIMD CPU arm and a BLAS or OpenMP arm now; scalar serial stays as the trust anchor only. Report the GPU-serial control as a ladder rung in a step-speedup table like Harris's. FAISS-GPU flat is tier 2. pgvector measures a database stack and does not belong in an HPC kernel paper.
- **M6.** Either model per-query candidate lists (gather plus GEMV) or rename the workload "exact flat search over a shard." The current framing claims the first and builds the second.
- **M7.** Follow items 25 and 26: medians with nonparametric 95% confidence intervals, repetitions set by an interval-width criterion, absolute base-case times, pinned versus pageable as a factor, and a measured roofline. Replace the fixed 1e-5 gate with a derived one: the standard worst-case constants give (n−1)u ≈ 9.1e-5 for sequential FP32 summation at n = 1,536, against about 11u ≈ 6.6e-7 for pairwise. The serial CPU reference is therefore the less accurate arm, so validate against the FP64 oracle.
- **M8.** Week 3 techniques map directly onto Harris's ladder (divergence, bank conflicts, sequential addressing, warp shuffle). One step-speedup ablation table covers them without diluting the thesis.
- **M10.** The main risk is making the headline depend on a hand kernel beating cuBLAS. It will not, so the headline must be the threshold and the model.

Relevant repo files: `/Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/tasks/001_batched_query_impact_analysis.md` (§2, the A100-based ridge figures) and `/Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/course_slides/course_knowledge_base.md` (§1, §5, §7).

Harness note for the user: the claude.ai Runway connectors need authorising in claude.ai connector settings and are unavailable until then. They were not needed for this task.
