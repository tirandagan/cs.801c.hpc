# Related-work dossier: midterm paper

Verification pass of 2026-10-04 over the citation pool in `docs/research/2026-10-04_midterm_debate/` (files 02,
03, 21 to 24, 32, 40, 50). BibTeX for the shortlist and bench is in `verified_refs.bib`, beside this file.
Section 8, the index recall check behind hypothesis H8, was added on 2026-10-05 from a separate pass.
Section 10, turbopuffer's engineering posts and what they mean for the thesis, was added on 2026-10-06.

## 1. How to use this file

**Status** describes the bibliographic record: **VERIFIED** (the DOI, arXiv ID or URL resolved in this pass and
title, authors, venue and year match); **MISMATCH** (it resolves but differs from what the scout wrote; both versions
are in section 7); **UNVERIFIED** (could not be confirmed; the reason is stated).

**Read depth** says what an entry may be cited *for*: **[F]** full text opened and the cited statement found in it;
**[A]** abstract only (arXiv, Crossref, or the copy held by OpenAlex or Semantic Scholar); **[M]** record only, so
cite it for existence and topic, never for a number or a design detail.

1. Cite only VERIFIED entries, with the metadata in `verified_refs.bib`.
2. Attribute a number, a quotation or a design detail to a source only if this file quotes it.
3. Section 7 lists where the approved plan or the verdict says more than a source supports. Fix the wording in the
   paper; do not carry the debate's phrasing over.
4. This pass checked citations. It did not search for further prior art, so every "to our knowledge" still rests on
   the scouts' non-exhaustive search. A source named in the debate files but absent here is not citable yet.
   **Superseded in part on 2026-10-06:** a prior-art search was run, and it narrows section 2's claims (section 9).

Method: Crossref REST API for DOIs; `arxiv.org/abs/<id>` metadata for arXiv IDs (the arXiv API answered 429 or 503
for all but one ID); open PDFs or arXiv HTML for full text. The ACM Digital Library returned 403, so ACM papers were
read from arXiv or author-hosted copies where one exists.

## 2. Positioning

No new algorithm is claimed (verdict M2). The lists are the verdict's, tied here to verified sources.

**Claimed, worded "we measure" and "to our knowledge"**

1. *A per-link bytes model* (launch constant, bytes over PCIe, bytes over HBM), calibrated inside the binary, for
   embedding-shaped scoring in FP32 and int8. Nearest: `wilkinson2024offload` reports empirical thresholds and
   prefers an empirical benchmark to analytical models; `gregg2011where` gives a taxonomy, not a model.
2. *Certified versus empirical rescoring-window width* on real 1,536-d embeddings as a function of the error bound.
   Nearest: `weber1998vafile` (filter selectivity on uniform synthetic data), `gao2025extrabitq` (recall against
   bits on this same dataset), `das2026gpuretrieval` (recall against over-fetch depth for one format pair).
3. *The SZ-family result at lossy ε, with its mechanism.* Nearest: `xiao2026spherical`, at zero error only.

Framing: the top-K set as a quantity of interest under a pointwise bound, "in the sense of" `jiao2022qoi`, which
covers weighted sums (a dot-product score is one) but not rankings.

**Labelled replication or confirmation**

- No streamed crossover at Q = 1 against a full-socket CPU: consistent with `wilkinson2024offload`, extended to an
  H100, an N × 1,536 shape and int8. "Replicates" needs those qualifiers (P1).
- Standard compressors and SZ3 near 1.1× on embeddings at zero error: `xiao2026spherical`. Recall against bits on
  OpenAI-1536 vectors: `gao2025extrabitq`. Exact GPU search as a GEMM plus selection: `johnson2021billion`.

**Credited, never claimed**

- Scan quantized approximations, bound each candidate, refine survivors exactly: `weber1998vafile`; for inner
  products with integer approximations: `li2017fexipro`; on CPU-GPU systems: `xiang2019ipr`, `xiang2021gaips`.
- Re-ranking decided by an error bound: `gao2024rabitq`, which itself says the idea "is not new". Reduced-precision
  full scan, then exact re-rank of an oversampled set, in production: `das2026gpuretrieval`.
- Data location, transfer cost, offload threshold: `gregg2011where`, `wilkinson2024offload`. A tuned CPU baseline:
  `lee2010debunking`. The 2ε-interval quantizer with an exception path: `tao2017sz`. Tree and warp-shuffle
  reductions: `harrisNDreduction`, `luitjens2014reductions`.
- That an approximate index returns fewer than all of the true neighbours: the definition of recall in
  `malkov2020hnsw`, and pgvector's own documentation (section 8). A plain full-precision scan returns the exact
  top K as well, so the exactness of the answer is not a contribution of this project.

## 3. Closest prior work

| Work | What they did | What this paper does differently | Cite them for |
|---|---|---|---|
| `wilkinson2024offload` | GPU-BLOB benchmark. Empirical offload thresholds for S/D GEMM and GEMV under Transfer-Once, Transfer-Always and unified shared memory; 1 to 128 iterations; dimensions 1 to 4,096; one socket against one GPU on Xeon 8468 + Intel Max 1550, EPYC 7A53 + MI250X, and GH200 | One H100 over PCIe; N × 1,536 with N far outside their grid; int8 as well as FP32; a calibrated model beside the measurement; top-K fidelity | Threshold definition, transfer modes, the GEMV result at one iteration |
| `das2026gpuretrieval` | LinkedIn production path on H200: FP8 flat scan of the GPU-resident corpus, top-M with M = rK (K = 1,000, r = 8), host gathers FP16 vectors from RAM, GPU re-ranks. Vectors are 256-d × 3 slots. Reports recall against M and latency against re-rank depth | A deterministic bound that certifies the window; int8 uniform code; public 1,536-d vectors; a CPU baseline and per-phase timing; one query | Existence and scale of coarse-then-exact on GPU; r = 8; host-side gather |
| `weber1998vafile` | VA-file: scan b-bit cell approximations, compute lower and upper distance bounds, filter, visit exact vectors in bound order | Inner product on unit-norm text embeddings; uniform 2ε bins; on a GPU; window width measured on real data | The filter-and-refine method |
| `li2017fexipro` | Exact top-k inner product by sequential scan: SVD ordering, integer-approximation upper bounds, a monotonicity transform. CPU, recommender vectors | No incremental pruning inside a vector; one reduced scan, then a rescoring window; GPU | Integer bounds for exact inner-product top-k |
| `xiang2019ipr`, `xiang2021gaips` | 2019: exact inner-product retrieval on CPU-GPU, d = 50, with transfer reduction and Cauchy-Schwarz early termination. 2021 (abstract only): GPU inner-product search with norm, residue and hash pruning, compared with FAISS at equal recall | A quantization-error bound, not a norm bound (on unit-norm vectors a norm bound is the same for every candidate: our observation, not theirs) | Prior GPU work on pruned inner-product retrieval |
| `gao2024rabitq`, `gao2025extrabitq` | Randomized codes with a probabilistic error bound; re-rank only vectors the bound cannot exclude. 2025: B bits per dimension; recall against bits on six datasets, one of them this project's. CPU, IVF | A worst-case bound for a plain uniform code; the count of rescored vectors as the measured quantity; GPU flat scan | Bound-driven re-ranking; published recall against bits |
| `xiao2026spherical` | Near-lossless coding of unit-norm embeddings. Baseline table at zero error: gzip, zstd and SZ3 1.08×, fpzip 1.10×, zfp 1.01×, byte-shuffle + zstd 1.20× | A lossy ε sweep on 1M OpenAI vectors with the mechanism; scoring in the compressed domain | Zero-error ratios of standard and scientific compressors on embeddings |
| `jiao2022qoi` | Derives pointwise bounds that guarantee error bounds on polynomials, logarithms, weighted sums and isosurfaces of the data | The preserved quantity is a top-K set of weighted sums, restored by rescoring instead of by tightening ε | The quantity-of-interest framing |

## 4. Shortlist for the paper

Priority order: cut from the bottom. Slot 18 (the AI system) and entry 10 (the dataset) are not cuttable.

| # | Key | Short citation | Cited for | Status |
|---|---|---|---|---|
| 1 | `wilkinson2024offload` | Wilkinson et al., SC24-W (PMBS), 2024 | Offload-threshold definition, transfer modes, GEMV result at one iteration | VERIFIED [F] |
| 2 | `das2026gpuretrieval` | Das et al., arXiv:2608.28968, 2026 | Production FP8 scan then FP16 re-rank on H200 | VERIFIED [F] |
| 3 | `weber1998vafile` | Weber, Schek, Blott, VLDB 1998 | Scan quantized approximations, bound, filter, then refine exactly | VERIFIED [F] |
| 4 | `li2017fexipro` | Li et al., SIGMOD 2017 | Integer-approximation upper bounds for exact top-k inner product | VERIFIED [F] |
| 5 | `tao2017sz` | Tao et al., IPDPS 2017 | SZ error-controlled quantization: 2ε intervals plus unpredictable-data path | VERIFIED [F] |
| 6 | `yu2022szx` | Yu et al., HPDC 2022 | Instructor's SZx: error-bounded compression from lightweight operations | VERIFIED [A] |
| 7 | `jiao2022qoi` | Jiao et al., PVLDB 16(4), 2022 | Pointwise bounds chosen to preserve a downstream quantity of interest | VERIFIED [F] |
| 8 | `xiao2026spherical` | Xiao, arXiv:2602.00079, 2026 | SZ3 and general compressors gain at most 1.10× at zero error | VERIFIED [F] |
| 9 | `gao2024rabitq` | Gao and Long, Proc. ACM Manag. Data 2(3), 2024 | Error-bound-driven re-ranking; states the idea is not new | VERIFIED [F] |
| 10 | `qdrant2024dbpedia` | Qdrant, Hugging Face dataset, 2024 | The 1M-vector, 1,536-d text-embedding-3-large dataset | VERIFIED [F] |
| 11 | `johnson2021billion` | Johnson, Douze, Jégou, IEEE Trans. Big Data 7(3), 2021 | GPU exact search as cuBLAS GEMM plus k-selection | VERIFIED [F] |
| 12 | `gregg2011where` | Gregg and Hazelwood, ISPASS 2011 | State where data resides; transfers add 2 to 50× | VERIFIED [A] |
| 13 | `lee2010debunking` | Lee et al., ISCA 2010 | Optimized CPU baseline shrinks the GPU advantage to 2.5× average | VERIFIED [A] |
| 14 | `hoefler2015scientific` | Hoefler and Belli, SC 2015 | Medians, nonparametric intervals, absolute base-case times, no normality assumption | VERIFIED [F] |
| 15 | `quinn2025accelerating` | Quinn et al., ASPLOS 2025 | Exact retrieval can lower end-to-end RAG time | VERIFIED [A] |
| 16 | `huang2024gzccl` | Huang et al., ICS 2024 | Instructor's line: error-bounded compression inside GPU-aware MPI collectives | VERIFIED [A] |
| 17 | `luitjens2014reductions` | Luitjens, NVIDIA Technical Blog, 2014 | Warp-shuffle reduction replacing the shared-memory tree | VERIFIED [F] |
| 18 | *(reserved)* | AI-system citation required by the syllabus | Author supplies the model and version string | not written |

Column fit, from a test compile (IEEEtran conference class, a page holding only the list): with full author lists
the 18 entries overrun one column by about ten lines; with IEEEtran's forced "et al." control (at most three names,
show one) they fill it exactly. The paper's list will not start at a column top, so expect to cut one to three.

## 5. Bench

Swap-in order; each has a BibTeX entry.

| # | Key | Short citation | Cited for | Status |
|---|---|---|---|---|
| B1 | `gao2025extrabitq` | Gao et al., Proc. ACM Manag. Data 3(3), 2025 | Recall against bits already published on this same dataset | VERIFIED [F] |
| B2 | `di2016sz` | Di and Cappello, IPDPS 2016 | Origin of SZ (curve-fitting prediction; not the 2ε quantizer) | VERIFIED [A] |
| B3 | `liang2023sz3` | Liang et al., IEEE Trans. Big Data 9(2), 2023 | The SZ3 framework, if the offline comparator is run | VERIFIED [A] |
| B4 | `zhang2023fzgpu` | Zhang et al., HPDC 2023 | Instructor's GPU pipeline: quantization, bitshuffle, fast encoding | VERIFIED [A] |
| B5 | `di2019pwrel` | Di et al., IEEE TPDS 30(2), 2019 | Pointwise-relative error bounds, if FP16 is presented that way | VERIFIED [A] |
| B6 | `lewis2020rag` | Lewis et al., arXiv:2005.11401 (NeurIPS 2020) | Canonical definition of retrieval-augmented generation | VERIFIED [A]; [F] for the opening paragraph of its Section 3 (section 14) |
| B7 | `harrisNDreduction` | Harris, NVIDIA slide deck, undated | Shared-memory tree reduction and its optimization ladder | VERIFIED [F] |
| B8 | `xiang2019ipr` | Xiang, Tang, Yang, SIGIR 2019 | Exact inner-product retrieval on CPU-GPU with norm-bound pruning | VERIFIED [F] |
| B9 | `xiang2021gaips` | Xiang et al., SIGIR 2021 | GPU inner-product search with bound-based pruning | VERIFIED [A]; body not read |
| B10 | `hofmann2017kahan` | Hofmann et al., Concurrency Computat. 29(9), 2017 | SIMD dot product saturates memory bandwidth at few cores | VERIFIED [F] |
| B11 | `williams2009roofline` | Williams, Waterman, Patterson, CACM 52(4), 2009 | Bandwidth-bound regime behind the bytes model | VERIFIED [M] |
| B12 | `higham1993summation` | Higham, SIAM J. Sci. Comput. 14(4), 1993 | Summation order changes rounding error; basis for the tolerance | VERIFIED [A] |

## 6. Annotated bibliography by theme

Shortlist and bench entries only. Quotations are verbatim from the source named in the entry.

### Retrieval and exact scoring

- **`lewis2020rag`** P. Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks,"
  arXiv:2005.11401 ("Accepted at NeurIPS 2020" per the arXiv record). VERIFIED [A]; raised to [F] for the opening
  paragraph of its Section 3 on 2026-11-19 (section 14). A seq2seq generator with "a
  dense vector index of Wikipedia, accessed with a pre-trained neural retriever." *Relation:* defines the pipeline.
- **`quinn2025accelerating`** D. Quinn et al., "Accelerating Retrieval-Augmented Generation," ASPLOS '25, pp. 15-32,
  doi:10.1145/3669940.3707264. VERIFIED [A], via arXiv:2412.15246. "an exact retrieval model can send a smaller but
  more accurate list of documents to the generative model"; proposes a CXL near-memory device for exact search.
  *Relation:* why exact scoring matters. Quote no speedup: the preprint's abstract and conclusion disagree.
- **`das2026gpuretrieval`** D. Das et al. (21 authors), "Efficient GPU Retrieval for Semantic Search,"
  arXiv:2608.28968, 29 Aug 2026. VERIFIED [F] (arXiv HTML v1). Section 6: shards "served by one or more single-GPU
  H200 replicas"; FP8 stage-1 matrices in GPU memory, FP16 slots in host RAM; "M = rK (K = 1000, r = 8, with
  M = 8000)"; "Candidate IDs return to host for slot gathering, and only the M-candidate FP16 tensor is transferred
  back to GPU." *Relation:* the production counterpart of the two-stage arm. Caveats in P5.

### Filter-and-refine with bounds

- **`weber1998vafile`** R. Weber, H.-J. Schek, S. Blott, "A Quantitative Analysis and Performance Study for
  Similarity-Search Methods in High-Dimensional Spaces," Proc. 24th VLDB Conference, New York, 1998, pp. 194-205,
  https://www.vldb.org/conf/1998/p194.pdf. VERIFIED [F]. "Nearest neighbor queries are performed by scanning the
  entire approximation file, and by excluding the vast majority of vectors from the search (filtering step) based
  only on these approximations"; survivors get exact distances in bound order. *Relation:* this is the method.
- **`li2017fexipro`** H. Li et al., "FEXIPRO: Fast and Exact Inner Product Retrieval in Recommender Systems," SIGMOD
  2017, pp. 835-850, doi:10.1145/3035918.3064009. VERIFIED [F] (author-hosted PDF). "we construct an integer
  approximation version of P, which can be used to compute fast upper bounds for the inner products that can prune
  item vectors." *Relation:* integer codes with a provable bound for exact top-k, on a CPU.
- **`gao2024rabitq`** J. Gao, C. Long, "RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound
  for Approximate Nearest Neighbor Search," Proc. ACM Manag. Data 2(3), 2024, doi:10.1145/3654970. VERIFIED [F]
  (arXiv:2405.12497). Probabilistic bound: "we decide the data vectors to be reranked based on the error bound
  without tuning hyper-parameters," and "the idea of re-ranking based on a bound is not new." *Relation:*
  bound-driven re-ranking in current ANN work; ours is a deterministic bound on a uniform code.
- **`xiang2019ipr`** L. Xiang, B. Tang, C. Yang, "Accelerating Exact Inner Product Retrieval by CPU-GPU Systems,"
  SIGIR 2019, pp. 1277-1280, doi:10.1145/3331184.3331376. VERIFIED [F] (author-hosted PDF). Four recommender
  datasets at d = 50, Titan Xp; "exploiting Cauchy-Schwarz inequality for early termination." *Relation:* exact
  inner-product retrieval on a GPU with pruning exists; it uses norm bounds, not quantization bounds.
- **`xiang2021gaips`** L. Xiang et al., "GAIPS: Accelerating Maximum Inner Product Search with GPU," SIGIR 2021,
  pp. 1920-1924, doi:10.1145/3404835.3462997. VERIFIED [A]: abstract read from the OpenAlex and Semantic Scholar
  copies, body not read. "norm-based, residue-based and hash-based pruning"; faster than FAISS "at the same recall".
  *Relation:* bound-based pruning on a GPU; exact verification is not stated (P7).

### GPU exact search

- **`johnson2021billion`** J. Johnson, M. Douze, H. Jégou, "Billion-Scale Similarity Search with GPUs," IEEE Trans.
  Big Data 7(3):535-547, 2021, doi:10.1109/TBDATA.2019.2921572. VERIFIED [F] (arXiv:1702.08734). "We use optimized
  GEMM routines in the cuBLAS library," then a fused k-selection kernel; the problem "is tiled over the batch of
  queries." *Relation:* the standard formulation; a hand-written scan is not the point of comparison.

### CPU-versus-GPU methodology and offload

- **`wilkinson2024offload`** F. Wilkinson et al., "Assessing the GPU Offload Threshold of GEMM and GEMV Kernels on
  Modern Heterogeneous HPC Systems," SC24-W, pp. 1481-1495, doi:10.1109/SCW63240.2024.00188; PMBS24 per a co-author's
  publication page. VERIFIED [F]. Square GEMV: "At one iteration, and all iterations for Transfer-Always ... no
  offload thresholds are produced." Non-square GEMV on the Xeon + Intel GPU system "are never worth offloading to
  the GPU." *Relation:* the closest methodology; H2 asks its question on other hardware, shape and number format.
- **`gregg2011where`** C. Gregg, K. Hazelwood, "Where is the data? Why you cannot debate CPU vs. GPU performance
  without the answer," ISPASS 2011, pp. 134-144, doi:10.1109/ISPASS.2011.5762730. VERIFIED [A]. "when memory
  transfer times are included, it can easily take between 2 to 50× longer to run a kernel than the GPU processing
  time alone." *Relation:* why kernel-only, device-resident and streamed scopes are reported separately.
- **`lee2010debunking`** V. W. Lee et al., "Debunking the 100X GPU vs. CPU myth: an evaluation of throughput
  computing on CPU and GPU," ISCA 2010, pp. 451-460, doi:10.1145/1815961.1816021. VERIFIED [A]. With both sides
  optimized the gap "narrows to only 2.5x on average." *Relation:* why the denominator is the SIMD + OpenMP arm.
- **`hofmann2017kahan`** J. Hofmann et al., "Performance analysis of the Kahan-enhanced scalar product on current
  multi-core and many-core processors," Concurrency Computat.: Pract. Exper. 29(9), e3921, doi:10.1002/cpe.3921.
  VERIFIED [F] (arXiv:1604.01890). A vectorized scalar product "quickly saturates the memory bandwidth of modern
  multi-core CPUs when the data is in memory" (3 cores per memory domain predicted on a Haswell-EP). *Relation:*
  the CPU dot product is bandwidth-bound for floating-point data; nothing on int8 or Sapphire Rapids.

### Error-bounded lossy compression and compression of embeddings

- **`tao2017sz`** D. Tao et al., "Significantly Improving Lossy Compression for Scientific Data Sets Based on
  Multidimensional Prediction and Error-Controlled Quantization," IPDPS 2017, pp. 1129-1139,
  doi:10.1109/IPDPS.2017.115. VERIFIED [F] (arXiv:1706.03791). Each predicted value is expanded "to form an interval
  with the length of twice the error bound"; values outside are "unpredictable data." *Relation:* the quantizer.
- **`di2016sz`** S. Di, F. Cappello, "Fast Error-Bounded Lossy HPC Data Compression with SZ," IPDPS 2016,
  pp. 730-739, doi:10.1109/IPDPS.2016.11. VERIFIED [A]. Prediction by "bestfit selection of curve fitting models";
  the rest by "binary representation analysis." *Relation:* the origin of SZ; it has no 2ε-interval quantizer.
- **`liang2023sz3`** X. Liang et al., "SZ3: A Modular Framework for Composing Prediction-Based Error-Bounded Lossy
  Compressors," IEEE Trans. Big Data 9(2):485-498, 2023, doi:10.1109/TBDATA.2022.3201176. VERIFIED [A]. Compression
  modules are composed per dataset. *Relation:* the library the offline comparator would run; the one Xiao tested.
- **`yu2022szx`** X. Yu et al., "Ultrafast Error-bounded Lossy Compression for Scientific Datasets," HPDC 2022,
  pp. 159-171, doi:10.1145/3502181.3531473. VERIFIED [A]. Xiaodong Yu is first author. SZx uses "only lightweight
  operations such as bitwise and addition/subtraction operations." *Relation:* the grader's case for cheap coding.
- **`zhang2023fzgpu`** B. Zhang et al., "FZ-GPU: A Fast and High-Ratio Lossy Compressor for Scientific Computing
  Applications on GPUs," HPDC 2023, pp. 129-142, doi:10.1145/3588195.3592994. VERIFIED [A]. Yu is fourth author.
  "fully parallelized quantization, bitshuffle, and our newly designed fast encoding." *Relation:* the bitshuffle
  control in the offline study.
- **`huang2024gzccl`** J. Huang et al., "gZCCL: Compression-Accelerated Collective Communication Framework for GPU
  Clusters," ICS 2024, pp. 437-448, doi:10.1145/3650200.3656636. VERIFIED [A]. Yu is third author. Compressed
  Allreduce and Scatter "with an accuracy-aware design to control error propagation," on up to 512 A100 GPUs.
  *Relation:* the bytes-per-link argument at cluster scale; the bridge to the final's multi-node work.
- **`di2019pwrel`** S. Di et al., "Efficient Lossy Compression for Scientific Data Based on Pointwise Relative Error
  Bound," IEEE TPDS 30(2):331-345, 2019, doi:10.1109/TPDS.2018.2859932. VERIFIED [A]. A bound where "the smaller the
  data value, the smaller the compression error to tolerate." *Relation:* cite if FP16 is called pointwise-relative.
- **`jiao2022qoi`** P. Jiao et al., "Toward Quantity-of-Interest Preserving Lossy Compression for Scientific Data,"
  PVLDB 16(4):697-710, 2022, doi:10.14778/3574245.3574255. VERIFIED [F]. QoIs are "the outcomes of the underlying
  analytics, derived statistics from raw data"; four families: polynomials, logarithmic mappings, weighted sums,
  isolines and isosurfaces. *Relation:* the vocabulary for a bound chosen for a downstream quantity (P4).
- **`xiao2026spherical`** H. Xiao, "Embedding Compression via Spherical Coordinates," arXiv:2602.00079 (accepted at
  the ICLR 2026 GRaM workshop per the arXiv record). VERIFIED [F] (arXiv HTML). Table 2, 7,600 jina-embeddings-v4
  vectors at 2,048 dimensions, each baseline row at zero error: SZ3 1.08×, zstd -19 1.08×, fpzip 1.10×, zfp 1.01×,
  ZipNN-style baseline 1.20×. *Relation:* the published zero-error baseline; no lossy ε sweep, no SZx row (P2).

### Embedding quantization and fidelity metrics

- **`gao2025extrabitq`** J. Gao et al., "Practical and Asymptotically Optimal Quantization of High-Dimensional
  Vectors in Euclidean Space for Approximate Nearest Neighbor Search," Proc. ACM Manag. Data 3(3), 2025,
  doi:10.1145/3725413. VERIFIED [F] (arXiv:2409.09913 v1; ACM version not opened). Six datasets, one of them this
  project's ("OpenAI-1536"), 1,000 held-out vectors as queries, uniform scalar quantization among the baselines;
  CPU, IVF. "We find that 4-bit, 5-bit and 7-bit quantization suffices to produce over 90%, 95% and 99% recall on
  all the tested datasets respectively without re-ranking." *Relation:* the offline bit rungs replicate this.

### Performance models, reductions and floating-point summation

- **`williams2009roofline`** S. Williams, A. Waterman, D. Patterson, "Roofline: an insightful visual performance
  model for multicore architectures," CACM 52(4):65-76, 2009, doi:10.1145/1498765.1498785. VERIFIED [M].
  *Relation:* the bytes model is this model's memory-bound side plus a launch constant. Cite for lineage only.
- **`luitjens2014reductions`** J. Luitjens, "Faster Parallel Reductions on Kepler," NVIDIA Technical Blog, 13 Feb
  2014, https://developer.nvidia.com/blog/faster-parallel-reductions-kepler/. VERIFIED [F]. "Shuffle replaces a
  multi-instruction shared memory sequence with a single instruction, increasing effective bandwidth and decreasing
  latency." Measured on a Tesla K20X. *Relation:* the reduction `gpu_warp` uses.
- **`harrisNDreduction`** M. Harris, "Optimizing Parallel Reduction in CUDA," NVIDIA Developer Technology slides,
  https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf. VERIFIED [F]; the deck carries no date.
  Seven kernels for a 4M-element integer reduction, 8.054 ms down to 0.268 ms (30.04×), with a per-step table.
  *Relation:* the 6×256 arm's tree is its sequential-addressing kernel; the table is the ablation table's model.
- **`higham1993summation`** N. J. Higham, "The Accuracy of Floating Point Summation," SIAM J. Sci. Comput.
  14(4):783-799, 1993, doi:10.1137/0914050. VERIFIED [A]. Five summation methods; "No one method is uniformly more
  accurate than the others." *Relation:* why validation uses a derived tolerance against an FP64 oracle.

### Measurement methodology

- **`hoefler2015scientific`** T. Hoefler, R. Belli, "Scientific benchmarking of parallel computing systems: twelve
  ways to tell the masses when reporting performance results," SC '15, doi:10.1145/2807591.2807644. VERIFIED [F]
  (author-hosted PDF). Rule 1: report "the absolute execution performance of the base case." Rule 5: "For
  nondeterministic data, report confidence intervals of the measurement." Rule 6: "Do not assume normality." Also
  describes rank-based confidence intervals of the median. *Relation:* the source for the paper's statistics.

### Data

- **`qdrant2024dbpedia`** Qdrant, "dbpedia-entities-openai3-text-embedding-3-large-1536-1M," Hugging Face dataset,
  created Feb 2024, MIT license. VERIFIED [F] (card and datasets-server record). 1,000,000 rows; the embedding column
  is a float64 sequence; download 9,551,862,565 bytes; text-embedding-3-large at 1,536 dimensions; "generated from
  the first 1M entries of" BeIR/dbpedia-entity. *Relation:* the offline corpus; `gao2025extrabitq` uses it too.

## 7. Findings from the verification pass

62 records checked: **60 VERIFIED, 1 MISMATCH, 1 UNVERIFIED**. All 17 shortlist and 12 bench records are VERIFIED.
The records are the smaller problem: eight statements the debate made about sources say more than the source does
(P1 to P8), and four facts about verified records stay open (7.2).

### 7.1 Where the approved plan or the verdict outruns the source

- **P1. H2 "replicates Wilkinson et al."** (plan, hypothesis table; verdict M1, M2). Their grid stops at dimension
  4,096, in FP32 and FP64, on Intel Max 1550, AMD MI250X and GH200: no NVIDIA discrete GPU, no shape near
  N × 1,536. They also warn that "the absence of an offload threshold does not equate to the CPU outperforming the
  GPU for all problem sizes," and at one iteration found "a considerable range of problem sizes where the GPU does
  outperform the CPU." On the EPYC system the CPU side was in effect single-threaded ("AOCL not parallelizing GEMV
  operations"). *Correction:* "consistent with, and extending." H2's "never beats" is stronger than the source.
- **P2. "else cite Xiao"** (plan: "SZ3/SZx at matched ε if they build within an hour (else cite Xiao)", and the cut
  order). Xiao's SZ3 row reports maximum error 0, and the text says "we compare against lossless baselines." It is
  a zero-error ratio on 7,600 jina-v4 vectors, settings unstated, with no SZx row. *Correction:* it cannot stand in
  for a matched-ε measurement. If the builds are cut, H5's clause "SZ3/SZx < 6×" is reported as not tested; no
  source checked here supports or contradicts it.
- **P3. The "SZ quantizer" citation** (plan, data reduction; file 22 lists "Di and Cappello (SZ)" among fifteen
  survivors). The 2ε-interval quantizer with an unpredictable-data path is `tao2017sz`; the 2016 abstract describes
  curve fitting. *Correction:* cite `tao2017sz`.
- **P4. "top-K as the preserved quantity of interest of an error-bounded code (Jiao et al., PVLDB 16(4))"** (verdict
  M2). Jiao et al. treat polynomials, logarithms, weighted sums and isosurfaces, not rankings, and they tighten the
  pointwise bound to bound the QoI error; this paper fixes the bound and rescores. *Correction:* "in the sense of,"
  and say the top-K extension is ours.
- **P5. Das et al.** (plan, positioning; verdict M3, M6; file 22). The disputed body details are all present: H200,
  K = 1,000, r = 8, M = 8,000, FP16 in host RAM, host-side gather (quoted in section 6). No CPU scoring baseline and
  no per-link transfer timing appear. Three statements are wrong or incomplete.
  (a) File 22: Das "reports no r sweep." Table 2 gives candidate recall at M = 1,000 to 8,000, and Appendix E sweeps
  re-rank depth 2,000 to 20,000 with latency and maximum QPS under a P95 target. Recall against window depth and
  "the widest window inside a latency budget" (plan) are thus already published, for one format pair.
  (b) Verdict M6: "largest 8,000 in Das et al." The deployed depth is 8,000; the benchmark goes to 20,000.
  (c) The vectors are 256-d × 3 slots with a 512-d control, FP8 is a floating-point format, and stage 2 applies a
  multi-slot scorer that differs from stage 1, which Das calls "an empirically high-recall candidate generator, not
  a recall-preserving bound for the final multi-slot maximum."
- **P6. "KBLAS once beat cuBLAS GEMV by 50 to 60%"** (verdict M5; file 22). The abstract says that for general
  matrices KBLAS "is very competitive with existing state-of-the-art kernels"; the "up to 50% and 60% speedup
  against the best competitor" is for symmetric and Hermitian matrices. *Correction:* drop the figure.
- **P7. GAIPS as "graph-based approximate search"** (file 32). The abstract describes bound and norm pruning, with
  no graph: "a query can usually find a good lower bound of its maximum inner product in some large norm items."
  Bound-based pruning of inner-product search on a GPU has therefore existed since 2021. *Consequence:* scope
  priority statements to deterministic quantization-error bounds on text embeddings; never "first GPU
  filter-and-refine."
- **P8. VA-file selectivity** (verdict M2: "less than 0.1% of the vectors remain"). The source reads "less than
  0.1% (=500) of the vectors remain after this filtering step," for uniformly distributed synthetic data, d = 50,
  k = 10, 6 bits per dimension, Euclidean distance. It is no evidence about window width on embeddings.

Smaller points. The "super-lightweight operations" quotation is the arXiv v1 wording of SZx (which names the
framework UFZ); the HPDC abstract says "lightweight operations." For the window figure's production marks, only
r = 8 (Das) was checked; the Qdrant, Elasticsearch and Hugging Face oversampling figures were not. The dataset's
decoded size is 12,869,267,000 bytes in the datasets-server record and 12,679,725,776 in the card.

### 7.2 MISMATCH, UNVERIFIED and open facts

- **Resolved from the verdict's unconfirmed list.** Das et al. body details: confirmed (P5). Kuffo et al.: resolves
  as "Semantic Recall for Vector Search," SIGIR '26, pp. 3907-3912, doi:10.1145/3805712.3809894. Di et al. (TPDS)
  and Liang et al. (CLUSTER 2018, pp. 179-189, "An Efficient Transformation Scheme for Lossy Data Compression with
  Point-Wise Relative Error Bound") both resolve and match.
- **Open fact, ZCCL venue.** None found: Crossref and OpenAlex hold only the preprint (arXiv:2502.18554, Huang et
  al., Yu third author) and the arXiv record has no journal reference. Cite as a preprint or not at all.
- **MISMATCH, arXiv:2607.11368.** Scout: "Decomposing Runtime, Kernel, and Quantization Speedups via a Matched FP16
  Intermediate." The source adds ": A Hardware-Conditioned Case Study on Four NVIDIA RTX A5000 GPUs" (W. Han,
  L. Qu). It is an LLM-serving study and the paper does not need it.
- **UNVERIFIED, cuVS brute-force documentation.** The scout's URL redirects to a 404, so "supports float32 and
  float16" is unconfirmed. The cuVS refine page does resolve (7.3).
- **Open fact, GAIPS.** Body not read (ACM 403, no open copy). Whether pruning is followed by exact verification is
  unknown; "at the same recall" suggests an approximate method.
- **Open fact, Harris deck.** No date on the slides; the PDF metadata says 2010-03-18. Do not print a year.
- **Open fact, versions of record.** RaBitQ, Extended RaBitQ, Quinn, Tao, Johnson and Hofmann were read as arXiv
  preprints; FEXIPRO, Xiang et al. and Hoefler-Belli as author-hosted PDFs. Check a quotation against the
  publisher's version before printing it.
- **Not checked at all.** McCalpin's Sapphire Rapids slides, the OpenAI embeddings guide, the Qdrant, Elasticsearch
  and Weaviate documentation, the Hugging Face quantization blog post, Harris's 2012 transfer blog post, and the
  remaining entries of files 02 and 03. None may be cited from this file. (The pgvector README was opened on
  2026-10-05; see section 8.)

### 7.3 Other records checked (not on the shortlist or bench)

| arXiv ID | Title at source | First author | Status |
|---|---|---|---|
| 2608.15764 | Concurrency Response of Plain Global Loads on the NVIDIA H100 | S. Manjunath | VERIFIED [A] |
| 2608.08751 | InSituANN: Revisiting IVF for PCIe-Efficient Billion-Scale Vector Search | Y. Xu | VERIFIED [A] |
| 2602.16719 | GPU-Accelerated Algorithms for Graph Vector Search: Taxonomy, Empirical Study, and Research Directions | Y. Liu | VERIFIED [A] |
| 2609.00364 | Closed Forms and Synthetic Twins: Predicting Approximate Nearest Neighbor Recall from Embedding Statistics | S. Herman | VERIFIED [A] |
| 2602.23999 | GPU-Native Approximate Nearest Neighbor Search with IVF-RaBitQ: Fast Index Build and Search | J. Shi | VERIFIED [A] |
| 2505.00105 | Optimization of embeddings storage for RAG systems using quantization and dimensionality reduction techniques | N. Huerga-Pérez | VERIFIED [A] |
| 2510.19340 | CoRECT: A Framework for Evaluating Embedding Compression Techniques at Scale | L. Caspari | VERIFIED [F] |
| 2608.26912 | TOPIQ: Statistical Error Propagation for Quantity-of-Interest Prediction under Lossy Compression | Y. Liu | VERIFIED [A] |
| 2502.18554 | ZCCL: Significantly Improving Collective Communication With Error-Bounded Lossy Compression | J. Huang | VERIFIED [A] |

VERIFIED [A]: Douze et al., "The Faiss Library," IEEE Trans. Big Data 12(2):346-361, 2026
(10.1109/TBDATA.2025.3618474); Kalibera and Jones, ISMM 2013 (10.1145/2464157.2464160); Liang et al., CLUSTER 2018;
Kuffo et al., SIGIR 2026; Abdelfattah et al., KBLAS, ACM TOMS 42(3), 2016 (10.1145/2818311; see P6); Feng et al.,
SC24 (10.1109/SC41406.2024.00095, arXiv:2407.04272: the venue the scout marked unverified is confirmed).

VERIFIED [M], each by the DOI given in files 02 and 03: Garcia 2008 and 2010; Karpukhin 2020; Malkov and Yashunin
2020 (raised to [F] for its introduction on 2026-10-05, section 8); Jégou 2011 (ICASSP); cuSZ 2020; Di 2025 (survey); Milvus 2021; van Werkhoven 2014; Yu 2015 (SC); Reimers and
Gurevych 2019; Yang 2020; CAGRA 2024; Steck 2024. VERIFIED pages [F]: the NVIDIA cuVS "Refine" API reference;
Whitehead and Fit-Florea, "Precision & Performance: Floating Point and IEEE 754 Compliance for NVIDIA GPUs."

## 8. Index recall check (2026-10-05)

A separate pass, made because the author asked whether "the pipeline returns the exact top 10 with a guarantee,
while approximate indexes miss true neighbours" can be claimed as a novel contribution. Hypothesis H8
(`../spec/midterm_predictions.md`) and spec v3 §25 rest on this section. Method as in section 1; raw files were
fetched on 2026-10-05.

**Verdict: not novel, and not to be claimed.**

1. Recall below 1 is the definition of approximate search (`malkov2020hnsw`), and pgvector's documentation says it
   of its own indexes.
2. An exact top k from a quantized scan with a deterministic bound is `weber1998vafile` and `li2017fexipro`
   (section 6). Verdict M2 had already dropped the certified window as a method claim.
3. Recall against search effort on one million 1,536-dimension OpenAI embeddings is public in benchmark posts (Katz,
   below), and recall against bits on this project's own dataset is `gao2025extrabitq`.

**Not found** (a bounded web search, not a novelty search): index recall at library-default parameters on
`text-embedding-3-large` at 1,536 dimensions; index recall set beside a deterministic certificate on one corpus and
one query set. Either would be a measurement on one dataset. It is context for claimed item 2 of section 2 and
supports no new claim.

**Opened at source in this pass**

- **`malkov2020hnsw`** Yu. A. Malkov, D. A. Yashunin, "Efficient and Robust Approximate Nearest Neighbor Search Using
  Hierarchical Navigable Small World Graphs," IEEE Trans. Pattern Anal. Mach. Intell. 42(4):824-836, 2020,
  doi:10.1109/TPAMI.2018.2889473. VERIFIED [F] for its introduction only (record from Crossref; page 1 of the
  arXiv:1603.09320 PDF, the version of 14 Aug 2018; the rest of the body was not read). Approximate search "relaxes
  the condition of the exact search by allowing a small number of errors. The quality of an inexact search (the
  recall) is defined as the ratio between the number of found true nearest neighbors and K." *Relation:* that an
  index misses some true neighbours is its stated trade-off. Cite for the definition, never for a recall number.
- **pgvector README** (no BibTeX entry; a footnote if it is used). pgvector project, `README.md` at tag v0.8.7,
  https://github.com/pgvector/pgvector/blob/v0.8.7/README.md. VERIFIED [F] (raw file, 42,305 bytes, sha256
  beginning `19cebadeeb8d3181`). "By default, pgvector performs exact nearest neighbor search, which provides
  perfect recall." "You can add an index to use approximate nearest neighbor search, which trades some recall for
  speed. Unlike typical indexes, you will see different results for queries after adding an approximate index."
  HNSW: "`m` - the max number of connections per layer (16 by default)"; "`ef_construction` - the size of the
  dynamic candidate list for constructing the graph (64 by default)"; "Specify the size of the dynamic candidate
  list for search (40 by default)". IVFFlat: "a good place to start is `rows / 1000` for up to 1M rows and
  `sqrt(rows)` for over 1M rows"; probes: "a good place to start is `sqrt(lists)`"; "Specify the number of probes
  (1 by default)". The constants in the source at the same tag agree: `HNSW_DEFAULT_M 16`,
  `HNSW_DEFAULT_EF_CONSTRUCTION 64`, `HNSW_DEFAULT_EF_SEARCH 40` (`src/hnsw.h`); `IVFFLAT_DEFAULT_LISTS 100`,
  `IVFFLAT_DEFAULT_PROBES 1` (`src/ivfflat.h`). *Relation:* the source of H8's parameter values, and the vendor's
  own statement that the scan is exact and the index is the approximation. It reports no measured recall.
- **Katz, benchmark post** (grey literature; no BibTeX entry). J. Katz, "Distributed queries for pgvector," blog
  post dated 2024-03-18, https://jkatz05.com/post/postgres/distributed-pgvector/. VERIFIED [F] (page HTML). Build
  parameters "m: 16 ef_construction: 256"; dataset "dbpedia-openai-1000k-angular (1MM, 1536-dim)" from ANN
  Benchmarks; one node, recall 0.852, 0.927, 0.968, 0.987, 0.992, 0.996, 0.998, 0.999 at ef_search 10, 20, 40, 80,
  120, 200, 400, 800. The page states neither the embedding model nor K. *Relation:* the public figure nearest to
  H8's headline cell, at a build parameter that is not pgvector's default, in pgvector's implementation, on another
  dataset. Context for the prediction; not a comparison for the paper.
- **Dimitropoulos and Mamoulis.** D. Dimitropoulos, N. Mamoulis, "ANN Search: Recall What Matters,"
  arXiv:2606.04522, 3 Jun 2026. VERIFIED [A]. "what really matters in ANN search is the quality of the retrieved
  results and not their overlap with the true kNN set." *Relation:* the counter-argument to any sentence saying an
  exact answer is a better one; with Kuffo et al. (7.3). Cite for the position, not for a number.
- **Douze et al., "The Faiss Library"** (7.3). Crossref record resolved again: IEEE Trans. Big Data 12(2):346-361,
  2026, doi:10.1109/TBDATA.2025.3618474. Still VERIFIED [A]. BibTeX added as `douze2026faiss`.

**Reported by the search agent and not re-opened here, so not citable:** Supabase's pgvector HNSW post (2023);
Qdrant's benchmark page; the VectorDBBench README; the ANN-Benchmarks repository (said to define
`dbpedia-openai-1000k-angular` and to publish no curves for it); the dataset card said to name ada-002 as that
dataset's model; VIBE (arXiv:2505.17810); Elliott and Clark (arXiv:2405.17813); the FAISS wiki's index guidelines;
Pinecone's learning-centre article; two GitHub issues. Open each at source before any use.

**Not opened:** Jégou, Douze and Schmid on product quantization (TPAMI 2011); the open copy sat behind a bot wall.

**Wording rules that follow**

- "An index misses some of the true neighbours" may cite `malkov2020hnsw` for the definition.
- pgvector is named only as the source of parameter values and of the two quoted sentences. The measured index is
  FAISS's implementation and is labelled so. No sentence says what pgvector or Pinecone returns.
- The comparator for exactness is the plain full-precision scan. The index is context, not a baseline.
- FAISS as software: `douze2026faiss` (abstract depth) or `johnson2021billion`. Which one enters the paper's
  reference list is decided with the reference trim.

## 9. Prior-art search (2026-10-06)

The record is `../research/2026-10-06_novelty_search/README.md`, with six agent reports beside it. The
shareable summary (what is novel, the gap, why an IEEE venue might accept the paper) is `novelty_report.md` there,
with a PDF. Its
records are not yet in `verified_refs.bib` and none is on the shortlist; add them here before citing.

**What it changes in section 2.**

- *Claimed item 2 (certified versus empirical window)* stays, narrowed. The window is the VA-file filter rule with
  one shared bound; the VA+-file (Ferhatosmanoglu et al., CIKM 2000, doi:10.1145/354756.354820) already measured
  filtered against visited vectors against bits per dimension on real image features. A deterministic int8 bound
  with exact float32 refinement on text embeddings exists on a CPU: EAHR (C. Zhang, arXiv:2608.07152, Aug 2026).
  "To our knowledge" may no longer cover "deterministic quantization-error bounds on text embeddings"; scope it to
  the window against code width on 1,536-d text embeddings at 10^6 rows, beside the empirical window, on a GPU.
- *Claimed item 3 (SZ family at lossy ε)* is partly published. Entropy coding of 256 uniform bins on dense
  retrieval vectors costs 6.17 instead of 8.00 bits (Mackenzie and Moffat, SIGIR-AP 2023,
  doi:10.1145/3624918.3625316, Table 3), the same 1.30×. Feng et al. (SC24, section 7.3) state the
  prediction mechanism qualitatively for recommender embeddings. LAM (arXiv:2609.32256) runs cuSZp on 768-d text
  embeddings. SZ3 and SZx at a lossy bound on text embeddings were found nowhere.
- *Claimed item 1 (bytes model)* stays as a test, not a model. H2 gains a precedent: Mageirakos et al.
  (arXiv:2605.15957) found exact search on an H100 over PCIe "a tie with cpu on most queries" for batched SQL
  plus vector-search queries.
- *Credited, never claimed* gains: computation on SZ codes (SZOps, SC24-W, doi:10.1109/SCW63240.2024.00042;
  PackKV, IPDPS 2026, doi:10.1109/IPDPS65963.2026.00057) and the optimal multi-step candidate set (Seidl and
  Kriegel, SIGMOD 1998, doi:10.1145/276304.276319).

## 10. turbopuffer's engineering posts (2026-10-06)

A separate pass, made because a contact named turbopuffer as a GPU-accelerated approach to RAG retrieval. The
author asked whether it is a better design than a vector database, whether it uses GPUs, whether a paper
describes it, and whether this project can use it. Three pages were fetched on 2026-10-06 and read as raw page
text, not through a summariser. They are vendor posts with no peer review; no BibTeX entry, a footnote if one is
used (the precedent is the pgvector README and Katz, section 8).

**Verdict: turbopuffer uses no GPU, publishes no paper, and changes no claim in section 2.** "GPU" occurs in none
of the three pages except twice in the ANN v3 post's explanation of arithmetic intensity ("We can borrow a
strategy from the GPU community"). Every stage the posts name runs on CPUs over L3, DRAM, NVMe SSD and object
storage. Two web searches found no turbopuffer paper or white paper. The methods it builds on are SPANN
(arXiv:2111.08566), SPFresh (SOSP 2023, doi:10.1145/3600006.3613166, as linked from the posts; neither resolved in
this pass) and `gao2024rabitq`.

**Opened at source**

- **ANN v3 post.** N. VanBenschoten (Chief Architect), "ANN v3: 200ms p99 query latency over 100 billion vectors,"
  turbopuffer blog, updated 5 May 2026, https://turbopuffer.com/blog/ann-v3. VERIFIED [F] (page HTML). Workload:
  "100 billion vectors, 1024 dimensions per vector, 2 bytes per dimension (f16)," 200 TiB. Reasoning: "Since each
  element in a data vector is used only once by the distance function, the arithmetic intensity of vector search is
  low," so "we can predict that vector search will be bandwidth-bound." A query scans, per machine, "about 500 data
  vector clusters (each 100 vectors large)," which is "100MB per level of the tree"; with clustering alone the NVMe
  tier caps throughput "at around 100 queries per second." Each data vector is also stored at "1-bit per dimension"
  with RaBitQ. The search "uses the error bounds to determine all vectors that could be in the true top-k, then
  fetches their corresponding full-precision vectors, and reranks over those," and "less than 1% of data vectors in
  the narrowed search space need to be reranked to avoid an impact on recall." Placement: the quantized upper tree
  levels in a "504MiB shared L3 cache," the quantized lowest level in DRAM, full-precision vectors on local SSD,
  fetched by "highly concurrent scatter-gather." The per-tier table gives a "theoretical limit of 10,000 qps"; in
  production "the system ends up saturated around 1,000 qps," because "the RaBitQ algorithm reuses each bit four
  times when computing distance estimates ... leading to 64x higher arithmetic intensity," which made the scan
  compute-bound. AVX-512 `VPOPCNTDQ` "improved the performance of the kernel in microbenchmarks by 30% and improved
  end-to-end production throughput by about 5%." Distribution: "simple random sharding"; "An ANN search query is
  broadcast to all shards, and the global top-k is stitched together from the sub-results." *Relation:* a
  production design reasoned tier by tier as bytes over bandwidth, with a reduced code and a bound-driven rerank, on
  CPUs. Cite it for the design and the quoted reasoning. Every throughput figure is the vendor's: the per-tier
  limits are estimates, and the 1,000 qps comes with no published method.
- **"RIP, vector database."** D. Harrison (Engineer), turbopuffer blog, 30 Sep 2026,
  https://turbopuffer.com/blog/rip-vector-database. VERIFIED [F] (page HTML). Until v3, "the ANN vector index was
  and still is the primary index around which all other indexes and query plans revolve": every document, its
  attributes and its inverted-index postings are keyed by the vector's cluster and position, the "ANN address".
  v3 moves to "a new primary index" and makes "ANN 'just another' secondary index", because the vector-primary
  layout causes storage amplification (a multi-vector document duplicates its attributes per vector), write
  amplification ("Updating just one vector can move hundreds of attributes and their indexes") and "limited
  vectorization" (every scan is held to cluster-sized blocks: "our ANN index works best with clusters of around
  100–200 documents," against DuckDB's 2,048 rows). The old layout "works really, really well for ANN search on
  object storage," at "single indexes of 100B+ vectors serving 200 ms p99 reads at 1k+ QPS." Status: "100% of CI
  passes on turbopuffer v3"; benchmarks are promised "over the coming weeks". *Relation:* none to the benchmark. It
  changes the storage layout of a search engine that serves many query shapes, which is out of scope (spec v3
  §20). The title does not say vector search is obsolete; for vector-only search the post defends the old layout.
- **Architecture page.** turbopuffer documentation, https://turbopuffer.com/docs/architecture, undated. VERIFIED
  [F] (page HTML). Object storage holds all durable state, with NVMe and memory caches on stateless query nodes.
  "Vector indexes are based on SPFresh," "a centroid-based approximate nearest neighbour index." A first query to a
  namespace takes "p50=874ms for 1M documents"; once cached, "p50=14ms". *Relation:* background only; cite the
  ANN v3 post instead.

**Bearing on this project**

1. *Method (credited, never claimed).* turbopuffer is a second production instance of a reduced scan followed by
   a full-precision rerank, beside `das2026gpuretrieval`. Theirs uses RaBitQ's probabilistic bound, inside an
   approximate index, on CPUs. Ours uses a deterministic bound on a uniform code, over candidates already in hand,
   so the certified answer equals the full scan's top K. Credit stays with `gao2024rabitq`. turbopuffer adds a
   production example, not prior art against claimed item 2.
2. *Claimed item 1 (bytes model).* The ANN v3 post reasons as the bytes model does: low arithmetic intensity,
   bytes over each tier's bandwidth, and a smaller code that both cuts bytes and moves data to a faster tier. Its
   model is an estimate that it neither calibrates nor tests link by link, so item 1 stays distinct as a test. The
   post may motivate the model in the introduction. It is no evidence for H1.
3. *H2.* The posts never say why the scan runs on CPUs. Their vectors sit on NVMe across many machines, not in
   device memory, and that is the streamed scope in which H2 predicts the GPU loses at one query. This is our
   reading, not theirs, so the posts are no evidence for H2. Mageirakos et al. (section 9) stay its precedent.
4. *A caution for a 1-bit scan.* Their bytes model predicted 10,000 qps; production saw about 1,000 once the 1-bit
   scan became compute-bound. The offline study is unaffected: its 1-bit rung measures window width, not time,
   and it is a centred sign code with no bound (`analysis/study_window.py`; Task 004 section 12: 99% of queries
   need a window of 54 at 10^6). RaBitQ's 1-bit code adds a random rotation and per-vector corrections, so the
   two codes and their rerank counts are not comparable. A GPU 1-bit popcount arm, parked in `CLAUDE.md` as a
   `docs/experiments/` idea, needs its arithmetic intensity checked against the H100's integer and popcount
   throughput before the bytes model predicts its time. The `int8` arm does about one multiply-add per byte and is
   expected to stay bandwidth-bound; H1 tests that.
5. *Sharding.* Random shards, a broadcast query and a global top K merged from per-shard results is `gpu_shard`'s
   design and the final's multi-node shape. It is a technique, not a claim (novelty search, C4).

**Wording rules that follow**

- Never write that turbopuffer uses GPUs, or that its design shows GPUs lose. The posts give no reason for the
  CPU choice.
- Write "turbopuffer" in lower case, as the company does. Name it only for its own design; no product comparison
  (spec v3 §20).
- Quote the ANN v3 throughput figures as the vendor's. The 10,000 qps is an estimate, not a measurement.

## 11. What an HNSW index omits (2026-10-15)

Read for the Introduction's opening paragraph, which now describes RAG, the two passes and what the
first pass can miss. Each entry says what it was read at and therefore what it may be cited for.
The research record behind this pass is `../research/2026-10-15_index_recall_motivation/README.md`.
Terms, kept apart in the paper: a *missed neighbour* is a true top-k member omitted from a query's
result; an *unreachable point* is a stored vector the graph traversal cannot reach; neither is a
deleted record, and the paper says so.

- **`indyk2023worstcase`** P. Indyk, H. Xu, "Worst-case Performance of Popular Approximate Nearest
  Neighbor Search Implementations: Guarantees and Limitations," NeurIPS 2023; arXiv:2310.19126.
  VERIFIED [A] (arXiv abstract, 2026-10-15; the NeurIPS listing was seen in a search result and not
  opened). For HNSW, NSG and fast-preprocessing DiskANN, "a family of instances on which the
  empirical query time required to achieve a 'reasonable' accuracy is linear in instance size"; for
  DiskANN "at least 0.1n steps ... before it encounters any of the 5 nearest neighbors". *Cite for:*
  the existence of worst-case instance families. *Not for:* any typical-case rate; the "10% of
  vertices for Recall@5" figure is in §4.2 and was not read.
- **`elliott2024hnsw`** O. P. Elliott, J. Clark, "The Impacts of Data, Ordering, and Intrinsic
  Dimensionality on Recall in Hierarchical Navigable Small Worlds," arXiv:2405.17813, 2024.
  VERIFIED [A] (abstract, 2026-10-15). Insertion order "can shift recall by up to 12 percentage
  points"; recall "is linked to the vector space's intrinsic dimensionality"; HNSW in place of KNN
  "can shift rankings by up to three positions for some models". *Cite for:* those three statements.
- **`patel2024acorn`** L. Patel, P. Kraft, C. Guestrin, M. Zaharia, "ACORN: Performant and
  Predicate-Agnostic Search Over Vector Embeddings and Structured Data," arXiv:2403.04871, 2024
  (SIGMOD 2024 per the author's note; version of record not opened). VERIFIED [F] for §7.3.2 and
  Fig. 8 (arXiv HTML, 2026-10-15): "post-filtering fails to obtain high recall, likely due to the
  presence of varied query correlation and predicate selectivity"; Fig. 8 shows the post-filtering
  baseline under 0.9 recall@10 on TripClick and LAION-1M. *Cite for:* HNSW with post-filtering staying
  under 0.9 recall on those two workloads. *Not for:* ACORN's own method or its throughput claims.
- **`xiao2024unreachable`** W. Xiao, Y. Zhan, R. Xi, M. Hou, J. Liao, "Enhancing HNSW Index for
  Real-Time Updates: Addressing Unreachable Points and Performance Degradation," arXiv:2407.07871,
  2024. VERIFIED [F] for §III-B and Fig. 3 (arXiv HTML v2, 2026-10-15): hnswlib on SIFT, 3,000
  iterations each deleting and reinserting 5% of the points; "the number of unreachable points
  reaches between 3% and 4% of the original dataset"; the accuracy loss "cannot be mitigated by
  adjusting HNSW searching parameters, such as increasing the ef_ parameter". *Cite for:* those
  figures, scoped to hnswlib's deletion-and-reinsertion procedure under that workload. *Not for:* every
  HNSW implementation, or any production rate.
- **Not cited, listed by the author and not opened:** H. Xu et al., "In-Place Updates of a Graph
  Index for Streaming Approximate Nearest Neighbor Search," arXiv:2502.13826, 2025 (HNSW 89.5%
  recall@10 on MSTuring-30M under a clustered update workload, per the author's note). Open before
  use.

## 12. The index-timing protocol (2026-10-28)

Read for the IWBDR-6 paper's Section IV, which says that the index timing follows a recognised
protocol. The candidates and why this one was chosen are in
`../research/2026-10-27_hnsw_benchmark_search/README.md` §1 and §7.

- **`aumuller2020annbenchmarks`** M. Aumüller, E. Bernhardsson, A. Faithfull, "ANN-Benchmarks: A
  benchmarking tool for approximate nearest neighbor algorithms," *Information Systems*, vol. 87,
  art. 101374, 2020, doi:10.1016/j.is.2019.02.006 (Crossref record opened 2026-10-28); arXiv:1807.05614
  v2, "Full version of the SISAP 2017 conference paper". VERIFIED [F] for §3.5 of the arXiv full
  text (PDF, 2026-10-28): "The experiment loop is, by default, run on a single CPU in a single
  thread", "Running on a single CPU makes the comparison between implementations fairer", and a
  separate batch mode in which "the whole set of queries is given to the implementation wrapper at
  once" and all host resources are made available; batch results "are always presented separately".
  §2 defines recall by distance, with an ε-approximate variant. *Cite for:* the single-thread,
  one-query protocol as the benchmark's default, and batch mode as a separate mode. *Not for:* any
  dataset the paper does not list (the `dbpedia-openai-*` sets were added to the repository later and
  appear in neither version), or the journal version's text, which was not opened. Our recall rule
  (H8's tie tolerance τ) differs from its distance-based recall, and the paper never mixes the two.
- **`annbenchmarks2025repo`** E. Bernhardsson et al., ANN-Benchmarks, GitHub repository,
  `ann_benchmarks/datasets.py` at commit `6b71849` (2025-01-22), https://github.com/erikbern/ann-benchmarks.
  VERIFIED [F] for that file (raw source, 2026-10-28): `dbpedia_entities_openai_1M` loads the Hugging
  Face dataset `KShivendu/dbpedia-entities-openai-1M` (column `openai`, reshaped to 1,536), splits it
  with `train_test_split(..., test_size=10_000, random_state=42)` and writes angular ground truth; the
  datasets are registered as `dbpedia-openai-{n//1000}k-angular`. *Cite for:* the benchmark's DBpedia
  sets being built from that dataset, which is the original embedding (`text-embedding-ada-002`) of
  the passages our corpus re-embeds. That the two share all 1,000,000 passage identifiers is our own
  check (`../research/2026-10-27_hnsw_benchmark_search/README.md` §2), not the repository's claim.
  *Not for:* any published result on those sets (the repository hosts none).

## 13. Credits a reduction workshop will look for (2026-10-30)

Checked for the IWBDR-6 paper's pre-submission shortlist (Task 012,
`../research/2026-10-29_iwbdr_reviewer_objections/shortlist.md` items 4–6). Each Crossref record was
opened on 2026-10-30 and its title, authors, venue, year and pages match.

- **`mackenzie2023lossy`** J. Mackenzie, A. Moffat, "Lossy Compression Options for Dense Index
  Retention," *Proc. SIGIR-AP 2023*, ACM, pp. 185–194, doi:10.1145/3624918.3625316. VERIFIED [F]: the
  author copy (jmmackenzie.io/pdf/mm23-sigirap.pdf) was read in the novelty search
  (`../research/2026-10-06_novelty_search/05_citation_chase.md` §2.1). Table 3: for 256 fixed-range
  (uniform-width) bins, a zero-order arithmetic coder stores the 768-d Contriever-ArguAna index at
  6.17 bits per value instead of 8.00. *Cite for:* that number and that setting. *Not for:* our
  per-dimension centre (theirs is one global range), 1,536-d embeddings, prediction, SZ3 or SZx, or
  any score bound; they test none of these.
- **`agarwal2024szops`** T. Agarwal, S. Di, J. Huang, Y. Huang, G. Gopalakrishnan, R. Underwood,
  K. Zhao, X. Liang, G. Li, F. Cappello, "SZOps: Scalar Operations for Error-bounded Lossy Compressor
  for Scientific Data," *SC24-W*, IEEE, pp. 260–269, doi:10.1109/SCW63240.2024.00042. VERIFIED [A]
  (`../research/2026-10-06_novelty_search/03_compression.md` §3.8). *Cite for:* operations computed on
  SZ's quantized data without full decompression. *Not for:* inner products with an outside query,
  ranking, embeddings, or a GPU path; the record shows none.
- **`tian2020cusz`** J. Tian, S. Di, K. Zhao, C. Rivera, M. H. Fulp, R. Underwood, S. Jin, X. Liang,
  J. Calhoun, D. Tao, F. Cappello, "cuSZ: An Efficient GPU-Based Error-Bounded Lossy Compression
  Framework for Scientific Data," *Proc. PACT 2020*, ACM, pp. 3–15, doi:10.1145/3410463.3414624.
  VERIFIED [M], as in section 7; the record was opened again here. *Cite for:* existence and topic, an SZ
  compressor that runs on the GPU. *Not for:* any number or design detail.

## 14. FAISS, and the index of the first RAG system (2026-11-19)

Opened for the camera-ready motivation of the IWBDR-6 paper (Task 013). Reviewer 1 asked that FAISS be
explained, and the author asked for its place in retrieval-augmented generation. Two pages were fetched
on 2026-11-19 and one PDF page was read directly.

- **FAISS README** (no BibTeX entry; a footnote if it is used, as with the pgvector README of section 8).
  facebookresearch/faiss, `README.md` on branch `main`, fetched 2026-11-19 from
  https://raw.githubusercontent.com/facebookresearch/faiss/main/README.md. No tag or commit hash was
  recorded. VERIFIED [F] for the sentences quoted: "Faiss is a library for efficient similarity search and
  clustering of dense vectors." "It is developed primarily at Meta's Fundamental AI Research group." "Some
  index types are simple baselines, such as exact search." "Other methods, like HNSW and NSG add an
  indexing structure on top of the raw vectors to make searching more efficient." "Some of the most useful
  algorithms are implemented on the GPU." "Faiss is MIT-licensed". *Cite for:* what FAISS is, who develops
  it, that it holds exact search beside its indexes, and that it runs on processors and on GPUs. *Not for:*
  how widely it is used, and no speed claim (its own is dated "as of March 2017").
- **`douze2026faiss`** The abstract was read again on the arXiv record (arXiv:2401.08281, v4 of 23 Oct
  2025). Still VERIFIED [A]. "The Faiss library is dedicated to vector similarity search, a core
  functionality of vector databases." "Faiss is a toolkit of indexing methods and related primitives used
  to search, cluster, compress and transform vectors." *Cite for:* FAISS as software, with
  `johnson2021billion`.
- **`lewis2020rag`** Raised to VERIFIED [F] for the opening paragraph of Section 3 ("Experiments"), read
  on page 4 of the arXiv PDF: "Each Wikipedia article is split into disjoint 100-word chunks, to make a
  total of 21M documents. We use the document encoder to compute an embedding for each document, and build
  a single MIPS index using FAISS [23] with a Hierarchical Navigable Small World approximation for fast
  retrieval [37]. During training, we retrieve the top k documents for each query. We consider k ∈ {5, 10}
  for training and set k for test time using dev data." Its reference [23] is `johnson2021billion` in its
  arXiv form and [37] is `malkov2020hnsw`. The rest of the body stays at [A]. *Cite for:* that the system
  which introduced RAG retrieved from a FAISS index with an HNSW approximation over 21 million passages.
  *Not for:* any loss of accuracy from the approximation. The paper reports none and does not compare its
  index with exact search. Appendix C's memory figures (about 100 GB, 36 GB compressed) were seen only in
  the ar5iv rendering and are not to be quoted before the PDF is read.

**Wording rules that follow**

- "FAISS is an open-source library for similarity search over vectors, developed mainly by Meta's AI
  research group" is supported by the README. In the paper the sentence cites `douze2026faiss` or
  `johnson2021billion`, since the README has no BibTeX entry.
- "The paper that introduced RAG retrieved its passages from a FAISS graph index" cites `lewis2020rag`.
  No sentence says that RAG systems in general use FAISS, and none gives a share of systems that search a
  graph.
- The rule of section 8 stands: the measured index is FAISS's at pgvector's parameter values, and no
  sentence says what pgvector returns.

## 15. What an exact retrieval step changes, and its limit (2026-11-19)

Opened for Section I-C of the IWBDR-6 camera-ready paper (Task 013, Phase 4), which names where exact
retrieval could matter and states that answers were not measured. The three were candidates in
`../paper/ieee/overview_draft_2026-11-19.md`. Each arXiv record and full-text page was fetched on
2026-11-19 and the quoted sentences were found in it; two Crossref records were opened the same day.

- **`leto2024optimal`** A. Leto, C. Aguerrebere, I. Bhati, T. Willke, M. Tepper, V. A. Vo, "Toward
  Optimal Search and Retrieval for RAG," arXiv:2411.07396, v1 of 11 Nov 2024 (arXiv comment: "Accepted
  to NeurIPS 2024 Workshop ATTRIB"; no version of record is asserted, since Crossref answered 429 to the
  title query). VERIFIED [F] for §3.1, §3.2, §4 and §4.1 with Table 3 (arXiv HTML v1). "Manipulating
  ANN search recall only results in minor decrements in QA performance. We found that gold document
  recall ... is a far bigger factor for QA performance than search recall". "Setting the search
  recall@10 to 0.7 only results in a 2-3% drop in gold document recall with respect to using exhaustive
  search (Table 3)." "More gold documents correlates with higher correctness." Its stated limit: "our
  data is limited to a single dense retriever" (BGE-base, searched with the graph index of the Intel SVS
  library; Table 3 covers ASQA and NQ). *Cite for:* that one study which lowered the recall of an
  approximate index inside a RAG question-answering pipeline found only small changes in answer
  accuracy. *Not for:* any claim that exact retrieval improves answers, which it does not support, and
  no generalization beyond its one retriever and two datasets.
- **`barnett2024seven`** S. Barnett, S. Kurniawan, S. Thudumu, Z. Brannelly, M. Abdelrazek, "Seven
  Failure Points When Engineering a Retrieval Augmented Generation System," *Proc. IEEE/ACM 3rd
  International Conference on AI Engineering - Software Engineering for AI (CAIN 2024)*, ACM,
  pp. 194–199, doi:10.1145/3644815.3644945 (Crossref record opened 2026-11-19; title, authors, venue and
  pages match); arXiv:2401.05856 v1. VERIFIED [F] for the abstract and §5 of the arXiv HTML v1; the
  version of record's text was not opened. "Software engineers are increasingly adding semantic search
  capabilities to applications using a strategy known as Retrieval Augmented Generation (RAG)." "we
  present an experience report on the failure points of RAG systems from three case studies from
  separate domains: research, education, and biomedical." "FP2 Missed the Top Ranked Documents. The
  answer to the question is in the document but did not rank highly enough to be returned to the user."
  *Cite for:* RAG as a way engineers build search and question answering over document collections, in
  practice. *Not for:* what an approximate index misses. FP2 is a ranking cutoff ("the top K documents
  are returned where K is a value selected based on performance"), not an index omission, and the
  paper gives no share of systems.
- **`zhang2018highrecall`** H. Zhang, G. V. Cormack, M. R. Grossman, M. D. Smucker, "Evaluating
  sentence-level relevance feedback for high-recall information retrieval," *Information Retrieval
  Journal*, vol. 23, no. 1, pp. 1–26, Feb. 2020 (online 13 Aug 2019), doi:10.1007/s10791-019-09361-0
  (Crossref record opened 2026-11-19); arXiv:1803.08988 v2. The key keeps the year of the arXiv
  record. VERIFIED [F] for the abstract and the introduction (ar5iv rendering of the arXiv text; the
  journal's text was not opened). "There are several application domains—including legal e-discovery
  and systematic review for evidence-based medicine—where finding all, or substantially all, relevant
  documents is crucial." "Constructing an ideal test collection for IR evaluation entails a similar
  need: to identify substantially all of the relevant documents for each topic." *Cite for:* legal
  discovery and systematic reviews as tasks that must find all or nearly all matching records. *Not
  for:* nearest-neighbor exactness. Their "relevant" is relevance judged by people; an exact top K is
  needed for such a pipeline to be complete at the retrieval step and is not enough for it. Their own
  method (active learning with sentence-level feedback) is not what we cite.

- **`douze2026faiss`** Raised to VERIFIED [F] for Section 3.5 and the paragraph "Scalar quantizers" of
  Section 4.1 (arXiv:2401.08281, HTML v4 of 23 Oct 2025, fetched 2026-11-19). The rest stays at [A], as
  in sections 8 and 14. "The ScalarQuantizer also supports uniform quantizers that encode a vector
  component into 8, 6 or 4 bits – referred to as SQ8, SQ6, SQ4. A scale and offset determine which
  values are reconstructed. They can be set separately for each dimension on the whole vector."
  Section 3.5, "Refining (IndexRefine)": "One can combine a fast but inaccurate index with a slower,
  more accurate search. This is done by querying the fast index to retrieve a shortlist of results. The
  more accurate search then computes more accurate results only for the shortlist." *Cite for:* that
  8-bit uniform scalar quantization and a re-ranking step over a shortlist exist in FAISS (Section II-C
  of the paper; Reviewer 3). *Not for:* how widely either is used, any bound on what a shortlist leaves
  out (the passage states none and denies none), or what other vector databases store.

**Wording rules that follow**

- The uses in Section I-C are worded as potential. No sentence says that exact retrieval improves a
  RAG answer, and the sentence that cites `leto2024optimal` states the published evidence that it may
  not.
- `barnett2024seven` supports how RAG is used. It does not support a sentence about indexes.
- "Storing embeddings in eight bits and re-ranking a shortlist is existing practice" rests on two
  sources only, `douze2026faiss` and `das2026gpuretrieval`. No sentence says that vector databases in
  general do so.
- Candidates of the overview draft that were not opened again and stay uncitable: `gao2023ragsurvey`,
  `pan2023vdbms`, `cuconasu2024noise`, `joshi2026recap`.
