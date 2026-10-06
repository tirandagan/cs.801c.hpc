# Agent 1: filter-and-refine with a deterministic bound, and measured window size

Scope: prior art for contribution 2 and for the method itself. The method is a quantized filter, then an exact
refine, with a DETERMINISTIC bound. The search also covered any measurement of how many candidates such a bound
forces you to rescore on real data. Date of search: 2026-10-06. Sources used: Crossref, OpenAlex (until its
shared daily budget ran out), the Semantic Scholar API (rate limited, used one call at a time), the arXiv API,
web search, and full-text PDFs from author or archive copies where they were reachable. DBLP sat behind a bot
wall and could not be used.

Read depth: [F] full text opened and the relevant passage found; [A] abstract read; [M] metadata only.

## 1. Verdict in brief

1. **The certified window is not new as a construction.** It is the VA-file phase-1 filter set, applied to a
   bound that is the same for every candidate. VA+-file (Ferhatosmanoglu et al., CIKM 2000) states the rule:
   "all vectors having lower bounds less than the kth lowest upper bound remain unfiltered in the first phase."
   For inner product with one bound delta, a candidate survives when its upper bound (coarse score + delta) is at
   least the K-th largest lower bound (s~_(K) - delta). That is exactly the window coarse >= s~_(K) - 2 delta.
2. **The measurement design behind contribution 2 also exists (score 4).** VA+-file measured, on real data and
   as a function of bits per dimension (3 to 6), two quantities for 10-NN. The first is the fraction that remains
   after filtering, which is the certified window. The second is the number of vectors that must be visited,
   which is the minimum set. The data were 60-d Landsat texture features (100K vectors) and 64-d colour
   histograms (12K). What stays new in contribution 2 is the domain, scale and comparison: 1,536-d text
   embeddings, inner product, an SZ-style uniform code with an exception list, 10^4 to 10^6 rows, and the
   comparison against the empirical depth W_99. The paper should cite VA+ for the metric and say it extends it.
3. **Seidl and Kriegel (SIGMOD 1998) define the minimum possible candidate set (score 3).** It is the r-optimal
   set {o : filter bound admits o at the TRUE k-th exact score}. In inner-product terms that is
   {coarse >= s_(K) - delta}. This holds: SK-optimal ⊆ Korn-1996 set ⊆ VA-file phase-1 set = our certified
   window (derivation in section 3). Our window is the loosest of the three. It is the only one that needs no
   exact scores before the window is chosen, and that is why it suits a single GPU pass.
4. **A 2026 preprint uses the same method on text embeddings (score 4 for the method, not for contribution 2).**
   EAHR (Zhang, arXiv:2608.07152, Aug 2026) uses an int8 per-vector scalar code with a deterministic
   Cauchy-Schwarz bound on the float32 inner product. It refines exactly in float32 only the candidates whose
   interval is ambiguous. It runs on 384-d bge-small embeddings over the 8.8M-passage MS MARCO corpus on a CPU
   (Apple M4 Pro, Qdrant), and reports how many float32 evaluations it needed. That makes the CLAUDE.md
   scoping "to our knowledge ... deterministic quantization-error bounds on text embeddings" unsafe as worded.
   The scoping needs narrowing to something like: GPU, a fixed-rate SZ code with an exception list, the window
   width measured against code width, and certified vs empirical.
5. **No GPU VA-file was found.** The closest GPU filter-and-refine with a deterministic bound is SING (ICDE
   2021). The GPU computes iSAX lower bounds for data series that sit in GPU memory, and the CPU refines exactly
   because PCIe is too slow to move raw data. That is a partial overlap with the method and with the reasoning
   behind contribution 1.

## 2. Records (main table)

Closeness: 5 = would make one of our claims not novel; 1 = background only.

### 2.1 Multi-step k-NN theory (GEMINI line)

**R1. F. Korn, N. Sidiropoulos, C. Faloutsos, E. Siegel, Z. Protopapas, "Fast Nearest Neighbor Search in Medical
Image Databases," Proc. 22nd VLDB, 1996, pp. 215-226** (vldb.org/conf/1996/P215.PDF; no DOI; Semantic Scholar
DBLP key conf/vldb/KornSFSP96). [F]
- What they did: they lower-bound the max-morphological distance between tumour shapes with an L_inf distance on
  pattern-spectrum features, indexed in an R-tree. Their Algorithm 1 for k-nn: (1) find the k-nn under the
  feature distance; (2) "Compute the actual distance ... for all the k candidates X, and return the maximum
  ε_max"; (3) "Issue a range query with the feature vector F(Q) ... and ε_max on the SAM, retrieve all the actual
  objects, compute their actual distances ... and pick the nearest k." Lemma 4: "Algorithm 1 guarantees no false
  dismissals for k-nn queries."
- OVERLAP: method, partial. This is the original exact-k-NN filter-and-refine with a guaranteed bound. Our
  window is a looser, one-pass relative of their step 3 (section 3). Closeness 3.

**R2. T. Seidl, H.-P. Kriegel, "Optimal Multi-Step k-Nearest Neighbor Search," Proc. ACM SIGMOD 1998, pp. 154-165,
doi:10.1145/276304.276319** (also SIGMOD Record 27(2), doi:10.1145/276305.276319). [F] (archived author PDF)
- What they did: they show that the number of candidates refined is "a fundamental efficiency parameter". They
  prove (Lemma 2) that a multi-step algorithm with a lower-bounding filter "is correct and r-optimal if and only
  if it exactly retrieves the candidate set { o | d_f(o, q) ≤ ε_k } from the filter step where ε_k = max { d_o(o,
  q), o ∈ NN_q(k) }". Their algorithm reaches that set by incremental ranking. They measured candidate counts
  against k and against the filter dimensionality. On 1,024-d shape data the filter was reduced by KLT to 16,
  32, 48 and 64 dimensions ("Whereas the number of candidates monotonously decreases with increasing dimension of
  the index ..."), with an improvement of up to 120x in candidates over Korn et al.
- OVERLAP: method and contribution 2's framing, partial. They define the minimum window and measure candidates
  as the filter's fidelity grows (dimensions, not bits). They use only lower bounds, need sequential exact
  evaluation to discover ε_k, and do not look at quantization or inner product. Closeness 3.

**R3. H.-P. Kriegel, P. Kröger, P. Kunath, M. Renz, "Generalizing the Optimality of Multi-step k-Nearest Neighbor
Query Processing," SSTD 2007, LNCS 4605, pp. 75-92, doi:10.1007/978-3-540-73540-3_5.** [M]
- Metadata from Crossref. Secondary pages say it adds upper bounds to the filter and makes the refinement step
  optimal and incremental. That has not been confirmed at source (see UNVERIFIED).
- OVERLAP: method (two-sided bounds), likely partial. Closeness 2.

**R4. C. Beecks, M. Berrendorf, "Optimal k-Nearest-Neighbor Query Processing via Multiple Lower Bound
Approximations," IEEE BigData 2018, doi:10.1109/BigData.2018.8622493, Xplore 8622493.** [A]
- "we propose the concepts of filter-optimality and refinement-optimality and present the Cascading Multi-Step
  Algorithm and the Interleaved Multi-Step Algorithm"; they report CPU and I/O operations on multimedia
  benchmarks.
- OVERLAP: method, partial. Cascaded filters of increasing fidelity are the analogue of a 4-, 8- and 16-bit
  cascade. Closeness 2. IEEE full text needed.

### 2.2 VA-file descendants and approximation-file scans

**R5. H. Ferhatosmanoglu, E. Tuncel, D. Agrawal, A. El Abbadi, "Vector Approximation based Indexing for
Non-uniform High Dimensional Data Sets," Proc. ACM CIKM 2000, pp. 202-209, doi:10.1145/354756.354820** (UCSB
TR 2000-10, the version read). [F]
- What they did: VA+-file, with KLT decorrelation, non-uniform bit allocation and Lloyd-optimised cells. Phase 1
  rule: "For a k-NN query, all vectors having lower bounds less than the kth lowest upper bound remain unfiltered
  in the first phase." Experiment: "We have designed regular and improved VA-files for 3, 4, 5, and 6
  bits/dimension ... We performed queries asking 10-NN ... The performance of the methods will be evaluated in
  terms of their first phase elimination power, and the number of vectors they have to visit in the second
  phase." Results are plotted against "Average bits/dimension". Example: "any VA-file method has to visit at
  least 10 vectors ... by just reading 9 more vectors for the 6-bit case, the improved VA-file achieves the task,
  whereas the regular VA-file needed to visit 22 more." Data: 60-d Landsat texture, 100,000 vectors; 64-d colour
  histograms, 12,000 vectors.
- OVERLAP: **contribution 2, high.** Certified set and needed set, measured against bits per dimension on real
  data at K = 10. Not text embeddings, not inner product, d ≤ 64, N ≤ 10^5, CPU/disk, non-uniform cells. Their
  6-bit "19 visited of 100K" at d = 60 against our 8-bit "31 certified" at d = 1,536 is a natural comparison
  line for the paper. Closeness 4.

**R6. R. Weber, K. Böhm, H.-J. Schek, "Interactive-Time Similarity Search for Large Image Collections Using
Parallel VA-Files," ICDE 2000 (poster), p. 197, doi:10.1109/ICDE.2000.839411, Xplore 839411; full version ECDL
2000, LNCS 1923, pp. 83-92, doi:10.1007/3-540-45268-0_8.** [M]
- Parallel VA-file scan over a network of workstations. (The web-search snippet "best speedup observed was by
  almost 30 for a NOW with only three components" was not checked at source.)
- OVERLAP: method on parallel hardware, low. Closeness 2.

**R7. S. Berchtold, C. Böhm, H. V. Jagadish, H.-P. Kriegel, J. Sander, "Independent Quantization: An Index
Compression Technique for High-Dimensional Data Spaces," ICDE 2000, pp. 577-588, doi:10.1109/ICDE.2000.839456,
Xplore 839456.** [A]
- IQ-tree: directory, then a compressed (quantized) level, then exact data. "The most significant of these is to
  decide how much to compress at the second level. Too much compression will lead to many needless expensive
  accesses to the third level." A cost model picks the bits per page.
- OVERLAP: the trade between code width and refinement cost, which is contribution 2's question, framed as an
  optimiser. Closeness 2. IEEE full text needed.

**R8. S. Ramaswamy, K. Rose, "Adaptive Cluster Distance Bounding for High-Dimensional Indexing," IEEE TKDE
23(6):815-830, 2011 (online 2010), doi:10.1109/TKDE.2010.59, Xplore 5438994.** [A]
- Notes that the VA-file "employs scalar quantization, and hence necessarily ignores dependencies across
  dimensions". Proposes Voronoi-hyperplane bounds for exact NN. "Relative to the VA-File, over a wide range of
  quantization resolutions, it is able to reduce random IO accesses ... by factors reaching 100X and more."
- OVERLAP: refinement cost of exact NN measured across quantization resolutions on real data. Closeness 2. IEEE
  full text needed.

**R9. K. Echihabi, K. Zoumpatianos, T. Palpanas, H. Benbrahim, "The Lernaean Hydra of Data Series Similarity
Search: An Experimental Evaluation of the State of the Art," PVLDB 12(2):112-127, 2018,
doi:10.14778/3282495.3282498.** [F]
- Benchmark of exact methods, VA+file among them, on real data including Deep1B (deep image embeddings). Defines
  "pruning ratio P = 1 − (# of Raw Data Series Examined)/(# of Data Series In Dataset)" and the tightness of the
  lower bound. Finds "VA+file has a slightly tighter lower bound than ADS+, thanks to its non-uniform
  discretization scheme". Measured against dataset size and series length, not bits.
- OVERLAP: contribution 2's metric (fraction refined under deterministic bounds, on real embedding data),
  partial. Closeness 2.

**R10. B. Peng, P. Fatourou, T. Palpanas, "SING: Sequence Indexing Using GPUs," ICDE 2021, pp. 1883-1888,
doi:10.1109/ICDE51399.2021.00171, Xplore 9458657.** [F] (author PDF)
- What they did: "the GPU threads are instructed to calculate the distance between the iSAX summary of each entry
  of SAX and the PAA of the query. The GPU outputs a float map ... containing the lower bound distance". CPU
  workers prune with the best-so-far and compute real distances for the survivors, giving exact answers. The
  iSAX array stays resident on the GPU. Link argument: "PCI-Express 3.0 x16 bus, this speed was measured at
  10GB/sec ... even moving small ad hoc subsets of the raw data required by queries (i.e., those not pruned)
  incurs a prohibitively high time cost". Data: 100 GB data series on a Titan Xp.
- OVERLAP: method, partial. A GPU scan of quantized summaries with deterministic bounds plus exact refinement,
  and a bytes-over-PCIe argument (touches contribution 1). Differences: Euclidean data series, refinement on the
  CPU, no width-against-bits measurement. **Closest GPU filter-and-refine with a deterministic bound found.**
  Closeness 3.

**R11. P. Schäfer, J. Brand, U. Leser, B. Peng, T. Palpanas, "Fast and Exact Similarity Search in Less than a
Blink of an Eye," ICDE 2025, pp. 2464-2477, doi:10.1109/ICDE65448.2025.00186, Xplore 11112946** (arXiv:2411.17483).
[F] (arXiv HTML)
- SOFA: learned SFA quantization; "makes use of the GEMINI-approach to answer exact similarity search queries
  using lower bounding distance measures". The benchmark includes Deep1B, SIFT1b and BigANN. It reports TLB
  against alphabet size (bits), on a CPU with SIMD; GPU is listed as future work.
- OVERLAP: method on embedding-like data, CPU; reports bound tightness against quantization resolution. Closeness 2.

**R12. B. Peng, P. Fatourou, T. Palpanas, "ParIS+: Data Series Indexing on Multi-core Architectures," IEEE TKDE
2020 (early access), doi:10.1109/TKDE.2020.2975180, Xplore 9003246;** also MESSI, ICDE 2020,
doi:10.1109/ICDE48307.2020.00036. [A]/[M]
- SIMD plus multi-core exact search using iSAX lower bounds.
- OVERLAP: a CPU-side analogue of the SIMD-and-threads baseline that scans summaries. Closeness 1.

### 2.3 Deterministic bounds on scalar codes for embeddings and exact re-ranking

**R13. C. Zhang, "Exact Adaptive Hybrid Retrieval Without Fixed Top-L Cutoffs," arXiv:2608.07152, v1 7 Aug 2026
(single author, Southwest Jiaotong University; 10 pp.; no venue).** [F]
- What they did: "Per-Vector Scalar Quantization (PVS) assigns each vector its own Int8 scale and uses the
  quantization error to bound its original float32 inner-product score. Items whose intervals determine their
  order require no raw-vector access; ambiguous items are evaluated exactly in float32." The bound is Cauchy-
  Schwarz on the residuals, q^T v − q̂^T v̂ ≤ ||e_q|| ||v|| + ||q̂|| ||e_v||, with a finite-precision guard in
  Appendix A.1. Candidates are processed "in decreasing order of interval upper bound". Data: "BAAI
  bge-small-en-v1.5 ... 384-dimensional, L2-normalized float32 vectors" on BEIR collections and the
  8,841,823-passage MS MARCO corpus. Measured: "PVS reduced median float32 evaluations by 59.3%–86.4% relative to
  scalar-quantization intervals and by 75.3%–99.97% relative to full scanning. On TREC-DL 2020, the median fell
  from 8,841,823 evaluations to 2,664." Platform: Apple M4 Pro, Qdrant, CPU only. The target is a ranking fused
  with sparse retrieval (RRF, K = 20), not the dense top-K alone.
- OVERLAP: **the method, high.** A deterministic int8 bound on the float32 inner product, exact rescoring of the
  ambiguous candidates, real text embeddings, and a count of rescored candidates. Not covered: GPU, a sweep over
  code width, the certified-against-empirical width, the SZ code with an exception list, and dense top-K on its
  own. This breaks the current "to our knowledge" scoping (deterministic quantization-error bounds on text
  embeddings). Closeness 4.

**R14. C. Aguerrebere, I. Bhati, M. Hildebrand, M. Tepper, T. Willke, "Similarity Search in the Blink of an Eye
with Compressed Indices," PVLDB 16(11):3433-3446, 2023, doi:10.14778/3611479.3611537** (arXiv:2304.04759). [F]
- LVQ: centre on the dataset mean μ, then per-vector min/max scalar quantization. They state "Z = X − μ − Q(X),
  which models the first-level quantization error, follows a uniform distribution in [−Δ/2, Δ/2)". Re-ranking:
  "the second level, or compressed residuals, is used for a final re-ranking step". The re-rank depth is a fixed
  parameter ("k for re-ranking = {0, 10, 100, 1000}"); the bound does not choose the window. Graph index, CPU.
- OVERLAP: method (mean-centred scalar code for embeddings with a known per-component error), partial. LVQ
  should be credited for mean centring. Closeness 3 for the encoder, 1 for the contributions.

**R15. T. Veasey, B. Trent, "Scalar quantization optimized for vector databases," Elastic Search Labs blog, 25
Apr 2024** (elastic.co/search-labs/blog/vector-db-optimized-scalar-quantization). [F] Not peer reviewed.
- int4 with per-vector intervals and a first-order correction term. "to achieve close to 99% recall one has to
  rerank at least 5 times as many vectors for both data sets in the baseline versus our improved quantization
  scheme." Data: e5-small-v2 (384-d, 500K MS MARCO) and Cohere multilingual-22-12 (768-d, 1M Wikipedia). No
  deterministic bound.
- OVERLAP: empirical re-rank depth for a scalar code on text embeddings (the W_99 side of contribution 2), partial.
  Closeness 2.

**R16. A. Shakir, T. Aarsen, S. Lee, "Binary and Scalar Embedding Quantization for Significantly Faster & Cheaper
Retrieval," Hugging Face blog, 22 Mar 2024** (huggingface.co/blog/embedding-quantization). [F] Not peer reviewed.
- Uses a `rescore_multiplier`. For int8, a multiplier of 4 to 5 retains about 99% of performance. The depth is
  chosen empirically and no bound is used.
- OVERLAP: the practitioner version of the empirical window. Closeness 2.

**R17. J. Gao, C. Long, "High-Dimensional Approximate Nearest Neighbor Search: with Reliable and Efficient
Distance Comparison Operations" (ADSampling), Proc. ACM Manag. Data 1(2), 2023, doi:10.1145/3589282.** [A]
- "a randomized algorithm named ADSampling ... succeeds with high probability". The bound is probabilistic.
- OVERLAP: none on the deterministic side. Closeness 1.

**R18. H. Li, S. Deng, X. Yan, X. Zhi, J. Cheng, "SAQ: Pushing the Limits of Vector Quantization through Code
Adjustment and Dimension Segmentation," Proc. ACM Manag. Data 3(6), 2025, doi:10.1145/3769824.** [A]
- Allocates bits across segments of PCA-rotated dimensions. ANN, with no deterministic re-rank criterion.
  Closeness 1.

**R19. Z. Zhou, A. Zirilli, D. Solombrino, R. Dessì, E. Rodolà, "The Undetected Damage of Quantization on Retrieval
and How to Fix It," arXiv:2609.24322, Sep 2026.** [A]
- Abstract (as summarised by the fetch tool): "the top-1 result is guaranteed to survive quantization only when
  this gap exceeds twice the largest rounding error." The quantization is of the MODEL, not of stored vectors.
- OVERLAP: the same 2-delta margin logic for K = 1, in another setting. Closeness 2.

**R20. K. Okajima, T. Yoshida, "What Limits Does Quantization Place on Dense Top-k Retrieval? A Theoretical
Study," arXiv:2606.11780, Jun 2026.** [A]
- "With B bits per coordinate, perfect top-k retrieval requires Bd = Ω(k ln N)". It also gives a precision
  threshold for "ℓ2-normalized B-bit uniform scalar quantization". Theory only, with no measurement on real
  embeddings.
- OVERLAP: the framing of bits against top-K fidelity. Closeness 2.

**R21. D. Calver, "Runtime-Certified Bounded-Error Quantized Attention," arXiv:2605.20868, May 2026.** [A]
- "INT8 keys and INT4 values are stored in GPU memory, while FP16 originals are retained in system RAM for
  deterministic fallback"; the bounds are computed online and drive a fallback to exact attention.
- OVERLAP: architecture analogue: int8 on the GPU, exact data in host RAM, a bound that triggers exact
  recomputation. The domain is the KV cache. Closeness 2.

**R22. T. Zhang, F. Ponzina, T. Rosing, "FaTRQ: Tiered Residual Quantization for LLM Vector Search in
Far-Memory-Aware ANNS Systems," DATE 2026, pp. 1-7, doi:10.23919/DATE69613.2026.11539352, Xplore 11539352**
(arXiv:2601.09985). [F] (arXiv)
- The abstract says "Refinement stops early once a candidate is provably outside the top-k", but the body uses
  "a lightweight linear calibration model offline that directly optimizes for recall", so it is approximate. Data:
  88M SBERT 768-d and 100M CLIP embeddings. GPU front end; refinement on a CXL device.
- OVERLAP: low. The refinement bottleneck of embeddings is stated, but there is no deterministic bound in the
  body. Closeness 2.

### 2.4 Progressive and early-termination exact refinement

**R23. A. P. de Vries, N. Mamoulis, N. Nes, M. Kersten, "Efficient k-NN Search on Vertically Decomposed Data"
(BOND), SIGMOD 2002, pp. 322-333, doi:10.1145/564691.564729.** [A]
- "a novel variant of branch-and-bound search, that reduces the high dimensional space quickly to a small
  candidate set." Exact. Closeness 2.

**R24. L. Kuffo, E. Krippner, P. Boncz, "PDX: A Data Layout for Vector Similarity Search," Proc. ACM Manag. Data
3(3), 2025, doi:10.1145/3725333.** [A]
- "PDX-BOND, an even more flexible dimension-pruning strategy, with good performance on exact search". Also:
  "these algorithms on the horizontal vector layout can lose to SIMD-optimized linear scans".
- OVERLAP: exact search on embeddings by pruning, CPU; also bears on the CPU baseline. Closeness 2.

**R25. S. Kashyap, P. Karras, "Scalable kNN Search on Vertically Stored Time Series," KDD 2011, pp. 1334-1342,
doi:10.1145/2020408.2020607.** [A]
- Progressive multi-resolution scan "using ... an unprecedentedly tight double-bounding scheme, involving not
  only lower, but also upper distance bounds." Closeness 2.

**R26. V. Ramani, A. Schlomer, A. Nayar, S. Ranu, J. M. Patel, P. Karras, "Panorama: Fast-Track Nearest
Neighbors," arXiv:2510.00566 (v4 2 Jul 2026).** [A]
- PCA-ordered incremental distances with strict lower bounds that prune once a bound passes the running k-th
  distance. A web snippet says it is exact at ε = 1 (not confirmed at source). Integrated into FAISS refine.
  Closeness 2.

**R27. H.-W. Zhang, Y. Dong, D. Xu, "Accelerating exact nearest neighbor search in high dimensional Euclidean
space via block vectors," Int. J. Intelligent Systems 2021, doi:10.1002/int.22692;** and **H.-W. Zhang, J. Feng,
"High Dimensional Exact K Nearest Neighbor Search Using Lower Bound Technique and Parallel Computing" (LBPC),
IEEE SMC 2023, pp. 76-81, doi:10.1109/SMC53992.2023.10394159, Xplore 10394159.** [A] both
- Multilevel Cauchy-Schwarz lower bounds with "multistep filtering"; LBPC parallelises it on a CPU.
  Closeness 1.

**R28. J. Kim et al., "ES4D: Accelerating Exact Similarity Search for High-Dimensional Vectors via Vector Slicing
and In-SSD Computation," IEEE ICCD 2022, pp. 298-306, doi:10.1109/ICCD56317.2022.00051.** [A]
- Exact k-NN near storage with two levels of early termination. Closeness 1.

### 2.5 Exact MIPS

**R29. F. Abuzaid, G. Sethi, P. Bailis, M. Zaharia, "To Index or Not to Index: Optimizing Exact Maximum Inner
Product Search," ICDE 2019, pp. 1250-1261, doi:10.1109/ICDE.2019.00114, Xplore 8731356** (arXiv:1706.01449). [A]
- "a hardware-efficient brute-force approach, blocked matrix multiply (BMM), can outperform the state-of-the-art
  MIPS solvers by over an order of magnitude, for some -- but not all -- inputs". MAXIMUS combines BMM with
  pruning; OPTIMUS picks a solver.
- OVERLAP: contribution 1's framing (a brute-force scan against pruned exact search, on a CPU). Closeness 2.

**R30. C. Teflioudi, R. Gemulla, O. Mykytiuk, "LEMP: Fast Retrieval of Large Entries in a Matrix Product," SIGMOD
2015, pp. 107-122, doi:10.1145/2723372.2747647;** C. Teflioudi, R. Gemulla, "Exact and Approximate Maximum Inner
Product Search with LEMP," ACM TODS 42(1), 2016, pp. 1-49, doi:10.1145/2996452. [M]
- Bucketed exact MIPS with length-based and coordinate bounds (from metadata and title; full text was
  bot-blocked). Closeness 1.

**R31. Y. Zhu et al., "GTS: GPU-based Tree Index for Fast Similarity Search," Proc. ACM Manag. Data 2(3), 2024,
doi:10.1145/3654945** (arXiv:2404.00966). [A] plus a grep of the full text
- GPU metric-space search with pivot (triangle-inequality) pruning, which is exact. Closeness 1.

## 3. How the certified window relates to the classic candidate sets (our derivation, not a source claim)

Take inner-product similarity, a bound |coarse_i − exact_i| ≤ delta that is the same for every candidate i,
s~_(K) as the K-th largest coarse score and s_(K) as the K-th largest exact score.

- Seidl-Kriegel r-optimal set: the candidates whose upper bound could reach the true K-th score,
  {coarse_i + delta ≥ s_(K)}, that is {coarse_i ≥ s_(K) − delta}. It is the smallest set any correct
  multi-step method must refine (R2, Lemma 2), and it needs s_(K), found by incremental exact scoring.
- Korn 1996 set: score the coarse top-K exactly and take s_min as the minimum exact score among them. The set is
  {coarse_i + delta ≥ s_min}. Since s_min ≤ s_(K), it contains the SK set.
- VA-file phase-1 set (R5's rule) with a uniform bound: keep i if its upper bound ≥ the K-th largest lower
  bound = s~_(K) − delta, i.e. {coarse_i ≥ s~_(K) − 2 delta}. This IS the paper's certified window. Since every
  coarse top-K item has exact ≥ s~_(K) − delta, s_min ≥ s~_(K) − delta, so Korn's set lies inside it.
- Hence SK-optimal ⊆ Korn ⊆ certified window. The empirical W_99 (the coarse-rank depth needed to contain the
  true top-K) is a different quantity again; it is neither the SK set nor the certified set.

What this suggests for the paper (no new measurement is needed; it is computable from the offline arrays already
held):
- Name the window as the VA-file filter rule with a uniform bound. Cite Weber 1998 and VA+ (R5).
- Report the SK-optimal count, |{coarse ≥ s_(K) − delta}|, beside the certified and W_99 counts. That separates
  the cost of the one-pass design (certified against SK) from the looseness of the bound (SK against W_99).
- Narrow the "to our knowledge" sentence because of EAHR (R13).

## 4. IEEE full text needed

| Xplore doc | Paper | What to check |
|---|---|---|
| 5438994 | Ramaswamy & Rose, TKDE 2011 (R8) | Whether the figures give VA-file candidates or vectors visited against bits per dimension on real data; datasets and dimensionality; K |
| 839456 | Berchtold et al., IQ-tree, ICDE 2000 (R7) | Whether the experiments report refinement (third-level) accesses against the compression level; whether the cost model gives an expected candidate count against bits |
| 8622493 | Beecks & Berrendorf, IEEE BigData 2018 (R4) | Definitions of filter- and refinement-optimality with several lower bounds; whether refinements per filter level are reported (the analogue of a 4/8/16-bit cascade) |
| 839411 | Weber, Böhm, Schek, ICDE 2000 poster (R6) | Parallel VA-file speedup; any bandwidth or scan-rate model |
| 985556, 1017736 | Cha et al., LPC-file and GC-tree, IEEE TMM 2002 | Whether they report vectors visited against bits on real image features beside the VA-file |
| 4445668 | Vu, Hua, Cheng, Lang, "Bounded Approximation," TKDE 2008 | Whether "bounded approximation" is a deterministic error bound that guarantees no false dismissals, and whether candidate counts are measured |
| 11539352 | Zhang, Ponzina, Rosing, FaTRQ, DATE 2026 (R22) | Whether the published version contains a deterministic "provably outside top-k" bound (the arXiv body is calibrated and approximate) |
| 10394159 | Zhang & Feng, LBPC, SMC 2023 (R27) | Low priority: data, dimensionality, parallel platform |

SING (9458657), SOFA (11112946) and MAXIMUS (8731356) were read through author or arXiv copies; they are not needed.

## 5. UNVERIFIED leads

- Kriegel, Kröger, Kunath, Renz, SSTD 2007 (R3): the content claim (adds upper bounds; incremental optimal
  refinement) comes only from search snippets. Springer is paywalled and the abstract field is elided. Check at
  source before citing it for upper bounds.
- The Panorama claim "exact at ε = 1": from a search snippet only.
- The Weber-Böhm-Schek "speedup by almost 30": from a search snippet only.
- D. Tang, "Accelerating exact similarity search on GPUs: strategies for distance calculation and K-selection,"
  HKUST dissertation, doi:10.14711/thesis-991013088359503412: metadata only (no year, no abstract). It may matter
  for contribution 1 (GPU exact search). Pass it to the agent covering contribution 1.
- DForest, "A Minimal Dimensionality-Aware Indexing for High-Dimensional Exact Similarity Search," TechRxiv
  doi:10.36227/techrxiv.23550093 (v1 2023, v4 2024): title from Crossref only; Semantic Scholar has no record.
- The `ordvec` Rust crate (docs.rs) appeared in a search for rank-safe dense retrieval and was not examined.
- K. Echihabi et al., "Return of the Lernaean Hydra," PVLDB 13(3), 2019, doi:10.14778/3368289.3368303: metadata
  only; it covers approximate methods with guarantees on Deep1B and SIFT.

## 6. Negative searches (nothing close found)

Run through web search, Crossref, OpenAlex, the arXiv API and Semantic Scholar between 2026-10-06 12:30 and 13:30.

- GPU VA-file: "GPU VA-file vector approximation file nearest neighbor CUDA exact refinement" (extended);
  "\"VA-file\" GPU parallel k-nearest neighbor search high-dimensional"; "\"vector approximation\" \"GPU\" kNN
  \"VA-File\" CUDA implementation paper" (extended); Semantic Scholar "VA-file GPU"; OpenAlex "VA-file GPU nearest
  neighbor", "approximation file GPU exact k nearest neighbor filter refine", "GPU vector approximation filtering
  exact nearest neighbor high-dimensional"; Crossref "GPU vector approximation file nearest neighbor search";
  Chinese query "基于GPU VA-File 高维 索引 最近邻 查询". Result: no GPU implementation of a VA-file or
  approximation-file scan with exact refinement. The only hits were the parallel VA-file on workstations (2000),
  a distributed VA-tree (J. Supercomputing 2012, doi:10.1007/s11227-012-0800-z) and SING (data series).
- Multi-step k-NN on GPU: "\"multi-step\" k-nearest neighbor GPU filter refinement optimal candidates
  embeddings". Result: no GPU implementation of Seidl-Kriegel optimal multi-step search.
- Certified or exact re-rank with a deterministic quantization bound on embeddings: arXiv API "certified AND
  top-k AND quantization", "\"error bound\" AND quantization AND reranking", "\"scalar quantization\" AND exact
  AND \"nearest neighbor\"", "exact AND top-k AND \"inner product\" AND GPU", "\"filter-and-refine\" AND vector";
  OpenAlex "certified top-k retrieval quantization", "lossless reranking compressed embeddings exact top-k",
  "scalar quantization inner product error bound exact top-k reranking embeddings"; web "exact top-k retrieval
  quantized embeddings deterministic error bound rerank candidates guaranteed recall 1.0 scalar quantization"
  (extended); "\"exact\" nearest neighbor \"quantized\" prefilter \"guarantee\" \"no false dismissals\" embeddings
  inner product int8 bound refine" (extended); "rank-safe dense retrieval quantized embeddings upper bound";
  "\"error-bounded\" quantization embeddings exact nearest neighbor rerank \"compressed domain\" inner product GPU";
  "GPU brute-force int8 scan exact rerank FP32 window error bound guarantee recall 1.0 embeddings 2026"
  (extended). Result: only EAHR (CPU, int8, 384-d) uses a deterministic bound to decide exact rescoring on text
  embeddings. Nothing does it on a GPU, and nothing sweeps code width.
- Window or candidate count against bits on text embeddings: OpenAlex "number of candidates refinement bits per
  dimension vector approximation file real data"; web "text embeddings int8 binary quantization rescoring
  oversampling factor recall measured bits per dimension paper arXiv 2025". Result: only industry blogs with
  empirical multipliers (R15, R16). The certified window against bits was measured only by VA+ (and VA-file) on
  1990s image features.
- Exact MIPS on a GPU with quantized or integer bounds: web "exact maximum inner product search GPU upper bound
  pruning quantized integer approximation 2023 OR 2024 OR 2025"; OpenAlex "exact maximum inner product search
  GPU", "exact top-k inner product search bound pruning". Result: no GPU successor to FEXIPRO's integer bounds
  beyond the already-known GAIPS and Xiang 2019.
- Mixed-precision exact k-NN on GPU tensor cores: web "GPU exact k-nearest neighbor mixed precision FP16 tensor
  cores filter error bound refine FP32 exactness guarantee" (extended). Result: flyKNNG (Ji & Wang, ICS 2022,
  doi:10.1145/3524059.3532368) is exact but uses no bound-driven filter; nothing else.
- Recent VA-file descendants: Crossref "VA-file vector approximation nearest neighbor" (2015 onwards) and "exact k
  nearest neighbor quantization lower upper bound filter refine" (2018 onwards). Result: only R4 and R27; SQUASH
  (Oakley & Ferhatosmanoglu, arXiv:2502.01528), a VA+-style OSQ for serverless search, is approximate (closeness 1).
- Also resolved and judged irrelevant: US 10,510,017 B2 (Verizon, "Method for approximate k-nearest-neighbor
  search on parallel hardware accelerators"; IVF-PQ ADC on GPU, no bound); IPDPS 2026 PCA+CAGRA (Wang,
  HoseinyFarahabady, Zomaya, doi:10.1109/IPDPS65963.2026.00032; approximate re-rank); Kuffo & Boncz,
  arXiv:2608.14648 (quantization for clustering).
