# Agent 5: forward-citation chase (2026-10-06)

Scope: who cites the draft's key references, filtered for exact/certified top-k with quantized
vectors, GPU exact scoring of embeddings, error-bounded compression of vectors, per-link/PCIe cost
models for GPU offload, and filter-and-refine on GPUs. Plus Semantic Scholar "recommended papers"
seeded with Das et al. 2026, Xiang et al. 2019 and GAIPS 2021.

Every record below was resolved in this session at Crossref, arxiv.org (export API), OpenAlex or
Semantic Scholar. Read depth: [F] full text opened and the statement found, [A] abstract read,
[M] metadata only.

## 1. Method and coverage

Tools: Semantic Scholar Graph API (`/paper/{id}/citations`, `/recommendations/v1/papers/forpaper`),
OpenAlex (`filter=cites:`), Crossref for metadata, arXiv export API, author/repository copies for
full text. Semantic Scholar was rate-limited throughout (HTTP 429 with backoff, shared IP with other
agents); OpenAlex exhausted its free daily budget after the citer pulls. All citer lists were
fetched completely before that. Filtering was by regular expressions over title + abstract (or
title only where no abstract existed), then manual reading of every hit's abstract.

| # | Seed | OpenAlex citers | S2 citers | S2-only (not in OpenAlex) | Filter applied | Relevant found |
|---|------|-----------------|-----------|---------------------------|----------------|----------------|
| 1 | Weber, Schek, Blott, VA-file, VLDB 1998 (S2 63eaeb0c…) | not indexed in OpenAlex (VLDB'98 proceedings absent; searched by title, author, year) | 1,861 (519 since 2015) | n/a | 2015-2026 and GPU/CUDA/embedding/quantiz/int8 (78 hits read) | Matsumoto & Yiu ICDM'15; Shan et al. RBE KDD'18 (both score 2) |
| 2 | Li et al., FEXIPRO, SIGMOD 2017 | 70 | 85 | 26 | all titles read | Zhang EAHR arXiv 2608.07152 (3); Abuzaid ICDE'19 (2); Ko et al. arXiv 2110.08919 (2) |
| 3 | Gao & Long, RaBitQ, SIGMOD 2024 (+arXiv record) | 82 | 150 | 76 | all titles read; abstracts for GPU/exact/bound/rerank | Xiao & Cao 2609.09854 (2); Simon et al. TECS'26 (2); Ghosh SIGIR'26 (2); ETAR 2609.01820 (2); Xiao 2605.17524 (2); MRVQ (1) |
| 4 | Wilkinson et al., SC24-W offload threshold | 1 | 0 | 0 | read | none (the one citer is a CPU-GPU simulation-software study, [M]) |
| 5 | Tao et al., SZ, IPDPS 2017 | 301 | 329 | 83 | embedding/vector/neural/retrieval/similarity/dot/homomorphic/in-compressed-domain (59 hits read) | KVComp arXiv 2509.00579 (3); Wu, Di et al. ICDE'26 (2); HoSZp arXiv 2408.11971 (2) |
| 6a | Xiang, Tang, Yang, SIGIR 2019 | 11 | 11 | 2 | all read | none closer than known work |
| 6b | GAIPS, SIGIR 2021 | 3 | 8 | 5 | all read | none |
| 7 | Jiao et al., QoI compression, PVLDB 2022 | 31 | 38 | 10 | all read | Wu, Di et al. ICDE'26 (2); QProR HPDC'26 (1) |
| 8 | Johnson, Douze, Jegou, FAISS GPU | 3,876 (2,647 from 2023) | 6,055 (4,241 from 2023) | 3,087 | 2023-2026 with several term groups (see §5); ~350 hits read | Mageirakos et al. 2605.15957 (3); Mackenzie & Moffat SIGIR-AP'23 (3, sub-claim 4); TileMaxSim (2); LiNR (2); SilverTorch (2); Sato 2606.27280 (2) |
| 9 | Seidl & Kriegel, SIGMOD 1998 (two OpenAlex records) | 473 | 520 | 93 | GPU/embedding/quantiz, and refine/multi-step/lower-bound since 2015 | none (all CPU, metric-space or time-series) |
| 10 | Das et al., arXiv 2608.28968 | 0 | 0 | 0 | | **no citers yet** (both APIs) |
| 11 | Xiao (Han), arXiv 2602.00079 | 0 | 0 | 0 | | **no citers yet** (both APIs) |
| R | S2 recommendations for Das (recent 100, all-cs 100), Xiang 2019 (recent 0, all-cs 100), GAIPS (recent 100, all-cs 100) | | 491 unique | | GPU AND key terms (74 hits read); exact/bound AND quantiz (16 read) | Matsumoto & Yiu ICDM'15 (2); Chimera 2608.23553 (2); FLASH-MAXSIM (2); Jian et al. 2008.02002 (2) |

## 2. Relevant papers, closest first

### 2.1 Mackenzie, J., & Moffat, A. "Lossy Compression Options for Dense Index Retention." SIGIR-AP 2023, pp. 185-194. doi:10.1145/3624918.3625316. [F] (author copy, jmmackenzie.io/pdf/mm23-sigirap.pdf)
Found via: FAISS citers (OpenAlex). Lossless coders gain about 10% on float32 dense indexes; they
then bin all coefficients of a dense index into 2^B bins (four binning schemes) and arithmetic-code
the bin indices, measuring ranking fidelity by RBO on three collections (Contriever-ArguAna 768-d,
DPR-Wiki, ANCE-MARCO). Their "FR (fixed range)" scheme is a uniform-width quantizer with a stated
per-value bound: "if the numeric mid-point of each bin is taken as the representative value ...
|x − x̂| ≤ (max(S) − min(S))/2^(B+1)". Table 3: for 256 FR bins (8-bit codes) a zero-order
arithmetic coder stores the 6,661,632-value Con-Arg index at **6.17 bits per value instead of 8.00**,
a 1.30x gain; equal-count "FD" bins get no entropy gain (8.00 bits).
OVERLAP: contribution 3, the entropy-coding measurement. The draft's "entropy coding adds 1.30x"
over a fixed-rate 8-bit uniform code on embeddings has a published, numerically matching precedent
(global range rather than per-dimension centre; 768-d Contriever rather than 1,536-d OpenAI). It
does not test prediction, SZ3 or SZx, does not explain the mechanism via lag-1 autocorrelation,
bounds no score, and does no GPU scoring. **Closeness 4 for the entropy-coding sub-claim, 3 for
contribution 3 overall.** Must be cited; the 1.30x should be framed as agreeing with it.

### 2.2 Zhang, C. "Exact Adaptive Hybrid Retrieval Without Fixed Top-L Cutoffs." arXiv:2608.07152, Aug 2026. [F]
Found via: FEXIPRO citers (S2 only). Hybrid dense+sparse RAG retrieval that returns exactly the
complete-list weighted-RRF top-K. Dense side uses "Per-Vector Scalar Quantization (PVS) [which]
assigns each vector its own Int8 scale and uses the quantization error to bound its original
float32 inner-product score. Items whose intervals determine their order require no raw-vector
access; ambiguous items are evaluated exactly in float32." Bound via Cauchy-Schwarz on residuals,
plus finite-precision conditions. Reports PVS cuts float32 evaluations by 75.3-99.97% versus full
scanning (TREC-DL 2020 median from 8,841,823 to 2,664) and beats per-dimension "scalar-quantization
intervals" by 1.3-2.4x. CPU only, bge-small 384-d, K = 20.
OVERLAP: the method (int8 code + deterministic score interval + FP32 refinement = exact top-K) and
partially contribution 2 (it measures how many rows need FP32 evaluation). It does not report the
certified-vs-empirical window as a function of code width, uses an L2 bound rather than
ε‖q‖₁, has no GPU, no bytes model. **Closeness 3.** Cite as a 2026 instance of certified int8
filter-and-refine for embeddings.

### 2.3 Mageirakos, V., André, J., Kabić, M., Wu, B., Chronis, Y., & Alonso, G. "To GPU or Not to GPU: Vector Search in Relational Engines." arXiv:2605.15957, May 2026 (PVLDB format). [F]
Found via: FAISS citers (S2 only). Vec-H (TPC-H + embeddings) on H100 over PCIe 5.0 (16-core EPYC
host), GH200 NVLink-C2C (72-core Neoverse V2) and DGX Spark. Exhaustive (FAISS brute-force) search
is exact. Key sentences: "When pcie is used for ENN, the performance is a tie with cpu on most
queries, with Q11, Q13, Q18 winning by 1.4×–3.7×" and "when the vector search involves moving data
and indexes, using the GPU is not the best option, even with fast interconnects." Queries are
batched into one GEMM; no per-query (Q = 1) analysis, no calibrated link model.
OVERLAP: contribution 1 / hypothesis H2 (GPU fed over PCIe does not beat the CPU for exact scoring).
Same qualitative finding in a different workload (batched SQL+VS, data copied per query). The draft's
calibrated per-link model at Q = 1 with three scopes and int8 is not in it. **Closeness 3.** Cite as
independent, consistent evidence for H2; it also points to Kabić et al., PVLDB 18(11) 2025
(relational, transfers 67-98% of runtime on PCIe) [M, via this paper's reference list].

### 2.4 Jiang, B., Yang, T., Liu, Y., Zhang, C., He, X., & Jin, S. "KVComp: A High-Performance, LLM-Aware, Lossy Compression Framework for KV Cache." arXiv:2509.00579, Aug 2025. [F]
Found via: SZ citers (S2 only). Error-controlled quantization ("a fixed relative error bound, which
translates into an absolute error bound for each unit") of LLM KV-cache vectors plus GPU Huffman
coding, with "cache-resident decompression ... that fuses decoding with matrix-vector
multiplication", sometimes faster than cuBLAS attention "with less data movement". They tried and
dropped SZ's Lorenzo predictor: it was effective for ratio but the predictor's sequential decode
conflicts with the dot-product direction, so "the computational cost ... outweighs the marginal
compression gains". V100 and RTX 4090.
OVERLAP: method framing of contribution 3 and the "scored in place" argument. Attention decode is
one query against N stored vectors, the same operation as the draft's scan. KVComp shows an
entropy-coded SZ-style code can be decoded inside a GEMV kernel, which weakens any wording that a
fixed-rate code is *required* to score in place (the draft should say fixed rate makes it simple and
random-access, not that entropy coding forbids it). It keeps entropy coding and drops prediction for
cost, while the draft finds prediction hurts on embeddings for ratio. No top-k, no bound on scores.
**Closeness 3.**

### 2.5 Sharma, A. "TileMaxSim: IO-Aware GPU MaxSim Scoring with Dimension Tiling and Fused Product Quantization." arXiv:2606.26439, Jun 2026. [A + full-text grep]
Found via: FAISS citers and Das recommendations. Roofline analysis of exact multi-vector (ColBERT)
MaxSim re-ranking on H100: naive code reaches 5-18% of HBM peak; IO-aware Triton kernels reach
80.2% and score 82M docs/s; I/O formulas IO_naive and IO_optimal given; rankings match reference.
OVERLAP: contribution 1, kernel scope only (bytes-from-HBM model of an exact re-rank on H100). Batched
multi-vector, no PCIe/streamed scope, no CPU-denominator study, no single-vector Q = 1. **Closeness 2.**
Related, same idea: Pony et al., FLASH-MAXSIM, arXiv:2605.29517 [A] (IO-aware fused exact MaxSim on
A100; INT8 path "trades exactness"). **Closeness 2.**

### 2.6 Xiao, W., & Cao, X. "When Does Low-Bit Quantization Preserve the Decisions of Vector Search?" arXiv:2609.09854, Sep 2026. [F, grep]
Found via: RaBitQ citers (S2 only). Bounds the probability a quantized comparison flips by the mass
of exact margins near zero plus residual tails; "standardized exact margins predict held-out ranking
and pruning flip rates"; certificates are statistical ("a held-out block certificate bounds the
selective failure risk"). Covers binary, RaBitQ, Lucene BBQ, PQ.
OVERLAP: contribution 2 in spirit (why some code widths preserve top-K and others do not), but
probabilistic, not a deterministic window; no rescoring-window widths. **Closeness 2.**
Same first author: Xiao, W. "Covariance Structure and Coordinate Heterogeneity Govern Binary
Quantization of Contrastive Embeddings." arXiv:2605.17524 [A]: per-coordinate variance
heterogeneity and off-diagonal covariance govern binary quantization of embeddings. Partial to the
mechanism side of contribution 3. **Closeness 2.**

### 2.7 Simon, T., Chen, Y.-C., & Chen, J.-J. "Fast Vector Search via Two-Step Binary Prefiltering and SIMD-Accelerated Rescoring." ACM Trans. Embedded Computing Systems, 2026. doi:10.1145/3820381. [A]
RaBitQ citer. Two-step flat scan: binary sketch prefilter, then SIMD float rescoring; 1.2M vectors,
>120x over scalar float32 at NDCG@100 0.99; Raspberry Pi results. Empirical shortlist, no bound, CPU.
OVERLAP: the two_stage pipeline shape and "bytes moved" motivation, CPU-only. **Closeness 2.**

### 2.8 Ghosh, R. "All the News That Fits in Bits: Learned Rotation-Aware Binary Projections for Efficient News Retrieval at NDTV." SIGIR 2026, pp. 4599-4603. doi:10.1145/3805712.3808484. [A]
RaBitQ citer. Binary shortlist then float rerank; measures shortlist depth needed for recall targets
("98% top-20 recall through a 50-candidate shortlist", "≥ 99.9% top-5 recall through a
200-candidate shortlist"); CPU only; RaBitQ-style corrections "consistently failed to improve".
OVERLAP: contribution 2's empirical-window measurement (W_99-like) for 1-bit codes; no certified
window. **Closeness 2.**

### 2.9 Rasyidi, M. A., & Alhussein, O. "Index-Free Dynamic Edge Retrieval with Energy-Tail-Aware Partial Scans" (ETAR). arXiv:2609.01820, Sep 2026. [A]
RaBitQ and FAISS citer. Low-precision partial-coordinate score estimate, then full-precision rerank of
"a fixed number of candidates"; 99.2% Recall@10; CPU/ARM. Fixed, uncertified window. **Closeness 2.**

### 2.10 Borisyuk, F., et al. "LiNR: Model Based Neural Retrieval on GPUs at LinkedIn." CIKM 2024, pp. 4366-4373. doi:10.1145/3627673.3680091. [A]
FAISS citer; also in Das recommendations. LinkedIn GPU retrieval with "full scans", "exhaustive GPU
searches" and "supporting larger indexes through quantization". Predecessor of Das et al. (shared
authors, e.g. Bingol). OVERLAP: GPU exhaustive quantized scoring in production; no bound, no link
model. **Closeness 2.** Related: Xue, B., et al. "SilverTorch" SIGIR 2026, pp. 2139-2149,
doi:10.1145/3805712.3809755 / arXiv:2511.14881 [A], "a fused Int8 ANN kernel" on GPU at Meta.
**Closeness 2.**

### 2.11 Matsumoto, T., & Yiu, M. L. "Accelerating Exact Similarity Search on CPU-GPU Systems." IEEE ICDM 2015, pp. 320-329. doi:10.1109/ICDM.2015.125. [F] (green OA copy, PolyU repository)
VA-file citer and GAIPS recommendation. Exact kNN: GPU computes distances (GEMM on query batches),
a threshold from a small sample prunes and "compresses" candidates, the CPU does a heap partial sort.
Discusses PCIe (~32 GB/s) as a constraint. No quantization, batched queries.
OVERLAP: the GPU-scan/host-select split of two_stage; precedes Xiang 2019. **Closeness 2.**

### 2.12 Wu, X., Di, S., Agarwal, T., Zhao, K., Liang, X., & Cappello, F. "Enabling Homomorphic Analytical Operations on Compressed Scientific Data with Multi-Stage Decompression." IEEE ICDE 2026, pp. 1519-1532. doi:10.1109/ICDE65706.2026.00117. [A]
Cites both SZ and Jiao. Analytical operations run directly on partially decompressed error-bounded
data. Earlier: Agarwal, T., et al. "HoSZp: An Efficient Homomorphic Error-bounded Lossy Compressor
for Scientific Data." arXiv:2408.11971 [A] ("negation, addition, multiplication, mean, variance ...
on the compressed data without the complete decompression step").
OVERLAP: the "compute in the compressed domain of an SZ-family code" framing; scientific fields, not
dot products against a query or top-k. **Closeness 2.**

### 2.13 Others read, closeness 1-2
- Petrov, A. V., Macdonald, C., & Tonellotto, N. "Efficient Recommendation with Millions of Items by Dynamic Pruning of Sub-Item Embeddings." SIGIR 2025, pp. 2102-2111. doi:10.1145/3726302.3729963. [A] "safe-up-to-rank K ... no potentially high-scored item is excluded"; CPU, PQ sub-item embeddings. Certified top-K, different mechanism. 2.
- Kuffo, L., Krippner, E., & Boncz, P. "PDX: A Data Layout for Vector Similarity Search." PACMMOD (SIGMOD) 2025, 1-26. doi:10.1145/3725333. [A] Exact search with dimension-pruning (PDX-BOND) on CPU; same group as known Kuffo et al. 2.
- Abuzaid, F., Sethi, G., Bailis, P., & Zaharia, M. "To Index or Not to Index: Optimizing Exact Maximum Inner Product Search." ICDE 2019, pp. 1250-1261. doi:10.1109/ICDE.2019.00114. [A] Blocked matrix multiply brute force beats MIPS indexes "for some-but not all-inputs". Framing only. 2.
- Ko, A., Keivanloo, I., Lakshman, V., & Schkufza, E. "Low-Precision Quantization for Efficient Nearest Neighbor Search." arXiv:2110.08919, 2021. [A] Integer-quantized distance metrics, 60% memory, +30% throughput, -2% recall. No bound. 2.
- Sato, K. "Exact and Deterministic Patch Descriptor Retrieval via Hierarchical Normalization." arXiv:2606.27280, 2026. [A] "provably exact branch-and-bound scan" via an admissible Cauchy-Schwarz upper bound on a trained split; CPU, 128-d descriptors. 2.
- Chen, Y., Liu, J., Meliou, A., & Yan, X. "Chimera: Efficient Multi-Vector Retrieval via GPU-CPU Co-Processing." arXiv:2608.23553, 2026. [A] Low-precision codes resident on GPU, high precision on host, collaborative scoring that "completely avoids vector data transfer". Approximate (recall-level). 2.
- Jian, X., Lu, J., Yuan, Z., & Li, A. "Fast top-K Cosine Similarity Search through XOR-Friendly Binary Quantization on GPUs." arXiv:2008.02002, 2020. [A] Exhaustive GPU search on binary codes. No bound. 2.
- Shan, Y., Jiao, J., Zhu, J., & Mao, J. "Recurrent Binary Embedding for GPU-Enabled Exhaustive Retrieval from Billion-Scale Semantic Vectors." KDD 2018. doi:10.1145/3219819.3220018 / arXiv:1802.06466. [A] Multi-GPU exhaustive bitwise scoring with "near-lossless k-NN selection". 2.
- Mohanty, S. S. "Optimizing Vector Embedding Storage and Indexing for AI at Scale ..." J. AI & Cloud Computing 2026. doi:10.47363/jaicc/2026(5)518. [A] Binary quantization + float32 rerank, "distribution-dependent error bounds for binary quantization". Low-tier venue. 1-2.
- Culatana, S., Huang, S.-E., & Li, K. "MRVQ ..." arXiv:2610.03651, Oct 2026. [A] Notable only for reporting that "a ranking-bound hypothesis misses its pre-specified acceptance criteria" (pre-registration style in this area). 1.
- Kamath S., S., et al. "Optimizing Retrieval-Augmented Generation Through Reranking and Vector-Store Quantization." IEEE TENSYMP 2026, pp. 1-5. doi:10.1109/TENSYMP68909.2026.11704082. [M] (no abstract available). Title-level overlap only. ?
- Ji, Z., & Wang, C.-L. "Efficient exact K-nearest neighbor graph construction for billion-scale datasets using GPUs with tensor cores" (flyKNNG). ICS 2022, 1-12. doi:10.1145/3524059.3532368. [A] Batched all-pairs; 1.
- Kim, J., et al. "ES4D." ICCD 2022, pp. 298-306. doi:10.1109/ICCD56317.2022.00051. [A] Exact kNN with early termination in an SSD. 1.
- Kamel, V., Yan, H., & Chester, S. "CLOVER." ICS 2025. doi:10.1145/3721145.3730415. [A] Exact kNN for low-dimensional spatial data on GPU. 1.
- Moreno, A. A., & Forster, C. H. "Bigger Is Not Always Better: Controlled Evaluation of Embedding Compression for Cybersecurity Question Answering." IEEE Access 2026. doi:10.1109/ACCESS.2026.3714239. [A] PCA + SQ/PQ/OPQ with exhaustive Faiss. 1.
- Huerga-Pérez, N., et al. "Memory Optimization of IVF Indices for RAG Systems Using FP8 Centroid Quantization." CCIS 2026. doi:10.1007/978-3-032-29254-4_18. [M] Different paper from the known arXiv:2505.00105 by the same first author. 1.
- Lindstrom, P. "Fixed-Rate Compressed Floating-Point Arrays." IEEE TVCG 20(12):2674-2683, 2014. doi:10.1109/TVCG.2014.2346458. [M] (surfaced by a Crossref lookup, not a seed citer). ZFP's fixed-rate random-access mode is the standard precedent for choosing fixed rate so data can be used in place; not in the brief's known list. Framing only. 2.

## 3. Papers scoring 4 or 5

- **Mackenzie & Moffat, SIGIR-AP 2023 (score 4 on the entropy-coding sub-claim of contribution 3).**
  Same measurement, same number: 8-bit uniform-width (error-bounded) binning of dense retrieval
  vectors, arithmetic-coded, 8.00 → 6.17 bits/value = 1.30x (Table 3). The rest of contribution 3
  (prediction hurts, SZ3, SZx, lag-1 autocorrelation mechanism) is not in it.

No paper scored 5. Nothing found touches contribution 4 (four-GPU shard scan) or the
pre-registration design.

## 4. IEEE full text needed

| Xplore doc | Paper | What to check |
|---|---|---|
| 11629307 | Wu, Di et al., ICDE 2026 (homomorphic operations on compressed scientific data) | Which three operation types; whether any is a dot product / inner product against an external vector or a top-k; whether the "intermediate decompressed data" is the quantization-code stage (SZ-style) and computed on GPU. |
| 11704082 | Kamath S. et al., TENSYMP 2026 (reranking + vector-store quantization) | No abstract anywhere. Check whether they rescore a quantized first pass with full precision, measure the window/candidate depth needed, or give any bound. |
| 8731356 | Abuzaid et al., ICDE 2019 (only if desired; arXiv 1706.01449 likely exists) | Whether their BMM-vs-index cost reasoning includes a bandwidth/bytes model; framing only. |
| 6876024 | Lindstrom, TVCG 2014 (ZFP fixed rate) | Exact wording on fixed-rate random access and in-place use, to cite for the fixed-rate design choice. |

(Matsumoto & Yiu ICDM 2015, doc 7373336, does not need Xplore: the author's accepted version was
read in full from the PolyU repository.)

ACM, not IEEE, but full text was obtained: Mackenzie & Moffat (author PDF). ACM papers read only at
abstract level that a Stevens ACM login could deepen: Simon et al. TECS 2026 (does the rescoring
depth have any bound?), Ghosh SIGIR 2026 (shortlist depths vs bits table), Petrov et al. SIGIR 2025.

## 5. Negative results (searches that found nothing close)

- VA-file citers 2015-2026 (519 records): GPU|CUDA|embedding|quantiz|int8|8-bit → 78 hits, none
  combines a VA-file-style bound with GPU scoring of text embeddings or a link cost model.
- Seidl & Kriegel citers (473 OpenAlex + 520 S2): GPU|embedding|CUDA|quantiz → only FPGA kNN
  (CHIP-KNNv2) and unrelated; refine|multi-step|lower-bound since 2015 → all CPU, time-series,
  graph or metric-space work. No GPU multi-step kNN on embeddings.
- Wilkinson et al. SC24-W: one citer (OpenAlex), zero (S2). No one has extended the offload-threshold
  study to vector scoring.
- Das et al. arXiv 2608.28968 and Xiao arXiv 2602.00079: zero citers in both OpenAlex and S2.
- Xiang 2019 / GAIPS citers (19 unique): none is a later GPU exact-scoring or quantized-certified paper.
- FAISS citers 2023-2026 (S2 4,241, OpenAlex 2,647), queries that returned nothing at closeness ≥ 3
  besides those above:
  - (GPU|accelerator) AND (exact|brute-force|exhaustive|int8|8-bit|rerank|rescore|bandwidth|PCIe|
    roofline|performance model|error bound|guarantee|offload|CPU-GPU|scalar quantiz|cost model)
  - (exact|brute|exhaustive|lossless|certif|guarantee) AND (quantiz|int8|8-bit|low-precision|
    compress|binary) AND (vector|embedding)
  - (rerank|rescore|refine) AND (quantiz|int8|8-bit|binary|low-precision|FP8|FP16)
  - (PCIe|offload|roofline|performance model|cost model|bytes moved|data movement|memory-bound)
  - (certif|safe-up-to-rank|provably exact|exactness|no false dismissal|filter-and-refine|upper-bound
    pruning) AND (vector|embedding|nearest|inner product|MIPS)
  - (single query|one query|batch size 1|small batch|online query) AND GPU AND CPU → nothing on Q = 1
    exact scoring offload.
  - (when to GPU|GPU or not|CPU vs GPU|break-even|crossover) → only Mageirakos et al.
- SZ citers: nothing applies SZ-family error-bounded quantization to text embeddings or to
  similarity/top-k scoring; the closest are KVComp (KV cache) and the homomorphic-compression line.
- Jiao (QoI) citers: no QoI work treats a dot product with a query, a ranking or top-k as the
  quantity of interest.
- S2 recommendations (491 unique) filtered for GPU AND (exact|quantiz|rerank|bandwidth|PCIe|bound|
  certif|offload|compress), and for (exact|certif|bound) AND (quantiz|compress) AND (vector|
  retrieval): no deterministic-bound GPU embedding scorer, no per-link model at Q = 1.
- Searched specifically and not found anywhere in the chased sets: a certified rescoring window
  reported as a function of code width (16/8/4/1-bit); a measured comparison of SZ3 or SZx on text
  embeddings; a calibrated-in-binary per-link (H2D/HBM/D2H + launch constant) model for single-query
  exact embedding scoring; a multi-GPU single-node shard scan of embeddings framed for MPI.

## 6. UNVERIFIED leads

- Rodriguez, A., & Burtscher, M. "FitFloat: Read/Write Random-Access Compressed Floating-Point Arrays
  for GPUs." Appears in S2 recommendations (GAIPS, recent) with no year, venue or IDs; not on arXiv or
  Crossref by title. Could matter for the fixed-rate/random-access framing. Unresolved.
- Fallin, A., & Burtscher, M. "Structural-Similarity-Preserving Lossy Data Compression for CPUs and
  GPUs." S2 record (cites SZ) without year/venue/IDs; Crossref shows other Burtscher-group titles but
  not this one. Unresolved.
- Muhr, D., & Affenzeller, M. "Hybrid (CPU/GPU) Exact Nearest Neighbors Search in High-Dimensional
  Spaces." IFIP AICT 2022, doi:10.1007/978-3-031-08337-2_10. Metadata resolved in OpenAlex [M]; no
  abstract (Springer page blocked, not in S2 FAISS citers). Title suggests CPU/GPU exact NN; check.
- Kabić, M., Wu, B., Dann, J., & Alonso, G. "Powerful GPUs or Fast Interconnects: Analyzing
  Relational Workloads on Modern GPUs." PVLDB 18(11):4350-4363, 2025, doi:10.14778/3749646.3749698.
  Seen only in Mageirakos et al.'s reference list; not independently resolved (OpenAlex budget
  exhausted). Relational, but a per-interconnect GPU study.
- Tsai, C.-Y., Huang, C.-H., & Tsao, A.-H. "GPU-accelerated multi-resolution exhaustive search
  algorithm for real-time keypoint descriptor matching in high-dimensional spaces." IET Computer
  Vision 2016, doi:10.1049/iet-cvi.2015.0137 (VA-file citer). [M]; may be a GPU filter-and-refine
  scan with a bound; abstract not available.
