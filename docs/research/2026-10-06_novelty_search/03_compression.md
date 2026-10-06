# Agent 3: error-bounded compression, compressed-domain computation, QoI, embeddings

Searched 2026-10-06. Scope: prior art for contribution 3 and the data-reduction framing (SZ family, ZFP, MGARD, SZx,
cuSZ/cuSZp, FZ-GPU applied to embeddings, vectors and AI data; computation on compressed data; QoI preservation of
rankings and neighbours; why prediction fails on embeddings; lossless compression of embeddings and indexes).

Method: OpenAlex `works?search=` (primary, about 40 queries), arXiv API and arXiv abs/HTML pages, Crossref
`works/<doi>` and `query.bibliographic`, doi.org redirects for Xplore document numbers, WebSearch (about 20 queries),
WebFetch and `pdftotext` for full text. Semantic Scholar returned HTTP 429 for most calls; two calls succeeded (the
EmbdC records). DBLP did not return JSON. Every record below was resolved at source in this session.

Read depth: [F] full text opened and the statement found; [A] abstract read; [M] metadata only.
Closeness: 1 to 5, 5 = would make one of our claims not novel.

---

## 1. Verdict by contribution

- **Contribution 3 (what prediction, entropy coding, SZ3, SZx add on embeddings at the same lossy ε).** Not
  pre-empted as a measurement, but two sub-claims are no longer new and must be worded around the prior art:
  - *An SZ-family compressor applied to text embeddings at a lossy bound* has been published: LAM (arXiv
    2609.32256, 26 Sep 2026, Argonne SZ group with Sheng Di) runs cuSZp on 768-d bge-base embeddings at relative
    bounds 0.001 to 0.03 and reports codec ratios 3.90x to 9.46x with recall@10. So "to our knowledge the first lossy
    SZ ratios on embeddings" would be false. Xiao (known) is still only zero-error or ~1e-6 truncation.
  - *The mechanism (prediction fails because embedding coordinates are uncorrelated)* is stated qualitatively by
    Feng et al. SC24 (already credited, but this passage is new to us) for DLRM embeddings, and by Ye, Di, ..., Yu
    (arXiv 2511.05770, the instructor is last author) for FL gradients. Our numbers (lag-1 autocorrelation ~0.001,
    the half-bit penalty, entropy coding 1.30x, SZ3 best with predictor off, SZx 1.66x, the ~1.3x price of a
    fixed-rate scorable code) on 1,536-d text embeddings remain unreported anywhere I could find.
  - *Giving up prediction and entropy coding to compute in place* is a published design choice: PackKV (IEEE IPDPS
    2026, same SZ community) rejects both in favour of bit-packing so dequantization fuses into a GPU mat-vec that
    beats cuBLAS; Martel's BLAZ (IEEE BDCAT 2022) is a fixed-rate lossy format with dot products against partly
    uncompressed matrices; ZFP's fixed-rate mode (TVCG 2014) exists for random access. Cite them as precedent.
- **Compressed-domain scoring with a prescaled query (method).** Homomorphic error-bounded compression is an active
  SZ-group line (HoSZp, SZOps SC24-W, hZCCL SC24 with Yu, ghZCCL ICS 2025, PyBlaz SC23-W, oHC IPCCC 2025). PyBlaz
  already computes dot product and cosine similarity in compressed space on GPU (block DCT, no deterministic bound);
  HoSZp uses the same 2ε quantizer but its reductions are only partially homomorphic. None applies it to embedding
  retrieval, and none pairs it with a certified top-K. Ours is the simplest instance (a linear functional on
  fixed-rate SZ codes), which is a fair thing to say.
- **Contribution 2 (certified window).** Outside my scope but found while searching QoI and ranking preservation:
  EAHR (arXiv 2608.07152, Aug 2026) does int8 per-vector deterministic score intervals plus exact float32
  rescoring of ambiguous items to return the exact top-K, on CPU at 384-d, and even compares a
  "scalar-quantization intervals" baseline. LAM Appendix K.1 computes the share of queries whose top-k is provably
  invariant under a coordinatewise quantization bound (0.00% at k = 10). The information-theory ancestor is
  Ochoa/Ingber/Weissman (IEEE DCC 2013, 2014; IEEE TIT 2015, 2016): compressed signatures that answer similarity
  queries with zero false negatives, with false positives settled by retrieving the full sequence. Our measured
  window widths by code width on 1M 1,536-d vectors at three scales are still new as measurements.
- **Contribution 1.** Peripheral to my scope, but LAM measures hardware constants by microbenchmark and reports an
  exact scan at "229 GB/s, 97% of measured triad bandwidth" on a GB10; PackKV and KVComp report fused compressed
  mat-vec throughput against cuBLAS with less memory bandwidth. Pass to the agent covering contribution 1.

---

## 2. Main table (closest first)

| # | Paper | Venue | Depth | Overlaps | Score |
|---|---|---|---|---|---|
| 1 | Sun et al., LAM | arXiv 2609.32256 (2026-09-26) | F | C3 (cuSZp on text embeddings, lossy), C2 (top-k invariance under quantization bound), C1 (measured constants) | 4 |
| 2 | Zhang, EAHR (PVS) | arXiv 2608.07152 (2026-08-07) | F | C2 / method: int8 deterministic intervals + exact fp32 rescoring = exact top-K | 4 |
| 3 | Feng et al. (known), passage on embedding correlation | SC24, 10.1109/SC41406.2024.00095 | F | C3 mechanism: "spatial correlation is minimal" in embedding vectors | 4 (mechanism sub-claim) |
| 4 | Jiang et al., PackKV (+ KVComp preprint) | IEEE IPDPS 2026, pp. 598-611 | F (arXiv HTML) | Method: error-bounded quant, no prediction, no entropy coding, fused GPU mat-vec vs cuBLAS | 3 |
| 5 | Ye, Di, ..., Yu, gradient-aware EBLC | arXiv 2511.05770 (2025) | F | C3 mechanism: Lorenzo/interpolation ineffective on weakly correlated ML tensors | 3 |
| 6 | Ochoa, Ingber, Weissman; Ingber, Courtade, Weissman; Steiner et al. | IEEE DCC 2013, DCC 2014, Allerton 2013, IEEE TIT 2015, 2016 | F (DCC 2014), A (rest) | C2 framing: zero-false-negative similarity queries on compressed data, verify by retrieval | 3 |
| 7 | Agarwal et al., PyBlaz | SC23-W (DRBSD) pp. 254-262; arXiv 2406.11209 | F (arXiv) | Method: dot product and cosine similarity directly on compressed arrays, GPU | 3 |
| 8 | Agarwal et al., HoSZp / SZOps | arXiv 2408.11971; SC24-W pp. 260-269 | F (HoSZp), A (SZOps) | Method: SZ 2ε quantizer, operations without decompression, covariance | 3 |
| 9 | Martel, BLAZ "Compressed Matrix Computations" | IEEE BDCAT 2022, pp. 68-76 | A | Method: fixed-rate lossy format, dot product with partly uncompressed operand | 3 |
| 10 | Jiang et al., EmbdC | IEEE DCC 2026 (p. 441) and IEEE CCGrid 2026 (pp. 126-135) | A | C3: error-bounded lossy compression of (video LLM) embeddings, 21.91x | 2-3 |
| 11 | Wang, Ye, Yu, NCCLZ | HPDC 2026 pp. 577-578; arXiv 2605.12396 | A | C3: quantization decoupled from entropy coding; fixed-length vs Huffman selector | 2 |
| 12 | Huang et al., hZCCL / ghZCCL | SC24 pp. 1-15 (Yu 3rd author); ICS 2025 pp. 43-56 | A | Method: homomorphic compression avoids decompress-operate-compress | 2 |
| 13 | Fallin, Burtscher, oHC | IEEE IPCCC 2025, pp. 1-7 | F | Method/C2: compact lossy "index file" selects chunks, then retrieve and decompress | 2 |
| 14 | Calver, runtime-certified quantized attention | arXiv 2605.20868 | A | C2 analogue: INT8 keys, per-step bounds, FP16 originals in host RAM for exact fallback | 2 |
| 15 | Zhou et al., quantization damage on retrieval | arXiv 2609.24322 | A | C2: top-1 survives only if gap > 2x largest rounding error | 2 |
| 16 | Ren et al., cluster-preserving particle compression | arXiv 2604.18801 | A | QoI = proximity links near a threshold | 2 |
| 17 | Lindstrom, fixed-rate ZFP | IEEE TVCG 20(12):2674-2683, 2014 | A | Vocabulary for "fixed rate"; random access | 2 |
| 18 | Elgohary et al., Compressed Linear Algebra | PVLDB 9(12):960-971, 2016 | A | Mat-vec directly on compressed (lossless) data | 2 |
| 19 | Grützmacher, Anzt, Quintana-Ortí, Ginkgo accessor | Softw. Pract. Exper. 53(1):81-98 | A | Bytes framing: storage format decoupled from arithmetic for memory-bound BLAS | 2 |
| 20 | Ainsworth et al. MGARD QoI; Wu et al. SC24; Liu et al. QPET | SISC 41(4) 2019; SC24; arXiv 2412.02799 | A | QoI framework beyond Jiao; linear/derivable QoIs, progressive retrieval | 2 |
| 21 | Ren et al., DecoupleVS (v1 title "COMPASS") | arXiv 2604.09173 | F (fetch) | Lossless vector data; XOR-delta gives no benefit on 8-bit vectors | 2 |
| 22 | Bordawekar et al., EFloat | arXiv 2102.02705 | A | Entropy-coded float for embedding models, NDCG on similarity queries | 2 |
| 23 | Aguerrebere et al., LVQ | PVLDB 16(11):3433-3446, 2023 | A | Scalar quantization for "reduced effective bandwidth" in similarity search | 2 |
| 24 | Ma et al. (Yu), MoE-Compression | arXiv 2509.07727 | A | SZ3/cuSZp to cut host-GPU transfer of LLM experts | 1-2 |
| 25 | Zhou, Lin, Ren, IsoBN | AAAI 2021, arXiv 2005.02178 | A | Caution for C3: BERT [CLS] dims show "high correlation between different dimensions" | 1 (but see note) |
| 26 | Krasowska et al., compressibility vs correlation | arXiv 2111.13789 (DRBSD 2021) | A | Method support for the C3 mechanism measurement | 1 |
| 27 | Others: ZipNN (IEEE CLOUD 2025), Severo et al. (arXiv 2501.10479), May et al. (NeurIPS 2019), DeepSZ (HPDC 2019), COMET (VLDB 2022), FedSZ (ICDCS 2024), Underwood et al. (arXiv 2403.15953), IISWC 2025 activation compression (Yu), Okajima & Yoshida (arXiv 2606.11780), FRaZ (IPDPS 2020), cuSZp (SC23) | various | A | Context only | 1 |

---

## 3. Records in detail

### 3.1 LAM, closeness 4
B. Sun, L. Chen, A. A. Chowdhury, X. Ma, C.-H. Yang, M. Xia, S. Zawad, S. Di, R. Kettimuthu, H. Zheng, R. Thakur,
V. Vishwanath, F. Yan, "LAM: Efficient Lossy Agent Memory Framework With A Retrieval-Score Error Bound,"
arXiv:2609.32256 (v1 26 Sep 2026; no venue stated). [F] (arXiv HTML).
- What: deduplicates agent-memory records whose embeddings lie within ℓ2 distance δ, proves a score-deficit bound
  by Cauchy-Schwarz, and compresses the retained embeddings with cuSZp ("L2, error-bounded byte compression. We
  compress retained embeddings with cuSZp (Huang et al., 2023) under a relative codec error bound").
- Table 20 (5,882 bge-base-en-v1.5 vectors, D = 768, unit-normalized): "cuSZp/fixed, ε_b = 0.03 ... 9.46x",
  "ε_b = 0.01 ... 6.53x", "ε_b = 0.003 ... 4.94x", "ε_b = 0.001 ... 3.90x", against "int8 (per-vector) ... 3.96x" and
  sign-binary 30.72x, with recall@10 for each.
- Appendix K.1: "For unit queries a coordinatewise tolerance gives |Δcos| ≤ 2ε√D"; Table 24 gives the share of
  1,536 LoCoMo queries whose top-k is provably invariant: at ε = 0.001, 15.62% (k = 1), 0.59% (k = 3), 0.00% (k = 10).
  Section 2.4: "the bound therefore certifies score perturbation, not rank: it is not a retrieval guarantee."
- Appendix F.11 and G: "Exact search is a matrix-vector product: at a million survivors it reaches 229 GB/s, 97% of
  measured triad bandwidth"; hardware constants are "kernel microbenchmarks" on a GB10.
- OVERLAP: C3 partial (an SZ-family codec on text embeddings at lossy bounds, with retrieval quality; no SZ3/SZx
  comparison, no prediction or entropy-coding decomposition, no correlation analysis). C2 partial (they measure how
  rarely a quantization bound certifies top-k without rescoring; they do not rescore a window). C1 partial (measured
  constants and a bandwidth-bound exact scan; no PCIe scope, no H100). Closeness 4 because it is from the SZ group,
  ten days old, and the grader's community will know it.

### 3.2 EAHR / Per-Vector Scalar Quantization, closeness 4 (contribution 2, outside my scope)
C. Zhang, "Exact Adaptive Hybrid Retrieval Without Fixed Top-L Cutoffs," arXiv:2608.07152 (7 Aug 2026). [F] (PDF).
- "Per-Vector Scalar Quantization (PVS) assigns each vector its own Int8 scale and uses the quantization error to
  bound its original float32 inner-product score. Items whose intervals determine their order require no raw-vector
  access; ambiguous items are evaluated exactly in float32." The bound is Cauchy-Schwarz on the residuals:
  q·v − q̂·v̂ ≤ ‖e_q‖₂‖v‖₂ + ‖q̂‖₂‖e_v‖₂. A "scalar-quantization intervals" generator is a compared baseline (1.302 to
  2.388 times slower than PVS). 384-d vectors, BEIR and TREC-DL, Qdrant, Apple M4 Pro CPU.
- OVERLAP: covers the *idea* of the certified two-stage pipeline (deterministic int8 intervals, exact fp32 rescoring,
  exact top-K). Not covered: per-dimension SZ quantizer with ‖q‖₁ bound, window-width measurement by code width,
  1M x 1,536-d, GPU, bytes model. Hand to the contribution-2 agent; the paper must cite it.

### 3.3 Feng et al. SC24 (already credited), new passage, closeness 4 for the mechanism sub-claim
H. Feng, B. Zhang, F. Ye, M. Si, C.-H. Chu, J. Tian, C. Yin, Z. Deng, Y. Hao, P. Balaji, T. Geng, D. Tao,
"Accelerating Communication in Deep Learning Recommendation Model Training with Dual-Level Adaptive Lossy
Compression," SC24, doi:10.1109/SC41406.2024.00095, arXiv:2407.04272. [F] (arXiv v3 HTML, Sec. III-B).
- Quote: "However, DLRM embedding vectors are markedly different from scientific data. In a batch of embedding
  vectors, the spatial correlation is minimal, both within individual vectors and among neighboring ones. It is
  attributed to the independence of data points across dimensions within an embedding vector and the random order of
  the vectors. In contrast, the use of prediction can even result in False Prediction."
- Their codec: vector-level LZ plus Huffman; embeddings are 32/64-d Criteo tables with many repeated vectors (19.9x on
  Terabyte, driven by repetition). No computation on compressed data.
- OVERLAP: states the qualitative mechanism of C3 (both previous-dimension and previous-row prediction) for DLRM
  embeddings. Our claim must be "we quantify, on text embeddings, what Feng et al. observed qualitatively on DLRM
  embeddings", not "we find that prediction fails".

### 3.4 PackKV (IEEE IPDPS 2026) and KVComp (arXiv), closeness 3
B. Jiang, T. Yang, Y. Liu, X. He, S. Di, S. Jin, "PackKV: Reducing KV Cache Memory Footprint through LLM-Aware Lossy
Compression," IEEE IPDPS 2026, pp. 598-611, doi:10.1109/IPDPS65963.2026.00057 (Xplore 11575427); arXiv:2512.24449.
[F] (arXiv HTML, via fetch). Predecessor: B. Jiang, T. Yang, Y. Liu, C. Zhang, X. He, S. Jin, "KVComp: A
High-Performance, LLM-Aware, Lossy Compression Framework for KV Cache," arXiv:2509.00579 (2025). [F].
- PackKV: relative error bound with "actual scale = rel_quant_scale×(max_value−min_value)" and
  "rel_error_bound=rel_quant_scale/2" (the SZ 2ε bin); rejects prediction and entropy coding: "we need an ultra-light
  decompressor that exploits the low-entropy distributions of quantized data... Bit-packing best matches these
  constraints". Dequantization is fused into the dot product in registers; abstract: "average throughput improvement
  of 75.7% for K and 171.7% for V across A100 and RTX Pro 6000 GPUs, compared to cuBLAS matrix-vector multiplication
  kernels, while demanding less GPU memory bandwidth."
- KVComp keeps Huffman and rejects Lorenzo because "the computational patterns of the Lorenzo predictor and Huffman
  encoding direction conflict with each other"; its kernel "operates on compressed data that loads significantly less
  data from global memory compared to loading original data by cuBLAS."
- OVERLAP: the method's design rationale (fixed-length, no prediction, so the GPU can score in place and move fewer
  bytes) is published, for attention scores q·Kᵀ, which are one-query inner-product scans. Not covered: retrieval,
  top-K exactness, a deterministic score bound, PCIe scopes, embeddings.

### 3.5 Ye et al., gradient-aware EBLC, closeness 3
Z. Ye, S. Di, J. Wang, Z. Zhong, Z. Zhang, X. Yu, "An Efficient Gradient-Aware Error-Bounded Lossy Compressor for
Federated Learning," arXiv:2511.05770 (Nov 2025, "Preprint version"). [F].
- "existing EBLC methods (e.g., SZ), originally designed for smooth scientific data with strong spatial locality,
  rely on generic predictors such as Lorenzo and interpolation ... Gradient tensors, in contrast, exhibit low
  smoothness and weak spatial correlation, rendering these predictors ineffective and leading to poor compression
  ratios." Fix: a cross-round temporal predictor, up to 1.53x over SZ3.
- OVERLAP: same mechanism argument on a different AI tensor, by the instructor's group. Cite next to Feng et al.

### 3.6 Similarity queries on compressed data (Weissman group), closeness 3
- I. Ochoa, A. Ingber, T. Weissman, "Compression Schemes for Similarity Queries," DCC 2014, pp. 332-341,
  doi:10.1109/DCC.2014.37 (Xplore 6824441). [F] (author copy). "We impose the restriction that false negatives are not
  permitted ... false positives do not cause an error per se as the precise level of similarity is assessed upon
  retrieval of the full sequence from the large database." The LC-△ scheme stores a lossy code plus d(x, x̂) and
  answers "maybe" iff d(x, x̂) − D ≤ d(x̂, y) ≤ d(x, x̂) + D (triangle inequality).
- I. Ochoa, A. Ingber, T. Weissman, "Efficient similarity queries via lossy compression," Allerton 2013,
  pp. 883-889, doi:10.1109/Allerton.2013.6736618. [A]
- A. Ingber, T. A. Courtade, T. Weissman, "Quadratic Similarity Queries on Compressed Data," DCC 2013, pp. 441-450,
  doi:10.1109/DCC.2013.52 (Xplore 6543080); and "Compression for Quadratic Similarity Queries," IEEE TIT
  61(5):2729-2747, 2015, doi:10.1109/TIT.2015.2402972 (Xplore 7039228). [A] "queries can be answered reliably if and
  only if the compression rate exceeds a given threshold - the identification rate".
- F. Steiner, S. Dempfle, A. Ingber, T. Weissman, "Compression for Quadratic Similarity Queries: Finite Blocklength
  and Practical Schemes," IEEE TIT 62(5):2737-2747, 2016, doi:10.1109/TIT.2016.2535172. [A] Shape-gain quantization.
- OVERLAP: the certified-filter-then-verify idea in the compression literature (threshold queries on a distance
  metric, not top-K inner product; no GPU, no embeddings). A natural IEEE citation for the grader.

### 3.7 PyBlaz, closeness 3
T. Agarwal, H. Dam, P. Sadayappan, G. Gopalakrishnan, D. Ben Khalifa, M. Martel, "What Operations can be Performed
Directly on Compressed Arrays, and with What Error?" SC'23 Workshops (DRBSD), pp. 254-262,
doi:10.1145/3624062.3625122; extended arXiv:2406.11209. [F] (arXiv HTML).
- Operations in compressed space: "negation, element-wise addition, addition of a scalar, multiplication by a scalar,
  dot product, mean, covariance, variance, L2 norm, cosine similarity, structural similarity index measure (SSIM),
  and approximate Wasserstein distance." Blockwise DCT, coefficients binned to int8/int16 per block; runs on GPU via
  PyTorch. No deterministic bound on dot product; scientific data only.
- OVERLAP: compressed-domain dot product and cosine similarity on GPU already exist; ours differs by fixed-rate SZ
  codes with a deterministic ‖q‖₁ bound and an exact top-K.

### 3.8 HoSZp and SZOps, closeness 3
- T. Agarwal, S. Di, J. Huang, Y. Huang, G. Gopalakrishnan, R. Underwood, K. Zhao, X. Liang, G. Li, F. Cappello,
  "HoSZp: An Efficient Homomorphic Error-bounded Lossy Compressor for Scientific Data," arXiv:2408.11971 (2024). [F]
  Quantizer ⌊(a+ε)/(2ε)⌋, 1-D Lorenzo, blockwise fixed-length encoding; operations include "covariance, SSIM";
  CPU only. oHC (3.12) describes it: "bivariate and reduction operations are only partially homomorphic, requiring
  the data to be partially decompressed".
- Same authors, "SZOps: Scalar Operations for Error-bounded Lossy Compressor for Scientific Data," SC24-W,
  pp. 260-269, doi:10.1109/SCW63240.2024.00042 (Xplore 10820650). [A]
- OVERLAP: the same 2ε quantizer computed on without full decompression; no embeddings, no inner product with an
  external query, no ranking.

### 3.9 BLAZ, closeness 3
M. Martel, "Compressed Matrix Computations," IEEE/ACM BDCAT 2022, pp. 68-76, doi:10.1109/BDCAT56447.2022.00016
(Xplore 10061876); arXiv:2202.13007. [A] "a new lossy, fixed-rate compression technique for 2D-arrays ... makes it
possible to perform basic linear algebra operations such as addition, multiplication by a constant among compressed
matrices and dot product and matrix multiplication among partly uncompressed matrices."
- OVERLAP: fixed-rate lossy code plus dot product with an uncompressed operand is exactly the structure of our
  prescaled-query scoring. Error bound behaviour unknown from the abstract (IEEE full text needed).

### 3.10 EmbdC, closeness 2-3
B. Jiang, T. Yang, Y. Liu, X. He, S. Di, S. Jin, "EmbdC: Error-Bounded Lossy Video Embedding Compression for
On-Device LLM Inference," IEEE CCGrid 2026, pp. 126-135, doi:10.1109/CCGrid68966.2026.00022 (Xplore 11619056); short
version in IEEE DCC 2026, p. 441, doi:10.1109/DCC66757.2026.00068 (Xplore 11510456). [A] "EmbdC achieves an average
compression ratio of 21.91x". DCC abstract: "no compression solution exists to address the high dimensionality and
unique layout of these embeddings."
- OVERLAP: error-bounded lossy compression of "embeddings" at IEEE venues in 2026. These are intermediate video
  features (spatially and temporally correlated), not retrieval embeddings; whether prediction helps there is the
  question to check in full text.

### 3.11 NCCLZ, closeness 2
J. Wang, Z. Ye, X. Yu, "NCCLZ: Compression-Enabled GPU Collectives with Decoupled Quantization and Entropy Coding,"
HPDC 2026 (poster), pp. 577-578, doi:10.1145/3806645.3820073; arXiv:2605.12396. [A] "decouples lossy quantization from
lossless entropy coding ... choose among raw transmission, fixed-length packing, and GPU Huffman coding."
- OVERLAP: the instructor treats "quantization alone vs quantization + entropy coding" as a separable design axis; C3
  measures the same split on embeddings. Cite it.

### 3.12 Homomorphic collectives and oHC, closeness 2
- J. Huang, S. Di, X. Yu, Y. Zhai, J. Liu, Z. Jian, X. Liang, K. Zhao, X. Lu, Z. Chen, F. Cappello, Y. Guo,
  R. Thakur, "hZCCL: Accelerating Collective Communication with Co-Designed Homomorphic Compression," SC24, pp. 1-15,
  doi:10.1109/SC41406.2024.00110 (Xplore 10793125). [A] "enables operations to be performed directly on compressed
  data, saving the cost of time-consuming decompression and recompression."
- J. Huang, S. Di, Y. Huang, Z. Chen, F. Cappello, Y. Guo, R. Thakur, "ghZCCL: Advancing GPU-aware Collective
  Communications with Homomorphic Compression," ICS 2025, pp. 43-56, doi:10.1145/3721145.3733642. [A]
- A. Fallin, M. Burtscher, "Omni-Homomorphic Compression for Large Scientific Datasets," IEEE IPCCC 2025, pp. 1-7,
  doi:10.1109/IPCCC66453.2025.11304690. [F] (author PDF). An "index file" that is "an extremely lossy and compact
  representation" decides "which chunks of the main data" to download and decompress: a filter-and-refine pattern
  over compressed scientific data.

### 3.13 Certified or bounded quantized scoring, closeness 2 (contribution 2 context)
- D. Calver, "Runtime-Certified Bounded-Error Quantized Attention," arXiv:2605.20868 (2026). [A] "INT8 keys and INT4
  values are stored in GPU memory, while FP16 originals are retained in system RAM for deterministic fallback";
  per-head, per-step bounds drive "a multi-stage fallback ladder, which guarantees recovery to the exact dense
  attention output".
- L. Zhou, A. Zirilli, D. Solombrino, R. Dessì, E. Rodolà, "The Undetected Damage of Quantization on Retrieval and How
  to Fix It," arXiv:2609.24322 (2026). [A] "the top-1 result is guaranteed to survive quantization only when this gap
  exceeds twice the largest rounding error ... few retrieval queries do."
- K. Okajima, T. Yoshida, "What Limits Does Quantization Place on Dense Top-k Retrieval? A Theoretical Study,"
  arXiv:2606.11780 (2026). [A] "With B bits per coordinate, perfect top-k retrieval requires Bd = Ω(k ln N)".

### 3.14 QoI preservation beyond Jiao et al., closeness 2
- C. Ren, S. Di, K. Heitmann, F. Cappello, H. Guo, "Preserving Clusters in Error-Bounded Lossy Compression of
  Scientific Particle Data," arXiv:2604.18801 (2026). [A] "Even small coordinate perturbations near this threshold can
  break true links or create false links". The closest "neighbour-preserving" work in the SZ community; it fixes the
  reconstruction with a corrective edit stream rather than certifying and rescoring.
- M. Ainsworth, O. Tugluk, B. Whitney, S. Klasky, "Multilevel Techniques for Compression and Reduction of Scientific
  Data - Quantitative Control of Accuracy in Derived Quantities," SIAM J. Sci. Comput. 41(4):A2146-A2171, 2019,
  doi:10.1137/18M1208885. [A] (MGARD with user-prescribed QoI tolerance.)
- X. Wu, Q. Gong, J. Chen, Q. Liu, N. Podhorszki, X. Liang, S. Klasky, "Error-controlled Progressive Retrieval of
  Scientific Data under Derivable Quantities of Interest," SC24, doi:10.1109/SC41406.2024.00092. [A] Progressive
  retrieval until a QoI bound holds: an analogue of fetching FP32 rows only for undecided candidates.
- J. Liu, P. Jiao, K. Zhao, X. Liang, S. Di, F. Cappello, "QPET," arXiv:2412.02799 (2024). [A]
- OVERLAP: none on rankings or top-K of inner products; the vocabulary for calling the top-K a QoI.

### 3.15 Fixed rate, compressed linear algebra, bytes framing, closeness 2
- P. Lindstrom, "Fixed-Rate Compressed Floating-Point Arrays," IEEE TVCG 20(12):2674-2683, 2014,
  doi:10.1109/TVCG.2014.2346458 (Xplore 6876024). [A] "maps small blocks ... to a fixed, user-specified number of bits
  per block, thereby allowing read and write random access".
- A. Elgohary, M. Boehm, P. J. Haas, F. R. Reiss, B. Reinwald, "Compressed linear algebra for large-scale machine
  learning," PVLDB 9(12):960-971, 2016, doi:10.14778/2994509.2994515. [A] "linear algebra operations such as
  matrix-vector multiplication are executed directly on the compressed representations."
- T. Grützmacher, H. Anzt, E. S. Quintana-Ortí, "Using Ginkgo's memory accessor for improving the accuracy of
  memory-bound low precision BLAS," Softw. Pract. Exper. 53(1):81-98, doi:10.1002/spe.3041. [A] a "memory accessor
  that hides the data compression behind the memory access, can virtually push the bandwidth-induced roofline".
- R. Underwood, S. Di, J. C. Calhoun, F. Cappello, "FRaZ," IEEE IPDPS 2020, pp. 567-577,
  doi:10.1109/IPDPS47924.2020.00065. [A] (fixed-ratio, not fixed-rate; avoid the confusion in wording.)
- Y. Huang, S. Di, X. Yu, G. Li, F. Cappello, "cuSZp," SC23, doi:10.1145/3581784.3607048. [A] "lightweight
  fixed-length encoding"; the codec LAM used.

### 3.16 Lossless compression of embeddings and indexes, closeness 1-2
- Y. Ren et al., "Decoupling Vector Data and Index Storage for Space Efficiency," arXiv:2604.09173 (2026). [F via
  fetch] XOR-delta against a base vector plus Huffman: 46.4% reduction on a 128-d FP32 set, ~24-25% on 8-bit sets;
  "on SIFT100M and SPACEV100M, however, delta encoding provides no benefit as 8-bit quantization has already increased
  entropy". A lossless analogue of our "previous-row prediction does not help".
- R. Bordawekar, B. Abali, M.-H. Chen, "EFloat: Entropy-coded Floating Point Format for Compressing Vector Embedding
  Models," arXiv:2102.02705 (2021). [A] "When making similarity and dissimilarity queries, using the NDCG ranking
  metric, EFloat matches the result quality of prior floating point representations with larger bit budgets."
- M. Hershcovitch et al., "ZipNN: Lossless Compression for AI Models," IEEE CLOUD 2025, pp. 186-198,
  doi:10.1109/CLOUD67622.2025.00028; arXiv:2411.05239. [A]
- D. Severo, G. Ottaviano, M. Muckley, K. Ullrich, M. Douze, "Lossless Compression of Vector IDs for Approximate
  Nearest Neighbor Search," arXiv:2501.10479 (2025). [A] IDs compressed "by a factor 7"; quantized codes sometimes
  compressible losslessly.

### 3.17 Embedding statistics, caution for the mechanism claim
- W. Zhou, B. Y. Lin, X. Ren, "IsoBN: Fine-Tuning BERT with Isotropic Batch Normalization," AAAI 2021,
  arXiv:2005.02178. [A] Pre-trained [CLS] embeddings show "high variance in their standard deviation, and high
  correlation between different dimensions."
- D. Krasowska, J. Bessac, R. Underwood, J. C. Calhoun, S. Di, F. Cappello, "Exploring Lossy Compressibility through
  Statistical Correlations of Scientific Datasets," arXiv:2111.13789 (DRBSD 2021). [A] "We observed a relationship
  between compression ratios and statistics summarizing correlation structure of the data".
- Implication: our measured lag-1 autocorrelation (~0.001) is an *index-order* statistic. It explains why SZ's
  sequential predictors fail; it does not show the dimensions are uncorrelated. A decorrelating transform (KLT/PCA)
  could still exploit cross-dimension covariance. Word the claim as "neighbouring dimensions in index order carry no
  information about each other", not "dimensions are independent".

### 3.18 SZ on other AI data, closeness 1 (context)
DeepSZ (S. Jin et al., HPDC 2019, pp. 159-170, doi:10.1145/3307681.3326608) [A]; COMET (S. Jin et al., arXiv
2111.09562, "accepted by VLDB 2022") [A]; FedSZ (G. Wilkins et al., IEEE ICDCS 2024, pp. 577-588,
doi:10.1109/ICDCS60910.2024.00060) [A], SZ2 best on model states at REL 1e-2, 5.55-12.61x; R. Underwood et al.,
"Understanding The Effectiveness of Lossy Compression in Machine Learning Training Sets," arXiv:2403.15953 [A];
M. Shah, X. Yu, S. Di, M. Becchi, F. Cappello, "Exploring Lossy Compression of Activation Data for Emerging AI
Accelerators: A Case Study on the Graphcore IPU," IEEE IISWC 2025, pp. 219-232, doi:10.1109/IISWC66894.2025.00027 [A];
S. Ma et al. (Yu), "MoE-Compression," arXiv:2509.07727 [A] (SZ3 and cuSZp to cut expert transfers between host and
GPU memory: the streamed-scope argument in LLM serving); A. May, J. Zhang, T. Dao, C. Ré, "On the Downstream
Performance of Compressed Word Embeddings," NeurIPS 2019, arXiv:1909.01264 [A] (uniform quantization works well);
C. Aguerrebere et al., LVQ, PVLDB 16(11):3433-3446, 2023, doi:10.14778/3611479.3611537 [A].

### 3.19 New facts about already-credited papers
- **Feng et al. SC24**: the Section III-B passage in 3.3, which pre-empts the qualitative mechanism of C3.
- **Xiao, arXiv:2602.00079**: now at v4 (25 Mar 2026). v2 onward adds "Baseline+Truncate 5/6/7 bits" rows (max error
  ~1e-6 to 1e-5, 1.47x to 1.62x), still not an ε sweep. v4 claims, without a measurement I could find, that "the
  spherical representation enables similarity computation directly from compressed angles without full Cartesian
  reconstruction, supporting streaming decompression, early termination in top-k retrieval, and fused GPU kernels".
  Cite as a stated direction, not a result.

---

## 4. IEEE full text needed

| Xplore doc | Paper | What to check |
|---|---|---|
| 11575427 | PackKV, IPDPS 2026 | Whether the dot product is computed on integer codes with a prescaled query; any bytes or roofline model; whether they report what prediction or Huffman would add (ratio cost of bit-packing); GPU, N and dimensions of the mat-vec. |
| 11619056 | EmbdC, CCGrid 2026 (and 11510456, DCC 2026) | Which predictor, if any, helps on video embeddings; SZ3/SZx/cuSZp baselines and ratios; any statement on correlation across embedding dimensions. |
| 10061876 | Martel, BLAZ, BDCAT 2022 | Error bound on the compressed-by-uncompressed dot product; fixed-rate format details. |
| 10820650 | SZOps, SC24-W | Whether any reduction (sum, mean) is computed directly on quantization codes with an error bound; relation to HoSZp. |
| 10793125 | hZCCL, SC24 (Yu) | Which compressor stages they drop to make the format homomorphic (prediction? entropy coding?) and the ratio they give up: a direct analogue of our "~1.3x price". |
| 7039228 | Ingber et al., IEEE TIT 2015 | Whether any scheme handles inner-product (not distance) queries or top-K; exact form of the zero-false-negative rule. |
| 11304690 | oHC, IPCCC 2025 | Already read from the author PDF; no Xplore check needed unless the Xplore version differs. |
| 10793178 | Feng et al., SC24 | Not needed: the arXiv v3 text was read; check only that Section III-B survived into the published version. |

---

## 5. UNVERIFIED leads

- "certified-topk-retrieval" (GitHub, initial-d): code for "decision-calibrated interval bounds and verification for
  exact top-k retrieval (BEIR, MS MARCO)"; the README names no paper, and its bounds are split-conformal
  (statistical), not deterministic. No paper resolved.
- "Quoke: Homomorphic Error-Bounded Lossy Compression for Scientific Data" (L. Zhang), OpenAlex shows Zenodo
  doi:10.5281/zenodo.19707873; Crossref returned 404 and no paper text was found.
- "Reasoning-Aware Error-Bounded KV-Cache Compression and Sparse Attention for Long-Context LLMs" (Research Square
  preprint, Crossref 10.21203/rs.3.rs-10952127/v1, 2026): seen only as a Crossref hit; not opened.
- DeepEBC (J. Xu et al., HPC Asia 2026 Workshops, doi:10.1145/3784828.3784832, Yu co-author): metadata and a one-line
  abstract only; may contain an analysis of SZ prediction on LLM weights.
- USPTO "Transformation of embedding matrices for compression, storage, and reuse" (patent 12719498): seen in search
  results only; patents not in scope.

---

## 6. Negative searches (nothing close found)

OpenAlex (`works?search=`), arXiv API, WebSearch, unless noted.
- "error-bounded lossy compression embedding table" / "lossy compression embedding tables recommendation model" /
  "error-bounded lossy compression deep learning recommendation model embedding": only Feng SC24, COMET, EL-Rec
  (tensor-train, not error-bounded).
- "lossy compression vector database embeddings", "error-bounded" AND "vector database" (arXiv), "lossy compression"
  AND "vector database" (arXiv: zero hits), "retrieval-augmented generation" "error-bounded lossy compression": no SZ /
  ZFP / MGARD study of retrieval embeddings except LAM.
- "SZ lossy compressor embedding vectors", "SZ3 OR SZx OR ZFP ... sentence embeddings OR text embeddings": nothing
  beyond Xiao (zero error) and LAM (cuSZp only). No paper reports SZ3 or SZx ratios on text embeddings at a lossy ε.
- "compression of sentence embeddings error bound", "lossy compression of word embeddings floating point": NLP
  sentence-compression noise; May et al. only.
- "lossy compression preserve nearest neighbors", "lossy compression preserving k nearest neighbors particle data halo",
  "nearest neighbor preserving lossy compression": only the cluster-preservation paper (particles) and LVQ-style ANN
  work. No error-bounded compressor that preserves kNN or top-K of inner products.
- "error-bounded compression top-k ranking preserving", "order-preserving lossy compression error-bounded", "rank
  preserving lossy compression floating point": nothing on ranking; topology-preserving work (TopoSZ, TspSZ,
  TopoSZp, Morse-Smale) is scientific-field topology only.
- "compressed domain inner product quantized vectors error bound", "homomorphic compression dot product compressed
  arrays", "\"homomorphic compression\" vector similarity search embeddings": PyBlaz, BLAZ, HoSZp, plus
  homomorphic *encryption* search (HERS), which is unrelated.
- "pSZ homomorphic": pSZ is a CPU dual-quantization SZ (named in vecSZ, arXiv 2201.04614) and PSZ is progressive SZ
  (arXiv 2502.04093); neither computes on compressed data.
- "autocorrelation adjacent dimensions sentence embeddings predictability", "correlation between adjacent coordinates
  of transformer text embeddings": no paper measures index-order autocorrelation of text-embedding dimensions; only
  Feng (qualitative, DLRM) and IsoBN (cross-dimension correlation, BERT [CLS]).
- "entropy coding quantized text embeddings bits per dimension": LLM-weight entropy coding (Mao et al.,
  arXiv 2403.01384; EntroLLM) only; nothing on retrieval embeddings.
- Semantic Scholar: most queries returned HTTP 429 and are not counted as negative evidence.

---

## 7. Wording the paper should adopt (for the author)

1. C3: "We measure, on 1M OpenAI 1,536-d embeddings, what prediction, entropy coding, SZ3 and SZx add at the same
   lossy ε. Feng et al. [SC24] observed that embedding coordinates show minimal spatial correlation and that Lorenzo
   prediction misleads on DLRM tables, and Ye et al. [2025] made the same argument for gradients; we quantify it
   (lag-1 autocorrelation ≈ 0.001, a half-bit penalty) on text embeddings." Cite LAM for cuSZp on text embeddings and
   do not claim the first lossy SZ result on embeddings.
2. Fixed-rate choice: "Like PackKV [IPDPS 2026], which drops prediction and entropy coding so dequantization fuses
   into a GPU mat-vec, and BLAZ [BDCAT 2022], a fixed-rate format with dot products against an uncompressed operand,
   we keep the code fixed-rate so it can be scored in place; the measured price is ~1.3x."
3. Compressed-domain scoring: place it in the homomorphic-compression line (PyBlaz, HoSZp/SZOps, hZCCL/ghZCCL, oHC)
   and state the difference: a linear functional with a deterministic bound ε‖q‖₁, used to certify an exact top-K.
4. Certified window: cite Ochoa/Ingber/Weissman (zero-false-negative similarity queries on compressed data, verified
   by retrieval), EAHR's PVS (int8 intervals plus exact float32 rescoring), and LAM K.1 (top-k invariance is rarely
   provable without rescoring). Claim the measured window widths, not the construction.
