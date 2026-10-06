# Prior Work and Novelty Assessment

**Paper:** *Exact Embedding Search on GPUs: Bytes Moved, Error-Bounded Codes and the Rescoring Window*  
**Author:** Tiran Dagan, Department of Computer Science, Stevens Institute of Technology  
**Date:** October 6, 2026

## 1. Summary

We searched IEEE venues, arXiv and the citation graph of our own references for work close to our paper. We found no published paper that does what ours does. No paper scans error-bounded 8-bit codes of text embeddings on a GPU, uses a deterministic bound to certify that rescoring a small window returns the exact top K, and measures what that certificate costs on a million real vectors.

Several individual elements of our method have published precedents, and Section 6 credits each one. The combination is new, and so are four of the measurements it produces: the certified rescoring window as a function of code width, a comparison of SZ-family compressors on text embeddings at a lossy error bound with the mechanism measured, a per-link time model calibrated inside the benchmark and tested on an NVIDIA H100, and a set of predictions committed to version control before any data existed. These results match the published scope of at least three IEEE venues. The nearest deadline is the 6th International Workshop on Big Data Reduction (IWBDR-6) at IEEE BigData 2026, on October 30, 2026.

## 2. How We Searched

Six searches ran in parallel on October 6, 2026, each under the same written brief. They covered:

- filter-and-refine retrieval with quantized vectors and error bounds,
- performance models of exact search on GPUs and the cost of offloading work to them,
- error-bounded lossy compression applied to embeddings and other AI data,
- reduced-precision similarity search on GPUs and two-stage retrieval systems,
- the IEEE venues that publish this kind of work,
- a forward-citation trace of eleven of our references.

The forward trace screened the papers that cite our references by keyword, about 9,000 papers in Semantic Scholar's index, with VA-file, FEXIPRO, RaBitQ, the FAISS GPU paper and the SZ paper among the seeds.

Every record was resolved at its source (DOI, arXiv, IEEE Xplore or the publisher) and labelled with how much of it was read. The papers that bear directly on a claim were opened a second time and their key sentences checked. The searches were run by AI research agents (Claude, Anthropic) working from that brief.

The search has limits. IEEE Xplore full texts were not read; abstracts are public and were used, and Appendix A lists the IEEE papers whose full text should still be checked. Two bibliographic services limited our request rate, so 2026 IEEE proceedings are covered less densely than arXiv. This is a bounded search and not a systematic review, and any "to our knowledge" statement in the paper rests on it.

## 3. The Gap in the Literature

Work near ours falls into five groups. Each group has one or two elements of our study and lacks the others.

| Group | Representative work | What it has | What it lacks |
|---|---|---|---|
| Classical filter and refine | VA-file (VLDB 1998); VA+-file (CIKM 2000); Seidl and Kriegel (SIGMOD 1998) | Bounds that exclude candidates with no false dismissals; VA+-file counts surviving candidates against bits per dimension | Runs on CPUs and disks; image features of 60 to 64 dimensions; no GPU and no modern text embeddings |
| Exact retrieval from quantized vectors | EAHR (arXiv, Aug. 2026); FEXIPRO (SIGMOD 2017) | Integer or int8 codes with a deterministic bound and an exact top K | CPU only; 384-dimensional vectors in EAHR; no sweep over code width; no comparison of certified and empirical windows |
| Two-stage retrieval on GPUs | Das et al. (arXiv, Aug. 2026); BANG (IEEE TBDATA 2025); FusionANNS (FAST 2025); FaTRQ (DATE 2026) | A reduced-precision scan on the GPU followed by full-precision rescoring | The window is set by trial (an oversampling factor of 8 in Das et al., a worklist of 152 in BANG); recall below 1; no guarantee |
| Error-bounded compression of AI data | LAM (arXiv, Sep. 2026); PackKV (IEEE IPDPS 2026); SZOps (SC24 Workshops); Feng et al. (SC24) | SZ-family codes on embeddings and key-value caches; arithmetic on compressed codes; dot products fused with decompression on GPUs | No exact retrieval and no certificate on a top K; no SZ3 or SZx results on text embeddings at a lossy bound |
| CPU and GPU cost studies | Wilkinson et al. (SC24 Workshops); Mageirakos et al. (arXiv, May 2026); Zheng et al. (IEEE ICDE 2026); RAGO (ISCA 2025) | Offload thresholds, the cost of moving data over PCIe, and GPU speedups against vectorized CPUs | No single-query model with constants measured inside the benchmark; no int8 format; Mageirakos et al. use query batches and a 72-core CPU |

The searches also looked for each of the following directly and found nothing:

- A VA-file, or any scan of an approximation file, implemented on a GPU. We searched four indexes in English and Chinese.
- A GPU rescoring window sized by a deterministic error bound. Every GPU system we found sizes its window with an empirical factor.
- SZ3 or SZx applied to text or sentence embeddings at a lossy error bound. The only lossy SZ-family result on text embeddings uses cuSZp (LAM), and the only SZ3 result on embeddings is at zero error (Xiao, arXiv 2026).
- A certified rescoring window reported against code width on text embeddings.
- A per-link time model whose constants are measured inside the benchmark binary and tested against exact embedding scoring at one query.
- Hypotheses and refutation thresholds committed before the data in an HPC or computer architecture paper.

## 4. What Is Unique in Our Paper

### 4.1 The certified window against code width, on real embeddings at scale

We scan 8-bit codes, take every candidate whose coarse score lies within twice the error bound of the K-th best, and rescore that window in 32-bit floating point. The result equals a full 32-bit scan. We measured what this costs on the DBpedia corpus of OpenAI `text-embedding-3-large` vectors at 1,536 dimensions, with 1,000 held-out queries.

- The bound held in all 999 million query and candidate pairs at 10⁶ rows. The largest error was 11.3% of the bound.
- For K = 10 the median certified window is 31 candidates at 9,897, 99,000 and 999,000 rows. It does not grow with corpus size. We predicted 31.9 from the smaller corpora before the largest run.
- The window that 99% of queries needed is 11 at all three sizes. The certificate costs about three times what the data required.
- By code width at 10⁶ rows: a 16-bit code certifies a window of 10 (largest 11), an 8-bit code certifies 31, and a 4-bit code certifies nothing although 99% of queries need only 21. A 1-bit code has no bound, and 99% of queries need 54.
- The 8-bit scan alone has a recall@10 of 0.995. After rescoring it is 1.000.

Production systems choose their rescoring depth by trial. Das et al. over-fetch by a factor of eight at LinkedIn. Our measurement gives practitioners a guaranteed depth, its measured price, and the code width below which no guarantee is available.

### 4.2 SZ-family compressors on text embeddings at a lossy bound

We held the SZ quantizer at a fixed rate so that the codes can be scored in place, and then measured what the rest of the SZ pipeline would add at the same error bound.

- Entropy coding of the 8-bit codes would store 6.17 bits per element, a gain of 1.30 times. Mackenzie and Moffat reported the same 6.17 bits for 256 uniform bins on other dense retrieval vectors (SIGIR-AP 2023), so this result confirms theirs on a second corpus.
- Prediction from the previous dimension or the previous row raises the cost to 6.67 bits. The measured lag-1 autocorrelation of the centered values is 0.0009 along dimensions and below 0.0001 along rows, so a predictor adds the variance of a second value and removes almost none.
- SZ3 at the same absolute bound reaches 4.58 to 5.10 times over 32-bit floats, and does best with its predictor switched off. SZx reaches 1.58 to 1.66 times and uses only 0.35 of the error it is allowed.
- An ideal coder of our codes would reach 5.19 times against the fixed-rate 4 times. The fixed-rate code gives up about 1.3 times in exchange for codes that a GPU can score without decompression.

Feng et al. observed in words that prediction fails on recommender embedding tables. We measured the effect, its size and its cause on text embeddings, and compared two SZ-family compressors there for the first time that we know of.

### 4.3 Scoring in the compressed domain with a certificate

The GPU scores the codes directly, using a query prescaled on the host, and the coarse score obeys the deterministic bound |coarse − exact| ≤ ε‖q‖₁. Elements that saturate the 8-bit range are kept exactly in a host-side exception list, so the bound survives them. At 10⁶ rows, seven elements in seven rows took that path and the certificate held for every query. Earlier work computes on SZ codes (SZOps, PackKV) without bounding anything about a ranking. LAM bounds the change in retrieval scores and states that its bound is "not a certificate of unchanged ranking." Our pipeline certifies the exact top K.

### 4.4 A per-link time model tested on an H100

We model the time of one query as a launch constant plus the bytes read from device memory, the bytes copied back and, when the data starts on the host, the bytes sent over PCIe. Each term is divided by a rate that the benchmark measures in the same binary and the same job, so nothing is fitted to the data the model is judged against. The model is tested in 32-bit and 8-bit formats on H100 GPUs at one query, against a vectorized 16-thread CPU on the GPU's NUMA node.

The binary is built and validated on an H100. The measurement jobs have not yet run, so this part of the paper is a committed prediction. Mageirakos et al. found exact search over PCIe roughly tied with a 72-core CPU for batched queries, and Wilkinson et al. found no offload threshold for matrix-vector products at one iteration on three other systems. Our test is the controlled single-query case on a discrete H100 with the model fixed in advance. Whether the 8-bit scan reaches four times the speed of the 32-bit scan is open: Kim et al. found FP8 and BF16 throughput nearly identical on the H100 for small matrix products.

### 4.5 Predictions committed before the data

Seven hypotheses and the rule that refutes each one were committed to git before any timed job ran, and the predicted window widths were committed before the 10⁶ run. Correctness is checked against a 64-bit reference with a derived tolerance. Times are reported as medians with order-statistic intervals, following Hoefler and Belli, and each run writes an immutable CSV record. We found registered reports in empirical software engineering, human-computer interaction and machine learning workshops, and none in the HPC and architecture venues we checked.

## 5. Why an IEEE Venue Might Accept the Paper

1. **It fits the published scope.** IWBDR-6 lists "accuracy-guarantee" data reduction and "mathematical methods with error bounds" among its topics. ICDE's Experiment, Analysis and Benchmark track asks for "fundamentally new insights into the strengths and weaknesses of existing methods." CCGrid 2027 has a track on performance modeling, analysis and optimization.
2. **The question is current.** The cost of exact against approximate retrieval is being argued in 2026 by Das et al. (LinkedIn's production system), Mageirakos et al., Zheng et al. at ICDE 2026, EAHR and LAM. None of them answers it with a certificate on a GPU.
3. **It connects two research communities.** Error-bounded lossy compression (SZ) and vector retrieval have developed separately. The SZ community's 2026 work on AI data (LAM, PackKV, EmbdC) has not addressed exact retrieval, and the retrieval community has not used SZ's bounds or compressors.
4. **The answer is guaranteed.** The pipeline returns the exact top K under a deterministic bound, with no violation in 999 million pairs. Reviewers in data reduction value provable error bounds, and reviewers in retrieval rarely see them.
5. **The data are real and at a realistic scale.** We use one million public 1,536-dimensional embeddings from a current commercial model. Extended RaBitQ (SIGMOD 2025) used the same dataset, so results can be compared across papers.
6. **Predictions came first.** Committed hypotheses and thresholds guard against fitting the story to the data, and we found no precedent for them in HPC venues. The window prediction (31.9 against an observed 31) shows the method working.
7. **Negative and confirmatory results are reported.** Prediction hurts on embeddings, and the GPU may lose to the CPU when data must cross PCIe. IEEE Computer Architecture Letters invites "analysis of unsuccessful techniques," IEEE Access accepts negative results, and ICDE's benchmark track asks for weaknesses of existing methods.
8. **It is reproducible.** The dataset is public, calibration runs inside the binary, results are kept as immutable CSV files, and the code is in a repository. ICDE's benchmark track requires artifacts, and ours exist.
9. **It is useful in practice.** Practitioners pick oversampling factors by trial. Our results replace that with a computed window and show at which code width a guarantee stops being available.

## 6. Overlapping Work and How We Credit It

Reviewers in both communities know these papers, and citing them makes the paper's own contribution easier to see.

| Prior work | What it already established | How our paper uses it |
|---|---|---|
| VA-file (Weber et al., VLDB 1998); VA+-file (Ferhatosmanoglu et al., CIKM 2000) | The filter rule behind our window, and the count of surviving candidates against bits per dimension | We name our window as the VA-file rule with one shared bound and extend the measurement to text embeddings on a GPU |
| Seidl and Kriegel (SIGMOD 1998) | The smallest candidate set any correct multi-step search must refine | We will report that set beside the certified and empirical windows |
| EAHR (Zhang, arXiv 2608.07152) | An int8 code with a deterministic bound and exact float32 rescoring on text embeddings, on a CPU | Cited as the CPU precedent; our claims are the code-width sweep, the scale and the GPU |
| Mackenzie and Moffat (SIGIR-AP 2023) | Entropy coding of 256 uniform bins stores 6.17 bits | Our 1.30 times confirms theirs on a second corpus |
| Feng et al. (SC24) | Prediction fails on embedding tables, stated in words | We measure the effect and its cause |
| SZOps (SC24 Workshops); PackKV (IEEE IPDPS 2026); ZFP's fixed-rate mode (IEEE TVCG 2014) | Arithmetic on compressed codes; fixed-rate codes for fused GPU dot products | Precedents for scoring the codes in place |
| LAM (Sun et al., arXiv 2609.32256) | cuSZp on text embeddings; a bound on score perturbation | Cited for the SZ-family result on text embeddings |
| Das et al. (arXiv 2608.28968) | A production reduced-precision scan with rescoring on GPUs | Our pipeline has the same structure and adds a certificate and per-phase timing |
| Wilkinson et al. (SC24 Workshops); Mageirakos et al. (arXiv 2605.15957) | The cost of offloading over PCIe | Our hypothesis H2 is consistent with their results and extends them to one query on a discrete H100 |

## 7. Before Submission

- Run the three measurement jobs. Until they run, the GPU results print as pending, and the paper is an offline study of Sections 4.1 to 4.3. That alone suits IWBDR-6.
- Narrow the paper's "to our knowledge" sentence to the window against code width on 1,536-dimensional text embeddings at 10⁶ rows, on a GPU. The current wording is contradicted by EAHR.
- Add the citations in Section 6. The course limits references to one column, so about five fit in the midterm version, and an IEEE version has room for all of them.
- Report the Seidl and Kriegel set beside the certified and empirical windows. It can be computed from data we already hold.
- For a main-track venue, add one explanatory result: a model that predicts the window from the distribution of scores, or a cost model that chooses the code width for a given GPU.
- Follow IEEE's policy on AI-generated content: name the AI system in the acknowledgments and identify the sections where it was used.
- Read the full text of the IEEE papers in Appendix A.

## 8. Target Venues

| Venue | Deadline | Fit |
|---|---|---|
| IWBDR-6 at IEEE BigData 2026 | October 30, 2026 | Best fit now. Topics include error-bounded and accuracy-guaranteed reduction. 6-page short or 10-page full papers including references, IEEE two-column format, single-blind review |
| ICDE 2027, Experiment, Analysis and Benchmark papers | November 11, 2026 | The matching paper category at a top venue. Needs an explanatory result and all artifacts |
| CCGrid 2027, performance modeling track | December 1, 2026 | Good once the GPU results exist. Double-blind, 10 pages including references |
| IEEE HPEC 2027 | Not yet announced | Natural home for the GPU results and the multi-node extension |
| IEEE Computer Architecture Letters | Rolling | The CPU against GPU result alone, as a four-page letter |

## Appendix A. IEEE Papers to Read in Full

| IEEE Xplore document | Paper | What to check |
|---|---|---|
| 11619056, 11510456 | EmbdC (CCGrid 2026; DCC 2026) | Whether prediction or entropy coding helps on its embeddings, and which SZ compressors it compares |
| 10820650 | SZOps (SC24 Workshops) | Whether it computes inner products against an uncompressed vector, on a GPU, with a bound |
| 11575427 | PackKV (IPDPS 2026) | Whether the query is prescaled, whether a bytes model is given, and what ratio was given up by dropping prediction and entropy coding |
| 11539352 | FaTRQ (DATE 2026) | Whether its "provably outside the top-k" claim rests on a deterministic bound |
| 5438994 | Ramaswamy and Rose (IEEE TKDE 2011) | Whether VA-file candidates are reported against bits per dimension on real data |
| 6650995, 6846436 | Boyer et al. (IPDPSW 2013); van Werkhoven et al. (CCGrid 2014) | Whether their PCIe models use parameters measured on the target machine |
| 11241995 | Athena (IISWC 2025) | Whether a flat index is timed on a CPU against a GPU at one query |
| 10820637 | Compression-enabled roofline model (SC24 Workshops) | Whether the model has link terms or a launch constant |
| 11629307 | Wu, Di et al. (ICDE 2026) | Whether any of its operations on compressed data is a dot product or a top K |

## Appendix B. Key References

- R. Weber, H.-J. Schek, S. Blott. A quantitative analysis and performance study for similarity-search methods in high-dimensional spaces. VLDB 1998, pp. 194 to 205.
- H. Ferhatosmanoglu, E. Tuncel, D. Agrawal, A. El Abbadi. Vector approximation based indexing for non-uniform high dimensional data sets. CIKM 2000, pp. 202 to 209. doi:10.1145/354756.354820
- T. Seidl, H.-P. Kriegel. Optimal multi-step k-nearest neighbor search. SIGMOD 1998, pp. 154 to 165. doi:10.1145/276304.276319
- C. Zhang. Exact adaptive hybrid retrieval without fixed top-L cutoffs. arXiv:2608.07152, 2026.
- H. Li et al. FEXIPRO: fast and exact inner product retrieval in recommender systems. SIGMOD 2017. doi:10.1145/3035918.3064009
- D. Das et al. Efficient GPU retrieval for semantic search. arXiv:2608.28968, 2026.
- K. Venkatasubba, S. Khan, S. Singh, H. V. Simhadri, J. Vedurada. BANG: billion-scale approximate nearest neighbour search using a single GPU. IEEE Trans. Big Data 11(6), pp. 3142 to 3157, 2025. doi:10.1109/TBDATA.2025.3581085
- T. Zhang, F. Ponzina, T. Rosing. FaTRQ: tiered residual quantization for LLM vector search in far-memory-aware ANNS systems. DATE 2026. doi:10.23919/DATE69613.2026.11539352
- J. Mackenzie, A. Moffat. Lossy compression options for dense index retention. SIGIR-AP 2023, pp. 185 to 194. doi:10.1145/3624918.3625316
- B. Sun et al. LAM: efficient lossy agent memory framework with a retrieval-score error bound. arXiv:2609.32256, 2026.
- B. Jiang et al. PackKV: reducing KV cache memory footprint through LLM-aware lossy compression. IEEE IPDPS 2026. doi:10.1109/IPDPS65963.2026.00057
- T. Agarwal et al. SZOps: scalar operations for error-bounded lossy compressor for scientific data. SC24 Workshops, pp. 260 to 269. doi:10.1109/SCW63240.2024.00042
- H. Feng et al. Accelerating communication in deep learning recommendation model training with dual-level adaptive lossy compression. SC24. doi:10.1109/SC41406.2024.00095
- D. Tao et al. Significantly improving lossy compression for scientific data sets based on multidimensional prediction and error-controlled quantization. IEEE IPDPS 2017. doi:10.1109/IPDPS.2017.115
- F. Wilkinson et al. Assessing the GPU offload threshold of GEMM and GEMV kernels on modern heterogeneous HPC systems. SC24 Workshops. doi:10.1109/SCW63240.2024.00188
- V. Mageirakos, J. André, M. Kabić, B. Wu, Y. Chronis, G. Alonso. To GPU or not to GPU: vector search in relational engines. arXiv:2605.15957, 2026.
- Z. Zheng et al. Distance comparison operations are not silver bullets in vector similarity search: a benchmark study on their merits and limits. IEEE ICDE 2026. doi:10.1109/ICDE65706.2026.00156
- W. Jiang et al. RAGO: systematic performance optimization for retrieval-augmented generation serving. ISCA 2025. doi:10.1145/3695053.3731093
- T. Hoefler, R. Belli. Scientific benchmarking of parallel computing systems: twelve ways to tell the masses when reporting performance results. SC 2015. doi:10.1145/2807591.2807644
- J. Gao et al. Practical and asymptotically optimal quantization of high-dimensional vectors in Euclidean space for approximate nearest neighbor search. Proc. ACM Manag. Data 3(3), 2025. doi:10.1145/3725413
