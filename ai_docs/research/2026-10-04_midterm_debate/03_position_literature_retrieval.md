# Position paper: Literature scout, retrieval / RAG / compression

> Research-team record, 2026-10-04. This is one member's position at one point in the debate, not a decision.
> The outcome is in `40_verdict.md`; what was approved is in `50_approved_plan.md`. Figures quoted here are
> derivations, estimates or a small pilot, never benchmark results.

# Literature scout report: retrieval / RAG / vector-compression lens

**Verification key.** [C] = DOI resolved through Crossref this session. [A] = arXiv record fetched this session. [W] = page fetched or search-confirmed this session. "UNVERIFIED" marks a detail taken from memory, not re-confirmed.

## Annotated bibliography

### Bucket 1: RAG and dense-retrieval foundations

1. **Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks," NeurIPS 2020.** arXiv:2005.11401 [A]. A seq2seq generator is paired with a dense Wikipedia vector index as non-parametric memory, and generation and QA quality are measured. Use: the canonical RAG citation for the introduction.
2. **Karpukhin et al., "Dense Passage Retrieval for Open-Domain QA," EMNLP 2020.** DOI 10.18653/v1/2020.emnlp-main.550 [C]. A dual encoder scored by inner product beats BM25 by 9–19 points in top-20 passage accuracy. Use: establishes dense inner-product scoring as the retrieval primitive.
3. **Reimers and Gurevych, "Sentence-BERT," EMNLP-IJCNLP 2019.** DOI 10.18653/v1/D19-1410 [C]. Siamese sentence embeddings compared by cosine similarity (description from memory). Use: the citation for cosine as the embedding metric.
4. **OpenAI, "Vector embeddings" guide.** https://developers.openai.com/api/docs/guides/embeddings [W].
   - It recommends cosine and says embeddings are "normalized to length 1", so cosine "can be computed slightly faster using just a dot product" and ranks identically to Euclidean.
   - text-embedding-3 can be shortened through the `dimensions` parameter; a 256-d text-embedding-3-large still beats 1536-d ada-002 on MTEB; manual truncation requires re-normalising.
   - Use: on the real dataset the norm and division in kernel 2 are mathematically redundant, and the paper must say so. They become necessary again after truncation or quantization.
5. **Steck, Ekanadham, Kallus, "Is Cosine-Similarity of Embeddings Really About Similarity?" WWW '24 Companion.** DOI 10.1145/3589335.3651526 [C]. Shows analytically that cosine on regularised linear-model embeddings can be arbitrary. Use: threats to validity; we measure fidelity to the full-precision ranking, not semantic truth.

### Bucket 2: ANN indexes and "approximate retrieve, then exact re-rank"

6. **Jégou, Tavenard, Douze, Amsaleg, "Searching in one billion vectors: re-rank with source coding," IEEE ICASSP 2011.** DOI 10.1109/ICASSP.2011.5946540 [C]. Re-ranks neighbour hypotheses produced by a compressed-domain index. Use: the best IEEE anchor for re-ranking as a named stage.
7. **Jégou, Douze, Schmid, "Product Quantization for Nearest Neighbor Search," IEEE TPAMI 2011.** DOI 10.1109/TPAMI.2010.57 [C]. **Ge, He, Ke, Sun, "Optimized Product Quantization," IEEE TPAMI 2014.** DOI 10.1109/TPAMI.2013.240 [C]. Use: first-pass compression background, not something to implement.
8. **Malkov and Yashunin, HNSW, IEEE TPAMI 2020.** DOI 10.1109/TPAMI.2018.2889473 [C]. Use: first-pass index background.
9. **Subramanya et al., "DiskANN," NeurIPS 2019.** https://papers.nips.cc/paper/2019/hash/09853c7fb1d3f8ee67a61b6bf4a7f8e6-Abstract.html [W]. PQ codes in RAM steer the search and full-precision vectors read from SSD re-rank a short list (body detail confirmed only through a search summary). Use: full-precision re-rank at billion scale.
10. **Guo et al., ScaNN.** arXiv:1908.10396 [A] (ICML 2020, venue from memory). Anisotropic quantization loss for inner-product search; the exact "reordering" step is UNVERIFIED. **Douze et al., "The Faiss Library," IEEE Trans. Big Data.** DOI 10.1109/TBDATA.2025.3618474 [C]. IndexRefine and `k_factor` are UNVERIFIED (the wiki fetch did not expose them).
11. **Yamada, Asai, Hajishirzi, "Efficient Passage Retrieval with Hashing" (BPR), ACL 2021.** DOI 10.18653/v1/2021.acl-short.123 [C]. Binary codes generate candidates and dense vectors re-rank them; index memory falls from 65 GB to 2 GB without accuracy loss. Use: binary-then-rescore precedent.
12. **Production documentation (grey literature, all [W]) on candidate-set sizes:**

| Source | What it shows |
|---|---|
| pgvector README, https://github.com/pgvector/pgvector | Binary shortlist `LIMIT 20`, re-rank by original vectors, `LIMIT 5`; `halfvec` FP16 type; exact search is the default |
| Qdrant, https://qdrant.tech/documentation/manage-data/quantization/ | Oversampling 2.4 × limit 100 = 240 vectors rescored with originals |
| Elasticsearch, https://www.elastic.co/docs/reference/elasticsearch/mapping-reference/bbq | `rescore_vector.oversample` default 3.0, i.e. 30 candidates for k = 10 |
| Weaviate, https://weaviate.io/developers/weaviate/config-refs/schema/vector-index | `flatSearchCutoff` default 40,000: filtered search falls back to brute force below it |
| NVIDIA cuVS, https://docs.nvidia.com/cuvs/getting-started/introduction/vector-search | Defines refinement; advises brute force "under 100K vectors" |

**Blunt finding on candidate sizes.** Published and documented re-rank sets are 10¹–10³ per query. The largest I found is 8,000 (entry 17), and the filtered-search fallback reaches 4 × 10⁴. Classic passage re-ranking uses the top 1,000 (MS MARCO / ColBERT; UNVERIFIED this session). I found no source that calls 10⁵–10⁷ candidates for one query "re-ranking".

### Bucket 3: RAG-retrieval systems papers

13. **Quinn et al., "Accelerating Retrieval-Augmented Generation," ASPLOS 2025.** DOI 10.1145/3669940.3707264 [C][A]. Profiles RAG pipelines and argues exact search can cut end-to-end time because a smaller, more accurate document list reaches the LLM. Its CXL accelerator gives 13.4–27.9× faster exact search over a 512 GB store versus Sapphire Rapids CPUs. Use: the strongest justification that exact scoring matters for RAG, and the label for our large-N regime.
14. **Jiang et al., "Chameleon," PVLDB 2024.** DOI 10.14778/3696435.3696439 [C]. Disaggregated FPGA vector search plus GPU LLM; 2.16× lower latency and 3.18× throughput versus CPU-GPU hybrids. Use: retrieval hardware specialisation.
15. **Jiang et al., "RAGO," ISCA 2025.** DOI 10.1145/3695053.3731093 [C]. A RAGSchema abstraction with system optimisation; up to 2× QPS per chip and 55% lower time-to-first-token. **Jiang et al., "PipeRAG," KDD 2025.** DOI 10.1145/3690624.3709194 [C]. Up to 2.6× lower generation latency. **Shen et al.** arXiv:2412.11854 [A]. A RAG systems taxonomy; time-to-first-token up to 2× longer. Use: where time goes in RAG.
16. **GPU vector search and the PCIe link:**
    - **Zhang et al., RUMMY, NSDI 2024** [W], https://www.usenix.org/conference/nsdi24/presentation/zhang-zili-pipelining. Reordered pipelining cuts redundant host-to-GPU transmission; up to 23.1× over a 64-vCPU baseline.
    - **Tian et al., FusionANNS, FAST 2025.** arXiv:2409.16576 [A]. CPU/GPU collaborative filtering with heuristic re-ranking; 9.4–13.1× the QPS of SPANN.
    - **Xu et al., InSituANN.** arXiv:2608.08751 [A]. Keeps base vectors in host memory because the baseline is "PCIe-bound".
    - **Liu et al.** arXiv:2602.16719 [A]. Empirical study finding host-GPU "data transfer… the dominant factor influencing real-world latency at large scale".
    - **Gui et al., PilotANN.** arXiv:2503.21206 [A]. GPU traversal on SVD-reduced vectors, CPU refinement.
    - Use: "PCIe dominates" is established. Cite it; do not claim it.
17. **Das et al. (LinkedIn), "Efficient GPU Retrieval for Semantic Search."** arXiv:2608.28968 [A][W], Aug 2026. This is the closest prior work.
    - An FP8 coarse matmul runs over the full GPU-resident corpus on H200s.
    - An FP16 exact re-rank then scores M = 8,000 candidates (K = 1,000, oversample r = 8) whose vectors live in host RAM.
    - It recovers 99.6–99.8% of full-FP16 recall at 500+ QPS per shard.
    - It reports no CPU baseline, no transfer timing and no crossover.

### Bucket 4: embedding compression that preserves ranking

18. **Kusupati et al., "Matryoshka Representation Learning."** arXiv:2205.13147 [A] (NeurIPS 2022, venue from memory). Nested prefix embeddings; up to 14× smaller at equal ImageNet accuracy and up to 14× retrieval speed-up. **Rege et al., AdANNS, NeurIPS 2023.** arXiv:2305.19435 [A]. Different Matryoshka sizes at different search stages. Use: dimension truncation, and low-dimension shortlist followed by high-dimension re-rank.
19. **Shakir, Aarsen, Lee, "Binary and Scalar Embedding Quantization," Hugging Face blog, 2024.** https://huggingface.co/blog/embedding-quantization [W]. Not peer-reviewed.
    - Binary: 32× smaller, about 92.5% nDCG@10 retention, rising to about 96% with float rescoring.
    - int8: 4× smaller, about 99.3% retention.
    - Setup: MTEB retrieval, with k = 100 × multiplier 4 = 400 candidates rescored.
20. **Huerga-Pérez et al.** arXiv:2505.00105 [A]. On MTEB, float8 gives 4× with under 0.3% loss and beats int8; PCA to 50% plus float8 gives 8×. Use: nearest fidelity-only comparator.
21. **Gao and Long, RaBitQ, SIGMOD 2024.** DOI 10.1145/3654970 [C]. D-bit codes with a theoretical error bound. **Gao et al., extended RaBitQ.** DOI 10.1145/3725413 [C]. **Shi et al., GPU IVF-RaBitQ.** arXiv:2602.23999 [A]. 4.5× over IVF-PQ "while avoiding accessing the raw vectors for reranking". Use: error-bounded quantization exists in ANN, and the field is trying to remove the re-rank stage.
22. **Ma et al., EMNLP 2021.** DOI 10.18653/v1/2021.emnlp-main.227 [C]. PCA plus PQ on DPR vectors. **Izacard et al.** arXiv:2012.15156 [A]. Dimension reduction plus quantization, under 6 GB. Use: PCA comparator.
23. **Johnson and Lindenstrauss 1984.** DOI 10.1090/conm/026/737400 [C]. **Achlioptas 2003.** DOI 10.1016/S0022-0000(03)00025-4 [C]. **Charikar 2002.** DOI 10.1145/509907.509965 [C]. Use: theory for random projection and for sign bits as a cosine estimator.
24. **Fidelity metrics.** **Järvelin and Kekäläinen**, nDCG, DOI 10.1145/582415.582418 [C]. **Kendall 1938**, τ, DOI 10.1093/biomet/30.1-2.81 [C]. **Webber, Moffat, Zobel**, rank-biased overlap, DOI 10.1145/1852102.1852106 [C].

### Bucket 5: error-bounded lossy compressors

25. **Di and Cappello, SZ, IEEE IPDPS 2016.** DOI 10.1109/IPDPS.2016.11 [C]. **Tao et al., IPDPS 2017.** DOI 10.1109/IPDPS.2017.115 [C]. Multidimensional prediction plus error-controlled quantization. **Liang et al., SZ3, IEEE Trans. Big Data 2023.** DOI 10.1109/TBDATA.2022.3201176 [C]. Use: exactly the pipeline the course taught.
26. **Lindstrom, ZFP, IEEE TVCG 2014.** DOI 10.1109/TVCG.2014.2346458 [C]. **Ainsworth et al., MGARD.** DOI 10.1007/s00791-018-00303-9 [C]. Use: transform-based and multilevel alternatives.
27. **Tian et al., cuSZ, PACT 2020.** DOI 10.1145/3410463.3414624 [C]. Dual quantization removes the prediction dependency; GPU Huffman coding. **Zhang et al., FZ-GPU, HPDC 2023.** DOI 10.1145/3588195.3592994 [C]. nvCOMP and cuZFP were not checked this session: UNVERIFIED.
28. **Di et al., survey, ACM Computing Surveys 2025.** DOI 10.1145/3733104 [C]. Covers 46 compressors. **Zhao et al., SDRBench, IEEE BigData 2020.** DOI 10.1109/BigData50022.2020.9378449 [C]. Use: the standard metrics are compression ratio, PSNR, maximum pointwise error and throughput.
29. **SZ-family on ML data:**
    - **Jin et al., DeepSZ, HPDC 2019.** DOI 10.1145/3307681.3326608 [C]. 46–116× on network weights with at most 0.3% accuracy loss.
    - **Wilkins et al., FedSZ.** arXiv:2312.13461 [A]. 5.55–12.61× on federated-learning updates.
    - **Feng et al.** arXiv:2407.04272 [A] (SC'24 venue UNVERIFIED). Error-bounded compression of recommendation-model embedding communication; 1.38× training speed-up.
    - None of these evaluates retrieval ranking.
30. **Xiao, "Embedding Compression via Spherical Coordinates."** arXiv:2602.00079 [A], ICLR 2026 workshop. Achieves 1.5× on unit-norm embeddings with error bounded at float32 epsilon, "25% better than the best prior lossless method", which implies the prior lossless best is about 1.2×. **Hershcovitch et al., ZipNN.** arXiv:2411.05239 [A]. Use: quantifies the lossless negative result.

### Bucket 6: data and benchmark methodology

31. **Thakur et al., BEIR.** arXiv:2104.08663 [A]. **Muennighoff et al., MTEB, EACL 2023.** DOI 10.18653/v1/2023.eacl-main.148 [C]. **Bajaj et al., MS MARCO.** arXiv:1611.09268 [A]. **Hasibi et al., "DBpedia-Entity v2," SIGIR 2017.** DOI 10.1145/3077136.3080751 [C]. Use: nDCG@10 on BEIR relevance judgements is the metric reviewers expect.
32. **Aumüller, Bernhardsson, Faithfull, ANN-Benchmarks, Information Systems 2020.** DOI 10.1016/j.is.2019.02.006 [C]. **Simhadri et al., NeurIPS'21 billion-scale challenge.** arXiv:2205.03763 [A]. **Aumüller and Ceccarello.** DOI 10.1016/j.is.2021.101807 [C]. Local intrinsic dimensionality drives difficulty (description from memory).
33. **Dataset.** https://huggingface.co/datasets/Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M [W]. It holds 1M rows of text-embedding-3-large at `dimensions=1536`. Per the search summary, the embedding column is a float64 sequence, so the FP32 cast is our first reduction step. These vectors are already shortened from the native 3,072 dimensions.
34. **Synthetic versus real:**
    - **Ethayarajh, EMNLP 2019.** DOI 10.18653/v1/D19-1006 [C]. Anisotropy of contextual embeddings.
    - **Mu et al.** arXiv:1702.01417 [A]. **Li et al.** arXiv:2011.05864 [A]. Dominant directions and non-Gaussian embedding distributions.
    - **Beyer et al., ICDT 1999.** DOI 10.1007/3-540-49257-7_15 [C]. Distance concentration in high dimension.
    - **Herman.** arXiv:2609.00364 [A]. Recall is predictable from embedding statistics, so the statistics matter.
    - **Kuffo et al., SIGIR 2026.** DOI 10.1145/3805712.3809894 [A]. Recall against exact neighbours over-penalises semantically irrelevant misses.

## Compression options ranked for this project

**1. Precision reduction with an SZ-style error bound (FP16, then int8).**
- **Course mapping.** int8 scalar quantization is the course's SZ quantizer with a null predictor: code k = round(x/Δ), Δ = 2ε, |k| ≤ R = 127, and clipping as the exception path.
- **Analytical handle (my derivation, to be tested).** For a unit-norm query the score error is at most ε√D in the worst case and about ε/√3 RMS. A rank flip needs an adjacent score gap smaller than twice that error. The flip rate is therefore predictable from the measured gap distribution.
- **Pipeline position.** It cuts stored, transferred and kernel-read bytes 2× and 4×.
- **Fidelity metrics.** nDCG@10 on BEIR judgements, recall@k against the FP64 oracle, Kendall τ or rank-biased overlap on the top K, and maximum absolute score error.
- **Precedent.** pgvector `halfvec` and LinkedIn's FP16 stage.

**2. Matryoshka prefix truncation (1536 → 1024 / 768 / 512 / 256, re-normalised).**
- **Course mapping.** This is the transform stage: an energy-compacting representation with the tail coefficients dropped.
- **Pipeline position.** It cuts bytes and flops linearly.
- **Fidelity metrics.** nDCG@10 (OpenAI reports MTEB) and recall@k against the full-dimension oracle.
- **Controls.** PCA, and a Gaussian control on which truncation should fail.

**3. Lossless and entropy coding, as a quantified negative or marginal result.**
- Report the Shannon entropy of the FP32 bytes and of the int8 codes, plus the Huffman ratio.
- Published lossless ratios on embeddings are only about 1.2–1.5× (entry 30).
- A previous-value SZ predictor should make things worse. For uncorrelated neighbouring dimensions the residual variance is 2σ² (my derivation). That is a clean, course-native finding.
- All of this can be measured offline on CPU.

**Do not build:** PQ, OPQ, RaBitQ or binary codes as arms (first-pass territory, heavily studied), or a cuSZ/SZ3 integration (its smoothness prior does not hold for embeddings).

## Comparison table

| Prior work | What they did | What we do differently | Cite for |
|---|---|---|---|
| Das et al. 2026 (17) | FP8 coarse then FP16 exact re-rank on H200, M = 8,000, production | CPU baseline, transfer timing, break-even model, precision × dimension sweep, public data | Existence and scale of GPU exact re-rank; reduced precision in production |
| Quinn et al., ASPLOS'25 (13) | Custom CXL hardware for exact search in RAG | Commodity GPU, with compression as the variable | Why exact scoring matters for RAG |
| RUMMY, InSituANN, Liu et al. (16) | Engineer around PCIe in GPU ANN search | Measure how payload reduction moves the offload boundary for the scoring stage | PCIe as the known bottleneck |
| HF blog; Huerga-Pérez 2025 (19, 20) | Quantization and PCA against nDCG, storage only | Add kernel and transfer cost, GPU, and an error-bound model | Expected fidelity ranges and metrics |
| MRL, AdANNS (18) | Train nested embeddings; funnel search | Use truncation as a cost knob in an offload model | Legitimacy of truncation |
| DeepSZ, FedSZ, Feng et al. (29) | SZ on weights, gradients, embedding-table traffic | Error-bounded quantization judged by ranking fidelity | SZ-for-ML precedent |

## Gap analysis

**Well-trodden; drop these as claims:**
- GPU parallel beats GPU serial and CPU serial.
- A tiled kernel beats a naive one.
- PCIe dominates streamed GPU search.
- int8 and binary quantization with rescoring preserve recall.
- Two-stage coarse-then-exact pipelines on GPU.

**Not found in roughly 25 targeted searches.** Absence is not proof; an IEEE Xplore and Scopus pass is needed before claiming novelty.
- A measured, model-explained map of how payload precision and dimension shift the CPU-to-GPU offload break-even of the exact scoring stage, across (N, Q) and deployment scope.
- Ranking fidelity of the exact stage under an explicit error bound ε, with predicted versus observed rank flips.
- SZ-style compressors evaluated on retrieval embeddings with retrieval metrics.

**A non-obvious, falsifiable asymmetry (my model, not from the literature).** Take streamed GPU time as T₀ + N·d·b/B_pcie + Q·N·d/R_gpu and CPU time as Q·N·d/R_cpu, with b bytes per element.
- Truncating d leaves the existence condition for a crossover unchanged and raises N* in proportion to 1/d. Truncation favours the CPU at small N.
- Reducing b shrinks only the transfer term. It lowers N* unless the CPU gains more from the narrower type.
- A streamed crossover may not exist at Q = 1 against a SIMD or multi-core CPU.

## Position on motions

- **M1.** Replace "how much speed-up comes from parallelism" with this thesis: the exact-scoring offload boundary is governed by bytes moved per flop, and the two reduction families (precision, dimension) shift it differently and at different fidelity cost. The hypotheses are the three model predictions above plus the ε-to-rank-flip prediction.
- **M2.** Claim only the break-even map, the model and the error-bounded fidelity analysis on public 1,536-d embeddings. Position against Das et al. and Quinn et al. Realistic tier: an IEEE workshop or regional conference measurement paper, not a main track.
- **M3 / M6.** Relabel the workload.
  - "Re-ranking" is defensible only for N ≈ 10²–10⁴ per query.
  - N ≥ 10⁵ must be labelled as exact search, filtered fallback, or batched Q × K′.
  - N = 10⁷ at Q = 1 has no retrieval justification; defer or cut it.
  - Real embeddings are mandatory for every fidelity result; synthetic data is acceptable for timing only.
  - Candidate sets must be true near neighbours, not random rows, because score gaps are much tighter there.
  - Keep a Gaussian set as a negative control.
- **M4.** Use options 1 and 2 as arms and option 3 as an offline analysis. Report compression ratio, maximum score error, nDCG@10, recall@k and τ or rank-biased overlap.
- **M5.** pgvector `halfvec` and binary-quantize-plus-re-rank are the natural external counterparts of the compression arms. A scalar serial CPU baseline alone will not survive systems review: Quinn et al. benchmark against Sapphire Rapids.
- **M7 / M10.** Fidelity needs no GPU: FP64 oracle, 400 queries, bootstrap confidence intervals, all on CPU. That half of the paper can be finished before any sbatch round trip and is the minimum viable result.

## Repo files read

- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/course_slides/course_knowledge_base.md (in full)
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/tasks/001_batched_query_impact_analysis.md (in full)
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/tiran_project/cuda_vector_similarity_benchmark_spec_final.md (grep only: §1 and the scope sections around lines 9–15, 1011–1013, 1203–1245)

## Note for the user

The "claude.ai Runway" MCP servers need authorization in claude.ai connector settings and are unavailable until then. They were not needed for this task.
