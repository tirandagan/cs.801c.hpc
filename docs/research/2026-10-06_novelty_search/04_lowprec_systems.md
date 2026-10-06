# Agent 4: reduced-precision exact similarity on GPUs, and two-stage (reduced scan, full rescore) systems

Date of search: 2026-10-06. Scope: (a) reduced- or mixed-precision similarity computation on GPUs that still
guarantees an exact answer; (b) published systems with the same structure as `two_stage` (reduced-format scan on
the accelerator, full-precision rescoring of a window, full vectors often on host or SSD).

Sources used to resolve records: OpenAlex API (search and DOI lookup), Crossref API (DOI and IEEE Xplore
article numbers), arxiv.org abstract pages and PDFs, usenix.org, vldb.org, publisher PDFs on author pages.
Semantic Scholar returned HTTP 429 on every attempt and dblp served a bot-check page, so neither was used.
Read depth: [F] full text opened and the statement found (PDF text extracted locally with pdftotext, or the
arXiv HTML read); [A] abstract read at source; [M] metadata only. Grey literature (vendor engineering blogs,
documentation) is kept in its own section and labelled GREY.

## Bottom line

1. **(a) Nothing found that does what `two_stage` does on a GPU: a fixed-rate reduced-precision scan with a
   deterministic error bound used to certify the rescoring window, so the answer is exact.** Gowanlock's line
   (TED-Join, MiSTIC, FaSTED, RT-HiSS) is either full precision (FP64/FP32, exact) or mixed precision with
   *measured* accuracy loss and no refinement (FaSTED: "<0.06%" loss, minimum search accuracy 99.946%).
   The only published deterministic "reduced bits plus bound gives no accuracy loss" scheme I found in 2025-26
   is ANSMET (ISCA 2025), on near-memory processing, not a GPU, and it is the VA-file idea applied to bit
   prefixes (VA-file is already credited).
2. **(b) The two-stage structure is common and well published, and every system I found picks the window
   empirically** (oversampling factor, refine ratio, worklist length, or a convergence threshold). None of them
   claims exactness. RaBitQ-family GPU work (Shi et al., Jasper) uses the bound to *avoid* reranking or does not
   rerank at all. Elastic says outright that its BBQ rescoring "is not dependent on the estimated quantization
   error". So the bound-certified window as opposed to an oversampling factor is a real distinction worth
   stating. The closest systems, BANG (IEEE TBD 2025), FusionANNS (FAST 2025), FaTRQ (DATE 2026), PilotANN
   (KDD 2026) and Ascend-RaBitQ / Chimera (arXiv 2026), must be cited as the structural precedent.
3. **FaTRQ (DATE 2026) is the nearest thing to our W_99.** It reports the full-precision refinement depth
   needed to recover the true top-10 "with 99% probability" (70 of 100 candidates without its estimator, 25
   with it) in a GPU-index-plus-SSD-refine pipeline. It has no certified window and no code-width sweep, but
   our "empirical W_99 vs certified window" framing should cite it.
4. **Outside my scope but important: "To GPU or Not to GPU" (Mageirakos et al., ETH, arXiv 2605.15957, May
   2026)** measures exhaustive (exact) FAISS search on an H100 over PCIe 5.0 against a CPU and finds "a tie with
   cpu on most queries". The conclusion is that GPU vector search "does not pay off unless the vector index is
   resident on the GPU". This is partial prior evidence for H2 and has per-phase (data movement) timing. It
   should go to whoever owns contribution 1. Closeness 3.
5. **One margin argument is published elsewhere.** Zhou et al. (arXiv 2609.24322, Sep 2026) state that top-1
   results survive quantization "only when the gap exceeds twice the maximum rounding error". That is the same
   2-delta margin logic as our certified window, but for *model-weight* quantization of the encoder, not for
   stored vectors. Cite it as related logic; it does not cover contribution 2.

No paper scored 4 or 5 in my scope.

---

## Main table (all resolved at source)

Columns for (b) systems: **Window** = how the rescoring set is chosen; **Exact?** = whether exactness of
the final top-k is claimed; **Per-phase timing** = whether link or phase times are reported.

| # | Record | Depth | Scope | Window | Exact? | Per-phase timing | Overlap | Close |
|---|---|---|---|---|---|---|---|---|
| 1 | Mageirakos et al., To GPU or Not to GPU (arXiv 2026) | F | C1/H2 lead | n/a | ENN is exact | yes (data movement vs VS vs relational) | H2 partial | 3 |
| 2 | Zhang, Ponzina, Rosing, FaTRQ (DATE 2026) | F (arXiv) | b | learned estimator + early stop; empirical 99% depth | no | runtime breakdown figure (index 2-15%, refine dominates) | C2 (W_99 analogue), two_stage structure | 3 |
| 3 | Venkatasubba et al., BANG (IEEE TBD 2025) | F (arXiv v4) | b | worklist t, "empirically set to 152" | no | yes, Table III: GPU / CPU / CPU-GPU transfer | two_stage structure; per-phase | 2 |
| 4 | Tian et al., FusionANNS (FAST 2025) | F (arXiv) | b | mini-batches stopped by thresholds epsilon, beta | no ("guaranteeing high accuracy", qualitative) | no | two_stage structure | 2 |
| 5 | Li et al., ANSMET (ISCA 2025) | F | a | deterministic lower bound from partial bits | "guarantees no accuracy loss" | n/a (NDP) | method (bound from reduced bits gives exactness) | 2 |
| 6 | Curless & Gowanlock, FaSTED (ICPP 2025) | F (arXiv) | a | none (no refinement) | no; loss "<0.06%" | end-to-end only | framing contrast | 2 |
| 7 | Gui et al., PilotANN (KDD 2026) | A | b | GPU on SVD-reduced vectors, CPU refine with full vectors | no | not checked | two_stage structure | 2 |
| 8 | He et al., Ascend-RaBitQ (arXiv 2026) | A + partial F | b | Top-kk candidates to host CPU | no | no breakdown | two_stage structure (NPU) | 2 |
| 9 | Chen et al., Chimera (arXiv 2026) | A | b | GPU low-precision codes, CPU high-precision scoring | no | not checked | two_stage structure | 2 |
| 10 | Hsu et al., HAVEN (arXiv 2026) | A | b | IVF-PQ + rerank (modelled) | no | modelled rerank data movement | C1 framing for the rerank link | 2 |
| 11 | Munugala & Gowanlock, RT-HiSS (SC'26, arXiv 2609.01975) | A | a | RT-core filter, CUDA-core refine | yes, "exact" | not checked | filter-refine on GPU, but full precision | 2 |
| 12 | Zhou et al., Undetected Damage of Quantization (arXiv 2026) | A | a (logic) | gap > 2 x max rounding error | per-input certificate | n/a | 2-delta margin logic | 2 |
| 13 | Okajima & Yoshida, Limits of quantization on dense top-k (arXiv 2026) | A | a (theory) | n/a | n/a | n/a | C2 context (bits/coord vs N) | 2 |
| 14 | Sun et al. (incl. Sheng Di), LAM (arXiv 2026) | A | a (bound) | n/a | "a bound on score perturbation, not a certificate of unchanged ranking" | perf model | C2/C3 framing; SZ group | 2 |
| 15 | Chern et al., TPU-KNN (NeurIPS 2022) | A | a / C1 | approx top-k, recall in expectation | no | analytic perf model | C1 partial (accelerator cost model) | 2 |
| 16 | Sharma, TileMaxSim (arXiv 2026) | A | C1 lead | n/a | "rankings match reference MaxSim" | roofline, 80.2% of H100 HBM BW | C1 partial (H100 bandwidth-bound scoring) | 2 |
| 17 | Dazzi et al., Exact NN on FPGA (arXiv 2025) | F (arXiv HTML) | C1 lead | n/a (full precision) | yes | PCIe streamed vs in-memory, A100 compared | C1/H2 partial (other accelerator) | 2 |
| 18 | Gallet & Gowanlock, TED-Join (HiPC 2022) | A | a | n/a | FP64, exact | no | none | 1 |
| 19 | Donnelly & Gowanlock, MiSTIC (HiPC 2024) | A | a | index candidates refined by distance | exact range query | no | none | 1 |
| 20 | Ji & Wang, flyKNNG (ICS 2022) | A | a | n/a | "exact" KNNG on tensor cores; precision not stated in abstract | no | possible (a) precedent, full text needed | 1-2 |
| 21 | Ju et al., Reduced precision time-series mining (IPDPS 2022) | A | a | n/a | "sufficient accuracy" | no | none | 1 |
| 22 | Chen et al., ANNS-AMP (arXiv 2026) | A | a | adaptive mixed precision | no; loss < 2.7% | no | none | 1 |
| 23 | McCoy, Wang, Pandey, Jasper (arXiv 2026) | F (PDF grep) | b | no reranking found | no | roofline | none (RaBitQ on GPU without rerank) | 1 |
| 24 | Shi et al., GPU IVF-RaBitQ (PVLDB 19(11) 2026), known | F | b | avoids raw-vector rerank | no | batch 10^4 | new venue info only | known |
| 25 | Zhang et al., RUMMY (NSDI 2024) | A | b / C1 | n/a (full vectors streamed over PCIe) | IVF | pipelined transfer | C1 framing | 1 |
| 26 | Jiang et al., GustANN (PACMMOD / SIGMOD 2026) | A (search snippet + OpenAlex) | b | graph on SSD | no | CPU-assisted PCIe | none | 1 |
| 27 | Chen et al., REIS (ISCA 2025) | F (PDF grep) | b | binary scan, INT8 rerank of top-10k | no | n/a (in-storage) | structure (in SSD) | 1 |
| 28 | Xue et al., SilverTorch (SIGIR 2026) | A | a | fused int8 ANN kernel | no | not checked | none | 1 |
| 29 | Zhang et al., AIR Top-K (SC23); Li et al., RadiK (ICS 2024); Gaihre et al., Dr. Top-k (arXiv 2021) | A | top-k | n/a | exact selection | batch 1 reported (AIR, RadiK) | none | 1 |
| 30 | Dziarmaga et al., Prof-K (arXiv 2026) | A | top-k | sampled threshold + run-time check | exact w.p. >= 1 - eps, fallback | n/a | spirit of "certify, else fall back" | 1 |
| 31 | Subramanya et al., DiskANN (NeurIPS 2019); Wang et al., Starling (PACMMOD 2024); Zhang & He, Zoom (arXiv 2018); Wieschollek et al., PQT (CVPR 2016) | M / A | b | PQ in RAM or GPU, full-vector rerank from SSD | no | not checked | structure (CPU/SSD) | 1 |

---

## Part (a): reduced or mixed precision on GPUs with an exact answer

### Gowanlock line of work (Northern Arizona University)

**Gallet, B., Gowanlock, M. "Leveraging GPU Tensor Cores for Double Precision Euclidean Distance
Calculations" (TED-Join). IEEE HiPC 2022, pp. 135-144. DOI 10.1109/HiPC56025.2022.00029; Xplore 10106311;
arXiv 2209.11287.** [A]
FP64 Euclidean distances expressed as MMA on tensor cores, evaluated on the distance similarity self-join.
Helps most at low dimensionality ("≤4"). Full precision throughout, so exact, but no reduced precision.
OVERLAP: none. Closeness 1.

**Donnelly, B., Gowanlock, M. "Multi-Space Tree with Incremental Construction for GPU-Accelerated Range
Queries" (MiSTIC). IEEE HiPC 2024, pp. 132-142. DOI 10.1109/HiPC62374.2024.00024; Xplore 10884386.** [A]
An index that mixes metric and coordinate partitioning. "The indexes partition the space to generate a set of
candidate points for a given query which are later refined by distance calculations." This is exact
filter-and-refine, but the filter is spatial, not reduced precision. OVERLAP: none. Closeness 1.

**Curless, B., Gowanlock, M. "Fast and Scalable Mixed Precision Euclidean Distance Calculations Using GPU
Tensor Cores" (FaSTED). Proc. ICPP 2025. DOI 10.1145/3754598.3754636; arXiv 2508.21230.** [F, arXiv PDF]
FP16 multiply and FP32 accumulate on A100 tensor cores for brute-force distance similarity search, d up to
4096 (real datasets up to 960), about 150 TFLOPS. There is **no refinement step**. Accuracy is measured
against FP64 GDS-Join: "We also quantify the accuracy loss of our mixed precision algorithm to be <0.06% when
compared to the FP64 baseline"; "The maximum accuracy loss occurs on Cifar60K ... which still achieves a very
high accuracy of 99.946%." Timing is end to end ("we include all overheads, such as allocating memory,
transferring data to and from the GPU"), with no per-phase split. OVERLAP: framing only. It is the opposite
design choice to ours (it accepts measured loss, we certify). Cite it as the mixed-precision GPU precedent.
Closeness 2.

**Munugala, R. R., Gowanlock, M. "RT-HiSS: Ray Tracing Accelerated High Dimensional Vector Similarity
Searches." To appear, SC'26. arXiv 2609.01975.** [A]
"the first exact GPU RT-core-based similarity search algorithm for high-dimensional datasets ... uses RT
cores for fast index construction and searches, followed by candidate refinement on CUDA cores." This is exact
GPU filter-and-refine, but the filter is geometric (RT cores), not a reduced-precision code. OVERLAP: method
shape only (filter on one unit, exact refine on another). Closeness 2.

Conclusion for this line: **no Gowanlock paper combines reduced precision with a refinement that restores
exactness.** FaSTED's own conclusion argues that refinement is unnecessary because the loss is negligible.

### Other reduced-precision GPU similarity work

**Ji, Z., Wang, C.-L. "Efficient exact K-nearest neighbor graph construction for billion-scale datasets using
GPUs with tensor cores" (flyKNNG). ACM ICS 2022, pp. 1-12. DOI 10.1145/3524059.3532368.** [A]
Tensor-core distance matrix with on-the-fly top-k for an exact KNN graph, "4.67X speedup compared with
CUML/FAISS". The abstract does not state the tensor-core precision, and ACM full text returned 403 (OpenAlex:
closed access). If it uses FP16/TF32 and still claims exactness, check how. OVERLAP: possibly (a); unknown.
Closeness 1-2 pending full text.

**Ju, Y., Raoofy, A., Yang, D., Laure, E., Schulz, M. "Exploiting Reduced Precision for GPU-based Time Series
Mining." IEEE IPDPS 2022, pp. 124-134. DOI 10.1109/IPDPS53621.2022.00021; Xplore 9820614.** [A]
Multi-dimensional matrix profile on multiple A100s in reduced precision: "an additional factor of 1.4x when
switching to reduced precision while maintaining sufficient accuracy." No exactness claim in the abstract.
OVERLAP: none on exactness; it is an IEEE HPC precedent for reduced-precision similarity search with an
accuracy study. Closeness 1.

**Chen, M., et al. "ANNS-AMP: Accelerating Approximate Nearest Neighbor Search via Adaptive Mixed-Precision
Computing." arXiv 2606.07156, 2026.** [A]
Per-query, per-subspace bit-width prediction with an accelerator; "accuracy loss below 2.7%". No full-precision
verification. Closeness 1.

**Li, Y., Jin, Y., Tian, B., Zhang, H., Gao, M. "ANSMET: Approximate Nearest Neighbor Search with Near-Memory
Processing and Hybrid Early Termination." ISCA 2025, pp. 1093-1107. DOI 10.1145/3695053.3731013.** [F]
DIMM-side near-data processing fetches partial dimensions and partial bits, then computes a conservative
distance lower bound and stops the fetch when the bound exceeds the current threshold. Quotes: "By always using
lower bounds, our early termination algorithm guarantees no accuracy loss"; "Our approach has no accuracy loss,
and can even be used in accurate search algorithms like kmeans and kNN"; for inner product, "the unfetched
dimensions may contribute negative values ... Relying only on partial dimensions can only use conservative
distance lower bounds." OVERLAP: method. A deterministic bound from reduced-precision data preserves the exact
answer, which is the VA-file principle (already credited) applied to bit prefixes on NDP hardware. It does not
measure a rescoring window, a code-width sweep or a GPU. Closeness 2. Cite it next to VA-file as the 2025
architecture-venue instance.

**Xue, B., et al. "SilverTorch: A Unified Model-based System to Democratize Large-Scale Recommendation on
GPUs." SIGIR 2026, pp. 2139-2149. DOI 10.1145/3805712.3809755; arXiv 2511.14881.** [A]
A "fused Int8 ANN kernel for nearest neighbor search" on GPUs, serving recommendation in production. No
exactness claim. Closeness 1.

**Chern, F., Hechtman, B., Davis, A., Guo, R., Majnemer, D., Kumar, S. "TPU-KNN: K Nearest Neighbor Search at
Peak FLOP/s." NeurIPS 2022, pp. 15489-15501. DOI 10.52202/068431-1127; arXiv 2206.14286.** [A]
"motivated by an accurate accelerator performance model that takes into account both the memory and
instruction bottlenecks", with "an analytical guarantee of recall in expectation". This is approximate top-k
on TPU, for query batches. OVERLAP: C1 partial (an analytic accelerator cost model for brute-force kNN), not
exactness. Closeness 2.

**Zhou, L., Zirilli, A., Solombrino, D., Dessì, R., Rodolà, E. "The Undetected Damage of Quantization on
Retrieval and How to Fix It." arXiv 2609.24322, 21 Sep 2026.** [A]
Model (encoder) quantization changes "14 to 46% of its top-1 retrieval results"; "top-1 results survive
quantization only when the gap exceeds twice the maximum rounding error". OVERLAP: the same 2 x max-error margin
logic as our certified window (s~_(K) - 2 delta), but the quantity being quantized is the model producing the
embeddings, not the stored vectors, and the result is per-input routing, not a rescoring window. Closeness 2.
Cite it as related reasoning, published within the last month.

**Okajima, K., Yoshida, T. "What Limits Does Quantization Place on Dense Top-k Retrieval? A Theoretical
Study." arXiv 2606.11780, 2026.** [A]
With B bits per coordinate, "perfect top-k retrieval requires Bd = Ω(k ln N)"; for l2-normalized uniform
scalar quantization there is "a precision threshold B* = O(ln ln N) below which no dimension suffices". OVERLAP:
theoretical context for contribution 2 (4-bit certifies nothing, 1-bit has no bound), but no rescoring and no
measurement. Closeness 2.

**Sun, B., Chen, L., Chowdhury, A. A., Ma, X., Yang, C.-H., Xia, M., Zawad, S., Di, S., et al. "LAM: Efficient
Lossy Agent Memory Framework With A Retrieval-Score Error Bound." arXiv 2609.32256, 2026.** [A]
Deduplication of agent memory with "a substitution bound on retrieval scores - a bound on score perturbation,
not a certificate of unchanged ranking". Sheng Di, of the SZ group, is an author. OVERLAP: contribution 2/3
framing (a score error bound from lossy reduction); it does not certify a ranking. Closeness 2. Worth knowing,
because the SZ group is a likely reviewer pool and is now working on retrieval-score bounds.

**GPU top-k selection.** Zhang, J., Naruse, A., Li, X., Wang, Y. "Parallel Top-K Algorithms on GPU: A
Comprehensive Study and New Methods" (AIR Top-K), SC23, DOI 10.1145/3581784.3607062 [A]: "For batch sizes 1
and 100, respectively, AIR Top-K shows 1.98--21.48× ..." and "minimize CPU-GPU communication and device data
access". Li, Y., et al. "RadiK", ICS 2024, pp. 537-548, DOI 10.1145/3650200.3656596 [A]: "optimization
framework tailored for high memory bandwidth ... up to 2.5× speedup over the prior art for non-batch queries".
Gaihre, A., et al. "Dr. Top-k", arXiv 2109.08219 (artifact DOI 10.1145/3476484) [A]. Dziarmaga, T., et al.
"Prof-K", arXiv 2608.12573, 2026 [A]: exact top-k via a sampled threshold with probability at least 1 - eps
and "A run-time check detects the rare fail[ures]". OVERLAP: none with our claims. They matter only as citations
if the paper discusses device-side selection (deferred to the final). Closeness 1.

---

## Part (b): two-stage systems (reduced scan, full-precision rescore)

**Venkatasubba, K., Khan, S., Singh, S., Simhadri, H. V., Vedurada, J. "BANG: Billion-Scale Approximate
Nearest Neighbour Search Using a Single GPU." IEEE Transactions on Big Data 11(6):3142-3157, Dec 2025. DOI
10.1109/TBDATA.2025.3581085; Xplore 11045134; arXiv 2401.11324 (v4, Apr 2025).** [F on arXiv v4]
PQ-compressed vectors on the GPU, graph on the host, and full vectors copied asynchronously to the GPU for an
exact re-rank. Window: the worklist, "The lower bound for t is k, and the maximum value of t is empirically set
to 152 for our experiments." Exactness: not claimed; "re-ranking improved the recall by 10-15%". Per-phase:
Table III, "Breakdown of the total ANNS execution time for 10-recall@10 = 0.9 and query batch size = 10,000",
with GPU processing, CPU processing and data transfer (CPU and GPU) listed separately. No PCIe byte counts.
OVERLAP: two_stage structure and per-phase reporting, at batch 10^4 and in ANN rather than exact search.
Closeness 2. IEEE, so it goes on the full-text list.

**Tian, B., Liu, H., Tang, Y., Xiao, S., Duan, Z., Liao, X., Jin, H., Zhang, X., Zhu, J., Zhang, Y. "Towards
High-throughput and Low-latency Billion-scale Vector Search via CPU/GPU Collaborative Filtering and
Re-ranking" (FusionANNS). USENIX FAST 2025, pp. 171-185; arXiv 2409.16576.** [F on arXiv]
PQ codes pinned in GPU HBM, raw vectors on SSD, IDs and graph in host memory. Window: "We terminate the
re-ranking process if the change rate of the max-heap for successive mini-batches is smaller than a given
threshold ε continuously for total β times", so it is empirical. Exactness: "while guaranteeing high accuracy"
(qualitative; recall@10 measured). Per-phase: none for its own pipeline (it has an SPANN breakdown and I/O
counts). OVERLAP: structure. Closeness 2.

**Zhang, T., Ponzina, F., Rosing, T. "FaTRQ: Tiered Residual Quantization for LLM Vector Search in
Far-Memory-Aware ANNS Systems." DATE 2026, pp. 1-7. DOI 10.23919/DATE69613.2026.11539352; Xplore 11539352;
arXiv 2601.09985.** [F on arXiv]
Motivation measured on a GPU pipeline (cuVS, "index and quantized vectors reside in GPU memory while
full-precision vectors are mmaped on the host. On an A10 GPU with a 40-thread CPU, index traversal accounts for
only 2-15% of query time ... whereas refinement dominates due to random SSD I/O and distance computation").
FaTRQ streams ternary residual codes from CXL far memory to refine coarse scores before any full-vector read;
the abstract says "Refinement stops early once a candidate is provably outside the top-k". The body, however,
uses "a lightweight linear calibration model offline that directly optimizes for recall in the boundary region",
so the stop rule looks learned rather than a deterministic certificate (check the DATE version). The key
sentence for us: "Without FaTRQ, recovering the true top-10 with 99% probability requires scanning up to 70
full-precision vectors out of 100 candidates. With FaTRQ, the same guarantee is reached within 25." Datasets:
88M SBERT and 100M CLIP, 768-d. OVERLAP: contribution 2 (an empirical 99% refinement depth, the analogue of our
W_99) and the two_stage structure. It differs in having no deterministic certified window, no code-width sweep,
a learned estimator and approximate (85-95%) recall. Closeness 3.

**Gui, Y., Yin, P., Yan, X., Zhang, C., Zhang, W., Cheng, J. "PilotANN: Memory-Bounded GPU Acceleration for
Vector Search." KDD 2026, pp. 348-358. DOI 10.1145/3770854.3780192; arXiv 2503.21206.** [A]
"three complementary stages of increasing precision and decreasing computational cost: (i) GPU-accelerated
subgraph traversal using SVD-reduced vectors; (ii) CPU refinement; and (iii) precise search using complete
vectors." The reduced format is dimension reduction, not bit width; ANN, not exact. Window: graph-search
parameters (empirical). OVERLAP: structure. Closeness 2.

**He, F., et al. "Ascend-RaBitQ: Heterogeneous NPU-CPU Acceleration of Billion-Scale Similarity Search with
1-bit Quantization." arXiv 2605.16007 (v2 Jun 2026).** [A; HTML partly read]
"AI Core-accelerated coarse ranking on 1-bit quantized vectors, on-device AI CPU Top-k processing, and host
CPU fine re-ranking on full-precision vectors". It argues that "performing full-precision re-ranking on the NPU
would require gathering raw vectors from CPU DRAM". The window is a Top-kk parameter, not RaBitQ's bound (as
far as I read). Exactness not claimed; no per-phase breakdown. OVERLAP: structure (NPU, not GPU). Closeness 2.

**Chen, Y., Liu, J., Meliou, A., Yan, X. "Chimera: Efficient Multi-Vector Retrieval via GPU-CPU
Co-Processing." arXiv 2608.23553, Aug 2026.** [A]
"stores highly compressed, low-precision quantization codes on the GPU while maintaining high-precision data in
CPU memory ... a GPU-CPU collaborative scoring scheme that completely avoids vector data transfer". The setting
is multi-vector (ColBERT-style). It names "CPU-GPU data movement" as the bottleneck of PLAID. OVERLAP:
structure; it rescores on the CPU rather than moving rows to the GPU (our two_stage gathers FP32 rows and
rescores on the GPU). Closeness 2.

**Hsu, P.-K., Xu, W., Liu, Q., Rosing, T., Yu, S. "HAVEN: High-Bandwidth Flash Augmented Vector ENgine for
Large-Scale Approximate Nearest-Neighbor Search Acceleration." arXiv 2603.01175, 2026.** [A]
"achieving high recall requires reranking which fetches full-precision vectors ... This off-GPU data movement
introduces substantial latency and throughput degradation." It models IVF-PQ plus rerank with on-package flash
and reports rerank throughput up to 20x. OVERLAP: C1 framing applied to the rerank link (the bytes of the window
gather dominate). Modelled, not measured on real hardware. Closeness 2.

**McCoy, H., Wang, Z., Pandey, P. "GPU-Accelerated ANNS: Quantized for Speed, Built for Change" (Jasper).
arXiv 2601.07048 (v3 Feb 2026; latest Jul 2026).** [F, PDF grep]
Vamana on GPU with a GPU RaBitQ implementation; "achieves up to 80% peak utilization as measured by the roofline
model". The PDF has no rerank or refine step for RaBitQ: the RaBitQ path is compared with an "exact" (full
vector) path. OVERLAP: none on windows; roofline framing only. Closeness 1.

**Shi, J., Gao, J., Xia, J., Fehér, T. B., Long, C. "GPU-Native Approximate Nearest Neighbor Search with
IVF-RaBitQ: Fast Index Build and Search." PVLDB 19(11):3454-3467, 2026. DOI 10.14778/3836663.3836701.**
[F] ALREADY CREDITED as arXiv 2602.23999. **New:** it is now published in PVLDB vol. 19, so update the
citation. It explicitly positions RaBitQ as avoiding rerank: "IVF-RaBitQ attains a more favorable
efficiency–accuracy balance without relying on reranking of raw vectors", and it benchmarks at "batchsize =
10^4". It does not use the bound to size a rescoring window.

**Zhang, Z., Liu, F., Huang, G., Liu, X., Jin, X. "Fast Vector Query Processing for Large Datasets Beyond GPU
Memory with Reordered Pipelining" (RUMMY). USENIX NSDI 2024, pp. 23-40.** [A]
Streams IVF clusters host-to-GPU with reordering to overlap transmission and compute, batch-oriented. Against a
64-vCPU CPU: "up to 23.1× better performance". OVERLAP: C1 framing (the streamed scope at batch); no reduced
precision. Closeness 1. InSituANN (already credited) calls it "the PCIe-bound Rummy baseline".

**Jiang, H., Guo, H., Xie, M., Shu, J., Lu, Y. "High-Throughput, Cost-Effective Billion-Scale Vector Search
with a Single GPU" (GustANN). PACMMOD / SIGMOD 2026. DOI 10.1145/3769799.** [M + search snippet]
GPU graph search with on-SSD data and "CPU-assisted transfer to address PCIe bandwidth bottleneck".
Closeness 1.

**Xi, J., Mo, C., Karsin, B., Chirkin, A. M., Li, M., Zhang, M. "VecFlow." PACMMOD 2025 / SIGMOD 2026. DOI
10.1145/3749189.** [A] Filtered ANN on GPUs; no rescoring window. Closeness 1.

**Chen, K., et al. "REIS: A High-Performance and Energy-Efficient Retrieval System with In-Storage
Processing." ISCA 2025, pp. 1171-1192. DOI 10.1145/3695053.3731116; arXiv 2506.16444.** [F, PDF grep]
In-SSD IVF with binary quantization, then "the embedded core first fetches the top-10k embeddings from the
INT8 embedding region ... recalculates the distances in INT8 precision". The window is a fixed 10k; the rerank
format is INT8, not full precision; not exact. Closeness 1.

**Earlier and CPU or SSD structural precedents (for completeness).** Subramanya, S. J., et al. "DiskANN",
NeurIPS 2019, pp. 13748-13758 [M]: PQ in RAM, full vectors on SSD. Wang, M., et al. "Starling", PACMMOD
2024, DOI 10.1145/3639269 [M]. Zhang, M., He, Y. "Zoom: SSD-based Vector Search for Optimizing Accuracy,
Latency and Memory", arXiv 1809.04067 [A]: "A 'preview' step ... leveraging compressed vectors in memory ... A
'fullview' step on SSDs reranks those candidates with their full-length vector". Wieschollek, P., et al.
"Efficient Large-scale Approximate Nearest Neighbor Search on the GPU", CVPR 2016, pp. 2027-2035, arXiv
1702.05911 [A]: GPU PQ tree with "a parallelizable re-ranking strategy". All are empirical windows with no
exactness claim. Closeness 1.

### Grey literature (engineering reports with numbers; label as GREY if cited)

| Source | Depth | Structure | Window | Exact? | Numbers |
|---|---|---|---|---|---|
| Chirkin, Naruse, Fehér, Wang, Nolet, NVIDIA Technical Blog, "Accelerating Vector Search: RAPIDS cuVS IVF-PQ Performance Tuning (Part 2)", 18 Jul 2024 | F | **GPU IVF-PQ scan, CPU refine with dataset on host**: "keep the index on the GPU and the dataset on the host, so the refinement operation is performed on CPU" | `refine_ratio`, "Although not required, we usually set ... an integer multiple"; x1/x2/x4 tested | no | "Ratio x2 achieves the 0.99 recall"; refinement "~25% cost to the QPS" |
| NVIDIA cuVS docs, IVF-PQ indexing guide | F | rerank K0 > K candidates "with exact distances against the original dataset"; "can be staged or performed where the original vectors are available" | K0 > K, about 4x typical | no | none |
| Shakir, Aarsen, Lee, Hugging Face blog, "Binary and Scalar Embedding Quantization for Significantly Faster & Cheaper Retrieval", 22 Mar 2024 | F | binary or int8 retrieval, rescore with float32 query | `rescore_multiplier` in {1, 4, 10}, empirical | no | int8 ~97% retained without rescoring, ~99% with multiplier 4; CPU only, no GPU timing |
| Trent, Elastic Search Labs, "Better Binary Quantization (BBQ) in Lucene and Elasticsearch", 11 Nov 2024 | F | 1-bit (RaBitQ-derived) HNSW, rerank with float32 | oversampling, e.g. 3x | no; **"Rescoring is not dependent on the estimated quantization error"** | "above 90% recall with only 3x oversampling" (CohereV3 1M) |
| Vestal, Elastic Search Labs, "Fast vs. accurate: Measuring the recall of quantized vector search", 20 Mar 2026 | A | BBQ HNSW vs exact float32 flat | "top 100 roughly similar docs" | no, disclaims | recall@10 0.992 to 1.000 at 1k-40k docs |
| Mazanec et al., OpenSearch blog, "Reduce costs with disk-based vector search", 18 Jun 2025 | F | quantized in memory, full vectors on disk, "lazily load the full-precision vectors of these candidates" | `oversample_factor` | no | recall@100 0.94-0.98 |
| Łukawski, Qdrant article, "Scalar Quantization", 27 Mar 2023 | A | int8 search plus rescoring with originals | oversampling | no | precision change 0% to -0.3% |
| Thoresen, Vespa blog, "Embedding Tradeoffs, Quantified", 14 Jan 2026 | A | hamming retrieval, float-float rerank from disk | not stated | no | binary keeps 87-98% of quality |

Every grey source picks the window by an oversampling factor tuned empirically, none claims exactness, and
none runs the rescoring as a GPU gather of FP32 rows with timed links. The NVIDIA cuVS blog is the closest
structural match to `two_stage` (GPU reduced-format scan, host-resident full vectors, refine on CPU).

### Leads outside my scope, passed on

**Mageirakos, V., André, J., Kabić, M., Wu, B., Chronis, Y., Alonso, G. "To GPU or Not to GPU: Vector Search
in Relational Engines." arXiv 2605.15957, 15 May 2026.** [F, PDF]
TPC-H extended with text (Qwen 0.6B, d = 1024) and image (SigLIP2, d = 1152) embeddings; exhaustive search
("exact nearest neighbor search (100% recall). It uses FAISS's brute-force search kernels") and IVF/CAGRA, on
H100 NVL over PCIe 5.0, GH200 (NVLink-C2C) and GB10, k = 100. Key quotes: "When pcie is used for ENN, the
performance is a tie with cpu on most queries, with Q11, Q13, Q18 winning by 1.4×–3.7×"; "For ENN, the copy-di
strategy using nvlink is 4×–19× faster than cpu"; "running vector search on a GPU does not pay off unless the
vector index is resident on the GPU." Per-phase bars separate relational operators, vector search and data
movement. There is no analytic bytes model ("they don't model time purely as bandwidth calculations"). The CPU
in the PCIe comparison is the 72-core GH200 Grace CPU, while the H100-PCIe host is a 16-core EPYC 9124
(Table 2). The queries come from SQL plans with batches, not Q = 1. OVERLAP: **H2 partial**: the streamed GPU
does not beat the CPU over PCIe. Our differences: Q = 1, a calibrated per-link model, int8 and a 16-thread
NUMA-bound SIMD baseline. Closeness 3. Must be cited.

**Dazzi, P., Guglielmo, W., Nardini, F. M., Perego, R., Trani, S. "Exact Nearest-Neighbor Search on
Energy-Efficient FPGA Devices." arXiv 2510.16736, 2025.** [F, HTML]
Exact kNN on FPGA in two modes, streamed dataset (over PCIe, "12.5 GB/s") and in-memory; MS MARCO text
embeddings (769-d) among others; batches from 1 to 6,980 queries; versus an A100 at small batch, "lower
latencies (8.1×)". OVERLAP: C1/H2 framing (streamed vs resident, link bandwidth) on another accelerator.
Closeness 2.

**Sharma, A. "TileMaxSim: IO-Aware GPU MaxSim Scoring with Dimension Tiling and Fused Product Quantization."
arXiv 2606.26439, 2026.** [A]
"a roofline analysis of MaxSim on modern GPUs ... On NVIDIA H100 GPUs, TileMaxSim reaches 80.2% of peak HBM
bandwidth"; "rankings match reference MaxSim"; it rescores 100K candidates in 1.2 ms. OVERLAP: C1 partial
(bandwidth-bound H100 scoring of a candidate set, multi-vector). Closeness 2.

---

## IEEE full text needed (author has Xplore access)

1. **BANG, IEEE TBD 11(6):3142-3157 (2025), Xplore 11045134.** Check that the journal version keeps the
   per-phase breakdown (Table III in arXiv v4: GPU / CPU / transfer). Check whether it reports PCIe bytes or
   bandwidth, whether the re-rank worklist is still "empirically set", and whether any exactness claim or
   bound-based rerank was added in revision.
2. **FaTRQ, DATE 2026, Xplore 11539352.** Check whether "provably outside the top-k" is a deterministic bound
   or the learned calibration of the arXiv body. Check whether the "99% probability ... 70 of 100 / 25"
   refinement-depth result is in the published version, and the GPU (A10, cuVS) runtime breakdown. This decides
   whether contribution 2 needs a sentence distinguishing a certified window from a calibrated one.
3. **Ju et al., IPDPS 2022, Xplore 9820614.** Check whether the reduced-precision matrix profile includes any
   higher-precision verification of the top matches (a precision-recovery step). If it does, it is an IEEE HPC
   precedent for "reduced precision plus exact verification" in similarity search.
4. **Gallet & Gowanlock, HiPC 2022, Xplore 10106311** (low priority). Confirm FP64 only and no reduced-precision
   variant with refinement.
5. **Donnelly & Gowanlock, HiPC 2024, Xplore 10884386** (low priority). Confirm the refine step is full
   precision and there is no mixed-precision filter.

Non-IEEE but worth a library request: **flyKNNG (ICS 2022, DOI 10.1145/3524059.3532368, closed access).**
Check the tensor-core precision (FP16 / TF32 / FP32) and how "exact" is maintained if it is reduced.

## UNVERIFIED leads (not in the main table)

- Qdrant documentation default oversampling factors ("2.0 for Scalar and 3.0 for PQ"): seen only in a search
  snippet; the docs page fetch failed.
- Neo4j blog "Rescored binary vector search in Neo4j" (2026), Apache Lucene PR #16705 "Prefetch full-precision
  vectors when rescoring", Qdrant issue #9352 "Scalar quantization + rescore breaks Dot/IP query scaling
  invariance": seen in search results only, not opened.
- "FLASH-MAXSIM: IO-Aware Fused Kernels for Late-Interaction Retrieval" (2026), "OrchANN: Hierarchical
  Orchestration for Skewed Out-of-Core Vector Search" (2025): titles only, from OpenAlex search listings.
- Dr. Top-k's SC21 proceedings DOI: OpenAlex showed only the arXiv record and an artifact DOI (10.1145/3476484).
- Ko, Keivanloo, Lakshman, Schkufza, "Low-Precision Quantization for Efficient Nearest Neighbor Search", arXiv
  2110.08919 [A]: int quantized distance metrics, "only a 2% reduction in recall"; venue unknown; no rescoring
  found in the abstract.

## Negative searches (queries that found nothing close to a bound-certified reduced-precision GPU rescoring window)

Web search (standard or extended):
- "Gowanlock TED-Join tensor core distance similarity join"; "MiSTIC mixed precision similarity join tensor
  cores Gowanlock"; "Curless Gowanlock 2026 tensor core mixed precision k nearest neighbor refinement FP16
  candidate FP64 verification" (no follow-up to FaSTED with refinement).
- "exact k nearest neighbor GPU FP16 tensor cores refinement guarantee exact result".
- "mixed precision nearest neighbor search error bound GPU half precision filter refine exact".
- "mixed precision similarity join GPU false positives false negatives epsilon boundary recheck higher precision
  guarantee exact result".
- "brute-force k-nearest neighbor GPU int8 dp4a dot product embeddings exact rerank"; "dp4a int8 similarity
  search GPU kernel embeddings brute force throughput paper"; "GPU int8 tensor core IMMA nearest neighbor search
  quantized vectors exact distance re-ranking paper" (no published exact int8/dp4a/IMMA scan with exact
  rescoring).
- "exact top-k inner product search quantized scan error bound candidate verification GPU full precision
  rescoring guarantee".
- "VA-file GPU exact k-nearest neighbor approximation filter refine lower bound GPU implementation" (no GPU
  VA-file found).
- "GPU exact nearest neighbor search progressive precision bit-plane early termination provably top-k" (found
  ANSMET only, NDP).
- "exact maximum inner product search GPU int8 tensor core candidate pruning bound recommendation embeddings";
  "GPU exact MIPS reduced precision integer upper bound pruning FEXIPRO GPU implementation" (no GPU FEXIPRO).
- "deterministic error bound scalar quantization dot product retrieval embeddings re-ranking candidates
  guaranteed exact top-k"; "lossless re-ranking guarantee scalar quantization error bound top-k vector search";
  "'safe' rank dense retrieval quantized embeddings exact top-k guarantee score bound"; "'exact' 'rescoring'
  quantized vectors GPU 'provably' OR 'guaranteed' top-k 'full precision' window 2026".
- "GPU RaBitQ error bound re-ranking decide which candidates rerank GPU implementation" (GPU RaBitQ work avoids
  rerank instead of sizing it).
- "half precision float16 brute-force kNN GPU recall loss ranking errors compared float32 exact search study"
  (only empirical recall deltas).
- "two-stage retrieval binary or int8 first pass float32 rescoring exact recall analysis oversampling factor".

OpenAlex searches (titles scanned, nothing relevant beyond the records above):
"certified rescoring window quantized embeddings exact top-k"; "error-bounded quantization exact nearest
neighbor GPU rescoring"; "int8 scan full precision rerank exact top-k GPU embeddings"; "mixed precision exact k
nearest neighbors tensor cores refinement"; "lossy compression error bound similarity search exact results GPU";
"two-stage exact search quantized filter refine GPU inner product"; "SZ compression embeddings similarity
search"; "compressed domain inner product error-bounded lossy compression".

## Suggested wording consequences for the paper

- The two-stage structure is not new: cite BANG, FusionANNS, FaTRQ and the cuVS refine practice (GREY). Our
  distinction is that the window is **certified by a deterministic bound** rather than set by an oversampling
  factor. "To our knowledge, published GPU two-stage systems size the rescoring set empirically (oversampling
  factor, refine ratio or convergence threshold) and do not claim exactness" is supported by everything found
  here. Keep ANSMET and VA-file as the bound-based precedents off the GPU.
- For contribution 2, FaTRQ's "99% probability" refinement depth is the nearest published analogue of W_99;
  cite and distinguish it (a learned estimator, PQ codes, ANN recall 85-95%, no deterministic window).
- FaSTED is the mixed-precision GPU precedent; it argues refinement is unnecessary because loss is small. That
  is a useful foil for our certified-window argument.
- Update the Shi et al. citation to PVLDB 19(11):3454-3467 (2026), DOI 10.14778/3836663.3836701.
- Pass "To GPU or Not to GPU" to the contribution-1/H2 reviewer: it is the strongest prior empirical evidence
  for H2's direction and must be cited, with our Q = 1, calibrated-model and NUMA-bound baseline differences
  stated.
