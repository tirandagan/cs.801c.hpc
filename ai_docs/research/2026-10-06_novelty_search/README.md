# Prior-art and novelty search (2026-10-06)

**Question (the author's).** Which published papers, in IEEE venues and on arXiv, are closest to the midterm
paper (`report/midterm/`), and what in it is new enough to make it eligible for an IEEE venue?

**What this is.** The prior-art search that `../../docs/literature/related_work.md` §1 rule 4 says was never run:
that pass checked citations and did not look for further prior art. This record does. It is a bounded search,
not a systematic review. Where it disagrees with the 2026-10-04 debate record, this record is later and wins.

**Method.** Six search agents worked from one brief (`00_search_brief.md`): filter-and-refine bounds (01), GPU
cost models and offload (02), error-bounded compression of embeddings (03), low-precision GPU search systems (04),
forward-citation chase of eleven cited works through OpenAlex and Semantic Scholar (05), and IEEE venues and
exemplars (06). Each record was resolved at source in the session, with read depth as in `related_work.md`:
[F] full text, [A] abstract, [M] metadata. The records marked **re-checked** below were opened again by the
lead, since they decide a claim.

**Limits.** IEEE Xplore full text was not read (the browser extension was not connected; Xplore abstracts are
public and were used). Semantic Scholar answered 429 to most keyword searches, DBLP showed a bot wall, and
OpenAlex's daily quota ran out partway, so 2026 IEEE proceedings are covered more thinly than arXiv. The
citation chase completed its OpenAlex citer lists before the quota ran out. §7 lists the IEEE papers whose full
text could still change a verdict.

## 1. Verdict

No paper found makes the paper's measurements redundant. But almost every *idea* in it is published, and four
statements in the current draft or in `CLAUDE.md` are now wrong or too broad (§4). What is left is a
characterization paper. Its distinct core is a measurement package: certified, empirical and (if added) optimal
rescoring windows against code width on million-scale 1,536-d text embeddings; SZ3 and SZx at a lossy bound on
those embeddings, with the mechanism measured; and a bytes model calibrated inside the binary, tested on an H100
in FP32 and int8 at one query. That fits an IEEE workshop on data reduction now (§6). A main-track IEEE
conference would want one explanatory result on top: a model that predicts the window, or a cost model that
picks the code width (§5).

## 2. Contribution by contribution

| # | Claim in the draft | Nearest prior art | Status after this search |
|---|---|---|---|
| Method | Error-bounded 8-bit scan, certified window, exact FP32 rescore | VA-file rule (Weber 1998) and VA+-file (CIKM 2000); Seidl & Kriegel (SIGMOD 1998); **EAHR** (arXiv 2608.07152, int8 with a deterministic bound on text embeddings, CPU); SING (ICDE 2021, GPU lower bounds and CPU refine) | Not novel; credit it. The window is exactly the VA-file phase-1 filter with one shared bound |
| Method | Codes scored in place with a prescaled query | SZOps (SC24-W) and HoSZp: arithmetic on SZ codes. **PackKV** (IPDPS 2026): SZ-style bins packed so that dequantization fuses into a GPU mat-vec. ZFP fixed rate (TVCG 2014); BLAZ (BDCAT 2022) | Not novel; credit it. Our addition is a deterministic ε‖q‖₁ bound used to certify a top-K |
| C1 | Per-link bytes model, calibrated in-binary, H100, FP32 and int8, Q = 1 | TPU-KNN (NeurIPS 2022: compressed-domain scoring is bandwidth-bound); RAGO (ISCA 2025: CPU retrieval model); MaxBench (PVLDB 2025: latency plus bytes over bandwidth, fitted, relational); MARLIN (PPoPP 2025: batch-1 quantized GEMV near the byte ratio, 4-bit on A10) | **Distinct as a test**, not as a model. No paper tests such a model against exact embedding scoring on an H100 in two formats at one query |
| H2 | GPU over PCIe does not beat a 16-thread SIMD CPU at Q = 1 | **Mageirakos et al.** (arXiv 2605.15957): exact search on H100 NVL over PCIe 5.0 "a tie with cpu on most queries"; Zheng et al. (ICDE 2026): GPU gain "drops to roughly 1.1–2.2×" against a SIMD CPU; Wilkinson (SC24-W) | Consistent with and extending; the narrowest controlled version. Must cite Mageirakos |
| C2 | Certified vs empirical window against code width, 10^6 real 1,536-d embeddings | **VA+-file** measured filtered vs visited against 3 to 6 bits on real 60-d and 64-d image features; EAHR counts exact float32 evaluations under its bound (384-d, CPU, inside hybrid fusion); FaTRQ (DATE 2026): "99% … 70 of 100 … within 25" with a calibrated estimator; LAM (arXiv 2609.32256): a bound alone certifies no top-10 | **Distinct as a measurement** on this data at this scale; the metric is VA+-file's. Strongest remaining contribution |
| C3 | Prediction, entropy coding, SZ3 and SZx at a lossy ε, with the mechanism | **Mackenzie & Moffat** (SIGIR-AP 2023): 256 uniform bins on dense retrieval vectors, arithmetic-coded, 6.17 bits instead of 8.00, the same 1.30×; **Feng et al.** (SC24, already in the dossier): prediction fails on embeddings because of "minimal" spatial correlation (DLRM, 32/64-d); LAM: cuSZp on 768-d text embeddings, 3.90× against 3.96× for per-vector int8; EmbdC (CCGrid 2026): SZ-group compression of video-LLM embeddings | **Partly published.** New: SZ3 and SZx at a lossy bound on text embeddings (found nowhere), the lag-1 autocorrelation and half-bit penalty, SZ3 best with its predictor off, SZx using 0.35 of the allowed error |
| C4 | Four-GPU shard scan on one node | FAISS multi-GPU sharding (Johnson et al. 2021); BANG on PCIe traffic when sharding | Nothing close as a measurement, but nothing new as a technique. Keep as engineering, not as a claim |
| Protocol | Hypotheses and thresholds committed before the data | Registered reports in empirical software engineering (ESEM, MSR, ICSME), CHI 2018, NeurIPS 2020–21 workshops; advice only in HPC (arXiv 2402.07530) | No precedent found in the HPC and architecture venues checked. Worth stating, as "committed at commit X" |

## 3. The closest papers

Ranked by how much they constrain a claim. "Score" is the agents' 1 to 5 closeness (5 would remove a claim).

| Paper | Venue | What it did | Constrains | Score | Depth |
|---|---|---|---|---|---|
| Ferhatosmanoglu, Tuncel, Agrawal, El Abbadi, "Vector Approximation Based Indexing for Non-Uniform High Dimensional Data Sets" (VA+-file), doi:10.1145/354756.354820 | CIKM 2000 | Filter fraction (our W_cert) and vectors visited, against 3–6 bits per dimension, 10-NN, real 60-d and 64-d image features. At 6 bits, 19 of 100K visited | C2's metric | 4 | [F] tech report |
| C. Zhang, "Exact Adaptive Hybrid Retrieval Without Fixed Top-L Cutoffs" (EAHR), arXiv 2608.07152 | preprint, Aug 2026 | Per-vector int8 scale ‖v‖∞/127; bound \|q⊤v−q̂⊤v̂\| ≤ ‖e_q‖₂‖v‖₂ + ‖q̂‖₂‖e_v‖₂; raw vector read "only when the remaining intervals do not determine the next rank". 384-d bge-small, up to 8.8M passages, Apple M4 Pro | Method on text embeddings; the old "to our knowledge" scope | 4 | [F], **re-checked** |
| J. Mackenzie, A. Moffat, "Lossy Compression Options for Dense Index Retention", doi:10.1145/3624918.3625316 | SIGIR-AP 2023 | Uniform-width (FR) binning with bound \|x−x̂\| ≤ (max−min)/2^(B+1); Table 3: 256 FR bins arithmetic-coded at 6.17 bits per value | C3's entropy number | 4 (sub-claim) | [F], **re-checked** (Table 3) |
| V. Mageirakos, J. André, M. Kabić, B. Wu, Y. Chronis, G. Alonso, "To GPU or Not to GPU: Vector Search in Relational Engines", arXiv 2605.15957 | preprint, May 2026 (ETH) | SQL+VS queries on extended TPC-H, 1,024/1,152-d. Exact search on H100 NVL over PCIe 5.0, pageable memory by default: "a tie with cpu on most queries". The "cpu" bar ran on the GH200's Grace CPU | H2 | 4 | [F], **re-checked** |
| Feng et al., SC24 (in the dossier as VERIFIED [A]), arXiv 2407.04272 | SC24 | "the spatial correlation is minimal, both within individual vectors and among neighboring ones … the use of prediction can even result in False Prediction" (DLRM tables, 32/64-d) | C3's mechanism, qualitatively | 4 (sub-claim) | [F], **re-checked** |
| B. Sun, …, S. Di, …, F. Yan, "LAM: Efficient Lossy Agent Memory Framework With A Retrieval-Score Error Bound", arXiv 2609.32256 | preprint, 26 Sep 2026 (Argonne SZ group) | Agent-memory deduplication with a score-substitution bound; a second layer compresses retained 768-d bge-base embeddings with cuSZp. Table 20: cuSZp 3.90× at recall@10 0.6543; per-vector int8 3.96× at 0.6556. App. K.1: at the default threshold "no tested k is guaranteed invariant" | C3 (SZ family on text embeddings exists), C2 (a bound without rescoring certifies little) | 3–4 | [F], **re-checked** |
| B. Jiang, …, S. Di, S. Jin, "PackKV", doi:10.1109/IPDPS65963.2026.00057 (arXiv 2512.24449) | IEEE IPDPS 2026 | SZ-style bins, bit-packed, no prediction or entropy coding, so decompression fuses into GPU mat-vec; +75.7% (K) and +171.7% (V) over cuBLAS | "Fixed rate so the codes are scored in place" | 3 | [F] arXiv; abstract **re-checked** |
| Agarwal et al., "SZOps", doi:10.1109/SCW63240.2024.00042; HoSZp, arXiv 2408.11971 | SC24-W (IEEE) | Means, variance, scalar and element-wise products, covariance computed on SZ codes | Compressed-domain scoring | 3 | [A] / [F] |
| Zheng, Zeng, Liu, Chi, Yang, Tong, "Distance Comparison Operations Are Not Silver Bullets in Vector Similarity Search", doi:10.1109/ICDE65706.2026.00156 | IEEE ICDE 2026 | Benchmark of 8 pruning methods, 10 datasets including 1,536-d OpenAI text, CPU with and without SIMD, RTX 3090; pruning "can be slower than a full-dimensional scan" | H2 framing; the exemplar an IEEE reviewer reaches for | 3 | [F] arXiv; abstract **re-checked** |
| Seidl, Kriegel, "Optimal Multi-Step k-Nearest Neighbor Search", doi:10.1145/276304.276319 | SIGMOD 1998 | The smallest candidate set any correct multi-step method must refine | C2: report this set beside ours | 3 | [F] |
| Peng, Fatourou, Palpanas, "SING", doi:10.1109/ICDE51399.2021.00171 | IEEE ICDE 2021 | GPU computes lower bounds over compressed data-series summaries; CPU refines exactly; PCIe (10 GB/s) too slow for raw data | Method on GPU; C1 reasoning | 3 | [F] |
| Zhang, Ponzina, Rosing, "FaTRQ", doi:10.23919/DATE69613.2026.11539352 | DATE 2026 | Refinement after a GPU index; "true top-10 with 99% probability requires scanning up to 70 … out of 100 candidates. With FaTRQ … within 25" | C2's W_99, approximately | 3 | [F] arXiv |
| Jiang et al. (RAGO), doi:10.1145/3695053.3731093; Chern et al. (TPU-KNN), arXiv 2206.14286; Kabić et al. (MaxBench), doi:10.14778/3749646.3749698 | ISCA 2025; NeurIPS 2022; PVLDB 2025 | Bytes-bound retrieval models; a latency-plus-bandwidth transfer model on H100 PCIe and GH200 | C1, as a model | 3 | [F] |

Also cite-worthy at score 2: BANG (IEEE TBDATA 2025, empirical window of 152, per-phase table), FusionANNS (FAST
2025), Okajima & Yoshida (arXiv 2606.11780: "perfect top-k retrieval requires Bd = Ω(k ln N)"), Calver (arXiv
2605.20868: int8 on GPU, FP16 in host RAM, a bound that triggers exact recompute, for attention), Kim et al.
(arXiv 2502.01070: FP8 and BF16 small-matmul throughput "nearly identical" on H100), Ye, Di, …, X. Yu (arXiv
2511.05770: predictors ineffective on gradients; the instructor is last author). Details in files 01 to 06.

## 4. What must change in the paper and the project rules

1. **The "to our knowledge" scope is no longer true as written.** `CLAUDE.md` scopes it to "deterministic
   quantization-error bounds on text embeddings", and EAHR is exactly that. The introduction's sentence ("nobody
   has reported how wide a window a deterministic quantization-error bound requires on text embeddings of this
   size") survives only through "of this size". Narrow it to what is still unreported: the certified window
   against code width (16, 8, 4, 1 bits) on 1,536-d text embeddings at 10^4 to 10^6 rows, beside the window the
   data needed, under an SZ code with an exception list, scanned on a GPU.
2. **Name the window for what it is**: the VA-file filter rule with one bound shared by all candidates. Cite
   VA+-file for the certified-versus-visited measurement and present ours as that measurement on modern
   embeddings.
3. **Contribution 3 becomes partly confirmatory.** "Entropy coding adds 1.30×, as Mackenzie and Moffat found
   for 256 uniform bins on dense retrieval vectors." The mechanism "quantifies on text embeddings what Feng et
   al. observed for recommender embedding tables." Claim the SZ3 and SZx numbers and the measured
   autocorrelation, not the observation. Lead's inference, not checked: both corpora give 6.17 bits probably
   because an 8-bit uniform code over near-Gaussian values clipped near ±7.3σ has that entropy (σ ≈ 17.4 bins,
   log2(17.4·√(2πe)) ≈ 6.17), so the number belongs to the marginal distribution, not to either corpus. IsoBN
   (AAAI 2021) reports correlated BERT dimensions, so write "index-order autocorrelation is near zero", not
   "the dimensions are independent".
4. **H2 is narrower than it reads.** State it for a PCIe-attached H100 and a 16-thread NUMA-bound CPU at one
   query. Cite Mageirakos et al. as the batched precedent (H100 over PCIe against a Grace CPU, pageable memory)
   and Wilkinson's caveat that GEMV can favour the GPU "especially on SoC-based systems".
5. **"Scored in place" needs citations**: SZOps or HoSZp, PackKV, and ZFP's fixed-rate mode. The new part is the
   bound used to certify a top-K, not the arithmetic on codes.
6. **Reference budget.** The course rule allows one column of references. The five that matter most for the
   midterm: EAHR, VA+-file, Mackenzie & Moffat, Mageirakos et al., PackKV or SZOps. An IEEE submission (§6) has
   room for the rest of §3.

None of these edits has been made. They belong to Task 006 and to `related_work.md` / `verified_refs.bib`
(BibTeX for the new records is not written yet).

## 5. What would make it stand out

Ranked by payoff against cost. The first is cheap; the third is the one a reviewer would remember.

1. **Add the optimal window (hours, offline data only).** Report the Seidl–Kriegel set {coarse ≥ s_(K) − δ}
   beside W_cert and W_99 (derivation: `01_filter_refine.md` §3; optimal ⊆ Korn 1996 set ⊆ certified window).
   That splits the window's cost into the price of a one-pass design (certified against optimal) and the price
   of a loose bound (optimal against what the data needed).
2. **Explain the window, not just measure it.** The measured window does not grow from 10^4 to 10^6 rows. A
   model of the top tail of the score distribution (how many candidates fall within 2δ of the K-th score)
   would predict that and its dependence on code width. It also has to be squared with Okajima and Yoshida's
   Ω(k ln N) bits for perfect top-k without rescoring. Read Herman (arXiv 2609.00364, already VERIFIED [A],
   closed forms for recall from embedding statistics) first; it is the nearest work to this idea.
3. **Turn C1 and C2 into one design rule.** The time of certified exact search with a b-bit code is the scan
   bytes N·d·b over device memory plus the gather of W(b) rows over PCIe plus the rescore. With W(b) measured,
   the model picks the code width for a given H100 and corpus. Weber 1998 analysed bits per dimension for a
   disk-resident VA-file, so cite it as the ancestor. The GPU, HBM and PCIe version on modern embeddings was not
   found.
4. **Let the GPU data decide the headline.** Kim et al. found FP8 and BF16 matmul throughput "nearly identical"
   on H100 for small shapes, so an int8 scan that stops short of 4× faster is plausible. Either outcome is
   reportable because the model was committed first.
5. **For the final:** compressed shards across nodes with GPU-aware MPI links to gZCCL and ZCCL. The capacity
   argument (four times as many vectors resident per device) is the multi-node story Das et al. do not tell.
6. **Artifacts.** ICDE's Experiment, Analysis and Benchmark track requires all artifacts; the repository, the
   predictions file and the immutable CSVs already go most of the way.

## 6. Venues

Checked against each venue's own call (details and sources: `06_ieee_venues.md`).

| Venue | Deadline | Fit |
|---|---|---|
| **IWBDR-6, 6th International Workshop on Big Data Reduction, at IEEE BigData 2026** | 30 Oct 2026 (re-checked); notification 13 Nov; camera-ready 20 Nov | Best now. Topics include "accuracy-guarantee" reduction and "mathematical methods with error bounds". 6-page short or 10-page full, references included, IEEE two-column, single-blind, at least three reviews. Chairs: Jiannan Tian, Daoce Wang. C2 and C3 are finished offline, so a paper can be built on them; GPU numbers only if C0 to C2 run in time |
| CCGrid 2027, Track 5 (Performance Modeling, Analysis, and Optimization) | 1 Dec 2026 | Good once the GPU jobs have run. Double-blind, 10 pages including references |
| ICDE 2027, Experiment/Analysis/Benchmark | 11 Nov 2026 | The exact category, at an A* bar; needs §5 items 2 or 3 and all artifacts |
| IEEE HPEC 2027 | not posted (2026 closed 14 Jul) | Natural home for the GPU half and the final's multi-node work |
| IEEE CAL; IEEE Access | rolling | H2 alone as a 4-page letter; Access takes negative results (fee) |
| IPDPS 2027; DCC 2027 | 8 Oct; 9 Oct 2026 | Too close |

IEEE's policy on AI-generated content (IEEE Author Center, quoted in `06_ieee_venues.md`) requires disclosure in
the acknowledgments, naming the AI system, and identifying "specific sections of the article that use
AI-generated content" with "a brief explanation regarding the level at which the AI system was used". The
draft's Acknowledgment must list sections, not just disclose.

## 7. IEEE full text needed

The author has IEEE access. These are the papers whose full text could still change a verdict, in priority
order (Xplore document numbers).

| Xplore | Paper | What to check | Would change |
|---|---|---|---|
| 11619056, 11510456 | EmbdC, CCGrid 2026 and DCC 2026 | Does prediction or entropy coding help on its embeddings? SZ3, SZx or cuSZp baselines? | C3 |
| 10820650 | SZOps, SC24-W | Inner products against an uncompressed vector? GPU path? Any bound on them? | Method framing |
| 11575427 | PackKV, IPDPS 2026 | Prescaled query on integer codes? A bytes or roofline model? The ratio given up by dropping prediction and Huffman (our ~1.3×)? | C3, C1 |
| 11539352 | FaTRQ, DATE 2026 | Is "provably outside the top-k" a deterministic bound in the published version? | C2 |
| 5438994 | Ramaswamy & Rose, TKDE 2011 | VA-file candidates against bits per dimension on real data? | C2 |
| 6650995, 6846436 | Boyer et al., IPDPSW 2013; van Werkhoven et al., CCGrid 2014 | PCIe models with parameters microbenchmarked on the target machine? A GPU that never wins once transfers count? | C1, H2 |
| 11241995 | Athena, IISWC 2025 | A flat index timed on CPU against GPU at one query? | H2 |
| 10820637 | Compression-enabled roofline, SC24-W | Link terms or a launch constant? Calibrated or fitted? | C1 |
| 11629307 | Wu, Di et al., ICDE 2026 | Is any of its homomorphic operations a dot product or top-k against a query? | Method framing |

## 8. Corrections made while checking the agents

- **LAM.** Agent 02 read only the abstract and called it a deduplication paper; agent 03 read the body. Both are
  partly right: the abstract is about deduplication, and the body also compresses embeddings with cuSZp (Table
  20). Agent 03's K.1 figures (15.62% at k = 1) did not match what the lead found (3.71% at a threshold of
  0.995; none at the default). Cite LAM only for Table 20 and the K.1 statement quoted in §3.
- **Mageirakos et al.** One reading of the hardware table suggests the CPU baseline was the 16-core EPYC host of
  the H100 machine. The figure caption says "cpu and pgvector execute on the GH200 CPU" and that only the pcie
  bar ran on the H100 system. The caption governs.
- **Zheng et al.** The "1.1–2.2×" figure is agent 06's reading of the arXiv full text; the lead checked only the
  abstract.

## 9. Files

`novelty_report.md` and `novelty_report.pdf`: the shareable summary of this record, written in the paper's
voice (the gap, what is unique, why an IEEE venue might accept the paper, what to do before submission).
`00_search_brief.md` (the brief every agent followed), then one report per agent, each with its records table,
quotes, unverified leads and negative searches: `01_filter_refine.md`, `02_gpu_cost_models.md`,
`03_compression.md`, `04_lowprec_systems.md`, `05_citation_chase.md`, `06_ieee_venues.md`. The negative searches
in each file are the evidence behind any "to our knowledge" sentence; cite the absence only as narrowly as they
were run.
