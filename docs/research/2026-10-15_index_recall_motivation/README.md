# Does an approximate index drop records that an exact scan would keep? (2026-10-15)

**Question from the author.** Massive vector search is a natural fit for a GPU. Beyond speed, the
author suspects that HNSW indexing drops records that have the similarity score a query wants, so
they never reach the cosine calculation; that a full scan (or a low-resolution scan with a
full-resolution rescore of the finalists) would recover them; and that a "needle in a haystack"
experiment in the style of Kamradt (2023) and LangChain (2024) could test this. Should this become
a focus of the paper?

**Short answer.** The first half of the hypothesis is already measured in this repository and
holds, at pgvector's default settings, on this corpus. The second half (that the dropped records
matter for a downstream answer) is a different experiment that the spec defers to the final, and the
published evidence on it cuts both ways. The needle-in-a-haystack benchmarks the author linked do
not involve a retriever at all; the right instrument on the retrieval side is a *hard-query* or
*out-of-distribution-query* study, which the literature of 2022 to 2026 has already framed. The
recommendation is in section 6.

This is a research record. Where it disagrees with spec v3 or the predictions file, they win. Only
sources marked VERIFIED in `../../literature/related_work.md` may be cited in the paper; everything
in section 3 below that is not already there was read at the abstract only and is listed so that it
can be verified later, not cited now.

---

## 1. What the repository already knows

Task 008 (`../../tasks/008_add_index_recall_comparator.md`) and hypothesis H8
(`../../spec/midterm_predictions.md`, committed in `0fff431` before any index was built) measure
exactly the first half of the author's hypothesis. The 10^5 pilot has run
(`../../../results/offline/ann_rows0100000_summary.csv`, FAISS 1.15.1, 99,000 rows, 1,000
held-out queries, K = 10, tie rule τ = 9.26e-5). The 10^6 run (Task 008 phase 3) has not.

| Index, effort | Recall@10 | Queries with at least one miss | Vectors read (median) | Score shortfall at rank 10 (median of missed) |
|---|---|---|---|---|
| HNSW, efSearch 10 | 0.748 | 757 / 1,000 | 342 | 0.011 |
| HNSW, efSearch 40 (pgvector default) | 0.929 | **371 / 1,000** | 825 | 0.0046 |
| HNSW, efSearch 160 | 0.985 | 122 / 1,000 | 2,425 | 0.0029 |
| HNSW, efSearch 640 | 0.997 | **30 / 1,000** | 7,520 | 0.0030 |
| IVF-Flat 1,000 lists, nprobe 1 (pgvector default) | 0.505 | 892 / 1,000 | 1,113 | 0.033 |
| IVF-Flat, nprobe 128 | 0.973 | 196 / 1,000 | 13,633 | 0.0037 |
| Exhaustive (the gate) | 1.000 | 0 | 99,000 | 0 |

Build B (the corpus inserted in a random order) gives the same picture within a few queries.

Read against the author's hypothesis:

1. **Yes, the index drops records with the wanted score.** At the default effort more than a third
   of the queries lose at least one member of the exact top 10, and no effort on the registered grid
   is miss-free. H8 (a) and (b) both look set to hold at 10^6, subject to the pre-registered rules.
2. **The dropped records are near-ties.** The median shortfall at the default effort is 0.0046 in
   cosine, the largest 0.05. The index does not drop a strong match; it drops the tenth-best in
   favour of the eleventh. That matters for section 4.
3. **These are the easy queries.** The held-out queries are corpus rows, so they sit inside the
   index's own distribution. The predictions file forbids generalising the share in either
   direction. The literature in section 3 says the share is larger for queries from outside.
4. **The reduced scan with a rescore returns the exact top 10 for every query**
   (`h4.certok = 1.000`, window median 31 at all three corpus sizes). The author's "low resolution
   first, full resolution of the finalists" is the `two_stage` arm of spec v2 §22, and it is not
   approximate: the window carries a bound, so recall is 1 by construction.

What the dossier already ruled on (`../../literature/related_work.md` §8, 2026-10-05): exactness is
**not** a contribution. Recall below 1 is the definition of approximate search (Malkov and Yashunin
2020), pgvector's own README says its index "trades some recall for speed", and an exact top K from
a bounded quantized scan is Weber et al. 1998 and Li et al. 2017. H8 is context for H4, nothing
more. That ruling stands; this record adds motivation and a possible final-project experiment, not
a new claim.

## 2. The needle-in-a-haystack benchmarks are the wrong instrument as they stand

Both linked experiments were read at source on 2026-10-15.

- **Kamradt, `gkamradt/needle-in-a-haystack` (GitHub).** A fact is inserted at a chosen depth in a
  long context, and the model is asked for it through its API. There is no embedding, no index, no
  retriever: the whole haystack is in the prompt. It measures the model's attention over its
  context window.
- **LangChain, "Multi Needle in a Haystack" (blog, 2024).** The same, with 1, 3 or 10 needles and a
  reasoning step. Findings: retrieval degrades with more needles and longer context; GPT-4 favours
  needles near the end of the document; reasoning lags retrieval. Again no vector search.
- The Google Slides link could not be read (interface only).

So NIAH, as published, tests the *generator*, and the author's hypothesis is about the *retriever*.
The two can be joined, and one group has done so: U-NIAH (Gao et al., arXiv:2503.00353, 2025; also
ACM) plants needles, runs RAG over the haystack and separates LLM-only from RAG settings. Its RAG
failures are retrieval noise, distractors and chunk order, not index recall; the abstract does not
name the index. The metaphor the author wants is better served by the terms the retrieval
literature uses: a **hard query**, an **out-of-distribution query**, or a **filtered query**. If
"needle" is kept at all, it should be as one sentence of analogy, because readers will otherwise
assume the LLM context test.

## 3. What the literature says about when a graph index misses

All abstract-level reads on 2026-10-15 unless marked otherwise. None is yet VERIFIED in the
dossier; each needs a source check before it is cited.

**It misses in the worst case, provably.**
- Indyk and Xu, "Worst-case Performance of Popular Approximate Nearest Neighbor Search
  Implementations: Guarantees and Limitations," NeurIPS 2023 (arXiv:2310.19126). For HNSW, NSG
  and the fast-preprocessing DiskANN there are instance families on which the query time needed
  for reasonable accuracy is *linear in n*; for DiskANN the search can take 0.1 n steps before it
  meets any of the 5 nearest neighbours. The slow-preprocessing DiskANN has a guarantee under
  bounded intrinsic dimension. In other words the adversarial case for a graph index costs as much
  as the scan the author proposes, and returns less.

**It misses on queries from outside the indexed distribution.**
- Jaiswal, Krishnaswamy, Garg, Simhadri, Agrawal, "OOD-DiskANN," arXiv:2211.12850 (2022). When
  the index holds one modality (image embeddings) and the query comes from another (text), the
  latency at a fixed recall is "worse by an order of magnitude or more"; adding a 1% sample of OOD
  queries at build time recovers up to 40%.
- Chen et al., "RoarGraph," PVLDB 2024 (arXiv:2408.08933). The two mechanisms: OOD queries sit
  away from the base data, and the k nearest neighbours of an OOD query are far from one another,
  which breaks the clustering assumption a graph index is built on. Up to 3.56× at 90% recall over
  prior graphs.
- Hua et al., "Dynamically Detect and Fix Hardness for Efficient ANN Search," SIGMOD 2026
  (arXiv:2510.22316). Defines "escape hardness", a per-query measure of the graph around the
  query; reports "a significant drop in accuracy for certain queries, especially in OOD scenarios";
  fixes reachability and local graph defects during search.
- Herman, "Closed Forms and Synthetic Twins," arXiv:2609.00364 (2026). ANN recall is predictable
  from embedding statistics before an index is built; the score margin drives it across index
  families; one encoder recovers only 14% of its exact top 10 through a raw fixed-dimensional
  encoding index.

**It misses badly under a selective metadata filter.** This is the closest real-world "needle"
case: the records that pass the filter are a sparse island inside a graph whose connectivity
assumed every node reachable. The ACORN line of work (Patel et al., SIGMOD 2024, read second-hand
in a 2026 summary) reports connectivity instability below 5% selectivity and recall collapse below
1%; a vendor benchmark on one million points reports 0.1% recall at 1% selectivity for unfiltered
HNSW with post-filtering. A scan has no such regime: filtering a scan is a predicate per row.

**HNSW also loses points after updates.** Xiao et al., "Enhancing HNSW Index for Real-Time
Updates: Addressing Unreachable Points," arXiv:2407.07871 (2024): deletions and insertions can leave
vectors unreachable from the entry point. A scan reads every row by definition.

**Does a miss change the answer?** Two positions, both already partly in the dossier.
- For "yes, exactness pays": Quinn et al., "Accelerating Retrieval-Augmented Generation,"
  arXiv:2412.15246 (2024). Exact retrieval "can send a smaller but more accurate list of documents
  to the generative model while maintaining the same end-to-end accuracy", so with their hardware
  for exact search end-to-end RAG time fell 1.7 to 26.3×. The argument is that ANN forces a longer
  list to compensate for recall, and the generator pays for the length.
- For "no, overlap with the exact top k is the wrong target": Dimitropoulos and Mamoulis, "ANN
  Search: Recall What Matters," arXiv:2606.04522 (2026), VERIFIED [A] in the dossier. Near-ties
  are interchangeable; what matters is the quality of what is returned. The shortfall column in
  section 1 is evidence for this position on this corpus: the dropped record scores within 0.005 of
  the one that replaced it.

The two positions are reconciled by *which* query misses. On an in-distribution query a miss is a
near-tie and probably harmless. On an OOD, hard or filtered query the miss can be the one record
that answers the question, and that is the author's needle. No paper found measures that
difference on text embeddings with a per-query certificate beside it, which is the gap, but it is a
retrieval-quality experiment with relevance judgements, which spec v3 §20 defers to the final.

**GPU scan as the alternative.** Johnson, Douze and Jégou, "Billion-scale similarity search with
GPUs" (2017, VERIFIED in the dossier as `johnson2021billion`) already shows brute force on GPUs as a
practical tool, with k-selection at 55% of peak. NVIDIA cuVS ships a brute-force index beside
CAGRA. Exhaustive GPU scan is therefore an accepted baseline, not a novelty; what the author adds
is the per-link bytes model and the certified reduced scan, as the paper already says.

## 4. Technical analysis of the author's four questions

**Would a full-corpus cosine scan select better finalists than HNSW?** Yes on recall, by
definition and by the pilot data: 1.000 against 0.929 at the default effort. The gain is concentrated
in near-ties for in-distribution queries and, per section 3, in hard queries for everything else.

**Does a low-resolution first pass and full-resolution rescore keep that advantage?** Yes, if
the first pass carries a bound. The 8-bit SZ-style code of spec §22 with the certified window
returned the exact top 10 for all 1,000 queries at 10^4, 10^5 and 10^6 rows, with a median window
of 31 rows. A first pass *without* a bound (the author's "rounded" cosine, taken alone) is itself
approximate: the 8-bit ranking without rescoring recovers 0.995 of the true top 10, and 4-bit 0.909
(`red.b8.recall`, `red.b4.recall`). The guarantee comes from the window, not from the rounding.

**Would it earn records an HNSW index drops?** Yes, every one of them; the question is cost. At
10^6 rows an HNSW query at efSearch 40 reads about 800 full vectors (about 5 MB); the reduced scan
reads 1.5 GB of codes plus 31 full rows. That is three hundred times the bytes per query. On the
author's C0 calibration the resident 8-bit scan at 10^6 is predicted at 0.56 ms on one H100, which is
competitive with a CPU graph search only in the sense that both are under a millisecond; it does
not win on bytes, and spec v2 predicts (H2) it never wins when the data must cross PCIe. The case
for the scan is therefore: (a) recall must be 1 (legal discovery, compliance, deduplication, any
"needle" setting); (b) the corpus fits on the device, which the 8-bit code quadruples
(`cap.int8` against `cap.fp32`); (c) queries are OOD, hard or heavily filtered, where the graph
degrades and the scan does not; (d) throughput with query batches, which is deferred to the final.

**Would performance improve?** Not per query against a tuned index on in-distribution queries,
and the paper must not say so. Against an index at the effort needed for recall 0.999 or better the
gap narrows (7,500 vectors read at efSearch 640, and still 3% of queries miss), and on the
worst-case instances of Indyk and Xu the index *is* a scan.

**Would a needle-in-a-haystack test perform better with the scan?** The LLM-context NIAH would
not change at all, since the retriever is not in it. A retrieval-side needle test would show the
scan at recall 1 and the index below it, by construction; its only interesting output is *how far
below*, as a function of how the needle is planted (in-distribution, OOD, under a filter). That is
the experiment proposed in section 6.

## 5. Risks of making this the paper's focus

- **Scope and time.** Spec v3 §20 puts retrieval-quality evaluation and the complete RAG
  application out of the midterm; the report is due about 2026-10-17 and jobs C1 and C2 have not
  run. A new hypothesis after the predictions file is committed must be registered as a new H
  with a date, never folded into an existing one.
- **The dossier's ruling.** "The scan is exact and the index is not" is not a contribution and the
  reviewers who wrote the IEEE position paper (`../2026-10-04_midterm_debate/01_position_ieee.md`)
  would say so. Motivation, yes; claim, no.
- **Wording the predictions file already fixes.** The index is "an HNSW index built with FAISS at
  pgvector's default parameter values"; never "pgvector"; never timed; never a baseline the scan
  beats; the held-out queries are in-distribution and the share is not generalised.
- **The term "needle in a haystack"** will make an informed reader think of the LLM test. If used,
  one sentence, as analogy, with the citation to Kamradt.

## 6. Recommendation

1. **For the midterm, make it motivation, not focus.** Three sentences in the Introduction, each
   backed by something already in hand: a one-query scan is bound by bytes, not arithmetic, which
   is why a GPU is the natural home for it (the bytes model, H1); an index at widely used default
   settings returned a different top 10 from the exact one for a measured share of the queries on
   this corpus (H8, once the 10^6 run exists); and a scan is what one runs when the answer must be
   exact, when queries come from outside the indexed distribution, or when a filter is selective,
   with the OOD and filtered-search citations once they are verified. The talk's overview gets the
   same three beats.
2. **Run Task 008 phase 3 now.** It is a laptop job of minutes (the pilot built 99,000 rows in
   6 s), it is pre-registered, and it turns the "measured share" above into a number the paper can
   print through the `ann.` keys. Nothing else in the paper waits on it.
3. **Register the author's hypothesis for the final as H9, a hard-query study**, through
   `update_spec_workflow.md`, on the laptop, no timing: (a) queries from outside the corpus (already
   on the deferred list), for example questions embedded with the same model against the DBpedia
   entities; (b) a planted-needle set, a few hundred rows inserted far from any cluster and queried
   from their own neighbourhood; (c) a selective filter at 10%, 1% and 0.1% of the corpus. For each,
   the miss share of the FAISS HNSW index at the registered efforts against the certified scan's
   1.000, and the score shortfall, with a threshold committed before any run. That is the experiment
   the author's intuition points at, it costs no GPU time, and the literature of section 3 says the
   effect exists and has not been reported beside a certificate.
4. **Do not add a RAG answer-quality evaluation** to either paper unless the final's scope is
   revised for it. It needs relevance judgements, a generator and an evaluation protocol, and the
   course's final asks for MPI and OpenMP instead.

## 7. H9 proposal, agreed with the author on 2026-10-15

Decided after the author reviewed section 6: the two Introduction sentences on a single omission
deciding the answer went into the paper as written, and H9 is to be registered for the final at
**tier 2**, the planted multi-needle retrieval test, because it is the one that shows "noise"
drowning out a critical passage. Tier 1 is to run first as its cheap preliminary. This is a
proposal; the registered statement with thresholds goes into `midterm_predictions.md` (or the
final's predictions file) through `update_spec_workflow.md` before any run, and wins over this text.

**The point H9 makes.** Recall@10 is averaged over neighbours, but an answer depends on the set of
neighbours that survives together. If each true neighbour survives independently with probability
0.93 (the H8 pilot's recall at the default effort), all three of a three-passage answer survive
with probability 0.93³ ≈ 0.80 and all ten of a ten-passage answer with 0.93¹⁰ ≈ 0.48. Misses are
not independent, so those are illustrations, not predictions; the experiment measures the real
per-question rate. The second half of the point is *which* neighbour goes: the published
mechanisms (RoarGraph: a hard query's neighbours are far from each other; Elliott and Clark: sparse,
high-LID regions lose recall; Xiao et al.: low in-degree points become unreachable) all predict that
the passage that sits apart from the others is the one dropped. The author's example: for "how do I
replace the filter", the disassembly and removal paragraphs survive and the specification sentence
naming part number MGB500 is lost, so the answer is complete-sounding and wrong.

**The confound H9 must separate.** A passage can be absent from the result because the embedding
model never ranked it in the exact top k (identifiers are poorly represented), or because the exact
top k contained it and the index dropped it. Only the second is a retrieval omission and only the
second is what a scan recovers. The exact scan is therefore the ground truth, and any planted set
that is not in the exact top 10 is excluded and counted separately as an embedding failure.

**Four signatures of a dropped neighbour**, each computable per point on the laptop:

| Signature | Source | Measured by |
|---|---|---|
| Near-tie: score within a hair of rank k | H8 pilot (median shortfall 0.0046) | the shortfall column already recorded |
| Sparse or high-intrinsic-dimension region | Elliott and Clark 2024 | local intrinsic dimensionality, MLE estimator on the point's 20 exact neighbours |
| Far from the query's other neighbours | RoarGraph 2024; the MGB500 case | IVF centroid assignment: a different list from the other nine |
| Hard to reach in the graph | Xiao et al. 2024; Indyk and Xu 2023 | in-degree in the FAISS HNSW graph; reachability from the entry point |

**Tier 1, the preliminary (a day, right after the 10^6 H8 run).** For every missed neighbour in the
H8 run, compute the four signatures and compare their distribution against the surviving
neighbours. Output: how many times more likely a miss is to sit in a different IVF list from the
query's other neighbours, and how its in-degree and LID compare. Turns the intuition into a number
before anything is planted.

**Tier 2, the registered experiment.** Two hundred questions, each with three planted needle
chunks written the way LangChain's multi-needle test writes them ("X is one of the secret
ingredients needed to build the perfect pizza") but deliberately spread in form: one procedural
sentence, one specification or identifier sentence, one list item, so their embeddings land in
different regions. Embed with the corpus's model, insert into the 10^6 corpus, and check with the
exact scan that all three are in the exact top 10 (a set that is not is excluded, and the count of
excluded sets is reported as the embedding confound). Verify that the three fall in different IVF
lists, which is the "spread" being tested. Then, for the FAISS HNSW index at the registered
efSearch grid and the certified scan: per-needle recall, all-three-needles recall per question, and
which form of needle is dropped most. Prediction to register: at the default effort the
all-three rate is below the cube of the per-neighbour recall, and the specification-form needle is
dropped more often than the procedural one. The LLM is removed on purpose, so the retriever is the
only thing that can fail; this is the retrieval-side needle-in-a-haystack test, and it must be
named that way (with the Kamradt and LangChain tests cited as the generator-side originals) so
that no reader confuses it with the long-context benchmark.

**Tier 3, if time allows.** HotpotQA's distractor setting (two gold paragraphs per question) or
MuSiQue (up to four): gold-paragraph recall of the exact top k against the HNSW top k, LLM-free.
A tier that scores generated answers is outside the course's scope and is not planned.

**What H9 cannot claim.** Nothing about pgvector or any product; nothing about answer quality;
nothing about speed. The spec's scope rules and the H8 wording rules apply unchanged.

## Sources read in this pass

Primary, at source: Kamradt, `github.com/gkamradt/needle-in-a-haystack`; LangChain,
`langchain.com/blog/multi-needle-in-a-haystack`. Abstract only: arXiv:2503.00353 (U-NIAH),
2310.19126 (Indyk, Xu), 2211.12850 (OOD-DiskANN), 2408.08933 (RoarGraph), 2510.22316 (Hua et al.),
2609.00364 (Herman), 2412.15246 (Quinn et al.), 2407.07871 (Xiao et al.). Second-hand through
search summaries, not citable: the ACORN selectivity figures, the vendor filtered-search benchmark,
cuVS brute-force support. Already VERIFIED in the dossier: Malkov and Yashunin 2020, pgvector
README v0.8.7, Dimitropoulos and Mamoulis 2026, Johnson et al. 2017/2021, Weber et al. 1998,
Li et al. 2017.
