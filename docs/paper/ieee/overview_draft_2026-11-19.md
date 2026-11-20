# Overview draft for the camera-ready paper (title, abstract, Section I)

**Status: approved by the author on 2026-11-19 and entered in the paper the same day (Task 013,
Phase 4).** This file is the record of the approved text and its claims ledger. The paper's sources
(`certified_rescore_windows_8bit_gpu_camera_ready-2026-11-19.tex`, `sections/01_introduction.tex`)
are the current text. They depart from this file in five places, each listed with its reason in
Task 013, Phase 4: "is increasingly used" for "has become a common way"; the example entry called
held out, with the 1,000 held-out queries named; "synthetic rows" after "three million"; `fp32`
defined at its first use; and contribution 1's model figure given "at K = 10". The three sources
marked `[NEW: ...]` in the text below (`barnett2024seven`, `zhang2018highrecall`,
`leto2024optimal`) were read at source on 2026-11-19 and are VERIFIED in
`docs/literature/related_work.md` §15. The other five candidates listed at the end were not opened
again and remain uncitable.

Drafted 2026-11-19 and revised three times the same day on the author's notes. Length, by one word
counter: abstract 249 words (submitted: 189; IEEE's limit: 250). Section I about 1,400 words including
the contribution list, against 1,241 for the submitted Section I by the same counter. The last
revision added about 200 words to Section I (the paragraph on FAISS, and Section I-C rewritten); the
revision map's word budget still shows the paper's body text shrinking overall.

Citations are bib keys from `docs/paper/ieee/refs.bib`. A key written
`[NEW: ...]` is a candidate source found in this pass. It is not yet in
`docs/literature/related_work.md` and may not be cited until it is added there as VERIFIED.

<!-- BEGIN TITLE -->
## Title

Certified Rescore Windows From Error-Bounded 8-Bit Quantization for Exact Embedding Search on a GPU
<!-- END TITLE -->

<!-- BEGIN ABSTRACT -->
## Abstract

*Revised twice on 2026-11-19 after the author's notes: "top ten" becomes the top K for each K tested; the opening is plainer; the two passes are named with the cost of the second. 249 words. It does not say that exact search is new, that answers improve, or that the one-byte form is what makes the query fast.*

Retrieval-augmented generation (RAG) answers a question by first retrieving the stored passages closest to it in meaning and handing them to a language model. Such systems usually search an approximate index, most often a graph, which can omit some of the closest passages with no sign in the result. An exact search omits none, and we show that over one million passages it runs on one graphics processing unit (GPU) in about a millisecond. It makes two passes. The first scans every vector in a one-byte form with a bounded error, as in error-bounded lossy compression. The second rescores at full precision only the rows the error bound cannot rule out, which provably contain the K closest passages, the top K, for every query. On one million real 1,536-dimensional text embeddings, the bound was never violated, and for each K we tested from 1 to 100 the second pass returned the exact top K for all 1,000 queries from a median of 2.0 to 3.3 rows per requested passage. On an H100 GPU holding 1.53 GB of codes in place of 6.14 GB of 32-bit vectors, a top-ten query took a median of 1.12 ms, of which the second pass took 0.016 ms, and was exact for all 1,000 queries. A 32-bit scan on the same GPU took 1.77 ms. A FAISS graph index at pgvector's default settings missed at least one of the ten closest passages for 10.5% of those queries at sixteen times its default search effort.
<!-- END ABSTRACT -->

<!-- BEGIN SECTION I -->
## I. Introduction

*Motivation revised 2026-11-19 on the author's four choices: FAISS explained in three sentences with
its link to the paper that introduced RAG (Section I-B, second paragraph); Section I-C rewritten to
say what an exact retrieval step changes and what its potential impact is, naming three uses
(assistants over an organization's documents, tasks that must find every record, building training
data), one GPU's capacity as arithmetic, and one sentence on the limit. The ledger rows for the new
sentences are I25 to I32.*

### A. Retrieval for Language Models

A text embedding is a list of numbers, 1,536 of them in our data, that a language model computes for a passage of text so that passages with similar meaning receive similar lists. The similarity of two embeddings is their inner product, which for vectors of unit length is the cosine of the angle between them. To find the passages most relevant to a query, a system embeds the query the same way and returns the K stored vectors with the largest inner product, the top K.

This is the retrieval step of retrieval-augmented generation (RAG) [lewis2020rag]. A RAG system retrieves the top K passages from a store of documents, and a language model then writes its answer from them. The store can hold text the model was never trained on, such as an organization's manuals or records, and RAG has become a common way to build assistants and search tools over such collections [NEW: barnett2024seven]. Our store holds one million short encyclopedia entries. For the entry on the Church of St. George in Staro Nagoričane, the nearest stored entries are the municipality of Staro Nagoričane and churches in Kumanovo and Sofia.

### B. What an Index Leaves Out

Scoring all stored vectors for each query gives the exact top K but reads the whole store. Systems that hold embeddings therefore usually search an index, a structure built in advance so that a query visits a small part of the store. A common one is the Hierarchical Navigable Small World graph (HNSW) [malkov2020hnsw], which links each vector to a few vectors near it and searches by hopping along the links toward the query. The quality of an index is reported as recall, the share of the true top K that it returns, and a recall below one means that true neighbors were left out. How many depends on the data, the order of insertion, filters applied after the search and later updates [elliott2024hnsw], [patel2024acorn], [indyk2023worstcase], [xiao2024unreachable]. The result carries no sign of an omission, because the index returns K rows either way.

FAISS is an open-source library for similarity search over vectors, developed mainly by Meta's AI research group. It provides exact search and the common index types, on processors and on GPUs [johnson2021billion], [douze2026faiss]. The paper that introduced RAG retrieved its passages from a FAISS graph index built over 21 million Wikipedia passages [lewis2020rag]. We use FAISS for every index measurement in this paper, at the default settings of the PostgreSQL extension pgvector.

On our corpus we built an HNSW index with FAISS at those default values (M = 16, efConstruction = 64). With its search effort, the setting for how many vectors a search may visit, raised to sixteen times the default, 105 of 1,000 queries still lost at least one of their ten true nearest neighbors, at a mean recall of 0.987. Rescoring the index's own candidates changed none of its answers at the default effort, because the rows it missed were rows its search had never visited.

### C. What an Exact Retrieval Step Changes

In a RAG system the retrieval step decides what the language model reads, and our contribution concerns that step alone. We measure what it costs to make the step exact, so that every query receives the K stored passages closest to it, with a proof and with no index. Three properties of retrieval change. It is complete: no query loses a passage that an index would have skipped. It needs no tuning: our error bound changes what a query costs and never what it returns, so there is no search effort to set for a corpus and to check again when the data change. It is repeatable: the result does not depend on the order in which the passages were added, which alone can move the recall of an HNSW index by up to 12 percentage points [elliott2024hnsw].

The potential impact follows from the cost. On our data an exact query over one million passages took about a millisecond on one GPU, in a quarter of the GPU memory that the 32-bit vectors need. An 80 GB GPU has room for the one-byte codes of about 55 million passages, four times what it holds in 32-bit form. We timed queries on up to three million. At that cost an assistant that answers from an organization's own documents [NEW: barnett2024seven] could retrieve exactly by default. Exactness matters most where the task is to find all or nearly all matching records, as in legal discovery and systematic reviews [NEW: zhang2018highrecall], and where the retrieved passages become data themselves, as when question and answer pairs for training are generated from a store of verified facts. We measured retrieval and not answers. One study that lowered index recall inside a RAG pipeline found only small changes in answer accuracy [NEW: leto2024optimal], so we claim a guaranteed retrieval step and leave its effect on answers to future work.

### D. Approach and What Is New

An exact scan on a GPU is an established library operation [johnson2021billion]. On one H100 GPU, a scan of our one million 32-bit vectors returned the exact top ten in a median of 1.77 ms, with 6.14 GB of vectors held on the GPU. One production system scans an 8-bit copy instead and re-ranks eight times K candidates at higher precision, a first stage its authors call "an empirically high-recall candidate generator" [das2026gpuretrieval].

We ask what an exact query costs when the 8-bit copy carries a deterministic error bound and the bound decides which rows are rescored. We store each element as its distance from the mean of its dimension, in steps of 2ε, rounded to a signed byte. This is uniform scalar quantization, the quantization stage of the SZ compressor [tao2017sz] with its prediction replaced by a fixed mean. A score computed from the codes, the coarse score, lies within a known bound δ of the exact score for all rows. For the query above, the tenth best coarse score is 0.5079 and δ is 0.0217. A row whose coarse score is more than 2δ below the tenth, under 0.4644, cannot be among the ten best, since one δ covers the uncertain cutoff and the other the row's own score. Thirty-one of the 999,000 rows score at or above that line, and rescoring those 31 at full precision returns the same ten rows as a full-precision scan (Fig. 1). They form the certified window.

We claim no new algorithm. The window follows the filter rule of the VA-file with one bound shared by all rows [weber1998vafile], and re-ranking decided by an error bound in place of a tuned parameter is published with a probabilistic bound [gao2024rabitq]. Our contribution is a set of measurements. To our knowledge, for 1,536-dimensional text embeddings neither the width of the window that a deterministic bound certifies, beside the window the data needed, nor the cost of the resulting exact query on a GPU has been reported.

### E. Contributions

1. The certified window. On one million real text embeddings the bound was never violated in 9.99 × 10^8 pairs of query and row. The window it certifies held a median of 2.0 to 3.3 rows per requested answer for K from 1 to 100, and rescoring it returned the exact top K for all queries at three corpus sizes. A per-query model of the scores near the cutoff was within a factor of two of the window for 97.5% of the queries (Section V-A).
2. What the code buys on one GPU. With the codes on an H100 GPU and the 32-bit vectors in the computer's main memory, the GPU holds 1.53 GB in place of 6.14 GB. The query returned the exact top ten for 1,000 of 1,000 real queries in a median of 1.12 ms, timed at K = 10, and the 32-bit scan on the same GPU took 1.77 ms. A quarter of the bytes did not give a quarter of the scan time: on a second H100 model the 8-bit kernel was 2.35 times faster than the 32-bit one (Section V-C).
3. Why eight bits. A 16-bit code certifies the top ten alone at half the saving, and at four bits the bound excludes no row. We also measure what prediction, entropy coding, SZ3 and SZx would add at the same bound (Section V-B).
4. What an index returns on the same queries. We count the queries for which the HNSW index returns an incomplete top ten at each search effort, and we show why rescoring its candidates cannot repair them (Section V-D).
<!-- END SECTION I -->

---

## Claims ledger

Status: **S** supported; **W** supported only with the wording as written; **N** not supportable.
Depth of a source: [F] full text read for the part quoted, [A] abstract only.

### Novelty claims

| # | Claim in the draft | Support | Status |
|---|---|---|---|
| N1 | "We claim no new algorithm." | CLAUDE.md "Say what the sources say"; dossier §2, §8 | S |
| N2 | The window rule is the VA-file filter rule with one shared bound | `weber1998vafile` [F]; novelty README §4 item 2 | S |
| N3 | (Not in Section I after trimming.) Integer codes with provable bounds for exact inner-product top-k on a CPU | `li2017fexipro` [F] | S. Belongs in Section II-C, where the submitted paper already has it |
| N4 | Re-ranking decided by an error bound in place of a tuned parameter is published, with a probabilistic bound | `gao2024rabitq` [F]: "we decide the data vectors to be reranked based on the error bound without tuning hyper-parameters" and "the idea of re-ranking based on a bound is not new" | S |
| N5 | "To our knowledge, for 1,536-dimensional text embeddings neither the width of the window that a deterministic bound certifies, beside the window the data needed, nor the cost of the resulting exact query on a GPU has been reported." | Novelty README §4 item 1 gives this scope. The dimension is what keeps it true: a deterministic int8 bound on 384-d text embeddings exists on a CPU (EAHR, not VERIFIED, so not cited), and the AI review of 18 Nov reports certified exact GPU search on corpora of 100 to 768 dimensions in the two preprints the author chose not to discuss | **W**. Do not drop "1,536-dimensional". Without it the sentence is false to the authors' own knowledge |
| N6 | The abstract's "The bound, in place of an over-fetch factor tuned on sample queries, decides ... which rows are rescored" | Describes the design. It is true of this pipeline and contrasts with `das2026gpuretrieval` [F] (r = 8) | **W**. It must read as a description. The phrasing "What we add is the use of the bound ...", proposed earlier in the revision map (note on Section I-C), claims the idea as new and is contradicted by N4. Use the Section I-D wording above instead |
| N7 | Window measured for K from 1 to 100, three corpus sizes, four code widths | `results/offline/window_rule_rows*.csv`, `window_rows*_chosen.csv`; keys `h4.wcert.*`, `red.b*.wcert` | S for the measurements. The "2.0 to 3.3" range is computed from the CSV in this conversation and is not yet a `\result` key |
| N8 | Model within a factor of two for 97.5% of queries | `rule.h10b.share`, `rule.h10b.factor` (pre-registered, K = 10, one million rows) | S. The stronger "within 3% across seven error bounds" is exploratory and was left out of Section I on purpose |
| N9 | (Not in Section I after trimming.) Predictions committed before the data | Section IV; `docs/spec/midterm_predictions.md` and the commit history | S. Said once, in Section IV |

### Importance claims

| # | Claim in the draft | Support | Status |
|---|---|---|---|
| I1 | RAG retrieves the top K passages and a language model writes the answer from them | `lewis2020rag` [A] | S |
| I2 | RAG is a common way to build assistants and search tools over an organization's documents | [NEW: barnett2024seven] [F abstract, §5]: "Software engineers are increasingly adding semantic search capabilities to applications using a strategy known as Retrieval Augmented Generation (RAG)". Second support, not cited in the text: [NEW: cuconasu2024noise] [A]: "RAG has become increasingly important for Generative AI solutions, especially in enterprise settings" | W. A candidate source. If it is not verified, the sentence can end at "manuals or records" and rest on `lewis2020rag` |
| I3 | Vector databases and libraries usually search an index; pgvector and FAISS named | pgvector README v0.8.7 [F] (dossier §8): "You can add an index to use approximate nearest neighbor search, which trades some recall for speed"; `johnson2021billion` [F] | S. "Usually" is the weakest word here. [NEW: pan2023vdbms] says "most VDBMSs support the approximate nearest neighbors (ANN) query" and could carry it |
| I4 | HNSW links each vector to a few near ones and searches by hopping; recall is the share of the true top K found | `malkov2020hnsw` [F, introduction only] for the recall definition. The one-clause description of the graph is common knowledge and is not attributed a number | S |
| I5 | How many neighbors are left out depends on the data, insertion order, post-search filters and updates | `elliott2024hnsw` [A] (order shifts recall by up to 12 points; recall linked to intrinsic dimensionality), `patel2024acorn` [F §7.3.2, Fig. 8], `indyk2023worstcase` [A], `xiao2024unreachable` [F §III-B] | S, as a statement of dependence. No rate is generalized |
| I6 | "The result carries no sign of an omission, because the index returns K rows either way." | Reasoning from how a top-K index answers; consistent with pgvector README: "you will see different results for queries after adding an approximate index" | W. It is reasoning, not a measurement of any production system, and the sentence gives the reason itself |
| I7 | 105 of 1,000 queries missed at sixteen times the default effort, mean recall 0.987 | `ann.hnsw.max.missq`, `ann.hnsw.max.ef`, `ann.hnsw.max.recall`; one FAISS build, M = 16, efConstruction = 64 | S, with the build named as written. The 41.1% at the default effort is left out because its prediction was invalid by its recall floor |
| I8 | Rescoring the index's candidates at the default effort changed none of its answers | `ann.wcheck.same` = 1,000 of `ann.wcheck.queries` at `ann.wcheck.ef` = 40, one build | S, scoped as written |
| I9 | "A language model can use only the passages that retrieval hands it." | Reasoning from the RAG design in `lewis2020rag` | S as reasoning |
| I10 | Answer accuracy rises with each relevant passage that reaches the model | [NEW: leto2024optimal] [F §4, Fig. 3, conclusion]: "More gold documents correlates with higher correctness", "Including just one gold document significantly improves accuracy". Also [NEW: karpukhin2020dpr] [F introduction]: "a higher retrieval precision indeed translates to a higher end-to-end QA accuracy" | W. Candidate sources. The claim is about relevant passages, not about exact nearest neighbors |
| I11 | (Cut from Section I-C for length; available.) A passage that holds the answer but is not returned is a reported failure point of RAG systems | [NEW: barnett2024seven] [F §5], FP2: "The answer to the question is in the document but did not rank highly enough to be returned to the user." | W. Their failure is a ranking cutoff, not an index miss. The draft sentence says only what they say |
| I12 | "We did not measure answers, and we do not claim that an exact top K produces better ones." | Section V limitations; Reviewer 2 and Reviewer 3 | S |
| I13 | Lowering index recall changed answer accuracy only slightly on those benchmarks | [NEW: leto2024optimal] [F §4.1, Table 3]: "Manipulating ANN search recall only results in minor decrements in QA performance"; "Setting the search recall@10 to 0.7 only results in a 2-3% drop in gold document recall" | S once verified. This is the published evidence against a broad claim about RAG answers, and the draft states it |
| I14 | Queries are corpus entries, usually the easy case for an index | Section IV; submitted Section V-A | S |
| I15 | "An exact top K removes the index as a source of error. No setting can change the answer." | The proof of Section III-B; `h4.certok` = 1.000; ε changes the cost and never the answer | S |
| I16 | Exact results are required for the ground truth against which indexes are evaluated | `annbenchmarks2025repo` [F]: the benchmark writes exact ground truth; our own oracle | S |
| I17 | Tasks that must find all or nearly all matching records: legal discovery, systematic reviews | [NEW: zhang2018highrecall] [F abstract, introduction]: "legal e-discovery and systematic review for evidence-based medicine—where finding all, or substantially all, relevant documents is crucial" | W. Candidate source. Their "relevant" is human-judged relevance. Nearest-neighbor exactness is necessary for such a pipeline to be complete at the retrieval step, and it is not sufficient |
| I18 | GPU exact scan is an established library operation | `johnson2021billion` [F] | S |
| I19 | 32-bit scan 1.77 ms; 6.14 GB per million; 8-bit query 1.12 ms, 1.53 GB, exact for 1,000 of 1,000 | `real.topk.ms`, `real.pcie.ms`, `real.pcie.exactq`; bytes are arithmetic on 999,000 × 6,144 and × 1,536 | S. No ratio is formed, since the run order was fixed |
| I20 | One production system scans an 8-bit copy and re-ranks eight times K; "an empirically high-recall candidate generator" | `das2026gpuretrieval` [F] (dossier §6 and P5). Their 8-bit format is floating point | S. The quoted phrase is theirs. Their full sentence is about a mismatch between two scorers, so the draft quotes only the phrase |
| I21 | The example: 0.5079, 0.0217, 0.4644, 31 of 999,000 rows | `docs/paper/ieee/figures/workflow_sample.tex` (query 71) | S |
| I22 | 16 bits certify the top ten alone; at 4 bits the bound excludes no row | `red.b16.wcert` = 10, `red.b4.wcert` = none | S |
| I23 | 8-bit scan kernel 2.35 times faster than the 32-bit one on a second H100 model | `h1.ratio.n1e6` (H100 SXM, synthetic data) | S. The prediction of a ratio near 4 was refuted, and the draft says a quarter of the bytes did not give a quarter of the time |
| I24 | Abstract: "missed a true neighbor for 10.5% of the same queries" | 105 of 1,000, as I7 | S |

### Motivation as revised on 2026-11-19 (Sections I-B and I-C)

Rows I9 to I12, I14 and I16 above describe sentences that left Section I-C in this revision. I13, I15
and I17 still apply to the text as it stands.

| # | Claim in the draft | Support | Status |
|---|---|---|---|
| I25 | FAISS is an open-source library for similarity search over vectors, developed mainly by Meta's AI research group | FAISS `README.md`, branch `main`, fetched 2026-11-19 [F for the sentences quoted]: "Faiss is a library for efficient similarity search and clustering of dense vectors."; "It is developed primarily at Meta's Fundamental AI Research group."; "Faiss is MIT-licensed". `douze2026faiss` [A]: "The Faiss library is dedicated to vector similarity search, a core functionality of vector databases." | S. The README has no BibTeX entry, so the sentence cites `douze2026faiss` and `johnson2021billion`; `related_work.md` §14 holds the record |
| I26 | It provides exact search and the common index types, on processors and on GPUs | README: "Some index types are simple baselines, such as exact search."; "Other methods, like HNSW and NSG add an indexing structure on top of the raw vectors to make searching more efficient."; "Some of the most useful algorithms are implemented on the GPU." `johnson2021billion` [F] | S. No sentence says how widely FAISS is used; no source read supports a share |
| I27 | The paper that introduced RAG retrieved its passages from a FAISS graph index built over 21 million Wikipedia passages | `lewis2020rag`, Section 3, page 4 of the arXiv PDF, read 2026-11-19 (raised to [F] for that paragraph): "Each Wikipedia article is split into disjoint 100-word chunks, to make a total of 21M documents. We use the document encoder to compute an embedding for each document, and build a single MIPS index using FAISS [23] with a Hierarchical Navigable Small World approximation for fast retrieval [37]." | S. The paper does not compare its index with exact search, so nothing may be said about what the approximation cost it |
| I28 | Complete: no query loses a passage that an index would have skipped | The proof of Section III-B; `h4.certok` = 1.000; exact for 1,000 of 1,000 real queries on the GPU | S. "Closest" means by inner product of the stored embeddings, ties within τ aside |
| I29 | No tuning: the error bound changes what a query costs and never what it returns | As I15: ε sets the window's width, and the window always contains the top K | S |
| I30 | Repeatable: the result does not depend on insertion order, which alone can move HNSW recall by up to 12 percentage points | The exact top K is a function of the store and the query. `elliott2024hnsw` [A] for the 12 points | S for the reasoning; the number is theirs, on their data |
| I31 | An 80 GB GPU has room for the codes of about 55 million passages, four times its 32-bit capacity; queries were timed on up to three million | `cap.int8` = 55.4 million, `cap.fp32` = 13.8 million (arithmetic on 80 GB). `sel.pcie.n3e6.ms` = 2.87 ms on synthetic rows, job C4 | **W**. Capacity is arithmetic, not a measurement. The sentence on what was timed must stay beside it. The three million rows are synthetic; the real corpus is one million |
| I32 | Potential uses: an assistant over an organization's documents "could retrieve exactly by default"; find-all tasks; question and answer pairs for training generated from a store of verified facts | [NEW: barnett2024seven] for the first use, [NEW: zhang2018highrecall] for the second (as I17). The third has no source: it is the use the submitted paper named, and Reviewers 2 and 3 noted that it was neither built nor measured | **W**. Each is worded as potential. No effect on any such system was measured, and the paragraph's last two sentences say so. If Barnett et al. is not verified, the first clause stands without a citation |

## Statements about breadth that the evidence does not support yet

| Statement the author may want | Why it is not supportable now | What would unlock it |
|---|---|---|
| "This has a significant impact on almost every aspect of AI-based document search and retrieval." | What is shown is applicability: any store of embeddings searched by top K could run this query if its codes fit on a GPU. No effect on any downstream system was measured. The one study found that varies index recall inside a RAG pipeline reports "little to no adverse impact on RAG task performance" [NEW: leto2024optimal] | An answer-level study on queries where the index's misses are not near-ties: questions as queries, answers that need several passages together (the H9 proposal in `docs/research/2026-10-15_index_recall_motivation/README.md` §7) |
| "Exact retrieval gives better or more reliable RAG answers" or "reduces hallucination." | Not measured here. Reviewer 3 raised exactly this. `quinn2025accelerating` [A] supports only that exact retrieval can send "a smaller but more accurate list of documents" | The same study as above, with a generator and an evaluation protocol |
| "Indexes miss neighbors for N% of queries" as a general fact. | One FAISS build at M = 16 and efConstruction = 64, one corpus, queries drawn from the corpus | A stronger build, queries from outside the corpus, a filtered workload |
| "The neighbors an index drops are the important ones." | The 10^5 pilot found the opposite on this corpus: the median score shortfall of a missed row was 0.0046, a near-tie | A per-miss analysis at 10^6 and the planted-needle test of H9 |
| "Faster than an index." | The index ran on one CPU core and the query on one GPU. The author has decided to form no such claim | An index on the same GPU, or HNSW on all cores, in one job |
| "Storing vectors in 8 bits with rescoring is standard in vector databases." | Only one production system is VERIFIED (`das2026gpuretrieval`). FAISS's scalar quantizer and int8 columns in databases are not in the dossier at a depth that supports the sentence | Read the FAISS library paper (`douze2026faiss`, now [A]) or the libraries' documentation at source and add them |
| "The bound replacing a tuned over-fetch factor is our idea." | Published: `gao2024rabitq` says so of its own method and calls the idea "not new" | Nothing. Keep it as a description of the design |
| "It scales to enterprise corpora" or to billions of vectors. | Measured to 3 × 10^6 rows on one GPU. `cap.int8` (55.4 million codes on 80 GB) is arithmetic | A run at a size where the 32-bit vectors no longer fit, or a sharded exact query |
| "Index misses are silent in production." | No production system was observed. The draft states the mechanism only | A citation that documents unnoticed recall loss in a deployed system. [NEW: joshi2026recap] is the nearest found, and it is about relevance coverage, not index recall |

## New candidate sources

None is VERIFIED. Each needs an entry in `related_work.md` and `verified_refs.bib` before use. Venue
notes are taken from the arXiv record only.

1. **[NEW: leto2024optimal]** A. Leto, C. Aguerrebere, I. Bhati, T. Willke, M. Tepper, V. A. Vo, "Toward Optimal Search and Retrieval for RAG," arXiv:2411.07396, Nov 2024 (arXiv comment: accepted to the NeurIPS 2024 Workshop ATTRIB). https://arxiv.org/abs/2411.07396
   - Read: abstract, introduction, §3.1, §3.3, §4, §4.1 with Table 3, conclusion (arXiv HTML v1).
   - "Manipulating ANN search recall only results in minor decrements in QA performance. We found that gold document recall ... is a far bigger factor for QA performance than search recall."
   - "Setting the search recall@10 to 0.7 only results in a 2-3% drop in gold document recall with respect to using exhaustive search (Table 3)."
   - "More gold documents correlates with higher correctness." "Including just one gold document significantly improves accuracy."
   - Limits they state: "our data is limited to a single dense retriever"; graph search with the Intel SVS library; ASQA and NQ.
   - Use: both halves of Section I-C. It is evidence for the paper's motivation and against any claim that exact search improves RAG answers.
2. **[NEW: barnett2024seven]** S. Barnett, S. Kurniawan, S. Thudumu, Z. Brannelly, M. Abdelrazek, "Seven Failure Points When Engineering a Retrieval Augmented Generation System," arXiv:2401.05856, Jan 2024. https://arxiv.org/abs/2401.05856
   - Read: abstract and §5 (arXiv HTML v1).
   - "FP2 Missed the Top Ranked Documents. The answer to the question is in the document but did not rank highly enough to be returned to the user."
   - "we present an experience report on the failure points of RAG systems from three case studies from separate domains: research, education, and biomedical."
   - Also: "Software engineers are increasingly adding semantic search capabilities to applications using a strategy known as Retrieval Augmented Generation (RAG)."
   - Use: how RAG is used in practice (Section I-A). Its failure point FP2 is about a ranking cutoff, not an approximate index, and was cut from Section I-C for length.
3. **[NEW: zhang2018highrecall]** H. Zhang, G. V. Cormack, M. R. Grossman, M. D. Smucker, "Evaluating Sentence-Level Relevance Feedback for High-Recall Information Retrieval," arXiv:1803.08988, 2018. https://arxiv.org/abs/1803.08988
   - Read: abstract and introduction (ar5iv HTML).
   - "There are several application domains—including legal e-discovery and systematic review for evidence-based medicine—where finding all, or substantially all, relevant documents is crucial."
   - "Constructing an ideal test collection for IR evaluation entails a similar need: to identify substantially all of the relevant documents for each topic."
   - Use: where complete retrieval is the requirement. A primary source on the TREC Total Recall Track would be a stronger citation and was not opened.
4. **[NEW: karpukhin2020dpr]** V. Karpukhin et al., "Dense Passage Retrieval for Open-Domain Question Answering," arXiv:2004.04906 (arXiv comment: EMNLP 2020). https://arxiv.org/abs/2004.04906. Already VERIFIED [M] in the dossier §7.3, so record only.
   - Read: abstract and introduction (ar5iv HTML).
   - "we verify that, in the context of open-domain question answering, a higher retrieval precision indeed translates to a higher end-to-end QA accuracy."
   - Use: optional second support for I10. Not used in the draft text, to save a reference.
5. **[NEW: gao2023ragsurvey]** Y. Gao et al., "Retrieval-Augmented Generation for Large Language Models: A Survey," arXiv:2312.10997 (arXiv comment: ongoing work). https://arxiv.org/abs/2312.10997
   - Read: abstract and the section on Naive RAG (ar5iv HTML).
   - "The retrieval phase often struggles with precision and recall, leading to the selection of misaligned or irrelevant chunks, and the missing of crucial information."
   - Use: optional. A survey's statement, not a measurement. Not used in the draft text.
6. **[NEW: pan2023vdbms]** J. J. Pan, J. Wang, G. Li, "Survey of Vector Database Management Systems," arXiv:2310.14021, 2023. https://arxiv.org/abs/2310.14021
   - Read: abstract, introduction and parts of §2 and §3 (ar5iv HTML).
   - "There are now over 20 commercial vector database management systems (VDBMSs), all produced within the past five years."
   - "If an ANN index is created over the items table, then this query will return approximate results if the index is used for execution." (their pgvector example)
   - Use: optional support for "vector databases usually search an index". Not used in the draft text.
7. **[NEW: cuconasu2024noise]** F. Cuconasu et al., "The Power of Noise: Redefining Retrieval for RAG Systems," arXiv:2401.14887, 2024. https://arxiv.org/abs/2401.14887
   - Read: abstract only.
   - "RAG has become increasingly important for Generative AI solutions, especially in enterprise settings or in any domain in which knowledge is constantly refreshed and cannot be memorized in the LLM."
   - Use: second support for how RAG is used in practice (I2); not cited in the draft text. Note that [NEW: leto2024optimal] disputes this paper's main result on noise, so cite it for the quoted sentence only.
8. **[NEW: joshi2026recap]** A. Joshi, H. Bhathena, M. Nelson, S. Sharma, "Re:CAP - Auditing Retrieval Coverage in Production RAG Pipelines," arXiv:2609.24122, Sep 2026. https://arxiv.org/abs/2609.24122
   - Read: abstract only.
   - "retrieval quality is generally understudied and often deprioritised in favour of generation-oriented metrics"; "human annotators judge that 78.9% of those structurally distinct documents add new information to the baseline answer".
   - Use: not used. It concerns documents a retriever's ranking never surfaces, not rows an index drops. Listed because it is the nearest source found on unnoticed retrieval gaps in production.

Already VERIFIED and relevant to the same argument, but with no entry in `refs.bib`: Dimitropoulos and
Mamoulis, "ANN Search: Recall What Matters," arXiv:2606.04522, VERIFIED [A] (dossier §8): "what really
matters in ANN search is the quality of the retrieved results and not their overlap with the true kNN
set." It could replace [NEW: leto2024optimal] as the citation for the counter-position in Section I-C if the
author prefers a source that is already verified.

The draft text cites three new references: `leto2024optimal` (once, the closing sentence of Section
I-C), `zhang2018highrecall` (Section I-C) and `barnett2024seven` (Sections I-A and I-C). The first
two carry the argument. The third can be dropped: its sentence in Section I-A ends at "manuals or
records", and its clause in Section I-C stands without a citation.

Two sources already in the dossier were re-opened on 2026-11-19 for the paragraph on FAISS and are
recorded in `related_work.md` §14: the FAISS README (new, read in full for the sentences quoted) and
`lewis2020rag` (raised from abstract depth to full text for the opening paragraph of its Section 3).

## Where a newcomer may still stumble

1. **The query is a passage, not a question.** Section I-A says a RAG system answers a question and then shows an encyclopedia entry used as the query. One clause in Section IV, or here, should say that the queries are entries held out of the corpus.
2. **Two bounds, not one.** The example gives δ = 0.0217 and a line at 0.4644, which is 0.5079 minus twice δ. The sentence explains why, but a reader who subtracts once will get 0.4862. Fig. 1 should show the 2δ band with both numbers printed.
3. **Three words for one property.** "Exact", "certified" and "recall of one" all appear. "Exact" should be defined once as "the same top K as a scan of the 32-bit vectors", and "certified" kept for the window.
4. **Where the 32-bit vectors are.** Contribution 2 says they are in the computer's main memory. A compression reader may not know that a GPU has its own memory or that fetching 31 rows from the host is cheap. Section III-C should say both in one sentence.
5. **"Search effort".** The introduction explains it in a clause. The name `efSearch` appears only later, and the two should be tied together where `efSearch` is first used.
