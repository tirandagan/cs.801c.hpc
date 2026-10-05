# Exact Embedding Search on GPUs: Benchmark Specification, version 3

**Status:** approved by the author on 2026-10-05 (change C13); not yet committed. Read together with v2, it is the source of truth for the midterm.
**Amends:** `cuda_vector_similarity_benchmark_spec_v2.md`, which stays beside this file unchanged. v1 (`cuda_vector_similarity_benchmark_spec_final.md`) also stays.
**Change log:** `../spec_changelog.md` (C13).
**Why it changed:** the author asked on 2026-10-05 whether returning the exact top K can be claimed as a contribution against approximate indexes. It cannot (section 8 of `../literature/related_work.md`). What remains is one context measurement, registered as H8 in `../../prep/midterm_predictions.md` and built by `../../tasks/008_add_index_recall_comparator.md`.

This file is a delta. Section numbers match v2. A section marked *retained* is unchanged and is
read from v2 (which reads §3 to §12 from v1). Only the sections printed in full below differ.

| v2 section | In v3 |
|---|---|
| 1 Purpose | two sentences added; the thesis is unchanged |
| 2 to 15 | retained |
| 16 Hypotheses | H1 to H7 retained; H8 added |
| 17 Measurements, 18 Validation, 19 | retained |
| 20 Scope | rewritten: one library-built index enters as an offline recall comparator |
| 21 Core question | retained |
| 22 to 24 | retained |
| 25 Offline study | one part added: the index recall comparator |
| 26 Names and build | retained |

Nothing in v3 touches the GPU benchmark, its build, its job scripts or the results CSV schema.

---

## 1. Project Purpose

*Retained from v2 §1*, with two additions.

After "It does not implement an index.": one index built by a library is measured offline as a
recall comparator (§25). It is not implemented, tuned or timed by this project.

After "No new algorithm is claimed.": returning the exact top K is not claimed as a contribution
either. A plain full-precision scan returns it, an approximate index gives it up by design, and
exact answers from a quantized scan with a bound are published (`../literature/related_work.md`,
sections 2 and 8).

---

## 2 to 15

*Retained from v2.*

---

## 16. Hypotheses

H1 to H7 are *retained from v2 §16*, with their switch rule.

| | Prediction | Measured by | Refuted if |
|---|---|---|---|
| H8 | An HNSW index at the parameter values pgvector documents as defaults (M = 16, efConstruction = 64, efSearch = 40), built with FAISS, returns a top 10 that differs from the exact one for at least 10% of the held-out queries; and no search effort on the registered grid returns the exact top 10 for every query | offline study (§25), two builds of the index | the upper end of the 95% interval of the share of queries with a miss is below 10% at the default effort; or some effort on the grid has no miss. Mean recall below 0.90 at the default effort is an instrument failure, not support |

The full statement of H8 (the tie rule, the gate, the grid, what is reported with no threshold and
the wording that goes with it) is in `../../prep/midterm_predictions.md`. It is committed there
before any index is built on any slice of the corpus.

H8 is context for H4. It measures what an approximate index returns on the queries for which the
certified window returns the exact top 10. It does not test the thesis of §1, and a refutation of
H8 changes no other hypothesis.

---

## 17 to 19

*Retained from v2.*

---

## 20. Scope

**In scope for the midterm:** everything in §14 to §18 and §22 to §25; one node; up to four GPUs;
one library-built index as an offline recall comparator (§25, H8).

**Deferred to the final:** multi-node execution with GPU-aware MPI; an OpenMP scaling study beyond
the two thread counts; query batches (Q > 1) and the tiled kernel; device-side selection; a library
ceiling such as cuBLAS beyond a link probe; retrieval-quality evaluation with relevance judgements;
N = 10^7 on a single device; an index comparator timed on a JARVIS CPU node under the measurement
invariants; queries drawn from outside the corpus.

**Out of scope:** implementing or tuning an index algorithm; a vector database; PostgreSQL or
pgvector as software under test; any comparison of products; the embedding model; a complete RAG
application.

---

## 21 to 24

*Retained from v2.*

---

## 25. Offline Study on Real Embeddings

*Retained from v2 §25*, with one part added.

**Index recall comparator (H8).** On the 10^6 corpus and the same held-out queries, after H3 to H5:

- **What is built.** An HNSW index and an IVF-Flat index, with one pinned release of FAISS named
  in the run's sidecar file. The HNSW parameter values are the ones pgvector documents as its
  defaults. The implementation is FAISS's, and every table, sentence and slide labels it that way:
  "an HNSW index built with FAISS at pgvector's default parameter values".
- **What it is scored against.** The same FP64 exact ranking as H4, with the tie rule registered
  in the predictions file.
- **Gate.** An exhaustive search over the vectors the index itself stores must return the oracle's
  top 10 for every query before any index number is read.
- **What is reported.** Recall at 10; the share of queries with at least one missed neighbour,
  with an interval; the number of full-precision vectors read per query, beside the reduced scan's
  N codes at a quarter of the bytes plus its rescoring window.
- **What is not reported.** No time. The bytes model of §23 is not applied to the index: the model
  is for sequential reads and a graph search reads scattered vectors.
- **What it is for.** It locates the certificate of §22: what the guarantee buys and what it reads.
  The comparator for exactness remains the plain `fp32` scan. An index is what is run in place of a
  scan, so it is not a baseline that the scan beats.
- **What it cannot support.** A statement about pgvector, Pinecone or any other product; relevance
  or answer quality; speed; other corpora, models or queries from outside the corpus.

The comparator applies to the regime *exact search over a shard* only. At re-rank depth the scan
runs after an index and cannot recover a neighbour that the index did not return.

---

## 26. Names and Build

*Retained from v2.*
