# H8: an index on the queries of the offline study

Written 2026-10-27 by `analysis/study_ann.py` for Task 008. Every value is computed from the per-query files named below. The rules are those of `docs/spec/midterm_predictions.md`, H8, committed before any index was built on the corpus.

**Scope.** A laptop. 999,000 corpus rows, 1,000 held-out queries, K = 10. The index is FAISS 1.15.1, `IndexHNSWFlat`, inner product, M = 16, efConstruction = 64: the parameter values pgvector documents as its defaults, in FAISS's implementation. It is not pgvector's index. A returned row is a hit if its exact score is within the tie tolerance of the tenth exact score.

## Verdicts

| | Registered test | Observed | Verdict | Source |
|---|---|---|---|---|
| H8 (a) | At efSearch = 40, at least 10% of the queries miss a neighbour. Refuted if the upper end of the 95% Wilson interval is below 10% | build A: 411 of 1000 (41.1%, 95% interval 38.1% to 44.2%), mean recall 0.9031; build B: 415 of 1000 (41.5%, 95% interval 38.5% to 44.6%), mean recall 0.8974 | **Invalid** | `ann_rows1000000_hnsw_a.csv`, `ann_rows1000000_hnsw_b.csv` |
| H8 (b) | At every efSearch on the grid at least one query misses. Refuted if some effort has no miss | build A: fewest queries with a miss 105, at efSearch 640; build B: fewest queries with a miss 103, at efSearch 640 | **Holds** | the same files |

## HNSW, build A

| efSearch | Recall at 10 | By row identity | Queries with a miss | Worst query | Vectors read: median | 99% of queries | Largest | Median as share of corpus |
|---|---|---|---|---|---|---|---|---|
| 10 | 0.7209 | 0.7195 | 706 of 1000 | 0.0 | 382 | 716 | 872 | 0.038% |
| 20 | 0.8381 | 0.8369 | 553 of 1000 | 0.0 | 554 | 976 | 1,258 | 0.055% |
| 40 (default) | 0.9031 | 0.9018 | 411 of 1000 | 0.0 | 858 | 1,432 | 1,729 | 0.086% |
| 80 | 0.9428 | 0.9420 | 300 of 1000 | 0.0 | 1,408 | 2,087 | 2,356 | 0.141% |
| 160 | 0.9625 | 0.9620 | 227 of 1000 | 0.0 | 2,422 | 3,446 | 3,880 | 0.242% |
| 320 | 0.9771 | 0.9769 | 157 of 1000 | 0.5 | 4,291 | 6,248 | 6,754 | 0.430% |
| 640 | 0.9865 | 0.9863 | 105 of 1000 | 0.7 | 7,704 | 11,513 | 12,245 | 0.771% |

Smallest effort whose mean recall reaches 0.999: not reached on the grid. Largest shortfall at rank 10 among queries that miss, at any effort: 0.4658 in cosine.

## HNSW, build B

| efSearch | Recall at 10 | By row identity | Queries with a miss | Worst query | Vectors read: median | 99% of queries | Largest | Median as share of corpus |
|---|---|---|---|---|---|---|---|---|
| 10 | 0.7249 | 0.7234 | 710 of 1000 | 0.0 | 391 | 720 | 849 | 0.039% |
| 20 | 0.8340 | 0.8328 | 555 of 1000 | 0.0 | 562 | 975 | 1,430 | 0.056% |
| 40 (default) | 0.8974 | 0.8963 | 415 of 1000 | 0.0 | 860 | 1,375 | 1,662 | 0.086% |
| 80 | 0.9415 | 0.9406 | 308 of 1000 | 0.0 | 1,421 | 2,169 | 2,604 | 0.142% |
| 160 | 0.9653 | 0.9645 | 221 of 1000 | 0.0 | 2,420 | 3,511 | 4,389 | 0.242% |
| 320 | 0.9792 | 0.9786 | 156 of 1000 | 0.6 | 4,264 | 6,291 | 6,928 | 0.427% |
| 640 | 0.9868 | 0.9863 | 103 of 1000 | 0.6 | 7,705 | 11,523 | 12,463 | 0.771% |

Smallest effort whose mean recall reaches 0.999: not reached on the grid. Largest shortfall at rank 10 among queries that miss, at any effort: 0.5504 in cosine.

## IVF-Flat, 1,000 lists (reported, no threshold)

| nprobe | Recall at 10 | By row identity | Queries with a miss | Worst query | Vectors read: median | 99% of queries | Largest | Median as share of corpus |
|---|---|---|---|---|---|---|---|---|
| 1 (default) | 0.5557 | 0.5547 | 829 of 1000 | 0.0 | 2,120 | 4,782 | 5,057 | 0.212% |
| 2 | 0.6779 | 0.6768 | 748 of 1000 | 0.0 | 3,230 | 6,381 | 6,615 | 0.323% |
| 4 | 0.7695 | 0.7683 | 664 of 1000 | 0.0 | 5,328 | 9,166 | 10,071 | 0.533% |
| 8 | 0.8385 | 0.8378 | 593 of 1000 | 0.1 | 9,578 | 14,019 | 15,536 | 0.959% |
| 16 | 0.8913 | 0.8904 | 479 of 1000 | 0.1 | 17,827 | 24,432 | 25,988 | 1.784% |
| 32 | 0.9324 | 0.9314 | 344 of 1000 | 0.2 | 34,366 | 42,634 | 46,081 | 3.440% |
| 64 | 0.9609 | 0.9603 | 238 of 1000 | 0.3 | 67,196 | 77,583 | 79,930 | 6.726% |
| 128 | 0.9815 | 0.9810 | 132 of 1000 | 0.6 | 132,380 | 146,532 | 151,157 | 13.251% |

The vectors read include the comparisons with the list centroids.

## The certified scan on the same queries

From `window_rows1000000_chosen_summary.csv` and `window_rows1000000_chosen.csv`: rescoring the certified window returned the exact top 10 for a share of 1.000 of the queries, and the bound guarantees it. It reads all 999,000 codes at a quarter of the bytes of a full-precision vector, then a median of 38 and at most 101 full-precision vectors.

## What this does not cover

- pgvector, or any other product. Equal parameter values in another library do not give that product's recall.
- Time. The index was not timed, and the bytes model of the paper is for sequential reads, which a graph search does not make.
- Relevance. A missed neighbour is a difference from the exact ranking and nothing more is claimed about it.
- Other queries. The queries are held-out corpus rows, usually the easy case for an index.
- Novelty. That an approximate index misses neighbours is its definition, and a plain full-precision scan is exact as well.
