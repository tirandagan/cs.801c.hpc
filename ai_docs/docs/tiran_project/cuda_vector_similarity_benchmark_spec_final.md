# CUDA-Accelerated Vector Similarity Benchmark Specification

## 1. Project Purpose

This project evaluates how effectively CUDA can accelerate exact cosine-similarity scoring for a set of high-dimensional embedding vectors.

The broader application is semantic retrieval, such as Retrieval-Augmented Generation (RAG), where stored records and user queries are represented as numerical embedding vectors.

A production vector database may contain millions of vectors. Rather than compare a query exactly against every stored vector, an approximate first-pass index — such as **HNSW (Hierarchical Navigable Small World)** or **IVF-PQ** — is used to identify a much smaller set of likely matches.

At scale, that first pass typically runs on **compressed vectors**, because compressed vectors are cheaper to store and traverse. pgvector's binary-quantized HNSW index and Faiss/cuVS IVF-PQ are production examples. The compressed scores are good enough to *select* candidates but too coarse to *rank* them, so these systems finish with an **exact re-ranking stage**: recomputing full-precision similarity between the query and each candidate. pgvector documents this as a re-rank subquery over the original vectors; NVIDIA cuVS and Faiss call the same stage *refinement*.

This project begins **after** the approximate lookup.

We will not implement the index itself. Instead, we will assume the first pass has already returned a candidate set of **N vectors** that now needs exact similarity scoring, and we will sweep N from 100 to 100,000 to find where GPU execution becomes worthwhile.

The project therefore isolates this computational stage:

```text
Millions of Stored Vectors
          |
          v
Approximate First-Pass Search
 (quantized HNSW / IVF-PQ)
          |
          v
N Candidate Vectors
  (100 ... 100,000)
          |
          v
Exact Cosine-Similarity Scoring
          |
          v
N Similarity Scores
          |
          v
Ranked Results
```

The central questions are:

> **1. How much performance improvement comes from moving exact vector similarity scoring from serial CPU execution to GPU execution, and how much of that improvement specifically comes from CUDA parallelism?**

> **2. At what candidate count N does the fixed overhead of GPU execution — kernel launch and PCIe data transfer — stop dominating, making CUDA re-ranking faster than the CPU, and how does the speedup scale beyond that crossover point?**

---

## 2. Benchmark Problem

The benchmark input consists of:

- **1 query vector**
- **N candidate vectors**, swept across **100, 1,000, 10,000, and 100,000**
- **1,536 dimensions per vector**
- **FP32 floating-point values**

The 1,536-dimensional size matches the default output size of OpenAI's `text-embedding-3-small` embedding model.

**N = 100 is the baseline case** and is used for every worked example in this document. All other sweep points scale the identical structure linearly; nothing about the algorithm or kernel design changes with N. The sweep itself is specified in Section 15.

Conceptually:

```text
                         QUERY VECTOR
                         1 × 1,536
                              |
          +-------------------+-------------------+
          |                   |                   |
          v                   v                   v
     Candidate 0         Candidate 1         Candidate 2
      1 × 1,536           1 × 1,536           1 × 1,536

          ...

                              |
                              v

                         Candidate 99
                          1 × 1,536
```

The task is to calculate:

```text
CosineSimilarity(Query, Candidate 0)
CosineSimilarity(Query, Candidate 1)
CosineSimilarity(Query, Candidate 2)
...
CosineSimilarity(Query, Candidate 99)
```

The output is therefore:

```text
Candidate 0  → similarity score
Candidate 1  → similarity score
Candidate 2  → similarity score
...
Candidate 99 → similarity score
```

The results can then be ranked from highest similarity to lowest similarity.

At the baseline, the benchmark contains:

\[
100 \times 1,536 = 153,600
\]

query/candidate element pairs.

Across the sweep:

| N (candidates) | Element pairs | Candidate data (FP32) |
|---:|---:|---:|
| 100 | 153,600 | 600 KiB |
| 1,000 | 1,536,000 | 5.86 MiB |
| 10,000 | 15,360,000 | 58.6 MiB |
| 100,000 | 153,600,000 | 586 MiB |

---

## 3. Cosine Similarity Mathematics

For a query vector \(Q\) and one candidate vector \(C\):

\[
Q=[q_0,q_1,\ldots,q_{1535}]
\]

\[
C=[c_0,c_1,\ldots,c_{1535}]
\]

cosine similarity is:

\[
\text{CosineSimilarity}(Q,C)
=
\frac{Q\cdot C}
{\|Q\|\|C\|}
\]

The dot product is:

\[
Q\cdot C
=
\sum_{i=0}^{1535}q_ic_i
\]

The query magnitude is:

\[
\|Q\|
=
\sqrt{
\sum_{i=0}^{1535}q_i^2
}
\]

The candidate magnitude is:

\[
\|C\|
=
\sqrt{
\sum_{i=0}^{1535}c_i^2
}
\]

Therefore:

\[
\text{CosineSimilarity}(Q,C)
=
\frac{
\sum_{i=0}^{1535}q_ic_i
}{
\sqrt{\sum_{i=0}^{1535}q_i^2}
\sqrt{\sum_{i=0}^{1535}c_i^2}
}
\]

For one candidate, this requires combining 1,536 independent element-level contributions.

Because the same query vector is compared with all 100 candidates, the query magnitude can be computed once and reused.

---

## 4. Why This Workload Is Parallelizable

The computation has two independent levels of parallelism.

### Level 1 — Across Candidate Vectors

Each candidate can be compared with the query independently:

```text
Query vs Candidate 0
Query vs Candidate 1
Query vs Candidate 2
...
Query vs Candidate 99
```

No candidate comparison depends on the result of another.

### Level 2 — Across Vector Dimensions

Within one candidate comparison, each dimension initially contributes independently:

```text
Dimension 0:     q[0]    × c[0]
Dimension 1:     q[1]    × c[1]
Dimension 2:     q[2]    × c[2]
...
Dimension 1535:  q[1535] × c[1535]
```

The same is true for the squared terms used in the vector norms.

The dependency appears only when the individual element results must be **summed together**.

That sum is the reduction problem.

---

## 5. CUDA Mapping

The parallel CUDA design will preserve the mapping originally proposed for the project:

> **One 1,536-dimensional candidate comparison uses 6 CUDA blocks, with 256 threads per block.**

Because:

\[
1,536 \div 256 = 6
\]

we can map exactly one vector dimension to exactly one CUDA thread.

For one candidate:

```text
1,536 Dimensions
        |
        v
6 CUDA Blocks
        |
        v
256 Threads per Block
        |
        v
1 Dimension per Thread
```

This gives:

\[
6 \times 256 = 1,536
\]

thread assignments per candidate.

For 100 candidates:

\[
100 \times 6 = 600
\]

CUDA blocks are launched.

The total number of thread assignments is:

\[
600 \times 256 = 153,600
\]

which exactly matches:

\[
100 \times 1,536 = 153,600
\]

query/candidate element pairs.

The mapping generalizes directly across the sweep: N candidates always launch \(6N\) first-stage blocks — 600 at the baseline, 600,000 at \(N = 100{,}000\). The per-candidate structure (6 blocks × 256 threads, one dimension per thread) never changes; only the grid size scales.

---

## 6. Block and Thread Allocation

For each candidate, the six blocks divide the vector into six contiguous 256-element segments.

### Candidate 0

```text
Block 0 → dimensions    0–255
Block 1 → dimensions  256–511
Block 2 → dimensions  512–767
Block 3 → dimensions  768–1023
Block 4 → dimensions 1024–1279
Block 5 → dimensions 1280–1535
```

The same six-block structure is repeated for every candidate.

Conceptually:

```text
Candidate 0
  |
  +-- Block 0 → dimensions    0–255
  +-- Block 1 → dimensions  256–511
  +-- Block 2 → dimensions  512–767
  +-- Block 3 → dimensions  768–1023
  +-- Block 4 → dimensions 1024–1279
  +-- Block 5 → dimensions 1280–1535

Candidate 1
  |
  +-- Block 0 → dimensions    0–255
  +-- Block 1 → dimensions  256–511
  ...
  +-- Block 5 → dimensions 1280–1535

...

Candidate 99
  |
  +-- Block 0
  ...
  +-- Block 5
```

A convenient 1D CUDA-grid mapping is:

```text
total blocks = 100 candidates × 6 blocks = 600 blocks
```

For any global block index:

```text
candidateID = blockIdx.x / 6
chunkID     = blockIdx.x % 6
```

Then each thread determines its vector dimension as:

```text
dimension =
    chunkID * 256
    + threadIdx.x
```

For example:

```text
candidateID = 7
chunkID     = 3
threadIdx.x = 42
```

corresponds to:

```text
dimension = 3 × 256 + 42 = 810
```

So that thread operates on:

```text
query[810]
candidate[7][810]
```

---

## 7. Work Per Thread

Each CUDA thread handles exactly one vector dimension.

For dimension \(i\), the thread reads:

```text
q = query[i]
c = candidate[candidateID][i]
```

and calculates:

```text
dotTerm = q * c
candidateNormTerm = c * c
```

If the initial version computes all three cosine components directly inside each candidate comparison, it can also calculate:

```text
queryNormTerm = q * q
```

However, because the query is identical for all 100 candidates, a more efficient implementation computes the query norm once and reuses it.

The primary parallel candidate kernel therefore needs:

```text
dotTerm
candidateNormTerm
```

from each thread.

The thread-level work is extremely small and uniform:

```text
Thread 0   → one dimension
Thread 1   → one dimension
Thread 2   → one dimension
...
Thread 255 → one dimension
```

This is a natural SIMT workload.

---

## 8. First Reduction: Within Each CUDA Block

Each block begins with 256 thread-level contributions.

For the dot product:

```text
256 individual q[i] × c[i] values
```

For the candidate norm:

```text
256 individual c[i]² values
```

These must be combined into one partial result per block.

The threads first place their values into shared memory:

```text
sharedDot[256]
sharedNorm[256]
```

Then the block performs a tree-style parallel reduction:

```text
256 values
    |
    v
128 partial sums
    |
    v
64
    |
    v
32
    |
    v
16
    |
    v
8
    |
    v
4
    |
    v
2
    |
    v
1 block-level partial sum
```

Because:

\[
\log_2(256)=8
\]

the tree contains eight reduction levels.

At the end of this first-stage reduction, each block produces:

```text
partialDot
partialCandidateNorm
```

For one candidate, six blocks therefore produce:

```text
Block 0 → partialDot[0], partialNorm[0]
Block 1 → partialDot[1], partialNorm[1]
Block 2 → partialDot[2], partialNorm[2]
Block 3 → partialDot[3], partialNorm[3]
Block 4 → partialDot[4], partialNorm[4]
Block 5 → partialDot[5], partialNorm[5]
```

---

## 9. Why a Second Reduction Is Required

CUDA threads inside the same block can synchronize with each other.

Separate CUDA blocks, however, cannot normally use `__syncthreads()` to synchronize with one another.

That means the six blocks assigned to one candidate cannot simply combine their partial results inside the same ordinary kernel using block-local synchronization.

The six block-level partial results therefore require a **second reduction stage**.

Conceptually:

```text
1,536 dimensions
      |
      v
6 blocks × 256 threads
      |
      v
6 block-level partial dot products
6 block-level partial norms
      |
      v
SECOND REDUCTION
      |
      v
1 final dot product
1 final candidate norm
      |
      v
Cosine Similarity
```

A clean implementation is to use a second CUDA kernel.

---

## 10. Second Reduction Kernel

After the first kernel finishes, global memory contains six partial dot products and six partial candidate-norm sums for every candidate.

For 100 candidates:

```text
100 × 6 = 600 partial dot products
100 × 6 = 600 partial candidate norms
```

The second kernel reduces each candidate's six partial values.

For Candidate 0:

\[
dot_0=
P_{0,0}+P_{0,1}+P_{0,2}+P_{0,3}+P_{0,4}+P_{0,5}
\]

and:

\[
norm_0^2=
N_{0,0}+N_{0,1}+N_{0,2}+N_{0,3}+N_{0,4}+N_{0,5}
\]

The same operation is performed independently for all 100 candidates.

Conceptually:

```text
Candidate 0
6 partial results
      |
      v
Final reduction
      |
      v
Cosine Score 0


Candidate 1
6 partial results
      |
      v
Final reduction
      |
      v
Cosine Score 1

...

Candidate 99
      |
      v
Cosine Score 99
```

This second stage is small compared with the first stage because it reduces only six values per candidate.

---

## 11. Query-Norm Calculation

The query vector is identical for every candidate.

Therefore:

\[
\|Q\|
=
\sqrt{
\sum_{i=0}^{1535}q_i^2
}
\]

needs to be calculated only once.

This can be done:

- on the CPU before the GPU benchmark,
- in a separate GPU reduction kernel,
- or as part of a setup phase.

For a fair end-to-end benchmark, whichever approach is chosen should be timed consistently and documented.

The key optimization is:

> **Do not calculate the same query norm 100 separate times unless intentionally testing an unoptimized baseline.**

The final cosine similarity for candidate \(j\) becomes:

\[
Similarity_j
=
\frac{dot_j}
{queryNorm \times \sqrt{candidateNorm_j^2}}
\]

---

## 12. Complete Parallel CUDA Execution

The full GPU-parallel computation is therefore:

```text
                           QUERY VECTOR
                            1 × 1,536
                                |
                                |
                  +-------------+-------------+
                  |             |             |
                  v             v             v

             Candidate 0   Candidate 1   ... Candidate 99
                  |             |                 |
                  v             v                 v

               6 Blocks      6 Blocks          6 Blocks
             per Candidate  per Candidate      per Candidate

                  |             |                 |
                  v             v                 v

             256 Threads    256 Threads        256 Threads
              per Block      per Block          per Block

                  |             |                 |
                  v             v                 v

          1 Dimension per Thread
          q[i] × c[i]
          c[i]²

                  |
                  v

          BLOCK-LEVEL REDUCTION

                  |
                  v

          6 Partial Dot Products
          6 Partial Candidate Norms
          per Candidate

                  |
                  v

          CROSS-BLOCK REDUCTION
             Second Kernel

                  |
                  v

          1 Final Dot Product
          1 Final Candidate Norm
          per Candidate

                  |
                  v

          COSINE SIMILARITY

                  |
                  v

          100 Similarity Scores

                  |
                  v

               Ranking
```

The first kernel launches:

```text
600 blocks × 256 threads
```

The GPU scheduler decides how those blocks are distributed over the available Streaming Multiprocessors.

The 600 blocks do not necessarily execute simultaneously; they are scheduled according to available GPU resources.

Note that at the baseline N = 100, a 600-block launch is far too small to occupy a modern GPU — this under-occupancy is one of the reasons the CPU is expected to win at small N. At the top of the sweep the same kernel launches 600,000 blocks, which is where the SMs finally saturate and the GPU's throughput advantage can appear (Section 15).

---

## 13. CUDA Memory Model

The implementation will deliberately use multiple CUDA memory levels.

### 13.1 Host Memory

The CPU holds:

```text
1 query vector
N candidate vectors
```

representing the input produced by the simulated approximate-index stage.

The CPU transfers the required input data to the GPU before kernel execution.

---

### 13.2 Global Memory

The 100 candidate vectors contain:

\[
100 \times 1,536
=
153,600
\]

FP32 values.

At four bytes per value:

\[
153,600 \times 4
=
614,400\text{ bytes}
\]

which is:

**600 KiB**

of candidate-vector data at the baseline.

Across the sweep, the candidate buffer grows linearly: 5.86 MiB at N = 1,000, 58.6 MiB at N = 10,000, and 586 MiB at N = 100,000. Every sweep point fits comfortably in the memory of a modern discrete GPU, but the host-to-device transfer time grows linearly with N and is measured separately (Section 17).

The query contains:

\[
1,536 \times 4
=
6,144\text{ bytes}
\]

which is:

**6 KiB**

The candidates should be stored contiguously:

```text
candidate[0][0 ... 1535]
candidate[1][0 ... 1535]
...
candidate[99][0 ... 1535]
```

This allows threads within a warp to read adjacent candidate elements, supporting coalesced global-memory access.

---

### 13.3 Registers

Each thread uses registers for temporary values such as:

```text
q
c
dotTerm
candidateNormTerm
```

Registers are private to the individual thread and are the fastest storage available to normal CUDA thread execution.

---

### 13.4 Shared Memory

Each 256-thread block uses shared memory for its block-level reduction.

For example:

```text
sharedDot[256]
sharedNorm[256]
```

Two FP32 arrays require:

\[
2 \times 256 \times 4
=
2,048\text{ bytes}
\]

or:

**2 KiB of shared memory per block**

before any additional shared-memory use.

Shared memory is appropriate here because:

- every thread in the block can access it,
- it is on-chip,
- and it allows the block's 256 partial values to be reduced efficiently.

---

### 13.5 Partial-Result Memory

The first kernel produces:

```text
6N partial dot products
6N partial candidate norms
(600 of each at the baseline)
```

These intermediate values must be visible to the second kernel, so they are written to global memory.

The second kernel reads them and produces:

```text
N final cosine similarity scores
```

---

## 14. Three Benchmark Implementations

The exact same mathematical problem will be executed in three ways.

### Test 1 — CPU Serial

The CPU processes all candidates and dimensions sequentially.

Conceptually:

```text
Candidate 0
  dimension 0
  dimension 1
  ...
  dimension 1535

Candidate 1
  dimension 0
  ...
  dimension 1535

...

Candidate 99
```

This provides the serial CPU baseline.

---

### Test 2 — GPU Serial

The same logical workload is moved to the GPU but intentionally avoids meaningful parallelism.

Launch:

```text
1 CUDA block
1 CUDA thread
```

That single CUDA thread loops through:

```text
N candidates
×
1,536 dimensions
```

and computes the same cosine-similarity scores sequentially.

This implementation is intentionally a poor use of GPU architecture.

Its purpose is to isolate the effect of merely moving the work from CPU hardware to GPU hardware.

---

### Test 3 — GPU Parallel

The full CUDA implementation uses:

```text
N candidates
×
6 blocks per candidate
=
6N CUDA blocks
(600 at the N = 100 baseline)
```

with:

```text
256 threads per block
```

Each thread handles exactly one vector dimension.

The first kernel performs:

- element-wise multiplication,
- candidate-norm contribution,
- block-level shared-memory reduction.

The second kernel performs:

- cross-block reduction,
- final cosine-similarity calculation.

This implementation is intended to exploit the GPU's parallel architecture.

---

## 15. Candidate-Count Sweep and Crossover Analysis

A single candidate count cannot answer the feasibility question, because GPU execution carries fixed costs that the CPU never pays:

- kernel launch latency,
- host-to-device transfer of the candidate vectors,
- device-to-host transfer of the results.

At the baseline \(N = 100\), the entire workload is roughly 150,000 multiply-add pairs — a few tens of microseconds on a single CPU core — so these fixed costs are expected to dominate and the CPU should win end-to-end. As \(N\) grows, compute grows linearly while launch overhead stays roughly constant, so at some candidate count the GPU overtakes the CPU.

The sweep exists to find that point and to characterize the speedup beyond it.

### 15.1 Sweep Design

All three implementations are run at each sweep point:

\[
N \in \{100,\ 1{,}000,\ 10{,}000,\ 100{,}000\}
\]

The kernel structure is unchanged across the sweep — only the grid size scales:

| N (candidates) | First-stage blocks (6 × N) | Threads in flight | Candidate data |
|---:|---:|---:|---:|
| 100 | 600 | 153,600 | 600 KiB |
| 1,000 | 6,000 | 1,536,000 | 5.86 MiB |
| 10,000 | 60,000 | 15,360,000 | 58.6 MiB |
| 100,000 | 600,000 | 153,600,000 | 586 MiB |

If GPU Serial (Test 2) becomes impractically slow at the largest sweep points, it may be capped at the largest N where it completes in reasonable time; any cap must be documented in the results.

### 15.2 Two Crossover Definitions

The benchmark reports two distinct crossover points:

**Kernel-only crossover** — the smallest N at which GPU kernel time (kernel 1 + kernel 2, excluding all transfers) beats CPU serial time. This measures the raw compute advantage, and models a deployment where the candidate vectors are already resident in GPU memory.

**End-to-end crossover** — the smallest N at which total GPU time (host-to-device transfer + kernels + device-to-host transfer) beats CPU serial time. This measures deployment feasibility when candidates arrive in host memory, as they would coming out of a CPU-side index such as pgvector.

The gap between the two crossovers quantifies the PCIe transfer penalty — and explains why production GPU vector-search systems (Faiss GPU, NVIDIA cuVS) keep vectors resident in device memory rather than shipping them per query.

### 15.3 Expected Shape of the Results

```text
time (log scale)
  |
  |  GPU end-to-end ----____
  |                         ----____          ___---
  |  GPU kernels ---____             ----__---
  |                     ---___         __--X  <-- end-to-end crossover
  |                           --__ __--
  |                          ___--X-__  <-- kernel-only crossover
  |                    ___---         --__
  |  CPU serial ___----
  |        __---
  |
  +--------------------------------------------------> N (log scale)
       100        1,000        10,000       100,000
```

- CPU serial time grows linearly with N from the start.
- GPU curves are nearly flat at small N (overhead-bound), then turn linear once the SMs saturate.
- The kernel-only crossover should occur at a smaller N than the end-to-end crossover; the horizontal distance between them is the cost of crossing PCIe.

### 15.4 Reported Outputs

- execution time versus N for all three implementations (table and log-log plot),
- speedup versus N relative to CPU serial, under both crossover definitions,
- the two crossover candidate counts,
- the fraction of GPU end-to-end time spent in transfers at each N.

---

## 16. Benchmark Hypothesis

The project hypothesis is:

> **Simply moving the cosine-similarity workload from the CPU to the GPU will not necessarily make it faster. The major performance advantage should appear when the algorithm is decomposed to exploit CUDA's large number of concurrent threads and blocks.**

A second hypothesis addresses scale:

> **At small candidate counts, fixed GPU overheads — kernel launch and PCIe transfer — will make the CPU faster end-to-end. GPU parallelism should win only beyond a measurable crossover candidate count, and the speedup should grow with N until memory bandwidth or transfer time becomes the limiting factor.**

The experimental progression is:

```text
CPU SERIAL
     |
     | Same serial algorithm moved to GPU
     v
GPU SERIAL
     |
     | Algorithm decomposed across
     | blocks and threads
     v
GPU PARALLEL
```

This allows the benchmark to distinguish between:

1. the effect of changing hardware,
2. the overhead of GPU execution and data movement,
3. the performance gain created by parallel algorithm design.

---

## 17. Benchmark Measurements

At every sweep point \(N \in \{100,\ 1{,}000,\ 10{,}000,\ 100{,}000\}\), all three implementations must use the same:

- query vector,
- N candidate vectors,
- 1,536 dimensions,
- floating-point representation.

Measure at each N:

- total execution time,
- candidate comparisons per second,
- effective element operations per second,
- numerical correctness,
- speedup relative to CPU serial,
- speedup relative to GPU serial.

For GPU tests, also measure separately at each N:

- host-to-device transfer time,
- kernel 1 execution time,
- kernel 2 execution time,
- device-to-host transfer time,
- total end-to-end GPU time,
- fraction of end-to-end time spent in transfers.

From the sweep, derive:

- the kernel-only crossover point (Section 15.2),
- the end-to-end crossover point (Section 15.2),
- speedup-versus-N curves for both definitions.

Each timing should be the median of repeated runs (after a documented number of warm-up iterations), because single-run GPU timings at small N are dominated by launch jitter.

---

## 18. Correctness Validation

All three implementations should produce numerically equivalent cosine-similarity scores.

For every candidate:

```text
CPU Serial Score
≈
GPU Serial Score
≈
GPU Parallel Score
```

Bit-for-bit identity should not be required because floating-point additions can occur in different orders during parallel reductions.

Instead, use an appropriate numerical tolerance:

\[
|S_{CPU}-S_{GPU}| < \epsilon
\]

The tolerance should be selected and documented before performance comparisons are interpreted.

---

## 19. Optional Optimization: Pre-Normalized Vectors

A later optimization can test pre-normalized vectors.

If:

\[
\|Q\|=1
\]

and:

\[
\|C\|=1
\]

then:

\[
\text{CosineSimilarity}(Q,C)=Q\cdot C
\]

The candidate-norm calculation, square root, and denominator disappear.

Each thread then computes only:

```text
q[i] × c[i]
```

The reduction becomes:

```text
1,536 products
      |
      v
6 blocks × 256 threads
      |
      v
6 block-level partial dot products
      |
      v
second reduction
      |
      v
1 dot product
      |
      v
cosine similarity
```

This optimization can be benchmarked separately from the full cosine implementation.

---

## 20. Project Scope

### In Scope

- one 1,536-dimensional query vector,
- candidate sets of 100 to 100,000 vectors representing the output of an approximate first-pass index,
- candidate-count sweep and crossover analysis,
- exact cosine-similarity scoring,
- CPU serial implementation,
- GPU serial implementation,
- GPU parallel implementation,
- 6 blocks per candidate,
- 256 threads per block,
- one dimension per CUDA thread,
- 600 total first-stage CUDA blocks,
- SIMT execution,
- registers,
- shared memory,
- global memory,
- block-level reduction,
- cross-block reduction,
- second reduction kernel,
- synchronization within blocks,
- coalesced memory access,
- performance measurement,
- correctness validation,
- optional vector pre-normalization.

### Out of Scope

The initial project will not implement:

- the HNSW / IVF-PQ index algorithms themselves,
- a vector database,
- PostgreSQL or pgvector,
- the embedding model,
- a complete RAG application,
- multi-GPU execution.

These components define the broader application context, but the benchmark begins after the approximate first pass has already produced the candidate set.

---

## 21. Core Project Question

The project can be summarized as:

> **Given one 1,536-dimensional query vector and N candidate vectors (100 to 100,000) returned from an approximate first-pass lookup, how effectively can CUDA accelerate exact cosine-similarity scoring — and at what candidate count does GPU overhead stop dominating, making CUDA re-ranking faster end-to-end than the CPU?**

The benchmark is designed to demonstrate the difference between:

> **running an algorithm on a GPU**

and:

> **redesigning an algorithm to exploit GPU parallelism.**
