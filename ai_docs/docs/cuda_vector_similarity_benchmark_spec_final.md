# CUDA-Accelerated Vector Similarity Benchmark Specification

## 1. Project Purpose

This project evaluates how effectively CUDA can accelerate exact cosine-similarity scoring for a set of high-dimensional embedding vectors.

The broader application is semantic retrieval, such as Retrieval-Augmented Generation (RAG), where stored records and user queries are represented as numerical embedding vectors.

A production vector database may contain millions of vectors. Rather than compare a query exactly against every stored vector, an approximate nearest-neighbor index such as **HNSW — Hierarchical Navigable Small World** is commonly used to identify a much smaller set of likely matches.

This project begins **after** that lookup.

We will not implement HNSW. Instead, we will assume that an HNSW search has already returned a fixed candidate set that now needs exact similarity scoring.

The project therefore isolates this computational stage:

```text
Millions of Stored Vectors
          |
          v
       HNSW Search
          |
          v
100 Candidate Vectors
          |
          v
Exact Cosine-Similarity Scoring
          |
          v
100 Similarity Scores
          |
          v
Ranked Results
```

The central question is:

> **How much performance improvement comes from moving exact vector similarity scoring from serial CPU execution to GPU execution, and how much of that improvement specifically comes from CUDA parallelism?**

---

## 2. Benchmark Problem

The benchmark input consists of:

- **1 query vector**
- **100 candidate vectors**
- **1,536 dimensions per vector**
- **FP32 floating-point values**

The 1,536-dimensional size matches the default output size of OpenAI's `text-embedding-3-small` embedding model.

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

The benchmark contains:

\[
100 \times 1,536 = 153,600
\]

query/candidate element pairs.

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

---

## 13. CUDA Memory Model

The implementation will deliberately use multiple CUDA memory levels.

### 13.1 Host Memory

The CPU holds:

```text
1 query vector
100 candidate vectors
```

representing the input produced by the simulated HNSW stage.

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

of candidate-vector data.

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
600 partial dot products
600 partial candidate norms
```

These intermediate values must be visible to the second kernel, so they are written to global memory.

The second kernel reads them and produces:

```text
100 final cosine similarity scores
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
100 candidates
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
100 candidates
×
6 blocks per candidate
=
600 CUDA blocks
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

## 15. Benchmark Hypothesis

The project hypothesis is:

> **Simply moving the cosine-similarity workload from the CPU to the GPU will not necessarily make it faster. The major performance advantage should appear when the algorithm is decomposed to exploit CUDA's large number of concurrent threads and blocks.**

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

## 16. Benchmark Measurements

All three implementations must use the same:

- query vector,
- 100 candidate vectors,
- 1,536 dimensions,
- floating-point representation.

Measure:

- total execution time,
- candidate comparisons per second,
- effective element operations per second,
- numerical correctness,
- speedup relative to CPU serial,
- speedup relative to GPU serial.

For GPU tests, also measure separately:

- host-to-device transfer time,
- kernel 1 execution time,
- kernel 2 execution time,
- device-to-host transfer time,
- total end-to-end GPU time.

---

## 17. Correctness Validation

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

## 18. Optional Optimization: Pre-Normalized Vectors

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

## 19. Project Scope

### In Scope

- one 1,536-dimensional query vector,
- 100 candidate vectors representing HNSW output,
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

- the HNSW algorithm itself,
- a vector database,
- PostgreSQL or pgvector,
- the embedding model,
- a complete RAG application,
- multi-GPU execution.

These components define the broader application context, but the benchmark begins after HNSW has already produced the candidate set.

---

## 20. Core Project Question

The project can be summarized as:

> **Given one 1,536-dimensional query vector and 100 candidate vectors returned from an HNSW-style lookup, how effectively can CUDA accelerate exact cosine-similarity scoring when each candidate is divided across six 256-thread CUDA blocks?**

The benchmark is designed to demonstrate the difference between:

> **running an algorithm on a GPU**

and:

> **redesigning an algorithm to exploit GPU parallelism.**
