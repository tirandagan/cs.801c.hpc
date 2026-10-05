# Proposal deck v2: extracted text, speaker notes and figures

Extracted 2026-10-04 from `../Project Proposal Presentation - Tiran Dagan v2.html`, a bundled HTML deck that
cannot be read as text. One section per slide: label, on-slide text, speaker notes, then each inline SVG figure
with the labels it contains. The SVGs are saved beside this file as `slide-N-fig-M.svg`. `styles.css` is the
deck's CSS (tokens: ground `#F3F2F2`, text `#201E1D`, accent `#EC3013`; faces Archivo and Caveat).
`template_decoded.html` is the unpacked page the bundle renders.

Presented 2026-09-15. Its content is superseded by the approved midterm plan: see section 0 of
`../../../tasks/006_create_midterm_paper_draft.md` for what changed and why, and
`../../../tasks/007_create_proposal_deck_v3.md` for the deck that replaces it.

## Slide 1: Cover

**On-slide text**

- HPC Course · Project Proposal
- CS.810.C
- GPU-Accelerated Vector Similarity Search
- The cosine-similarity step of embedding-based retrieval, implemented with CUDA threads, blocks and parallel reductions.
- Tiran Dagan
- September 2026

**Speaker notes**

> Project proposal for the HPC course. The project takes the cosine-similarity step of embedding-based retrieval and implements it in CUDA. Five ideas: embeddings, similarity, retrieval, the CUDA mapping, and scaling to many candidates.

**Figure `slide-1-fig-1.svg`**: θ · A · B · cos θ  = · A · B · ‖A‖ ‖B‖

## Slide 2: Indexing

**On-slide text**

- 01 · Embeddings
- Indexing — Text Records Become Vectors
- Every record goes through the same embedding model once; the numbers are stored, the text is not searched.
- 2 · Tiran Dagan · CS.810.C

**Speaker notes**

> Before any search, the knowledge base is prepared. Each stored record is passed independently through the same embedding model, OpenAI text-embedding-3-small, which turns its meaning into a 1,536-number vector. The vectors are stored in an index. Nothing here runs at query time.

**Figure `slide-2-fig-1.svg`**: Stored records · Apple · — red or green round fruit · Banana · — yellow curved fruit · Orange · — round citrus fruit · Pear · — green teardrop fruit · Lemon · — yellow citrus fruit · Embedding model · text-embedding-3-small · same model for every record · Vectors · 1,536 numbers each · [ 0.018, −0.092,  0.141, …,  0.007 ] · [ 0.021, −0.137,  0.084, …,  0.012 ] · [ −0.044,  0.106,  0.073, …,  0.031 ] · [ 0.063, −0.041,  0.019, …,  0.055 ] · [ 0.029, −0.101,  0.067, …,  0.014 ] · Index · vectors at rest

## Slide 3: Cosine similarity

**On-slide text**

- 02 · Similarity
- Cosine Similarity — The Angle Between Two Vectors
- Direction carries meaning; a small angle means the two records say similar things.
- cos θ  =
- A · B
- ‖A‖ ‖B‖
- =
- Σ
- i
- A
- i
- · B
- i
- √Σ
- i
- A
- i
- ²  ·  √Σ
- i
- B
- i
- ²
- i = 1 … 1,536
- Per dimension, each i contributes three independent products — A
- i
- B
- i
- , A
- i
- ², B
- i
- ² — that are summed; independent terms are what GPU threads split up.
- 3 · Tiran Dagan · CS.810.C

**Speaker notes**

> Similarity is the cosine of the angle between two embedding vectors, not the distance between their endpoints. Banana and plantain point almost the same way, so the cosine is near 1. Watermelon points elsewhere. Real vectors have 1,536 dimensions; this 2-D picture only illustrates the geometry. Written per dimension, the formula is a sum of A_i times B_i over a square root of the sum of A_i squared, times the same for B. Every dimension i contributes three independent products; that independence is what lets the GPU split the work across threads, which is exactly what the CUDA slide shows.

**Figure `slide-3-fig-1.svg`**: embedding space (2-D view) · Banana · Plantain · θ ≈ 14° · small angle → cos θ ≈ 0.97 · Watermelon · large angle → low similarity

**Figure `slide-3-fig-2.svg`**: same way  cos ≈ 1

**Figure `slide-3-fig-3.svg`**: right angle  cos ≈ 0

**Figure `slide-3-fig-4.svg`**: opposite  cos ≈ −1

## Slide 4: Retrieval

**On-slide text**

- 03 · Retrieval
- Retrieval — A Query Vector Against the Index
- The question is embedded the same way, then scored against every stored vector.
- 4 · Tiran Dagan · CS.810.C

**Speaker notes**

> At query time the question is embedded with the same model, producing a new 1,536-dimension vector. That query vector is compared against every stored vector using cosine similarity and the results are ranked. Banana and plantain — the two near-parallel vectors from the previous slide — score almost the same, well above lemon. The comparison happens in vector space, not on words. The similarity step in the middle is the kernel this project accelerates.

**Figure `slide-4-fig-1.svg`**: Question · What fruit is yellow · and C-shaped? · same embedding model · Query vector · [ 0.026, −0.129,  0.091, … ] · load index · [ 0.018, −0.092, … ] · [ 0.021, −0.137, … ] · [ −0.044, 0.106, … ] · [ 0.063, −0.041, … ]  … · cosine similarity · query × every stored vector · Ranked results · 1. Banana · yellow curved fruit · 0.94 · 2. Plantain · yellow-green curved fruit · 0.91 · 3. Lemon · yellow citrus fruit · 0.71 · two near-parallel vectors, two near-equal scores

## Slide 5: Two jobs

**On-slide text**

- 04 · Where it runs
- Two Jobs — Database Search, Then GPU Scoring
- The index narrows millions of vectors to a few candidates; our CUDA kernel scores those candidates exactly.
- 5 · Tiran Dagan · CS.810.C

**Speaker notes**

> Two separate jobs. The vector database's job is search: an index such as HNSW walks a graph of neighbours so it never checks every stored vector — out of millions it returns a small candidate set, say 20 or 100. Our job starts once those candidates are in GPU memory: score each one against the query with cosine similarity across all 1,536 dimensions, in parallel, and rank them. Analogy: HNSW finds the right shelf in a huge library; CUDA compares the books on that shelf to pick the best one. This project is the second job.

**Figure `slide-5-fig-1.svg`**: Job 1 · the database searches · Vector database · millions of stored vectors · HNSW index · walks neighbours, skips most vectors · “these 20–100 look promising” · Candidate set · loaded into GPU memory · Job 2 · our CUDA kernel scores · cosine similarity · query ↔ each candidate · CUDA · 1,536 dims in parallel, exact scores · 0.94  Banana · 0.91  Plantain · 0.71 · 0.12 · Ranked · HNSW finds the right shelf in a huge library; · CUDA compares the books on that shelf to pick the best one.

## Slide 6: CUDA mapping

**On-slide text**

- 05 · CUDA
- Cosine Similarity on CUDA
- Threads compute the pieces in parallel, blocks reduce them, the formula gives one score.
- 6 · Tiran Dagan · CS.810.C

**Speaker notes**

> Two 1,536-dimensional vectors. Instead of one dimension at a time, the work is spread across CUDA threads: 256 threads per block, so 1,536 dimensions split across six blocks. Each thread handles one dimension and does the same three operations: multiply q_i by d_i for the dot product, square q_i and square d_i for the norms. That is SIMT — threads in a warp run the same instruction on different elements. Then a reduction: each block reduces its 256 thread results to partial sums in shared memory, then the six partials combine into the dot product and the two magnitudes, and the cosine formula gives one score.

**Figure `slide-6-fig-1.svg`**: 1,536 dimensions  ÷  256 threads per block  =  6 blocks · q · d · block 0 · block 1 · block 2 · dims 512–767 · block 3 · block 4 · block 5 · Inside one block · 256 threads = 8 warps × 32 · … · one warp, one instruction · thread i : · q[i] · d[i] · q[i]² · d[i]² · the three per-dimension terms from the formula — one i per thread · SIMT: same instruction, different element · Block reduction (shared memory) · 256 · 128 · 64 · 32 … · 1 per block  →  P_b, Q_b, D_b · Combine 6 blocks · q · d  = Σ P_b · ‖q‖² = Σ Q_b · ‖d‖² = Σ D_b · cos(q, d) → one score

## Slide 7: Scaling out

**On-slide text**

- 06 · Scale
- Scaling Out — One Query, Many Candidates
- The same kernel runs for every stored vector at once; the grid grows with the index, the code does not.
- What I will build
- CUDA cosine-similarity kernel: per-thread products, shared-memory reduction, one score per candidate.
- CPU baseline for the same query and index, checked for identical scores.
- Speedup measured as the number of candidates N grows.
- 7 · Tiran Dagan · CS.810.C

**Speaker notes**

> Retrieval never compares one pair — it compares the query against every candidate. The same kernel applies: launch a grid with one block, or set of blocks, per candidate vector; every block runs the identical thread work and reduction against the shared query. The output is one score per candidate, ranked. The plan is to build this kernel, compare it against a CPU baseline, and measure how the speedup changes as the number of candidates grows.

**Figure `slide-7-fig-1.svg`**: Query q · 1,536 dims · shared by every block · Candidates in the index · d₁ · d₂ · d₃ · d₄ · ⋮ · d_N · Scores · 0.12 · 0.34 · 0.94 · best · 0.18 · 0.27 · grid of N blocks — one block per candidate, identical kernel

## Slide 8: Experiments

**On-slide text**

- 07 · Experiments
- Experimental Setup & Hypothesis
- Hypothesis.
- Moving the computation to a GPU will not by itself make it faster. The gain should come from restructuring the workload to exploit CUDA parallelism across both candidate vectors and vector dimensions.
- Benchmark question.
- How much of the gain comes from the GPU itself, and how much from parallelizing the algorithm?
- 8 · Tiran Dagan · CS.810.C

**Speaker notes**

> Same input for every run: one 1,536-dimension query plus N candidate vectors returned by HNSW. Three benchmark paths. CPU serial is the baseline — one core, one candidate after another. GPU serial moves the identical algorithm to the GPU with one block and one thread; it isolates the hardware from the algorithm, and I expect it to be no faster and possibly slower because of launch and transfer overhead. GPU parallel restructures the work: one block per candidate, 256 threads per block, so each thread covers about six dimensions, then a parallel reduction gives one score per block. Hypothesis: the hardware alone won't buy the speedup; the restructuring will. The benchmark question is how much of the gain is the GPU and how much is the parallelization, measured as N grows.

**Figure `slide-8-fig-1.svg`**: 1 query vector (1,536 dims)  +  N candidate vectors from HNSW · 1 · CPU serial · CPU · one core · candidate 1 · candidate 2 · candidate 3 · ⋮ · similarity scores · Sequential baseline · one execution path · no parallelism · expected: · baseline · 2 · GPU serial · 1 block · 1 thread · candidate 1 · candidate 2 · candidate 3 · ⋮ · similarity scores · Same serial algorithm, moved to the GPU · no meaningful parallelism · expected: · little or no gain, possibly slower · 3 · GPU parallel · block 0 · block 1 · block 2 · block N · ⋮ · 256 threads · all dims at once · reduce · s₀ · s₁ · s₂ · s_N · all at · once · 1 candidate ≈ 1 CUDA block  ·  256 threads per block  ·  1,536 dims → ~6 values per thread · Restructured for CUDA — parallel across candidates and dimensions · expected: · significant speedup, growing with N
