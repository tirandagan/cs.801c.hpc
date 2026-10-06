# CS 810-C Course Knowledge Base

Condensed from the lecture decks in `slides/` beside this file. **Read this file instead of the `.pptx` / `.pdf`
sources**; it carries every requirement and principle in them at a fraction of the tokens.

Generated 2026-10-04 from:

| Source file | Lecture |
| --- | --- |
| `slides/00_course_logistics.pdf` | Course logistics: papers, reviews, project, midterm, final |
| `CS810C_F26_Syllabus.pdf` (kept in the course's Dropbox folder, not in this repo; folded in 2026-10-04) | Syllabus: schedule, grading weights, late policy, academic integrity and generative-AI policy, learning outcomes |
| `slides/week1_intro_to_hpc.pptx` | Week 1: Introduction to HPC |
| `slides/week2_gpu_architecture_cuda.pptx` | Week 2: GPU architecture and CUDA programming (NVIDIA intro + CMU 15-642) |
| `slides/week3_gpu_performance.pptx` | Week 3: GPU performance optimizations |
| `slides/week4_openmp.pptx`, `slides/week4_openmp_restyled.pptx` | Week 4: OpenMP (same lecture; the second is a restyled rewrite, from UC Berkeley CS262) |
| `slides/week5_compression.pptx` | Week 5: Introduction to compression |

Provenance rule: §1 and §3–§7 contain only what the slides and the syllabus say. §2 and §8 are
**interpretation** for this project and are labeled as such. When they disagree with the spec
(`docs/spec/spec_v2.md`, current since
2026-10-04), the spec wins.

The course is **CS 810-C**. Earlier project documents, and this repository's directory name, say
"801C"; that is a transposition.

To add a new deck, extract it and fold the new material into a new section here:

```bash
markitdown "<deck>.pptx" | sed -E 's/!\[[^]]*\]\([^)]*\)//g' | grep -v '^\s*$'
pdftotext -layout "<file>.pdf" -
```

---

## 1. Course deliverables and grading (Intro.pdf and the syllabus)

**Paper presentation.** One assigned state-of-the-art HPC paper per student (alternative paper only
if discussed with the instructor ≥ 2 weeks ahead). Academic-conference format: 25 min
uninterrupted talk + 10 min Q&A.

**Paper reviews.** Four reviews of papers other than your own, in conference/journal peer-review
format: brief summary, strengths, weaknesses, detailed comments (1–2 paragraphs). Due before the
corresponding presentation session.

**Discussion.** Participate in ≥ 5 paper discussions (professional, insightful questions or
comments during Q&A).

**Project (individual).** A real-world domain application or a computationally intensive
algorithm that *demands* an HPC implementation: big data and/or heavy computation, big enough to
scale to multiple nodes. Example domains: bioinformatics, computational chemistry, quantum
simulation, fintech. Example algorithms: sparse matrix/tensor multiplication, graph matching,
data encoding/decoding.

**Midterm project presentation + report.**
- Implement the application/algorithm **in CUDA**, run it **on Jarvis**, and **apply data
  reduction techniques to improve performance** (data reduction = Week 5 compression material).
- Report in **IEEE conference paper style**: introduction, background, designs/methods,
  experiment results, related work. **≥ 5 double-column pages including references** (references
  ≤ 1 column). Due **3 days before** the presentation.
- Presentation: **code explanation + results demonstration**, 20 min (15 talk + 5 Q&A).

**Final project presentation + report.**
- Extend the CUDA implementation to **multi-node using GPU-aware MPI**, and implement the
  application/algorithm on a **multi-core CPU using OpenMP**.
- Extend the midterm report to **≥ 8 pages** (up to 1 page of references) covering the new
  implementations and results.
- Presentation: academic-conference format + code explanation, 35 min (30 talk + 5 Q&A).

### From the syllabus

**Course.** CS 810-C, *Special Topics in CS: Modern Parallel and Distributed Computing on Cluster
and Super-Computers*, Fall 2026. Instructor Xiaodong Yu (xyu38@stevens.edu). Tuesdays 6:30–9:00 pm,
Howe 104. Office hours Thursday 4:00–5:00 pm, or by email appointment. Materials on Canvas
(https://sit.instructure.com/courses/189240); no textbook.

**Tentative schedule.** The syllabus adds: "Exact due dates for assignments will be announced during
the semester."

| Date (2026) | Topic | Due |
| --- | --- | --- |
| Sep 1 | Intro + parallel architecture | |
| Sep 8 | GPU architecture + CUDA | |
| Sep 15 | Project proposal presentation | |
| Sep 22 | Advanced CUDA | |
| Sep 29 | Shared memory + OpenMP | |
| Oct 6 | Data compression | |
| Oct 13 | No class (Monday schedule) | |
| **Oct 20** | **Mid-term project presentation** | **Mid-term project report** |
| Oct 27 | Distributed memory + MPI | |
| Nov 3 | Collective communication | |
| Nov 10 | GPU-aware MPI | |
| Nov 17 | Paper presentation #1 | Paper review |
| Nov 24 | Paper presentation #2 (possibly remote, SC conference travel) | |
| **Dec 1** | **Final project presentation #1** | **Final project report** |
| Dec 8 | Final project presentation #2 | |

*Inference, not syllabus text:* `slides/00_course_logistics.pdf` says each report is due three days before its
presentation, which puts the mid-term report at about 2026-10-17 and the final report at about
2026-11-28 for a Dec 1 slot. Confirm on Canvas.

**Grading.** Attendance 10% (+5% bonus). SOTA papers: presentation 15%, reviews 10%, discussions 10%.
Project: proposal 5%, mid-term presentation 10%, **mid-term report 15%**, final presentation 10%,
final report 15%. Course evaluation: 5% bonus.

**Late policy.** A five-day grace period in total across reviews and reports, usable on one
submission or split across several; email the submission when using grace days. Beyond it, no late
submission without formal proof.

**Academic integrity.** "All outside assistance must be acknowledged."

**Generative AI.** "Treat these programs like a virtual fellow student: you are allowed to 'discuss'
with them at a conceptual level, but you cannot share solutions or code in either direction." and
"You may not submit any work generated by an AI program as your own. If you include material
generated by an AI program, it should be cited like any other reference material".

**Learning outcomes** (what a report is expected to demonstrate): HPC foundations, including "both
the lossless and lossy data reduction techniques"; writing CUDA programs, analysing their
performance and applying optimizations; OpenMP on shared memory, evaluated for correctness,
scalability and performance; MPI, including GPU-aware MPI; literature review, paper reviews and
conference-style presentation; and "a research-oriented paper in the style of a peer-reviewed
conference submission", with "attention to accuracy and reproducibility".

---

## 2. Course requirements vs spec v2 (interpretation)

Spec v2 (adopted 2026-10-04) was written to close the gaps this section used to record. The author's
account of the instructor's proposal feedback also shaped it: the project risked being "too simple",
should be tested at "appropriate scale (for instance, multiple GPUs)", and needed "an improvement to
the approach or innovation in how to take advantage of CUDA capabilities".

| Course requires | Spec v2 says | Status |
| --- | --- | --- |
| Midterm: CUDA on Jarvis | `gpu_warp`, `gpu_tree`, `two_stage`, `gpu_shard` on JARVIS H100s | ✅ covered |
| Midterm: apply **data reduction** to improve performance | §22: the Week 5 SZ quantizer at a fixed rate (ε, Δ = 2ε, 8-bit codes, exception path), scored in the compressed domain, with exact rescoring of a window; lossless coding and SZ-family compressors measured offline as comparators | ✅ covered. Whether a fixed-rate quantizer satisfies the instructor's reading of the requirement is a question for him |
| Final: **multi-node, GPU-aware MPI** | Not in v2. §24's `gpu_shard` (up to four GPUs on one node, one shard each) is the shape MPI will distribute | ⏳ deferred to the final; needs a further spec revision |
| Final: **multi-core CPU with OpenMP** | `cpu_simd_omp` is already the midterm's CPU baseline, at 1 and 16 threads | ✅ arm exists; the scaling study is deferred to the final |
| Project must be big enough to scale to multiple nodes | N up to 3×10^6 on one GPU, 4×10^7 8-bit vectors across four; a capacity table by format | ⚠️ argued by capacity and a four-GPU result, not yet by a multi-node run |
| IEEE report with experiment results | `docs/paper/midterm/` in LaTeX IEEEtran; every number generated from a CSV | ✅ covered |
| Generative-AI policy | AI use disclosed in the Acknowledgment and the AI system cited; the author revises the draft | ✅ handled by disclosure; the author reports that AI-assisted code is acceptable |

---

## 3. Week 1 — Introduction to HPC

**When one platform isn't enough:**
- **Scale up** (vertical): make one machine bigger. **Scale out** (horizontal): add machines that
  cooperate. The terms are relative to the comparison being made.
- Progression: single-core (higher GHz, more transistors: scale up) → multi-core (first dual-core
  Intel, no GHz gain: scale out) → many-core GPGPU (~10k weak cores vs 2–64 strong CPU cores) →
  multi-device (A100 → H100 is scale up; two GPUs over PCIe/NVLink is scale out) → multi-node
  (workstation → cluster → supercomputer such as ALCF Aurora). Clusters and supercomputers are both
  distributed computing.
- Multi-core CPU and GPU = parallel architecture/computing in the narrow sense.

**Flynn's taxonomy** (classifies architectures by type of parallelism). The slide's examples are
SSE/AVX, GPU, multi-core CPU and clusters; the standard reading puts SSE/AVX and GPUs under SIMD
(GPU as SIMT) and multi-core CPUs and clusters under MIMD.

**Memory models:**
- *Shared memory*: all cores read/write one common pool; communication through memory.
- *Distributed memory*: each node has private memory; processes communicate by explicit
  send/receive over a network.

**Programming models:**
- Shared memory: **Pthreads** (POSIX, low-level, complex sync and task parallelism); **OpenMP**
  (pragmas + library routines + env vars, easy, good for data parallelism like parallel for loops);
  **CUDA** (GPUs).
- Distributed memory: **MPI** — standardized portable API; independent processes, usually on
  different nodes; explicit messages; point-to-point vs collective communication. **GPU-aware MPI**
  and **NCCL** move GPU buffers directly.

---

## 4. Week 2 — GPU architecture and CUDA programming

### Architecture
- CPU = few powerful cores; GPU = massive numbers of simple compute units.
- **Streaming Multiprocessor (SM)**: the fundamental GPU processing unit, like a mini multi-core
  processor. **CUDA core** = the FP32 unit. SM **shared memory** is nearly as fast as registers,
  allows direct data exchange between cores, and the SM has a block-wide sync mechanism.
- **SIMT vs SIMD**: SIMT = scalar instructions, multiple threads sharing one instruction stream;
  hardware decides the sharing across ALUs; **divergence is handled by predication**; instructions
  describe one thread's behavior. SIMD (e.g. x86 SSE) exposes the vector width explicitly.
- CUDA (2007, Tesla): GPU abstraction = **execution model, compute model, memory model**; CUDA C/C++
  = small set of C++ extensions for heterogeneous programming.

### Heterogeneous execution
- **Host** = CPU + host memory; **device** = GPU + device memory.
- Processing flow over the PCI bus: (1) copy input CPU → GPU memory, (2) load the GPU program and
  execute, caching data on-chip, (3) copy results GPU → CPU memory.
- `nvcc` splits source into device code (NVIDIA compiler) and host code (gcc / cl.exe). It can
  compile programs with no device code at all.

| Qualifier | Executes on | Callable from |
| --- | --- | --- |
| `__global__` (a kernel; must return `void`) | device | host |
| `__device__` | device | device |
| `__host__` | host | host |

`__device__` and `__host__` can be combined. Launch syntax `kernel<<<blocks, threads>>>(args)`.

### Thread hierarchy
- **Grid** of **blocks** of **threads** (1D/2D/3D). One kernel = one grid = the whole device.
- Each **block maps to one SM**; several blocks can share an SM. Each thread maps to a CUDA core.
- Threads in a block can **synchronize** and **share memory**; blocks in a grid may run in parallel
  or sequentially. *Parallel blocks cannot communicate or synchronize; threads can.* That is the
  answer to "why bother with threads?".
- GPU threads are extremely lightweight (hardware-managed, almost no creation cost). A **GPU needs
  thousands of threads** for full efficiency; a multi-core CPU needs only a few.
- Built-ins: `gridDim`, `blockIdx`, `blockDim`, `threadIdx`.

```cpp
int index = threadIdx.x + blockIdx.x * blockDim.x;   // unique global index (like x + width*y)
if (index < n) c[index] = a[index] + b[index];       // guard: sizes are rarely multiples of M
add<<<(N + M - 1) / M, M>>>(d_a, d_b, d_c, N);       // round the block count up
```

### Memory
- Host and device memory are separate. Device pointers may be passed through host code but **never
  dereferenced on the host**; the reverse holds for host pointers. API: `cudaMalloc`, `cudaFree`,
  `cudaMemcpy` (`cudaMemcpyHostToDevice` / `DeviceToHost`).

| Memory | Access | Scope | Speed |
| --- | --- | --- | --- |
| Registers | R/W | thread | fastest |
| Local | R/W | thread | not cached → slow; **registers spill here** |
| Shared | R/W | block | on-chip → fast |
| Global | R/W | grid (lifetime: application) | slow |
| Constant | read-only | grid | cached, fast with good reuse |
| Texture | read-only | grid | cached, fast with good reuse |

Declarations: `__shared__` (block scope/lifetime), `__device__` (global), `__constant__`.
Unqualified automatic variables live in registers, **except arrays, which go to local memory**.

### Shared memory and `__syncthreads()`
- Shared memory is extremely fast, user-managed, allocated per block, invisible to other blocks.
- Pattern (1D stencil, radius 3): load `blockDim.x + 2*RADIUS` elements (with halos) from global into
  shared once, compute from shared, write results to global. Each input is otherwise read 7 times.
- **Data race**: without a barrier, thread 15 can read a halo cell before thread 0 has written it.
- `__syncthreads()` synchronizes all threads in a block and prevents **RAW / WAR / WAW** hazards.
  **All threads must reach the barrier; inside conditional code the condition must be uniform across
  the block.**

---

## 5. Week 3 — GPU performance optimizations

### Block scheduling and residency
- **Core CUDA assumption: thread blocks can execute in any order** (no inter-block dependencies).
  The GPU scheduler maps blocks to SMs dynamically, respecting resource requirements; several blocks
  can be resident on one SM, interleaved.
- **Residency is limited by resources.** Worked example: 128 threads/block, 130 × 4 = 520 B shared
  memory/block, 1000 blocks on a 2-SM GPU. A third block does not fit on an SM because
  3 × 520 B > 1.5 KB of shared memory. When a block completes, the next one is mapped into the freed
  execution contexts.
- **Warp** = 32 threads sharing an instruction stream, executing the same instruction at the same
  time. Up to **64 warps** can be resident on an SM.

### Coherent warps (avoid divergence)
- On a branch, the warp runs both paths and **masks the ALU output** of inactive lanes, then resumes
  full speed after reconvergence.
- **Divergence happens only within a warp.** Different blocks or different warps may take
  completely different paths with no penalty.
- Remedies: prefer data-parallel code; replace light branches with **predication** (compute both,
  branchless select) or warp ops (`__ballot_sync` compaction, advanced); **group data** so a warp's
  threads take similar paths (e.g. partition into "> t" and "≤ t").

```cpp
float a = sqrtf(v), b = v * v;
x[i] = (v > t) ? a : b;   // cheaper than a divergent if/else when both sides are light
```

### Coalesced global memory access
- Threads 0..31 of a warp should access **consecutive addresses**. One **128 B** transaction can
  then serve all 32 threads at 4 B each.
- Strided or misaligned accesses cause extra transactions (`in[i * stride]` with stride > 1 breaks
  coalescing). **SoA usually coalesces better than AoS.** Align base pointers; map thread ID
  linearly to element index.

### Shared memory bank conflicts
- Shared memory has **32 banks**, each delivering 4 B/cycle; `bank(addr) = (addr / 4) % 32`, so
  floats are distributed round-robin. Warp size = bank count = 32 by design.
- If every lane hits its own bank, all 32 loads finish in one cycle. **Multiple lanes hitting the
  same bank at different addresses serialize** (a bank conflict).
- Fix: **pad** one dimension to change the modulo mapping. In a transpose, `__shared__ float
  tile[32][33]` (+1 on the fast dimension) makes column reads conflict-free.

### Warp-level primitives
- `__shfl_sync` / `__shfl_down_sync` exchange register values within a warp without shared memory;
  `__ballot_sync` builds warp-wide predicate masks. Use them for fast warp reductions, scans and
  argmax, with **less shared memory and fewer `__syncthreads()`**. Mask `0xffffffff` = all 32 lanes.
  Further reading: NVIDIA blog "Using CUDA Warp-Level Primitives".

```cpp
__inline__ __device__ float warpReduceSum(float val) {
  for (int offset = 16; offset > 0; offset /= 2)
    val += __shfl_down_sync(0xffffffff, val, offset);   // fetch from lane + offset
  return val;                                           // lane 0 holds the warp sum
}
```

---

## 6. Week 4 — OpenMP

### What it is
- A language extension (C, C++, Fortran) providing critical sections, atomics, private variables
  and barriers. Supported by Intel, Microsoft, IBM, HP, GNU and LLVM.
- **Orthogonal to functionality**: if the compiler ignores the pragmas, the code still runs
  single-threaded. One source tree serves both the serial and the parallel build.
- OpenMP **will** split a program into serial and parallel regions, hide stack management, and
  provide synchronization. It **will not** parallelize automatically, **guarantee speedup**, or
  **free you from data races**. Exact behavior depends on the implementation.
- **Remove `printf` before timing**: hidden locks inside `printf` serialize threads.

### Execution and memory model
- **Fork/join**: the master thread spawns a team at each parallel region; the team joins back at
  the end.
- Shared memory: threads communicate through shared variables. **Sharing is syntactic**: a variable
  seen by ≥ 2 threads is shared, one seen by one thread is private. Races are possible; protect with
  synchronization, or change how data is stored so less sync is needed.
- Shared by default: globals and locals declared *before* the region. Private: variables declared
  inside the block, variables in called functions (their own stack), and explicitly private ones.

### Work sharing
- `#pragma omp sections` / `section`: **different tasks on different threads (MIMD)**.
- `#pragma omp parallel for`: **same operation on different data (SIMD)**. It replaces manual
  `omp_get_thread_num()` / `omp_get_num_threads()` index splitting.
- Challenges: **load balancing** (uneven iterations leave threads idle) vs **granularity**
  (per-iteration scheduling can cost more than the work). Coarse chunks lower overhead; there is a
  trade-off between the two.

| `schedule(...)` | Behavior | Pros | Cons |
| --- | --- | --- | --- |
| `static[, chunk]` | Partitioned once up front into contiguous blocks (round-robin if more chunks than threads) | Minimal overhead; preserves locality | Imbalance when work per iteration is irregular |
| `dynamic[, chunk]` | Idle threads grab the next chunk (default chunk = 1) | Good balance for irregular work | Higher overhead, unpredictable order, worse locality |
| `guided[, min]` | Large chunks first, shrinking exponentially down to `min` | Near-dynamic balance with fewer scheduling calls | Less control; still suboptimal for very spiky costs |

### Data scoping
- `private(x)`: a fresh, uninitialized copy per thread, no link to the original (same as declaring
  it inside `{}`).
- `firstprivate(x)`: private copy initialized from the main copy.
- `lastprivate(x)`: the value from the **sequentially last iteration** is copied back.
- **A private loop variable does not prevent a race on shared state.** In the histogram example
  (`bins[b]++` with `b` private), the update to the shared array is still a lost-update race.

### Synchronization

| Construct | Use for |
| --- | --- |
| `#pragma omp atomic` | Updating a single memory location (counter, array element). Cheapest |
| `#pragma omp critical [name]` | Serializing a short block; only contending threads queue; same name = same mutex |
| `omp_lock_t` / `omp_nest_lock_t` | Many independent mutexes, try-lock, nested locking |
| `#pragma omp barrier` | Waiting for all threads. Provides no data protection by itself |
| `single` / `master` | One thread runs the block (any thread / master only) |

Overhead: **atomic < critical ≈ locks**. Work-sharing constructs (`for`, `sections`) end with an
**implicit barrier** unless you add `nowait`.

### Reduction
Updating a shared `sum` atomically every iteration is too expensive. `reduction` gives each thread a
private copy initialized to the operator identity (0, 1, ~0, …) and combines the copies once at the
join. Works with any associative operator (`+ - * | || &`…).

```cpp
float dot_prod(float* a, float* b, int N) {
  float sum = 0.0;
  #pragma omp parallel for reduction(+:sum)
  for (int i = 0; i < N; i++) sum += a[i] * b[i];
  return sum;   // no race, no per-iteration locking, one combine per thread
}
```

### Build and run
`#include <omp.h>`; compile with `-fopenmp` (gcc/g++/gfortran), `-qopenmp` (Intel), `-xopenmp`
(Sun). Environment variables: `OMP_NUM_THREADS=4`, `OMP_DYNAMIC=TRUE`, `OMP_NESTED=TRUE`. Runtime
calls: `omp_set_num_threads()`, `omp_get_thread_num()`.

---

## 7. Week 5 — Compression (data reduction)

### Motivation
- Compression is a branch of information theory: transform data into a shorter bit string with
  (almost) the same information content.
- Scientific data is TB–PB scale (climate, combustion, cosmology), which makes storage and network
  transfer the bottleneck. **Generic ZIP/PNG underperform on floating-point arrays**, so compressors
  tuned for numerical precision are needed. Used for in-situ compression to cut I/O time, inside I/O
  stacks such as HDF5, ADIOS2 and Zarr.

### Lossless vs lossy
- **Lossless** restores the data exactly: LZ77, PNG, BMP, WAV, Zstd, GZIP.
- **Lossy** gives up some fidelity: MP3, JPEG, **SZ**.

| | LZ77 (lossless) | SZ (lossy) |
| --- | --- | --- |
| Target data | Text, integers | Floating-point arrays |
| Error | 0 (exact) | Configurable bound ε |
| Typical ratio | 2–5× | 10–500× |
| Speed | High | Moderate |
| Implementations | DEFLATE, GZIP | SZ, **cuSZ** (GPU), SZ3 |
| Use case | Metadata, logs | Simulation outputs |

### Pipeline building blocks
1. **Prediction / transformation / preprocessing**: reduce correlation and redundancy. Examples:
   DCT/DWT (JPEG/MPEG), linear predictors (PNG filters, SZ), motion compensation, LZ77 dictionary
   matching ("copy from history"), color-space conversion, blocking/tiling for locality and random
   access.
2. **Quantization (lossy only; the *only* inherently lossy step)**: map values to fewer levels.
   Rate control / rate–distortion optimization picks the quantization to hit a bitrate or error
   target. It produces many small or zero symbols that compress extremely well. Used in JPEG quant
   tables, SZ error-bounded binning, and video QPs.
3. **Entropy coding** (lossless tail stage): Huffman, arithmetic, ANS, often with RLE. Depends on an
   accurate symbol-probability model.
4. **Bitstream and metadata**: headers, codebooks and parameters needed to decode reproducibly.

### Codes and evaluation
- Code taxonomy: block-block (ASCII), variable-variable (arithmetic), block-variable (Huffman),
  variable-block (RLE).
- Evaluation: algorithm complexity (running time) and amount of compression.
- **Compression ratio** = average message length / average codeword length (worked example
  5 / 2.14 = 2.34).
- **Shannon entropy** H = −Σ p log₂ p is the minimum average bits per symbol (p = 0.4/0.6 gives
  0.97 bits).

### Algorithms
- **RLE**: replace runs with a flag + count (`abcccccccccdeffffggg` 20 B → `abc!9def!4ggg` 13 B).
- **Huffman**: sort symbols by probability, repeatedly join the two smallest nodes into a binary
  tree, label branches 0/1. The most frequent symbol gets the shortest code (P(B) = 0.51 → `1`).
- **LZ77**: an adaptive dictionary, so none needs to be stored. A sliding window is split into a
  search buffer (already encoded) and a lookahead buffer. Emit `(offset, length, next char)` for the
  longest match (≥ 2). Good compression at the cost of speed. Example: 16 chars → 6 triples ≈ 12 B.
  The decoder rebuilds the data from the triples alone, extrapolating past the window edge.
- **SZ (error-bounded lossy)**, worked example:
  - absolute error bound ε = 0.02 → bin width **Δ = 2ε** = 0.04;
  - predictor p[t] = x[t−1] (previous sample);
  - residual r = x − p, quantization code **k = round(r / Δ)**;
  - **predictable if |k| ≤ R** (R = 3); otherwise the sample takes the **exception path** and is
    stored separately (here the jumps 1.02 → 1.50 and 1.51 → 1.03 gave k = ±12);
  - reconstruction x′ = p + kΔ, with |x′ − x| ≤ ε on every predictable sample (≤ 0.02 in the
    table).

---

## 8. Applying the course to this project (interpretation, not decisions)

These are candidate applications of course principles to the cosine-similarity benchmark. CLAUDE.md
and the spec remain authoritative. Items touching kernels, layout or flags still go through the
task and experiment-rollback workflows.

**Status under spec v2 (2026-10-04).** The subsections below were written against spec v1 and are
kept as written. What became of each:

- *Already embodied in the spec design*: still true, but of one arm only, `gpu_tree`, which keeps
  v1's design as an ablation row. The measured kernel, `gpu_warp`, uses coalesced warp-wide loads
  and registers, with no shared memory and no barrier.
- *Course-motivated experiments*: the warp-shuffle reduction is no longer an experiment; it is
  `gpu_warp`'s reduction. The `__constant__` query remains an idea for `docs/experiments/`.
- *OpenMP CPU arm*: adopted as `cpu_simd_omp`, in the shape recommended here (parallel over
  candidates, static schedule), with an inner `simd reduction`.
- *Data reduction*: adopted as spec v2 §22. The error-bounded 8-bit quantizer is the arm; FP16 is
  the fallback if the 8-bit bound proves too loose; lossless coding is the offline negative control.
- *GPU-aware MPI multi-node*: still the final. `gpu_shard` on four GPUs of one node stages it.
- *Report*: LaTeX IEEEtran under `docs/paper/midterm/`.
- Wherever those subsections say "CPU serial", `kRelTolerance` or "two crossovers", read
  `cpu_oracle` (the FP64 reference), the derived tolerance and error-bound check of spec v2 §18, and
  the three scopes of §15.

The week-by-week mapping the project settled on (one taught technique per week, each tied to an
experiment or table) is motion M8 of `docs/research/2026-10-04_midterm_debate/40_verdict.md`.

### Already embodied in the spec design (keep it that way)
- **Indexing and guards (W2).** `candidateID = blockIdx.x / 6`, `chunkID = blockIdx.x % 6`,
  `dim = chunkID * 256 + threadIdx.x`. Widen to `(size_t)candidateID * DIMS` before multiplying.
  1,536 = 6 × 256 exactly, so no tail guard is needed for `dim`, but out-of-range threads in any
  future geometry must contribute `0.0f` rather than return before a barrier.
- **Coalescing (W3).** Candidates are stored contiguously, candidate-major (spec §13.2). A warp's 32
  consecutive `threadIdx.x` read 32 consecutive floats = one 128 B transaction. The query read is
  coalesced the same way. Never switch to a dimension-major layout without an experiment.
- **Shared memory + barriers (W2).** `sharedDot[256]`, `sharedNorm[256]` = 2 KiB per block. Load,
  `__syncthreads()`, then 8 halving stages with **a barrier after every stage, outside the
  `if (tid < s)` branch** (the uniform-condition rule).
- **Bank conflicts (W3).** Sequential-addressing halving (`s = 128, 64, …`; `tid` reads
  `[tid]` and `[tid + s]`) gives consecutive lanes consecutive words, which is conflict-free.
  Interleaved addressing (`tid * 2 * s`) would cause conflicts; avoid it.
- **Divergence (W3).** In the tree, `if (tid < s)` keeps whole warps active or inactive while
  s ≥ 32. Only the last 5 stages (s = 16 … 1) diverge within warp 0. That is the opening the warp
  shuffle exploits.
- **Why two kernels (W3).** Blocks run in any order with no inter-block sync, so combining the 6
  partials per candidate needs a second kernel (spec §9). This is the course's core scheduling
  assumption, and the report should say so explicitly.
- **Occupancy (W3).** 256 threads = 8 warps and 2 KiB smem per block. The H100 smem budget allows
  many resident blocks, so residency is bounded by threads/warps per SM, not shared memory. This is
  worth one sentence in the report using the course's residency example.
- **Host/device flow (W2).** The H2D → kernels → D2H flow is exactly what the end-to-end
  crossover measures; PCIe is the cost the course's processing-flow slide highlights.

### Course-motivated experiments (post-v1, go in `docs/experiments/`)
- **Warp-shuffle tail (W3).** Run shared-memory stages down to 32 values, then `warpReduceSum` for
  the last 5. This saves 5 barriers and some shared traffic per block.
- **`__constant__` query (W2).** The query is read-only, grid-wide and re-read by every candidate:
  the "cached, fast with good reuse" case. One caveat for the experiment: constant cache broadcasts
  best when all lanes read the *same* address, but here lanes read different dims.
- **Predication audit (W3).** Keep the kernels branch-light; no data-dependent branches in the hot
  path.

### OpenMP CPU arm (final-project requirement; needs a spec revision)
- Natural shape: `#pragma omp parallel for schedule(static)` **over candidates**. Every candidate
  costs exactly 1,536 multiply-adds, so static scheduling is balanced and preserves locality;
  dynamic or guided would add overhead for nothing. Each iteration writes its own `scores[c]`, so
  there is no shared write and no race.
- The alternative, `reduction(+:dot, norm)` over dimensions inside one candidate, is the course's
  dot-product example. It is a worse fit here (1,536 elements is too little work per fork/join);
  mention it in the report as the rejected design.
- Must stay a *new* arm. CPU serial remains the trust anchor. Same input buffer from `main.cpp`,
  same `$(NVCC)` flags plus `-Xcompiler -fopenmp`, `OMP_NUM_THREADS` recorded in the CSV and run
  header, warmup + median like every other arm. No `printf` in the timed region.
- OpenMP's `reduction` sums in a different order, so validate against CPU serial with the existing
  `kRelTolerance` / `kAbsTolerance`, never bit-for-bit.

### Data reduction (midterm requirement; needs a spec revision)
- The spec's own §1 framing applies directly: production re-ranking sits *after* a first pass over
  **compressed** vectors. Reducing the candidate payload attacks the measured PCIe cost (the gap
  between the two crossovers).
- Course-aligned options, cheapest first:
  - **FP16 / BF16 storage**: 2× reduction, a simple form of quantization;
  - **int8 scalar quantization** with a per-vector scale: 4×, the SZ "quantization" stage;
  - **error-bounded quantization in the SZ style**: Δ chosen from a target ε on the *score* error;
  - **lossless (cuSZ / nvCOMP) on the H2D stream**: likely poor on near-random float embeddings,
    per the course's "generic compressors underperform on floats". That makes it a good negative
    result to report.
- Metrics the course expects: **compression ratio**, compression/decompression time, and
  **error vs ratio** (here: score error and top-K agreement against the FP32 CPU reference). Any
  lossy arm needs its own documented tolerance; it cannot pass under the FP32 `kRelTolerance`.

### GPU-aware MPI multi-node (final-project requirement; conflicts with spec §20)
- Natural decomposition: shard **candidates** across ranks (one GPU per rank). The query is
  broadcast (`MPI_Bcast`). Each rank scores its shard with the existing two kernels, then results
  are collected (`MPI_Gather` of scores, or a top-K reduce). This is distributed memory with
  collective communication (W1).
- GPU-aware MPI passes device pointers straight to MPI calls (no staging through host). NCCL is the
  GPU-native collective alternative. On JARVIS, check which MPI modules are CUDA-aware before
  designing (`docs/jarvis/`).
- The multi-node story only pays off at large N. This is where the 2026-09-29 scale-up decisions
  (N up to 10⁷, 61.4 GB resident) matter: spec v1's N ≤ 100,000 fits one GPU easily.
- Multi-node runs are 👤 user-submitted `sbatch` jobs, like every other timed run.

### Report (IEEE format)
- Required sections map onto the existing pipeline: Introduction/Background (spec §1–§4), Design
  (§5–§12 plus the W3 reasoning above), Experiments (CSV-derived figures only), Related Work (the
  presented and reviewed papers are a natural source).
- The midterm demo is "code explanation + results demonstration". Keep the kernels readable enough
  to walk through on a slide.
