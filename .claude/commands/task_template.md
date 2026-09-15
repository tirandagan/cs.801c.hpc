# AI Task Template

> **Instructions:** This template helps you create comprehensive task documents for AI-driven development of the CUDA vector similarity benchmark. Fill out each section thoroughly to ensure the AI agent has all necessary context and can execute the task systematically. This template covers C++/CUDA work (`src/`, `include/`, `Makefile`); for Python work in `analysis/`, use `python_task_template.md`.

---

## 🎯 TASK COMPLEXITY TRIAGE - READ THIS FIRST

**Choose your task complexity and ONLY fill out the appropriate sections:**

### 🟢 **SIMPLE TASK** (Use sections 1,4,10,11 only - ~150 lines)

**Examples:** Adding a CLI flag, fixing an off-by-one in a bounds guard, adjusting a CSV column name, a Makefile flag tweak, correcting console formatting
**Sections to use:** Task Overview, Problem Definition, Code Changes Overview, Implementation Plan (includes Task Completion Tracking)
**Skip:** Strategic analysis, project analysis, memory design, impact analysis

### 🟡 **STANDARD TASK** (Use sections 1,2,3,4,6,10,11 plus 7/8/9 where relevant - ~400 lines)

**Examples:** A new kernel variant (e.g., the pre-normalized dot-product kernel from spec §19), adding a new timing split, extending the sweep or crossover outputs (spec §15), a new validation mode, new CSV columns consumed by `analysis/`
**Sections to use:** Full analysis but skip the deepest sections
**Skip:** Deep second-order impact analysis unless timings, output schema, or the report are affected

### 🔴 **COMPLEX TASK** (Use all 18 sections - ~600+ lines)

**Examples:** Changing the reduction strategy across both kernels, changing the candidate data layout (touches data generation, all three implementations, validation, and `analysis/`), restructuring the timing harness

### 🚀 **QUICK-START TEMPLATE** (For 80% of tasks)

```markdown
## Problem

[1-2 sentences describing what's broken/missing]

## Solution

[1-2 sentences describing the fix]

## Implementation

- [ ] **Task 1:** [Specific action]
  - Files: [src/file.cu or include/file.h]
  - Details: [What to change]
- [ ] **Task 2:** [Specific action]
  - Files: [path/to/file]
  - Details: [What to change]

## Files to Modify

- `src/file.cu` - [What changes]

## Verification

- [ ] `make` compiles cleanly (same flags for all targets)
- [ ] Quick `--validate` run passes (parity within 1e-5 relative of the CPU reference)

**Time Estimate:** [X minutes/hours]
```

**👉 For simple tasks, USE THE QUICK-START TEMPLATE ABOVE and skip the rest!**

**⚠️ EXCEPTION:** If even a "simple" change is performance-altering (kernel logic, launch geometry, memory layout, compile flags, or the timing harness), the Experiment Rollback-Plan Protocol in section 7 still applies - baseline snapshot and revert plan BEFORE the change.

---

## 1. Task Overview

### Task Title
<!-- Provide a clear, specific title for this task -->
**Title:** [Brief, descriptive title of what you're building/fixing]

### Goal Statement
<!-- One paragraph describing the high-level objective -->
**Goal:** [Clear statement of what you want to achieve and why it matters]

---

## 2. Strategic Analysis & Solution Options

### When to Use Strategic Analysis
<!-- 
AI Agent: Use your judgement to determine when strategic analysis is needed vs direct implementation.

**✅ CONDUCT STRATEGIC ANALYSIS WHEN:**
- Multiple viable technical approaches exist (e.g., second reduction kernel vs atomics, shared-memory tree vs warp-level primitives)
- Trade-offs between different solutions are significant
- User requirements could be met through different benchmark designs or output formats
- Design decisions will impact future experiments or the report
- Implementation approach affects timing comparability, numerical accuracy, or maintainability significantly
- Change touches multiple translation units or has broad impact (kernels + harness + analysis)
- User has expressed uncertainty about the best approach

**❌ SKIP STRATEGIC ANALYSIS WHEN:**
- Only one obvious technical solution exists
- It's a straightforward bug fix or minor enhancement 
- The implementation pattern is clearly established in the codebase or the spec
- Change is small and isolated with minimal impact
- User has already specified the exact approach they want

**DEFAULT BEHAVIOR:** When in doubt, provide strategic analysis. It's better to over-communicate than to assume.
-->

### Problem Context
<!-- Restate the problem and why it needs strategic consideration -->
[Explain the problem and why multiple solutions should be considered - what makes this decision important?]

### Solution Options Analysis

#### Option 1: [Solution Name]
**Approach:** [Brief description of this solution approach]

**Pros:**
- ✅ [Advantage 1 - specific benefit]
- ✅ [Advantage 2 - quantified when possible, e.g., expected kernel-time or transfer-volume effect]
- ✅ [Advantage 3 - why this is better]

**Cons:**
- ❌ [Disadvantage 1 - specific limitation]
- ❌ [Disadvantage 2 - trade-off or cost]
- ❌ [Disadvantage 3 - risk or complexity]

**Implementation Complexity:** [Low/Medium/High] - [Brief justification]
**Risk Level:** [Low/Medium/High] - [Primary risk factors]

#### Option 2: [Solution Name]
**Approach:** [Brief description of this solution approach]

**Pros:**
- ✅ [Advantage 1]
- ✅ [Advantage 2]
- ✅ [Advantage 3]

**Cons:**
- ❌ [Disadvantage 1]
- ❌ [Disadvantage 2]
- ❌ [Disadvantage 3]

**Implementation Complexity:** [Low/Medium/High] - [Brief justification]
**Risk Level:** [Low/Medium/High] - [Primary risk factors]

#### Option 3: [Solution Name] (if applicable)
**Approach:** [Brief description of this solution approach]

**Pros:**
- ✅ [Advantage 1]
- ✅ [Advantage 2]

**Cons:**
- ❌ [Disadvantage 1]
- ❌ [Disadvantage 2]

**Implementation Complexity:** [Low/Medium/High] - [Brief justification]
**Risk Level:** [Low/Medium/High] - [Primary risk factors]

### Recommendation & Rationale

**🎯 RECOMMENDED SOLUTION:** Option [X] - [Solution Name]

**Why this is the best choice:**
1. **[Primary reason]** - [Specific justification]
2. **[Secondary reason]** - [Supporting evidence]
3. **[Additional reason]** - [Long-term considerations]

**Key Decision Factors:**
- **Performance Impact:** [How this affects kernel time, transfer time, and the CPU-serial vs GPU-serial vs GPU-parallel speedup story]
- **Measurement Integrity:** [Whether timings stay comparable across implementations and against previously recorded runs]
- **Numerical Accuracy:** [Effect on parity with the CPU reference within the 1e-5 relative tolerance]
- **Maintainability:** [How this affects future experiments and the codebase]
- **Scope Fit:** [Stays within spec §20 scope - no HNSW, no multi-GPU, no application creep]

**Alternative Consideration:**
[If there's a close second choice, explain why it wasn't selected and under what circumstances it might be preferred]

### Decision Request

**👤 USER DECISION REQUIRED:**
Based on this analysis, do you want to proceed with the recommended solution (Option [X]), or would you prefer a different approach? 

**Questions for you to consider:**
- Does the recommended solution align with your priorities?
- Are there any constraints or preferences I should factor in?
- Do you have a different timeline or complexity preference?

**Next Steps:**
Once you approve the strategic direction, I'll update the implementation plan and present you with next step options.

---

## 3. Project Analysis & Current State

### Technology & Architecture
<!-- 
AI Agent: Analyze the project to fill this out.
- Check `Makefile` for build targets, NVCCFLAGS, and the `ARCH=sm_XX` setting.
- Check `nvcc --version` availability (the GPU toolchain lives on the remote Linux machine - local macOS has no CUDA).
- Check `src/` for the three implementations (`cpu_serial.cpp`, `gpu_serial.cu`, `gpu_parallel.cu`) and `main.cpp`.
- Check `include/` for existing headers (`cuda_utils.h`, `timing.h`, `data_gen.h`, `validation.h`).
- Check `analysis/` for the uv project that consumes `results/*.csv`.
- Check `results/` for the current CSV schema.
- Check `ai_docs/prep/system_architecture.md` and `ai_docs/prep/roadmap.md` for the intended design, if present.
- If the project is not yet scaffolded (no `src/`, no `Makefile`), record that as the current state - it is a normal state early in this project.
-->
- **Toolchain & Versions:** [e.g., CUDA Toolkit 12.x (`nvcc`) on the remote GPU machine, g++ host compiler, GNU Make]
- **Language:** [e.g., C++17 host code, CUDA C++ device code]
- **Build System:** [e.g., Makefile with `NVCCFLAGS = -O3 -arch=$(ARCH)`; binaries in `bin/` (default `vecsim`, or as chosen in `ai_docs/prep/project_name.md`)]
- **GPU Target:** [e.g., `ARCH=sm_86` per Makefile; confirm against `nvidia-smi` on the GPU machine]
- **Key Architectural Patterns:** [e.g., three interchangeable implementations behind common launcher functions; two-kernel reduction (block-level shared-memory tree, then cross-block); seeded data generation shared by all implementations; CSV results consumed by `analysis/`]
- **Relevant Existing Headers:** [e.g., `include/cuda_utils.h` for the `CUDA_CHECK` macro, `include/timing.h` for cudaEvent wrappers]

### Current State
<!-- Describe what exists today based on actual analysis -->
[Describe the current situation, existing code, and what's working/not working - based on actual file analysis, not assumptions. "Not yet scaffolded" is a valid current state.]

### Existing Utilities Analysis
<!-- 
AI Agent: MANDATORY - Analyze existing helpers before planning any new ones. Reuse before writing new.
- Check include/timing.h for host wall-clock timers and cudaEvent wrappers
- Check include/cuda_utils.h for CUDA_CHECK and kernel-launch error-checking helpers
- Check include/data_gen.h for seeded query/candidate generation
- Check include/validation.h for tolerance-comparison helpers
- Check src/main.cpp for existing console and CSV reporting code
-->
- **Timing helpers (`timing.h`):** [What exists - host monotonic timer, cudaEvent pair wrapper, which measurements they already support (H2D / kernel 1 / kernel 2 / D2H / end-to-end)]
- **Error checking (`cuda_utils.h`):** [`CUDA_CHECK` macro behavior, kernel-launch check helpers (`cudaGetLastError` + `cudaDeviceSynchronize`)]
- **Data generation (`data_gen.h`):** [Seeded generation of the 1,536-dim query and N candidates (sweep §15); where the seed is set]
- **Validation (`validation.h`):** [Tolerance comparison against the CPU reference; current tolerance value]
- **Reporting/CSV code:** [Where console tables and `results/*.csv` rows are written; the single-writer function if one exists]

**🔍 Utility Coverage Analysis:**
- What timing capability is already available vs. what this task actually needs to add?
- Is data generation already seeded and shared, or does any implementation generate its own inputs?
- Which validation helpers exist - can parity checking be reused instead of rewritten?
- Are there gaps where a needed helper doesn't exist but clearly belongs in `include/`?
- Does any translation unit duplicate a helper that already lives in `include/`?

## 4. Context & Problem Definition

### Problem Statement
<!-- What specific problem are you solving? -->
[Detailed explanation of the problem, including pain points, impact on the benchmark's credibility or usability, and why this needs to be solved now]

### Success Criteria
<!-- How will you know this is complete and successful? -->
- [ ] [Specific, measurable outcome 1 - e.g., all three implementations agree within 1e-5 relative]
- [ ] [Specific, measurable outcome 2 - e.g., CSV gains kernel2_ms column and analysis scripts parse it]
- [ ] [Specific, measurable outcome 3]

---

## 5. Development Mode Context

### Development Mode Context
- **🚨 IMPORTANT: This is an academic benchmark in active development**
- **No backwards compatibility concerns** - feel free to make breaking changes
- **Old timing data is regenerable** - `results/` CSVs can be wiped and re-measured (snapshot a baseline into `ai_docs/experiments/` first whenever a comparison matters)
- **Users are the student and instructor** - not production users requiring careful migration
- **Priority: Measurement correctness and clarity** over feature breadth
- **Aggressive refactoring allowed** - delete/recreate translation units as needed

---

## 6. Technical Requirements

### Functional Requirements
<!-- What should the system do? -->
- [Requirement 1: The benchmark can... e.g., run all three implementations on identical seeded data at each sweep point N ∈ {100, 1,000, 10,000, 100,000} (spec §15)]
- [Requirement 2: The binary will... e.g., report H2D / kernel 1 / kernel 2 / D2H / end-to-end times separately for GPU tests, plus the transfer fraction, at each N (spec §17)]
- [Requirement 3: When X happens, then Y... e.g., when `--validate` is passed, only parity is checked and no timings are recorded]

### Non-Functional Requirements
<!-- Performance, accuracy, reproducibility, etc. -->
- **Performance Measurement:** [Warmup run(s) before timing, at least 5 timed repetitions reported as median (spec §17 - single-run GPU timings at small N are dominated by launch jitter), CUDA events for kernel time, host monotonic clock for end-to-end]
- **Numerical Accuracy:** [All three implementations within 1e-5 relative of the CPU reference at every sweep point tested (spec §18); tolerance documented before performance claims are made]
- **Reproducibility:** [Fixed seed for data generation, identical inputs across implementations, GPU/driver/flags recorded with results]
- **Output Readability:** Console output must use aligned columns and explicit units (ms), with summary statistics after per-run lines
- **CSV Machine-Readability:** Stable header, one row per timed run, plain numeric fields (no units embedded), deterministic column order
- **Compatibility:** [Builds via Makefile with configurable `ARCH=sm_XX`; runs on the remote Linux GPU machine or cluster]

### Technical Constraints
<!-- What limitations exist? -->
- [Constraint 1: The CPU serial implementation is the correctness reference - keep it simple and untouched unless the task is about it]
- [Constraint 2: Cannot change seeded input data between implementations - one generation path for all three]
- [Constraint 3: Must keep `results/*.csv` parseable by `analysis/` scripts, or update those scripts in the same task]

---

## 7. Data & Memory Design

### Host/Device Data Layout
<!-- The concrete layouts on both sides. Candidates are stored contiguously row-major (spec §13.2) for coalesced reads. -->
```cpp
// Host-side layout (contiguous, row-major) - sizes scale with the runtime sweep N (spec §15.1)
// h_query:      DIMS floats                       = 1,536 × 4 B = 6 KiB (fixed across the sweep)
// h_candidates: N × DIMS floats                   = 600 KiB at N=100 ... 586 MiB at N=100,000
//   candidate j, dimension i  ->  h_candidates[j * DIMS + i]

// Device-side buffers (gpu_parallel)
// d_query:       DIMS floats                      (global memory)
// d_candidates:  N × DIMS floats                  (contiguous - warps read adjacent elements, coalesced)
// d_partialDot:  6N floats                        (600 at baseline; kernel 1 output, kernel 2 input - spec §13.5)
// d_partialNorm: 6N floats                        (600 at baseline)
// d_scores:      N floats                         (final cosine similarities; 100 at baseline)

// Per-block shared memory (kernel 1) - spec §13.4
// __shared__ float sharedDot[THREADS_PER_BLOCK];   // 256 × 4 B = 1 KiB
// __shared__ float sharedNorm[THREADS_PER_BLOCK];  // 256 × 4 B = 1 KiB  -> 2 KiB per block
```

### Allocation Ownership Table
<!-- Every buffer gets exactly one owner. Every cudaMalloc row must name its cudaFree location. -->

| Buffer | Size | Memory | Allocated by | Freed by | Notes |
|---|---|---|---|---|---|
| `h_query` | 6 KiB | host | [e.g., `main.cpp` via `data_gen.h`] | [`main.cpp`] | Same seeded data for all three implementations |
| `h_candidates` | N × 6 KiB (600 KiB @ N=100 → 586 MiB @ N=100k) | host | [`main.cpp` via `data_gen.h`] | [`main.cpp`] | Contiguous row-major; sized from runtime N |
| `d_query` | 6 KiB | device (global) | [e.g., `run_gpu_parallel()`] | [same function, every exit path] | |
| `d_candidates` | N × 6 KiB (600 KiB @ N=100 → 586 MiB @ N=100k) | device (global) | [...] | [...] | |
| `d_partialDot` / `d_partialNorm` | 2 × 6N × 4 B (2 × 2.4 KB @ N=100) | device (global) | [...] | [...] | Kernel 1 → kernel 2 handoff (spec §13.5) |
| `d_scores` | N × 4 B (400 B @ N=100) | device (global) | [...] | [...] | Copied back to host after kernel 2 |

### Transfer Plan
<!-- What moves, when, and under which timer (spec §17 requires separate H2D / kernel-1 / kernel-2 / D2H measurements plus transfer fraction) -->
- [ ] **H2D (timed as `h2d_ms`):** query (6 KiB) + candidates copied once before kernel launches - volume scales linearly with N (600 KiB at N=100, 586 MiB at N=100,000)
- [ ] **Kernel 1 (timed as `kernel1_ms`, cudaEvent pair):** element products + block-level reduction → 6N partial dots + 6N partial norms in global memory
- [ ] **Kernel 2 (timed as `kernel2_ms`, cudaEvent pair):** cross-block reduction of 6 partials per candidate + final cosine → N scores
- [ ] **D2H (timed as `d2h_ms`):** N scores (400 B at baseline) copied back
- [ ] **End-to-end (`total_ms`):** host monotonic clock around the whole sequence
- [ ] **Transfer fraction (spec §17):** (h2d_ms + d2h_ms) / total_ms recorded at each N - the crossover analysis (spec §15.2) depends on it
- [ ] **Sweep scaling (spec §15.1):** every allocation and grid computation derives from the runtime N ∈ {100, 1,000, 10,000, 100,000} - never a compiled-in 100; check the 586 MiB N=100k candidate footprint against available device memory before launch
- [ ] **Query norm:** computed once and reused (spec §11) - document where it's computed and whether it's inside the timed region

### 🚨 MANDATORY: Experiment Rollback-Plan Protocol
**CRITICAL REQUIREMENT:** Before ANY performance-altering change (kernel logic, launch geometry, memory layout, compile flags, timing harness), you MUST create the corresponding rollback plan following the `experiment_rollback_plan.md` template process:

- [ ] **Step 1: Classify the Change** - Confirm whether this task alters performance characteristics or measurement methodology
- [ ] **Step 2: Snapshot Baseline Timings** - Capture the most recent trusted benchmark output (`results/*.csv`) - or ask the user to produce one - and copy it into `ai_docs/experiments/[NNN_experiment]/baseline.csv`
- [ ] **Step 3: Create Experiment Journal Entry** - Create `ai_docs/experiments/[NNN_experiment]/` with the hypothesis, the exact planned change, and the machine/GPU/driver used for the baseline
- [ ] **Step 4: Write the Revert Plan** - Record the exact rollback method (git commit hash to revert to, or saved copies of the files being modified) in the journal entry
- [ ] **Step 5: Verify Plan Completeness** - Confirm the baseline CSV, hypothesis, and revert method are all recorded and that the revert method actually restores the pre-change state
- [ ] **Step 6: Apply the Change** - Only after the rollback plan exists, modify the code

**🛑 NEVER modify kernels, launch geometry, memory layout, compile flags, or the timing harness without first creating the rollback plan!**

---

## 8. Kernel & Host Code Design

### Code Placement - CRITICAL ARCHITECTURE RULES

**🚨 MANDATORY: Follow these rules strictly:**

#### **DEVICE KERNELS** → `src/[implementation].cu`
- [ ] **Kernel definitions** (`__global__`, `__device__`) live only in `.cu` translation units compiled by nvcc
- [ ] Examples: first-stage cosine kernel and cross-block reduction kernel in `gpu_parallel.cu`; the intentionally naive single-thread kernel in `gpu_serial.cu`
- [ ] Every launch followed by `cudaGetLastError()` + `cudaDeviceSynchronize()` checks via `cuda_utils.h`
- [ ] **What qualifies as device code**: kernels, `<<< >>>` launches, `__shared__` declarations, device-only helpers

#### **HOST ORCHESTRATION** → per-implementation translation units + `main.cpp`
- [ ] **Implementation-specific host code** (allocation, transfers, timing, kernel sequencing) stays in that implementation's translation unit behind a launcher function
- [ ] Example: `run_gpu_parallel(...)` in `src/gpu_parallel.cu`, declared host-safe in `include/gpu_parallel.h`
- [ ] **Shared host utilities** (timing, data generation, validation, CSV writing) go in `src/` with declarations in `include/`
- [ ] Keep `main.cpp` thin - argument parsing, calling the three launchers, ranking, reporting

#### **HEADERS** → `include/[name].h` - **ONLY WHEN SHARED**
🛑 **Only add to `include/` for these specific cases:**
- [ ] **Declarations used by 2+ translation units** - launcher functions, shared result structs
- [ ] **Macros used everywhere** - `CUDA_CHECK` in `cuda_utils.h`
- [ ] **Geometry constants shared by all implementations** - `DIMS = 1536`, `THREADS_PER_BLOCK = 256`, `BLOCKS_PER_CANDIDATE = 6`; the candidate count N is a **runtime parameter** swept per spec §15, never a hard-coded 100

❌ **DO NOT put in headers:**
- [ ] ❌ Single-use helpers (keep them `static` in their translation unit)
- [ ] ❌ Kernel definitions (headers carry host-safe declarations, not `__global__` bodies)
- [ ] ❌ CUDA-only constructs without `#ifdef __CUDACC__` guards when the header is included by `.cpp` files

#### **ANALYSIS SCRIPTS** → `analysis/*.py`
- [ ] Post-processing (statistics, plots, tables from `results/*.csv`) belongs in Python, never in the C++ binary
- [ ] For any `analysis/` work, use `python_task_template.md`

#### **PROFESSIONAL NAMING (Directory-Based Separation):**
- `src/[implementation].cu|.cpp` - one translation unit per benchmark implementation
- `include/[name].h` - shared declarations, macros, geometry constants
- `analysis/[script].py` - post-processing only
- Example: `src/gpu_parallel.cu` + `include/gpu_parallel.h` (main.cpp never sees CUDA syntax)

#### **DECISION FLOWCHART - "Where should this code go?"**

```
📝 What are you building?
│
├─ ⚡ Runs on the GPU? (__global__ / __device__ / <<< >>> launches)
│  └─ ✅ Device kernel in `src/[implementation].cu` (gpu_serial.cu or gpu_parallel.cu)
│
├─ 🧮 Host-side compute or orchestration? (allocation, transfers, timing, ranking)
│  ├─ Specific to one implementation?
│  │  └─ ✅ Host code inside that implementation's translation unit, behind its launcher
│  └─ Shared by 2+ implementations? (timing, data generation, validation, CSV writing)
│     └─ ✅ Host utility in `src/` with its declaration in `include/[utility].h`
│
├─ 📄 Declaration, macro, or constant used by 2+ translation units?
│  └─ ✅ Header in `include/` - host-safe, or `#ifdef __CUDACC__`-guarded
│
└─ 📊 Post-processing of results? (stats, plots, tables from results/*.csv)
   └─ ✅ Python script in `analysis/` - NEVER in the C++ binary (use python_task_template.md)
```

### Kernel Changes
<!-- New or modified kernels with their launch configurations -->
- [ ] **`[firstStageKernel]`** - [element products + block-level shared-memory tree reduction; launch: 6N blocks × 256 threads (600 blocks at the N=100 baseline, 600,000 at N=100k - spec §5, §15.1); mapping: `candidateID = blockIdx.x / 6`, `chunkID = blockIdx.x % 6`, `dim = chunkID * 256 + threadIdx.x`]
- [ ] **`[secondStageKernel]`** - [cross-block reduction of 6 partial dots + 6 partial norms per candidate, final cosine (spec §10); document the chosen launch shape, e.g., one thread per candidate covering all N]
- [ ] **`[gpuSerialKernel]`** - [1 block × 1 thread looping N × 1,536 - intentionally naive (spec §14); do NOT "optimize" it, its poorness is the point. If impractically slow at large sweep N, it may be capped at the largest N where it completes in reasonable time - any cap MUST be documented in the results (spec §15.1)]

### Host-Side Changes
<!-- Allocation, transfer, timing, and reporting work -->
- [ ] **Allocation & transfers** - [cudaMalloc/cudaMemcpy sequence per the section 7 ownership table]
- [ ] **Timing harness** - [cudaEvent pairs around each kernel; host monotonic clock for end-to-end; warmup runs excluded from stats]
- [ ] **Ranking & reporting** - [sort the N scores descending; write CSV rows through the single writer]

### Benchmark Comparability Requirements
<!-- The cross-implementation contract that makes the numbers mean something -->
**🚨 MANDATORY: Identical inputs, identical flags**
- All three implementations consume the same seeded query/candidate data through one generation path (`data_gen.h`) at each sweep point N
- All three compile with the same `-O3` and the same `-arch=sm_XX`
- Any timing-harness change applies to all three implementations in the same task
- The comparisons/second, speedup, and crossover metrics (spec §15.2) are computed the same way for every implementation at every N

---

## 9. CLI & Output Changes

### New CLI Flags
<!-- Flags to add to the benchmark binary (default `vecsim`, or as chosen in ai_docs/prep/project_name.md) -->
- [ ] **`--validate`** - [Correctness-only mode: run all three implementations once, report parity vs the CPU reference, record no timings]
- [ ] **`--n LIST`** - [Candidate count(s) to run, e.g., `--n 100` or `--n 100,1000,10000,100000`; default is the full sweep (spec §15)]
- [ ] **`--reps R`** - [Number of timed repetitions per sweep point, default ≥ 5, reported as median (spec §17)]
- [ ] **`--seed S`** - [Data-generation seed, default documented]
- [ ] **`--csv PATH`** - [Where the results CSV is written, default under `results/`]

**Flag Requirements:**
- Parse flags in `main.cpp`; document defaults in `--help` output
- Echo every effective flag value in the run header so recorded CSVs are attributable
- Unknown flags fail fast with a clear message - no silent ignoring

### Console Output Changes
<!-- What humans see. Keep it honest and readable. -->
```
Example target format (illustrative numbers):

GPU: [name]  arch: sm_86  seed: 42  reps: 5  dims: 1536  N: 100 (sweep point 1 of 4)

Implementation    Total (ms)   Comparisons/s   Speedup vs CPU   Speedup vs GPU serial
CPU serial             2.184          45,788            1.00x                   18.91x
GPU serial            41.302           2,421            0.05x                    1.00x
GPU parallel           0.513         194,932            4.26x                   80.51x

GPU parallel split (ms): H2D 0.412 | kernel1 0.058 | kernel2 0.011 | D2H 0.032
Validation: max relative diff vs CPU reference = 1.2e-06  (tolerance 1e-05)  PASS
```

**Output Requirements:**
- **Readability:** aligned columns, explicit units (ms), thousands separators for rates, summary statistics (mean/median/stddev) after per-run lines
- **Attribution:** GPU name, arch, seed, reps printed at the top of every run
- **CSV Machine-Readability:** stable header row, one row per timed run per implementation, plain numeric fields (no units, no `%`, no thousands separators inside values), `0.000` in non-applicable columns (e.g., `h2d_ms` for `cpu_serial`) per the documented convention in `05_generate_cli_and_functionality.md`, deterministic column order

### CSV Schema Changes
<!-- The machine-readable contract consumed by analysis/ -->
```csv
impl,candidates,run,h2d_ms,kernel1_ms,kernel2_ms,d2h_ms,total_ms,checksum
cpu_serial,100,1,0.000000,0.000000,0.000000,0.000000,2.184000,48.317440
gpu_parallel,100,1,0.412000,0.058000,0.011000,0.032000,0.513000,48.317441
```
- Canonical contract from `05_generate_cli_and_functionality.md`: one row per timed run per implementation **per sweep point N** (warmups never written); `cpu_serial` carries `0.000` in the device-side columns and `gpu_serial`'s single kernel is recorded in `kernel1_ms` with `kernel2_ms` = `0.000`; `checksum` is the sum of all N similarity scores, a cheap cross-implementation sanity value
- `analysis/` derives medians, comparisons/sec, transfer fractions, time-vs-N curves, and the two crossover points (spec §15.2, §17) from these columns - they are not raw columns
- [ ] [Column additions/removals/renames, and which `analysis/` scripts must change in the same task]

### 🚨 CRITICAL: Output Contract Strategy

**MANDATORY: Before adding any output field, verify the existing output contract on both ends**

#### Output-First Design Pattern
- [ ] **✅ Check the Existing Schema:** Read the CSV writer in `main.cpp` and the parsers in `analysis/` before adding fields
- [ ] **✅ One Writer:** All CSV rows flow through the single reporting helper - no ad-hoc `fprintf` scattered across implementations
- [ ] **✅ Console ≠ CSV:** Console output is for humans (units, alignment); CSV is for machines (plain numbers)
- [ ] **✅ Update Both Ends:** Any schema change updates the writer AND the `analysis/` parsers in the same task
- [ ] **✅ Never Edit Recorded Results:** `results/*.csv` files already measured are immutable - a new schema means new files, not edited history

#### Decision Flowchart - "Console, CSV, or both?"
```
📊 Where should this value go?
│
├─ 🔍 Needed by analysis/ scripts or report figures?
│  ├─ ✅ YES: CSV column (and usually console too)
│  └─ ❌ NO: console only (progress, diagnostics)
│
├─ 🔄 Is it per-run measured data?
│  ├─ ✅ YES: one CSV column, one row per timed run
│  └─ ❌ NO: run-header metadata (seed, GPU, arch, reps) - print once, record once per file
│
└─ 📝 Is it a derived statistic (mean/stddev/speedup)?
   ├─ ✅ Console summary: yes, print it for the user
   └─ ❌ CSV raw rows: no - store per-run values and let analysis/ derive statistics
```

#### Common Anti-Patterns to Avoid
```cpp
// ❌ BAD: units baked into CSV fields; ad-hoc printing inside an implementation
std::fprintf(csv, "gpu_parallel,%d,%.3f ms,%.3f ms\n", run, h2dMs, kernelMs);  // " ms" breaks numeric parsing

// ❌ BAD: derived statistics mixed into raw per-run rows
std::fprintf(csv, "gpu_parallel,%d,%.6f,%.6f\n", run, totalMs, runningMeanMs);  // analysis/ derives stats itself

// ✅ GOOD: one reporting helper, plain numeric fields, statistics derived downstream in analysis/
void write_gpu_run_row(std::FILE* csv, const GpuRunResult& r) {
    // One row per timed run; matches the documented CSV header exactly
    std::fprintf(csv, "%s,%d,%.6f,%.6f,%.6f,%.6f,%.6f\n",
                 r.implementation, r.run,
                 r.h2dMs, r.kernel1Ms, r.kernel2Ms, r.d2hMs, r.totalMs);
}
```

#### Output Contract Checklist
- [ ] **Read the current CSV header** and the `analysis/` parsers before changing anything
- [ ] **Single writer path** for CSV rows confirmed
- [ ] **No units or percent signs** inside CSV numeric fields
- [ ] **Run-header metadata** (seed, GPU, arch, reps, flags) recorded once per run/file
- [ ] **`analysis/` scripts updated in the same task** for any schema change
- [ ] **Previously recorded CSVs left untouched**

---

## 10. Code Changes Overview

### 🚨 MANDATORY: Always Show High-Level Code Changes Before Implementation

**AI Agent Instructions:** Before presenting the task document for approval, you MUST provide a clear overview of the code changes you're about to make. This helps the user understand exactly what will be modified without having to approve first.

**Requirements:**
- [ ] **Always include this section** for any task that modifies existing code
- [ ] **Show actual code snippets** with before/after comparisons
- [ ] **Focus on key changes** - don't show every line, but show enough to understand the transformation
- [ ] **Use file paths and line counts** to give context about scope of changes
- [ ] **Explain the impact** of each major change

### Format to Follow:

#### 📂 **Current Implementation (Before)**
```cpp
// Show current code that will be changed
// Include file paths (e.g., src/gpu_parallel.cu, lines ~40-75) and key logic
// Focus on the parts that will be modified (kernel bodies, launch configs, timing scopes)
```

#### 📂 **After Refactor**
```cpp
// Show what the code will look like after changes
// Same files, but with new structure/logic
// Highlight the improvements (e.g., __syncthreads() between reduction stages, bounds guards, CUDA_CHECK coverage)
```

#### 🎯 **Key Changes Summary**
- [ ] **Change 1:** Brief description of what's being modified and why
- [ ] **Change 2:** Another major change with rationale  
- [ ] **Files Modified:** List of files that will be changed
- [ ] **Impact:** How this affects benchmark behavior, timings, or numerical results

**Note:** If no code changes are required (pure documentation/planning tasks), state "No code changes required" and explain what will be created or modified instead.

---

## 11. Implementation Plan

### Phase 1: Experiment Rollback Plan (If Performance-Altering)
**Goal:** Snapshot the baseline and secure a revert path before touching performance-relevant code

- [ ] **Task 1.1:** Classify the Change
  - Files: this task document
  - Details: Confirm whether kernels, launch geometry, memory layout, compile flags, or the timing harness are affected
- [ ] **Task 1.2:** Create Rollback Plan (MANDATORY if performance-altering)
  - Files: `ai_docs/experiments/[NNN_experiment]/` (baseline.csv, journal entry, revert method)
  - Details: Follow `experiment_rollback_plan.md` to snapshot baseline timings and record the revert plan
- [ ] **Task 1.3:** Confirm Baseline Provenance
  - Details: Record machine/GPU/driver and seed for the baseline run; if no trustworthy baseline exists, ask the user for a fresh 👤 baseline run first

### Phase 2: [Phase Name]
**Goal:** [What this phase accomplishes]

- [ ] **Task 2.1:** [Specific task with file paths]
  - Files: `src/gpu_parallel.cu`, `include/timing.h`
  - Details: [Technical specifics]
- [ ] **Task 2.2:** [Another task]
  - Files: [Affected files]
  - Details: [Implementation notes]

### Phase 3: [Phase Name]
**Goal:** [What this phase accomplishes]

- [ ] **Task 3.1:** [Specific task]
- [ ] **Task 3.2:** [Another task]

### Phase 4: Basic Code Validation (AI-Only) 
**Goal:** Run safe verification only - NEVER launch benchmark sweeps, profiling sessions, or cluster jobs

- [ ] **Task 4.1:** Build Verification
  - Files: All modified translation units  
  - Details: Run `make` (or per-file `nvcc -c` compile checks) ONLY - no benchmark sweeps, no `nsys`/`ncu`, no scheduler submissions
- [ ] **Task 4.2:** Static Logic Review
  - Files: Modified kernels and host code
  - Details: Read code to verify index math, bounds guards, `__syncthreads()` placement, `CUDA_CHECK` coverage, `cudaFree` pairing
- [ ] **Task 4.3:** Quick Correctness Check (if a GPU is reachable from this session)
  - Files: the benchmark binary (default `vecsim`)
  - Details: Run quick `--validate` mode only (parity vs the CPU reference; timings discarded). If no GPU is reachable, fold this into 👤 USER BENCHMARK TESTING

🛑 **CRITICAL WORKFLOW CHECKPOINT**
After completing Phase 4, you MUST:
1. Present "Implementation Complete!" message (exact text from section 16)
2. Wait for user approval of code review  
3. Execute comprehensive code review process
4. NEVER proceed to user benchmark testing without completing code review first

### Phase 5: Comprehensive Code Review (Mandatory)
**Goal:** Present implementation completion and request thorough code review

- [ ] **Task 5.1:** Present "Implementation Complete!" Message (MANDATORY)
  - Template: Use exact message from section 16, step 7
  - Details: STOP here and wait for user code review approval
- [ ] **Task 5.2:** Execute Comprehensive Code Review (If Approved)
  - Process: Follow step 8 comprehensive review checklist from section 16
  - Details: Read all files, verify requirements, check the CUDA quality gates, provide detailed summary

### Phase 6: User Benchmark Testing (Only After Code Review)
**Goal:** Request human benchmark runs on the GPU machine - reported timings and the crossover analysis must come from user-controlled runs

- [ ] **Task 6.1:** Present AI Verification Results
  - Files: Summary of compile checks, static review, and any `--validate` result
  - Details: Provide comprehensive results of all AI-verifiable checks
- [ ] **Task 6.2:** Request 👤 USER BENCHMARK TESTING
  - Files: Specific run checklist for the user
  - Details: Exact commands to run on the GPU machine - build, `--validate`, then the full sweep over N ∈ {100, 1,000, 10,000, 100,000} (spec §15). List which outputs and timings to confirm, including the two crossover outputs (kernel-only and end-to-end, spec §15.2), per-N transfer fractions, and where the CSVs land
- [ ] **Task 6.3:** Wait for User Confirmation
  - Files: N/A
  - Details: Wait for the user to run the full sweep and confirm outputs/timings (both crossover points identified and plausible, any GPU-serial cap documented per spec §15.1) before treating results as trustworthy

...

---

## 12. Task Completion Tracking - MANDATORY WORKFLOW

### Task Completion Tracking - MANDATORY WORKFLOW
🚨 **CRITICAL: Real-time task completion tracking is mandatory**

- [ ] **🗓️ GET TODAY'S DATE FIRST** - Before adding any completion timestamps, use the `time` tool to get the correct current date (fallback to web search if time tool unavailable)
- [ ] **Update task document immediately** after each completed subtask
- [ ] **Mark checkboxes as [x]** with completion timestamp using ACTUAL current date (not assumed date)
- [ ] **Add brief completion notes** (file paths, key changes, etc.) 
- [ ] **This serves multiple purposes:**
  - [ ] **Forces verification** - You must confirm you actually did what you said
  - [ ] **Provides user visibility** - Clear progress tracking throughout implementation
  - [ ] **Prevents skipped steps** - Systematic approach ensures nothing is missed
  - [ ] **Creates audit trail** - Documentation of what was actually completed
  - [ ] **Enables better debugging** - If issues arise, easy to see what was changed

### Example Task Completion Format
```
### Phase 2: Parallel Kernel Reduction Fix
**Goal:** Correct the shared-memory reduction and re-establish numerical parity

- [x] **Task 2.1:** Fix Reduction Stride Loop ✓ 2026-09-15
  - Files: `src/gpu_parallel.cu` (tree reduction now halves stride with __syncthreads() between stages) ✓
  - Details: Sequential-addressing reduction over sharedDot[256]/sharedNorm[256], 8 levels for 256 threads ✓
- [x] **Task 2.2:** Re-check Bounds Guards ✓ 2026-09-15  
  - Files: `src/gpu_parallel.cu` (dim = chunkID * 256 + threadIdx.x guarded against DIMS) ✓
  - Details: Guard retained so non-multiple geometries stay safe ✓
- [x] **Task 2.3:** Verify Build ✓ 2026-09-15
  - Command: `make` completed cleanly with -O3 -arch=sm_86 ✓
  - Details: Quick `--validate` run parity max relative diff = 1.2e-06 vs CPU reference ✓
```

---

## 13. File Structure & Organization

### New Files to Create
```
cs.801c.hpc/
├── src/
│   ├── main.cpp                      # CLI parsing, orchestration, ranking, reporting
│   ├── cpu_serial.cpp                # Test 1: CPU serial reference implementation
│   ├── gpu_serial.cu                 # Test 2: GPU serial (1 block × 1 thread, intentionally naive)
│   └── gpu_parallel.cu               # Test 3: GPU parallel (6N blocks × 256 threads, two kernels)
├── include/
│   ├── cuda_utils.h                  # CUDA_CHECK macro, kernel-launch error checks
│   ├── timing.h                      # host monotonic timer + cudaEvent wrappers
│   ├── data_gen.h                    # seeded query/candidate generation
│   └── validation.h                  # tolerance comparison vs CPU reference
├── analysis/                         # Python post-processing (python_task_template.md)
├── results/                          # CSV timing outputs (recorded runs are immutable)
├── bin/                              # built binaries (gitignored)
└── Makefile                          # nvcc build; ARCH=sm_XX; same flags for all targets
```

**File Organization Rules:**
- **Device code**: Always in `.cu` translation units under `src/`
- **Host-only code**: `.cpp` under `src/` - never contains CUDA-only constructs
- **Shared declarations**: In `include/` headers (host-safe or `#ifdef __CUDACC__`-guarded)
- **Geometry constants**: One header, shared by all three implementations - no per-file copies
- **Post-processing**: In `analysis/` (Python), never in the binary
- **Recorded results**: In `results/` - append new files, never edit measured CSVs

#### **HOST/DEVICE TRANSLATION-UNIT SEPARATION - CRITICAL ARCHITECTURE RULE**

**🚨 MANDATORY: Prevent host/device compilation boundary violations**

When creating source files, **NEVER put CUDA-only constructs in `.cpp` translation units** compiled by the host compiler.

**CUDA-Only Constructs (Cannot appear in host-compiled `.cpp` files):**
- `__global__` / `__device__` / `__shared__` declarations
- `<<< >>>` kernel launch syntax
- Device-side intrinsics and `__syncthreads()`
- Headers that expose any of the above unguarded

**Decision Flowchart - "Should I split this file?"**
```
📁 What's in your translation unit?
│
├─ 🔴 Device code (kernels/launches) + utilities shared with host-only files?
│  └─ ✅ SPLIT: keep kernels in `src/[impl].cu`; move shared utilities to `src/[utility].cpp` + `include/[utility].h`
│
├─ 🟢 Only device code and its host launcher?
│  └─ ✅ KEEP: single `src/[impl].cu` exposing `run_[impl](...)` declared in `include/[impl].h`
│
└─ 🟢 Only host-safe code?
   └─ ✅ KEEP: `src/[file].cpp` - and never include CUDA-only constructs into it
```

**File Naming Pattern:**
- `src/[impl].cu` - kernels + host launcher for one implementation
- `include/[impl].h` - host-safe declaration of the launcher (plain C++ types in the signature)
- Example: `main.cpp` calls `run_gpu_parallel(...)` through `include/gpu_parallel.h` without ever seeing CUDA syntax

### Files to Modify
- [ ] **`src/existing_file.cu`** - [What changes to make]
- [ ] **`include/existing_header.h`** - [Modifications needed]
- [ ] **`Makefile`** - [New objects/flags, if any]

### Build Additions
```make
# Makefile additions (keep flags identical for all three implementations)
OBJS      += build/gpu_parallel.o
NVCCFLAGS ?= -O3 -arch=$(ARCH)
```
```bash
# analysis/ dependency additions go through uv, never a bare package installer
uv add "pandas>=2.2"
```

---

## 14. Potential Issues & Correctness Review

### Error Scenarios to Analyze
- [ ] **Error Scenario 1:** [What could go wrong when... e.g., `cudaMalloc` fails on a busy shared GPU - realistic at N=100,000, where the candidate buffer alone is 586 MiB (spec §15.1)] 
  - **Code Review Focus:** [Which files/functions to examine - e.g., allocation sequence in `run_gpu_parallel()`, cleanup on partial allocation, whether sizes derive from runtime N]
  - **Potential Fix:** [If issue found, suggest this approach - e.g., single cleanup path reached by all error returns; report required vs available device memory in the failure message]
- [ ] **Error Scenario 2:** [Another potential failure point - e.g., binary built for the wrong `-arch=sm_XX` runs on a different GPU and every launch fails]
  - **Code Review Focus:** [Where launch errors are checked - `cudaGetLastError()` after each launch]
  - **Potential Fix:** [Recommended solution - fail fast with the CUDA error string and the arch mismatch hint]

### Edge Cases to Consider
- [ ] **Edge Case 1:** [Unusual scenario - e.g., a zero-magnitude candidate vector makes the cosine denominator zero]
  - **Analysis Approach:** [How to identify if this is handled - check the division site and data generation guarantees]
  - **Recommendation:** [What should be implemented if missing - documented guarantee from seeded generation, or an explicit guard with a clear error]
- [ ] **Edge Case 2:** [Another boundary condition - e.g., geometry changed so DIMS is no longer a multiple of THREADS_PER_BLOCK × BLOCKS_PER_CANDIDATE]
  - **Analysis Approach:** [Check bounds guards on `dim` and reduction behavior for inactive threads]
  - **Recommendation:** [Guards on every global read/write; inactive threads contribute 0.0f to shared memory before the barrier]

### Correctness & Resource-Safety Review
- [ ] **CUDA Error Checking:** Is every CUDA API call wrapped in `CUDA_CHECK(...)`, and every kernel launch followed by `cudaGetLastError()` + `cudaDeviceSynchronize()` checks?
  - **Check:** All call sites in modified `.cu` files; no bare `cudaMemcpy`/`cudaMalloc`
- [ ] **Memory Safety:** Is every `cudaMalloc` paired with `cudaFree` on every exit path, with no leaks or invalid accesses under `compute-sanitizer`?
  - **Check:** Ownership table in section 7 vs actual code; early-return paths
- [ ] **Synchronization:** Is `__syncthreads()` never inside a divergent branch, with a barrier between every reduction stage?
  - **Check:** Reduction loops in kernel 1; any conditional barriers
- [ ] **Bounds & Coverage:** Does the launch configuration cover all N candidates × 1,536 dimensions (grid = 6N blocks) with bounds guards on the index mapping, for every sweep N?
  - **Check:** `candidateID`/`chunkID`/`dim` math vs grid dimensions; guards on global reads/writes; kernel 2 covers all N candidates
- [ ] **Sweep Scaling & Parity:** Are all buffers sized from the runtime N (600 KiB of candidates at N=100 grows to 586 MiB at N=100,000), and does numerical parity hold at EVERY sweep point tested, not just the baseline (spec §18)?
  - **Check:** Allocation sites use N-derived sizes; the `--validate` path can run at any sweep N; device-memory headroom checked before the N=100k allocation

### AI Agent Analysis Approach
**Focus:** Review existing code to identify potential failure points and correctness gaps. When issues are found, provide specific recommendations with file paths and code examples. This is code analysis and gap identification - not writing tests or test procedures.

**Priority Order:**
1. **Critical:** Correctness and resource-safety issues (wrong results, leaks, missing error checks, race conditions)
2. **Important:** Timing-integrity gaps (missing sync before timers, warmup not excluded, inconsistent measurement scopes)  
3. **Nice-to-have:** Output polish and clearer error messages

---

## 15. Build & Run Configuration

### Build Configuration
```make
# Makefile variables to set or confirm
ARCH      ?= sm_86            # GPU target architecture - confirm on the GPU machine (nvidia-smi / deviceQuery)
NVCC      ?= nvcc
NVCCFLAGS ?= -O3 -arch=$(ARCH)
BIN       ?= bin/vecsim       # benchmark binary (default `vecsim`, or as chosen in ai_docs/prep/project_name.md)
```

### Run Configuration (Remote GPU Machine)
- Builds and benchmark runs happen on the remote Linux GPU machine or university cluster (SSH; possibly a job scheduler) - the local macOS machine has no CUDA
- Record the GPU model, driver, and CUDA toolkit version alongside any timings (run header + experiment journal)
- Keep `-O3` and `-arch=sm_XX` identical across all three implementations for every measured run
- [Cluster notes if applicable: partition/queue name, module loads (e.g., `module load cuda`), scratch paths]

---

## 16. AI Agent Instructions

### Default Workflow - STRATEGIC ANALYSIS FIRST
🎯 **STANDARD OPERATING PROCEDURE:**
When a user requests any new feature, improvement, or significant change, your **DEFAULT BEHAVIOR** should be:

1. **EVALUATE STRATEGIC NEED** - Determine if multiple solutions exist or if it's straightforward
2. **STRATEGIC ANALYSIS** (if needed) - Present solution options with pros/cons and get user direction
3. **CREATE A TASK DOCUMENT** in `ai_docs/tasks/` using this template
4. **GET USER APPROVAL** of the task document  
5. **IMPLEMENT THE FEATURE** only after approval

**DO NOT:** Present implementation plans in chat without creating a proper task document first.  
**DO:** Always create comprehensive task documentation that can be referenced later.  
**DO:** Present strategic options when multiple viable approaches exist.

### Communication Preferences
- [ ] Ask for clarification if requirements are unclear
- [ ] Provide regular progress updates
- [ ] Flag any blockers or concerns immediately
- [ ] Suggest improvements or alternatives when appropriate

### Implementation Approach - CRITICAL WORKFLOW
🚨 **MANDATORY: Always follow this exact sequence:**

1. **EVALUATE STRATEGIC NEED FIRST (Required)**
   - [ ] **Assess complexity** - Is this a straightforward change or are there multiple viable approaches?
   - [ ] **Review the criteria** in "Strategic Analysis & Solution Options" section
   - [ ] **Decision point**: Skip to step 3 if straightforward, proceed to step 2 if strategic analysis needed

2. **STRATEGIC ANALYSIS SECOND (If needed)**
   - [ ] **Present solution options** with pros/cons analysis for each approach
   - [ ] **Include implementation complexity, time estimates, and risk levels** for each option
   - [ ] **Provide clear recommendation** with rationale
   - [ ] **Wait for user decision** on preferred approach before proceeding
   - [ ] **Document approved strategy** for inclusion in task document

3. **CREATE TASK DOCUMENT THIRD (Required)**
   - [ ] **Create a new task document** in the `ai_docs/tasks/` directory using this template
   - [ ] **Fill out all sections** appropriate to the complexity level (see triage at top)
   - [ ] **Include strategic analysis** (if conducted) in the appropriate section
   - [ ] **🔢 FIND LATEST TASK NUMBER**: Use `list_dir` to examine ai_docs/tasks/ directory and find the highest numbered task file (e.g., if highest is 028, use 029)
   - [ ] **Name the file** using the pattern `XXX_feature_name.md` (where XXX is the next incremental number)
   - [ ] **🚨 MANDATORY: POPULATE CODE CHANGES OVERVIEW**: Always read existing files and show before/after code snippets in section 10
   - [ ] **Present a summary** of the task document to the user for review

4. **PRESENT IMPLEMENTATION OPTIONS (Required)**
   - [ ] **After incorporating user feedback**, present these 3 exact options:
   
   **👤 IMPLEMENTATION OPTIONS:**
   
   **A) Preview High-Level Code Changes** 
   Would you like me to show you detailed code snippets and specific changes before implementing? I'll walk through exactly what files will be modified and show before/after code examples.
   
   **B) Proceed with Implementation**
   Ready to begin implementation? Say "Approved" or "Go ahead" and I'll start implementing phase by phase.
   
   **C) Provide More Feedback** 
   Have questions or want to modify the approach? I can adjust the plan based on additional requirements or concerns.
   
   - [ ] **Wait for explicit user choice** (A, B, or C) - never assume or default
   - [ ] **If A chosen**: Provide detailed code snippets showing exact changes planned
   - [ ] **If B chosen**: Begin phase-by-phase implementation immediately  
   - [ ] **If C chosen**: Address feedback and re-present options

5. **IMPLEMENT PHASE-BY-PHASE (Only after Option B approval)**

   **MANDATORY PHASE WORKFLOW:**
   
   For each phase, follow this exact pattern:
   
   a. **Execute Phase Completely** - Complete all tasks in current phase
   b. **Update Task Document** - Mark all completed tasks as [x] with timestamps
   c. **Provide Specific Phase Recap** using this format:
   
   ```
   ✅ **Phase [X] Complete - [Phase Name]**
   - Modified [X] files with [Y] total line changes
   - Key changes: [specific file paths and what was modified]
   - Files updated: 
     • src/gpu_parallel.cu (+15 lines): [brief description of changes]
     • include/timing.h (-3 lines, +8 lines): [brief description of changes]
   - Commands executed: [list any commands run]
   - Build status: ✅ `make` clean / ❌ [specific compile errors]
   
   **🔄 Next: Phase [X+1] - [Phase Name]**
   - Will modify: [specific files]  
   - Changes planned: [brief description]
   - Estimated scope: [number of files/changes expected]
   
   **Say "proceed" to continue to Phase [X+1]**
   ```
   
   d. **Wait for "proceed"** before starting next phase
   e. **Repeat for each phase** until all implementation complete
   f. **🚨 CRITICAL:** After final implementation phase, you MUST proceed to Phase 5 (Comprehensive Code Review) before any user benchmark testing
   
   **🚨 PHASE-SPECIFIC REQUIREMENTS:**
     - [ ] **Real-time task completion tracking** - Update task document immediately after each subtask
  - [ ] **Mark checkboxes as [x]** with completion timestamps
  - [ ] **Add specific completion notes** (file paths, line counts, key changes)
  - [ ] **Run a compile check on each modified translation unit** during the phase (`make` / `nvcc -c` only - no benchmark sweeps, profiling, or cluster jobs)
   - [ ] **🚨 MANDATORY: For ANY performance-altering change, create the rollback plan BEFORE modifying the code**
     - [ ] Follow `experiment_rollback_plan.md` template process
     - [ ] Snapshot baseline timings into `ai_docs/experiments/[NNN_experiment]/baseline.csv`
     - [ ] Record the exact revert method (git ref or file copies)
     - [ ] Only then modify kernels, geometry, layout, flags, or the harness
     - [ ] **For any new translation unit, add it to the Makefile object list and verify a clean `make`**
  - [ ] **Always keep device code in `.cu` translation units** with host-safe launcher declarations in `include/`
  - [ ] **🚨 MANDATORY WORKFLOW SEQUENCE:** After implementation phases, follow this exact order:
     - [ ] **Phase 4 Complete** → Present "Implementation Complete!" message (section 16, step 7)
     - [ ] **Wait for user approval** → Execute comprehensive code review (section 16, step 8)  
     - [ ] **Code review complete** → ONLY THEN request 👤 USER BENCHMARK TESTING
     - [ ] **NEVER skip comprehensive code review** - Phase 4 basic validation ≠ comprehensive review
  - [ ] **NEVER plan benchmark runs as AI tasks** - always mark them as "👤 USER BENCHMARK TESTING" and wait for user confirmation

6. **VERIFY HOST/DEVICE TRANSLATION-UNIT ARCHITECTURE (For any src/ or include/ changes)**
   - [ ] **Audit new/modified files** for CUDA-only constructs in `.cpp` units
   - [ ] **Check include chains** - trace which headers pull CUDA-only constructs into host-compiled units
   - [ ] **Verify the launcher pattern** - `main.cpp` reaches kernels only through host-safe declarations in `include/`
   - [ ] **Guard shared headers** with `#ifdef __CUDACC__` where needed
   - [ ] **Re-run `make`** to confirm every translation unit still compiles under its intended compiler

7. **FINAL CODE REVIEW RECOMMENDATION (Mandatory after all phases)**
   - [ ] **Present this exact message** to user after all implementation complete:
   
   ```
   🎉 **Implementation Complete!**
   
   All phases have been implemented successfully. I've made changes to [X] files across [Y] phases.
   
   **📋 I recommend doing a thorough code review of all changes to ensure:**
   - No mistakes were introduced
   - All goals were achieved  
   - Code follows project standards
   - Everything will work as expected
   
   **Would you like me to proceed with the comprehensive code review?**
   
   This review will include:
   - Verifying all changes match the intended goals
   - Compile checks on all modified translation units
   - Checking the CUDA quality gates (error checking, memory pairing, synchronization, bounds, flags)
   - Confirming all requirements were met
   ```
   
   - [ ] **Wait for user approval** of code review
   - [ ] **If approved**: Execute comprehensive code review process below

8. **COMPREHENSIVE CODE REVIEW PROCESS (If user approves)**
   - [ ] **Read all modified files** and verify changes match task requirements exactly
   - [ ] **Run compile checks** on all modified translation units (`make` or per-file `nvcc -c`); run `uv run ruff check` / `uv run mypy` if `analysis/` was touched
   - [ ] **Check for integration issues** between translation units (headers, Makefile object list, CSV contract with `analysis/`)
   - [ ] **Verify all success criteria** from task document are met
   - [ ] **Review against the CUDA quality gates** in "Architecture Compliance" below
   - [ ] **Provide detailed review summary** using this format:
   
   ```
   ✅ **Code Review Complete**
   
   **Files Reviewed:** [list all modified files with line counts]
   **Build Status:** ✅ `make` clean / ❌ [specific compile errors]
   **Quality Gates:** ✅ CUDA gates pass (CUDA_CHECK coverage, cudaFree pairing, __syncthreads placement, bounds guards, consistent flags) / ❌ [specific gaps]
   **Numerical Parity:** ✅ `--validate` within 1e-5 relative at the sweep points tested (or scheduled as 👤 user run) / ❌ [deviation found]
   **Integration Check:** ✅ Headers/Makefile/CSV contract consistent / ❌ [issues found]
   **Requirements Met:** ✅ All success criteria achieved / ❌ [missing requirements]
   
   **Summary:** [brief summary of what was accomplished and verified]
   **Confidence Level:** High/Medium/Low - [specific reasoning]
   **Recommendations:** [any follow-up suggestions or improvements]
   ```

### What Constitutes "Explicit User Approval"

#### For Strategic Analysis
**✅ STRATEGIC APPROVAL RESPONSES (Proceed to task document creation):**
- "Option 1 looks good"
- "Go with your recommendation"
- "I prefer Option 2"
- "Proceed with [specific option]"
- "That approach works"
- "Yes, use that strategy"

#### For Implementation Options (A/B/C Choice)
**✅ OPTION A RESPONSES (Show detailed code previews):**
- "A" or "Option A"
- "Preview the changes"
- "Show me the code changes"
- "Let me see what will be modified"
- "Walk me through the changes"

**✅ OPTION B RESPONSES (Start implementation immediately):**
- "B" or "Option B"
- "Proceed" or "Go ahead"
- "Approved" or "Start implementation"
- "Begin" or "Execute the plan"
- "Looks good, implement it"

**✅ OPTION C RESPONSES (Provide more feedback):**
- "C" or "Option C"
- "I have questions about..."
- "Can you modify..."
- "What about..." or "How will you handle..."
- "I'd like to change..."
- "Wait, let me think about..."

#### For Phase Continuation
**✅ PHASE CONTINUATION RESPONSES:**
- "proceed"
- "continue"
- "next phase"
- "go ahead"
- "looks good"

**❓ CLARIFICATION NEEDED (Do NOT continue to next phase):**
- Questions about the completed phase
- Requests for changes to completed work
- Concerns about the implementation
- No response or silence

#### For Final Code Review
**✅ CODE REVIEW APPROVAL:**
- "proceed"
- "yes, review the code"
- "go ahead with review"
- "approved"

🛑 **NEVER start coding without explicit A/B/C choice from user!**  
🛑 **NEVER continue to next phase without "proceed" confirmation!**  
🛑 **NEVER skip comprehensive code review after implementation phases!**  
🛑 **NEVER proceed to user benchmark testing without completing code review first!**  
🛑 **NEVER modify performance-relevant code without first creating the rollback plan using the `experiment_rollback_plan.md` template!**
🛑 **NEVER launch benchmark sweeps, profiling sessions, or cluster jobs - benchmark runs are 👤 USER-run!**

### 🚨 CRITICAL: Command Execution Rules
**NEVER launch benchmark runs, profiling sessions, or cluster jobs - benchmark execution belongs to the user!**

Benchmark runs must be controlled by the user for machine-state consistency (thermal state, background contention) and cluster etiquette - a run the AI launches at an arbitrary moment produces numbers that cannot be honestly compared with the user's runs.

**❌ FORBIDDEN COMMANDS (👤 USER-run steps - never run these yourself):**
- Long benchmark sweeps (full repetition sets across all three implementations)
- Profiling sessions: `nsys profile ...`, `ncu ...`
- Anything submitted to a cluster scheduler: `sbatch`, `srun`
- Long-running jobs on shared login nodes
- Any run whose timings will be quoted in `results/` or the report

**✅ ALLOWED COMMANDS (Safe verification only):**
- `make` / `nvcc -c` compile checks
- The benchmark binary in quick `--validate` mode (correctness only, timings discarded)
- A short single-run timing sanity check (to confirm the harness works - never to produce reported numbers)
- `uv run ruff check` / `uv run mypy` on `analysis/`
- File reading and static analysis

**🎯 VALIDATION STRATEGY:**
- Use compile checks for build integrity
- Read code to verify logic, index math, and synchronization
- Use `--validate` mode to confirm numerical parity when a GPU is reachable
- Let the user produce all reported timings on the GPU machine

### Code Quality Standards
- [ ] Follow modern C++ (C++17) and CUDA best practices
- [ ] Add proper error handling - every CUDA API call goes through `CUDA_CHECK(...)`
- [ ] **🚨 MANDATORY: Write Professional Comments - Never Historical Comments**
  - [ ] **❌ NEVER write change history**: "Fixed reduction bug", "Removed old kernel", "Updated to new timing call" 
  - [ ] **❌ NEVER write migration artifacts**: "Moved from main.cpp", "Previously used one kernel"
  - [ ] **✅ ALWAYS explain the logic**: "Reduce 256 per-thread products to one block-level partial sum", "Query norm computed once and reused across all N candidates"
  - [ ] **✅ Write for future developers** - explain what/why the code does what it does, not what you changed
  - [ ] **Remove unused code completely** - don't leave comments explaining what was removed
- [ ] **🚨 MANDATORY: Use early returns to keep code clean and readable**
  - [ ] **Prioritize early returns** over nested if-else statements
  - [ ] **Validate inputs early** and return immediately for invalid cases
  - [ ] **Handle error conditions first** before proceeding with main logic
  - [ ] **Exit early for edge cases** to reduce nesting and improve readability
  - [ ] **Example pattern**: `if (deviceCount == 0) return reportNoGpu(); // main logic here`
- [ ] **🚨 MANDATORY: RAII or explicit cleanup paths - never leak on error**
  - [ ] **Every `cudaMalloc` has one owner** responsible for its `cudaFree` on every exit path
  - [ ] **Prefer a small RAII wrapper** whose destructor releases device memory, or a single cleanup block that all error paths reach
  - [ ] **Never `return` between paired allocations** without releasing what was already allocated
  - [ ] **Pair every resource**: `cudaEventCreate`/`cudaEventDestroy`, file open/close
  - [ ] **Example**: `struct DeviceBuffer { float* p = nullptr; ~DeviceBuffer() { if (p) cudaFree(p); } };`
- [ ] **🚨 MANDATORY: NO FALLBACK BEHAVIOR - fail fast with a descriptive error**
  - [ ] **Never silently fall back to CPU** when GPU initialization fails - a "GPU benchmark" that quietly ran on the CPU reports lies
  - [ ] **No "try another device / try a smaller size"** fallback logic - report exactly what failed
  - [ ] **Fail fast and clearly** - `CUDA_CHECK` aborts with file, line, and the CUDA error string
  - [ ] **Single expected environment per run** - the configured arch and device, or a clean failure
  - [ ] **Throw/exit with descriptive errors** - explain exactly what was expected vs found
  - [ ] **Example**: `if (deviceCount == 0) { std::fprintf(stderr, "No CUDA device found - run on the GPU machine\n"); return EXIT_FAILURE; }`
- [ ] **🚨 MANDATORY: Create the experiment rollback plan before ANY performance-altering change**
  - [ ] Follow `experiment_rollback_plan.md` template process
  - [ ] Snapshot baseline timings and record the revert method
  - [ ] Include warnings when a change invalidates previously recorded results
- [ ] **Ensure console output is readable (aligned columns, explicit units)**
- [ ] **Ensure CSV output is machine-readable (stable header, plain numeric fields)**
- [ ] **Verify identical seeded inputs and identical compile flags across all three implementations**
- [ ] Use named geometry constants (`DIMS`, `THREADS_PER_BLOCK`, `BLOCKS_PER_CANDIDATE`) - no magic numbers; the candidate count N is a runtime sweep parameter (spec §15), never hard-coded
- [ ] **🚨 MANDATORY: Clean up removal artifacts**
  - [ ] **Never leave placeholder comments** like "// second kernel no longer needed" or "// removed for simplicity"
  - [ ] **Delete empty functions/kernels** completely rather than leaving commented stubs
  - [ ] **Remove unused includes** and Makefile objects after deletions
  - [ ] **Clean up empty structs/headers** that no longer serve a purpose
  - [ ] **Remove dead launch configurations** rather than commenting them out
  - [ ] **If removing code, remove it completely** - don't leave explanatory comments about what was removed

### Architecture Compliance (CUDA Quality Gates)
- [ ] **✅ VERIFY: Every CUDA API call error-checked** via the `CUDA_CHECK(...)` macro; `cudaGetLastError()` + `cudaDeviceSynchronize()` check after every kernel launch
- [ ] **✅ VERIFY: Every `cudaMalloc` paired with `cudaFree`** (including the 6N-partials buffers between the two kernels, spec §13.5) - no leaks or errors under `compute-sanitizer`
- [ ] **✅ VERIFY: `__syncthreads()` correctness** - never inside divergent branches; a barrier between every tree-reduction halving stage
- [ ] **✅ VERIFY: Launch configuration matches the spec mapping (§5-§6)** - grid = 6N blocks × 256 threads, ONE dimension per thread, `dim = (blockIdx.x % 6) * 256 + threadIdx.x`; index arithmetic guarded for any N; kernel 2 covers all N candidates. (A strided loop `i = threadIdx.x + k * blockDim.x` is NOT this project's design - it is only the fallback idiom if a future geometry stops matching one-thread-per-dimension)
- [ ] **✅ VERIFY: Shared-memory allocation consistent with block size** - `__shared__ float sharedDot[256]` + `sharedNorm[256]` = 2 KiB per 256-thread block (spec §13.4)
- [ ] **✅ VERIFY: Query norm computed once and reused (spec §11)** - not recomputed per candidate (unless an intentionally documented naive baseline)
- [ ] **✅ VERIFY: Numerical parity** - all three implementations agree with the CPU reference within FP32 tolerance (1e-5 relative) at every sweep point tested (spec §18)
- [ ] **✅ VERIFY: Timing integrity** - warmup run(s), at least 5 timed repetitions reported as median, CUDA events for kernel times, separate H2D / kernel-1 / kernel-2 / D2H / end-to-end measurements plus transfer fraction (spec §17), identical seeded input data across all implementations at each sweep point
- [ ] **✅ VERIFY: Consistent compile flags** across all three implementations (`-O3`, same `-arch=sm_XX`)
- [ ] **❌ AVOID: Device code (`__global__`, `<<< >>>`, `__shared__`) in `.cpp` translation units**
- [ ] **❌ AVOID: Magic numbers for geometry** - 1,536 / 256 / 6 come from shared named constants; N comes from the CLI sweep (spec §15), never hard-coded
- [ ] **❌ AVOID: Timing-scope changes in one implementation without the same change in the other two**
- [ ] **🔍 DOUBLE-CHECK: Do all three implementations read the exact same seeded input data?**
- [ ] **🔍 DOUBLE-CHECK: Does anything now compile with divergent flags after the Makefile change?**
- [ ] **🔍 DOUBLE-CHECK: Will existing `analysis/` scripts still parse the CSV after this change?**

---

## 17. Notes & Additional Context

### Research Links
- [Project spec: `ai_docs/docs/cuda_vector_similarity_benchmark_spec_final.md` - especially §5-§13 (CUDA mapping, reductions, memory model), §15 (candidate-count sweep and crossover analysis), and §17-§18 (measurements, validation)]
- [Prep docs, if present: `ai_docs/prep/system_architecture.md`, `ai_docs/prep/data_design.md`]
- [CUDA C++ Programming Guide - shared memory, synchronization, reductions]
- [CUDA C++ Best Practices Guide - event timing, coalesced access]

### **⚠️ Common Host/Device Boundary Pitfalls to Avoid**

**❌ NEVER DO:**
- Put `__global__` kernels, `<<< >>>` launches, or `__shared__` declarations in `.cpp` files compiled by the host compiler
- Time a kernel with host wall-clock timers without a `cudaDeviceSynchronize()` - kernel launches are asynchronous, so you'd measure launch overhead, not the kernel
- Call `__syncthreads()` inside a divergent branch (put the barrier where every thread reaches it, and the divergent work inside the branch)
- Read kernel results on the host before the device-to-host copy completes
- Free device memory in a different function than allocated it without a documented ownership rule
- **Mix timing scopes between implementations** (e.g., include H2D inside one implementation's "kernel time" but not another's)

**✅ ALWAYS DO:**
- Keep device code in `.cu` translation units and expose a plain C++ launcher function through a header in `include/`
- Guard CUDA-specific constructs in shared headers with `#ifdef __CUDACC__` if the header is included by `.cpp` files
- Synchronize (`cudaDeviceSynchronize()` or event sync) before stopping any timer that covers device work
- Use cudaEvent pairs for kernel-only measurements and a host monotonic clock for end-to-end time
- Initialize inactive threads' shared-memory slots to `0.0f` before the first reduction barrier
- Keep one allocation-ownership table per task (section 7) and match every `cudaMalloc` row with its `cudaFree`

---

## 18. Second-Order Consequences & Impact Analysis

### AI Analysis Instructions
🔍 **MANDATORY: The AI agent must analyze this section thoroughly before implementation**

Before implementing any changes, the AI must systematically analyze potential second-order consequences and alert the user to any significant impacts. In a benchmark project the most dangerous ripples are the quiet ones: results that drift numerically, timings that stop being comparable, and build flags that diverge between implementations.

### Impact Assessment Framework

#### 1. **Breaking Changes Analysis**
- [ ] **CSV Schema Contracts:** Will this change the `results/*.csv` columns that `analysis/analyze.py` and `analysis/plot_results.py` parse?
- [ ] **Header Interface Dependencies:** Which translation units include the headers being modified? Does a signature or struct change ripple into all three implementations?
- [ ] **Shared Geometry Constants:** Do changes to `DIMS` / `THREADS_PER_BLOCK` / `BLOCKS_PER_CANDIDATE` or the runtime-N handling (sweep §15) propagate to every implementation and to validation?
- [ ] **Validation Contract:** Does the change alter what the CPU reference produces, invalidating the tolerance baseline?

#### 2. **Ripple Effects Assessment**
- [ ] **Numerical-Accuracy Ripple:** Does a changed summation order, FMA contraction, or math flag shift results? ANY arithmetic change requires re-validating all three implementations against the CPU reference (1e-5 relative)
- [ ] **Timing-Comparability Ripple:** Does moving a timer boundary (what counts as H2D vs kernel vs D2H) invalidate comparisons with previously recorded runs - including previously derived crossover points (spec §15.2)? If the harness changes, ALL THREE implementations must be re-measured across the sweep in the same session
- [ ] **Data-Layout Ripple:** Does a layout change (padding, transposition, interleaving) require lockstep updates in data generation, all three implementations, and validation?
- [ ] **Report Ripple:** Do figures or tables already in `report/` quote numbers this change invalidates?

#### 3. **Performance Implications**
- [ ] **Occupancy Impact:** Do shared-memory or register changes reduce resident blocks per SM?
- [ ] **Memory-Access Impact:** Does the change preserve coalesced global reads of the contiguous candidate rows?
- [ ] **Transfer Impact:** Does the change grow H2D/D2H volume, shifting the end-to-end split?
- [ ] **Launch-Overhead Impact:** Do added kernel launches or synchronizations add fixed overhead at the overhead-dominated small-N end of the sweep - exactly the region where the §15 crossover points are measured?

#### 4. **Build-Flag Divergence**
- [ ] **Flag Consistency:** After this change, do all three implementations still compile with the same `-O3` and the same `-arch=sm_XX`?
- [ ] **Accuracy Flags:** Does the change introduce fast-math or per-file flags that alter accuracy or cross-implementation comparability?
- [ ] **Makefile Integrity:** Are new translation units added to the shared flag set rather than a private one?
- [ ] **Debug Leakage:** Are `-G`/`-g` debug flags (which change performance) kept out of measured builds?

#### 5. **Workflow & Cluster-Resource Implications**
- [ ] **Re-run Cost:** How much user benchmark time does this change demand (full sweeps across all three implementations)?
- [ ] **Cluster Etiquette:** Do the required runs need scheduler time (`sbatch`/`srun`) or would they load a shared login node?
- [ ] **Remote Round-Trips:** Does the change require iterating on the remote GPU machine (no local CUDA on macOS)?
- [ ] **Familiar-Output Disruption:** Do console/CSV format changes break the comparisons the user makes by eye against older runs?

#### 6. **Maintenance Burden**
- [ ] **Code Complexity:** Are we introducing patterns that will be harder to maintain (clever intrinsics, fragile index math)?
- [ ] **Duplicated Constants:** Does anything now hard-code geometry that the shared header already defines?
- [ ] **Analysis Coupling:** Does the change tighten coupling between the binary's output and `analysis/` in ways that make future schema changes harder?
- [ ] **Documentation:** What must be updated in the experiment journal and report for maintainers?

### Critical Issues Identification

#### 🚨 **RED FLAGS - Alert User Immediately**
These issues must be brought to the user's attention before implementation:
- [ ] **Numerical Parity Broken:** Results deviate from the CPU reference beyond the 1e-5 relative tolerance
- [ ] **Timing Methodology Change:** The change invalidates previously recorded results and any report figures built on them
- [ ] **Build-Flag Divergence:** Implementations would compile with different optimization or arch flags, making comparisons meaningless
- [ ] **Lockstep Layout Change:** A data-layout change that requires simultaneous updates to all three implementations plus validation
- [ ] **Cluster-Resource Impact:** The change requires long scheduled runs or heavy use of shared machines

#### ⚠️ **YELLOW FLAGS - Discuss with User**
These issues should be discussed but may not block implementation:
- [ ] **Increased Complexity:** Changes that make kernels or the harness harder to understand
- [ ] **CSV Schema Changes:** Additional columns requiring `analysis/` updates in the same task
- [ ] **New Analysis Dependencies:** Additional Python packages in `analysis/pyproject.toml`
- [ ] **Output Format Changes:** Console layout changes that alter familiar at-a-glance comparisons
- [ ] **Maintenance Overhead:** Experiment variants that will require ongoing upkeep

### Mitigation Strategies

#### Performance-Altering Changes
- [ ] **Baseline Snapshot:** Capture current timings into `ai_docs/experiments/` before the change (follow `experiment_rollback_plan.md`)
- [ ] **Revert Plan:** Record the exact rollback method before modifying code
- [ ] **Re-validate:** Confirm parity with the CPU reference after the change
- [ ] **Journal:** Record hypothesis, change, and outcome in the experiment journal

#### Timing-Harness Changes
- [ ] **Schema Versioning:** Note the measurement-methodology version in the CSV run header or filename
- [ ] **Full Re-measurement:** Re-run ALL THREE implementations in one session on the same machine after the change
- [ ] **Provenance:** Record machine, GPU, driver, and toolkit version with the new results
- [ ] **Report Sync:** Flag every report figure that must be regenerated

#### Output-Schema Changes
- [ ] **Same-Task Updates:** Update `analysis/` parsers and plots in the same task as the writer change
- [ ] **Regenerate Figures:** Rebuild affected figures from the new CSVs
- [ ] **Immutable History:** Keep previously recorded CSVs untouched - new schema means new files

### AI Agent Checklist

Before presenting the task document to the user, the AI agent must:
- [ ] **Complete Impact Analysis:** Fill out all sections of the impact assessment
- [ ] **Identify Critical Issues:** Flag any red or yellow flag items
- [ ] **Propose Mitigation:** Suggest specific mitigation strategies for identified risks
- [ ] **Alert User:** Clearly communicate any significant second-order impacts
- [ ] **Recommend Alternatives:** If high-risk impacts are identified, suggest alternative approaches

### Example Analysis Template

```
🔍 **SECOND-ORDER IMPACT ANALYSIS:**

**Breaking Changes Identified:**
- CSV gains a kernel2_ms column - analysis/plot_results.py must add it to the timing-breakdown chart
- include/timing.h signature change touches all three implementations

**Numerical & Timing Ripple:**
- Switching the block reduction to a different summation order changes results slightly - re-validate vs the CPU reference (1e-5 relative)
- Kernel-time scope now excludes buffer zero-init - previously recorded gpu_parallel rows are no longer comparable

**Performance Implications:**
- Shared memory per block drops from 2 KiB to 1 KiB - occupancy may rise; baseline snapshot required before the change
- No change to H2D/D2H volume

**Build-Flag Check:**
- No new flags; all targets still compile with -O3 -arch=sm_86

**Workflow Impacts:**
- Full re-measurement of all three implementations required (~10 minutes of user GPU time)
- Report timing-breakdown figure must be regenerated after the user's re-run

**Mitigation Recommendations:**
- Follow experiment_rollback_plan.md: baseline.csv snapshot + git revert point before the kernel change
- Update analysis/plot_results.py in the same task; regenerate figures after the 👤 user re-run
- Record GPU/driver/toolkit with the new results

**🚨 USER ATTENTION REQUIRED:**
Previously recorded gpu_parallel timings will not be comparable after the harness change. Please confirm you're OK re-running the full benchmark on the GPU machine before we update the report.
```

---

*Template Version: 2.0*  
*Last Updated: 2026-09-15*  
*Adapted for the CUDA Vector Similarity Benchmark from ShipKit templates (Brandon Hancock)*
