# Bug Triage & Fix Template

> **Goal:** Get to the solution fast. Start with quick triage, expand only if needed.

---

## 🚨 STEP 1: Critical Info (REQUIRED)

**What's the actual error?**

- **Error message:** [Exact error text — compiler diagnostic, `cudaError` string, or failed-validation output]
- **When it happens:** [Compile time, program start, first kernel launch, D2H copy, validation step]
- **Where you see it:** [Compiler output, runtime stderr, wrong numbers in the results table, `compute-sanitizer` report]
- **Environment:**
  - **GPU model & compute capability:** [e.g., RTX 4090, sm_89 — from `nvidia-smi` / `deviceQuery`]
  - **Driver version:** [`nvidia-smi` header]
  - **CUDA toolkit version:** [`nvcc --version`]
  - **Host compiler:** [e.g., g++ 13.2]
  - **Local or remote/cluster:** [SSH GPU box, university cluster login/compute node, SLURM job]

**Can you reproduce it?**

- [ ] Always happens
- [ ] Sometimes happens
- [ ] Only under specific conditions: [describe — e.g., only in the GPU parallel implementation, only at the larger sweep points (N = 10,000 / 100,000), only on the cluster]

---

## ⚡ STEP 2: Quick Assessment

Based on error message, this looks like:

- [ ] **Build Error** (nvcc or host compiler: syntax, template, obvious one-liner)
- [ ] **Missing Include / Link Error** (header not found, undefined reference, missing library or `-Iinclude` flag)
- [ ] **Launch-Configuration or `cudaError` Issue** (illegal memory access, invalid argument, launch failure — e.g., 6N-grid arithmetic errors, kernel-1/kernel-2 buffer mismatches)
- [ ] **Numerical Mismatch** (GPU scores disagree with the CPU reference beyond tolerance)
- [ ] **Complex System Issue** (performance regression, intermittent failure — requires deeper investigation)

---

## 🎯 STEP 3: Immediate Action

### IF BUILD ERROR:

**Fix it now:** [Provide direct solution]

- Read the FIRST diagnostic only — nvcc and g++ cascade follow-on errors from one root cause.
- Remember `.cu` files compile through nvcc and `.cpp` files through the host compiler; device-only constructs (`__global__`, `<<<...>>>`, `__shared__`) belong in `.cu` files.

### IF MISSING INCLUDE / LINK ERROR:

**Check these files exist and are wired into the build:**

```bash
# Verify the headers and sources the Makefile expects
ls include/ src/
make -n                      # dry-run: confirm every source participates and -Iinclude is passed
nvcc --version               # confirm the toolkit is on PATH (on clusters: module load cuda)
grep -n "cuda_utils.h\|timing.h\|data_gen.h\|validation.h" src/*.cpp src/*.cu
```

### IF LAUNCH-CONFIGURATION OR `cudaError` ISSUE:

**Run these checks in order:**

1. **`CUDA_CHECK` coverage:** every CUDA API call wrapped, plus `CUDA_CHECK(cudaGetLastError())` and `CUDA_CHECK(cudaDeviceSynchronize())` after every kernel launch — an unchecked call lets the real error surface far from its cause.
2. **Sanitizer:** `compute-sanitizer --tool memcheck ./bin/vecsim --validate` — pinpoints out-of-bounds and misaligned accesses. Build with `-lineinfo` so the report shows file:line.
3. **Grid mapping & bounds guards:** kernel 1's grid must be **6N blocks × 256 threads** (one dimension per thread). Verify the chunk arithmetic: `candidateID = blockIdx.x / 6`, `chunkID = blockIdx.x % 6`, `dim = chunkID * 256 + threadIdx.x` (spec §5–§6) — swapped `/`/`%` reads another candidate's dimensions. Then check kernel 2: its grid must cover all N candidates, and the partials buffers must hold 6N dots + 6N norms (a size mismatch here is a classic illegal-access source).
4. **`__syncthreads()` placement:** never inside a divergent branch; a barrier between every reduction stage.
5. **Kernel `printf`** (temporary — remove after): `if (blockIdx.x == 0 && threadIdx.x == 0) printf("dot=%f\n", dot);`
6. **`cuda-gdb`** to step through the failing kernel when the above don't localize it.

### IF NUMERICAL MISMATCH:

**Verify these before touching kernel math:**

- Tolerance is **1e-5 relative** — parallel reductions reorder FP32 additions, so bitwise equality is NOT expected (spec §18).
- Identical seeded input data across all three implementations (same seed → same vectors).
- Kernel 1's shared-memory tree reduction sums the entire block (every stage barriered, no stage skipped).
- Kernel 2 sums exactly the 6 partials belonging to each candidate (offset `candidateID * 6`) — an off-by-one here mixes candidates' partials.
- The query norm is computed **once** (§11) and applied consistently in all three implementations.

### IF COMPLEX:

→ **Continue to Deep Investigation** (below)

---

## 🔍 DEEP INVESTIGATION (Only for Complex Issues)

### Step A: Systematic Codebase Exploration

**🔍 Investigation Process:**

<!-- AI Agent: Use these tools systematically to understand the codebase -->

1. **Find All Related Code** (Use codebase_search)
   - [ ] Search for error-related patterns: `"how does [failing kernel] work?"`
   - [ ] Search for similar implementations: `"where is [reduction pattern] used elsewhere?"`
   - [ ] Search for data flow: `"how does data flow through [host → device → host path]?"`

2. **Map Component Relationships** (Use codebase_search + read_file)
   - [ ] Identify all headers/dependencies of the failing translation unit
   - [ ] Trace data flow upstream (what fills these host and device buffers?)
   - [ ] Trace data flow downstream (what consumes the similarity scores?)
   - [ ] Check for logic duplicated across the three implementations that has drifted apart

3. **Understand Architectural Context** (Use codebase_search)
   - [ ] Search: `"what is the architecture of [the timing harness]?"`
   - [ ] Search: `"how do [gpu_parallel.cu] and [validation.h] interact?"`
   - [ ] Check for established patterns this code should follow (`CUDA_CHECK` macro, timing helpers, seeded data generation)

### Step B: Root Cause Analysis

**📍 Error Location:** [File, function/kernel, line number]

**🔄 Complete Flow Analysis:**

```
[CLI arg] → [data gen] → [H2D copy] → [kernel 1] → [partials] → [kernel 2] → [D2H copy] → [validation] → [ERROR POINT]
                ↓             ↓             ↓                        ↓
        [Expected Data]  [Expected Bytes]  [Expected 6N Partials]   [Expected Scores]
                ↓             ↓             ↓                        ↓
        [Actual Data]    [Actual Bytes]    [Actual 6N Partials]     [Actual Scores]
```

**🚨 Discrepancy Analysis:**

- **Expected behavior:** [what should happen]
- **Actual behavior:** [what actually happens]
- **Break Point:** [where the divergence begins]
- **Root Cause:** [why the divergence happens]

### Step C: System Context Investigation

**🏗️ Architectural Assessment:**

<!-- AI Agent: Use codebase_search to understand system context -->

1. **Design Patterns Check:**
   - [ ] Is this following the established CUDA idioms in the codebase (`CUDA_CHECK`, `timing.h` helpers, contiguous data layout)?
   - [ ] Are there better examples of this pattern elsewhere (the other two implementations)?
   - [ ] Is this function trying to do too much (SRP violation)?

2. **Dependency Analysis:**
   - [ ] Are all required headers properly included/configured?
   - [ ] Are there toolkit/driver version conflicts, or an `-arch=sm_XX` flag that mismatches the GPU's compute capability?
   - [ ] Are environment/module settings properly set (PATH to nvcc, `module load cuda` on the cluster)?

3. **Data Flow Integrity:**
   - [ ] Is data properly validated at each step (element counts vs byte counts in every `cudaMemcpy`)?
   - [ ] Are error cases handled gracefully (`CUDA_CHECK` on every call, post-launch checks)?
   - [ ] Is buffer ownership/lifetime consistent with the rest of the program (allocate, use, free — in that order)?

### Step D: Code Quality & Best Practices Review

**🔧 Engineering Standards Check:**

<!-- AI Agent: Look for systematic code quality issues -->

1. **Code Quality Issues:**
   - [ ] Missing CUDA error handling (unchecked API calls, no `cudaGetLastError()` after launches)
   - [ ] Host/device size mismatches (bytes vs element counts, `sizeof(float)` omitted)
   - [ ] Inconsistent naming conventions
   - [ ] Complex functions that should be broken down

2. **Best Practices Violations:**
   - [ ] Tight coupling between timing code and computation code
   - [ ] Missing validation/sanitization of CLI inputs
   - [ ] Poor separation of concerns (data generation mixed into kernel launch wrappers)
   - [ ] Inadequate logging/debugging support

3. **Performance/Reliability Issues:**
   - [ ] Race conditions in reductions (missing or misplaced `__syncthreads()`)
   - [ ] Uncoalesced or inefficient global-memory access patterns
   - [ ] Resource leaks (`cudaMalloc` without `cudaFree`, undestroyed cudaEvents)
   - [ ] Timing hazards (asynchronous launches measured without synchronization)

### Step E: Comprehensive Solution Analysis

**🎯 Solution Options (Expanded):**

#### Option 1: [Surface Fix Name]

**What:** [Brief description]
**How:** [Implementation steps]
**Investigation Results:** [What codebase analysis revealed]
**Scope:** [Simple/Complex - determines escalation path]
**Pros:** ✅ [Advantages based on codebase context]
**Cons:** ❌ [Risks based on system understanding]
**Risk:** Low/Medium/High
**Engineering Quality:** [Does this follow best practices?]

#### Option 2: [Systematic Fix Name]

**What:** [Brief description]
**How:** [Implementation steps with codebase context]
**Investigation Results:** [What architectural analysis showed]
**Scope:** [Simple/Complex - determines escalation path]
**Pros:** ✅ [Advantages for long-term maintainability]
**Cons:** ❌ [Implementation complexity/time cost]
**Risk:** Low/Medium/High
**Engineering Quality:** [How this improves overall system design]

#### Option 3: [Refactor/Redesign Name]

**What:** [Brief description of systematic improvement]
**How:** [Steps to properly restructure based on patterns found]
**Investigation Results:** [What patterns analysis revealed should be done]
**Scope:** [Simple/Complex - determines escalation path]
**Pros:** ✅ [Long-term benefits and prevention of similar issues]
**Cons:** ❌ [Scope and effort required]
**Risk:** Medium/High
**Engineering Quality:** [How this aligns with best practices]

### Step F: System Impact Assessment

**🌊 Cascade Effect Analysis:**

- **Immediate Impact:** [Implementations/files directly affected by this fix]
- **Downstream Impact:** [Does this change timing behavior? Do results/ CSVs and report figures need regeneration?]
- **Test Coverage Needed:** [What needs verification beyond the immediate fix — `--validate` parity across all three implementations, sanitizer run]
- **Re-run Considerations:** [👤 USER re-runs full benchmark sweeps if timing-affecting code changed — the AI does not launch long sweeps or cluster jobs]

### Recommended Solution & Implementation Strategy

**🎯 RECOMMENDED:** [Option X] because [reasoning based on comprehensive analysis]

**📋 Implementation Decision:**

#### 🚀 IF SIMPLE FIX (1-2 lines of code):

**Ready to implement:** [1-2 line fix description]
**Action:** "I found the issue - it's a simple [description]. Here's the fix: [show fix]. Can I implement this for you right now?"

#### 📋 IF COMPLEX FIX (3+ lines or multiple files):

**Requires task planning:** [Multi-line/file change description]

**For C++/CUDA Issues:**
**Action:** "This requires [brief description of scope]. Can I create a new task using `task_template.md` to properly plan and implement this fix?"

**For Analysis-Script (Python) Issues:**
**Action:** "This requires [brief description of scope]. Can I create a new task using `python_task_template.md` to properly plan and implement this fix?"

---

## 📋 Implementation Checklist

**Before fixing:**

- [ ] Create backup/branch
- [ ] Understand exact change needed
- [ ] Know how to test the fix (rebuild + `./bin/vecsim --validate`; sanitizer if memory-related)

**After fixing:**

- [ ] Test the specific error case
- [ ] Check for similar issues elsewhere (the same mistake often exists in the other two implementations)
- [ ] Verify no new errors introduced (clean build, validation passes, sanitizer still clean)

---

## 🚫 Common Template Mistakes to Avoid

**DON'T:**

- ❌ Fill out every section if not needed
- ❌ Speculate without error details
- ❌ Over-analyze simple typos
- ❌ Write essays when a quick fix will do

**DO:**

- ✅ Get error message first
- ✅ Start with simplest explanation
- ✅ Expand only if actually complex
- ✅ Focus on action over analysis

---

**💡 Remember:** Most bugs are simple. Start simple, expand only if needed.

---

*Template Version: 2.0 | Last Updated: 2026-09-15*

*Adapted for the CUDA Vector Similarity Benchmark from ShipKit templates (Brandon Hancock)*
