# PR Review Template

> **Instructions:** This template provides a systematic code review checklist to ensure CUDA correctness, benchmark integrity, and build discipline before merging. Run this review after completing feature development but before merging to main.

---

## 1. Git Analysis & Change Detection

### Automatic Diff Generation

<!-- AI Agent: Detect git state and generate appropriate diffs -->

**🔍 AI Agent Instructions:**

1. **Detect Current Branch:** Run `git branch --show-current` to identify current branch
2. **Generate Appropriate Diff:**
   - **If on `main`:** Run `git diff HEAD` to show uncommitted changes
   - **If on feature branch:** Run `git fetch origin main && git diff origin/main...HEAD` to show branch changes against latest main
   - **Graceful no-remote fallback:** If there is no `origin` remote (common for coursework repos) or the fetch fails, fall back in this order and continue the review:
     1. `git diff main...HEAD` — compare against the local `main` branch
     2. `git diff HEAD~N` — compare against the last N commits that make up this unit of work (state which N you chose and why)
     3. `git diff HEAD` — uncommitted changes only
   - **Never abort the review because a remote is missing.** Document which comparison base you used in the Git State Analysis below.
3. **List Changed Files:** Run `git diff --name-only [appropriate-range]` to identify all modified files
4. **Categorize Changes:** Group files by type (CUDA kernels, host C++, headers, build files, analysis scripts, results/report)

### Git State Analysis

- **Current Branch:** [Branch name from git analysis]
- **Comparison Base:** [origin/main / local main / HEAD~N / uncommitted changes]
- **Total Files Changed:** [Number from analysis]
- **Lines Added:** [From git diff --stat]
- **Lines Removed:** [From git diff --stat]

### Changed Files by Category

```
📁 CUDA Kernel Changes:
- [ ] src/gpu_serial.cu
- [ ] src/gpu_parallel.cu
- [ ] src/*.cu (any other kernel files)

📁 Host/C++ Changes:
- [ ] src/main.cpp
- [ ] src/cpu_serial.cpp

📁 Header Changes:
- [ ] include/cuda_utils.h (CUDA_CHECK macro)
- [ ] include/timing.h
- [ ] include/data_gen.h
- [ ] include/validation.h

📁 Build Changes:
- [ ] Makefile
- [ ] CMakeLists.txt (if the project uses CMake)

📁 Analysis Changes:
- [ ] analysis/*.py
- [ ] analysis/pyproject.toml
- [ ] analysis/benchmark.mplstyle

📁 Results & Report Changes:
- [ ] results/*.csv
- [ ] report/report.md and figures

📁 Other Changes:
- [ ] ai_docs/** (prep docs, tasks, experiments)
- [ ] [Additional files]
```

> **Scaffolding note:** If parts of the project do not exist yet (e.g., `analysis/` has not been created), mark those categories N/A and review only what exists. A partially scaffolded repo is a normal state early in the build order.

---

## 2. Build & Flags Review

### 🚨 CRITICAL: Compile-Flag Consistency Verification

**Review every build change against benchmark-fairness rules:**

#### Makefile / Build Changes

- [ ] **✅ Clean Build:** `make clean && make` succeeds with no errors (AI may run this — it is a quick compile check)
- [ ] **✅ All Three Targets:** The build still produces all three implementations (CPU serial, GPU serial, GPU parallel) in the benchmark binary (default `vecsim`, or as chosen in `ai_docs/prep/project_name.md`)
- [ ] **✅ Output Path Stable:** Binary still lands in `bin/` (gitignored); any name change is reflected everywhere it is referenced
- [ ] **❌ Violations Found:** [List any build problems]

**Severity:** 🔴 **BLOCKING** — A broken build must never merge

#### Flag Consistency Across Implementations

- [ ] **✅ Identical Optimization Level:** Same `-O3` for every translation unit — no implementation quietly compiled at `-O0`
- [ ] **✅ Identical Architecture Flag:** Same `-arch=sm_XX` for all `.cu` files
- [ ] **✅ No Debug Flags in Default Target:** `-G`, `-g`, `-lineinfo` are absent from the default build (they change kernel performance); a separate `debug` target is acceptable
- [ ] **✅ No Per-File Special-Casing:** No pattern rule that gives one implementation different flags than the others
- [ ] **❌ Violations Found:** [List any flag divergence]

**Severity:** 🔴 **BLOCKING** — Divergent flags invalidate every cross-implementation comparison

---

## 3. CUDA Correctness Gates

### 🚨 CRITICAL: Canonical Quality-Gate Checklist

**Check every changed kernel and host CUDA call against these gates:**

- [ ] **✅ Error Checking:** Every CUDA API call is error-checked via the `CUDA_CHECK(...)` macro; `cudaGetLastError()` + `cudaDeviceSynchronize()` check after every kernel launch
- [ ] **✅ Allocation Pairing:** Every `cudaMalloc` is paired with `cudaFree` — including the 6N-partials buffers (partial dots + partial norms) that live in global memory between the two kernels (spec §13.5); no leaks or errors under `compute-sanitizer` (👤 USER-run on the GPU machine when needed)
- [ ] **✅ `__syncthreads()` Correctness:** Never inside divergent branches; a barrier between every tree-reduction halving stage
- [ ] **✅ Launch Coverage:** Launch configuration matches the spec mapping (§5–§6): grid = 6N blocks × 256 threads, ONE dimension per thread via `dim = (blockIdx.x % 6) * 256 + threadIdx.x`; index arithmetic guarded for any N; kernel 2 covers all N candidates
- [ ] **✅ Shared-Memory Sizing:** Shared-memory allocation consistent with block size (2 × 256 FP32 = 2 KiB per block: `sharedDot[256]` + `sharedNorm[256]`, spec §13.4)
- [ ] **✅ Query Norm Once:** Query norm computed once and reused (spec §11), not recomputed per candidate (unless an intentionally documented naive baseline)
- [ ] **✅ Numerical Parity:** All three implementations agree with the CPU reference within the documented tolerance (project default 1e-5 relative), at every sweep point tested (spec §18)
- [ ] **✅ Timing Integrity:** Warmup run(s), ≥ 5 timed repetitions reported as median, CUDA events for kernel times, separate H2D / kernel-1 / kernel-2 / D2H / end-to-end measurements plus transfer fraction (spec §17), identical seeded input data across all implementations at each sweep point
- [ ] **✅ Flag Consistency:** Consistent compile flags across all three implementations (`-O3`, same `-arch=sm_XX`)
- [ ] **❌ Gate Violations Found:** [List each with file:line]

**Severity:** 🔴 **BLOCKING** — Must fix before merge

> Deep dives: flags → Section 2, timing → Section 4, numerical parity → Section 5. This section is the canonical gate list; the sections below examine the changed code in detail.

---

## 4. Benchmark-Integrity Review

### Timing Placement Verification

- [ ] **✅ Events Bracket Only Each Kernel:** `cudaEventRecord(start)` → launch → `cudaEventRecord(stop)` → `cudaEventSynchronize(stop)` → `cudaEventElapsedTime`; nothing else inside the event pair — with SEPARATE event pairs for kernel 1 (partials) and kernel 2 (cross-block reduction + final cosine)
- [ ] **✅ Phase Timers Are Separate:** H2D transfer, kernel 1, kernel 2, D2H transfer, and end-to-end each measured independently (spec §17) — no phase silently absorbed into another; transfer fraction derivable from the parts
- [ ] **✅ Warmup Preserved:** Warmup run(s) still execute before the timed repetitions (documented count)
- [ ] **✅ Repetition Protocol Preserved:** ≥ 5 timed repetitions reported as median; any change to the repetition count is documented and applied to all implementations at all sweep points
- [ ] **❌ Timing Issues Found:** [List with file:line]

**Severity:** 🔴 **BLOCKING** — Broken timing produces unusable results

### Measurement Fairness

- [ ] **✅ Identical Inputs:** All three implementations consume the same seeded query and candidate data — same seed, same generator path, same 1,536 dimensions — at each sweep point N
- [ ] **✅ Sweep Coverage Preserved:** The candidate-count sweep N ∈ {100, 1,000, 10,000, 100,000} (spec §15) still runs for all implementations; if GPU serial is capped at large N because it is impractically slow, the cap is documented in the results (spec §15.1)
- [ ] **✅ Symmetric Timing Changes:** Any change to what is timed (or how) is applied to ALL THREE implementations, never just one
- [ ] **✅ No Debug Output in Timed Regions:** No `printf` inside kernels, no host I/O (`std::cout`, `fprintf`, CSV writes) between a start/stop timing pair
- [ ] **✅ No Hidden Work Migration:** Allocation, data generation, or query-norm computation has not silently moved into or out of a timed region for one implementation only
- [ ] **❌ Fairness Issues Found:** [List with file:line]

**Severity:** 🔴 **BLOCKING** — Asymmetric measurement invalidates both hypothesis tests (spec §16) and corrupts the crossover analysis (spec §15)

### CSV Schema Stability

- [ ] **✅ Columns Unchanged:** The results CSV schema (column names, order, units) is unchanged — including the sweep-point column (N) and the per-phase columns (H2D, kernel 1, kernel 2, D2H, end-to-end, transfer fraction) — OR
- [ ] **✅ Coordinated Update:** Schema changes come with matching updates to `analysis/` scripts and any docs that describe the schema, in the same changeset
- [ ] **✅ Units Explicit:** New columns state units (ms, comparisons/sec) in the header or docs
- [ ] **✅ Sweep Rows Intact:** One row (or row group) per sweep point survives — the time-vs-N and speedup-vs-N plots and crossover derivation depend on it
- [ ] **❌ Schema Issues Found:** [List with file:line]

**Severity:** 🔴 **BLOCKING** if analysis scripts would break; 🟡 **WARNING** for cosmetic drift

---

## 5. Numerical-Correctness Review

### Validation Coverage

- [ ] **✅ Tolerance Checks Present:** Validation compares GPU serial and GPU parallel scores against the CPU reference with the documented tolerance (project default 1e-5 relative, spec §18)
- [ ] **✅ Validation Passes:** The benchmark binary in quick `--validate` mode reports PASS for all three implementations at the baseline N (AI may run this — it is a quick correctness check); parity at larger sweep points is confirmed during the 👤 USER-run sweep
- [ ] **✅ Tolerance Unchanged:** The tolerance has NOT been loosened; if it was, a written numerical justification exists (e.g., a deliberate accumulation-order change with error analysis)
- [ ] **✅ Edge Cases Guarded:** Zero-norm and denormal cases handled (no division by zero in the cosine denominator)
- [ ] **❌ Validation Issues Found:** [List with file:line]

**Severity:** 🔴 **BLOCKING** — Performance numbers for incorrect code are meaningless

### Floating-Point Change Analysis

```cpp
// Review any changed reduction or accumulation code for:
// 1. Reordered FP additions (tree reduction restructure, per-thread multiple accumulators)
// 2. Changed accumulation precision (float vs double partials)
// 3. Fused-multiply-add differences introduced by code motion
// 4. Removed or weakened bounds guards that let garbage values into a sum
```

- [ ] **✅ Accumulation Changes Flagged:** Any reordering of FP accumulation is called out and re-validated — it is NOT a no-op
- [ ] **✅ Bounds Guards Intact:** No index-arithmetic guard (dimension bounds, `candidateID` range checks in kernel 1, `cand < N` coverage checks in kernel 2) removed or weakened
- [ ] **✅ Parity Re-Confirmed:** Validation re-run after the change, not assumed from before
- [ ] **❌ Issues Found:** [List any numerical concerns]

**Severity:** 🔴 **BLOCKING** — Must resolve before merge

---

## 6. Code Quality Review

### C++/CUDA Code Standards

#### Mandatory Code Patterns

- [ ] **✅ Early Returns:** Host code uses early returns instead of nested if-else pyramids
- [ ] **✅ Resource Cleanup:** Device allocations released on every path — RAII wrapper or a single exit path; no leaked `cudaMalloc` on error returns
- [ ] **✅ Error Handling:** Host-side failures (file I/O, argument parsing, allocation) handled gracefully with clear messages
- [ ] **✅ Named Constants:** Dimensions, blocks-per-candidate, and block size come from one constants header — no magic `1536` / `6` / `256` literals scattered through the code (the candidate count N is a runtime sweep parameter, not a hardcoded literal)
- [ ] **❌ Pattern Violations:** [List any code style issues]

**Severity:** 🟡 **WARNING** — Should fix for maintainability

#### Code Quality Checklist

- [ ] **Proper Error Handling:** All error scenarios handled gracefully
- [ ] **Comprehensive Comments:** Non-obvious kernel logic (reduction stages, index math, warp tricks) documented with comments
- [ ] **No Debug Output Left In:** Stray debug `printf`/`std::cerr` lines removed (intentional program output is fine)
- [ ] **Dead Code Removed:** No commented-out code, `#if 0` blocks, or unused functions
- [ ] **Empty Functions Eliminated:** Functions with empty bodies or placeholder comments removed
- [ ] **Unused Kernels Removed:** Kernel variants kept "for reference" deleted entirely — git history is the reference
- [ ] **Consistent Naming:** Variables, functions, and kernels follow the project naming conventions

**🚨 CRITICAL DEAD CODE PATTERNS TO REMOVE IMMEDIATELY:**

- [ ] **Empty functions** — `void warmup_device() {}` → DELETE entirely
- [ ] **Commented-out kernel experiments** — `#if 0` blocks and commented launches → DELETE, don't preserve
- [ ] **No-op functions** — if the body does nothing, remove the function
- [ ] **Placeholder functions** — remove rather than keep with TODO comments

**Severity:** 🔴 **BLOCKING** — Dead code must be removed, not documented

---

## 7. Analysis-Script Review

### Python Quality Gates (analysis/)

- [ ] **✅ Lint Clean:** `uv run ruff check .` passes with zero findings (AI may run this)
- [ ] **✅ Types Clean:** `uv run mypy .` passes with zero errors (AI may run this)
- [ ] **✅ No `Any` Types:** No explicit `Any` annotations and no functions left untyped so they degrade to `Any`
- [ ] **✅ No Suppression Comments:** No new `# type: ignore` or `# noqa` without a written reason
- [ ] **❌ Quality Issues Found:** [List with file:line]

**Severity:** 🔴 **BLOCKING** — Lint/type errors must be fixed before merge

### Plot & Schema Consistency

- [ ] **✅ Columns Exist:** Every CSV column the scripts reference exists in the current results schema (cross-check against Section 4)
- [ ] **✅ Style Applied:** Plots load `analysis/benchmark.mplstyle` rather than restyling ad hoc
- [ ] **✅ Portable Paths:** Scripts read `results/*.csv` via relative/configurable paths — no hardcoded machine-specific paths
- [ ] **✅ Labels Honest:** Axis labels and units match what the CSV actually contains (ms vs s, log vs linear noted)
- [ ] **❌ Consistency Issues Found:** [List with file:line]

**Severity:** 🔴 **BLOCKING** if scripts break on the current schema; 🟡 **WARNING** for cosmetic issues

---

## 8. Docs & Results Review

### Regeneration Check for Timing-Relevant Changes

**A change is timing-relevant if it touches:** kernels, the timing harness, compile flags, data generation/sizes, sweep points, or repetition/warmup counts.

- [ ] **✅ Results Regenerated:** If timing-relevant code changed, the CSVs in `results/` were regenerated AFTER the change across the full sweep N ∈ {100, 1,000, 10,000, 100,000} (👤 USER-run on the GPU machine — flag as a required user step, do not run the sweep yourself)
- [ ] **✅ Figures Regenerated:** Report figures rebuilt from the fresh CSVs — including the log-log time-vs-N and speedup-vs-N plots
- [ ] **✅ Report Numbers Current:** `report/report.md` cites the regenerated numbers — no stale speedups, and no stale kernel-only / end-to-end crossover points (spec §15.2), presented as current
- [ ] **✅ Run Configuration Recorded:** GPU model, `-arch` flag, sweep points, warmup/repetition counts, and seed recorded alongside the results
- [ ] **❌ Staleness Found:** [List which artifacts are stale and the exact rerun steps]

**Severity:** 🔴 **BLOCKING** if the report presents stale measurements as current; 🟡 **WARNING** if results are merely pending a rerun (list the 👤 USER steps)

### Documentation Quality

- [ ] **✅ Spec Alignment:** Changed behavior still matches the spec (`ai_docs/docs/cuda_vector_similarity_benchmark_spec_final.md`) or the deviation is documented
- [ ] **✅ Prep Docs Updated:** Any affected `ai_docs/prep/` design docs updated (CLI flags, data design, output design)
- [ ] **❌ Documentation Gaps:** [List any missing documentation]

**Severity:** 🟡 **WARNING** — Helpful for maintenance

---

## 9. Environment & Reproducibility Review

### Build & Run Environment

- [ ] **✅ Makefile Variables Documented:** Overridable knobs (`ARCH`, compiler path) documented where they are introduced
- [ ] **✅ Remote-Machine Notes Current:** If build or run steps changed, the SSH/cluster instructions still work (module loads, scheduler notes)
- [ ] **✅ Seeds Deterministic:** Data generation remains seeded and reproducible run-to-run
- [ ] **❌ Config Issues:** [List any configuration problems]

**Severity:** 🟡 **WARNING** — Important for reproducibility on the GPU machine

---

## 10. Issue Summary & Remediation

### 🔴 BLOCKING Issues (Must Fix Before Merge)

- [ ] **Issue 1:** [Description of blocking issue]
  - **Location:** [File and line number]
  - **Fix Required:** [Specific remediation needed]
- [ ] **Issue 2:** [Another blocking issue]
  - **Location:** [File and line number]
  - **Fix Required:** [Specific remediation needed]

### 🟡 WARNING Issues (Should Fix)

- [ ] **Issue 1:** [Description of warning issue]
  - **Location:** [File and line number]
  - **Recommendation:** [Suggested improvement]
- [ ] **Issue 2:** [Another warning issue]
  - **Location:** [File and line number]
  - **Recommendation:** [Suggested improvement]

### ✅ Compliant Areas

- [List areas that fully comply with the quality gates]
- [Highlight particularly good patterns — e.g., a clean reduction, well-factored timing harness]

---

## 11. AI Agent Actions

### Automated Fix Generation

**For each 🔴 BLOCKING issue found:**

**🔍 Project Type Detection:**

<!-- AI Agent: Detect the affected technology first to choose the correct template -->

- [ ] **Check for C++/CUDA:** `Makefile` + `src/*.cu` / `src/*.cpp` / `include/*.h` files
- [ ] **Check for Python:** `analysis/pyproject.toml` + `.py` files
- [ ] **Mixed Changes:** Issues spanning both the benchmark code and the analysis scripts

**🤖 AI Agent Technology-Specific Escalation:**

#### **For C++/CUDA Issues:**

> "I found [X] blocking issues in the C++/CUDA benchmark code that need to be resolved before merging. Would you like me to create a new task document using `task_template.md` to systematically fix these kernel/host issues?"

#### **For Python Analysis Issues:**

> "I found [X] blocking issues in the Python analysis scripts that need to be resolved before merging. Would you like me to create a new task document using `python_task_template.md` to systematically fix these analysis issues?"

#### **For Mixed Issues:**

> "I found blocking issues in both the C++/CUDA code and the Python analysis scripts. Would you like me to create:
>
> - A `task_template.md` task for the C++/CUDA issues
> - A `python_task_template.md` task for the analysis-script issues"

**If user approves task creation:**

1. **Detect issue types:** Categorize issues by technology (C++/CUDA vs Python analysis)
2. **Create appropriate task document(s):**
   - C++/CUDA issues → `task_template.md`
   - Python analysis issues → `python_task_template.md`
3. **Place in correct directory:** `ai_docs/tasks/` with appropriate numbering
4. **Include technology-specific scope:** All relevant issues for that layer
5. **Wait for user approval** before implementing fixes

### Remediation Workflow

- [ ] **Task Document Created:** `ai_docs/tasks/XXX_pr_review_fixes.md`
- [ ] **Issues Documented:** All blocking issues included in task scope
- [ ] **Fix Strategy:** Clear plan for resolving each issue
- [ ] **User Approval:** Task document approved before implementation

---

## 12. Final Review Checklist

### Pre-Merge Validation

- [ ] **🔴 All Blocking Issues Resolved:** No red flag items remaining
- [ ] **🏗️ Build Clean:** `make clean && make` succeeds with no warnings introduced
- [ ] **✔️ Validation PASS ×3:** CPU serial, GPU serial, and GPU parallel all agree within the documented tolerance (project default 1e-5 relative)
- [ ] **🗃️ Git State Clean:** All changes committed (and pushed, if a remote exists)
- [ ] **🔍 Final Diff Review:** One last review of the complete changeset
- [ ] **📋 Checklist Complete:** All sections of this review completed
- [ ] **✅ Ready for Merge:** Code meets all quality gates and benchmark-integrity standards

### Post-Review Actions

- [ ] **Create PR (if remote exists):** With summary of changes and review results; otherwise merge the local branch
- [ ] **Request Second Review:** If additional review is needed
- [ ] **👤 Re-run Full Benchmark:** USER runs the full sweep on the target GPU machine after merge (machine-state consistency and cluster etiquette — never AI-run)
- [ ] **Archive Results:** Fresh CSVs committed to `results/` and figures regenerated

---

## 13. AI Agent Instructions

### Review Execution Protocol

**🚨 MANDATORY: Always follow this exact sequence:**

1. **GIT ANALYSIS FIRST (Required)**
   - [ ] **Detect Current Branch:** Use `git branch --show-current`
   - [ ] **Generate Appropriate Diff:** origin/main if available; otherwise the no-remote fallback chain (local main → HEAD~N → HEAD)
   - [ ] **Document Comparison Base:** State exactly what the diff is measured against
   - [ ] **List All Changed Files:** Categorize by type and impact
   - [ ] **Document Git State:** Fill in the Git State Analysis section

2. **CUDA & BUILD GATES SECOND (Critical)**
   - [ ] **Run the Canonical Gates:** Check every changed kernel and CUDA call against Section 3
   - [ ] **Flag Gate Violations:** Mark as 🔴 BLOCKING immediately
   - [ ] **Verify Flag Consistency:** Same `-O3` and `-arch=sm_XX` across all three implementations
   - [ ] **Check Benchmark Integrity:** Timing placement, warmup, identical inputs, CSV schema

3. **QUALITY REVIEW THIRD (Comprehensive)**
   - [ ] **Numerical Correctness:** Tolerance checks present, `--validate` passes, no loosened tolerance
   - [ ] **Code Standards:** Early returns, cleanup paths, named constants, comments on tricky kernel logic
   - [ ] **Analysis Scripts:** ruff/mypy clean, no `Any`, plots consistent with the CSV schema
   - [ ] **Docs & Results:** Regeneration needed? Stale numbers cited anywhere?

4. **ISSUE DOCUMENTATION FOURTH (Systematic)**
   - [ ] **Categorize by Severity:** 🔴 BLOCKING vs 🟡 WARNING
   - [ ] **Provide Specific Locations:** File names and line numbers for each issue
   - [ ] **Include Fix Recommendations:** Clear guidance for resolving each issue
   - [ ] **Prioritize by Impact:** Most critical issues first

5. **REMEDIATION OFFER FIFTH (Automated)**
   - [ ] **Ask About Task Creation:** For any blocking issues found
   - [ ] **Create Task Document:** If user approves, use `task_template.md` / `python_task_template.md`
   - [ ] **Wait for Approval:** Never start fixes without user approval
   - [ ] **Document Process:** Track remediation progress

### Critical Detection Rules

#### 🔴 **AUTOMATIC BLOCKING CONDITIONS:**

- **Unchecked CUDA API Call:** ANY changed line calling a CUDA API without `CUDA_CHECK(...)`
- **Unchecked Kernel Launch:** A kernel launch without `cudaGetLastError()` + `cudaDeviceSynchronize()` check after it
- **Removed/Weakened Bounds Guard:** Any guard on dimension or candidate indexing removed or loosened
- **Asymmetric Timing Change:** Timing changed for one implementation but not the others
- **Loosened Tolerance:** Validation tolerance loosened without written numerical justification
- **Commented-Out Code Left In:** `#if 0` blocks, commented launches, or dead functions remaining in the changeset
- **Build Failure:** `make clean && make` does not succeed
- **Validation FAIL:** Any implementation outside the 1e-5 relative tolerance

#### 🟡 **AUTOMATIC WARNING CONDITIONS:**

- **Magic Numbers Introduced:** Literal `1536` / `6` / `256` values instead of the named constants, or a hardcoded candidate count where the runtime sweep parameter belongs
- **Missing Comments on Tricky Code:** Reduction stages or index math with no explanation
- **Uncoordinated CSV Drift:** Cosmetic schema changes without doc updates
- **Stale Results Pending:** Timing-relevant change merged with results rerun still outstanding (list the 👤 USER steps)
- **Style Violations:** Nested if-else pyramids, inconsistent naming, ad-hoc cleanup paths
- **Unexplained Perf Shift:** Quick sanity timing differs noticeably from the last recorded numbers with no stated cause

### Command-Execution Boundaries

- ✅ **AI MAY run:** `make` / `nvcc -c` compile checks, the binary in quick `--validate` mode, short single-run timing sanity checks, `uv run ruff check` / `uv run mypy` on `analysis/`
- ❌ **AI MUST NOT run:** full benchmark sweeps, profiling sessions (`nsys`, `ncu`, `compute-sanitizer`), anything submitted to a cluster scheduler (`sbatch`/`srun`), or long jobs on shared login nodes — these are 👤 USER-run steps, because benchmark runs must be controlled by the user for machine-state consistency (thermal, contention) and cluster etiquette

### Communication Standards

- [ ] **Be Specific:** Always include file locations and line numbers
- [ ] **Be Actionable:** Provide clear steps to resolve each issue
- [ ] **Be Prioritized:** Address blocking issues first
- [ ] **Be Constructive:** Highlight good patterns alongside issues
- [ ] **Be Comprehensive:** Don't skip any section of the review
- [ ] **Be Decisive:** Delete dead code, don't just document it

### Dead Code Detection Protocol

- [ ] **🔍 SCAN FOR**: Functions with empty bodies or comment-only bodies
- [ ] **🔍 SCAN FOR**: `#if 0` blocks and commented-out kernel launches
- [ ] **🔍 SCAN FOR**: Kernel variants and helpers that nothing calls
- [ ] **🔍 SCAN FOR**: Unused includes and declarations after function removal
- [ ] **⚡ ACTION**: DELETE immediately, don't suggest documentation updates
- [ ] **⚡ ACTION**: Remove associated declarations from `include/` when functions are deleted

**Example of Correct Dead Code Handling:**

```cpp
// ❌ WRONG RESPONSE: "Update the comment in the empty function"
void warmup_device() {
    // Warmup no longer needed — the timing harness performs its own warmup run.
}

// ✅ CORRECT RESPONSE: "DELETE this function entirely"
// Remove the function, remove its declaration from include/, remove every call site.
```

### Quality Assurance

- [ ] **Double-Check the Gates:** Verify every changed kernel and CUDA call against the Section 3 checklist
- [ ] **Validate Git Analysis:** Ensure the diff covers all actual changes (and the fallback base was sensible)
- [ ] **Confirm Issue Severity:** Verify blocking vs warning classifications
- [ ] **Review Fix Recommendations:** Ensure suggestions are technically sound CUDA/C++

---

_Template Version: 2.0_
_Last Updated: 2026-09-15_

*Adapted for the CUDA Vector Similarity Benchmark from ShipKit templates (Brandon Hancock)*
