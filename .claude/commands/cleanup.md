# Codebase Cleanup Analysis Template (C++/CUDA)

> **Purpose:** Comprehensive hygiene audit of the CUDA Vector Similarity Benchmark's C++/CUDA code (`src/`, `include/`, `Makefile`) to identify dead code, stray debug output, warning noise, orphaned build artifacts, and cleanup opportunities. This template generates a detailed findings report that gets handed off to `task_template.md` for implementation.

> **Scope:** This template is designed for the C++/CUDA benchmark code only. For the Python analysis scripts in `analysis/`, use the `cleanup_python.md` template instead.

---

## 🔍 PHASE 1: Pre-Analysis Setup

### Project Context Analysis

<!-- AI Agent: Analyze the current project to understand its structure and existing tooling -->

#### Technology & Architecture

<!--
AI Agent: Analyze the project to fill this out.
- Check `Makefile` for build flags, `-arch=sm_XX` setting, and targets.
- Check `src/` for the three implementations: cpu_serial.cpp, gpu_serial.cu, gpu_parallel.cu (+ main.cpp).
- Check `include/` for shared headers: cuda_utils.h (CUDA_CHECK macro), timing.h, data_gen.h, validation.h.
- Check `bin/` for built binaries and `results/` for CSV outputs.
- Check the spec at ai_docs/docs/cuda_vector_similarity_benchmark_spec_final.md for intended design.
- If `src/` and `Makefile` do not exist yet, STOP: the project has not been scaffolded — there is nothing to clean (see ai_docs/prep/roadmap.md).
-->

- **Project Type:** [C++/CUDA benchmark - confirmed by presence of `Makefile`, `src/*.cu`, `src/*.cpp`]
- **Implementation Set:** [CPU serial / GPU serial / GPU parallel — confirm all three are present and share `main.cpp` + headers]
- **Toolchain & Versions:** [e.g., nvcc 12.4, g++ 13.2, driver from `nvidia-smi`]
- **Build Flags:** [e.g., `-O3 -std=c++17 -arch=sm_75 -lineinfo` — record, DO NOT change]
- **Data & Validation:** [Seeded generation via `include/data_gen.h`; CPU-reference parity check via `include/validation.h` at 1e-5 relative tolerance]
- **Timing:** [cudaEvent timing per kernel + host-side timing via `include/timing.h`; H2D / kernel-1 / kernel-2 / D2H / end-to-end split + transfer fraction (spec §17); median of repeats]
- **Key Architectural Patterns:** [`CUDA_CHECK` macro on every CUDA API call, contiguous float arrays, two-kernel parallel reduction (block-level shared-memory tree in kernel 1, cross-block reduction in kernel 2, 6N-partials buffers between them)]
- **Relevant Existing Helpers:** [e.g., `include/cuda_utils.h` for error checking, `include/timing.h` for repetition/warmup control]

#### Current Directory Structure

```
# AI Agent: Run tree command or list_dir to understand project layout
[Project structure overview: src/, include/, analysis/, results/, report/, bin/, Makefile]
```

#### Existing Development Tooling

- **Build System:** [Makefile with nvcc; list targets: all, clean, etc. Stay CMake-tolerant if a CMakeLists.txt exists]
- **Warning Flags:** [Are `-Wall -Wextra` already in the host compile flags? Note but DO NOT add to the Makefile during analysis]
- **Static Analysis:** [`cppcheck` / `clang-tidy` — available on this machine? Check, don't assume]
- **Sanitizer:** [`compute-sanitizer` — ships with the CUDA toolkit; confirm availability]
- **Where Builds Run:** [Local Linux GPU box vs remote/cluster over SSH — this macOS machine has no CUDA toolchain; run build commands where the project builds (see `setup_environment.md`)]
- **Version Control:** [git status clean? Any build artifacts already tracked?]

---

## 🛠️ PHASE 2: Analysis Tool Availability Check

### ⚠️ CRITICAL: Do NOT Modify Build Configuration

<!-- AI Agent: NEVER modify the Makefile's flags or -arch settings during cleanup -->

**🚨 FORBIDDEN ACTIONS:**

```bash
# NEVER modify these during cleanup:
# ❌ Makefile optimization flags - DO NOT change -O3 or add/remove flags
# ❌ Makefile -arch=sm_XX setting - it matches the target GPU; changing it invalidates all recorded results
# ❌ Numerical code "style" - DO NOT reorder floating-point accumulations, "simplify" the
#    reduction, change float to double, or touch tolerance values during ANALYSIS
# ❌ Timing methodology - DO NOT "clean up" warmup runs, repetition counts, or event placement
```

**🛡️ SAFETY RULE: Work With the Existing Build**
The project has a working Makefile whose flags were chosen deliberately (same `-O3` and `-arch` across all three implementations for a fair comparison). **Any modification to build flags changes the generated code and silently invalidates every timing result already recorded in `results/`.** Numerical code is measurement code: reordering FP32 accumulations changes results within tolerance and reads as a regression.

**✅ ALLOWED: Use Existing/Standard Analysis Tools**
Check what is actually installed before planning sweeps:

```bash
# Check tool availability (report, don't install on shared cluster nodes):
nvcc --version                        # CUDA toolkit present?
make --version                        # build system present?
command -v cppcheck && cppcheck --version        # optional static analysis
command -v clang-tidy && clang-tidy --version    # optional static analysis
command -v compute-sanitizer                     # memory checking (ships with the toolkit)
```

**✅ GRACEFUL DEGRADATION:**

```bash
# If cppcheck/clang-tidy are missing, SKIP those sweeps and note it in the report.
# NEVER install system packages on a shared cluster login node.
# NEVER add new tools to the Makefile during cleanup analysis.
```

---

## 🕵️ PHASE 3: Comprehensive Analysis Execution

### Project Type Detection & Commands

<!--
AI Agent: CRITICAL - Always detect project type first before running any commands!
-->

#### Step 1: Detect Project Type

```bash
# Check for project type indicators
ls -la | grep -E "(Makefile|CMakeLists\.txt)" && ls src/*.cu src/*.cpp 2>/dev/null

# For this cleanup template: Focus on the C++/CUDA benchmark code only
# Confirmed by presence of: Makefile, src/*.cu, src/*.cpp, include/*.h
```

**🚨 MANDATORY PROJECT TYPE VALIDATION:**

- [ ] **C++/CUDA Project Confirmed:** `Makefile` + `src/*.cu` + `include/*.h` present
- [ ] **Use Build Commands:** `make`, `make clean`, one-off `nvcc -c` / `g++ -c` compile checks
- [ ] **Skip if Analysis Scripts:** If the target is `analysis/*.py`, use the `cleanup_python.md` template instead
- [ ] **Command-execution rule:** ✅ AI may run `make`, quick `./bin/vecsim --validate` runs, and greps; ❌ AI must NOT run long benchmark sweeps, profilers (`nsys`, `ncu`), or cluster jobs (`sbatch`/`srun`) — those are 👤 USER steps

#### Step 2: Analysis Commands Sequence (C++/CUDA Only)

<!-- AI Agent: Only run these commands after confirming C++/CUDA project type; run build commands on the machine where the project builds -->

**1. Full Rebuild With Warnings Captured:**

```bash
# Clean rebuild, capturing every diagnostic
make clean && make 2>&1 | tee cleanup-build-warnings.txt
grep -icE "warning|error" cleanup-build-warnings.txt

# If the Makefile does not already pass -Wall -Wextra, run one-off warning sweeps
# WITHOUT touching the Makefile (compile to /dev/null, discard objects):
g++  -std=c++17 -O3 -Wall -Wextra -Iinclude -c src/cpu_serial.cpp -o /dev/null
g++  -std=c++17 -O3 -Wall -Wextra -Iinclude -c src/main.cpp       -o /dev/null
nvcc -std=c++17 -O3 -Xcompiler "-Wall -Wextra" -Iinclude -c src/gpu_serial.cu   -o /dev/null
nvcc -std=c++17 -O3 -Xcompiler "-Wall -Wextra" -Iinclude -c src/gpu_parallel.cu -o /dev/null
```

**2. Static Analysis (IF Available — Graceful Skip If Not):**

```bash
# cppcheck: works on both .cpp and (approximately) .cu host code
if command -v cppcheck >/dev/null 2>&1; then
  cppcheck --enable=warning,style,unusedFunction --inline-suppr -Iinclude src/ include/ 2> cleanup-cppcheck.txt
else
  echo "cppcheck not installed - SKIPPING static analysis sweep (note in report; do not install on shared nodes)"
fi

# clang-tidy: host-side .cpp files only - it does not understand kernel launch syntax without extra setup
if command -v clang-tidy >/dev/null 2>&1; then
  clang-tidy src/*.cpp -- -std=c++17 -Iinclude 2>/dev/null | head -50
else
  echo "clang-tidy not installed - SKIPPING (note in report)"
fi
```

**3. Unused-Function / Dead-Kernel Detection:**

```bash
# List every kernel definition
grep -n "__global__" src/*.cu

# For each kernel name found, count launch sites (a kernel with zero <<<...>>> launches is dead)
grep -rn "cosineKernel<<<\|reduceKernel<<<" src/   # substitute actual kernel names

# List functions declared in headers, then search for call sites
grep -n "^[a-zA-Z].*(" include/*.h
# For each declared function: grep -rn "functionName(" src/ include/ — declaration+definition only means dead code
```

**4. Stray Debug Output in Kernels and Hot Paths:**

```bash
# printf inside device code is almost always leftover debugging - and inside a TIMED kernel it skews measurements
grep -n "printf(" src/*.cu

# std::cout / fprintf in timing loops and kernel-launch wrappers (main.cpp's final results table is intentional)
grep -rn "std::cout\|fprintf(stderr\|printf(" src/*.cpp | grep -v "results table\|report"
```

**5. TODO / FIXME / Commented-Out Code:**

```bash
# Leftover markers
grep -rn "TODO\|FIXME\|XXX\|HACK" src/ include/ Makefile

# Commented-out statements (heuristic: comment lines ending in ; or containing <<<)
grep -rnE "^\s*//.*;\s*$|^\s*//.*<<<" src/ include/ | head -30
```

**6. Orphaned Build Artifacts:**

```bash
# Object files outside expected locations, stale binaries
find . -name "*.o" -not -path "./bin/*"
ls -la bin/ 2>/dev/null      # binaries not matching current Makefile targets (default binary: vecsim,
                             # or as chosen in ai_docs/prep/project_name.md)

# Artifacts that slipped past .gitignore
git status --porcelain | grep -E "\.o$|^\?\? bin/" || echo "No stray artifacts tracked"
```

**7. Header-Include Hygiene:**

```bash
# List includes per file
grep -Hn "#include" src/*.cpp src/*.cu include/*.h

# For each project header included, verify the including file actually uses a symbol from it,
# e.g.: does gpu_serial.cu include data_gen.h but never call generate_* ?
grep -n "#include \"data_gen.h\"" src/*.cu && grep -n "generate_" src/gpu_serial.cu
# Repeat per header. Flag includes whose symbols never appear in the including file.
```

**8. Makefile Target Hygiene:**

```bash
# List declared targets
grep -E "^[a-zA-Z_.-]+:" Makefile

# Dry-run each target to confirm it still resolves (no edits, -n only)
make -n all && make -n clean
# Flag: targets referencing deleted sources, duplicate rules, missing .PHONY declarations,
# clean rules that miss generated files. REPORT ONLY - do not edit flags.
```

---

## 📊 PHASE 4: Findings Report Generation

### ⚠️ IMPORTANT: Configuration Files Are NOT Issues

<!-- AI Agent: DO NOT categorize working build configuration as problems to fix -->

**🚨 NEVER Report These As Issues:**

- ❌ Makefile flags that produce a working, warning-considered build
- ❌ The `-arch=sm_XX` setting (it matches the target GPU — not a "hardcoded value to generalize")
- ❌ Deliberate numerical choices (FP32, accumulation order, tolerance constants)
- ❌ The intentionally naive GPU serial implementation (1 block × 1 thread is the experiment, not a bug)
- ❌ A documented GPU-serial cap at the largest sweep points (spec §15.1) — a deliberate, recorded decision, not dead code
- ❌ "Missing" abstractions — three small, explicit implementations beat a clever shared template here

**✅ ONLY Report Actual Code Issues:**

- Genuinely dead kernels/functions with zero launch/call sites
- Debug `printf`/`std::cout` left inside kernels or timed regions
- Real compiler warnings pointing at real defects
- Orphaned artifacts and includes nothing uses

**Remember:** utility headers kept for planned experiments are intentional — a helper in `include/` with no current caller may exist for the pre-normalized-vectors variant or a block-size sweep (`ai_docs/experiments/`). Flag it, but default to KEEP.

### 🔴 Critical Issues (Fix Immediately)

<!-- AI Agent: Categorize findings by severity -->

**Measurement-Corrupting Issues:**

- [ ] **File:** [path] - **Issue:** [e.g., debug `printf` inside the timed parallel kernel — skews every recorded kernel time] - **Impact:** [invalidates results/ data]
- [ ] **File:** [path] - **Issue:** [e.g., inconsistent flags: one implementation compiled without `-O3`] - **Impact:** [unfair comparison]

**Build-Breaking or Defect-Indicating Warnings:**

- [ ] **Warning:** [e.g., "control reaches end of non-void function", uninitialized variable, sign-compare in a bounds guard]
- [ ] **Broken Targets:** [Makefile targets referencing deleted sources]
- [ ] **Tracked Artifacts:** [.o files or bin/ binaries committed to git]

### 🟠 High Priority Issues (Fix Soon)

**Dead Code (High Confidence):**

- [ ] **Dead Kernel:** [file] defines `__global__` [kernel] but no launch site exists
- [ ] **Dead Function:** [file] defines [function] with zero call sites across src/ and include/
- [ ] **Unused Variables:** [file] declares [variable] the compiler flags as unused
- [ ] **Stray Debug Output:** [file] prints per-iteration state from a launch wrapper or timing loop

**Error-Handling Gaps Found During Sweep:**

- [ ] **Unchecked CUDA Call:** [file:line] calls [cudaMalloc/cudaMemcpy/...] without `CUDA_CHECK`
- [ ] **Missing Post-Launch Check:** [file] launches [kernel] without `cudaGetLastError()` + sync check

### 🟡 Medium Priority Issues (Improvement Opportunities)

**Header & Include Hygiene:**

- [ ] **Unused Include:** [file] includes [header] but uses none of its symbols
- [ ] **Unused Helper in include/:** [header] declares [function] with no current caller — ⚠️ verify it is not reserved for a planned experiment before recommending removal
- [ ] **Missing Include-Guard Consistency:** [header] uses a guard style different from the others

**Code Organization:**

- [ ] **Misplaced Files:** [file] should be in [src/ or include/] not [current location]
- [ ] **Naming Inconsistencies:** [file/function] doesn't follow the project convention
- [ ] **Large Functions:** [function] is [size] lines, consider splitting setup/launch/teardown

**Build Hygiene:**

- [ ] **Orphaned Artifacts:** [.o files outside bin/, stale binaries from renamed targets]
- [ ] **Makefile Tidiness:** [missing .PHONY, clean target missing generated files] — report only, never touch flags

### 🟢 Low Priority Issues (Nice to Have)

**Code Style & Consistency:**

- [ ] **TODO/FIXME Comments:** [count] markers found: [list]
- [ ] **Commented-Out Code:** [file] carries dead statements — remove entirely, git has history
- [ ] **Comment Quality:** kernels missing a one-line contract comment (grid mapping, what each thread does)

**Modern C++ Patterns (Host Code Only):**

- [ ] **Raw new/delete on Host:** [file] could use `std::vector<float>` for host buffers
- [ ] **Magic Numbers:** [file] repeats a literal that `data_gen.h`/CLI constants already define

---

## 📋 PHASE 5: Action Plan Summary

### Files Requiring Attention

<!-- AI Agent: Create actionable summary organized by file -->

**High Impact Files (Fix First):**

1. **[file-path]** - [count] critical issues: [brief summary]
2. **[file-path]** - [count] critical issues: [brief summary]
3. **[file-path]** - [count] critical issues: [brief summary]

**Medium Impact Files:**

1. **[file-path]** - [count] medium issues: [brief summary]
2. **[file-path]** - [count] medium issues: [brief summary]

**Low Impact Files:**

1. **[file-path]** - [count] minor issues: [brief summary]

### Estimated Cleanup Impact

**🎯 REALISTIC IMPACT ASSESSMENT:**

- **Lines of Code Reducible:** ~30-100 lines (mostly commented-out code, debug prints, and one or two dead helpers)
- **Files Deletable:** ~0-2 files (most files serve a purpose even if some helpers are currently uncalled)
- **Artifacts Removable:** [count] stray .o files / stale binaries (plus .gitignore confirmation)
- **Warnings Fixable:** [count] genuine warnings (many warnings in a small codebase share one root cause)
- **Time Investment:** 30-60 minutes for actual improvements
- **Risk Level:** Very low (no build-flag changes, no numerical-code changes, only obvious dead code removal)

### Recommended Cleanup Order

1. **Fix Critical Issues** (measurement-corrupting prints, defect warnings) - Est: [time]
2. **Remove Dead Code** (dead kernels/functions with zero call sites) - Est: [time]
3. **Close Error-Handling Gaps** (`CUDA_CHECK` coverage, post-launch checks) - Est: [time]
4. **Clean Debug Output** (kernel printf, hot-path cout) - Est: [time]
5. **Tidy Includes & Artifacts** (unused includes, orphaned .o, .gitignore) - Est: [time]
6. **Style Pass** (TODOs, commented-out code, naming) - Est: [time]

---

## 🚀 PHASE 6: Handoff to Implementation

### Task Template Data Package

<!-- AI Agent: Format this data to pass to task_template.md -->

**Task Title:** "C++/CUDA Codebase Cleanup - Vector Similarity Benchmark"

**Goal Statement:**
Clean up the benchmark's C++/CUDA code by removing genuinely dead kernels/functions, stripping debug output from kernels and timed regions, resolving genuine compiler warnings, and tidying orphaned artifacts and unused includes. Focus on actual improvements without touching build flags, `-arch` settings, numerical code, or timing methodology.

**⚠️ REALISTIC EXPECTATIONS:**

- Most "unused" helpers in `include/` are intentional — utility headers kept for planned experiments (the §19 pre-normalized-vectors experiment, block-size sweeps) are intentional; confirm with the user before deleting
- The GPU serial implementation is deliberately naive — its "inefficiency" is the experiment
- The Makefile's flags and `-arch=sm_XX` remain untouched
- Target: 30-60 minutes of actual cleanup work, not hours of restructuring

**High-Level Changes Required:**

**✅ REALISTIC SCOPE:**

- Remove genuinely dead kernels/functions (typically 0-3 in a project this size)
- Strip debug `printf`/`std::cout` from kernels and timed regions (the final results table stays)
- Fix genuine compiler warnings (uninitialized values, sign-compare in guards)
- Delete orphaned .o files/stale binaries and confirm `.gitignore` covers `bin/`
- Remove includes whose symbols are never used in the including file

**❌ AVOID OVER-CLEANUP:**

- Don't remove "unused" helpers reserved for planned experiments without user confirmation
- Don't modify Makefile flags, `-arch`, or add/remove warning flags permanently
- Don't "simplify" reduction or accumulation code — numerical order is part of the experiment
- Don't merge the three implementations into shared abstractions — their independence is the point
- Don't touch timing methodology (warmup runs, repetition counts, event placement)

**Files to Modify:** [List of all files needing changes]

**Artifacts to Remove:** [Specific .o files, stale binaries, .gitignore additions]

**Validation Checklist:**

- [ ] `make clean && make` succeeds with no new warnings (existing warning count may only decrease)
- [ ] `./bin/vecsim --validate` passes — all three implementations still agree with the CPU reference within 1e-5 relative
- [ ] `compute-sanitizer --tool memcheck ./bin/vecsim --validate` still reports zero errors (if it was clean before)
- [ ] A short single-run timing sanity check shows numbers in the expected range (✅ AI may run this)
- [ ] 👤 USER re-runs the full candidate-count sweep (N ∈ {100, 1,000, 10,000, 100,000}) only if any timed code path changed
- [ ] **🚨 NEVER:** Modify Makefile flags, `-arch` settings, numerical code, or timing methodology
- [ ] **🚨 NEVER:** Run long benchmark sweeps, `nsys`/`ncu` profiling, or `sbatch`/`srun` jobs as part of cleanup

### User Review & Feedback Section

<!-- User fills this out after reviewing the findings -->

**Approved Changes:**

- [ ] Fix all critical issues automatically
- [ ] Remove all detected dead code
- [ ] Close all error-handling gaps
- [ ] Strip all debug output from kernels/timed regions
- [ ] Clean all orphaned artifacts
- [ ] Tidy all includes

**Modifications Requested:**

- [ ] Skip certain files: [list files to exclude]
- [ ] Keep certain "unused" code: [list helpers to preserve for planned experiments]
- [ ] Keep certain debug output: [list prints to preserve, e.g., behind a --verbose flag]
- [ ] Different approach: [specify preferences]

**Additional Instructions:**
[Any specific guidance or preferences for the cleanup implementation]

---

## 📁 Generated Files & Reports

### Analysis Output Files

- `cleanup-analysis-report.md` - Full detailed findings
- `cleanup-build-warnings.txt` - Captured rebuild diagnostics
- `cleanup-cppcheck.txt` - Static analysis output (if cppcheck available)
- `dead-code-report.txt` - Kernel/function call-site analysis
- `artifact-inventory.txt` - Orphaned .o files and stale binaries found

### Next Steps

1. **Review this analysis** and provide feedback in the "User Review & Feedback Section"
2. **Analysis will be fed to `task_template.md`** to create the implementation task
3. **Implementation task will execute** the approved cleanup changes
4. **Validation will confirm** the build is clean, `--validate` parity holds, and no timed code path changed without a 👤 USER re-benchmark

---

*Template Version: 2.0 | Last Updated: 2026-09-15*

*Adapted for the CUDA Vector Similarity Benchmark from ShipKit templates (Brandon Hancock)*
