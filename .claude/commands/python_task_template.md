# Python AI Task Template

> **Instructions:** This template helps you create appropriately-sized task documents for AI-driven Python development. **Read the complexity triage below FIRST** to avoid creating unnecessarily verbose documents.
>
> **Scope:** This template covers the Python surface of this project - the `analysis/` uv project (`analyze.py`, `plot_results.py`, `benchmark.mplstyle`) that post-processes `results/*.csv` benchmark timings (per-run rows at each candidate-count sweep point N ∈ {100, 1,000, 10,000, 100,000}, spec §15) with pandas and matplotlib: run statistics, speedup and time-vs-N curves, crossover derivation, transfer fractions. For C++/CUDA work (`src/`, `include/`, `Makefile`), use `task_template.md` instead.

---

## 🎯 TASK COMPLEXITY TRIAGE - READ THIS FIRST

**Choose your task complexity and ONLY fill out the appropriate sections:**

### 🟢 **SIMPLE TASK** (Use sections 1,4,10,11 only - ~150 lines)

**Examples:** Adjusting a figure title or axis label, adding a column to a printed stats table, changing a figure output path, adding a dependency, simple bug fixes
**Sections to use:** Task Overview, Problem Definition, Code Quality Standards, Implementation Plan (includes Task Completion Tracking)
**Skip:** Strategic analysis, codebase analysis, schema changes, error handling, impact analysis

### 🟡 **STANDARD TASK** (Use sections 1,2,3,4,6,8,10,11 - ~400 lines)

**Examples:** A new chart type (e.g., stacked H2D/kernel/D2H breakdown bars, a speedup-vs-N curve), a new statistics summary (median/stddev across runs, per-N transfer fractions), handling a new CSV column, a shared loader used by both scripts
**Sections to use:** Full analysis but skip the most detailed sections
**Skip:** Deep second-order impact, extensive error handling for simple changes

### 🔴 **COMPLEX TASK** (Use all sections - ~600+ lines)

**Examples:** Restructuring `analysis/` into a package, multi-schema handling across old and new CSVs, changes to the statistics methodology behind reported speedups, the crossover-derivation pipeline (kernel-only and end-to-end definitions across sweep CSVs, spec §15.2), report figure-generation pipeline changes

### 🚀 **QUICK-START TEMPLATE** (For 80% of tasks)

```markdown
## Problem

[1-2 sentences describing what's broken/missing]

## Solution

[1-2 sentences describing the fix]

## Implementation

- [ ] **Task 1:** [Specific action]
  - Files: [analysis/analyze.py or analysis/plot_results.py]
  - Details: [What to change]
- [ ] **Task 2:** [Specific action]
  - Files: [analysis/...]
  - Details: [What to change]

## Files to Modify

- `analysis/plot_results.py` - [What changes]

## Verification

- [ ] `uv run ruff check analysis/` passes
- [ ] `uv run mypy analysis/` passes

**Time Estimate:** [X minutes/hours]
```

**👉 For simple tasks, USE THE QUICK-START TEMPLATE ABOVE and skip the rest!**

---

## 1. Task Overview

### Task Title

<!-- Provide a clear, specific title for this task -->

**Title:** [Brief, descriptive title of what you're building/fixing]

### Goal Statement

<!-- One paragraph describing the high-level objective -->

**Goal:** [Clear statement of what you want to achieve and why it matters]

---

## 2. 🟡🔴 MANDATORY: Existing Codebase Analysis (SKIP for 🟢 Simple Tasks)

### When to Use This Section:

✅ **USE:** New charts or statistics, unfamiliar script internals, multi-file changes, schema handling
❌ **SKIP:** Label tweaks, single-line fixes, dependency additions, simple bug fixes

### 🚨 CRITICAL WORKFLOW REQUIREMENT

**⚠️ BEFORE ANY PLANNING OR IMPLEMENTATION: You MUST thoroughly analyze the existing analysis code to understand:**

1. **What loading/stats/plotting helpers already exist** that handle similar functionality
2. **How the current scripts process** `results/*.csv` (column names, dtypes, grouping)
3. **Whether this is an extension** of existing code or truly new functionality
4. **What patterns are already established** for validation, figure saving, and console output

**🛑 NEVER start planning implementation without this analysis!**

### Existing Scripts & Helpers Analysis

<!--
AI Agent: MANDATORY - Use list_dir, read_file, and codebase_search to systematically analyze:
-->

#### Step 1: Project Structure Discovery

```bash
# Commands you MUST run to understand the project:
list_dir("analysis/")            # scripts, pyproject.toml, benchmark.mplstyle
list_dir("results/")             # what CSVs exist and their naming pattern
read_file("analysis/pyproject.toml")   # dependencies and lint/type tool config
head -3 results/*.csv            # the ACTUAL schema being parsed - never assume columns
```

#### Step 2: Related Helper Discovery

**REQUIRED: Search for code related to your task. For example:**

- If working on statistics: look for existing mean/median/stddev/speedup functions in `analyze.py`
- If working on charts: look for figure functions and style handling in `plot_results.py`
- If working on loading/validation: look for a shared loader or per-script `read_csv` calls

**🔍 MANDATORY ANALYSIS QUESTIONS:**

- [ ] **What helpers already exist** that are related to your task?
- [ ] **How do the current scripts parse** `results/*.csv` - which columns, which dtypes?
- [ ] **What patterns are established** for validation errors, figure saving (paths, format, dpi), and style (`benchmark.mplstyle`)?
- [ ] **Where should new functionality be added** - an existing script or a new shared module?

#### Step 3: Current Workflow Understanding

**CRITICAL: For your specific task, map out:**

```
Current Flow: [How a results CSV becomes stats/figures today]
Entry Point: [e.g., `uv run python analysis/analyze.py results/latest.csv`]
Processing Steps: [load → validate columns → group by implementation and n_candidates → aggregate → print/plot]
Data Contract: [Which CSV columns are required; produced by the benchmark binary (default `vecsim`) at each sweep point N]
Output: [Console stats table; figures written to docs/paper/figures/ (time-vs-N, speedup-vs-N, timing breakdown)]
```

#### Step 4: Function Definition Analysis (CRITICAL)

**🚨 MANDATORY: Inspect actual function signatures before implementation**

**ALWAYS inspect function definitions to understand:**

- [ ] **Parameter types**: What exact types does the function expect?
- [ ] **Import requirements**: Which modules need to be imported?
- [ ] **Return types**: What does the function return?
- [ ] **Return shapes**: What structure do pandas operations actually produce?

**🔍 FUNCTION INSPECTION WORKFLOW:**

```python
# BEFORE writing code, inspect the actual function:
# 1. Use IDE "Go to Definition", help(...), or the library stubs
# 2. Check the signature: def function_name(param: Type) -> ReturnType
# 3. Verify parameter names - don't guess keyword arguments
# 4. Look for usage examples in the existing scripts

# Example: Instead of guessing parameter names
# WRONG: df = pd.read_csv(path, columns=["total_ms"])       # Guessing - read_csv has no `columns` param
# RIGHT: Check the signature, find it needs `usecols`
# df = pd.read_csv(path, usecols=["implementation", "run", "total_ms"])
```

**🚨 CRITICAL EXAMPLES:**

- **pandas**: `df.groupby("implementation")["total_ms"].agg(["mean", "median", "std"])` returns a DataFrame indexed by group - inspect the shape before chaining
- **matplotlib**: `plt.subplots()` returns a `(Figure, Axes)` tuple - verify before unpacking; `Axes.bar` vs `Axes.barh` have different argument orders
- **pathlib**: `Path.glob("*.csv")` returns a generator, not a list - sort it for deterministic order
- **Own helpers**: read the existing loader before re-implementing one; check what dtypes `read_csv` inferred before doing arithmetic (strings sneak in when units are embedded in fields)

**Common Inspection Methods:**

- [ ] **IDE navigation**: Use "Go to Definition" to see actual function
- [ ] **Documentation lookup**: Check pandas/matplotlib docs for parameter types
- [ ] **Codebase search**: Find existing usage examples in `analysis/`
- [ ] **Type hints**: Read function annotations for parameter/return types

#### Step 5: Integration vs New Code Decision

**🎯 INTEGRATION DECISION MATRIX:**

**✅ EXTEND AN EXISTING SCRIPT WHEN:**

- [ ] Similar functionality already exists there (a new stat next to existing stats, a new chart next to existing charts)
- [ ] The work naturally fits the script's pipeline (load → compute → output)
- [ ] Adding a function to the existing flow makes logical sense
- [ ] It maintains consistency with established patterns

**✅ CREATE A NEW MODULE WHEN:**

- [ ] Two or more scripts need the same code (loader, schema constants, dataclasses) - extract to a shared module
- [ ] The functionality is genuinely different from both existing scripts
- [ ] The existing scripts are already long and adding more would hurt readability
- [ ] The new functionality requires different dependencies

**📋 ANALYSIS RESULTS:**

- **Existing Related Helpers:** [List actual functions found, with file and signature]
- **Current Workflow:** [Describe how similar processing is currently handled]
- **Integration Decision:** [Extend existing vs create new - with justification]
- **Recommended Entry Point:** [Which existing function/script to modify or where to add new code]

### Existing Technology Stack

<!--
AI Agent: After analyzing the codebase, document what you found:
-->

- **Python Version:** [From analysis/pyproject.toml `requires-python`]
- **Core Libraries:** [pandas, matplotlib - actual versions from pyproject.toml]
- **Plot Style:** [Is `analysis/benchmark.mplstyle` applied? How (style.use vs rcParams)?]
- **Data Contract:** [The `results/*.csv` schema produced by the benchmark binary - column list from an actual file]
- **Lint/Type Tooling:** [ruff and mypy configuration in pyproject.toml]

### 🚨 INTEGRATION REQUIREMENTS

**Based on your analysis, document:**

- **Files to Modify:** [Specific existing files that need changes]
- **New Files Needed:** [Only if truly necessary]
- **Dependencies to Add:** [Only if pandas/matplotlib can't handle the task]
- **Upstream Coordination Needed:** [If the CSV schema itself must change, that's a `task_template.md` task on the C++ side]

---

## 3. 🟡🔴 Strategic Analysis & Solution Options (SKIP for 🟢 Simple Tasks)

### When to Use Strategic Analysis

<!--
AI Agent: Use your judgement to determine when strategic analysis is needed vs direct implementation.

**✅ CONDUCT STRATEGIC ANALYSIS WHEN:**
- Multiple viable technical approaches exist (e.g., one combined figure vs separate figures; mean-based vs median-based speedups)
- Trade-offs between different solutions are significant
- User requirements could be met through different chart or table designs
- Implementation approach affects the honesty or clarity of reported results significantly
- Change touches both scripts or the shared data contract
- User has expressed uncertainty about the best approach

**❌ SKIP STRATEGIC ANALYSIS WHEN:**
- Only one obvious technical solution exists
- It's a straightforward bug fix or minor enhancement
- The implementation pattern is clearly established in the codebase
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
- ✅ [Advantage 2 - quantified when possible]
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

### Recommendation & Rationale

**🎯 RECOMMENDED SOLUTION:** Option [X] - [Solution Name]

**Why this is the best choice:**

1. **[Primary reason]** - [Specific justification]
2. **[Secondary reason]** - [Supporting evidence]
3. **[Additional reason]** - [Long-term considerations]

### Decision Request

**👤 USER DECISION REQUIRED:**
Based on this analysis, do you want to proceed with the recommended solution (Option [X]), or would you prefer a different approach?

---

## 4. Context & Problem Definition

### Problem Statement

<!-- What specific problem are you solving? -->

[Detailed explanation of the problem, including pain points, impact on the benchmark's analysis or report, and why this needs to be solved now]

### Success Criteria

<!-- How will you know this is complete and successful? -->

- [ ] [Specific, measurable outcome 1 - e.g., stats table shows mean/median/stddev of total_ms per implementation at each sweep point N]
- [ ] [Specific, measurable outcome 2 - e.g., speedup chart written to docs/paper/figures/speedup.png with labeled axes]
- [ ] [Specific, measurable outcome 3 - e.g., time-vs-N log-log figure with both crossover points annotated (spec §15.2)]

---

## 5. Development Mode Context

### Development Mode Context

- **🚨 IMPORTANT: This is an academic analysis codebase in active development**
- **No backwards compatibility concerns** - feel free to make breaking changes to script interfaces
- **Figures are regenerable** - `docs/paper/figures/` can be rebuilt from the CSVs at any time
- **⚠️ EXCEPTION - recorded measurements are immutable**: `results/*.csv` files are inputs from real benchmark runs - never edit them in place; derived outputs go elsewhere
- **Users are the student and instructor** - not production users requiring careful migration
- **Priority: Correct statistics and honest charts** over feature breadth
- **Aggressive refactoring allowed** - delete/recreate scripts and helpers as needed

### 🚨 CRITICAL: Fix Root Problems, Don't Work Around Them

- **If existing code is BROKEN → FIX IT completely**, don't maintain broken contracts
- **If CSV column names are WRONG → fix them at the source** (the benchmark binary's CSV writer, via `task_template.md`), don't rename-transform in every script
- **If dtypes are INCORRECT → parse to proper dtypes at load time**, don't re-cast downstream in every function
- **If the data contract is MALFORMED → redesign it once** (coordinated with the C++ side), don't preserve bad columns
- **"Backwards compatibility" means preserving WORKING functionality, not broken implementations**
- **When in doubt: Fix the root cause rather than adding workarounds**

---

## 6. 🟡🔴 Technical Requirements (SKIP for 🟢 Simple Changes)

### When to Use This Section:

✅ **USE:** New statistics or charts, schema handling, output-format decisions
❌ **SKIP:** Simple bug fixes, label tweaks, adding imports

### Functional Requirements

<!-- What should the scripts do? -->

- [Requirement 1: `analyze.py` prints mean/median/stddev of run timings per implementation at each sweep point N, speedups vs cpu_serial, per-N transfer fractions, and the two crossover candidate counts (spec §15.2)]
- [Requirement 2: `plot_results.py` writes the time-vs-N (log-log), speedup-vs-N (kernel-only AND end-to-end definitions), and timing-breakdown figures to docs/paper/figures/]
- [Requirement 3: When a required column is missing, the script exits with a clear error naming expected vs found columns]

### Non-Functional Requirements

<!-- Correctness, reproducibility, robustness, readability -->

- **Statistical Correctness:** [Statistics computed over timed runs only - warmup rows excluded when the CSV marks them; the spec's headline aggregation is the MEDIAN of repeats (spec §17) - document when means are shown as supplementary]
- **Reproducibility:** [Same CSV in → identical figures out; deterministic file ordering; no randomness]
- **Robustness:** [Fail fast on missing files, missing columns, empty data, NaN timings - no silent skipping]
- **Figure Readability:** [Axis labels with units (ms), titles naming implementation and problem size (1,536 dims; N swept 100 → 100,000), log-log axes explicitly labeled where used (spec §15.4 expects log-log time-vs-N), `benchmark.mplstyle` applied, legends legible]
- **Headless-Safe:** [Figures saved to files, never shown interactively - scripts also run on the remote GPU machine over SSH]

### Technical Constraints

<!-- What limitations exist? -->

- [Constraint 1: Must read `results/*.csv` exactly as produced by the benchmark binary]
- [Constraint 2: Must never modify `results/*.csv` in place - derived tables go to console or a separate derived-output location]
- [Constraint 3: Chart styling comes from `analysis/benchmark.mplstyle` (see `03_generate_visualization_theme.md`), not scattered rcParams]

---

## 7. 🟡🔴 Data & CSV Schema Changes (SKIP if no schema handling changes)

### When to Use This Section:

✅ **USE:** New/changed CSV columns to parse, new derived data structures, schema validation changes
❌ **SKIP:** No data-contract involvement, figure-only changes

### CSV Schema (The Upstream Contract)

<!-- The schema is PRODUCED by the benchmark binary. Document what this task consumes or newly expects. -->

```csv
impl,candidates,run,h2d_ms,kernel1_ms,kernel2_ms,d2h_ms,total_ms,checksum
cpu_serial,100,1,0.000000,0.000000,0.000000,0.000000,2.184000,48.317440
gpu_parallel,100,1,0.412000,0.058000,0.011000,0.032000,0.513000,48.317441
```

- Canonical contract from `05_generate_cli_and_functionality.md`. GPU-only columns (`h2d_ms`, `kernel1_ms`, `kernel2_ms`, `d2h_ms`) carry `0.000` on `cpu_serial` rows, and `gpu_serial` records its single kernel in `kernel1_ms` with `kernel2_ms` = `0.000` - expected conventions, not errors, so filter by `impl` rather than by which fields look populated
- One row per timed run per implementation **per sweep point** (`candidates` ∈ {100, 1,000, 10,000, 100,000}, spec §15); run-level metadata (seed, GPU, arch) lives in the file/run header convention
- `gpu_serial` rows may stop at a documented cap N (spec §15.1) - absent sweep points for it are legitimate, not corrupt data
- Transfer fraction is DERIVED downstream as `(h2d_ms + d2h_ms) / total_ms` (spec §17) - it is not a raw column, and neither are comparisons/sec or the crossover points
- `checksum` (sum of all N similarity scores) is a sanity value: equal checksums across implementations at the same `candidates` is a fast corroboration of the per-score parity check

### Data Model Updates

<!-- Changes to dataclasses, typed loaders, schema constants -->

```python
# Example: typed loader and derived-stats records
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ["implementation", "n_candidates", "run", "total_ms"]


@dataclass(frozen=True)
class RunStats:
    # One record per implementation per sweep point N (spec §15)
    implementation: str
    n_candidates: int
    n_runs: int
    mean_ms: float
    median_ms: float
    stddev_ms: float


def load_results(path: Path) -> pd.DataFrame:
    # Single place where the CSV contract is enforced - every script loads through here
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(f"Expected columns {missing} in {path}, got: {list(df.columns)}")
    return df
```

### Schema Change Plan

<!-- How to handle a changing data contract -->

- [ ] [Coordinate upstream: the schema is written by the C++ binary - writer changes go through `task_template.md`]
- [ ] [Update every parser (`analyze.py`, `plot_results.py`, shared loader) in the same task]
- [ ] [Decide old-CSV handling: prefer regenerating results over branching on schema versions; never edit recorded CSVs]

---

## 8. 🟡🔴 Script Interfaces & Data Flow (SKIP for internal-only changes)

### When to Use This Section:

✅ **USE:** New script entry points, new shared helpers, changes to what flows between load/stats/plot stages
❌ **SKIP:** Internal tweaks inside one function, label changes, bug fixes

### Data Flow Pattern - CRITICAL ARCHITECTURE RULES

**MANDATORY: Follow these Python patterns strictly:**

**LOADING** → typed loader functions (shared once 2+ scripts need them)

- [ ] **Single Enforcement Point** - `load_results(path: Path) -> pd.DataFrame` is the one place the CSV contract is validated
- [ ] Validate required columns and dtypes at load time; raise on violations
- [ ] Sort/order deterministically so downstream output is reproducible

**STATISTICS** → pure functions

- [ ] **No I/O inside stats functions** - DataFrame in, typed values out
- [ ] Example: `compute_stats(df: pd.DataFrame) -> list[RunStats]` (per implementation per N), `compute_speedups(stats: list[RunStats]) -> pd.DataFrame`
- [ ] Mean/median/stddev over timed runs at each N; speedup = cpu_serial time / implementation time - the spec prescribes MEDIANS of repeats as the headline aggregation (spec §17)
- [ ] Transfer fraction derived per N as `(h2d_ms + d2h_ms) / total_ms` (spec §17)
- [ ] Crossover derivation: `derive_crossovers(stats: list[RunStats]) -> Crossovers` - the smallest N where GPU kernel time (kernel1 + kernel2, no transfers) beats cpu_serial, AND the smallest N where GPU end-to-end beats cpu_serial (spec §15.2 - report both)

**PLOTTING** → figure functions

- [ ] **Data + output path in, saved file out** - e.g., `plot_speedup(stats: list[RunStats], out_path: Path) -> None`
- [ ] Core figure set (spec §15.4): time-vs-N on log-log axes for all three implementations, speedup-vs-N under both crossover definitions, per-N transfer fractions, timing breakdown
- [ ] Annotate crossover points on the time-vs-N figure where they land between sweep points
- [ ] Apply `benchmark.mplstyle`; save with `fig.savefig(...)`, never show interactively
- [ ] Keep styling in the `.mplstyle` file, not scattered per-figure rcParams

**CLI ENTRY** → `main()` + argparse under `if __name__ == "__main__":`

- [ ] Scripts stay importable without side effects (validation commands import them)
- [ ] Arguments for input CSV path(s) and output directory, with sensible defaults

### Script Commands

<!-- The invocations this task adds or changes -->

- [ ] **`uv run python analysis/analyze.py results/[file].csv`** - [Console stats table: per-implementation mean/median/stddev + speedups]
- [ ] **`uv run python analysis/plot_results.py results/[file].csv --out docs/paper/figures/`** - [Timing-breakdown and speedup figures]

### Upstream Data Contract

**🚨 The CSV producer is the benchmark binary (default `vecsim`, or as chosen in `docs/spec/project_name.md`). Schema changes on the producing side go through `task_template.md` - never quietly adapt to a "mystery column" without confirming what the binary writes.**

---

## 9. Code Organization & File Structure (SKIP for simple single-file changes)

### When to Use This Section:

✅ **USE:** Multi-file changes, new shared modules, restructuring the analysis code
❌ **SKIP:** Single file modifications, label changes, simple bug fixes

### New Files to Create

```
analysis/
├── pyproject.toml                    # uv project: pandas, matplotlib + ruff/mypy config
├── benchmark.mplstyle                # shared matplotlib style (from 03_generate_visualization_theme.md)
├── analyze.py                        # stats: mean/median/stddev per implementation, speedups, validation summary
├── plot_results.py                   # figures: timing breakdown, speedup chart → docs/paper/figures/
└── common.py                         # ONLY if 2+ scripts share loaders/models (create when duplication appears)
```

**Module Organization Pattern:**

- Keep `analysis/` flat while it is 2-3 scripts; introduce a package only when real shared structure forms
- Shared loading/validation lives in one place (`common.py`) as soon as two scripts need it - never copy-paste the loader
- Figures always land in `docs/paper/figures/`; derived tables go to console (or a separate derived-output location), never into `results/` raw CSVs

### Files to Modify

- [ ] **`analysis/analyze.py`** - [What changes]
- [ ] **`analysis/plot_results.py`** - [What changes]
- [ ] **`analysis/pyproject.toml`** - [Add new dependencies]

### Import Pattern Requirements

**🚨 CRITICAL: Follow these import patterns strictly:**

- **If `analysis/` grows into a package**, ALWAYS use relative imports within it: `from .common import load_results`
- **NEVER use absolute imports** for internal modules of that package
- **Use absolute imports ONLY** for external packages: ✅ `import pandas as pd`, `from matplotlib.figure import Figure`
- **Environment required**: Ensure `uv sync` has been run in `analysis/` so scripts execute with the locked dependencies

### Dependencies to Add to pyproject.toml

**⚠️ CRITICAL: Use uv commands, never a bare package installer**

```toml
[project]
dependencies = [
    # Add to existing dependencies in analysis/pyproject.toml
    "pandas>=2.2",
    "matplotlib>=3.9",
]
```

**Installation commands:**

```bash
# Sync all dependencies (run inside analysis/)
uv sync

# Add a new dependency
uv add "pandas>=2.2"
```

---

## 10. Code Quality Standards & Best Practices

### Python Code Quality Requirements

- [ ] **🚨 FUNCTION INSPECTION:** Always inspect function definitions before calling - never guess parameter names or types (see Section 2, Step 4)
- [ ] **Type Hints:** Complete type annotations for all functions - **no `Any`**, use precise types
- [ ] **Headless-Safe Plotting:** Save figures to files; never `plt.show()` (scripts run over SSH on the remote machine)
- [ ] **🚨 RELATIVE IMPORTS:** Use relative imports (`.`) within the analysis package if one forms
- [ ] **🚨 USE UV:** Always use `uv` commands for dependency management and script execution

### Typed Patterns for Analysis Code

**🚨 MANDATORY: These are the expected typing patterns for this codebase**

| Situation | ❌ Avoid | ✅ Use |
| --- | --- | --- |
| File paths | `def load(path: str)` | `def load(path: Path)` with `from pathlib import Path` |
| Loaded data | `def load(path) -> Any` | `def load_results(path: Path) -> pd.DataFrame` |
| Stats records | untyped dicts passed around | `@dataclass(frozen=True) class RunStats:` with `float` fields |
| Figure handles | untyped `fig, ax` juggling | `from matplotlib.figure import Figure`, `from matplotlib.axes import Axes` in helper signatures, e.g. `def style_axis(ax: Axes) -> None` |
| Column access | `df[cols]` with guessed names | validate against `REQUIRED_COLUMNS` first; raise `KeyError` listing expected vs found |
| Aggregation | hand-rolled loops over rows | `df.groupby("implementation")["total_ms"].agg(["mean", "median", "std"])`, then convert to typed records |
| Mappings | bare `dict` | `dict[str, float]` (or a dataclass when the shape is fixed) |

### Python Code Style & Best Practices

- [ ] **🚨 MANDATORY: Write Professional Comments - Never Historical Comments**
  - [ ] **❌ NEVER write change history**: `# Fixed this bug`, `# Removed old function`, `# Updated to new pandas call`
  - [ ] **❌ NEVER write migration artifacts**: `# Moved from analyze.py`, `# Previously used a loop`
  - [ ] **✅ ALWAYS explain the logic**: `# Speedup relative to the CPU-serial mean`, `# Warmup rows excluded before aggregation`
  - [ ] **✅ Write for future developers** - explain what/why the code does what it does, not what you changed
  - [ ] **Remove unused code completely** - don't leave comments explaining what was removed

- [ ] **🚨 MANDATORY: Use early returns to keep code clean and readable**
  - [ ] **Prioritize early returns/raises** over nested if-else statements
  - [ ] **Validate inputs early** and raise immediately for invalid cases
  - [ ] **Handle error conditions first** before proceeding with main logic
  - [ ] **Exit early for edge cases** to reduce nesting and improve readability
  - [ ] **Example pattern**: `if df.empty: raise ValueError(f"No timed runs in {path}"); # main logic here`

- [ ] **🚨 MANDATORY: NO FALLBACK BEHAVIOR - Always raise exceptions instead**
  - [ ] **Never handle "legacy formats"** - expect the current CSV schema or fail fast
  - [ ] **No "try other common columns"** fallback logic - if `total_ms` is missing, don't hunt for `total_time` or `duration`
  - [ ] **Fail fast and clearly** - don't mask schema drift with fallback behavior; silent adaptation hides upstream bugs in the benchmark binary
  - [ ] **Single expected schema** - based on the current data contract with the binary
  - [ ] **Raise descriptive exceptions** - explain exactly what was expected vs received
  - [ ] **Example**: `if "total_ms" not in df.columns: raise KeyError(f"Expected 'total_ms', got: {list(df.columns)}")`

- [ ] **🚨 MANDATORY: Clean up removal artifacts**
  - [ ] **Never leave placeholder comments** like `# No speedup chart needed` or `# Removed for simplicity`
  - [ ] **Delete empty functions/classes** completely rather than leaving commented stubs
  - [ ] **Remove unused imports** and dependencies after deletions
  - [ ] **Clean up empty dataclasses** that no longer serve a purpose
  - [ ] **Remove dead code paths** rather than commenting them out
  - [ ] **If removing code, remove it completely** - don't leave explanatory comments about what was removed

### Validation Commands (Run After Each File Change)

```bash
# 1. Basic compilation check
uv run python -m py_compile analysis/analyze.py analysis/plot_results.py && echo "✅ Syntax valid"

# 2. Import validation (scripts must be importable without side effects)
cd analysis && uv run python -c "import analyze, plot_results; print('✅ Imports work')"

# 3. Quick linting with auto-fix
uv run ruff check analysis/ --fix

# 4. Type checking
uv run mypy analysis/
```

**🛑 If ANY check fails, stop coding and fix it immediately!**

### Forbidden Patterns Checklist

**Before marking any task complete, verify NONE of these exist:**

```bash
# Check for forbidden patterns (run once at end)
grep -rn "Any" analysis/*.py && echo "❌ Found Any - use specific types"
grep -rn "plt.show" analysis/*.py && echo "❌ Found plt.show - save figures to docs/paper/figures/ (headless-safe)"
grep -rn "pip install" analysis/ && echo "❌ Found pip install - use uv"
grep -rn "to_csv(" analysis/*.py && echo "⚠️ Verify: derived outputs only - never overwrite recorded results/*.csv"
```

---

## 11. Implementation Plan

### Phase 1: [Phase Name]

**Goal:** [What this phase accomplishes]

- [ ] **Task 1.1:** [Specific task with module paths]
  - Files: `analysis/analyze.py`, `analysis/common.py`
  - Details: [Technical specifics and implementation notes]
- [ ] **Task 1.2:** [Another task]
  - Files: [Affected files]
  - Details: [Implementation approach]

### Phase 2: [Phase Name]

**Goal:** [What this phase accomplishes]

- [ ] **Task 2.1:** [Figures and output wiring]
- [ ] **Task 2.2:** [Validation of stats against a hand-checked example]

### Phase 3: Basic Code Validation (AI-Only)

**Goal:** Run basic automated checks - this is NOT the final code review
**⚠️ NOTE:** This is basic validation only. Comprehensive code review happens in Phase 4.

- [ ] **Task 3.1:** Code Quality Verification
  - Files: All modified files
  - Details: Run linting, type checking, compilation checks (`uv run ruff check`, `uv run mypy`, `py_compile`)
- [ ] **Task 3.2:** Import and Syntax Validation
  - Files: All modified scripts
  - Details: Verify imports work and scripts are importable without side effects (NO benchmark runs - see `task_template.md` command rules; a quick script run against an existing small CSV in `results/` is fine)

### Phase 4: Comprehensive Code Review (Mandatory)

**Goal:** Present "Implementation Complete!" and execute thorough code review

🚨 **CRITICAL WORKFLOW CHECKPOINT:**

- [ ] **Task 4.1:** Present Implementation Complete Message (MANDATORY)
  - **Action:** Present the exact "Implementation Complete!" message below
  - **Wait:** For user approval before proceeding with code review

  **📋 EXACT MESSAGE TO PRESENT:**

  ```
  🎉 **Implementation Complete!**

  All phases have been implemented successfully. I've made changes to [X] files across [Y] phases.

  **📋 I recommend doing a thorough code review of all changes to ensure:**
  - No mistakes were introduced
  - All goals were achieved
  - Code follows Python project standards
  - Everything will work as expected

  **Would you like me to proceed with the comprehensive code review?**
  ```

- [ ] **Task 4.2:** Execute Comprehensive Code Review (If User Approves)
  - **Action:** Read all modified files and verify changes match task requirements exactly
  - **Validation:** Run complete Python validation on all modified files (compile, imports, ruff, mypy)
  - **Integration:** Check for integration issues between scripts and the shared loader
  - **Statistics:** Re-derive one number by hand (e.g., a mean from raw CSV rows) and confirm the code reproduces it
  - **Requirements:** Verify all success criteria from task document are met
  - **Report:** Provide detailed review summary with confidence assessment

🛑 **MANDATORY CHECKPOINT:** Do NOT proceed to Phase 5 without completing code review

### Phase 5: User Testing Request

**Goal:** Request human review of generated statistics and figures against real benchmark data

- [ ] **Task 5.1:** Present Testing Summary
  - **Action:** Provide summary of all changes and automated validation results
  - **Request:** Specific verification steps for the user:

  ```
  👤 USER TESTING:
  1. uv run python analysis/analyze.py results/[latest].csv
     → Check the stats table: means/medians/stddevs plausible? speedups match expectations?
  2. uv run python analysis/plot_results.py results/[latest].csv --out docs/paper/figures/
     → Open the figures: labels and units legible? axes honest (no truncated axes exaggerating speedups)?
       Does the chart tell the same story as the numbers?
  ```

  - **Note:** Figure quality is inherently a human judgment - request explicit confirmation before figures go into the report

### Task Completion Tracking - MANDATORY WORKFLOW

**🚨 CRITICAL: Real-Time Task Document Updates Are MANDATORY**

**⚠️ THIS IS NOT OPTIONAL - IT'S A CORE WORKFLOW REQUIREMENT**

Every AI agent MUST update the task document in real-time as tasks are completed.

**📋 MANDATORY REAL-TIME UPDATE PROCESS:**

- [ ] **🗓️ GET TODAY'S DATE FIRST** - Before adding any completion timestamps, use the `time` tool to get the correct current date (fallback to web search if time tool unavailable)
- [ ] **🛑 STOP after completing ANY subtask** - Before moving to the next task
- [ ] **📝 IMMEDIATELY open the task document** - Don't wait until the end
- [ ] **✅ Mark checkbox as [x]** with completion timestamp using ACTUAL current date: `✓ 2026-09-15 17:45`
- [ ] **📁 Add file details** with specific paths and changes made
- [ ] **🔄 REPEAT for every single subtask** - No exceptions

**✅ CORRECT REAL-TIME UPDATE FORMAT:**

```markdown
- [x] **Add speedup computation** in `analysis/analyze.py` ✓ 2026-09-15 17:45
  - [x] `compute_speedups()` derives speedup vs cpu_serial from per-implementation means ✓
  - Files: `analysis/analyze.py` (new function + console table column) ✓
```

**🚨 For code quality standards, validation commands, and forbidden patterns, see Section 10 "Code Quality Standards"**

---

## 12. 🔴 Error Handling & Edge Cases (SKIP for simple changes)

### When to Use This Section:

✅ **USE:** Schema handling, multi-file CSV processing, statistics that feed the report
❌ **SKIP:** Label tweaks, single-function changes, development-only conveniences

### Error Scenarios

- [ ] **Missing or Unreadable CSV**
  - **Handling:** Exit with a clear message naming the path and how results are produced (run the benchmark binary first)
  - **Never:** Continue with an empty DataFrame and print a table of NaNs
- [ ] **Missing Required Columns**
  - **Handling:** Raise `KeyError` listing expected vs found columns; point at the upstream contract (`task_template.md` owns the writer)
  - **Never:** Guess an alternative column name
- [ ] **Empty Data / Zero Timed Runs**
  - **Handling:** Raise `ValueError` naming the file - a stats table over zero runs is meaningless

### Edge Cases

- [ ] **Single Run (n = 1)**
  - **Solution:** Sample stddev (`ddof=1`) is undefined - report it explicitly as n/a rather than printing NaN unexplained; document the choice
- [ ] **Empty GPU-Only Fields on cpu_serial Rows**
  - **Solution:** Expected by the schema - exclude from GPU-phase aggregations without warnings; never treat as corrupt data
- [ ] **Zero or Near-Zero Denominators in Speedup**
  - **Solution:** A `total_ms` of 0 is corrupt input - raise, never publish an infinite speedup
- [ ] **Mixed Schema Versions Across CSVs**
  - **Solution:** Refuse with a clear message; prefer regenerating old results over branching parsers
- [ ] **Accidentally Recorded Warmup Runs**
  - **Solution:** Flag them; dropping rows is a documented decision, never a silent filter

---

## 13. 🔴 Testing Strategy (OPTIONAL - SKIP unless explicitly requested)

**📝 NOTE: This section should be SKIPPED unless testing is explicitly required or requested by the user.**
**🎯 ERR ON THE SIDE OF NOT TESTING** - Focus only on what's needed to solve the user's problem. The Phase 4 hand-check of one derived statistic usually provides more value than a test scaffold here.

---

## 14. 🔴 Second-Order Consequences & Impact Analysis (SKIP for isolated changes)

### When to Use This Section:

✅ **USE:** Statistics-methodology changes, schema handling, anything feeding report figures or quoted numbers
❌ **SKIP:** Bug fixes, label tweaks, single-script conveniences

### AI Analysis Instructions

🔍 **MANDATORY: The AI agent must analyze this section thoroughly before implementation**

Before implementing any changes, the AI must systematically analyze potential second-order consequences and alert the user to any significant impacts. In analysis code, the most dangerous ripples change the numbers the report quotes.

### Impact Assessment Framework

#### 1. **Breaking Changes Analysis**

- [ ] **CSV Contract Assumptions:** Does this change assume columns the benchmark binary doesn't write yet? (Coordinate via `task_template.md`)
- [ ] **Figure Filenames/Paths:** Does `docs/paper/report.md` reference figure files whose names or contents this change alters?
- [ ] **Shared Helper Dependencies:** Which scripts consume the loader/stats functions being changed?

#### 2. **Reported-Numbers Implications**

- [ ] **Headline Statistic Drift:** Does switching mean ↔ median (or excluding warmups differently) change speedup numbers already quoted in the report?
- [ ] **Aggregation Changes:** Does new filtering or grouping silently change which runs feed each statistic?
- [ ] **Formatting Changes:** Do rounding or unit changes alter displayed values readers might compare across report versions?

#### 3. **Honesty Considerations**

- [ ] **Axis Integrity:** Could truncated axes or unlabeled log scales exaggerate the speedup story?
- [ ] **Silent Data Dropping:** Are NaN or outlier rows being excluded without a visible note?
- [ ] **Selective Reporting:** Is the chart built from the aggregate, not a cherry-picked best run?

### Critical Issues Identification

#### 🚨 **RED FLAGS - Alert User Immediately**

These issues must be brought to the user's attention before implementation:

- [ ] **Previously Reported Numbers Change:** The modification alters figures or statistics already in `docs/paper/` - they must be regenerated and the change disclosed
- [ ] **Statistics Methodology Change:** Mean→median, run exclusion, or warmup handling changes without documentation
- [ ] **Schema Assumptions Break Recorded Data:** The change cannot parse existing `results/*.csv` files
- [ ] **Writes Into Recorded Results:** Any operation that would modify `results/*.csv` in place

---

## 15. AI Agent Instructions

### Default Workflow - CODEBASE ANALYSIS FIRST

🎯 **STANDARD OPERATING PROCEDURE:**
When a user requests any new Python analysis feature, improvement, or significant change, your **DEFAULT BEHAVIOR** should be:

1. **CHOOSE COMPLEXITY LEVEL** - Use the triage at the top to determine 🟢🟡🔴
2. **ANALYZE EXISTING CODEBASE** (🟡🔴 only) - Understand current scripts, the CSV contract, and established patterns FIRST
3. **EVALUATE STRATEGIC NEED** (🟡🔴 only) - Determine if multiple solutions exist or if it's straightforward
4. **STRATEGIC ANALYSIS** (🟡🔴 only) - Present solution options with pros/cons and get user direction
5. **CREATE APPROPRIATELY-SIZED TASK DOCUMENT** in `docs/tasks/` using the right sections for complexity level
6. **🚨 PRESENT TASK DOCUMENT WITH A/B/C OPTIONS** - Combined approval and implementation choice step
7. **IMPLEMENT THE FEATURE** only after user chooses option B

**DO NOT:** Create massive 700-line task documents for a figure-label change
**DO:** Use the quick-start template for 80% of tasks
**DO:** Only use full analysis for genuinely complex changes (methodology, schema, report pipeline)
**DO:** Route any C++/CUDA or CSV-writer work to `task_template.md`

### Implementation Approach - CRITICAL WORKFLOW

🚨 **MANDATORY: Always follow this exact sequence:**

**🛑 CRITICAL ADDITION (Added after workflow analysis):**

```
⚠️  WORKFLOW IMPROVEMENT ⚠️

Step 5 combines task document presentation with implementation options:
- Present task document summary WITH A/B/C choices in one message
- Option C naturally handles task document modification requests
- Option B serves as task document approval + implementation go-ahead
- This prevents workflow confusion and redundant approval steps
```

1. **COMPLEXITY TRIAGE FIRST (Required)**
   - [ ] **Determine if this is 🟢🟡🔴** based on scope and impact
   - [ ] **Use appropriate sections only** - don't fill out everything
   - [ ] **Default to 🟢 SIMPLE** unless clearly complex

2. **ANALYZE EXISTING CODEBASE** (🟡🔴 only)
   - [ ] **Use `list_dir` to explore** `analysis/` and `results/` (what CSVs actually exist)
   - [ ] **Use `read_file` to examine** the scripts related to your task and `analysis/pyproject.toml`
   - [ ] **Read an actual `results/*.csv` header** - never assume the schema
   - [ ] **🚨 INSPECT FUNCTION DEFINITIONS** - See Section 2, Step 4 for the detailed function inspection workflow

3. **STRATEGIC ANALYSIS** (🟡🔴 if needed)
   - [ ] **Present solution options** with pros/cons analysis for each approach
   - [ ] **Include implementation complexity and risk levels** for each option
   - [ ] **Provide clear recommendation** with rationale
   - [ ] **Wait for user decision** on preferred approach

4. **CREATE APPROPRIATELY-SIZED TASK DOCUMENT (Required)**
   - [ ] **🟢 SIMPLE: Use sections 1,4,10,11 only** (~150 lines)
   - [ ] **🟡 STANDARD: Use sections 1,2,3,4,6,8,10,11** (~400 lines)
   - [ ] **🔴 COMPLEX: Use all sections** (~600+ lines)
   - [ ] **🔢 FIND LATEST TASK NUMBER**: Use `list_dir` to examine docs/tasks/
   - [ ] **Name the file** using the pattern `XXX_brief_task_name.md`

5. **PRESENT TASK DOCUMENT & IMPLEMENTATION OPTIONS (Required)**
   - [ ] **Present the complete task document summary AND implementation options together:**

   ```
   📋 **Task Document Created**

   I've created a [COMPLEXITY LEVEL] task document that proposes [BRIEF SUMMARY OF APPROACH].

   **👤 How would you like to proceed?**

   **A) Preview Detailed Code Changes**
   Show me exactly what files will be modified with before/after code examples before implementing.

   **B) Approve and Start Implementation**
   The task document looks good - proceed with implementation phase by phase.

   **C) Modify the Approach**
   I have questions or want to change something about the proposed solution.
   ```

   - [ ] **Wait for explicit user choice** (A, B, or C) - never assume or default
   - [ ] **If A chosen**: Provide detailed code snippets showing exact changes planned
   - [ ] **If B chosen**: Begin phase-by-phase implementation immediately
   - [ ] **If C chosen**: Address feedback and re-present options

6. **IMPLEMENT PHASE-BY-PHASE (Only after Option B approval)**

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
     • analysis/analyze.py (+20 lines): [brief description of changes]
     • analysis/plot_results.py (-5 lines, +12 lines): [brief description of changes]
   - Commands executed: [uv sync, uv run ruff check, uv run mypy, etc.]
   - Python validation: ✅ All imports work / ❌ [specific import issues]
   - Type checking: ✅ MyPy passes / ❌ [specific type issues]
   - Linting status: ✅ Ruff passes / ❌ [specific linting issues]

   **🔄 Next: Phase [X+1] - [Phase Name]**
   - Will modify: [specific files]
   - Changes planned: [brief description]
   - Estimated scope: [number of files/changes expected]

   **Say "proceed" to continue to Phase [X+1]**
   ```

   d. **Wait for "proceed"** before starting next phase
   e. **Repeat for each phase** until all implementation complete
   f. **🚨 CRITICAL:** After final implementation phase, you MUST proceed to Phase 4 (Comprehensive Code Review) - DO NOT skip this step

   **🚨 PHASE-SPECIFIC REQUIREMENTS:**
   - [ ] **Real-time task completion tracking** - Update task document immediately after each subtask
   - [ ] **Mark checkboxes as [x]** with completion timestamps
   - [ ] **Add specific completion notes** (file paths, line counts, key changes)
   - [ ] **Run Python validation** during each phase: compilation, imports, linting, type checking
   - [ ] **Use UV commands exclusively** for dependency management
   - [ ] **Sanity-check new stats/plots** against a small known CSV before marking complete

### Technical Approach Validation

**BEFORE implementing, ALWAYS confirm:**

- [ ] **Headline statistic:** "Should speedups be computed from means or medians? The report will quote this number."
- [ ] **Figure set:** "Timing-breakdown stacked bars plus a speedup bar chart - is that the full set the report needs?"
- [ ] **Output policy:** "Overwrite `docs/paper/figures/*.png` in place, or version the filenames?"

**🚨 For typed patterns and code quality standards, see Section 10 "Code Quality Standards"**

7. **WORKFLOW CONTINUATION**
   - [ ] **After all implementation phases complete**: Proceed to Phase 4 (Comprehensive Code Review)
   - [ ] **Follow the mandatory workflow** outlined in Phase 4 above
   - [ ] **Present "Implementation Complete!" message** and wait for user approval
   - [ ] **Execute comprehensive code review** only after user approval

### What Constitutes "Explicit User Approval"

#### For Combined Task Document & Implementation Options (Step 5)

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
🛑 **NEVER proceed to user testing without completing code review first!**  
🛑 **NEVER skip the final code review recommendation step!**

**🚨 For detailed Python code quality standards, see Section 10 "Code Quality Standards"**

---

## 16. Notes & Additional Context

### Research Links

- [Project spec: `docs/spec/spec_v1.md` - §16 (measurements) defines what the CSVs contain]
- [Visualization theme: `docs/spec/visualization_theme.md` and `analysis/benchmark.mplstyle`]
- [pandas user guide - groupby/aggregation]
- [matplotlib documentation - style sheets, `savefig`]

### Performance Considerations

- [Vectorized pandas operations over Python row loops - trivial at ~100-row scale, but keep the habit]
- [Figure format and DPI for the report - e.g., PNG at 200 dpi, or vector PDF/SVG for print quality]
- [Headless operation - no display dependency, so scripts behave identically locally and over SSH]

---

**CRITICAL GUIDELINES:**

- **🎯 CHOOSE COMPLEXITY FIRST** - Most tasks are 🟢 SIMPLE and should use minimal sections
- **USE THE QUICK-START TEMPLATE** - For 80% of tasks, this is all you need
- **FOCUS ON PROBLEM → SOLUTION → IMPLEMENTATION** - Skip unnecessary analysis for simple changes
- **FOLLOW SECTION 10 CODE QUALITY STANDARDS** - Complete requirements for typed pandas/matplotlib code
- **ALWAYS USE UV** for dependency management
- **NEVER EDIT RECORDED `results/*.csv`** - derived outputs live in console output or `docs/paper/figures/`
- **FOR C++/CUDA WORK** (`src/`, `include/`, `Makefile`, the CSV writer) **USE `task_template.md`**

---

_Template Version: 3.0 - Complexity-Aware_  
_Last Updated: 2026-09-15_  
*Adapted for the CUDA Vector Similarity Benchmark from ShipKit templates (Brandon Hancock)*
