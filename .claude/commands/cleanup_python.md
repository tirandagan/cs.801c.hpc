# Python Analysis-Scripts Cleanup Template

> **Purpose:** Comprehensive analysis of the benchmark's Python analysis scripts (`analysis/`, managed with UV and `pyproject.toml`) to identify unused code, type issues, performance problems, and cleanup opportunities. This template generates a detailed findings report that gets handed off to `python_task_template.md` for implementation.

> **Scope:** This template is designed for the `analysis/` directory only (plot_results.py, analyze.py, and friends). For the C++/CUDA benchmark code in `src/` and `include/`, use the `cleanup.md` template instead.

---

## 🔍 PHASE 1: Pre-Analysis Setup

### Project Context Analysis

<!-- AI Agent: Analyze the analysis/ scripts to understand their structure and existing tooling -->

#### Technology & Architecture

<!--
AI Agent: Analyze the project to fill this out.
- Check `analysis/pyproject.toml` for dependencies, tool configurations, and dependency groups.
- Check the script set (e.g., `analysis/plot_results.py`, `analysis/analyze.py`, `analysis/benchmark.mplstyle`).
- Check `analysis/uv.lock` for locked dependency versions.
- Check for existing tool configurations (ruff, mypy, formatting).
- Check what the scripts consume (CSV timing outputs in `results/`) and produce (figures/tables for `docs/paper/`).
- If `analysis/` does not exist yet, STOP: the analysis scripts have not been scaffolded — there is nothing to clean (see docs/spec/roadmap.md).
-->

- **Project Type:** [Python analysis scripts - confirmed by presence of `analysis/pyproject.toml`, `analysis/uv.lock`, `.py` files]
- **Scope:** [`analysis/` only — the C++/CUDA benchmark code is covered by `cleanup.md`]
- **Python Version:** [e.g., Python 3.10-3.13 as specified in pyproject.toml]
- **Package Manager:** [UV - confirmed by `uv.lock` presence]
- **Main Scripts:** [e.g., `analysis/plot_results.py` (figures from results CSVs), `analysis/analyze.py` (speedup/statistics tables)]
- **Core Dependencies:** [e.g., pandas, matplotlib; dev group: ruff, mypy, pandas-stubs]
- **Key Architectural Patterns:** [pathlib.Path for all file locations, dataclasses for run records, pandas for CSV loading/aggregation, matplotlib Figure/Axes returned from plotting helpers, `benchmark.mplstyle` for styling]
- **Development Tools:** [e.g., ruff for linting/formatting, mypy for type checking]

#### Current Directory Structure

```
# AI Agent: Run list_dir or tree command to understand the analysis/ layout
[Structure overview - analysis/ scripts, plus the results/ CSVs they read and docs/paper/ figures they write]
```

#### Existing Development Tooling

- **Linting:** [e.g., ruff with specific rules configuration]
- **Type Checking:** [e.g., mypy with strictness settings; pandas-stubs present?]
- **Formatting:** [e.g., ruff format settings]
- **Testing:** [e.g., pytest if a test suite exists — small analysis projects may have none]
- **Package Manager:** [UV - confirmed by uv.lock and pyproject.toml structure]
- **Dependency Groups:** [List groups from pyproject.toml: dev, test, lint, etc.]
- **Scripts Available:** [List any project.scripts from pyproject.toml]
- **Dependencies Count:** [Total project.dependencies vs dependency-groups counts]

---

## 🛠️ PHASE 2: Analysis Tool Setup

### Project Type Detection & Validation

<!--
AI Agent: CRITICAL - Always detect project type first before running any commands!
All commands in this template run FROM the analysis/ directory.
-->

#### Step 1: Validate Python Project Type

```bash
# Run from the repository root
ls analysis/ | grep -E "(pyproject\.toml|uv\.lock)"

# For this cleanup template: Focus on the UV + pyproject.toml project in analysis/ only
# Confirmed by presence of: analysis/pyproject.toml, analysis/uv.lock, analysis/*.py
cd analysis
```

**🚨 MANDATORY PYTHON PROJECT VALIDATION:**

- [ ] **UV Python Project Confirmed:** `pyproject.toml` + `uv.lock` + `.py` files present in `analysis/`
- [ ] **Use UV Commands:** `uv run ruff check`, `uv run mypy`, `uv run pytest` (from `analysis/`)
- [ ] **Skip if C++/CUDA:** If the target is `src/*.cu` or the `Makefile`, use the `cleanup.md` template instead

#### Step 2: Tool Availability Check

```bash
# Verify UV is available and the project is properly set up (from analysis/)
uv --version
uv sync --dry-run  # Check if dependencies resolve correctly

# Verify existing tools are configured (no installation needed - using existing config)
uv run ruff --version
uv run mypy --version
uv run python -c "import pandas, matplotlib; print('analysis stack imports OK')"
```

**✅ No Additional Tool Installation Required:**
Since the project already has development tools configured in `pyproject.toml`, we'll use the existing setup rather than installing additional analysis tools. (Exception: if `pandas-stubs` is missing and mypy is blind to DataFrame types, propose adding it to the dev group — with user approval.)

---

## 🕵️ PHASE 3: Comprehensive Analysis Execution

### Analysis Commands Sequence (Python UV Projects Only)

<!-- AI Agent: Only run these commands after confirming the analysis/ UV project; run everything from analysis/ -->

**🚨 MANDATORY AI AGENT REQUIREMENTS:**

- **NEVER make destructive changes without user approval** - Always show what will be changed first
- **NEVER use `Any` type during cleanup implementation** - This defeats the purpose of Python cleanup
- **ALWAYS find proper types** - Research pandas/matplotlib documentation, use codebase search, check imports
- **FAIL the cleanup** if you cannot find proper types - Ask for help rather than use `Any`
- **VALIDATE zero Any usage** after cleanup using grep commands below
- **AUTO-DETECT project patterns** from pyproject.toml rather than assuming command structure

**🔍 PROJECT PATTERN AUTO-DETECTION:**

```bash
# Auto-detect dependency groups and linting commands from pyproject.toml
python -c "
import tomllib
with open('pyproject.toml', 'rb') as f:
    config = tomllib.load(f)

groups = config.get('dependency-groups', {})
print('📋 Available dependency groups:', list(groups.keys()))

# Determine linting command pattern
if 'dev' in groups and any('ruff' in dep or 'mypy' in dep for dep in groups['dev']):
    print('✅ Use: uv run --group dev ruff check')
elif 'lint' in groups:
    print('✅ Use: uv run --group lint ruff check')
else:
    print('✅ Use: uv run ruff check')
"
```

**🔍 MANDATORY TYPE RESEARCH METHODOLOGY (BEFORE making any type changes):**

1. **Identify the library** (e.g., "pandas", "matplotlib", stdlib "csv"/"pathlib"/"dataclasses")
2. **Search existing codebase** for similar usage patterns: `grep -rn "pd.DataFrame\|Figure\|Axes\|Path" . --include="*.py"`
3. **Try library imports systematically**: `uv run python -c "from matplotlib.figure import Figure; print('Found:', Figure)"`
4. **Check library docs/stubs** for type exports: `uv run python -c "import matplotlib.axes as m; print([x for x in dir(m) if x[0].isupper()])"`
5. **ONLY THEN implement fixes** - never guess or use `Any` as placeholder

**🚨 SPECIFIC TYPE DISCOVERY COMMANDS:**

```bash
# The analysis stack's canonical types
uv run python -c "import pandas as pd; print('✅ pd.DataFrame for results tables, pd.Series for columns')"
uv run python -c "from matplotlib.figure import Figure; print('✅ Figure for figure-returning helpers')"
uv run python -c "from matplotlib.axes import Axes; print('✅ Axes for helpers that draw onto an axis')"
uv run python -c "from pathlib import Path; print('✅ Path for every CSV/figure location')"
uv run python -c "from dataclasses import dataclass; print('✅ dataclass for one timing-run record')"
```

**1. Dependency Analysis:**

```bash
# Check dependency tree and relationships
uv tree

# Check for dependency resolution issues
uv sync --dry-run

# Check for unused dependencies (manual analysis needed - see Phase 4)
# Note: UV doesn't have built-in unused dependency detection
```

**2. Unused Code Analysis:**

```bash
# Run ruff with existing configuration (includes unused imports)
uv run ruff check --output-format=full

# Run mypy with existing configuration for type issues
uv run mypy .

# Check for unused variables and imports specifically
uv run ruff check --select F401,F841 --output-format=full
```

**3. Type Issues Analysis:**

```bash
# Auto-detect linting commands from project configuration
python -c "
import tomllib
with open('pyproject.toml', 'rb') as f:
    config = tomllib.load(f)
    groups = config.get('dependency-groups', {})

    # Determine proper command pattern
    if 'dev' in groups and any('mypy' in str(dep) for dep in groups['dev']):
        print('LINT_CMD=uv run --group dev')
    elif 'lint' in groups:
        print('LINT_CMD=uv run --group lint')
    else:
        print('LINT_CMD=uv run')
"

# Use detected command pattern for type checking
\$LINT_CMD mypy . --no-error-summary

# 🚨 CRITICAL: Check for any types and type: ignore comments
grep -r "Any\|type: ignore" . --include="*.py" --exclude-dir=__pycache__

# 🚨 MANDATORY: Validate no Any types used in function signatures or variable annotations
grep -r ": Any\|-> Any\|Any]" . --include="*.py" --exclude-dir=__pycache__
```

**🚨 TYPE SAFETY ENFORCEMENT RULES:**

- **NEVER use `Any` to resolve type conflicts** - Always find the proper pandas/matplotlib/stdlib types
- **NEVER use `Any` as a quick fix** - Spend time to discover correct types from documentation/imports
- **ALWAYS import specific types** - Use `from matplotlib.figure import Figure` instead of `Any`
- **RESEARCH library types** - Check documentation, stubs (pandas-stubs), search codebase for examples
- **PREVIEW changes before implementing** - Show user what types will be changed and why

**4. Code Quality Analysis:**

```bash
# Format checking (don't auto-format, just check)
uv run ruff format --check --diff

# Additional ruff checks for code quality
uv run ruff check --select C,N,UP,B --output-format=full
```

**5. Import and Module Analysis:**

```bash
# Find potential import issues
grep -r "^from \|^import " . --include="*.py" | head -30

# Check for inconsistent import styles
grep -r "from .* import" . --include="*.py" | wc -l
grep -r "^import " . --include="*.py" | wc -l

# matplotlib style hygiene: styling should come from benchmark.mplstyle, not inline rcParams
grep -rn "rcParams\|plt.style.use" . --include="*.py"
```

**6. Python-Specific File Organization Analysis:**

```bash
# Find __pycache__ directories that might need gitignore
find .. -type d -name "__pycache__" -not -path "*/venv/*" -not -path "*/.venv/*"

# Check __init__.py files (a flat scripts directory usually needs none)
find . -name "__init__.py" -exec wc -l {} + | sort -n

# Find misplaced Python files (scripts belong in analysis/, not results/ or docs/paper/)
find .. -name "*.py" -not -path "*/analysis/*" -not -path "*/venv/*" -not -path "*/.venv/*" | head -10
```

**7. Performance Pattern Analysis:**

```bash
# Find potential performance issues in the analysis code
grep -rn "iterrows\|itertuples" . --include="*.py"        # Row-wise loops over DataFrames - vectorize instead
grep -r "\.append\|\.extend" . --include="*.py" | wc -l   # List comprehension opportunities
grep -r "for.*in.*range" . --include="*.py" | wc -l       # Potential vectorization opportunities

# Repeated CSV loads inside loops (load once, pass the DataFrame)
grep -rn "read_csv\|open(" . --include="*.py"
```

**8. Print Statements and Hardcoded Paths:**

```bash
# Print statements: separate debug dumps (remove) from intentional summary-table output (keep, flag for review)
grep -rn "print(" . --include="*.py"

# Hardcoded absolute paths - these break on the remote GPU machine/cluster
grep -rn '"/Users/\|"/home/\|"/tmp/' . --include="*.py"

# Scattered relative-path literals - should flow through pathlib.Path constants or CLI arguments
grep -rn '"\.\./results\|"results/\|"\.\./report\|"docs/paper/' . --include="*.py"
grep -rn "os\.path" . --include="*.py"   # os.path usage - prefer pathlib.Path
```

---

## 📊 PHASE 4: Findings Report Generation

### 🚨 Critical Issues (Fix Immediately)

<!-- AI Agent: Categorize findings by severity -->

**Type Errors:**

- [ ] **File:** [path] - **Issue:** [mypy error description] - **Impact:** [breaks type checking/runtime]
- [ ] **File:** [path] - **Issue:** [specific type problem] - **Suggested Fix:** [solution]

**Import/Module Errors:**

- [ ] **Import Errors:** [list files with broken imports]
- [ ] **Missing Dependencies:** [packages referenced but not in pyproject.toml]
- [ ] **Configuration Issues:** [pyproject.toml, ruff/mypy config problems]

**Portability Breakers:**

- [ ] **Hardcoded Absolute Paths:** [file:line] — breaks when the scripts run on the remote GPU machine or cluster

### ⚠️ High Priority Issues (Fix Soon)

**Unused Code (High Confidence):**

- [ ] **Unused Imports:** [file] imports [module] but never uses it
- [ ] **Unused Variables:** [file] declares [variable] but never references it
- [ ] **Dead Functions:** [file] defines [function] but no modules call it
- [ ] **Unused Dependencies:** [package] in pyproject.toml but not imported anywhere

**Type Quality Issues:**

- [ ] **🚨 CRITICAL - Any Types:** [file] uses `Any` at [line] - **MUST** be replaced with [specific type] - **NEVER acceptable as quick fix**
- [ ] **Missing Annotations:** [file] function [name] missing return type annotation
- [ ] **Type Ignore Comments:** [file] uses `# type: ignore` at [line] - review if still needed (often solved by pandas-stubs)

**🚨 ANTI-PATTERN PREVENTION:**

- [ ] **NEVER use `Any` to resolve type conflicts** - Always find proper types from pandas/matplotlib/stdlib
- [ ] **NEVER use `Any` for function parameters** - Use specific types (`pd.DataFrame`, `Path`, a run-record dataclass) or protocols
- [ ] **NEVER use `Any` as return type** - Use specific return types (`Figure`, `pd.DataFrame`) or unions

### 🔧 Medium Priority Issues (Improvement Opportunities)

**Performance Patterns:**

- [ ] **Vectorization Opportunities:** [file] iterates DataFrame rows (`iterrows`) where a vectorized expression works
- [ ] **List Comprehension Opportunities:** [file] uses loop that could be comprehension
- [ ] **Repeated I/O:** [file] re-reads the same results CSV inside a loop — load once, pass the DataFrame
- [ ] **Missing Caching:** [file] expensive aggregation could benefit from functools.lru_cache

**Code Organization:**

- [ ] **Misplaced Files:** [file] should be in `analysis/` not [current location]
- [ ] **Large Files:** [file] is [lines] lines, consider splitting loading/statistics/plotting helpers
- [ ] **Import Style Inconsistency:** Mix of absolute/relative imports across scripts
- [ ] **Unnecessary `__init__.py`:** [file] empty init file in a flat scripts directory

**Python-Specific Issues:**

- [ ] **`__pycache__` in VCS:** Bytecode cache directories should be in .gitignore
- [ ] **Version Compatibility:** [file] uses Python feature not supported in required version range
- [ ] **Import Order:** [file] imports don't follow PEP 8 order (stdlib, third-party, local)
- [ ] **Inline Styling:** [file] sets `rcParams` inline instead of using `benchmark.mplstyle`

**Dependency Management:**

- [ ] **Dependency Group Misplacement:** [package] should be in [group] not [current-group]
- [ ] **Version Pinning:** [package] should specify minimum version for stability
- [ ] **Unused Dev Dependencies:** [package] in dev group but not used in development tools

### 📈 Low Priority Issues (Nice to Have)

**Code Style & Consistency:**

- [ ] **Debug Print Statements:** [count] print() statements found — debug dumps should go; deliberate final summary-table output may stay (flag for review)
- [ ] **Inconsistent String Quotes:** Mix of single/double quotes across files
- [ ] **Missing Docstrings:** Functions missing docstring documentation (what CSV columns in, what figure/table out)
- [ ] **Comment Quality:** TODO/FIXME comments that could be addressed

**Modern Python Patterns:**

- [ ] **F-String Opportunities:** [file] uses .format() or % formatting instead of f-strings
- [ ] **Pathlib Usage:** [file] uses os.path instead of pathlib.Path
- [ ] **Dataclass Opportunities:** [file] shuttles run records around as raw dicts that could be a `@dataclass`

### 🔍 Review Recommended (Analysis Logic)

<!-- AI Agent: Identify analysis logic that needs human review but don't suggest automatic changes -->

**Analysis Logic Patterns:**

- [ ] **File:** [path] - **Pattern:** [speedup calculation — which baseline (CPU serial vs GPU serial) divides which?] - **Note:** Review for correctness against the spec's measurement definitions (§17) and the two crossover definitions — kernel-only vs end-to-end (§15.2)
- [ ] **File:** [path] - **Pattern:** [aggregation across repeated runs] - **Note:** The spec requires the MEDIAN after documented warmups (§17) — verify the implementation matches and the report says what was done
- [ ] **File:** [path] - **Pattern:** [H2D/kernel-1/kernel-2/D2H/total decomposition and transfer-fraction figures; log-log time-vs-N] - **Note:** Verify components sum sensibly, crossover annotations land at the right N, and units/labels are correct

---

## 📋 PHASE 5: Action Plan Summary

### Files Requiring Attention

<!-- AI Agent: Create actionable summary organized by file -->

**High Impact Files (Fix First):**

1. **[file-path]** - [count] critical issues: [brief summary]
2. **[file-path]** - [count] critical issues: [brief summary]

**Medium Impact Files:**

1. **[file-path]** - [count] medium issues: [brief summary]
2. **[file-path]** - [count] medium issues: [brief summary]

**Low Impact Files:**

1. **[file-path]** - [count] minor issues: [brief summary]

### Estimated Cleanup Impact

- **Lines of Code Reducible:** ~[number] lines (a small scripts project — expect tens, not hundreds)
- **Files Cleanable:** ~[number] files with unused code
- **Dependencies Removable:** ~[number] packages from pyproject.toml
- **Type Safety Improvement:** [percentage] of Any types can be replaced
- **Performance Gains:** [estimate] loops that can be vectorized / I/O that can be hoisted

### Recommended Cleanup Order

1. **Fix Critical Issues** (Import/Type errors, hardcoded absolute paths) - Est: [time]
2. **Remove Dead Code** (Unused imports/functions/variables) - Est: [time]
3. **Improve Type Safety** (Replace Any types, add annotations) - Est: [time]
4. **Optimize Performance** (Vectorize loops, hoist CSV loads, comprehensions) - Est: [time]
5. **Clean Dependencies** (Remove unused from pyproject.toml) - Est: [time]
6. **Reorganize & Polish** (pathlib everywhere, mplstyle usage, import order) - Est: [time]

---

## 🚀 PHASE 6: Handoff to Implementation

### Task Template Data Package

<!-- AI Agent: Format this data to pass to python_task_template.md -->

**Task Title:** "Python Analysis-Scripts Cleanup - [Project Name]"

**Goal Statement:**
Clean up the `analysis/` scripts by removing [X] unused imports, fixing [Y] type issues, replacing [Z] hardcoded paths with pathlib-based arguments, and removing [N] unnecessary dependencies from pyproject.toml to improve maintainability, type safety, and portability between the local machine and the remote GPU host.

**🚨 CRITICAL TYPE SAFETY REQUIREMENT:**
**ZERO `Any` types permitted in cleanup** - All type conflicts MUST be resolved with proper pandas/matplotlib/stdlib types, never with `Any` as a workaround.

**High-Level Changes Required:**

- Remove unused code ([specific count] imports, [count] functions, [count] variables)
- Fix type issues ([count] Any types, [count] missing annotations) **WITHOUT introducing new Any types**
- Replace hardcoded paths ([count] literals → pathlib.Path constants or CLI arguments)
- Optimize performance ([count] vectorization opportunities, [count] hoisted CSV loads)
- Clean dependencies ([count] unused packages from pyproject.toml)

**TYPE CONFLICT RESOLUTION METHODOLOGY:**

1. **Research library documentation** - Find proper types for pandas/matplotlib
2. **Use codebase search** - Look for existing examples of proper type usage
3. **Import specific types** - `from matplotlib.figure import Figure`
4. **Create dataclasses/protocols if needed** - A `@dataclass` run record beats a `dict[str, Any]`
5. **Use union types** - `str | int` instead of `Any` for multiple valid types

**🎯 COMMON ANALYSIS-STACK TYPE DISCOVERY EXAMPLES:**

```bash
# pandas types (add pandas-stubs to the dev group so mypy sees them)
uv run python -c "import pandas as pd; print('✅ pd.DataFrame for results tables')"
uv run python -c "from pandas import Series; print('✅ Series for single columns')"

# matplotlib types
uv run python -c "from matplotlib.figure import Figure; print('✅ Figure for figure-returning helpers')"
uv run python -c "from matplotlib.axes import Axes; print('✅ Axes for helpers that draw onto an axis')"

# pathlib for every file location
uv run python -c "from pathlib import Path; print('✅ Path for CSV/figure locations - never bare strings')"

# dataclasses for structured run records
uv run python -c "from dataclasses import dataclass; print('✅ dataclass for one timing-run record')"

# stdlib csv typing
uv run python -c "import csv; print('✅ csv.DictReader rows are dict[str, str] - convert to a typed record early')"

# NEVER DO: def load_results(path) -> Any
# ALWAYS DO: def load_results(path: Path) -> pd.DataFrame

# NEVER DO: def plot_speedup(data: Any) -> Any
# ALWAYS DO: def plot_speedup(df: pd.DataFrame, output: Path) -> Figure
```

**Canonical run-record pattern:**

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class RunRecord:
    implementation: str   # "cpu_serial" | "gpu_serial" | "gpu_parallel"
    candidates: int       # sweep point N: 100 | 1_000 | 10_000 | 100_000
    run_index: int
    seed: int
    h2d_ms: float
    kernel1_ms: float     # first-stage kernel (products + block reduction)
    kernel2_ms: float     # second-stage kernel (cross-block reduction + cosine)
    d2h_ms: float
    total_ms: float
    comparisons_per_sec: float
```

**🚨 LIBRARY TYPE RESEARCH CHECKLIST:**

- [ ] **Identify library first** - pandas, matplotlib, or stdlib (csv/pathlib/dataclasses)?
- [ ] **Search codebase for examples** - How do other functions use this type?
- [ ] **Try systematic imports** - Test `from matplotlib.figure import Figure` before writing it
- [ ] **Use Python REPL** - `uv run python -c "..."` to test imports before implementing
- [ ] **Document the discovery** - Record proper import for future reference
- [ ] **NEVER use `Any` as placeholder** - Always complete type research first

**🛡️ INTEGRATION WITH PROJECT RULES (When Present):**

```bash
# Check if the project has specific Python rules to follow (from the repository root)
if [ -d ".cursor/rules" ] || [ -f "CLAUDE.md" ]; then
    echo "📋 Found project-specific rules - validating cleanup against them"
    ls .cursor/rules/python-*.mdc 2>/dev/null | head -5
else
    echo "📋 No project rules found - using standard Python best practices"
fi

# Standing rules for this project's analysis scripts:
python -c "
print('🎯 Analysis-script standards to enforce during cleanup:')
print('- Never use Any; find real pandas/matplotlib/stdlib types')
print('- Python 3.10+ annotation syntax (dict[str, float], X | None)')
print('- All file locations via pathlib.Path, no hardcoded absolute paths')
print('- Plot styling via analysis/benchmark.mplstyle, not inline rcParams')
print('- Immediate ruff/mypy verification after every change')
"
```

**Files to Modify:** [List of all Python files needing changes]

**Dependencies to Add/Remove:** [Specific pyproject.toml changes, e.g., add pandas-stubs to dev group]

**Validation Checklist:**

- [ ] `uv run ruff check` passes with 0 errors
- [ ] `uv run mypy .` passes with 0 errors
- [ ] All imports resolve correctly (verified through mypy)
- [ ] No unused dependencies remain in pyproject.toml (verified through manual analysis)
- [ ] All files follow consistent import patterns
- [ ] Performance patterns implemented where safe
- [ ] No debug print() statements remain (deliberate summary-table output is allowed and documented)
- [ ] No hardcoded absolute paths remain; all file locations flow through pathlib.Path
- [ ] Plots regenerate identically: `uv run python plot_results.py` runs cleanly against the CSVs in `results/` and rewrites the report figures (including the log-log time-vs-N and crossover figures)
- [ ] Tables regenerate: `uv run python analyze.py` reproduces the summary statistics
- [ ] **🚨 CRITICAL: Zero `Any` types remain** - `grep -r ": Any\|-> Any\|Any]" . --include="*.py" --exclude-dir=__pycache__` returns ZERO results
- [ ] **All type errors resolved with proper types** - No `Any` used as workaround for type conflicts
- [ ] **Library types properly imported** - All pandas/matplotlib types discovered and imported correctly
- [ ] **Specific type examples documented** - Record proper imports used (e.g., `from matplotlib.figure import Figure`)
- [ ] **Type research methodology followed** - Confirmed proper types were researched, not guessed
- [ ] If a test suite exists: `uv run pytest` passes all existing tests

**🚨 POST-CLEANUP ANY TYPE AUDIT:**

```bash
# This command MUST return zero results after cleanup (from analysis/)
grep -r ": Any\|-> Any\|Any]" . --include="*.py" --exclude-dir=__pycache__ --exclude-dir=.venv

# Only these legitimate Any imports should remain (if needed)
grep -r "from typing import.*Any\|import.*Any" . --include="*.py"
```

### User Review & Feedback Section

<!-- User fills this out after reviewing the findings -->

**Approved Changes:**

- [ ] Fix all critical issues automatically
- [ ] Remove all detected unused code
- [ ] Fix all type issues
- [ ] Apply all safe performance optimizations
- [ ] Replace all hardcoded paths
- [ ] Clean all unused dependencies

**Modifications Requested:**

- [ ] Skip certain files: [list files to exclude]
- [ ] Keep certain "unused" code: [list code to preserve — e.g., helpers staged for a planned experiment's plots]
- [ ] Don't remove certain dependencies: [list packages to exclude]
- [ ] Different organization approach: [specify preferences]

**Analysis Logic Review Items:**

- [ ] Review speedup-calculation logic in: [list files]
- [ ] Verify aggregation across repeated runs (median-of-repeats per spec §17; spread reporting) in: [list files]
- [ ] Check figure output paths and `benchmark.mplstyle` usage in: [list files]

**Additional Instructions:**
[Any specific guidance or preferences for the Python cleanup implementation]

---

## 📁 Generated Files & Reports

### Analysis Output Files

- `python-cleanup-analysis-report.md` - Full detailed findings
- `unused-code-report.txt` - Ruff and unused import/variable output
- `type-issues-report.txt` - MyPy violations and Any usage
- `dependency-analysis.txt` - UV tree output and unused dependency analysis
- `performance-opportunities.txt` - Vectorization and I/O-hoisting opportunities
- `library-types-discovered.txt` - Record of proper pandas/matplotlib/stdlib types found and imported

### 🚨 IMPLEMENTATION FAILURE CONDITIONS

**STOP CLEANUP IMMEDIATELY if:**

- [ ] **Cannot find proper library types** - Don't guess, don't use `Any`, STOP and ask for help
- [ ] **Type conflicts cannot be resolved** - Don't use `Any` as workaround, PAUSE and research more (check pandas-stubs first)
- [ ] **Library stubs are missing or unclear** - Request user guidance (e.g., approve adding pandas-stubs) rather than implement with `Any`
- [ ] **Would make destructive changes** - ALWAYS show user what will be changed before implementing

**🛡️ USER APPROVAL REQUIRED BEFORE:**

- [ ] **Removing any functions/classes** - Show what will be deleted and why
- [ ] **Changing type annotations** - Show before/after comparison
- [ ] **Removing imports** - Explain what's unused and impact
- [ ] **Modifying analysis logic** (speedup math, aggregation) - Never assume it's safe to change

**Example Failure Messages:**

- ❌ "Cannot determine proper types for this DataFrame groupby result - stopping cleanup to avoid Any usage"
- ❌ "pandas-stubs is not installed and mypy cannot see DataFrame types - please confirm adding it to the dev group"
- ❌ "Type conflict in plot_results.py cannot be resolved without matplotlib documentation - please advise"
- ❌ "About to remove [X] plotting helpers - please confirm this is safe before proceeding"

**💬 REQUIRED USER CONFIRMATION FORMAT:**

```
📋 PROPOSED CHANGES PREVIEW:
🗑️  WILL DELETE:
   - old_plot_experiments.py (superseded by plot_results.py, no imports found)
   - compute_geomean() in analyze.py (no callers found)

🔧 WILL MODIFY:
   - rows: Any → rows: list[RunRecord] (dataclass defined in analyze.py)
   - def plot_speedup(data) → def plot_speedup(df: pd.DataFrame, output: Path) -> Figure
   - 3 debug print() statements removed (final summary-table prints kept)
   - "results/timings.csv" literals → RESULTS_DIR: Path constant + CLI argument

✅ Please confirm these changes are acceptable before proceeding.
```

### Next Steps

1. **Review this analysis** and provide feedback in the "User Review & Feedback Section"
2. **Analysis will be fed to `python_task_template.md`** to create the implementation task
3. **Implementation task will execute** the approved cleanup changes **ONLY with proper library types**
4. **Validation will confirm** all changes work correctly — ruff/mypy clean, plots and tables regenerate from the results CSVs, **AND zero Any types remain**

---

_This Python cleanup analysis template ensures comprehensive health assessment of the uv-based `analysis/` scripts and provides structured data for automated cleanup implementation via `python_task_template.md`._

*Template Version: 2.0 | Last Updated: 2026-09-15*

*Adapted for the CUDA Vector Similarity Benchmark from ShipKit templates (Brandon Hancock)*
