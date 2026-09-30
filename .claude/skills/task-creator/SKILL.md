---
name: task-creator
description: Create numbered task documents in ai_docs/tasks/ from the project's task templates when the user says "create task", "new task", or "make task". Auto-numbers the file, picks task_template.md (C++/CUDA) or python_task_template.md (analysis/), triages complexity, and drives the template's approval workflow (A/B/C → phase-by-phase "proceed" → "Implementation Complete!" → code review → 👤 user benchmark testing) with chat-facing decisions written in plain benchmark terms.
---

# Task Creator Skill

## Purpose

Turn a request into a numbered, template-backed task document in `ai_docs/tasks/` and then run
that document's workflow exactly. Nothing in this project is implemented from a plan that lives only
in chat; the task document is the durable engineering record, the chat is where the user decides.

This skill is a thin front door. The heavy lifting lives in two templates:

| Work | Template | Path |
|---|---|---|
| C++/CUDA: `src/`, `include/`, `Makefile`, the timing harness, the **CSV writer**, job scripts, smoke tests | CUDA task template | `.claude/commands/task_template.md` |
| Python: anything under `analysis/` (CSV readers, stats, plots, `pyproject.toml`) | Python task template | `.claude/commands/python_task_template.md` |

Spec is `ai_docs/docs/tiran_project/cuda_vector_similarity_benchmark_spec_final.md`. When a template, this skill,
and the spec disagree, the order of authority is **spec → `CLAUDE.md` → template → this skill**.
See "Where the templates are stale" at the end before trusting any number in them.

## When to Activate

Any of these, case-insensitive:

- "create task", "new task", "make task", "create a task", "start a task"
- "help me create a task", "create task document", "create task for [feature]"
- "task this", "let's make this a task", "write up a task for …"
- Another command hands off to a task: `bugfix.md`, `cleanup.md`, `cleanup_python.md`,
  `pr_review.md`, `refactor_cuda.md`, `update_spec_workflow.md` (🔴 changes), `generate_report.md`,
  and the roadmap in `ai_docs/prep/roadmap.md` all escalate here.

Also activate on your own initiative when the user asks for a feature, change, or multi-file fix
without saying "task": the templates' Standard Operating Procedure says the default for any
non-trivial change is *task document first, implementation after approval*. Say what you are doing
("This is more than a one-liner, so I'm creating task 00N first") and proceed.

## When NOT to Activate (route elsewhere)

| The request is really… | Route to | Why |
|---|---|---|
| A one-line fix with an obvious cause and no design choice | just fix it, or `bugfix.md` | A task doc for a typo is overhead |
| A **performance experiment** on existing, baselined code (kernel change, geometry, memory layout, flags, harness) | `improve_performance.md` + `experiment_rollback_plan.md` first; a task doc only if the change is large | Experiments live in `ai_docs/experiments/NNN_name/` with a rollback plan, not only in `tasks/` |
| A performance-neutral move of code | `refactor_cuda.md` | Refactors must not change what is computed or measured |
| A change to the spec itself | `update_spec_workflow.md` | Side-by-side versions, C1/C2 change inventory, one commit per change |
| A prep document (charter, CLI blueprint, data design, roadmap) | `01_…`–`09_…` in `.claude/commands/` | Those are interactive coaching prompts, not tasks |
| Environment / SSH / module / SLURM trouble | `gpu_env_debugging.md`, `setup_environment.md`, `ai_docs/docs/jarvis/README.md` | Not a code task until the environment is ruled out |

Post-v1 ideas (warp shuffle, `__constant__` query, block-size sweep, spec §19 pre-normalized
variant) are experiments, never roadmap tasks (spec §20, `CLAUDE.md` "Out of scope").

## Workflow

### Step 0: Classify the request

Decide in one sentence: is this an implementation task, an experiment, a refactor, a bugfix, a
spec change, or prep work? Use the routing table above. If it is a task, decide which template
applies. Mixed work (a new CSV column *and* the reader that consumes it) uses the CUDA template
with a Python phase, because the CSV writer owns the schema.

### Step 1: Find the next task number

```bash
ls ai_docs/tasks/ | grep -E '^[0-9]{3}_' | sort | tail -1
```

Take the highest `NNN`, add 1, zero-pad to three digits. Empty directory → `001`.
`ai_docs/experiments/` is numbered **independently**; never share a counter between them.
Never reuse or renumber an existing task, even an abandoned one.

### Step 2: Name the file

`NNN_snake_case_name.md`, lowercase, five words or fewer after the number.

- Title and filename use **implementation verbs**: Create, Implement, Build, Add, Configure,
  Extend, Generate. Never QA verbs (Test, Verify, Ensure, Validate) — those name anti-patterns in
  the roadmap rules, and a task whose deliverable is "verify" has no runnable capability.
- Examples: `003_scaffold_repo_and_makefile.md`, `004_implement_cpu_serial_reference.md`,
  `007_add_kernel_split_csv_columns.md`, `011_implement_speedup_plots.md`.

### Step 3: Choose the template

- Touches `src/`, `include/`, `Makefile`, a SLURM job script, or the CSV **writer** → `task_template.md`.
- Touches only `analysis/` → `python_task_template.md`.
- A planning/analysis task whose deliverable is documents (see task 001) → `task_template.md`
  header and sections 1, 2, 4, 11; skip the code-only sections and say so in the header.

### Step 4: Triage complexity — before writing anything

| Level | Sections | Examples in this project |
|---|---|---|
| 🟢 Simple (~150 lines) | 1, 4, 10, 11 | a CLI flag, a bounds-guard off-by-one, a CSV column rename **before any results exist**, a Makefile flag tweak, console formatting, a figure label |
| 🟡 Standard (~400 lines) | 1, 2, 3, 4, 6, 10, 11 (+7/8/9 as relevant) | a new timing split, extending the sweep or crossover output (spec §15), a new validation mode, new CSV columns that `analysis/` must consume, a new plot |
| 🔴 Complex (~600+ lines) | all | a new kernel variant, the two-kernel pipeline itself, the timing harness, a schema change after results exist, anything that changes what the report will claim |

Default to 🟢 unless the change clearly touches measurement, the schema, or more than one
translation unit. A 700-line document for a figure-label change is a failure of triage.

### Step 5: Create the file with the project header block

Every task in this repo opens with the same header (tasks 001 and 002 set the convention):

```markdown
# Task NNN – <Title with an implementation verb>

**Complexity:** 🟢 SIMPLE | 🟡 STANDARD | 🔴 COMPLEX (sections used: …)
**Created:** YYYY-MM-DD
**Status:** Awaiting approval (A/B/C)
**Spec baseline:** `ai_docs/docs/tiran_project/cuda_vector_similarity_benchmark_spec_final.md` (commit `<hash>`)
**Roadmap phase:** <0–6 and phase name from ai_docs/prep/roadmap.md, or "roadmap not yet generated">
**Cluster baseline:** `ai_docs/docs/jarvis/09_verified_environment.md` (only if anything runs on JARVIS)
```

- **Date:** use the `time` MCP tool if present, otherwise `date +%Y-%m-%d` in the shell. Never
  guess or reuse a date from another document.
- **Spec commit:** `git log -1 --format=%h -- ai_docs/docs/<spec file>`.
- **Status** moves through `Awaiting approval (A/B/C)` → `Approved YYYY-MM-DD` → `In progress
  (Phase X)` → `Implementation complete, awaiting code review` → `Code review complete, awaiting
  👤 benchmark testing` → `Done YYYY-MM-DD`. Update it in the file at each transition.

Then paste the template sections chosen in Step 4 and fill Task Title and Goal Statement from the
request. The Goal Statement says what capability exists after the task that did not exist before.

### Step 6: Read before you write

The templates require codebase analysis; in this repo that means, at minimum:

- The spec sections the task touches, cited **by section number** in the doc (§5–§6 mapping,
  §8 reduction, §9–§10 second kernel, §11 query norm, §13 memory, §15 sweep and crossovers,
  §17 timing, §18 validation, §20 scope).
- `CLAUDE.md` "Measurement invariants" and "Who runs what". Every task inherits them.
- The prep documents that exist in `ai_docs/prep/` (`cli_and_functionality.md` is the authority for
  flag names; `data_design.md` for buffers; `output_design.md` for CSV/console). If a prep doc the
  task depends on does not exist yet, say so in the doc rather than inventing the contract.
- The actual files you will modify, and the actual header of a `results/*.csv` if one exists.
  Section 10 (Code Changes Overview) must show real before/after snippets, never imagined ones.
- `ai_docs/docs/jarvis/README.md` and `09_verified_environment.md` before writing anything that
  builds or runs remotely. Module names, partitions, and `-arch` come from there, not from the
  templates' placeholders.

Prefer the project subagents for this reading: `cuda-cpp` for kernels, memory, and the build;
`performance` for timing methodology and results; `python` for `analysis/`.

### Step 7: Follow the template's AI Agent Instructions

Section 16 of the CUDA template (section 15 of the Python one) is the workflow. In order:

1. **Strategic analysis** when more than one viable approach exists (second kernel vs atomics,
   tree vs warp reduction, pinned vs pageable host memory, column set for a schema change).
   Skip it when the spec or codebase already fixes the answer. When in doubt, do it.
2. **Task document** with the sections from Step 4, Code Changes Overview populated from real files.
3. **Present the document with the A/B/C options** — A preview code changes, B approve and start,
   C modify — and wait. Never assume B.
4. **Implement phase by phase.** After every phase: update the doc's checkboxes with `✓ YYYY-MM-DD`
   and file paths, post the phase recap in the template's format, wait for "proceed".
5. After the last implementation phase post the verbatim **🎉 Implementation Complete!** message
   and wait.
6. **Comprehensive code review** on approval, using the template's summary format and
   `task_review.md` as the checklist.
7. Only then **request 👤 USER BENCHMARK TESTING** with exact commands, the sweep points, and
   where the CSVs land. Then wait.

The "What Constitutes Explicit User Approval" tables in the templates define which words count
as approval at each gate. Silence, questions, and change requests are not approval.

## Presenting Recommendations & Decisions in Chat (MANDATORY)

When you reach the template's **Recommendation & Rationale**, **Decision Request**, and
**A/B/C** steps, write them in **two registers**:

- **In the task file:** full technical detail — file paths, function and constant names, launch
  geometry, CSV columns, tolerance predicates, spec section numbers. That is the durable record.
- **In the chat:** translate every decision into plain benchmark-and-results language the user can
  **scan and answer in one pass without opening the task file.**

The user decides from the chat, not the document. A decision the user has to open the task file
to understand is a failed decision prompt.

### Rules for the chat-facing decision block

1. **Lead with the consequence for the measurement, the results, or the report**, not the code.
   Say what the benchmark will measure differently, what the CSV or figure will show, what the
   user will have to run, or what the report will be able to claim. **Do not** put file paths,
   function names, variable or constant names, flags, CSV column names, or predicates in the chat
   question. If a technical term is unavoidable, translate it (not "`kAbsTolerance = 1e-6f`" but
   "a small absolute floor so near-zero scores don't fail on last-bit noise").
2. **State the decision and why it matters** in two sentences: one for the situation, one for the
   choice, in terms of the project's two research questions (decomposition vs hardware; where GPU
   overhead stops dominating) or the report.
3. **Frame each option as an outcome with a trade-off**: what it costs in user GPU time, what it
   changes in comparability with earlier results, what it adds or removes from the report.
4. **Recommend one**, put it first, mark it "(Recommended)", give a few words of why.
5. **Be self-contained** — assume the user will not open the task file.
6. **Keep it short.** Prefer the `AskUserQuestion` tool (one-click answers) or a compact numbered
   list. No rationale dumps.
7. **Flag anything that invalidates existing results or baselines** in the chat block itself
   ("choosing this makes the 2026-10-03 baseline stale; you'd need to re-run the sweep").

Technical depth still belongs in the task file. This rule changes only how a decision is
*surfaced for approval*, never how thoroughly it is *documented*.

### Before → After

❌ **Too technical (never do this in chat):**
> Reduction strategy: keep `sharedDot[256]`/`sharedNorm[256]` sequential-addressing tree with
> `__syncthreads()` between each of the 8 halving stages, vs `__shfl_down_sync` warp reduction plus
> one shared pass over 8 warp partials. Second option changes the summation order so `--validate`
> parity is against `kRelTolerance = 1e-5f`; also invalidates `results/baseline_h100.csv`.

✅ **Outcome-first (do this in chat):**
> **How should the parallel kernel combine the 256 per-thread products?**
> - **Keep the shared-memory tree (Recommended)** — it is the design the spec fixes and what the
>   report's kernel section explains; your existing baseline stays valid.
> - **Switch to warp-level shuffles** — likely a few percent faster at large N, but it is a
>   different algorithm, so it belongs in an experiment folder with a rollback plan, and every
>   timing you've recorded so far would need re-running to stay comparable.

## Same-Task Safeguards (MANDATORY)

Certain kinds of change carry a safeguard that is **part of the same task, never a follow-up**.
Shipping without it does not produce a lint warning; it produces numbers nobody can trust, or
results files that later tooling cannot read. Each rule below says why, what to include, and how
to verify before calling the task done.

### 1. Performance-altering change ⇒ rollback plan and baseline in the same task

**Applies when** the task touches kernel logic, launch geometry, memory layout or transfer
strategy, compile flags, or the timing harness.

**Why:** `CLAUDE.md`: "no baseline, no transformation." Without a recorded baseline there is
nothing to compare against, so a speedup claim is unfalsifiable, and a regression is invisible.

**Default posture:** the rollback plan exists **before** the first code edit.

**Include in the task:** Phase 1 of the CUDA template — classify the change; create
`ai_docs/experiments/NNN_name/` with `rollback.md` (front-matter `status: planned`,
`baseline_commit`, `applied_commits`), following `experiment_rollback_plan.md`; a
👤 user-run full sweep captured to `baseline.csv`; confirm the baseline commit exists and the
tree is clean. Coupled values revert atomically (block size ↔ shared-memory size ↔ blocks per
candidate; `cudaMallocHost` ↔ `cudaFreeHost`).

**Verify before done:** `rollback.md` front matter is `applied` with the real commit hashes;
re-validation states its "within noise" criterion numerically and per sweep point.

### 2. CSV schema change ⇒ writer and every reader in the same task

**Applies when** any column is added to the results CSV, or its meaning changes.

**Why:** the CSV is a public interface between `bin/vecsim`, `analysis/`, and the report. A
writer change without the readers means the next `analyze.py` run raises a `KeyError` or, worse,
silently plots the wrong column.

**Default posture:** append-only. Never rename or reorder an existing column once any file exists
in `results/`. Known-missing values are written as `0.0` with a documented meaning, never blank.

**Include in the task:** the writer change in `main.cpp`; every reader in `analysis/` that names
columns (`config.py` expected-column list, `analyze.py`, `plot_results.py`); the schema table in
`ai_docs/prep/output_design.md` if it exists. One task, one commit.

**Verify before done:** `uv run ruff check analysis/` and `uv run mypy analysis/` pass, and
`uv run python analysis/analyze.py results/<existing>.csv` still runs on an **old** file (or the
task states explicitly that no results files exist yet).

### 3. New translation unit ⇒ Makefile object list under the shared flags, in the same task

**Applies when** a `.cu` or `.cpp` is added or a new binary target is introduced.

**Why:** the Makefile has one flags variable so all three implementations are compiled
identically. A hand-composed `nvcc` line, or a per-target flag override, silently biases every
comparison (`CLAUDE.md` "Identical compile flags"; a CPU baseline at `-O0` is a fabricated
conclusion).

**Include in the task:** the object added to the shared list; no target-specific `NVCCFLAGS`;
`cpu_serial.cpp` still goes through `$(NVCC)`; `-G` absent from any timed build;
`--use_fast_math` absent unless the task *is* that documented experiment.

**Verify before done:** `make clean && make ARCH=sm_90` on the login node (via `module load
cuda12.8/toolkit` or `NVCC=/cm/shared/apps/cuda12.8/toolkit/12.8.1/bin/nvcc`) prints zero
warnings, and `git diff Makefile` shows only the intended lines.

### 4. New CUDA API call or kernel launch ⇒ checked in the same edit

**Applies when** any `cuda*` call or `<<< >>>` launch is added.

**Why:** an unchecked call in a benchmark does not just crash, it fabricates results — a kernel
that never launched because of a bad configuration produces a beautiful 0.00 ms.

**Include in the task:** every API call through `CUDA_CHECK(...)` from `include/cuda_utils.h`;
`cudaGetLastError()` + `cudaDeviceSynchronize()` after every launch; every `cudaMalloc` paired
with a `cudaFree` on every exit path, including the 6N partials buffers; no silent CPU fallback.

**Verify before done:** the grep audit in `task_review.md` §2.3 returns nothing, and
`compute-sanitizer ./bin/vecsim --validate` is clean when a GPU is reachable.

### 5. Anything that runs on JARVIS ⇒ the 👤 boundary is written into the task

**Applies when** the task builds, validates, or times anything remotely.

**Why:** `CLAUDE.md` "Who runs what". An AI-launched sweep produces numbers nobody can honestly
compare (thermals, contention, clock state, cluster etiquette).

**Default posture:** Claude writes the job script and the exact commands; the user submits.
Claude may run `make`, `nvcc -c`, `--validate`, `compute-sanitizer`, and one short timing sanity
check. Full sweeps, `sbatch`, `srun`, `nsys`, `ncu`, and anything quoted in `results/` or the
report are 👤 steps and are labelled that way in the Implementation Plan.

**Deviation pattern:** if the user explicitly asks Claude to submit a job (task 002 is the
precedent), the task doc carries a "🚨 Deviation from Who runs what" block stating why it is
acceptable (timings never quoted in results, seconds of GPU time, short `--time`), and that the
user's "B" approval authorizes **that task only**.

**Verify before done:** no `sbatch`/`srun`/`nsys`/`ncu` appears in any phase marked AI-run;
compute never happens on the login node.

## Documentation conventions inside the task file

- Cite the spec by section number every time a design fact is asserted.
- Named constants only: `DIMS = 1536`, `THREADS_PER_BLOCK = 256`, `BLOCKS_PER_CANDIDATE = 6`.
  N is a runtime sweep parameter across {100, 1,000, 10,000, 100,000}; never write "N = 100" as
  if it were the design.
- Two kernels, six blocks per candidate, one dimension per thread. A strided loop
  (`i = threadIdx.x + k * blockDim.x`) is the pre-revision design; if you find yourself writing
  it, you are copying from a stale document.
- Tolerance is the combined test in `include/validation.h`
  (`|ref - got| <= kAbs + kRel * max(|ref|, |got|)`, `kRel = 1e-5f`, `kAbs = 1e-6f`), never
  bit-for-bit and never relative-only.
- Mark subtasks `[x] … ✓ YYYY-MM-DD` with file paths **as each one finishes**, never batched at the
  end. This is the audit trail the code review reads.
- Results sections in the report are TODO placeholders while `results/` is empty. Never
  fabricate a number in a task document either.
- Commits follow Conventional Commits; one comprehensive commit per session is preferred. There
  is no remote.

## Key Points

- **Auto-numbering is mandatory.** Always scan and take the next number; `experiments/` counts separately.
- **File location** is always `ai_docs/tasks/`.
- **The template does the heavy lifting.** Don't reinvent the workflow; run it.
- **Triage first.** 🟢 by default; a bloated task doc is as much a defect as a missing one.
- **Header block** with complexity, date, status, spec commit, roadmap phase.
- **Chat decisions in benchmark terms; task-file decisions in code terms.** Both, every time.
- **Same-task safeguards:** rollback plan, CSV readers, Makefile flags, `CUDA_CHECK`, 👤 boundary. Never deferred.
- **Spec wins** over every template and over this skill.

## Example Usage

**User says:** "create a task for adding warp-shuffle reduction to the parallel kernel"

1. Step 0: this is a kernel-logic change on the spec-fixed design → it is an **experiment**, not
   a roadmap task. Say so; route through `experiment_rollback_plan.md` and `improve_performance.md`,
   and ask (in chat, in outcome terms) whether the user wants it journaled under
   `ai_docs/experiments/` instead. If a task doc is still wanted for phased execution, it is 🔴 and
   Phase 1 is the rollback plan with a 👤 baseline sweep.

**User says:** "create a task for the CSV writer with the two-kernel split"

1. Scan `ai_docs/tasks/` → highest is 002 → next is **003**.
2. CSV writer is C++ → `task_template.md`. Consumers in `analysis/` are touched too → same task,
   Python phase at the end (Safeguard 2).
3. 🟡 Standard: sections 1, 2, 3, 4, 6, 9, 10, 11.
4. Create `ai_docs/tasks/003_add_two_kernel_csv_writer.md` with the header block; read
   `05_generate_cli_and_functionality.md`'s schema and `performance-agent.md`'s provenance columns;
   strategic analysis presents the merged-superset schema as the recommendation, phrased in chat as
   "which columns will the report be able to cite later, and can old files still be read".
5. Present A/B/C and wait.

**User says:** "create a task to plot speedup vs N"

1. Next number as above.
2. Only `analysis/` → `python_task_template.md`, 🟢 or 🟡 depending on whether `config.py` and the
   style file already exist.
3. Read an actual `results/*.csv` header (or state none exists); name the figure
   `report/figures/results-2-speedup-vs-n.png`; single `plt.style.use(config.STYLE_PATH)`,
   no `plt.show()`, `fig.savefig(..., dpi=config.FIGURE_DPI, bbox_inches="tight")`.
4. Gates are `uv run ruff check` and `uv run mypy`; no pytest exists.

## Success Criteria

- ✅ Task file created with the correct sequential number in `ai_docs/tasks/`
- ✅ Correct template chosen (CUDA vs Python) and complexity triaged, with only the matching sections present
- ✅ Header block complete: complexity, real date, status, spec commit, roadmap phase
- ✅ Spec sections cited by number; no stale design (1,036 dims, strided loop, single kernel, hard-coded N)
- ✅ Code Changes Overview built from real files, not imagined ones
- ✅ Strategic decisions and A/B/C surfaced in chat in benchmark/results terms, technical detail in the file
- ✅ Same-task safeguards applied where they fire (rollback plan, CSV readers, Makefile flags, `CUDA_CHECK`, 👤 boundary)
- ✅ Approval gates honoured in order: strategic → A/B/C → "proceed" per phase → 🎉 Implementation Complete! → code review → 👤 benchmark testing
- ✅ Checkboxes dated in real time with file paths; status line updated at each transition

## Where the templates are stale (verify against the spec before copying)

Both templates were repurposed from another project and predate parts of the spec revision. Known
issues to override when they surface in a task doc:

- **Spec path.** `CLAUDE.md` and most `.claude/` files cite
  `ai_docs/docs/cuda_vector_similarity_benchmark_spec_final.md`; since commit `c38324a` the file
  lives at `ai_docs/docs/tiran_project/cuda_vector_similarity_benchmark_spec_final.md`. Cite the
  real path in the header block.
- Placeholder hardware: `sm_75`, `sm_86`, `RTX 4090`, `cuda/12.4`, "GPU box". The real target is
  JARVIS (`sm_90`, `cuda12.8/toolkit`, `gpu-h100sxm` / `gpu-h100`, `--gres=gpu:1`).
- Tolerance stated as "1e-5 relative" only. The project's test also has the `1e-6` absolute floor.
- Tool names `list_dir` / `read_file` refer to another harness; use the shell or the Read tool.
- "At least 5 timed repetitions": default reps are undecided (5 in CLI docs, 10 in
  `performance-agent.md`); the task states which it uses and why.
- CLI flag spelling: prefer `--impl`, `--sweep`, `--runs`, `--warmup`, `--seed`, `--csv`,
  `--validate` (from `05_generate_cli_and_functionality.md`) until `ai_docs/prep/cli_and_functionality.md`
  exists, then that file is the authority.
- `09_generate_build_order.md` is stale throughout on numbers and kernel design; only its phase
  structure is trustworthy.
