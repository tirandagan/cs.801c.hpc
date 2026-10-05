# Task 003 – Create spec v2 for the midterm scope

**Complexity:** 🔴 COMPLEX in consequence, documents only (sections 1, 2, 4, 11 of `task_template.md`; code-only sections 3, 5–10, 13–15 skipped because no source exists)
**Created:** 2026-10-04
**Status:** Done 2026-10-04 (author confirmed Phase 5). Two follow-ups live elsewhere: the predictions file's first commit, which must precede Task 004 Phase 2 and job C0, and its second commit after C0 (Task 005, Task 7.2)
**Spec baseline:** `ai_docs/docs/tiran_project/cuda_vector_similarity_benchmark_spec_final.md` (commit `c38324a`)
**Roadmap phase:** roadmap not yet generated; for the midterm this task and the approved plan stand in for the charter and roadmap
**Decision record:** `ai_docs/research/2026-10-04_midterm_debate/50_approved_plan.md` (approved 2026-10-04), `40_verdict.md`
**Workflow:** `.claude/commands/update_spec_workflow.md`
**Supersedes:** Task 001 (batched-query Option A), which stays in the repo as a record
**Task map:** section 0 of `006_create_midterm_paper_draft.md` says which task files to implement and in what order, and lists every deviation from the original proposal; this task holds the spec-level change inventory those deviations map to

---

## 1. Task Overview

### Task Title

**Title:** Create spec v2, the shared contracts and the pre-registered predictions for the midterm experiment

### Goal Statement

**Goal:** After this task the repository states one experiment, not three. Spec v2 exists side by
side with v1 and says what is measured, with which arms, at which sizes, under which hypotheses and
refutation thresholds. Tasks 004, 005 and 006 can then be built against fixed names, a fixed CSV
schema and a predictions file that is committed before any timed sweep runs. `CLAUDE.md` and the
course knowledge base stop contradicting the plan. **No code is written in this task.**

---

## 2. Strategic Analysis

The strategy is already decided: a four-round research debate closed ten motions (nine by
consensus, one 3-to-1) and the author approved the resulting plan on 2026-10-04. This section
records what that changes in the spec and the few values the debate left open.

### Why v1 cannot stand (evidence in `40_verdict.md`, M1, M2, M5)

- §16's first hypothesis ("will not necessarily make it faster") cannot be refuted, and the
  `<<<1,1>>>` control measures one scalar lane without latency hiding, not "hardware alone".
- §14's CPU arm is a scalar loop under the current flags (`-O3 -std=c++17`, no `-march`, no
  OpenMP), so every speedup against it would be discounted.
- §15's sweep has one bandwidth-informative point out of four: at N ≤ 10^4 the kernel sits below
  the launch constant and inside the L2 cache.
- The midterm's mandatory data-reduction clause has no home in v1, and §20 excludes multi-GPU,
  which the instructor named in his proposal feedback.

### Change inventory (v1 → v2)

Categories follow `update_spec_workflow.md`: 🟢 parameter-only, 🟡 additive, 🔴 breaking.

| ID | Cat. | v1 sections | Change |
|---|---|---|---|
| C1 | 🔴 | §16, §21 | Thesis becomes "bytes moved per link, plus a launch constant"; hypotheses H1 to H7 replace the two v1 hypotheses, each with a numeric refutation rule |
| C2 | 🔴 | §5–§12, §14 | Arms: `cpu_oracle` (FP64, validation only), `cpu_simd_omp`, `gpu_warp` (one warp per candidate, strided register accumulation, shuffle reduction), `two_stage`, `gpu_shard`, and the v1 6×256 two-kernel design kept as `gpu_tree`, an ablation rung. GPU serial is no longer an arm |
| C3 | 🔴 | new section | Data reduction: SZ-style fixed-rate quantizer (per-dimension centre, Δ = 2ε, 8-bit codes, exception side list), scored in the compressed domain, then exact FP32 rescoring of a window |
| C4 | 🔴 | §20 | Multi-GPU on one node (up to 4 H100) moves in scope. Out of the midterm, staged for the final: Q sweep, tiled arm, device-side selection, MPI and multi-node, BEIR/nDCG, pgvector |
| C5 | 🟡 | §15 | Sweep N ∈ {10^2, 10^3, 10^4} labelled re-rank depth and {10^5, 3×10^5, 10^6, 3×10^6} labelled exact search over a shard; K = 10; three scopes (kernel-only, device-resident, streamed-pinned) derived from per-phase timings of the same rows |
| C6 | 🟡 | §17 | ≥ 30 timed repetitions after warmup; median, order-statistic 95% interval and minimum; launch batching at small N; `t0`, `B_pcie`, `B_read` calibrated inside every binary; core placement logged and bound to the GPU's NUMA node |
| C7 | 🟡 | §18 | Lossless arms validate against the FP64 oracle with a derived tolerance. Lossy arms validate against the error bound: zero violations of \|coarse − exact\| ≤ ε‖q‖₁, and recall 1.000 wherever a result is called certified |
| C8 | 🟡 | §2 | Timing uses synthetic unit-norm vectors; fidelity, window and entropy results use real embeddings offline. Fix the v1 inconsistency: §2 names text-embedding-3-small, the dataset is text-embedding-3-large shortened to 1,536 |
| C9 | 🟡 | build | The one shared flags variable gains `-Xcompiler -march=sapphirerapids,-fopenmp`. Flags stay identical across every translation unit |
| C10 | 🟡 | §17 | CSV schema defined once, below, and frozen when the first results file exists |
| C11 | 🟢 | report | Report is LaTeX IEEEtran under `report/midterm/`; data figures are PDF; AI use is disclosed in the Acknowledgment |
| C12 | 🟢 | docs | Course is CS 810-C; syllabus dates and policies folded into the course knowledge base |

### Values the debate left open

The author confirmed the first two rows on 2026-10-04 ("middle of the team's range"). The last two
are my picks and remain open to change until the predictions file's first commit.

| Value | Team's range | Chosen |
|---|---|---|
| H1 refuted if the int8/FP32 kernel-ratio interval's upper end is below | 2.5 / 3.0 / 3.4 | **3.0** |
| Model tolerance (H1, H7) and executed-versus-composed tolerance (H6) | 15% / 20% | **20%** |
| Primary code | global Δ, or per-dimension scale | **global Δ, per-dimension centre** (it is the lecture's quantizer; per-dimension scale is swept offline as a variant) |
| Rule that picks the single ε the GPU runs | side-list cap, or minimise W_cert | **the ε that minimises median W_cert with exceptions counted**, chosen on the 100k slice before the 1M run |

---

## 4. Context & Problem Definition

### Problem Statement

Three documents currently describe three different experiments: spec v1 (Q = 1, three arms,
N ≤ 10^5), Task 001 and the 2026-09-29 expansion (five arms, Q sweep, N ≤ 10^7, pgvector), and the
approved plan. `CLAUDE.md` calls the v1 design "fixed by spec, not open for redesign". Building
against any of them without a revision would violate the project's own first rule.

### Contracts this task fixes for tasks 004 to 006

**Names.** Implementations (`--impl`): `cpu_oracle`, `cpu_simd_omp`, `gpu_warp`, `gpu_tree`,
`two_stage`, `gpu_shard`. Formats (`--format`): `fp32`, `int8`. Scopes are derived in analysis,
never stored: `kernel`, `resident`, `streamed`. Constants: `DIMS = 1536`, `WARP = 32`,
`TOP_K = 10`; `THREADS_PER_BLOCK = 256` and `BLOCKS_PER_CANDIDATE = 6` survive for `gpu_tree` only.

**Quantizer.** For dimension d with centre μ_d (the mean over the corpus) and global bin width
Δ = 2ε: code k = round((x_d − μ_d)/Δ), saturated to [−127, 127]. A saturated element is an
exception; its row, dimension and residual go to a host side list and are added to the returned
score after the device-to-host copy. Coarse score = q·μ + Δ·Σ_d q_d k_d, computed on the device as
c0 + Σ_d q′_d k_d with a host-prescaled query q′ = Δ·q. One uniform bound δ = ε‖q‖₁ (plus FP32
rounding) then holds for every candidate.

**CSV schema, results files** (one row per timed repetition; missing values written as `0.0`):

```
timestamp,git_commit,job_id,hostname,gpu_name,cuda_version,seed,cpus_allowed,
impl,format,n,dims,k,window_w,threads,gpus,batch_m,rep,
h2d_ms,kernel1_ms,kernel2_ms,d2h_ms,select_ms,gather_ms,h2d2_ms,rescore_ms,d2h2_ms,total_ms,
checksum,max_abs_err,bound_violations
```

`kernel2_ms` is non-zero only for `gpu_tree`; the `select` to `d2h2` phases only for `two_stage`.
Calibration goes to a separate file: `constant,value,unit,gpu_index,rep`.

**Predictions file** `ai_docs/prep/midterm_predictions.md`, committed twice: once before C0
(formulae, thresholds, the offline prediction procedure), once after C0 and before C1 (numbers
computed from the constants C0 calibrated). `git log` order is the evidence of pre-registration.

### Success Criteria

- [ ] `..._spec_v2.md` exists beside v1; v1 is untouched; `ai_docs/docs/spec_changelog.md` lists C1 to C12
- [ ] Every hypothesis H1 to H7 in v2 has a prediction, a measurement and a numeric refutation rule
- [ ] The names, quantizer and CSV schema above appear in v2 verbatim and nowhere in conflict
- [ ] `ai_docs/prep/midterm_predictions.md` exists (first commit) with no number taken from the smoke test
- [ ] `CLAUDE.md` no longer contradicts v2; the course knowledge base carries the syllabus facts
- [ ] Task 001's status line reads "Superseded by Task 003 (2026-10-04)"

---

## 11. Implementation Plan

Commits happen only when you ask for them. The author committed Phase 1 together with the task
files, the research record and the dossier as a single commit on `main` (`a5bb1db`, 2026-10-04), so
the workflow's branch and one-commit-per-change convention was not used for this revision. What
matters from here is one ordering: the predictions file must be committed before job C0 runs.
The workflow's `make clean && make` gate is vacuous while no source exists; the gate used here is
a grep audit that no document still asserts a superseded value as current.

### Phase 1: Write spec v2
**Goal:** One authoritative description of the midterm experiment

- [x] **Task 1.1:** Create `ai_docs/docs/tiran_project/cuda_vector_similarity_benchmark_spec_v2.md` ✓ 2026-10-04 (26 sections; 1 to 21 keep v1's numbering, 22 to 26 new)
  - Details: keep v1's section numbering where a section survives; apply C1 to C10; cite the debate record for each breaking change; state plainly which v1 sections are retired
- [x] **Task 1.2:** Create `ai_docs/docs/spec_changelog.md` ✓ 2026-10-04 (C1 to C12 with category, sections, reason, evidence file)
  - Details: one entry per change with category, v1 section, v2 section, reason, evidence file

### Phase 2: Write the predictions file (first commit)
**Goal:** Refutation rules exist before anything is measured

- [x] **Task 2.1:** Create `ai_docs/prep/midterm_predictions.md` ✓ 2026-10-04 (first version; not yet committed, so not yet a pre-registration; section 8 is PENDING until C0 and the offline study at 10^4 and 10^5)
  - Details: H1 to H7, each with formula, the constants it needs, the threshold, and the result that would refute it; the procedure by which W is predicted from ε and the score-gap density before it is measured; the certified-format switch rule (int8 keeps the certified role if median W_cert ≤ 100·K at N = 10^6, otherwise FP16 takes it)

### Phase 3: Synchronize project documents
**Goal:** No document contradicts v2

- [x] **Task 3.1:** Update `CLAUDE.md` ✓ 2026-10-04 (every section rewritten against spec v2 except the JARVIS essentials, rollback, refactor and commit rules, which are unchanged)
  - Details: course number; spec v2 as the source of truth; the benchmark-design section rewritten for the v2 arms (the strided loop is now correct for `gpu_warp`, the 6×256 design belongs to `gpu_tree`); shared flags; multi-GPU in scope; report under `report/midterm/` in LaTeX with PDF figures; layout additions (`jobs/`, `data/`, `report/midterm/`); the "Known stale content" list gains a line that `.claude/` agents and commands still describe v1's three arms
- [x] **Task 3.2:** Update `ai_docs/docs/course_slides/course_knowledge_base.md` ✓ 2026-10-04 (course number; syllabus folded into §1; §2 rewritten against v2; a status block added to §8)
  - Details: fold in the syllabus (dates, grading weights, grace days, generative-AI policy, learning outcomes); correct the course number; rewrite §2's gap table against v2
- [x] **Task 3.3:** Mark Task 001 superseded ✓ 2026-10-04
  - Files: `ai_docs/tasks/001_batched_query_impact_analysis.md` (status line and a banner saying what is stale and what is still useful); done ahead of approval at the author's request so the task map in Task 006 §0.1 is accurate

### Phase 4: Consistency audit (AI-only)
**Goal:** Catch a superseded value still stated as current

- [x] **Task 4.1:** Grep audit ✓ 2026-10-04
  - Result: results-CSV schema identical in spec v2 and this task (31 columns). Fixed: "CS 801C" in `ai_docs/docs/jarvis/README.md` and `07_project_playbook.md` (the playbook also gained a banner saying its example sweep and pgvector rows predate v2); a reading note in the knowledge base §8 for its v1 terms. Left on purpose: the remote directory name `~/cs801c`; v1 terms inside the deviation tables and the change log, where they describe the old proposal; the research record. Not fixed, out of scope: everything under `.claude/`, listed in `CLAUDE.md` "Known stale content"
  - Details: search `CLAUDE.md`, `ai_docs/docs/`, `ai_docs/prep/`, `ai_docs/tasks/003`–`006` for `801C`, `gpu_serial` as an arm, `N = 100,000` as the sweep ceiling, `report.md`, `sm_75`, and for arm, format and column names that differ from the contracts above. `.claude/` is out of scope and reported, not fixed

### Phase 5: Review
**Goal:** You confirm v2 says what you approved

- [x] **Task 5.1:** Present the change summary and wait ✓ 2026-10-04 (author replied "proceed")
  - Details: no code review applies; this is the document-task equivalent. After your confirmation, the second predictions commit waits for C0's calibrated constants (Task 005)
