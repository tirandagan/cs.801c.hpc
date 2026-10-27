# Task 009 – Add HNSW query timing on a JARVIS node

**Complexity:** 🔴 COMPLEX (sections 1, 2, 4, 6, 9, 10, 11 of `task_template.md`; section 3 is Task 008 §2, which this reuses unchanged; sections 5, 7 and 8 do not apply: no device code, no GPU buffer, no kernel. It is 🔴 because it changes what the paper claims and adds a measurement job)
**Created:** 2026-10-27
**Status:** Approved 2026-10-27: option A, with proposals (1) and (2) of the update below (wider efSearch grid, IVF timed in the same job) and this task's own timing module (Task 011 D8 A). Proposal (3), the harness check, was not chosen. Target: job C3 submitted by the author on 2026-10-28, for the IWBDR-6 paper (Task 010). In progress: Phase 1 drafted.
**Spec baseline:** `docs/spec/spec_v2.md` with `docs/spec/spec_v3_delta.md` (both at commit `6f9dcfd`). This task needs spec change **C14** (§20, §17, §25), routed through `update_spec_workflow.md` in Phase 1
**Roadmap phase:** roadmap not yet generated; extends Task 008 (H8)
**Cluster baseline:** `docs/jarvis/09_verified_environment.md`
**Decision record:** the author, 2026-10-27: "please add time measurement to the efsearch so we can compare to gpu - this is a critical metric and i want it for both the hnsw window check and for the paper". Laptop timings for the research note: [`docs/research/2026-10-27_hnsw_window_check/`](../research/2026-10-27_hnsw_window_check/README.md). Earlier laptop pilot and published pgvector hardware: [`docs/research/2026-10-20_pgvector_hardware/`](../research/2026-10-20_pgvector_hardware/README.md)
**Depends on:** Task 008 Phases 1 and 2 (`analysis/ann_faiss.py`, `analysis/study_ann.py`), job C1 (`results/2026-10-15_211139_c1{a,b}_h100.csv`)
**Update 2026-10-27 (not yet applied; folded in at approval):** the published-benchmark search
([`2026-10-27_hnsw_benchmark_search/`](../research/2026-10-27_hnsw_benchmark_search/README.md) §7)
and Task 011's WP-D ask for four changes here. (1) Extend the efSearch grid to the union of H8's grid,
ANN-Benchmarks' {10, 20, 40, 80, 120, 200, 400, 600, 800} and {1,280, 2,560, 5,120}. (2) Time IVF-Flat
(nlist 1,000) at nprobe {1 … 128, 256, 512, 1,000} in the same job. (3) Optionally add an untimed
harness check: FAISS HNSW at m 16, efC 256 on ANN-Benchmarks' ada-002 embedding of the same documents,
against Katz's published recall, which needs a line in C14 and a pre-registered tolerance. (4) Choose
between this task's own timing module and cuVS Bench (Task 011, D8). Recommended: keep this module
for every verdict and use cuVS Bench as a labelled cross-check. Sections 6, 9 and 11 below predate
these proposals.

---

## 1. Task Overview

### Task Title

Add HNSW query timing on a JARVIS node.

### Goal Statement

After this task the paper can state, from a recorded file, how long FAISS's HNSW index takes to
answer one query at each efSearch on one core of the same JARVIS node type whose H100 ran the scan,
and how often it is wrong at that effort, beside the GPU scan's measured time and its zero wrong
answers. The question it answers is the one the author calls critical: at the same time per query,
how many queries does the index get wrong?

Not in scope: pgvector or any database (spec v3 §20 still excludes them); throughput with many
queries on many cores (the paper's design is one query at a time, spec v2 §1); tuning the index;
a GPU index.

---

## 2. Strategic Analysis & Solution Options

### Problem Context

Spec v3 §20 defers "an index comparator timed on a JARVIS CPU node under the measurement
invariants" to the final, and `CLAUDE.md` says the FAISS index "is never timed". The window-check
note now has laptop times (Apple M5 Pro, one thread), but `CLAUDE.md` requires every number in the
paper to come from JARVIS, measured in a job the author submits, and a laptop beside an H100 is a
comparison of two machines.

### Solution Options Analysis

**A. Job C3 on a `gpu-h100sxm` node, one core on the GPU's NUMA node (recommended).** The index is
built and searched in one job on the node type that ran C1, bound with the same logic as
`jobs/c1_sweep.sbatch`. The index is built on every local core, then the process pins itself to one
local core and searches one query per call on one FAISS thread, as pgvector answers a query in one
backend. Pros: the index and the scan share a host, the timing obeys the measurement invariants,
and every paper number stays on JARVIS. Cons: Python and FAISS must be installed on JARVIS (`uv` is
absent there), 5.7 GB of corpus must be copied once, and the job holds a GPU node for about an hour
with its GPU idle.

**B. Quote the laptop times in the paper.** Pros: they exist today. Cons: breaks the JARVIS rule,
and an Apple laptop core against an H100 is easy for a reviewer to dismiss.

**C. A CPU-only node.** Pros: no idle GPU. Cons: a third machine in the comparison, and the index
is no longer on the host whose GPU it is compared with.

**D. Throughput: many queries on 16 threads.** Not comparable with one query on the GPU; it belongs
with query batches, which are deferred to the final.

### Recommendation & Rationale

**A.** It is the only option whose numbers the paper may quote under the project's own rules, and
it answers the reader's question on one machine: the host's CPU running the index against its GPU
running the scan. The one-core, one-query setting is the one published pgvector latency runs use
(the 2026-10-20 note, "Single-query, single-thread is the right comparison").

### Decision Request

The author chooses A, B, C or D, and confirms the spec change and the pre-registration in Phase 1.

---

## 4. Context & Problem Definition

### Problem Statement

The paper reports how often HNSW misses but not what it costs, and the window-check note shows the
trade-off only across two machines. A reader's first question is how the 2.02 ms GPU scan compares
with the index's time at each accuracy.

### Success Criteria

- [ ] Spec change C14 and a dated pre-registration in `docs/spec/midterm_predictions.md` are
  committed before job C3 is submitted, and `git log` shows that order. H8's existing thresholds
  are unchanged.
- [ ] `measurement-auditor` has reviewed `jobs/c3_hnsw_time.sbatch` and `analysis/time_ann.py`
  before the job goes to the author, and every finding is fixed or answered.
- [ ] The author submits the job. Claude never runs `sbatch` or `srun` for it.
- [ ] One row per timed search, never aggregated; the warmup pass is untimed and never in the
  timing file; at least 30 timed passes for efSearch up to 640 and the count recorded above that.
- [ ] Accuracy (hits under H8's tie rule) comes from the same build in the same job.
- [ ] Each efSearch is reported by its median per-query time with the order-statistic 95%
  interval and the minimum (`analysis.analyze.summarize`), plus the 99th percentile over queries.
- [ ] Keys under `ann.time.` are generated, and `make_results_tex --check` lists none as undefined.
- [ ] No sentence, key, label or file calls the index pgvector, and the threats say what was timed:
  one core, one query per call, FAISS as a library, no database.
- [ ] `ruff` and strict `mypy` are clean with no `Any` and no `# type: ignore`.

---

## 6. Technical Requirements

### Functional

- **Index.** Exactly Task 008's build A: FAISS 1.15.1 `IndexHNSWFlat`, inner product, M = 16,
  efConstruction = 64, the 10^6-nominal corpus (999,000 rows) added in stored order in shard-sized
  batches. Built in the job on all local cores. The graph hash is recorded. An x86 build may differ
  from the laptop's because SIMD widths change rounding, so no equality with the laptop is required.
- **Grid.** efSearch {10, 20, 40, 80, 160, 320, 640} (H8's grid, `config.ANN_HNSW_EF_SEARCH`) plus
  {1,280, 2,560, 5,120}, so the curve reaches past the GPU scan's time.
- **Search.** k = 10, one query per call, `faiss.omp_set_num_threads(1)`, the process pinned with
  `os.sched_setaffinity` to one core on the GPU's NUMA node after the build, memory bound to that
  node by `numactl --membind`.
- **Clock.** `time.perf_counter_ns` (CLOCK_MONOTONIC on Linux) around `index.search` alone. The
  Python binding's cost is measured on its own: 30 timed calls of a one-row `IndexFlatIP` search,
  written to a calibration file, the analogue of the launch constant (spec v2 §17).
- **Warmup and order.** One untimed pass of every query at every efSearch, which also records
  accuracy. Then timed passes with efSearch interleaved inside each pass and queries in stored
  order: 30 passes up to efSearch 640, 10 above.
- **Inputs on JARVIS.** `data/shards/` (5.7 GB, ten FP32 shards, the queries, the manifest) and
  `results/offline/oracle_rows1000000_top100.{npz,json}` (tracked). The job checks the manifest's
  hashes before building.
- **Python on JARVIS.** `uv` installed in `$HOME` with the official installer (outbound HTTPS works
  from the login node, `09_verified_environment.md`), `uv sync --project analysis --frozen` on the
  login node, and in the job `uv run --project analysis --frozen --offline`. FAISS's x86 wheel picks
  its AVX-512 or AVX2 build at load. `faiss.get_compile_options()` is recorded.

### Non-Functional

- Job C3: `--partition=gpu-h100sxm --gres=gpu:1 --cpus-per-task=64 --mem=64G --time=01:30:00`.
  All 64 cores, as in C1, so that no neighbour shares the node's memory system while it runs.
- Nothing heavy on the login node: `uv sync` and a `python -c "import faiss"` check only.

### Technical Constraints

- Spec change C14 is 🟡 additive (it moves one deferred item into scope). `update_spec_workflow.md`
  wants a `spec-update/<date>` branch, which is blocked while another session has uncommitted
  changes in the shared tree. The commit goes to `main` with the prefix `spec-v4 C14:` on the
  author's word, as the v1 → v2 revision did (`a5bb1db`).
- The pre-registration is written knowing the laptop times, and it says so.
- `CLAUDE.md` says the FAISS index "is never timed" (Out of scope, and the spec v3 summary).
  Another session has `CLAUDE.md` modified, so that edit waits until the tree is quiet, per the
  shared-tree rule, and is listed in Phase 9.

---

## 9. Output Changes

### New results files (immutable, written by the job)

| File | One row per | Columns |
|---|---|---|
| `results/<stamp>_c3hnsw_h100.csv` | timed search | `timestamp, git_commit, job_id, hostname, cpu_model, search_cpu, cpus_allowed, library_version, graph_sha256, m, ef_construction, k, ef_search, rep, query, search_ns` |
| `results/<stamp>_c3acc_h100.csv` | (efSearch, query) of the untimed pass | `timestamp, git_commit, job_id, hostname, graph_sha256, ef_search, query, tol_hits, strict_hits, ndis` |
| `results/<stamp>_c3cal_h100.csv` | timed null call | `timestamp, git_commit, job_id, hostname, search_cpu, rep, null_ns` |
| `results/<stamp>_c3hnsw_h100.json` | job | library build options, input hashes, grid, repetition counts, build seconds (context) |

The GPU results schema of spec v2 §17 is untouched.

### Keys (`analysis/make_results_tex.py`, group `ann.time.`)

`ann.time.ef<E>.ms`, `.lo`, `.hi`, `.p99` for every efSearch; `ann.time.null.us`;
`ann.time.match.ef`, the largest efSearch whose median time does not exceed the GPU FP32 resident
median at 10^6 (from C1), with `ann.time.match.ms` and `ann.time.match.missq`; `ann.time.cpu`, the
CPU model.

### Paper

One figure, `results-4-index-time.pdf`: time per query (log) against the share of queries with a
wrong top 10, HNSW labelled by efSearch, the GPU FP32 scan and the 8-bit pipeline as points at
zero. Two or three sentences after the H8 paragraph of `04_results.tex`, and the threats sentence
"we did not time it" replaced by what was timed.

---

## 10. Code Changes Overview

**New `analysis/time_ann.py`.** The laptop script of the research note
(`docs/research/2026-10-27_hnsw_window_check/scripts/time_hnsw.py`), made a typed module of the
package: reuses `ann_faiss.HnswIndex` (one new method, `search_raw`, that calls the library with no
checks so that the checks are not timed), `study_ann.load_truth`, `data_real.load_corpus`; adds the
null-call calibration, `sched_setaffinity`, provenance columns, and the refusal to overwrite.

```python
# analysis/study_ann.py today (docstring)
No time is a result. Build and search seconds are in the sidecar as context.
```

```python
# analysis/time_ann.py (new, outline)
def run(rows: int, search_cpu: int, out_dir: Path) -> None:
    corpus, truth, queries = load_inputs(rows)          # manifest hashes checked
    index = build_a(corpus)                             # all local cores
    os.sched_setaffinity(0, {search_cpu}); ann_faiss.set_threads(1)
    write_rows(out_dir / "c3cal", null_calls(REPS_CHEAP))
    write_rows(out_dir / "c3acc", warm_pass(index, queries, truth, EFFORTS))   # untimed
    write_rows(out_dir / "c3hnsw", timed_passes(index, queries, EFFORTS, reps_for))
```

**New `jobs/c3_hnsw_time.sbatch`.** The provenance, cpuset and NUMA binding sections of
`jobs/c1_sweep.sbatch` as they are; the first GPU-local core is passed as `--search-cpu`; then
`numactl --physcpubind=$LOCAL_CPUS --membind=$NODE uv run --project analysis --frozen --offline
python -m analysis.time_ann --rows 1000000 --search-cpu $FIRST_LOCAL --out results`.

**Modified:** `analysis/config.py` (`ANN_TIME_EF_SEARCH`, `ANN_TIME_REPS_CHEAP = 30`,
`ANN_TIME_REPS_COSTLY = 10`); `analysis/ann_faiss.py` (`search_raw`); `analysis/load_results.py`
(typed readers for the three kinds, failing fast on missing columns); `analysis/make_results_tex.py`
(`add_ann_time_keys`); `analysis/plot_paper.py` (the figure); `.claude/skills/jarvis-sync/`
(push `analysis/` and, once, `data/shards/` and the two oracle files); the paper sections; the
predictions file; `docs/spec/spec_v4_delta.md` (new) and `spec_changelog.md`; Task 008's status
line; Task 006 §0.1; `docs/jarvis/09_verified_environment.md` (where `uv` was installed).

---

## 11. Implementation Plan

### Phase 1: Spec change and pre-registration

- [ ] **1.1** `docs/spec/spec_v4_delta.md`: C14 moves "an index comparator timed on a JARVIS CPU
  node" from deferred to in scope, limited to FAISS HNSW build A, one core, one query per call;
  §17 gains the three files of section 9; §25 gains the timing. Changelog entry. Commit
  `spec-v4 C14:` on the author's word. ✓ 2026-10-27 drafted (`docs/spec/spec_v4_delta.md`, `spec_changelog.md`), with IVF-Flat
  and the wider grids in scope. 👤 The author approves and commits.
- [ ] **1.2** Draft the C3 entry of the predictions file: predicted median time at efSearch 40 and
  640 on one Xeon core, and the refutable statement for the paper (proposed: "at the largest
  efSearch whose median time does not exceed the GPU FP32 scan's resident median, at least 5% of
  queries have a wrong top 10"). Written knowing the laptop times. 👤 The author sets the threshold
  and commits it before the job. ✓ 2026-10-27 drafted as H8 clause (c) in `docs/spec/midterm_predictions.md` §4 and §9: two
  reference times from C1 (the 8-bit pipeline's whole query, 11.22 ms, headline, threshold 1%; the
  FP32 scan's resident time, 2.016 ms, threshold 5%), with a note that both are expected to hold
  on the laptop's numbers.

### Phase 2: The timing module

- [ ] **2.1** `analysis/time_ann.py`, `config.py`, `ann_faiss.search_raw`.
- [ ] **2.2** A short run on the laptop at 10^5 into the scratchpad (never `results/`) to exercise
  every path, and to give the readers a file to read.

### Phase 3: The job script

- [ ] **3.1** `jobs/c3_hnsw_time.sbatch` from C1's binding block.
- [ ] **3.2** `measurement-auditor` on the script and the module; fix or answer every finding.

### Phase 4: JARVIS environment (Claude may run; no job)

- [ ] **4.1** Install `uv` in `$HOME`; `uv sync --project analysis --frozen`; `import faiss` on the
  login node prints the version and its compile options. Record in `09_verified_environment.md`.
- [ ] **4.2** Push `analysis/`, `data/shards/` and the oracle files (jarvis-sync extension); check
  the manifest's hashes remotely.

### Phase 5: Readers, keys and figure

- [ ] **5.1** Readers, `add_ann_time_keys`, the figure; run against the Phase 2.2 file.

### Phase 6: Basic code validation (AI-only)

- [ ] **6.1** `uv run --project analysis ruff check analysis/` and `mypy analysis/`.
- [ ] **6.2** `uv run --project analysis python -m analysis.make_results_tex --check`.

### Phase 7: Comprehensive code review (on the author's go-ahead)

- [ ] **7.1** `task_review.md`, measurement questions first: what the clock includes, the pin, the
  warmup kept out of the file, accuracy from the same build.

### Phase 8: 👤 Job C3

- [ ] **8.1** 👤 The author runs `sbatch jobs/c3_hnsw_time.sbatch` from `~/cs801c`, after the
  Phase 1 commits.
- [ ] **8.2** Pull with jarvis-sync; ingest with results-ingest; regenerate `results.tex`.

### Phase 9: Documents, from the recorded numbers only

- [ ] **9.1** `04_results.tex`: the sentences, the figure, the threats sentence. Voice rules of
  Task 006.
- [ ] **9.2** `talking_track.tex`: the answer to "Why not just use HNSW?" gains the time.
- [ ] **9.3** The research note's Table 2 gains a JARVIS column beside the laptop one.
- [ ] **9.4** `CLAUDE.md` (Out of scope; FAISS "never timed") and Task 008 §7.2 ("the index was not
  timed"), once the tree is quiet.

**Cut rule.** If job C3 cannot run before the paper's text freeze, the paper keeps "we did not time
it", and the laptop times stay in the research note only.

**Relation to Task 008.** H8's verdict comes from Task 008's registered laptop run (Phase 3, still
waiting on the author's "proceed"). The figure of this task pairs C3's times with C3's own accuracy,
from one build on one machine. If the two accuracies differ by more than a few queries, the paper
says which build each number comes from.
