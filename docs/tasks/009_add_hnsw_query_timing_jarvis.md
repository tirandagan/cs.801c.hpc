# Task 009 – Add HNSW query timing on a JARVIS node

**Complexity:** 🔴 COMPLEX (sections 1, 2, 4, 6, 9, 10, 11 of `task_template.md`; section 3 is Task 008 §2, which this reuses unchanged; sections 5, 7 and 8 do not apply: no device code, no GPU buffer, no kernel. It is 🔴 because it changes what the paper claims and adds a measurement job)
**Created:** 2026-10-27
**Status:** Approved 2026-10-27: option A, with proposals (1) and (2) of the update below (wider efSearch grid, IVF timed in the same job) and this task's own timing module (Task 011 D8 A). Proposal (3), the harness check, was not chosen. Target: job C3 submitted by the author on 2026-10-28, for the IWBDR-6 paper (Task 010). Phase 1 committed by the author in `da45fdd`; Phases 2, 3, 4 done 2026-10-27; Phase 5 and 6 done 2026-10-28 (uncommitted). **State at 2026-10-28 05:52 EDT:** job C3b (1216060) ran last night and its files are pulled; on them H8 (c1) and (c2) both hold, PRELIMINARY (8.1b). Job C3 (1216040) is pending on Priority, estimated to start 2026-10-28 18:39 EDT and to end by 22:39, well before the 2026-10-29 18:00 EDT cutoff, so C3 judges H8 (c) if it completes. Next: the author's "commit and push" of the Phase 5 code, then `sync.sh push-analysis` before C3 starts (so C3's sidecar records `finished_utc`); after C3, 8.2.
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

- [x] Spec change C14 and a dated pre-registration in `docs/spec/midterm_predictions.md` are
  committed before job C3 is submitted, and `git log` shows that order. H8's existing thresholds
  are unchanged. ✓ `d085624` at 22:39 on 2026-10-27; C3 submitted at 22:46.
- [x] `measurement-auditor` has reviewed `jobs/c3_hnsw_time.sbatch` and `analysis/time_ann.py`
  before the job goes to the author, and every finding is fixed or answered. ✓ 3.2.
- [x] The author submits the job. Claude never runs `sbatch` or `srun` for it. ✓ With the
  disclosed deviation of Phase 8: Claude submitted C3 and C3b on the author's explicit instruction.
- [x] One row per timed search, never aggregated; the warmup pass is untimed and never in the
  timing file; the timed passes of each effort follow spec v4 §17's tiers (30 at an untimed median
  of at most 2.5 ms, 10 up to 25 ms, 3 above), and each effort's count is in the log and the sidecar.
  ✓ On C3b's files (8.1b); C3's are checked again at 8.2.
- [x] Accuracy (hits under H8's tie rule) comes from the same build in the same job. ✓ C3b.
- [x] Each effort is reported as the predictions file defines it (section 9, 2026-10-27): the
  median over all its timed searches with a percentile-bootstrap 95% interval over queries, the
  minimum, and the 99th percentile over per-query medians. ✓ `analysis/index_times.py` (5.1).
- [x] Keys under `ann.time.` are generated, and `make_results_tex --check` lists none as undefined.
  ✓ 6.2, on C3b.
- [ ] No sentence, key, label or file calls the index pgvector, and the threats say what was timed:
  one core, one query per call, FAISS as a library, no database. Code, keys and figure: none does
  (2026-10-28). The paper's sentences wait for Phase 9 and Task 010.
- [x] `ruff` and strict `mypy` are clean with no `Any` and no `# type: ignore`. ✓ 6.1.

---

## 6. Technical Requirements

### Functional

- **Index.** Exactly Task 008's build A: FAISS 1.15.1 `IndexHNSWFlat`, inner product, M = 16,
  efConstruction = 64, the 10^6-nominal corpus (999,000 rows) added in stored order in shard-sized
  batches. Built in the job on all local cores. The graph hash is recorded. An x86 build may differ
  from the laptop's because SIMD widths change rounding, so no equality with the laptop is required.
- **Grid.** `config.ANN_TIME_EF_SEARCH`: H8's grid, ANN-Benchmarks' grid and {1,280, 2,560, 5,120},
  15 values; `config.ANN_TIME_NPROBE`: H8's nprobe grid plus {256, 512, 1,000}, 11 values, the last
  an exhaustive scan.
- **Search.** k = 10, one query per call, `faiss.omp_set_num_threads(1)`, the searching thread
  pinned with `os.sched_setaffinity` to the last core on the GPU's NUMA node after the builds and
  gates (core 0 carries most housekeeping), memory bound to that node by `numactl --membind`,
  `OMP_WAIT_POLICY=PASSIVE`, and the inherited OpenMP, BLAS, FAISS and Python variables cleared.
- **Clock.** `time.perf_counter_ns` (CLOCK_MONOTONIC on Linux) around `index.search` alone. The
  Python binding's cost is measured on its own: 30 timed calls of a one-row `IndexFlatIP` search,
  written to a calibration file, the analogue of the launch constant (spec v2 §17).
- **Warmup and order.** One untimed pass of every query at every effort, which also records
  accuracy, and 10 untimed calls of the timed path per effort just before the first timed pass.
  Then timed passes with efforts interleaved inside each pass and queries in stored order, with
  spec v4 §17's tiers. Python's garbage collector is off during the null calls and the timed passes.
- **Inputs on JARVIS.** `data/shards/` (5.7 GB, ten FP32 shards, the queries, the manifest) and
  `results/offline/oracle_rows1000000_top100.{npz,json}` (tracked). The job checks the manifest's
  hashes before building.
- **Python on JARVIS.** Not `uv`, which hangs on the GPFS home (Phase 4.1). `sync.sh setup-python`
  installs python-build-standalone CPython 3.12.9 (sha256-checked) and `analysis/.venv` with the
  exact wheels of `analysis/uv.lock` (`pip --require-hashes`). The job runs `analysis/.venv/bin/python
  -E` directly, checks the venv's versions against `analysis/requirements-jarvis.txt` (environment
  markers evaluated), and records FAISS's compile options and every installed package.
- **Identity.** `sync.sh push-analysis` writes `ANALYSIS_INFO` (the commit, "-dirty" if the code, the
  job script, `docs/spec/` or an input is uncommitted) and `ANALYSIS_SHA256` (every pushed file); the
  job refuses a missing or dirty stamp and runs `sha256sum -c` on the list.

### Non-Functional

- Job C3: `--partition=gpu-h100sxm --gres=gpu:1 --cpus-per-task=64 --mem=96G --time=04:00:00`.
  All 64 cores, as in C1, so that no neighbour shares the node's memory system while it runs. The
  audit's estimate is 1.5 to 2.1 hours, most of it IVF at 256 to 1,000 lists (one core scans 10^6
  FP32 rows in about 415 ms in C1).
- Nothing heavy on the login node: downloads, `pip install` of wheels and an import check only.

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
| `results/<stamp>_c3hnsw_h100.csv` | timed search | `family, effort, rep, query, search_ns` |
| `results/<stamp>_c3acc_h100.csv` | (family, effort, query) of the untimed pass | `family, effort, query, tol_hits, strict_hits, ndis, coarse_ndis` |
| `results/<stamp>_c3cal_h100.csv` | timed null call | `rep, call, null_ns` |
| `results/<stamp>_c3hnsw_h100.json` | job | everything constant over the job (spec v4 §17 as amended 2026-10-27): commit, job, host, CPU model, search core and its frequency policy before and after, cores allowed, bind command, library build options, every installed package, input and shard hashes, each index's parameters, identity hash and gate, grids, each effort's pass-rule input and pass count, build seconds (context) |

The kinds keep the node-type suffix `_h100` of the other results files although they hold CPU times;
readers, figures and the paper say "one CPU core". The column tuples move to `config.py` beside
`RESULTS_COLUMNS` when the readers are written (Phase 5). A cross-check for the readers: IVF at
1,000 lists scans every row on one core, so its median should be near C1's `cpu_simd_omp` fp32 at
one thread and 10^6 rows (about 415 ms on g011); a large gap points at the core or the binding.

The GPU results schema of spec v2 §17 is untouched.

### Keys (`analysis/make_results_tex.py`, group `ann.time.`, as built 2026-10-27)

From the run the registered rule names (C3 if it completed by 2026-10-29 18:00 EDT, else C3b;
`load_results.judging_index_timing`): `ann.time.run` (C3 or C3b), `ann.time.place.s` (where it was
timed, as the end of a sentence), `ann.time.host`, `ann.time.cpu`, `ann.time.null.us`; for every
effort `ann.time.ef<E>.{ms, lo, hi, p99, min, missq, passes}` and `ann.time.np<P>.{…}` (median over
all timed searches, its interval from resampling queries, the 99th percentile of per-query medians,
the minimum, the queries that miss, the timed passes); for H8 (c1) `ann.time.pipe.{ref, threshold,
ef, ms, missq, missshare, missshare.lo, missshare.hi}` and `ann.h8c1.verdict(.s)`; for H8 (c2) the
same under `ann.time.scan` and `ann.h8c2`. Notes, not keys: which file was read and why, PRELIMINARY
before the cutoff, warnings for uncommitted code, a non-SLURM file or another corpus size, and the
instrument check against Task 008's build A at efSearch 40.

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
`jobs/c1_sweep.sbatch`; the identity and venv checks; the last GPU-local core passed as
`--search-cpu`; then `numactl --physcpubind=$LOCAL_CPUS --membind=$NODE analysis/.venv/bin/python -E
-m analysis.time_ann --rows 1000000 --stamp $STAMP --search-cpu $SEARCH_CPU --out-dir results
--require-clean`.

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

- [x] **1.1** `docs/spec/spec_v4_delta.md`: C14 moves "an index comparator timed on a JARVIS CPU
  node" from deferred to in scope, limited to FAISS HNSW build A, one core, one query per call;
  §17 gains the three files of section 9; §25 gains the timing. Changelog entry. Commit
  `spec-v4 C14:` on the author's word. ✓ 2026-10-27 drafted (`docs/spec/spec_v4_delta.md`, `spec_changelog.md`), with IVF-Flat
  and the wider grids in scope. 👤 The author approves and commits. ✓ 2026-10-27: approved ("approve
  C14 and C15"), committed in `d085624`.
- [x] **1.2** Draft the C3 entry of the predictions file: predicted median time at efSearch 40 and
  640 on one Xeon core, and the refutable statement for the paper (proposed: "at the largest
  efSearch whose median time does not exceed the GPU FP32 scan's resident median, at least 5% of
  queries have a wrong top 10"). Written knowing the laptop times. 👤 The author sets the threshold
  and commits it before the job. ✓ 2026-10-27 drafted as H8 clause (c) in `docs/spec/midterm_predictions.md` §4 and §9: two
  reference times from C1 (the 8-bit pipeline's whole query, 11.22 ms, headline, threshold 1%; the
  FP32 scan's resident time, 2.016 ms, threshold 5%), with a note that both are expected to hold
  on the laptop's numbers. ✓ Committed in `d085624` before C3's submission, with the section 9
  entries; the rule for C3 or C3b followed in `4f65c5c`, before either job started.

### Phase 2: The timing module

- [x] **2.1** `analysis/time_ann.py`, `config.py`, `ann_faiss.search_raw`. ✓ 2026-10-27, on the
  author's "proceed". `analysis/time_ann.py` (new); `analysis/ann_faiss.py` (`set_effort` and
  `search_raw` on both index classes, `IvfIndex.content_sha256`, `NullIndex`); `analysis/study_ann.py`
  (`Built.index`, so that C3 reuses H8's builders, gate and scoring unchanged); `analysis/config.py`
  (`ANN_TIME_*`: the 15 efSearch and 11 nprobe values, the pass tiers 30/10/3 at 2.5 and 25 ms, the
  null calls). Per-row provenance moved to the sidecar to keep the per-search file near 12 MB instead
  of about 110 MB; recorded as a dated amendment to C14 (`spec_v4_delta.md` §17, `spec_changelog.md`).
  ruff, `ruff format --check` and strict mypy clean on 21 files.
- [x] **2.2** A short run on the laptop at 10^5 into the scratchpad (never `results/`) to exercise
  every path, and to give the readers a file to read. ✓ 2026-10-27, `--passes-cap 2`, 4 min: both
  gates passed; every one of the 26 efforts ran; 52,000 timed rows, 26,000 accuracy rows, 30,000 null
  calls (median 1.4 µs); the HNSW graph hash `9799497f640c46e1` equals Task 008's 10^5 pilot, so C3
  builds H8's index A exactly; IVF at nprobe 1,000 (every list) misses no query. Files kept in the
  session scratchpad for Phase 5.

### Phase 3: The job script

- [x] **3.1** `jobs/c3_hnsw_time.sbatch` from C1's binding block. ✓ 2026-10-27: provenance, the
  GPU's NUMA node from `nvidia-smi` and sysfs, `numactl --physcpubind=<local cores> --membind=<node>`,
  the first local core passed as `--search-cpu`; refuses a missing or dirty `ANALYSIS_INFO` and a
  missing venv; 64 cores, 96 GB, 2 h 30 min (my estimate of the run is 45 to 70 minutes).
- [x] **3.2** `measurement-auditor` on the script and the module; fix or answer every finding.
  ✓ 2026-10-27: 19 findings, one blocking. Clock, warmup, threads, pinning, accuracy pairing and file
  handling passed. Fixed: the identity tied to the files (`ANALYSIS_SHA256` and `sha256sum -c`; the
  old stamp removed first; `--delete` for `analysis/`; `docs/spec/` and the inputs in the dirty
  check); the venv checked against the pushed requirements; the last local core instead of core 0,
  with its governor, frequency and interrupt count logged before and after; `--time=04:00:00`; the
  calibration written as soon as it exists; the null calls with the garbage collector off; 10 raw
  warmup calls per effort; the pass counts printed; the pin worded as the searching thread's and
  `OMP_WAIT_POLICY=PASSIVE`; the inherited environment logged and cleared, Python run with `-E`;
  manifest, shard and oracle hashes, the bind command, the huge-page policy and every installed
  package in the sidecar; files published with `os.link` so that no name is ever overwritten; the
  comment's "one machine" changed to the node type; this task brought in line with spec v4 §17; the
  median of H8 (c), the node and the per-call work inside the clock defined in the predictions file
  (section 9, 2026-10-27). Answered, not changed: the `_h100` suffix and the column tuples' home
  (section 9 above), FAISS's per-call work (the threats sentence), the nprobe-1,000 cross-check
  (section 9 above). **The blocking finding is the author's:** C14's approval and the commit of the
  predictions file before submission; `push-analysis` now marks the push dirty until `docs/spec/` is
  committed, and the job refuses a dirty push.

### Phase 4: JARVIS environment (Claude may run; no job)

- [x] **4.1** Python on JARVIS and the import check; recorded in `09_verified_environment.md`.
  ✓ 2026-10-27, **not with `uv`**: `uv` 0.6.6 hung on the GPFS home (an extraction thread blocked; the
  process became an unkillable zombie holding its lock), reproduced twice. Instead
  `sync.sh setup-python`: python-build-standalone CPython 3.12.9 (sha256-checked) in
  `~/.local/cpython-3.12.9`, `~/cs801c/analysis/.venv`, and the exact wheels of `analysis/uv.lock`
  through `pip --require-hashes --only-binary :all:`. The import check prints python 3.12.9, numpy
  2.5.3, faiss 1.15.1, `OPTIMIZE DD AVX2 AVX512 AVX512_SPR AVX512_VPOPCNT`.
- [x] **4.2** Push `analysis/`, `data/shards/` and the oracle files (jarvis-sync extension); check
  the manifest's hashes remotely. ✓ 2026-10-27: `sync.sh push-analysis` (new; documented in the
  skill) sent the code, 5.8 GB of shards, `query_sample.json` and the 10^6 oracle, and wrote
  `ANALYSIS_INFO`. The shard hashes are checked by the job itself against the manifest before any
  build (`time_ann.verify_shards`), so the login node did not hash 5.8 GB. The push was made from
  uncommitted code (`git=da45fdd-dirty`), so 👤 the author commits and pushes once more before
  submitting; the job refuses a dirty stamp.

### Phase 5: Readers, keys and figure

- [x] **5.1** Readers, `add_ann_time_keys`, the figure; run against the Phase 2.2 file.
  ✓ 2026-10-27, on the author's "proceed". `analysis/load_results.py`: `IndexTiming`,
  `read_index_timing` (the four files of a run must exist and cover the same efforts),
  `judging_index_timing` (the registered rule; C3b preliminary before the cutoff; for a sidecar with no
  `finished_utc` a lower bound on the end, said in the reason). `analysis/analyze.py`:
  `median_interval_over_clusters` (the registered interval, resampling queries) and `h8c_verdict`.
  `analysis/index_times.py` (new): per-effort summaries, the matched effort, the null-call median.
  `analysis/make_results_tex.py`: `add_ann_time_keys` (section 9's keys). `analysis/plot_paper.py`:
  `results-4-index-time.pdf`, drawn only from the judged run. `analysis/config.py`: the column maps
  (moved from `time_ann.py`, the audit's note), the registered reference times, thresholds and
  cutoff. `analysis/time_ann.py`: the sidecar gains `finished_utc`. Tested on a fresh 10^5 laptop
  pilot with `finished_utc` in three set-ups: C3 alone (C3 judges), C3 and C3b (C3 judges, C3b listed
  as not used), C3b alone before the cutoff (C3b, PRELIMINARY, the shared-node wording); and on an
  older pilot without `finished_utc` (the lower bound, said). With `results/` as it is, the keys are
  left out with a note and the midterm paper has no undefined key. ruff, format and strict mypy clean
  on 22 files. The figure was checked by eye at 220 dpi: legend within the column, plain axis labels.
  **Not yet on JARVIS:** the queued jobs run commit `2cf1258`, whose sidecar has no `finished_utc`;
  the reader's lower bound covers that, or a commit and `push-analysis` before C3 starts adds it.
  ✓ 2026-10-28 05:50, run on the real C3b files (8.1b), into the scratchpad only: the readers, the
  rule (C3b, PRELIMINARY, the end time a lower bound as designed), every `ann.time.*` key and the
  figure. Two fixes from that run, both uncommitted: `analysis/plot_paper.py`, the x label put the
  place on a second line, because the shared-node wording ran past the column at the exact save
  size (the 10^5 test had checked C3b's keys, not its figure); `analysis/time_ann.py`, the first log
  line names the run's kind (C3b's log opened with "c3:"). Neither changes a measured value.

### Phase 6: Basic code validation (AI-only)

- [x] **6.1** `uv run --project analysis ruff check analysis/` and `mypy analysis/`.
  ✓ 2026-10-28 05:51: ruff, `ruff format --check` and strict mypy clean on 22 files, after the
  two 5.1 fixes.
- [x] **6.2** `uv run --project analysis python -m analysis.make_results_tex --check`.
  ✓ 2026-10-28 05:51: 423 keys defined, 0 used but undefined in the midterm paper. The midterm
  `generated/results.tex` was deliberately not regenerated: it would take the PRELIMINARY C3b keys.

### Phase 7: Comprehensive code review (on the author's go-ahead)

- [ ] **7.1** `task_review.md`, measurement questions first: what the clock includes, the pin, the
  warmup kept out of the file, accuracy from the same build.

### Phase 8: 👤 Job C3

> **🚨 Deviation from "Who runs what" (2026-10-27, 22:46).** `CLAUDE.md` makes `sbatch` the author's
> for every measurement job; the only standing exception is Task 005's validate job. The author
> asked Claude to submit job C3 in this session ("you can run it"). It was acceptable because the
> submission changes nothing the job measures: the same script, at commit `d085624`, refuses
> uncommitted or altered files and a mismatched venv, binds itself to the GPU's NUMA node and pins
> its own core, so the numbers do not depend on who typed `sbatch`; and the author's predictions
> were committed first. The authorization covers this one submission of job C3 only, not a
> resubmission, another job or another task.


- [x] **8.1** 👤 The author runs `sbatch jobs/c3_hnsw_time.sbatch` from `~/cs801c`, after the
  Phase 1 commits.
  ✓ 2026-10-27 22:46: submitted by Claude on the author's instruction (deviation above) as job
  **1216040**, from `ANALYSIS_INFO` `git=d085624`, after `push-analysis` and a remote check that all 29
  pushed files and all 29 packages matched. Pending on Resources at submission; g011 was draining,
  so C3 runs on another `gpu-h100sxm` node than C1.
  2026-10-28 05:47: still pending (reason Priority), estimated start 18:39 EDT, end limit 22:39.
  The job checks `ANALYSIS_INFO` when it starts, so it runs whatever was last pushed (now `2cf1258`).
  2026-10-29 02:31: the estimate had slipped to 2026-10-31 13:00, after the cutoff. On the author's
  word ("try another h100 partition") Claude widened the job's partition with `scontrol update` to
  `gpu-h100sxm,gpu-h100` (same CPU model, Xeon Platinum 8462Y+; request, script and binary
  unchanged; `gpu-h200` not used, its processor unknown). New estimate 2026-10-29 12:35 (reason
  Resources). Logged in the predictions file, section 9 (2026-10-29, 02:34), before any C3 number.
  `ANALYSIS_INFO` on JARVIS is `aba9733` (pushed for C4), which C3 will check when it starts.
- [x] **8.1b** Fallback job C3b, `jobs/c3b_hnsw_time_shared.sbatch`, chosen by the author on
  2026-10-27 ("both so we can have preliminary results") when 1216040 had no start estimate with
  every H100 allocated: no GPU, 16 cores of a shared `gpu-h100sxm` node, files of kind `c3b`. Which run
  judges H8 (c) is registered in the predictions file, section 9 (22:50): C3 if it completes by
  2026-10-29 18:00 EDT, otherwise C3b, labelled as shared. Submitted by Claude on the author's
  instruction; the deviation block above extends to this one submission of C3b, under the same
  reasoning, and to nothing else.
  At 22:58 Slurm's estimates were C3 on 2026-10-28 18:09 and C3b on 2026-10-30 20:22, whatever C3b's
  size, time limit or node; the author had it submitted anyway, in case backfill starts it sooner,
  with the rule "cancel it if it's still queued when C3 starts". The script carries that rule: given
  `C3_PRIMARY_JOB=1216040` at submission, it exits without measuring if C3 is running or done when
  C3b starts.
  ✓ 2026-10-27 23:00: submitted as job **1216060** from `ANALYSIS_INFO` `git=2cf1258` (all 30 pushed
  files matched), pending on Priority behind C3.
  ✓ 2026-10-28 00:15: **ran** at once despite the estimate (backfill), 23:00:27 to 00:15:37 EDT on
  g014, `rc=0`, stamp `2026-10-27_230027`. The stand-down check saw C3 PENDING, so C3b measured.
  Log `results/slurm-1216060.out`. Identity `git=2cf1258`, 30 files matched, 29 packages matched,
  FAISS with `AVX512_SPR`. Allocation cores 12-27: 12 on NUMA node 1, 4 on node 0; bound to node 1
  (16-27, memory on node 1), search core 27, governor `performance`, about 3.6 GHz before and after.
  Tenants: three NAMD array tasks of another user (4 GPUs, about 24 busy cores, load about 24 to 25
  through the run). Builds: HNSW 97.2 s, IVF 38.7 s, both through H8's gate. Timed tiers as
  registered (30 / 10 / 3). Files: `results/2026-10-27_230027_c3b{hnsw,acc,cal}_h100.csv` and
  `..._c3bhnsw_h100.json`, pulled 2026-10-28 05:47.
  **PRELIMINARY reading** (registered rule: C3 judges if it completes by the cutoff; none of this is
  quoted while C3 can still run). Null call 2.9 µs. Instrument check: efSearch 40 misses on 411
  queries here and 411 in Task 008's laptop build A. (c1), T_pipe = 11.22 ms: the matched effort is
  efSearch 1,280 (median 5.69 ms); 63 of 1,000 queries miss (6.3%, Wilson 5.0% to 8.0%) against 1%:
  **holds**. (c2), T_scan = 2.016 ms: efSearch 400 (1.90 ms); 137 of 1,000 miss (13.7%, 11.7% to
  16.0%) against 5%: **holds**. Robustness to C3's faster node: efSearch 2,560 took 11.35 ms here,
  1.2% over T_pipe; if C3 brings it under, it becomes (c1)'s matched effort with 32 misses (3.2%),
  still above 1%. IVF at the same budgets: nprobe 32 (9.89 ms, 347 miss) and nprobe 4 (1.42 ms, 665
  miss). Only nprobe 1,000, all lists at 337 ms, has no miss.
- [ ] **8.2** Pull with jarvis-sync; ingest with results-ingest; regenerate `results.tex`.
  C3b's files pulled 2026-10-28 05:47 (above); C3's still to come. The keys and the figure were built
  into the scratchpad only, never into `docs/paper/`.

### Phase 9: Documents, from the recorded numbers only

- [ ] **9.1** `04_results.tex`: the sentences, the figure, the threats sentence. Voice rules of
  Task 006.
- [ ] **9.2** `talking_track.tex`: the answer to "Why not just use HNSW?" gains the time.
- [ ] **9.3** The research note's Table 2 gains a JARVIS column beside the laptop one.
- [ ] **9.4** `CLAUDE.md` (Out of scope; FAISS "never timed") and Task 008 §7.2 ("the index was not
  timed"), once the tree is quiet.

**Cut rule.** If job C3 cannot run before the paper's text freeze, the paper keeps "we did not time
it", and the laptop times stay in the research note only.

**Relation to Task 008.** H8's verdict comes from Task 008's registered laptop run (Phase 3, done
2026-10-27). C3b's accuracy agrees with it exactly at efSearch 40 (411 queries miss in both). The figure of this task pairs C3's times with C3's own accuracy,
from one build on one machine. If the two accuracies differ by more than a few queries, the paper
says which build each number comes from.
