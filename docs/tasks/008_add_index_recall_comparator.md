# Task 008 – Add an index recall comparator to the offline study

**Complexity:** 🟡 STANDARD (sections 1, 2, 4, 6, 8, 9, 10, 11 of `python_task_template.md`; section 3 skipped, the approach was decided with the author on 2026-10-05; section 7 does not apply, the GPU results CSV is not touched)
**Created:** 2026-10-05
**Status:** In progress. Approved 2026-10-05 (option B). Spec change C13 was approved the same day with its gate note, and H8's thresholds were kept as written. **Phases 1 and 2 are complete** (2026-10-05). **Gate opened:** the author committed H8 in `0fff431` (2026-10-05 11:47), before any index was built on corpus data, and the pilot ran after it. **Phase 3 done 2026-10-27:** H8 (a) invalid by its recall floor (build B 0.8974 < 0.90; build A holds), H8 (b) holds. **Phases 4 and 5 done 2026-10-27** on the author's "proceed"; the author chose a disclosed departure from the registered consequence (predictions §9, 2026-10-27). Next: Phase 6, the code review, on the author's go-ahead
**Spec baseline:** `docs/spec/spec_v3_delta.md` (approved 2026-10-05, not yet committed; a delta over v2, commit `636869a`)
**Roadmap phase:** roadmap not yet generated; an addition to the offline study of Task 004
**Decision record:** [dossier section 8](../literature/related_work.md) (the literature verdict), [spec change log, C13](../spec/spec_changelog.md), [predictions file, H8 and its section 9 entry](../spec/midterm_predictions.md)
**Depends on:** Task 004 (corpus, queries, exact ranking, window results), spec v3 §25, H8

---

## 1. Task Overview

### Task Title

Add an index recall comparator to the offline study.

### Goal Statement

After this task the repository can say, from recorded files, what an approximate index returns on
the same one million vectors and the same 1,000 queries for which the certified window returns the
exact top 10: how often its top 10 differs from the exact one, whether any search effort on a
registered grid removes every miss, and how many full-precision vectors it reads to do so. The
numbers reach the paper only as generated keys.

This is context for H4. It is not a contribution, and it is not a claim that exactness is new. The
reasons are in [dossier section 8](../literature/related_work.md): recall below 1 defines
approximate search, exact answers from a quantized scan with a bound are published, and a plain
full-precision scan is exact too.

---

## 2. Existing Codebase Analysis

Everything the measurement needs except an index library already exists.

| Need | Reuse | Where |
|---|---|---|
| Corpus as memory-mapped FP32 shards, queries, the row map | `load_manifest`, `load_queries`, `load_corpus(nominal_rows, manifest)`, `Corpus.shards`, `Corpus.n_rows` | `analysis/data_real.py` |
| Exact ranking, depth 100, FP64 scores, in corpus-row space | `load_top_k(top_k_path(nominal_rows, config.ORACLE_TOP_K))` gives `SavedTopK.indices` and `.scores` | `analysis/oracle.py` |
| FP64 scores of a few rows for one query | `exact_scores(queries, corpus)` | `analysis/oracle.py` |
| Sidecar file with input hashes and the environment | the pattern of the oracle's `.json` sidecar (keys `schema_version`, `inputs`, `parameters`, `environment`, `wall_seconds_context_only`); `write_json_atomic`, `JsonValue` | `analysis/oracle.py`, `analysis/data_real.py` |
| Refusing to overwrite a results file | the five-line guard `_refuse_overwrite`; each study module carries its own copy | `analysis/study_window.py:64` |
| Typed reading of a recorded table | `read_table(path, columns)` and `Table` | `analysis/offline_tables.py` |
| Keys for the paper | one `add_<group>_keys(out, inputs)` per group, called from `build()`; formatters `tex_count`, `tex_fixed`, `tex_percent`, `tex_verdict` | `analysis/make_results_tex.py` |
| The pipeline's own row | `w_cert_counted_median`, `w_cert_max`, `cert_ok_rate`, `recall_r1` at 10^6, already keys under `h4.` and `red.` | `results/offline/window_rows1000000_chosen_summary.csv` |

Not present: any index library. `faiss`, `hnswlib`, `scikit-learn` and `scipy` are absent from
`analysis/pyproject.toml` and `uv.lock`. mypy runs with `strict = true` and
`disallow_any_explicit = true` and has no per-module override yet.

---

## 4. Context & Problem Definition

### Problem Statement

The paper's Introduction says an index "misses some of the true neighbors" with no number and no
citation, and the obvious question from an audience is why one would scan at all when an index
exists. The author asked whether exactness could be claimed as a contribution. It cannot. What can
be done is to measure, on this corpus and these queries, what an index at widely used default
settings returns, and to put that beside the certificate.

### Success Criteria

- [ ] H8 is committed before any index is built on corpus data, and `git log` shows that order.
- [ ] The gate passes before any index number is read: the exhaustive search over the index's own
  vectors has ten hits for every query, and an IVF search of every list counts exactly the corpus size.
- [ ] Recorded per query, for every registered effort and both builds: hits under the tie rule,
  hits by row identity, vectors read.
- [ ] H8 (a) and (b) each get a verdict by the rules of the predictions file, written to a new
  `results/offline/VERDICT_H8.md`. No existing results file is edited.
- [ ] The paper's keys under `ann.` are generated; `make_results_tex --check` lists none of them
  as undefined once the paragraph uses them.
- [ ] `ruff` and strict `mypy` are clean with no `Any` and no `# type: ignore`.
- [ ] No sentence, key, label or file says "pgvector" of the measured index, and no time is reported.

---

## 6. Technical Requirements

### Functional

The registered statement is H8 in the predictions file; it wins over this section if they differ.

- **Index.** FAISS `IndexHNSWFlat`, inner product, M = 16, efConstruction = 64, efSearch on the
  registered grid. Build A adds the corpus in stored order; build B in a permutation drawn with
  seed 810, with the permutation kept as the map from the library's ids back to corpus rows. Both
  builds add the corpus in batches of one shard's size, and the sidecar records the batching.
- **IVF, reported only.** `IndexIVFFlat`, inner product, 1,000 lists, trained on 256,000 rows
  drawn with seed 810, nprobe on the registered grid.
- **Search.** One query per call, with the library's distance counter reset before the call and
  read after it. For IVF the 1,000 centroid comparisons are added and recorded in their own column.
- **Scoring.** Tie rule of H8, from the saved top 100: a returned row is a hit if it is among the
  saved rows whose score is at least s10 − τ. The module asserts s10 − s100 > τ for every query, so
  a row outside the saved 100 is never a hit. A label of −1 (fewer than ten returned) is a miss.
- **Gate.** Before any index row is written: search the index's own stored vectors exhaustively
  (`index.storage` for HNSW, nprobe = nlist for IVF); require ten hits for every query and FP32
  scores within the lossless tolerance of the predictions file, section 7; require the IVF count
  at nprobe = nlist to equal the corpus size. A failed gate stops the run and writes nothing.
- **Shortfall.** For a query that misses: the oracle's tenth score minus the smallest FP64 score
  among the returned rows. Written as `0.0` for a query that does not miss.

### Non-Functional

- Peak memory under 16 GB (Task 004's limit). One index per process; the corpus is added from the
  shard memory maps, and build B gathers its permuted rows one batch at a time.
- Laptop timings are context only. Build seconds and peak memory go into the sidecar under names
  ending in `_context_only` and nowhere else.
- A command that runs longer than a minute is started with `nohup` and watched through its log.

### Constraints

- `uv` only. `faiss-cpu` is pinned to one exact release, because the build path and the counters
  are specific to it.
- New files only under `results/offline/`. Nothing there is edited, renamed or deleted.
- Nothing under `src/`, `include/`, `Makefile` or `jobs/` changes. The results CSV schema of spec
  v2 §17 is not touched.
- Fidelity to the exact ranking only: no relevance claim, no speed claim, no product claim.

### Confirmed in Phase 1, and what is left for the pilot

Each statement came from a reading of the library's sources on 2026-10-05 and was then run here.

| Statement | How it is confirmed | Result |
|---|---|---|
| `faiss-cpu` 1.15.1 has a macOS arm64 wheel and installs beside NumPy 2.5 | `uv add` succeeds and `import faiss` works | ✓ 2026-10-05: faiss 1.15.1 beside NumPy 2.5.3; compile options `OPTIMIZE DD ARM_NEON MAC_METAL` |
| The 1.15.1 HNSW build is deterministic and independent of the thread count | builds at one thread and at all threads, compared by a hash of the graph | ✓ on 20,000 random vectors: one hash at 1 thread, at 18 threads and on a rerun. ✓ on the 10^5 corpus in the pilot: the same hash at 1 and at 18 threads |
| The counters are `faiss.cvar.hnsw_stats` and `faiss.cvar.indexIVF_stats`, each with `ndis` and `reset()` | the counter check of the gate | ✓ both exist. An IVF search of every list counted every row, for every query |
| FAISS ships type stubs that omit those counters | mypy's output decides between the two typing routes of section 9 | ✓ the stubs omit them. mypy 2.4.0 does not apply a per-module skip to stubs shipped inside a package, so the second route is used |
| The library does not thin a training sample of 256 rows per list | the library's clustering settings | ✓ `max_points_per_centroid` is 256; also 10 iterations, seed 1234, spherical. `IvfIndex.train` refuses a sample outside 39 to 256 rows per list |
| A 10^6 build at M = 16, efConstruction = 64 takes minutes, not hours | the pilot's build time on 99,000 rows, scaled | ✓ pilot, 2026-10-05: 99,000 rows built in 6 s at 18 threads (context only). A few minutes are expected at 10^6 |

---

## 8. Script Interfaces & Data Flow

```
data/shards/*.npy ─┐
queries.npy ───────┼─► analysis.study_ann ─► results/offline/ann_rows<N>_<part>.csv   (per query)
oracle top 100 ────┘        │                results/offline/ann_rows<N>_<part>.json  (sidecar)
                            └─ --summarise ─► results/offline/ann_rows<N>_summary.csv
                                              results/offline/VERDICT_H8.md
ann_rows1000000_summary.csv ─► analysis.offline_tables ─► analysis.make_results_tex ─► results.tex
```

Commands, from the repository root:

```bash
uv run --project analysis python -m analysis.study_ann --rows 100000 --part hnsw_a --check-threads   # pilot
uv run --project analysis python -m analysis.study_ann --rows 1000000 --part hnsw_a
uv run --project analysis python -m analysis.study_ann --rows 1000000 --part hnsw_b
uv run --project analysis python -m analysis.study_ann --rows 1000000 --part ivf
uv run --project analysis python -m analysis.study_ann --rows 1000000 --summarise
```

One process per part keeps one index in memory at a time, and each part owns its own files, so no
file is ever appended to. An unknown flag or part fails fast.

**Per-query file**, one row per (part, effort, query), control rows included:

```
nominal_rows,corpus_rows,library,library_version,family,build,m,ef_construction,nlist,metric,
effort_name,effort,is_default,k,query,n_returned,strict_hits,tol_hits,ndis,coarse_ndis,rank10_shortfall
```

`family` is `hnsw`, `ivf` or `flat` (the gate's exhaustive rows). A parameter that does not apply
to a family is written as `0`, never blank. The `flat` rows keep the build and the parameters of
the part they belong to.

**Summary file**, one row per (part, effort): the identity columns above without `query`, then

```
queries,tau,recall_strict,recall_tol,miss_queries_strict,miss_queries_tol,worst_recall_tol,
vectors_read_median,vectors_read_p99,vectors_read_max,shortfall_median_missed,shortfall_max
```

Vectors read are the stored vectors the library scored plus, for IVF, the centroids it compared
(`ndis + coarse_ndis` of the per-query file). The Wilson interval is computed downstream from
`miss_queries_tol` and `queries`; it is not stored. `--summarise` writes `VERDICT_H8.md` at the
10^6 size only. A smaller size is a pilot and gets no verdict.

**Result keys** (prefix `ann.`, unused until now):
`ann.hnsw.default.{recall, missq, missshare, missshare.lo, missshare.hi, worst, ndis, ndisfrac}`,
`ann.hnsw.max.{ef, recall, missq, ndis}`, `ann.hnsw.r999.{ef, ndis}`,
`ann.hnsw.replicate.missshare`, `ann.ivf.p1.{recall, missshare, ndis}`, `ann.ivf.p32.{recall, ndis}`,
`ann.scan8.missq`, `ann.h8a.verdict`, `ann.h8a.verdict.s`, `ann.h8b.verdict`, `ann.h8b.verdict.s`.
The window widths beside them are the existing `h4.` keys.

---

## 9. Code Organization

**New files**

| File | Purpose |
|---|---|
| `analysis/ann_faiss.py` | The only module that imports `faiss`. Typed `HnswIndex`, `IvfIndex` and a frozen `Hit` (ids, FP32 scores, vectors read). No FAISS object crosses its boundary |
| `analysis/study_ann.py` | The measurement: build, gate, sweep, per-query file, sidecar, `--summarise`, verdict |
| `results/offline/ann_rows*`, `VERDICT_H8.md` | Written by the runs |

**Files to modify**

| File | Change |
|---|---|
| `analysis/pyproject.toml`, `analysis/uv.lock` | `faiss-cpu==1.15.1`; a scoped mypy override if the first typing route is used |
| `analysis/config.py` | the registered constants of H8 |
| `analysis/analyze.py` | `wilson_interval`, beside the other interval helpers |
| `analysis/offline_tables.py` | `ANN_COLUMNS`, `ann_summary(nominal_rows)` |
| `analysis/make_results_tex.py` | `Inputs.ann`, `add_ann_keys`, one call in `build()` |
| `docs/spec/midterm_predictions.md` | an "Observed" block for H8 after the run |
| `docs/paper/midterm/sections/01, 04, 05`, `refs.bib`, `talking_track.tex` | Phase 7, from the reviewed numbers |

`analysis/plot_paper.py` is not touched: no figure is added.

**Typing.** First route: a scoped `[[tool.mypy.overrides]]` for `faiss` that skips its shipped
stubs, with every FAISS object bound to a `Protocol` written from the pinned release inside
`ann_faiss.py`. Second route, if mypy does not accept the first: keep the shipped stubs, set search
effort by attribute, and read the two counters through `getattr` on a named constant bound to a
`Protocol`. Neither route uses `Any` or `# type: ignore`. A local stub directory is not used; the
repository's rule allows stub packages or a scoped override only.

**Used: the second route** (2026-10-05). `analysis/pyproject.toml` carries no mypy override. The
index objects keep the types of the shipped stubs; the two counters and the three link arrays
of the graph, which the stubs omit, are read by name through constants at the top of
`analysis/ann_faiss.py`.

---

## 10. Code Preview

Real "before" text from the files as they stand on 2026-10-05.

**`analysis/pyproject.toml`**

```toml
# before
dependencies = [
    "huggingface-hub>=2.1.1",
    "matplotlib>=3.11.2",
# after
dependencies = [
    "faiss-cpu==1.15.1",  # exact pin: the HNSW build path and the counters are release-specific
    "huggingface-hub>=2.1.1",
    "matplotlib>=3.11.2",
```

**`analysis/config.py`**, appended to the block `# --- Pre-registered constants`, after `CLIP_MULTIPLES`:

```python
# H8 (predictions file, section 4; spec v3, section 25). The HNSW values are the
# ones pgvector documents as its defaults; the implementation measured is FAISS's.
ANN_HNSW_M: Final = 16
ANN_HNSW_EF_CONSTRUCTION: Final = 64
ANN_HNSW_EF_SEARCH: Final[tuple[int, ...]] = (10, 20, 40, 80, 160, 320, 640)
ANN_HNSW_DEFAULT_EF_SEARCH: Final = 40
ANN_IVF_NLIST: Final = 1_000
ANN_IVF_NPROBE: Final[tuple[int, ...]] = (1, 2, 4, 8, 16, 32, 64, 128)
ANN_IVF_DEFAULT_NPROBE: Final = 1
ANN_IVF_TRAIN_ROWS: Final = 256_000
ANN_SEED: Final = 810  # build B's insertion order and the IVF training sample
# Tie rule: the lossless tolerance of section 7 at its largest for unit-norm vectors.
ANN_TIE_TOLERANCE: Final = 1e-6 + DIMS * 2.0**-24
ANN_MISS_SHARE_THRESHOLD: Final = 0.10  # H8 (a)
ANN_INSTRUMENT_RECALL_FLOOR: Final = 0.90  # below this the build is re-examined
```

**`analysis/ann_faiss.py`** (new), the surface the study sees:

```python
@dataclass(frozen=True, slots=True)
class Hit:
    ids: npt.NDArray[np.int64]  # (k,), -1 where fewer than k were found
    scores: npt.NDArray[np.float32]  # (k,), the library's FP32 inner products
    ndis: int  # distance evaluations the library counted for this query


class HnswIndex:
    def __init__(self, dims: int, m: int, ef_construction: int) -> None: ...
    def add(self, rows: npt.NDArray[np.float32]) -> None: ...
    def search(self, query: npt.NDArray[np.float32], k: int, ef_search: int) -> Hit: ...
    def exhaustive(self, query: npt.NDArray[np.float32], k: int) -> Hit: ...
    def graph_sha256(self) -> str: ...


class IvfIndex:
    def __init__(self, dims: int, nlist: int) -> None: ...
    def train(self, sample: npt.NDArray[np.float32]) -> None: ...
    def add(self, rows: npt.NDArray[np.float32]) -> None: ...
    def search(self, query: npt.NDArray[np.float32], k: int, nprobe: int) -> Hit: ...
```

**`analysis/offline_tables.py`**, after `SZ_COLUMNS` and after `sz_summary`:

```python
ANN_COLUMNS: Final[Mapping[str, str]] = {
    "corpus_rows": "int64",
    "family": "string",
    "build": "string",
    "effort": "int64",
    "is_default": "int64",
    "queries": "int64",
    "recall_tol": "float64",
    "recall_strict": "float64",
    "miss_queries_tol": "int64",
    "worst_recall_tol": "float64",
    "vectors_read_median": "float64",
}


def ann_summary(nominal_rows: int) -> Table:
    """H8: one row per (index part, search effort)."""
    return read_table(_offline(f"ann_rows{nominal_rows:07d}_summary.csv"), ANN_COLUMNS)
```

**`analysis/make_results_tex.py`**

```python
# before
    add_reduction_keys(out, inputs)
    add_h5_keys(out, inputs)
    notes = gpu_keys.add_gpu_keys(out, gpu)
    return out, notes
# after
    add_reduction_keys(out, inputs)
    add_h5_keys(out, inputs)
    notes = add_ann_keys(out, inputs)  # a note and no key while the summary file is absent
    notes += gpu_keys.add_gpu_keys(out, gpu)
    return out, notes
```

`Inputs` gains `ann: Table | None`. While the summary file does not exist the paper builds as it
does today and any `\result{ann.…}` prints the PENDING marker, the same treatment the GPU keys get.

---

## 11. Implementation Plan

Who runs what: every step is on the laptop and is the offline study, which Claude may run. Nothing
runs on JARVIS. The author commits H8 and approves each gate.

### Phase 0: Gates (👤 author)

- [x] **0.1** Approve spec change C13 and its gate note in `docs/spec/spec_changelog.md`. ✓ 2026-10-05
  (approved as written; pointers updated in `CLAUDE.md`; the commit `spec-v3 C13` is the author's)
- [x] **0.2** Set or keep the two thresholds of H8, then commit `docs/spec/midterm_predictions.md`.
  No index is built on corpus data before this commit. ✓ 2026-10-05 (thresholds kept as written;
  committed by the author in `0fff431`, before the pilot)

### Phase 1: Library, wrapper, constants (no corpus data)

- [x] **1.1** `uv add --project analysis faiss-cpu==1.15.1`; confirm the import. ✓ 2026-10-05
  (`analysis/pyproject.toml`, `analysis/uv.lock`)
- [x] **1.2** `analysis/ann_faiss.py`, exercised on seeded random vectors only. ✓ 2026-10-05
  (`uv run --project analysis python -m analysis.ann_faiss` prints `SELF-CHECK=PASS`: the exhaustive
  search equals NumPy's exact top 10, rows added from a memory-mapped file, counters as above)
- [x] **1.3** Registered constants in `analysis/config.py`; `wilson_interval` in `analysis/analyze.py`. ✓ 2026-10-05
- [x] **1.4** `ruff` and `mypy` clean; record which typing route was needed. ✓ 2026-10-05
  (19 source files, no `Any`, no `# type: ignore`; second route, section 9)

### Phase 2: Study module and pilot on the 10^5 corpus (after 0.2)

- [x] **2.1** `analysis/study_ann.py`: build, gate, sweep, per-query file, sidecar, `--summarise`. ✓ 2026-10-05
  (also `ANN_IVF_DEFAULT_NPROBE` in `analysis/config.py`; `ruff` and `mypy` clean on 20 source files)
- [x] **2.2** Pilot, part `hnsw_a` at `--rows 100000`. Checks: the gate passes; the graph hash at
  one thread equals the hash at all threads; the IVF count at nprobe = nlist equals the corpus
  size; the build time scales to under 30 minutes at 10^6. The pilot's recall changes nothing in H8.
  ✓ 2026-10-05. All three parts were run at 10^5, then `--summarise`:
  `results/offline/ann_rows0100000_{hnsw_a,hnsw_b,ivf}.{csv,json}` and `ann_rows0100000_summary.csv`.
  - Gate: ten hits for every query in every part; the largest FP32 score difference from the
    oracle was 1.3e-7, 0.002 of its tolerance; no query differed by row identity.
  - Build: graph hash `9799497f640c46e1` at 1 thread and at 18 threads; 6 s for 99,000 rows.
  - Counter: the IVF search of every list counted 99,000 rows for every query.
  - No search returned fewer than ten rows. Peak memory 1.3 to 2.7 GB.
  - Seen before the 10^6 run, and recorded here because it was seen: at efSearch 40 on the 10^5
    corpus, 371 (build A) and 381 (build B) of the 1,000 queries missed a neighbour, mean recall
    0.929 and 0.930. H8 is stated at 10^6 and nothing in it was changed.
- [x] **2.3** If a check fails, stop and report. Do not adjust H8. ✓ 2026-10-05 (no check failed)

### Phase 3: The 10^6 run

- [x] **3.1** Parts `hnsw_a`, `hnsw_b`, `ivf`, one process each, under `nohup`. ✓ 2026-10-27, on the
  author's "proceed" of that day (18:49 to 18:56, laptop, FAISS 1.15.1, 18 threads). Every gate
  passed: ten hits for every query, largest FP32 score difference 1.01e-7 (HNSW) and 1.38e-7 (IVF),
  no query differing by row identity. Builds took 87 s (A), 119 s (B) and 28 s (IVF). Build A's
  graph hash `957c2ed81ab9…` equals the window-check build's. Files:
  `results/offline/ann_rows1000000_{hnsw_a,hnsw_b,ivf}.{csv,json}`.
- [x] **3.2** `--summarise`: the summary file and `results/offline/VERDICT_H8.md`, with the verdicts
  of (a) and (b) by the registered rules, both builds, and the limits of what was measured.
  ✓ 2026-10-27. **H8 (a): invalid** by its registered instrument floor. Build A holds (411 of 1,000
  queries miss at efSearch 40, Wilson 38.1% to 44.2%, mean recall 0.9031). Build B misses on 415
  (38.5% to 44.6%), but its mean recall is 0.8974, below the floor of 0.90
  (`config.ANN_INSTRUMENT_RECALL_FLOOR`), and the rule reports (a) as invalid when either build is
  below it. **H8 (b): holds** in both builds (fewest misses 105 and 103, at efSearch 640).
  - *Re-examination the floor requires (metric, parameters, row mapping), 2026-10-27:* both sidecars
    record `IndexHNSWFlat`, inner product, M = 16, efConstruction = 64. Build B adds the corpus in
    `default_rng(810).permutation` order, and its gate searched the index's own stored vectors
    through the same row map with no query differing by row identity and every FP32 score within
    0.0014 of its tolerance. So the metric, the parameters and the row map are as registered. No
    fault was found, and build B's recall is 0.006 below build A's. The verdict stays "invalid":
    the rule does not depend on what the re-examination finds, and no threshold is changed after
    the data.
  - *Registered consequence* (`midterm_predictions.md`, H8): "If the gate fails, or (a) is refuted or
    invalid: the paper carries one sentence in its threats and no result paragraph." How the
    midterm-derived IWBDR-6 paper (Task 010) and Phase 7 below handle this is the author's decision;
    any departure from the registered consequence is logged in section 9 of the predictions file
    before the text is written.

### Phase 4: Numbers into the pipeline

- [x] **4.1** `ANN_COLUMNS` and `ann_summary` in `analysis/offline_tables.py`. ✓ 2026-10-27, also
  `ann_summary_path`, and `recall_r1` added to `WINDOW_QUERY_COLUMNS` for `ann.scan8.missq`.
- [x] **4.2** `Inputs.ann` and `add_ann_keys` in `analysis/make_results_tex.py`; regenerate `results.tex`.
  ✓ 2026-10-27. 30 `ann.` keys: the list of section 8, plus `ann.floor`, `ann.hnsw.replicate.{recall,
  missq, missshare, missshare.lo, missshare.hi}` and `ann.ivf.p1.missq`, which the disclosed
  departure (predictions §9, 2026-10-27) needs to state build B's recall against the floor.
  `ann.hnsw.r999.ndis` is left out because recall 0.999 is not reached on the grid
  (`ann.hnsw.r999.ef` reads "not reached"). `ann.h8a.verdict` reads "Invalid". H8's verdict rules
  moved from `study_ann.py` into `analysis/analyze.py` (`h8a_verdict`, `h8b_verdict`,
  `h8_combined`) so that `study_ann` and `make_results_tex` use one copy; `study_ann`'s functions
  call them and its output is unchanged. The regenerated `docs/paper/midterm/generated/results.tex`
  differs from the tree's copy by the 30 added lines only (checked by a diff against a render to the
  scratchpad first, because another session has that file modified).
- [x] **4.3** "Observed" block for H8 in the predictions file, dated, after the run. ✓ 2026-10-27,
  after H8 in section 4, beside the section 9 entry of the disclosed departure.

### Phase 5: Basic code validation (AI-only)

- [x] **5.1** `uv run --project analysis ruff check analysis/` and `uv run --project analysis mypy analysis/`.
  ✓ 2026-10-27: ruff clean, `ruff format --check` clean, mypy strict clean on 20 files.
- [x] **5.2** `uv run --project analysis python -m analysis.make_results_tex --check`. ✓ 2026-10-27:
  216 keys defined, 142 used, 0 used but undefined (the nine `ann.` keys were the last PENDING).

### Phase 6: Comprehensive code review (on the author's go-ahead)

- [ ] **6.1** Review against `task_review.md`, with the measurement questions first: the row map of
  build B, the tie rule, the counter, the gate, and that no number was read before the gate passed.

### Phase 7: Documents, from the reviewed numbers only

Page budget and voice rules are Task 006's. Each cut that pays for an addition is shown to the
author before it is made.

- [ ] **7.1** `01_introduction.tex`: cite `malkov2020hnsw` on the sentence that an index misses
  some true neighbours. The contributions list does not change.
- [ ] **7.2** `04_results.tex`: one paragraph after H4, about 90 words, every number a `\result{ann.…}`
  key; two or three sentences in the threats (queries are corpus rows; equal parameter values in
  FAISS do not give pgvector's recall; the index was not timed). No table, no figure.
- [ ] **7.3** `05_related_work.tex`: two sentences. `refs.bib`: the one new entry, with the trim
  that keeps the list within its column.
- [ ] **7.4** `talking_track.tex`: about 30 seconds of spoken text in the window part; `plain`
  boxes for "approximate index", "recall" and "why the index and the scan are not competitors"; a
  question "Why not just use HNSW or pgvector?"; a check of the answer to "What is new here?".
- [ ] **7.5** Re-read the Acknowledgment and change it only if it stops being accurate.

### Phase 8: The author's review

- [ ] **8.1** 👤 Read `VERDICT_H8.md` and the paragraph; decide whether it stays.

**Cut rule.** If the paper is still over its page budget on 2026-10-13, Phase 7.2 shrinks to one
sentence in the threats, 7.3 and 7.4 keep only the citation and the question, and the recorded
files wait for the final project. If the gate fails, or H8 (a) is refuted or invalid, the same
applies whatever the page count.

**Not in this task, deferred to the final:** pgvector or any database run; an index timed on a
JARVIS CPU node; queries from outside the corpus; relevance judgements.
