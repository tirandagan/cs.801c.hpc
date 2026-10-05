# Task 004 – Build the offline fidelity and compression study

**Complexity:** 🟡 STANDARD (sections 1, 2, 4, 6, 8, 9, 11 of `python_task_template.md`; section 3 skipped, the approach was decided in the approved plan)
**Created:** 2026-10-04
**Status:** Phases 1 and 2 complete 2026-10-04 (predictions committed first, `636869a`); Phase 3 waits for "proceed". Approved 2026-10-04. **Gate:** `ai_docs/prep/midterm_predictions.md` must be committed before Phase 2 computes anything
**Spec baseline:** `ai_docs/docs/tiran_project/cuda_vector_similarity_benchmark_spec_final.md` (commit `c38324a`); this task implements spec v2 from Task 003
**Roadmap phase:** roadmap not yet generated; runs first, before any GPU work
**Decision record:** `ai_docs/research/2026-10-04_midterm_debate/50_approved_plan.md`, `40_verdict.md` (M4, M6)
**Depends on:** Task 003 (quantizer definition, predictions file)

---

## 1. Task Overview

### Task Title

**Title:** Build the offline study that measures error-bounded quantization on real 1,536-d embeddings

### Goal Statement

**Goal:** After this task, three of the paper's seven hypotheses have verdicts without a single GPU
job. On the real DBpedia embeddings the study measures how far the coarse score can be from the
exact one (H3), how many candidates must be rescored to guarantee the exact top-K (H4), and how
much an SZ-style predictor and entropy coder add beyond fixed-rate 8-bit codes (H5). It also
decides which format carries the "certified" claim in the paper, and it is the minimum viable
result if the cluster queue fails us.

---

## 2. Existing Codebase Analysis

`analysis/` does not exist. There is no `pyproject.toml`, no style file, no results directory. The
system `python3` (3.14) has no numpy, pyarrow or zstandard; `uv` 0.6.6 is installed. This task
therefore creates the `uv` project that Task 005's readers and Task 006's figures also use, and
must leave room for them (`config.py`, `benchmark.mplstyle`).

The laptop has 24 GB RAM and 227 GB free disk. The dataset is 1,000,000 rows of float64 × 1,536,
a 9.55 GB download and 12.87 GB decoded, so shards are cast to FP32 on read (6.1 GB) and the FP64
oracle is computed in chunks.

One pilot exists (`32_round4_lit.md`: 4,000 rows, 150 queries): int8 score-error RMS matched ε/√3
to three digits, zero bound violations, median W_cert of 31 at K = 10. It does not transfer to
N = 10^6 and is not a result.

---

## 4. Context & Problem Definition

### Problem Statement

A reduced-precision scan is only useful if exact rescoring of a small window recovers the exact
top-K. The window width depends on the error bound and on how tightly real embeddings' scores
cluster near the top, which nobody has published for 1,536-d text embeddings. Synthetic vectors
cannot answer this: their score gaps and per-dimension statistics are not the real ones.

### Success Criteria

- [ ] H3: count of violations of \|coarse − exact\| ≤ ε‖q‖₁, and score-error RMS against ε/√3, on at least 100k rows
- [ ] H4: W_cert and W_99 for K = 10 and K = 100 at three corpus sizes (10^4, 10^5, 10^6), with W **predicted** from ε and the score-gap density on the smaller sizes and committed before the 10^6 measurement
- [ ] Recall@10 against the FP64 oracle for 16-, 8-, 4- and 1-bit codes, before and after rescoring a window of r·K for r ∈ {1, 2, 4, 8}. Recall against bits on this same dataset is already published for a CPU index (Extended RaBitQ), so the unrescored numbers are a replication and are labelled so
- [ ] H5: Shannon entropy of the codes, lag-1 autocorrelation along dimensions and along rows, three predictors (per-dimension centre only, previous dimension, previous row), bitshuffle + zstd as the lossless control; SZ3 and SZx at matched ε only if each builds within 30 minutes; otherwise that clause of H5 is reported as **not tested** (the one published ratio on embeddings is a zero-error figure and cannot stand in for a matched-ε measurement)
- [ ] Exception rate at every ε, and the single ε the GPU will run, picked by the rule in the predictions file
- [ ] A one-paragraph certified-format verdict (int8 keeps the certified role, or FP16 takes it)
- [ ] `uv run ruff check analysis/` and `uv run mypy analysis/` pass (strict)

---

## 6. Technical Requirements

### Functional

- Download once to `data/` (gitignored), cast to FP32, store as memory-mapped shards; record the dataset revision hash
- Queries are held-out corpus rows, disclosed as such: a seeded sample of 1,000 rows drawn from the first 100,000 rows of the dataset and removed from every corpus. The corpus of nominal size N is the first N rows with those query rows removed (so "10^6" is 999,000 rows); actual counts are recorded. Candidates are the true nearest neighbours from the FP64 oracle, never random rows
- The quantizer is the reference implementation of Task 003's definition; Task 005's C++ encoder must reproduce its codes on a golden sample that this task writes
- Every study writes a tidy CSV under `results/offline/` with one row per (query, configuration); figures and tables are derived from those files only
- Fixed seeds; the query sample is written to disk so reruns score the same queries

### Non-Functional

- Peak memory under 16 GB; the 100k slice completes in minutes so it can be iterated, the 1M run may take an hour
- No `Any`, no `# type: ignore`; missing columns raise `KeyError` listing expected and found
- Timings from this study (for example compression throughput on a laptop) are context, never benchmark results, and are labelled so

### Constraints

- No relevance, nDCG or question-answering claim is made from this data; the study measures fidelity to the exact ranking only
- Nothing here runs on JARVIS

---

## 8. Script Interfaces & Data Flow

```
data/ (parquet) → data_real.py → FP32 shards + query sample
                                   │
              oracle.py (FP64 exact top-K, chunked) ──────────────┐
                                   │                              │
              quantize.py (encode, exceptions, coarse score)      │
                                   │                              │
   study_error.py (H3)   study_window.py (H4, recall)   study_compress.py (H5)
                                   │
                         results/offline/*.csv → figures, tables, verdict
```

Commands, from the repository root (`analysis/` is a package, so scripts run as modules):

```bash
uv sync --project analysis
uv run --project analysis python -m analysis.data_real --rows 100000        # then --rows 1000000
uv run --project analysis python -m analysis.study_error  --rows 100000 --eps-grid default
uv run --project analysis python -m analysis.study_window --rows 100000 --k 10 100
uv run --project analysis python -m analysis.study_compress --rows 100000
```

---

## 9. Code Organization

New files under `analysis/`:

| File | Purpose |
|---|---|
| `pyproject.toml` | uv project: numpy, pandas, pyarrow, zstandard, matplotlib, huggingface-hub (download only); ruff and mypy (strict) as dev tools |
| `config.py` | paths, `DIMS`, `TOP_K`, seeds, ε grid, figure constants, expected CSV columns |
| `data_real.py` | download, FP32 cast, shard, query sample, dataset revision record |
| `oracle.py` | chunked FP64 exact scores and top-K |
| `quantize.py` | Task 003's quantizer: centres, codes, exception list, coarse score; bit-width variants; golden sample writer |
| `study_error.py` | H3 |
| `study_window.py` | H4, recall tables, the window prediction and its test |
| `study_compress.py` | H5: entropy, autocorrelation, predictors, lossless control, optional SZ3/SZx |
| `benchmark.mplstyle` | the single style file (tokens from Task 006) |

Also: `data/` and `results/offline/` directories, and `.gitignore` entries for `data/`.

---

## 10. Code Preview (requested at the A/B/C step, 2026-10-04)

Planned code, shown before implementation. Nothing exists to diff against.

**Reference quantizer** (`analysis/quantize.py`). Task 005's C++ encoder must match these codes exactly:
```python
@dataclass(frozen=True)
class Sz8Code:
    codes: npt.NDArray[np.int8]        # N x DIMS
    centre: npt.NDArray[np.float32]    # per-dimension mean
    eps: float
    delta: float                       # 2 * eps
    side_rows: npt.NDArray[np.uint32]  # saturated elements
    side_dims: npt.NDArray[np.uint16]
    side_residual: npt.NDArray[np.float32]


def encode_sz8(x: npt.NDArray[np.float32], eps: float) -> Sz8Code:
    centre = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    delta = np.float32(2.0 * eps)
    k = np.rint((x - centre) / delta)
    ks = np.clip(k, -127, 127)
    rows, dims = np.nonzero(k != ks)
    residual = x[rows, dims] - (centre[dims] + ks[rows, dims].astype(np.float32) * delta)
    return Sz8Code(ks.astype(np.int8), centre, eps, float(delta),
                   rows.astype(np.uint32), dims.astype(np.uint16), residual.astype(np.float32))


def coarse_scores(code: Sz8Code, q: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    scores = np.float32(q @ code.centre) + code.codes.astype(np.float32) @ (np.float32(code.delta) * q)
    np.add.at(scores, code.side_rows, q[code.side_dims] * code.side_residual)   # exception path
    return scores
```

**The two window widths** (`analysis/study_window.py`). `W_cert` is what the bound guarantees;
`W_99` is what the data needed:
```python
def certified_window(coarse: npt.NDArray[np.float32], k: int, bound: float) -> int:
    """Candidates that cannot be excluded from the exact top-k when |coarse - exact| <= bound."""
    kth = np.partition(coarse, -k)[-k]
    return int(np.count_nonzero(coarse >= kth - 2.0 * bound))


def needed_window(coarse: npt.NDArray[np.float32], exact_topk: npt.NDArray[np.int64]) -> int:
    """Smallest w such that the top-w by coarse score contains every exact top-k candidate."""
    rank = np.empty(coarse.size, dtype=np.int64)
    rank[np.argsort(-coarse, kind="stable")] = np.arange(coarse.size)
    return int(rank[exact_topk].max()) + 1
```
`bound` is `eps * np.abs(q).sum()`; `W_99` is the 99th percentile of `needed_window` over queries.

**Entropy and autocorrelation** (`analysis/study_compress.py`), the mechanism behind H5:
```python
def shannon_bits(codes: npt.NDArray[np.int8]) -> float:
    counts = np.bincount(codes.astype(np.int16).ravel() + 128, minlength=256).astype(np.float64)
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum())          # bits per element; 8 / this = entropy-coding gain


def lag1_autocorr(x: npt.NDArray[np.float32], axis: int) -> float:
    a, b = np.take(x, range(0, x.shape[axis] - 1), axis), np.take(x, range(1, x.shape[axis]), axis)
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])   # near 0: a previous-value predictor cannot help
```

---

## 11. Implementation Plan

### Phase 1: Project and data
- [x] ✓ 2026-10-04 (Python 3.12 under uv; ruff and strict mypy pass) **Task 1.1:** Create the uv project and tooling config — `analysis/pyproject.toml`, `analysis/config.py`
- [x] ✓ 2026-10-04 (dataset revision `4a97312`; 3 of 26 parquet files, 1.6 GB on disk; 100,000 rows, norms 1 ± 1.3e-7, no NaN, no duplicates; 1,000 queries, seed 810; corpora of 9,897 and 99,000 rows; `data/shards/manifest.json`) **Task 1.2:** Implement the loader and 100k slice — `analysis/data_real.py`; confirm row count, dtype and unit norms; record the revision
- [x] ✓ 2026-10-04 (exact top-100 for 1,000 queries at both sizes in `results/offline/`; independently re-checked on 11 queries: same sets, largest score difference 1.7e-15) **Task 1.3:** Implement the FP64 oracle — `analysis/oracle.py`

### Phase 2: Quantizer and H3
- [x] ✓ 2026-10-04 (`analysis/quantize.py`; golden samples per grid point in `results/offline/golden_codes_clip*.npz`; element error independently checked ≤ ε) **Task 2.1:** Implement the reference quantizer and golden sample — `analysis/quantize.py`
- [x] ✓ 2026-10-04 (`analysis/study_error.py`; run on the 99,000-row corpus, 1,000 queries, all seven ε) **Task 2.2:** Implement the error study — `analysis/study_error.py` → `results/offline/error_*.csv`

### Phase 3: Window and recall (H4)
- [x] ✓ 2026-10-04 (`analysis/study_window.py`; full grid, primary code and per-dimension variant, K = 10 and 100; `results/offline/window_rows00{10000,100000}_grid*.csv`; every certificate held) **Task 3.1:** Implement W_cert, W_99 and recall tables on 10^4 and 10^5 — `analysis/study_window.py`
- [x] ✓ 2026-10-04 (section 8 of the predictions file; **must be committed before Task 3.3 runs**) **Task 3.2:** Write the window prediction for 10^6 into `ai_docs/prep/midterm_predictions.md` **before** Task 3.3
- [ ] **Task 3.3:** Run at 10^6 and record prediction against observation

### Phase 4: Compression comparators (H5)
- [ ] **Task 4.1:** Implement entropy, autocorrelation, predictor and lossless-control measurements — `analysis/study_compress.py`
- [ ] **Task 4.2:** Attempt SZ3 and SZx builds, 30 minutes each; record ratios at matched ε, or record the failure and mark the SZ3/SZx clause of H5 not tested

### Phase 5: Verdict and gates (AI-only)
- [ ] **Task 5.1:** `uv run ruff check analysis/ --fix` and `uv run mypy analysis/`
- [ ] **Task 5.2:** Write `results/offline/VERDICT.md`: the three hypothesis verdicts, the chosen ε, the certified-format decision, each with the CSV it came from

### Phase 6: Code review, then your review
- [ ] **Task 6.1:** Present "Implementation Complete!" and wait
- [ ] **Task 6.2:** Code review against `task_review.md`'s Python gates
- [ ] **Task 6.3:** 👤 You review the verdict (about 1.5 hours budgeted). No cluster run is needed for this task
