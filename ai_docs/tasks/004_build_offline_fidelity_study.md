# Task 004 – Build the offline fidelity and compression study

**Complexity:** 🟡 STANDARD (sections 1, 2, 4, 6, 8, 9, 11 of `python_task_template.md`; section 3 skipped, the approach was decided in the approved plan)
**Created:** 2026-10-04
**Status:** Phases 1 to 5 complete and the code review done (2026-10-05). H3, H4 and H5 are measured on the 10^5 and 10^6 corpora and all three hold; the verdicts are in [`results/offline/VERDICT.md`](../../results/offline/VERDICT.md). The review found no wrong headline number; its findings and fixes are in [section 12.4](#124-code-review-2026-10-05). Left: the author's review of the verdict (Task 6.3), and one open decision, whether to recompute the windows with the floating-point enlargement of δ. Predictions were committed first (`636869a`, and the 10^6 window prediction in `ba72765`). Approved 2026-10-04. **Gate:** `ai_docs/prep/midterm_predictions.md` must be committed before Phase 2 computes anything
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

- [x] H3: count of violations of \|coarse − exact\| ≤ ε‖q‖₁, and score-error RMS against ε/√3, on at least 100k rows
- [x] H4: W_cert and W_99 for K = 10 and K = 100 at three corpus sizes (10^4, 10^5, 10^6), with W **predicted** from ε and the score-gap density on the smaller sizes and committed before the 10^6 measurement
- [x] Recall@10 against the FP64 oracle for 16-, 8-, 4- and 1-bit codes, before and after rescoring a window of r·K for r ∈ {1, 2, 4, 8}. Recall against bits on this same dataset is already published for a CPU index (Extended RaBitQ), so the unrescored numbers are a replication and are labelled so
- [x] H5: Shannon entropy of the codes, lag-1 autocorrelation along dimensions and along rows, three predictors (per-dimension centre only, previous dimension, previous row), bitshuffle + zstd as the lossless control; SZ3 and SZx at matched ε only if each builds within 30 minutes; otherwise that clause of H5 is reported as **not tested** (the one published ratio on embeddings is a zero-error figure and cannot stand in for a matched-ε measurement)
- [x] Exception rate at every ε, and the single ε the GPU will run, picked by the rule in the predictions file
- [x] A one-paragraph certified-format verdict (int8 keeps the certified role, or FP16 takes it)
- [x] `uv run ruff check analysis/` and `uv run mypy analysis/` pass (strict)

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
EPS=0.0006991303342533862                                                   # the committed value
uv run --project analysis python -m analysis.data_real --rows 100000        # then --rows 1000000
uv run --project analysis python -m analysis.oracle --rows 10000 100000 1000000
uv run --project analysis python -m analysis.study_error  --rows 100000     # the whole eps grid
uv run --project analysis python -m analysis.study_window --rows 100000     # the whole eps grid, K = 10 and 100
uv run --project analysis python -m analysis.study_window --predict --eps $EPS --target-rows 999000
uv run --project analysis python -m analysis.study_error  --rows 1000000 --eps $EPS --label range
uv run --project analysis python -m analysis.study_window --rows 1000000 --eps $EPS --label range   # also 10000, 100000
uv run --project analysis python -m analysis.study_compress --rows 1000000 --eps $EPS --label range
uv run --project analysis python -m analysis.study_sz --rows 1000000 --eps $EPS    # needs the two binaries, section 12.3
```

These are the commands as built (corrected 2026-10-05 in the code review; the block first listed
planned flags, `--eps-grid` and `--k`, that were never implemented). Without `--eps` the error and
window studies run the registered grid; with it they run one ε and write `*_chosen*` files.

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
| `study_compress.py` | H5: entropy, autocorrelation, predictors, lossless control |
| `study_sz.py` | H5, SZ-family clause: SZ3 and SZx at the same ε, run from their command-line tools (added in Phase 4) |
| `benchmark.mplstyle` | the single style file (tokens from Task 006); written under Task 006, Phase 4, not here |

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
- [x] ✓ 2026-10-04 **Task 3.3:** Run at 10^6 and record prediction against observation
  - Data: all 26 parquet files (8.9 GB in `data/hf/`), ten shards of 100,000 rows (5.7 GB in `data/shards/`), 999,000 corpus rows after the 1,000 queries are removed
  - `analysis/study_error.py` gained a single-ε mode (`--eps`, `--label`) that scores exact blocks without caching them; writes `error_rows<N>_chosen*.csv`
  - Ran `analysis.oracle`, `analysis.study_window` and `analysis.study_error` at `--rows 1000000 --eps 0.0006991303342533862 --label range` → `results/offline/oracle_rows1000000_top100.*`, `window_rows1000000_chosen*.csv`, `window_rows1000000_tail.json`, `error_rows1000000_chosen*.csv`
  - Result: median certified window 31 for K = 10 (predicted 31.9) and 331.5 for K = 100 (predicted 365.2); W_99 11 and 105 (predicted 10.4 and 104.1); zero bound violations in 999 million pairs. Prediction against observation and the `two_stage` window widths (12, 38, 101) are in [section 8 of the predictions file](../prep/midterm_predictions.md)

### Phase 4: Compression comparators (H5)
- [x] ✓ 2026-10-04 **Task 4.1:** Implement entropy, autocorrelation, predictor and lossless-control measurements — `analysis/study_compress.py`
  - Histograms are accumulated in row chunks so the 10^6 corpus fits in memory. Two additions beyond the plan, both logged in section 9 of the predictions file before the first run: the bit-shuffled control is also run with the sign folded into the low bit, and the entropy with one code table per dimension is reported with no threshold
  - Ran at 10^5 and 10^6 → `results/offline/compress_rows0100000.csv`, `compress_rows1000000.csv`
- [x] ✓ 2026-10-04 **Task 4.2:** Attempt SZ3 and SZx builds, 30 minutes each; record ratios at matched ε, or record the failure and mark the SZ3/SZx clause of H5 not tested
  - Both built in under two minutes, natively for arm64, under `data/third_party/` (gitignored): SZ3 at commit `e463246` (`build_native/`), SZx at commit `3a0f875` (`build_arm64/`, linked against Homebrew's `libomp`). Build commands: [section 12.3](#123-working-notes-for-whoever-runs-this-next)
  - `analysis/study_sz.py` (new) runs each tool on every shard as raw FP32 at the same absolute ε, decompresses, and records the largest error actually made → `results/offline/compress_sz_rows<N>.csv` and `_summary.csv`

### Phase 5: Verdict and gates (AI-only)
- [x] ✓ 2026-10-05 (13 files, strict; no finding) **Task 5.1:** `uv run ruff check analysis/ --fix` and `uv run mypy analysis/`
- [x] ✓ 2026-10-05 **Task 5.2:** Write `results/offline/VERDICT.md`: the three hypothesis verdicts, the chosen ε, the certified-format decision, each with the CSV it came from
  - H3 holds, H4 holds (primary and secondary), H5 holds with a 0.3% margin on its entropy clause. The 8-bit code keeps the certified role. The file also lists what the verdicts do not cover

### Phase 6: Code review, then your review
- [x] ✓ 2026-10-05 **Task 6.1:** Present "Implementation Complete!" and wait
- [x] ✓ 2026-10-05 **Task 6.2:** Code review against `task_review.md`'s Python gates
  - Mechanical gates pass on all files (ruff, strict mypy, no `Any`, no leftovers, no tracked artifacts). An independent reviewer recomputed H3, H4 and H5 by a different route: every per-query value matches the recorded files, and no verdict is in doubt. Findings and what was done about each: [section 12.4](#124-code-review-2026-10-05)
- [ ] **Task 6.3:** 👤 You review the verdict (about 1.5 hours budgeted). No cluster run is needed for this task

---

## 12. Progress and findings (2026-10-04)

Everything here is from the laptop study on real embeddings, 1,000 held-out queries. The numbers
live in the files named, all under `results/offline/`; this section says what they mean and what to
carry forward. The verdicts themselves are in `results/offline/VERDICT.md`.

### 12.1 What has been measured

| Question | Observed | Source |
|---|---|---|
| H3, does the bound hold (99,000 rows, seven ε) | Zero violations in 99 million pairs at every ε. RMS error 0.997 to 1.000 of ε/√3. Largest error 10 to 12% of the bound | `error_rows0100000_summary.csv` |
| H3 at the chosen ε, 999,000 rows | Zero violations in 999 million pairs. RMS error 1.00005 of ε/√3. Largest error 11.3% of the bound | `error_rows1000000_chosen_summary.csv` |
| Exceptions against clip range (99,000 rows) | Rows with at least one exception: 99.9% at 3σ, 31.8% at 4σ, 1.5% at 5σ, 0.06% at 6σ, 0.001% at 7σ, none at 8σ or range-fitted | `error_rows0100000_summary.csv` |
| Chosen ε | 0.0006991303342533862, range-fitted on the 99,000-row corpus (7.28 pooled σ); clip 7 tied at a median of 31 and the rule sends ties to the larger ε | [predictions file, section 8](../prep/midterm_predictions.md) |
| Certified window, K = 10, at the chosen ε | Median 31, 31, 31 at 9,897, 99,000 and 999,000 rows; largest 76, 136, 94. (The 29 and 73 quoted earlier for 9,897 rows were for a different ε, the one range-fitted on that small corpus) | `window_rows00{10000,100000}_chosen_summary.csv`, `window_rows1000000_chosen_summary.csv` |
| Certified window, K = 100, at the chosen ε | Median 309, 318.5, 331.5; largest 595, 736, 765 | same files |
| Window that 99% of queries need | 11 for K = 10 and 105 for K = 100 at all three sizes; the worst query at 10^6 needed 12 and 107 | same files |
| Prediction against observation at 10^6 | Median W_cert 31.9 predicted, 31 observed (K = 10); 365.2 and 331.5 (K = 100). W_99 10.4 and 11; 104.1 and 105 | [predictions file, section 8](../prep/midterm_predictions.md) |
| Exceptions at 10^6 | 7 elements in 7 rows. Counting those rows as rescored, the median window is 38 and 338.5 | `window_rows1000000_chosen_summary.csv` |
| Certificate | Held for every query at every size and ε | `cert_ok_rate` in the window files |
| Recall@10 with no rescoring, by code width, 10^6 | 16 bits 1.000, 8 bits 0.995, 4 bits 0.909, 1 bit 0.806. After rescoring 8·K: 1.000, 1.000, 1.000, 0.9996 | `window_rows1000000_chosen_summary.csv` |
| Windows by code width, K = 10, 10^6 | 16 bits: certified median 10, largest 11. 4 bits: the bound certifies nothing (window is the whole corpus), yet 99% of queries need 21. 1 bit: no bound exists; 99% need 54, the worst 103 | same file |
| H5, entropy of the codes | 6.170 bits per element with the centre as the only predictor, 6.670 with the previous dimension or the previous row, at both sizes. Gain over 8 bits: 1.2966 against a threshold of 1.3 | `compress_rows0100000.csv`, `compress_rows1000000.csv` |
| H5, lossless control on the codes | bitshuffle + zstd at most 1.196 as stored and 1.282 with the sign folded; plain zstd 1.282 (first 20,000 rows) | same files |
| One code table per dimension (unregistered, no threshold) | 6.123 bits per element; gain 1.3066 and 1.3064 | same files |
| Lossless compression of the FP32 values | zstd 1.08 to 1.20, with or without a byte shuffle | same files |
| Lag-1 autocorrelation of centred values | 0.0009 along dimensions; below 0.0001 in magnitude along rows | same files |
| H5, SZ3 at the same absolute ε | 4.58 to 5.10 times over FP32 at both sizes; the best is with its predictor off (6.28 bits per element). Largest error equals ε | `compress_sz_rows0100000_summary.csv`, `compress_sz_rows1000000_summary.csv` |
| H5, SZx at the same absolute ε | 1.58 to 1.66 times; its largest error is 0.35 ε, so it spends less of the bound than it may | same files |

### 12.2 What we learned

1. **The reduced scan alone is not exact, the pipeline is.** The 8-bit ranking misses about 0.5% of
   the true top 10. Exactness comes from rescoring the window in FP32, and the error bound is what
   says how wide the window must be. The paper and the talk must say this early: a reader who hears
   "reduced precision" assumes reduced accuracy and asks why we do not simply scan more FP32
   vectors. The answer is that the FP32 scan is the baseline arm, and H1 and H4 are the two ways the
   reduced scan can lose to it.
2. **The bound is safe and loose.** No observed error exceeded 12% of ε‖q‖₁, which is why the
   certified window (31) is about three times the window 99% of queries need (11). Both numbers go
   in the paper; the gap between them is a finding, not an embarrassment.
3. **The window does not grow with corpus size at K = 10.** At the chosen ε the median is 31 at
   all three sizes, a hundredfold range. (An earlier version of this section said 29 at 9,897
   rows; that was the grid run's range-fitted ε for that corpus, a smaller ε. Compare windows only
   at one ε.) The registered formula predicted 31.9 at 10^6. For K = 100 the median rose from 309
   to 331.5 and the formula overshot (365), because the tail slope stopped rising between 10^5
   and 10^6.
4. **Clip range decides whether the side list matters.** Below about 6σ a visible share of rows
   needs a correction. At the chosen ε none does on 99,000 rows and seven do on 999,000, so the
   exception path is exercised by real data and the certificate survives it.
5. **Per-dimension bin widths bought nothing consistent** (range-fitted, K = 10: 22 against 29 at
   9,897 rows, 33 against 31 at 99,000, 32 against 31 at 999,000). The single-Δ code stays the one
   the GPU runs.
6. **The encoder works in FP32, so one element can miss ε by a few parts per million** (about 0.4%
   for the 16-bit code). The score bound still holds with a wide margin. Task 005's predicate must
   be the score-level one with its floating-point term, never a bare per-element ε test.
7. **H5's entropy clause holds with almost no margin, and the reason is mechanical.** 6.17 bits is
   the entropy of a Gaussian 17.4 bins wide, which is what a 7.28σ clip range gives. This was
   worked out and logged before the run (predictions file, section 9). A narrower clip range would
   raise the entropy and cost exceptions; a coder with a table per dimension gets 1.306. The paper
   reports the number and the mechanism. "Entropy coding adds about 1.3 times" is the honest
   sentence, not "adds little".
8. **Prediction makes these codes worse.** Differencing against the previous dimension or row
   costs half a bit, because neighbours are uncorrelated (0.001) and the difference of two
   independent values has twice the variance. The same thing shows in SZ3, which compresses best
   with its predictor switched off.
9. **What the full SZ pipeline buys here is 5.1 against 4.** The extra factor of 1.27 comes with a
   variable-length format that cannot be scored in place. SZx, built for speed on smooth fields,
   reaches 1.66. An ideal coder of our own codes would reach 5.19.
10. **Eight bits is where a certificate is both valid and cheap.** At 4 bits the bound certifies
    nothing, although 99% of queries would be served by 21 candidates. At 16 bits the window is K
    itself, for twice the bytes.

### 12.3 Working notes for whoever runs this next

- Every study script refuses to overwrite a results file. To rerun, move the old file aside; never
  delete it.
- The 10^6 corpus needs no further download. `analysis.data_real --rows 1000000` took about 40
  minutes in total without a Hugging Face token and is idempotent.
- The laptop has 24 GB of memory; the 10^6 runs hold one 100-query score block (0.8 GB) and one
  code array (1.5 GB for 8 bits, 3 GB for 16) at a time. All 10^6 runs together took under twenty
  minutes.
- SZ3 and SZx are not vendored. To rebuild them under `data/third_party/` on this Mac:
  ```bash
  git clone --depth 1 https://github.com/szcompressor/SZ3.git   # used e4632466
  git clone --depth 1 https://github.com/szcompressor/SZx.git   # used 3a0f875a
  PKG_CONFIG_PATH=/opt/homebrew/lib/pkgconfig cmake -S SZ3 -B SZ3/build_native \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64 && cmake --build SZ3/build_native --target sz3
  OMP=/opt/homebrew/opt/libomp
  cmake -S SZx -B SZx/build_arm64 -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64 \
      -DOpenMP_C_FLAGS="-Xclang -fopenmp -I$OMP/include" -DOpenMP_CXX_FLAGS="-Xclang -fopenmp -I$OMP/include" \
      -DOpenMP_C_LIB_NAMES=omp -DOpenMP_CXX_LIB_NAMES=omp -DOpenMP_omp_LIBRARY=$OMP/lib/libomp.dylib \
      && cmake --build SZx/build_arm64
  uv run --project analysis python -m analysis.study_sz --rows 100000 --eps 0.0006991303342533862
  ```
  The `cmake` on this machine targets x86_64 unless told otherwise, which is why the architecture
  is given.
- A plain-language explainer of the hypothesis, written for the talk's audience:
  https://claude.ai/artifact/KpB3BZfi6Q62wkDtcMcprB

### 12.4 Code review (2026-10-05)

The reviewer worked from the code, the spec and the predictions file, without this document's
conclusions, and recomputed the headline numbers without importing the study code. Result: H3 at
10^5 and 10^6, H4 at 10^6 for K = 10 and 100 (all 1,000 per-query rows), the exception counts, the
tail slopes, the entropies and the ε rule all match the recorded files. Six defects were confirmed.

| Finding | Effect on recorded results | What was done |
|---|---|---|
| The bit shuffle transposed the whole 30.7 MB sample, putting the bit planes 3.8 MB apart, beyond zstd level 3's reach | `bitshuffle_zstd3_codes` = 1.000 is an artifact. No verdict changes | Block-wise shuffle added (8,192 elements, as the library does); second run in `compress_rows*_r2.csv`, which the paper pipeline now reads. Logged in the predictions file, section 9 |
| W_99 was the 991st of 1,000 order statistics, where the smallest window covering 99% is the 990th | 8-bit rows unaffected. 14 of the other 94 rows are high by one or more (1-bit at 10^6: 55 recorded, 54 correct) | Study code corrected for future runs. The paper pipeline computes W_99 from the per-query files. Logged in the predictions file, section 9 |
| The certificate uses δ = ε‖q‖₁, but the FP32 encoder can exceed ε by a relative 3×10⁻⁵ | None observed: the largest score error is 12% of the bound. An enlarged δ is estimated to add one candidate for about one query in a thousand | Stated in the paper (methods and threats) and in `VERDICT.md`. **Open decision:** recompute the windows with the enlarged δ, which changes a registered quantity and so needs the author's call |
| `oracle.py --overwrite` could replace a results file | None; it was never used | Flag removed |
| `study_sz.py` continued when a binary was missing, did not enforce the bound, and labelled the source commit even for a binary built elsewhere | None; the recorded runs used both tools and stayed within the bound | It now stops on a missing binary or a bound violation, and records the commit only for a binary inside its checkout |
| Golden samples were written only if absent and never re-checked | None; all seven match the current encoder | The grid run on the 10^5 corpus now verifies an existing sample and stops on a mismatch |

Remarks left as they are, on purpose: the label "range" names two different ε values across grid
and chosen files (compare windows only from `*_chosen*` files, section 12.1); the chosen ε and the
predictions are printed, not written to a file; CSV writes are not atomic; shards are not
re-hashed on load (the reviewer re-hashed all ten and they match).

Two observations reach beyond this task and are noted in Task 005, section 19: the benchmark's
certificate should use the enlarged δ, and an FP32 rescore can legitimately differ from the FP64
oracle when two exact scores are closer than FP32 rounding (one query at 10^6 has such a pair at
the tenth position).
