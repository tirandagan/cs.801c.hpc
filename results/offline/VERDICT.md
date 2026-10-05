# Offline study: verdicts

Written 2026-10-05 for Task 004, Task 5.2. This file states what the offline study decided and
where each number comes from. It adds no measurement of its own; every value below is in a CSV or
JSON file in this directory.

**Scope.** A laptop, no GPU. The DBpedia entity corpus embedded with `text-embedding-3-large` at
1,536 dimensions. 1,000 rows held out as queries and removed from every corpus, which leaves
9,897, 99,000 and 999,000 rows at the nominal sizes 10^4, 10^5 and 10^6. Ground truth is the exact
ranking in 64-bit arithmetic. Thresholds are those of `ai_docs/prep/midterm_predictions.md`.

## Verdicts

| | Registered test | Observed | Verdict | Source |
|---|---|---|---|---|
| H3 | No pair violates \|coarse − exact\| ≤ ε‖q‖₁; the error's RMS is within 10% of ε/√3 | 0 violations in 9.9×10^7 pairs at each of the seven ε on the grid (10^5), and 0 in 9.99×10^8 pairs at the chosen ε (10^6). RMS between 0.997 and 1.000 of ε/√3. Largest error 12.1% of the bound | **Holds** | `error_rows0100000_summary.csv`, `error_rows1000000_chosen_summary.csv` |
| H4 | At N = 10^6, K = 10: median certified window ≤ 1,000 and W_99 ≤ 80 | Median 31, or 38 with the 7 exception rows counted as rescored. W_99 = 11. No query needed more than 12 | **Holds** | `window_rows1000000_chosen_summary.csv` |
| H4, secondary | The widths predicted from the two smaller corpora are within a factor of 2 of those observed | Median W_cert 31.9 predicted, 31 observed (K = 10); 365.2 and 331.5 (K = 100). W_99 10.4 and 11; 104.1 and 105 | **Holds** | `window_rows0010000_tail.json`, `window_rows0100000_tail.json`, `window_rows1000000_chosen_summary.csv` |
| H5, entropy | 8/H < 1.3 for the best of three predictors, and bit-shuffle + zstd on the codes < 1.3 | 8/H = 1.2966 at 10^5 and at 10^6. Bit-shuffle + zstd at most 1.239 in 8,192-element blocks (what the bitshuffle library does) and at most 1.282 over every variant run | **Holds, by 0.3%** | `compress_rows0100000_r2.csv`, `compress_rows1000000_r2.csv` |
| H5, SZ family | SZ3 and SZx at the same absolute ε compress the FP32 matrix by less than 6 times | SZ3 4.58 to 5.10 times. SZx 1.58 to 1.66 times | **Holds** | `compress_sz_rows0100000_summary.csv`, `compress_sz_rows1000000_summary.csv` |

## The ε the GPU runs

ε = 0.0006991303342533862. The rule of the predictions file, section 6, selected it on the 10^5
corpus: the smallest median certified window with exception rows counted. Clip multiple 7 and the
range-fitted value tied at a median of 31, and the rule sends ties to the larger ε. It is the
range-fitted value for that corpus, a code range of 7.28 pooled standard deviations. The same
value is used at every corpus size. Source: `window_rows0100000_grid_summary.csv`.

## Which format carries the word "certified"

The 8-bit code. The switch rule gives it that role if H4's first clause holds at N = 10^6, and it
does. The condition attached to the word also holds: rescoring the certified window returned the
exact top K for every one of the 1,000 queries at all three corpus sizes, for K = 10 and K = 100
(`cert_ok_rate` = 1.0 in the three `window_rows*_chosen_summary.csv` files). A 16-bit code is not
needed for the certified role. It is reported as a point on the bit ladder, where its certified
window is the top 10 itself for twice the bytes.

## Window widths handed to the benchmark

For `two_stage` at K = 10, from `window_rows1000000_chosen.csv`: 12 (the widest window any query
needed), 38 (median certified window, exception rows counted) and 101 (widest certified window,
exception rows counted; the default).

## What these verdicts do not cover

- **One corpus, one embedding model.** The queries are held-out corpus rows, so they are
  in-distribution. Real questions may have a different ‖q‖₁ and a different density of near-ties,
  and both move the window.
- **The windows are statistics over 1,000 queries.** The bound is a theorem in exact arithmetic.
  The widest window seen is not a worst case over all queries.
- **The encoder works in FP32.** Rounding can enlarge an element's error by a relative factor of
  at most 127.5·2⁻²², about 3×10⁻⁵, so strictly the bound holds with δ enlarged by that factor.
  The windows here were computed with δ itself. The enlargement is expected to add at most one
  candidate on rare queries; the widths have not been recomputed with it.
- **Exact means agreement with full-precision scoring.** Two candidates whose exact scores differ
  by less than the rounding error of an FP32 dot product can change places in any FP32 scan.
- **H5's entropy clause has almost no margin.** 6.17 bits per element is the entropy of a Gaussian
  17.4 bins wide, which is what the chosen code range gives; this was computed and logged before
  the run. A narrower range would widen the margin at the price of exceptions. With one code table
  per dimension, which is not a registered test, the gain is 1.306. Say "about 1.3 times", not
  "little".
- **SZx was not at a comparable error.** At the requested ε its largest error was 0.35 ε, so its
  ratio is for a tighter result than the bound allows.
- **The code range does not cover the 10^6 corpus.** ε was fitted on 99,000 rows. Seven elements
  in seven rows fall outside the range at 999,000 rows and take the exception path. The
  certificate held with them.
- **Compression speed was not measured.**
- **The C++ encoder.** That it reproduces these codes on a GPU build is Task 005's gate, not part
  of this study.

## Order of commits

The thresholds were committed in `636869a`, before any file in this directory other than the
exact reference rankings. The window prediction for 10^6 was committed in `ba72765`, before the
10^6 run, whose results are in `3fa8c1c`. The notes on how H5 would be run were written before
the first H5 run but committed together with its results in `3fa8c1c`; the predictions file,
section 9, says so.

## Corrections after the code review (2026-10-05)

An independent review recomputed the headline numbers by a different route and found every
per-query value identical to the recorded files at all three corpus sizes. It also found two
recorded values that came from an implementation choice. Neither changes a verdict.

- **W_99 was one order statistic too high.** The summary files hold the 991st smallest of 1,000
  per-query widths; the smallest window that covers 99% is the 990th. For the 8-bit code the two
  are equal (11 and 105 at every size). Other rows differ: the 1-bit code at 10^6 needs 54, where
  the summary file says 55. The paper computes the value from the per-query files.
- **The first bit-shuffle run transposed the whole sample at once.** Its level-3 ratio of 1.000 on
  the codes as stored is an artifact of zstd's window and is not a property of the data. The
  `_r2` files add the block-wise shuffle and supersede the first files, which stay in place.
