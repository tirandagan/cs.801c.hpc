"""H3: does the error bound hold, and is the error as large as rounding predicts?

For every eps of the pre-registered grid (ai_docs/prep/midterm_predictions.md,
section 6) the corpus is encoded and every (query, candidate) pair is scored
exactly and coarsely. Per query the script records the largest and the
root-mean-square error and the number of pairs outside the bound eps * |q|_1.

Outputs, under results/offline/:
  error_rows<N>.csv          one row per (eps, query)
  error_rows<N>_summary.csv  one row per eps

The grid is reported whole; which eps the GPU runs is chosen by the window
study (section 6 of the predictions file), not here.
"""

import argparse
import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

from . import config, quantize
from .data_real import load_corpus, load_manifest, load_queries
from .oracle import exact_scores

QUERY_BLOCK = 100
# Slack for float64 evaluation of both scores; far below any eps on the grid.
EVALUATION_SLACK = 1e-12

ROW_COLUMNS = (
    "nominal_rows", "corpus_rows", "clip_multiple", "eps", "query",
    "q_l1", "bound", "max_abs_err", "sum_sq_err", "pairs", "violations",
)  # fmt: skip


def run(nominal_rows: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    manifest = load_manifest()
    queries = load_queries(manifest).vectors
    corpus = load_corpus(nominal_rows, manifest)
    stats = quantize.corpus_stats(corpus.shards)
    grid: list[tuple[str, float]] = [
        (f"{c:g}", quantize.eps_for_clip(c, stats)) for c in config.CLIP_MULTIPLES
    ]
    grid.append(("range", quantize.eps_range_fitted(stats)))

    n_pairs = corpus.n_rows
    q_l1 = np.abs(queries.astype(np.float64)).sum(axis=1)
    rows: list[dict[str, float | int | str]] = []
    summary: list[dict[str, float | int | str]] = []
    exact_blocks = [
        np.concatenate(
            [
                exact_scores(queries[s : s + QUERY_BLOCK], shard)
                for shard in corpus.shards
            ],
            axis=1,
        )
        for s in range(0, queries.shape[0], QUERY_BLOCK)
    ]
    for label, eps in grid:
        code = quantize.encode(corpus.shards, stats.centre, eps)
        total_sq = 0.0
        total_violations = 0
        worst_ratio = 0.0
        for block, s in enumerate(range(0, queries.shape[0], QUERY_BLOCK)):
            coarse = quantize.coarse_scores(code, queries[s : s + QUERY_BLOCK])
            err = np.abs(coarse - exact_blocks[block])
            for i in range(err.shape[0]):
                bound = eps * float(q_l1[s + i])
                max_err = float(err[i].max())
                sum_sq = float(np.square(err[i]).sum())
                violations = int((err[i] > bound + EVALUATION_SLACK).sum())
                total_sq += sum_sq
                total_violations += violations
                worst_ratio = max(worst_ratio, max_err / bound)
                rows.append(
                    {
                        "nominal_rows": nominal_rows,
                        "corpus_rows": corpus.n_rows,
                        "clip_multiple": label,
                        "eps": eps,
                        "query": s + i,
                        "q_l1": float(q_l1[s + i]),
                        "bound": bound,
                        "max_abs_err": max_err,
                        "sum_sq_err": sum_sq,
                        "pairs": n_pairs,
                        "violations": violations,
                    }
                )
        rms = math.sqrt(total_sq / (n_pairs * queries.shape[0]))
        predicted = eps / math.sqrt(3.0)
        summary.append(
            {
                "nominal_rows": nominal_rows,
                "corpus_rows": corpus.n_rows,
                "clip_multiple": label,
                "eps": eps,
                "pooled_sigma": stats.pooled_sigma,
                "violations": total_violations,
                "worst_err_over_bound": worst_ratio,
                "rms_err": rms,
                "rms_predicted": predicted,
                "rms_ratio": rms / predicted,
                "exception_elements": code.exception_elements,
                "exception_element_rate": code.exception_elements
                / (n_pairs * config.DIMS),
                "exception_rows": code.exception_rows,
                "exception_row_rate": code.exception_rows / n_pairs,
            }
        )
        quantize.write_golden(
            config.OFFLINE_RESULTS_DIR / f"golden_codes_clip{label}.npz",
            corpus.shards,
            code,
        )
    return pd.DataFrame(rows, columns=list(ROW_COLUMNS)), pd.DataFrame(summary)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, required=True, help="nominal corpus rows")
    args = parser.parse_args(argv)
    rows: int = args.rows
    per_query, summary = run(rows)
    config.OFFLINE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stem = config.OFFLINE_RESULTS_DIR / f"error_rows{rows:07d}"
    per_query.to_csv(f"{stem}.csv", index=False)
    summary.to_csv(f"{stem}_summary.csv", index=False)
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
