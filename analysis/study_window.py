"""H4: how wide a window must be rescored to return the exact top-K?

For a code with score bound delta, a candidate whose coarse score is more than
2 * delta below the K-th best coarse score cannot be in the exact top K. The
candidates at or above that threshold are the certified window, W_cert. The
window a query actually needed is the smallest coarse-ranked prefix holding all
of its exact top K; W_99 is the width that sufficed for 99% of queries.

Modes
  grid    (default)   every eps of the pre-registered grid, for the primary
                      code and the per-dimension-scale variant; picks the eps
                      by the rule of the predictions file, section 6.
  chosen  (--eps)     one eps, the same clip for the per-dimension variant,
                      and the bit ladder (16, 4 and 1 bits).
  predict (--predict) the widths predicted for a larger corpus from the tail
                      slopes of two smaller ones (predictions file, section 5).

Outputs under results/offline/ (never overwritten):
  window_rows<N>_<mode>.csv           one row per (code, K, query)
  window_rows<N>_<mode>_summary.csv   one row per (code, K)
  window_rows<N>_tail.json            tail slopes of the exact scores
"""

import argparse
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from . import config, quantize
from .data_real import Corpus, load_corpus, load_manifest, load_queries
from .oracle import exact_scores, load_top_k, top_k_path

KS = (10, 100)
RESCORE_FACTORS = (1, 2, 4, 8)
TAIL_FACTOR = 20  # slope fitted over ranks K .. 20 K (predictions file, section 5)
QUERY_BLOCK = 100
LADDER_BITS = (16, 4)
# 99th-percentile multiple and RMS of a difference of two rounding errors
# (predictions file, section 5, step 4).
Z_99 = 2.33


@dataclass(frozen=True, slots=True)
class ExactTop:
    top: npt.NDArray[np.int64]  # (Q, max K) corpus rows, best first
    tail: npt.NDArray[np.float64]  # (Q, 20 * max K) exact scores, best first


@dataclass(frozen=True, slots=True)
class Spec:
    family: str  # "global", "per_dim", "ladder"
    bits: int
    label: str
    eps: float  # eps of this code; inf for the 1-bit code
    code_limit: int


def _refuse_overwrite(path: Path) -> None:
    if path.exists():
        raise FileExistsError(
            f"{path} exists; results are not overwritten. Move it aside to rerun."
        )


def exact_pass(queries: npt.NDArray[np.float32], corpus: Corpus) -> ExactTop:
    depth = TAIL_FACTOR * max(KS)
    if corpus.n_rows < depth:
        raise ValueError(f"corpus of {corpus.n_rows} rows is smaller than {depth}")
    tops: list[npt.NDArray[np.int64]] = []
    tails: list[npt.NDArray[np.float64]] = []
    for s in range(0, queries.shape[0], QUERY_BLOCK):
        block = queries[s : s + QUERY_BLOCK]
        exact = np.concatenate(
            [exact_scores(block, shard) for shard in corpus.shards], axis=1
        )
        n = exact.shape[1]
        part = np.argpartition(exact, n - depth, axis=1)[:, n - depth :]
        part_scores = np.take_along_axis(exact, part, axis=1)
        order = np.argsort(-part_scores, axis=1, kind="stable")
        tops.append(np.take_along_axis(part, order, axis=1)[:, : max(KS)])
        tails.append(np.take_along_axis(part_scores, order, axis=1))
    return ExactTop(np.concatenate(tops), np.concatenate(tails))


def check_against_oracle(exact: ExactTop, nominal_rows: int) -> str:
    """Compare with the top 100 saved by analysis.oracle, when that file exists."""
    path = top_k_path(nominal_rows, config.ORACLE_TOP_K)
    if not path.exists():
        return "no saved oracle file for this size; not cross-checked"
    saved = load_top_k(path)
    k = min(config.ORACLE_TOP_K, exact.top.shape[1])
    same = all(
        set(exact.top[i, :k].tolist()) == set(saved.indices[i, :k].tolist())
        for i in range(exact.top.shape[0])
    )
    if not same:
        raise ValueError(f"exact top {k} differs from the saved oracle in {path}")
    return f"exact top {k} matches {path.name} for every query"


def tail_slopes(tail: npt.NDArray[np.float64], k: int) -> npt.NDArray[np.float64]:
    """lambda_q: slope magnitude of ln(rank) against score over ranks k .. 20 k."""
    x = tail[:, k - 1 : TAIL_FACTOR * k]
    y = np.log(np.arange(k, TAIL_FACTOR * k + 1, dtype=np.float64))
    xc = x - x.mean(axis=1, keepdims=True)
    yc = y - y.mean()
    slopes: npt.NDArray[np.float64] = -(xc * yc).sum(axis=1) / np.square(xc).sum(axis=1)
    return slopes


def encode_spec(
    spec: Spec, corpus: Corpus, stats: quantize.CorpusStats
) -> quantize.Sz8Code:
    if spec.bits == 1:
        return quantize.sign_code(corpus.shards, stats.centre)
    scale = (
        (stats.sigma / np.float32(stats.pooled_sigma)).astype(np.float32)
        if spec.family == "per_dim"
        else None
    )
    return quantize.encode(
        corpus.shards, stats.centre, spec.eps, spec.code_limit, scale
    )


def measure(
    spec: Spec,
    code: quantize.Sz8Code,
    queries: npt.NDArray[np.float32],
    exact: ExactTop,
    corpus: Corpus,
) -> pd.DataFrame:
    n = corpus.n_rows
    has_exception = np.zeros(n, dtype=np.bool_)
    has_exception[code.side_rows] = True
    bound = quantize.score_bound(code, queries)
    positions = sorted({n - r * k for k in KS for r in RESCORE_FACTORS})
    frames: list[pd.DataFrame] = []
    for s in range(0, queries.shape[0], QUERY_BLOCK):
        coarse = quantize.coarse_scores(code, queries[s : s + QUERY_BLOCK])
        part = np.partition(coarse, positions, axis=1)
        delta = bound[s : s + coarse.shape[0]]
        for k in KS:
            members = np.take_along_axis(
                coarse, exact.top[s : s + coarse.shape[0], :k], 1
            )
            kth = part[:, n - k]
            floor = kth - 2.0 * delta
            in_window = coarse >= floor[:, None]
            w_cert = in_window.sum(axis=1)
            outside_exceptions = (has_exception[None, :] & ~in_window).sum(axis=1)
            columns: dict[str, npt.NDArray[np.float64] | npt.NDArray[np.int64]] = {
                "query": np.arange(s, s + coarse.shape[0], dtype=np.int64),
                "bound": delta,
                "w_cert": w_cert.astype(np.int64),
                "w_cert_counted": (w_cert + outside_exceptions).astype(np.int64),
                "w_needed": (coarse >= members.min(axis=1)[:, None])
                .sum(axis=1)
                .astype(np.int64),
                "cert_ok": (members >= floor[:, None]).all(axis=1).astype(np.int64),
            }
            for r in RESCORE_FACTORS:
                columns[f"recall_r{r}"] = (members >= part[:, n - r * k][:, None]).mean(
                    axis=1
                )
            frame = pd.DataFrame(columns)
            frame.insert(0, "k", k)
            frames.append(frame)
    out = pd.concat(frames, ignore_index=True)
    out.insert(0, "eps", spec.eps)
    out.insert(0, "label", spec.label)
    out.insert(0, "bits", spec.bits)
    out.insert(0, "family", spec.family)
    out.insert(0, "corpus_rows", n)
    out.insert(0, "nominal_rows", corpus.nominal_rows)
    out["exception_rows"] = code.exception_rows
    return out


def summarise(per_query: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    keys = ["family", "bits", "label", "eps", "k"]
    for _, group in per_query.groupby(keys, sort=False):
        bits = int(group["bits"].iloc[0])
        n = int(group["corpus_rows"].iloc[0])
        row: dict[str, float | int | str] = {
            "nominal_rows": int(group["nominal_rows"].iloc[0]),
            "corpus_rows": n,
            "family": str(group["family"].iloc[0]),
            "bits": bits,
            "bytes_per_vector": config.DIMS * bits // 8,
            "label": str(group["label"].iloc[0]),
            "eps": float(group["eps"].iloc[0]),
            "k": int(group["k"].iloc[0]),
            "bound_median": float(group["bound"].median()),
            "w_cert_median": float(group["w_cert"].median()),
            "w_cert_p99": float(
                np.percentile(group["w_cert"], 99, method="inverted_cdf")
            ),
            "w_cert_max": int(group["w_cert"].max()),
            "w_cert_counted_median": float(group["w_cert_counted"].median()),
            "w_needed_median": float(group["w_needed"].median()),
            # The smallest width that was enough for at least 99% of the queries
            # (with 1,000 queries, the 990th smallest). Summary files written before
            # 2026-10-05 hold the next order statistic up, which is conservative;
            # the paper's pipeline recomputes this from the per-query files.
            "w_99": float(np.percentile(group["w_needed"], 99, method="inverted_cdf")),
            "w_needed_max": int(group["w_needed"].max()),
            "cert_ok_rate": float(group["cert_ok"].mean()),
            "exception_rows": int(group["exception_rows"].iloc[0]),
            "exception_row_rate": int(group["exception_rows"].iloc[0]) / n,
        }
        for r in RESCORE_FACTORS:
            row[f"recall_r{r}"] = float(group[f"recall_r{r}"].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def choose_eps(summary: pd.DataFrame) -> tuple[str, float]:
    """Predictions file, section 6: smallest median W_cert with exception rows
    counted as rescored, on the primary code at K = TOP_K; ties to the larger eps."""
    grid = summary[(summary["family"] == "global") & (summary["k"] == config.TOP_K)]
    best = grid.sort_values(
        ["w_cert_counted_median", "eps"], ascending=[True, False]
    ).iloc[0]
    return str(best["label"]), float(best["eps"])


def grid_specs(stats: quantize.CorpusStats) -> list[Spec]:
    specs: list[Spec] = []
    for family in ("global", "per_dim"):
        for c in config.CLIP_MULTIPLES:
            eps = quantize.eps_for_clip(c, stats)
            specs.append(Spec(family, 8, f"{c:g}", eps, quantize.CODE_LIMIT))
        fitted = (
            quantize.eps_range_fitted(stats)
            if family == "global"
            else stats.max_abs_scaled_residual
            * stats.pooled_sigma
            / (2.0 * quantize.CODE_LIMIT)
        )
        specs.append(Spec(family, 8, "range", fitted, quantize.CODE_LIMIT))
    return specs


def chosen_specs(eps: float, label: str) -> list[Spec]:
    specs = [
        Spec("global", 8, label, eps, quantize.CODE_LIMIT),
        Spec("per_dim", 8, label, eps, quantize.CODE_LIMIT),
    ]
    for bits in LADDER_BITS:
        limit = 2 ** (bits - 1) - 1
        # Same clip range as the 8-bit code: +-127 bins of width 2 eps.
        specs.append(
            Spec("ladder", bits, label, eps * quantize.CODE_LIMIT / limit, limit)
        )
    specs.append(Spec("ladder", 1, label, float("inf"), 1))
    return specs


def tail_path(nominal_rows: int) -> Path:
    return config.OFFLINE_RESULTS_DIR / f"window_rows{nominal_rows:07d}_tail.json"


def run(nominal_rows: int, eps: float | None, label: str) -> None:
    mode = "grid" if eps is None else "chosen"
    stem = config.OFFLINE_RESULTS_DIR / f"window_rows{nominal_rows:07d}_{mode}"
    per_query_path = stem.with_name(stem.name + ".csv")
    summary_path = stem.with_name(stem.name + "_summary.csv")
    for path in (per_query_path, summary_path):
        _refuse_overwrite(path)

    manifest = load_manifest()
    queries = load_queries(manifest).vectors
    corpus = load_corpus(nominal_rows, manifest)
    exact = exact_pass(queries, corpus)
    print(check_against_oracle(exact, nominal_rows))

    if not tail_path(nominal_rows).exists():
        tail: dict[str, float | int | dict[str, float]] = {
            "nominal_rows": nominal_rows,
            "corpus_rows": corpus.n_rows,
            "median_q_l1": float(
                np.median(np.abs(queries.astype(np.float64)).sum(axis=1))
            ),
        }
        for k in KS:
            slopes = tail_slopes(exact.tail, k)
            tail[f"k{k}"] = {
                "lambda_median": float(np.median(slopes)),
                "lambda_p10": float(np.percentile(slopes, 10)),
                "lambda_p90": float(np.percentile(slopes, 90)),
            }
        tail_path(nominal_rows).write_text(json.dumps(tail, indent=2) + "\n")

    stats = quantize.corpus_stats(corpus.shards)
    specs = grid_specs(stats) if eps is None else chosen_specs(eps, label)
    frames: list[pd.DataFrame] = []
    for spec in specs:
        code = encode_spec(spec, corpus, stats)
        frames.append(measure(spec, code, queries, exact, corpus))
        del code
    per_query = pd.concat(frames, ignore_index=True)
    summary = summarise(per_query)
    per_query.to_csv(per_query_path, index=False)
    summary.to_csv(summary_path, index=False)

    shown = [
        "family", "bits", "label", "eps", "k", "w_cert_median", "w_cert_counted_median",
        "w_cert_max", "w_99", "w_needed_max", "cert_ok_rate", "exception_row_rate",
        "recall_r1", "recall_r8",
    ]  # fmt: skip
    print(summary[shown].to_string(index=False))
    if eps is None:
        chosen_label, chosen_eps = choose_eps(summary)
        print(f"chosen by the section 6 rule: clip {chosen_label}, eps {chosen_eps!r}")


@dataclass(frozen=True, slots=True)
class WidthPrediction:
    """Predicted widths for one K (predictions file, section 5)."""

    k: int
    fitted_lambdas: tuple[float, float]  # median lambda at the two fitted sizes
    lam: float  # median lambda extrapolated to the target size
    w_cert: float  # predicted median certified window at the target size
    w_99: float  # predicted W_99 at the target size
    # The same two formulas at each fitted size: (W_cert, W_99).
    at_fitted: tuple[tuple[float, float], tuple[float, float]]


@dataclass(frozen=True, slots=True)
class Prediction:
    q_l1: float  # median |q|_1 over the held-out queries
    delta: float  # eps * q_l1
    fitted_rows: tuple[int, int]  # corpus rows of the two fitted sizes
    widths: tuple[WidthPrediction, ...]  # one per K, in the order of KS

    def for_k(self, k: int) -> WidthPrediction:
        matches = [w for w in self.widths if w.k == k]
        if len(matches) != 1:
            have = [w.k for w in self.widths]
            raise KeyError(f"expected one prediction for K = {k}; have K in {have}")
        return matches[0]


def predicted_widths(eps: float, target_rows: int, sizes: Sequence[int]) -> Prediction:
    """Predictions file, section 5: extrapolate the tail slope in ln N."""
    tails = [json.loads(tail_path(n).read_text()) for n in sizes]
    if len(tails) != 2:
        raise ValueError("the registered procedure extrapolates through two sizes")
    x0, x1 = (math.log(float(t["corpus_rows"])) for t in tails)
    q_l1 = float(tails[-1]["median_q_l1"])
    delta = eps * q_l1
    # 99th-percentile size of a difference of two rounding errors.
    reorder = Z_99 * math.sqrt(2.0) * eps / math.sqrt(3.0)

    def widths_at(k: int, lam: float) -> tuple[float, float]:
        return k * math.exp(2.0 * delta * lam), k * math.exp(lam * reorder)

    widths: list[WidthPrediction] = []
    for k in KS:
        l0, l1 = (float(t[f"k{k}"]["lambda_median"]) for t in tails)
        slope = (l1 - l0) / (x1 - x0)
        lam = l1 + slope * (math.log(float(target_rows)) - x1)
        w_cert, w_99 = widths_at(k, lam)
        widths.append(
            WidthPrediction(
                k=k,
                fitted_lambdas=(l0, l1),
                lam=lam,
                w_cert=w_cert,
                w_99=w_99,
                at_fitted=(widths_at(k, l0), widths_at(k, l1)),
            )
        )
    rows0, rows1 = (int(t["corpus_rows"]) for t in tails)
    return Prediction(q_l1, delta, (rows0, rows1), tuple(widths))


def predict(eps: float, target_rows: int, sizes: Sequence[int]) -> None:
    """Print the section 5 prediction (the values come from predicted_widths)."""
    prediction = predicted_widths(eps, target_rows, sizes)
    print(
        f"eps {eps!r}; median |q|_1 {prediction.q_l1:.4f}; delta {prediction.delta:.6f}"
    )
    for width in prediction.widths:
        l0, l1 = width.fitted_lambdas
        print(
            f"K={width.k}: lambda {l0:.2f} at {sizes[0]:,}, {l1:.2f} at {sizes[1]:,}, "
            f"{width.lam:.2f} extrapolated to {target_rows:,} rows; "
            f"predicted median W_cert {width.w_cert:.1f}; "
            f"predicted W_99 {width.w_99:.1f}"
        )
        for rows, (w_cert, w_99) in zip(
            prediction.fitted_rows, width.at_fitted, strict=True
        ):
            print(
                f"   same formulas at {rows:,} rows: "
                f"W_cert {w_cert:.1f}, W_99 {w_99:.1f}"
            )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, help="nominal corpus rows")
    parser.add_argument("--eps", type=float, help="run one eps instead of the grid")
    parser.add_argument("--label", default="chosen", help="label of that eps")
    parser.add_argument("--predict", action="store_true")
    parser.add_argument("--target-rows", type=int, help="corpus rows to predict for")
    args = parser.parse_args(argv)
    config.OFFLINE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    eps: float | None = args.eps
    if args.predict:
        target: int | None = args.target_rows
        if eps is None or target is None:
            parser.error("--predict needs --eps and --target-rows")
        predict(eps, target, config.OFFLINE_CORPUS_ROWS[:2])
        return 0
    rows: int | None = args.rows
    if rows is None:
        parser.error("--rows is required")
    label: str = args.label
    run(rows, eps, label)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
