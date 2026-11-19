"""H10: does the certified window grow in proportion to K? (Task 011, WP-A)

For each held-out query, each K in 1 .. 100 and each corpus size: the certified
window W_cert of the 8-bit global code at the committed eps (and of the
per-dimension variant at the same eps), the window the query needed, and the
per-query model

    W_model = K * exp(2 * delta_q * lambda_q),

with delta_q the query's score bound (eps * |q|_1 for the global code) and
lambda_q the slope magnitude of ln(rank) on the exact score over ranks K .. 20 K
of that query alone (predictions file, section 5, step 1; H10).

The summary turns the widths into a capacity: the smallest buffer, a multiple of
one warp per row, that the certified window fits for all but a stated share of
the queries. A capacity is never a guarantee; the certificate is. A query whose
window is wider takes the device pipeline's second rescore pass.

Modes
  run      (--rows N)         measure one corpus size
  verdict  (--verdict)        H10 (a) and (b) from the 10^6 summary
  figure   (--figure PATH)    W_cert / K against K from every summary present

Outputs under results/offline/ (never overwritten):
  window_rule_rows<N>.csv           one row per (code, K, query)
  window_rule_rows<N>_summary.csv   one row per (code, K)
"""

import argparse
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd

from . import config, quantize
from .data_real import Corpus, load_corpus, load_manifest, load_queries
from .study_window import (
    ExactTop,
    Spec,
    check_against_oracle,
    encode_spec,
    exact_pass,
    tail_slopes,
)

QUERY_BLOCK = 100
SummaryRow = dict[str, float | int | str]


def per_query_path(nominal_rows: int) -> Path:
    return config.OFFLINE_RESULTS_DIR / f"window_rule_rows{nominal_rows:07d}.csv"


def summary_path(nominal_rows: int) -> Path:
    return (
        config.OFFLINE_RESULTS_DIR / f"window_rule_rows{nominal_rows:07d}_summary.csv"
    )


def refuse_overwrite(path: Path) -> None:
    if path.exists():
        raise FileExistsError(
            f"{path} exists; results are not overwritten. Move it aside to rerun."
        )


def measure_rule(
    spec: Spec,
    code: quantize.Sz8Code,
    queries: npt.NDArray[np.float32],
    exact: ExactTop,
    corpus: Corpus,
) -> pd.DataFrame:
    """Per (K, query): W_cert, the counted and needed widths, lambda_q, W_model."""
    n = corpus.n_rows
    ks = config.WINDOW_RULE_KS
    has_exception = np.zeros(n, dtype=np.bool_)
    has_exception[code.side_rows] = True
    bound = quantize.score_bound(code, queries)
    positions = sorted({n - k for k in ks})
    frames: list[pd.DataFrame] = []
    for s in range(0, queries.shape[0], QUERY_BLOCK):
        coarse = quantize.coarse_scores(code, queries[s : s + QUERY_BLOCK])
        rows = coarse.shape[0]
        part = np.partition(coarse, positions, axis=1)
        delta = bound[s : s + rows]
        tail = exact.tail[s : s + rows]
        for k in ks:
            members = np.take_along_axis(coarse, exact.top[s : s + rows, :k], 1)
            floor = part[:, n - k] - 2.0 * delta
            in_window = coarse >= floor[:, None]
            w_cert = in_window.sum(axis=1).astype(np.int64)
            outside_exceptions = (has_exception[None, :] & ~in_window).sum(axis=1)
            slopes = tail_slopes(tail, k)
            frame = pd.DataFrame(
                {
                    "query": np.arange(s, s + rows, dtype=np.int64),
                    "k": k,
                    "bound": delta,
                    "w_cert": w_cert,
                    "w_cert_counted": (w_cert + outside_exceptions).astype(np.int64),
                    "w_needed": (coarse >= members.min(axis=1)[:, None])
                    .sum(axis=1)
                    .astype(np.int64),
                    "cert_ok": (members >= floor[:, None]).all(axis=1).astype(np.int64),
                    "lambda": slopes,
                    "w_model": k * np.exp(2.0 * delta * slopes),
                }
            )
            frames.append(frame)
    out = pd.concat(frames, ignore_index=True)
    out.insert(0, "eps", spec.eps)
    out.insert(0, "family", spec.family)
    out.insert(0, "corpus_rows", n)
    out.insert(0, "nominal_rows", corpus.nominal_rows)
    out["exception_rows"] = code.exception_rows
    return out


def capacity(widths: npt.NDArray[np.int64], rate: float) -> int:
    """Smallest multiple of the quantum that at most `rate` of the widths exceed."""
    q = config.WINDOW_RULE_QUANTUM
    ordered = np.sort(widths)
    allowed = math.floor(rate * ordered.size)  # queries that may take the fallback
    need = int(ordered[ordered.size - 1 - allowed])
    return q * math.ceil(need / q)


def summarise(per_query: pd.DataFrame) -> pd.DataFrame:
    rows: list[SummaryRow] = []
    for family in config.WINDOW_RULE_FAMILIES:
        for k in config.WINDOW_RULE_KS:
            group = per_query[(per_query["family"] == family) & (per_query["k"] == k)]
            if not group.empty:
                rows.append(_summary_row(group, family, k))
    return pd.DataFrame(rows)


def _summary_row(
    group: pd.DataFrame, family: str, k: int
) -> dict[str, float | int | str]:
    w_cert = group["w_cert"].to_numpy(dtype=np.int64)
    ratio = w_cert / float(k)
    log_model = np.log(w_cert / group["w_model"].to_numpy(dtype=np.float64))
    queries = int(w_cert.size)
    row: SummaryRow = {
        "nominal_rows": int(group["nominal_rows"].iloc[0]),
        "corpus_rows": int(group["corpus_rows"].iloc[0]),
        "family": family,
        "eps": float(group["eps"].iloc[0]),
        "k": k,
        "queries": queries,
        "bound_median": float(group["bound"].median()),
        "lambda_median": float(group["lambda"].median()),
        "w_cert_median": float(np.median(w_cert)),
        "w_cert_p90": float(np.percentile(w_cert, 90, method="inverted_cdf")),
        "w_cert_p99": float(np.percentile(w_cert, 99, method="inverted_cdf")),
        "w_cert_max": int(w_cert.max()),
        "ratio_median": float(np.median(ratio)),
        "ratio_p90": float(np.percentile(ratio, 90, method="inverted_cdf")),
        "ratio_p99": float(np.percentile(ratio, 99, method="inverted_cdf")),
        "ratio_max": float(ratio.max()),
        "w_model_median": float(group["w_model"].median()),
        "log_cert_over_model_median": float(np.median(log_model)),
        "log_cert_over_model_p90": float(
            np.percentile(log_model, 90, method="inverted_cdf")
        ),
        "model_within_factor": float(
            np.mean(np.abs(log_model) <= math.log(config.WINDOW_RULE_H10_FACTOR))
        ),
        "w_needed_max": int(group["w_needed"].max()),
        "w_cert_counted_max": int(group["w_cert_counted"].max()),
        "cert_ok_rate": float(group["cert_ok"].mean()),
        "exception_rows": int(group["exception_rows"].iloc[0]),
    }
    for rate in config.WINDOW_RULE_FALLBACK_RATES:
        row[f"capacity_{rate:g}"] = capacity(w_cert, rate)
    # With no query in the sample beyond the zero-fallback capacity, the
    # per-query fallback rate is below 3 / Q at 95% (the rule of three).
    row["zero_fallback_bound"] = 3.0 / queries
    return row


def run(nominal_rows: int) -> None:
    paths = (per_query_path(nominal_rows), summary_path(nominal_rows))
    for path in paths:
        refuse_overwrite(path)
    manifest = load_manifest()
    queries = load_queries(manifest).vectors
    corpus = load_corpus(nominal_rows, manifest)
    exact = exact_pass(queries, corpus)
    print(check_against_oracle(exact, nominal_rows))

    stats = quantize.corpus_stats(corpus.shards)
    eps = config.WINDOW_RULE_EPS
    specs = [
        Spec(family, 8, "range", eps, quantize.CODE_LIMIT)
        for family in config.WINDOW_RULE_FAMILIES
    ]
    frames: list[pd.DataFrame] = []
    for spec in specs:
        code = encode_spec(spec, corpus, stats)
        frames.append(measure_rule(spec, code, queries, exact, corpus))
        del code
    per_query = pd.concat(frames, ignore_index=True)
    summary = summarise(per_query)
    per_query.to_csv(paths[0], index=False)
    summary.to_csv(paths[1], index=False)
    shown = [
        "family", "k", "w_cert_median", "w_cert_p99", "w_cert_max", "ratio_median",
        "ratio_max", "w_model_median", "model_within_factor", "capacity_0.01",
        "capacity_0", "cert_ok_rate",
    ]  # fmt: skip
    print(summary[shown].to_string(index=False))


def read_summary(nominal_rows: int) -> pd.DataFrame:
    path = summary_path(nominal_rows)
    frame = pd.read_csv(path)
    expected = {
        "family", "k", "ratio_median", "ratio_max", "w_model_median",
        "model_within_factor", "queries",
    }  # fmt: skip
    missing = expected - set(frame.columns)
    if missing:
        raise KeyError(
            f"{path}: expected columns {sorted(expected)}, missing {sorted(missing)}, "
            f"found {list(frame.columns)}"
        )
    return frame


def summary_value(summary: pd.DataFrame, family: str, k: int, column: str) -> float:
    rows = summary[(summary["family"] == family) & (summary["k"] == k)]
    if len(rows) != 1:
        raise ValueError(
            f"expected one summary row for {family} K={k}, found {len(rows)}"
        )
    return float(rows[column].to_numpy(dtype=np.float64)[0])


def read_per_query(nominal_rows: int) -> pd.DataFrame:
    """The per-query file of one corpus size, as run() wrote it."""
    path = per_query_path(nominal_rows)
    frame = pd.read_csv(path)
    expected = {"family", "query", "k", "w_cert", "w_needed", "cert_ok"}
    missing = expected - set(frame.columns)
    if missing:
        raise KeyError(
            f"{path}: expected columns {sorted(expected)}, missing {sorted(missing)}, "
            f"found {list(frame.columns)}"
        )
    return frame


@dataclass(frozen=True, slots=True)
class FixedFetch:
    """What fetching a fixed number of rows by coarse score returns at one K."""

    k: int
    queries: int
    rows: dict[int, int]  # by tenths of K: the rows fetched
    exact: dict[int, int]  # by tenths of K: queries whose exact top K is fetched
    needed_max: int  # the largest fetch any query needed
    certified: int  # queries whose certified window holds the exact top K


def fixed_fetch(per_query: pd.DataFrame, family: str, k: int) -> FixedFetch:
    """Fixed fetch sizes beside the certificate (Task 013). ``w_needed`` is the
    number of rows, in coarse order, down to the last member of the exact top K,
    so a fetch of that many rows or more returns the exact top K after rescoring."""
    group = per_query[(per_query["family"] == family) & (per_query["k"] == k)]
    if group.empty:
        raise ValueError(f"no per-query rows for {family} K={k}")
    if group["query"].duplicated().any():
        raise ValueError(f"{family} K={k}: a query appears more than once")
    needed = group["w_needed"].to_numpy(dtype=np.int64)
    rows = {tenths: -(-tenths * k // 10) for tenths in config.FIXED_FETCH_TENTHS}
    return FixedFetch(
        k=k,
        queries=int(needed.size),
        rows=rows,
        exact={tenths: int((needed <= size).sum()) for tenths, size in rows.items()},
        needed_max=int(needed.max()),
        certified=int(group["cert_ok"].to_numpy(dtype=np.int64).sum()),
    )


@dataclass(frozen=True, slots=True)
class H10:
    """H10 on the global code at 10^6 (predictions file, section 4)."""

    at_ten: float  # median W_cert / K at K = 10
    ratios: dict[int, float]  # the same at the K of clause (a)
    holds_a: bool
    share: float  # queries with W_model within the factor of W_cert, at K = 10
    queries: int
    holds_b: bool

    def change(self, k: int) -> float:
        return self.ratios[k] / self.at_ten - 1.0


def h10(summary: pd.DataFrame) -> H10:
    at_ten = summary_value(summary, "global", 10, "ratio_median")
    ratios = {
        k: summary_value(summary, "global", k, "ratio_median")
        for k in config.WINDOW_RULE_H10_KS
    }
    share = summary_value(summary, "global", 10, "model_within_factor")
    return H10(
        at_ten=at_ten,
        ratios=ratios,
        holds_a=all(
            abs(r / at_ten - 1.0) <= config.WINDOW_RULE_H10_SPREAD
            for r in ratios.values()
        ),
        share=share,
        queries=round(summary_value(summary, "global", 10, "queries")),
        holds_b=share >= config.WINDOW_RULE_H10_SHARE,
    )


def h10_verdicts(summary: pd.DataFrame) -> list[str]:
    """H10 (a) and (b) as console lines."""
    result = h10(summary)
    outside = [
        str(k)
        for k in config.WINDOW_RULE_H10_KS
        if abs(result.change(k)) > config.WINDOW_RULE_H10_SPREAD
    ]
    verdict_a = "refuted (K = " + ", ".join(outside) + ")" if outside else "holds"
    lines = [
        f"  K={k}: median W_cert/K {result.ratios[k]:.3f} against "
        f"{result.at_ten:.3f} at K=10 ({result.change(k):+.1%})"
        for k in config.WINDOW_RULE_H10_KS
    ]
    return [
        f"H10 (a), median W_cert/K within {config.WINDOW_RULE_H10_SPREAD:.0%} of "
        f"K=10's at K in {config.WINDOW_RULE_H10_KS}: {verdict_a}",
        *lines,
        f"H10 (b), W_model within a factor of {config.WINDOW_RULE_H10_FACTOR:g} of "
        f"W_cert at K=10: {result.share:.1%} of {result.queries} queries "
        f"(threshold {config.WINDOW_RULE_H10_SHARE:.0%}): "
        f"{'holds' if result.holds_b else 'refuted'}",
    ]


def draw_figure(out_path: Path) -> None:
    """W_cert / K against K: median per corpus size, largest dashed, model dotted."""
    sizes = [n for n in config.OFFLINE_CORPUS_ROWS if summary_path(n).exists()]
    if not sizes:
        raise FileNotFoundError("no window_rule summary exists; run --rows first")
    plt.style.use(config.STYLE_PATH)
    fig, ax = plt.subplots(figsize=(config.COLUMN_WIDTH_IN, 2.4))
    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for i, n in enumerate(sizes):
        frame = read_summary(n)
        primary = frame[frame["family"] == "global"].sort_values("k")
        ks = primary["k"].to_numpy(dtype=np.float64)
        colour = colours[i % len(colours)]
        label = f"$10^{round(math.log10(n))}$ rows"
        ax.plot(ks, primary["ratio_median"], color=colour, marker="o", label=label)
        ax.plot(ks, primary["ratio_max"], color=colour, linestyle="--")
        ax.plot(
            ks, primary["w_model_median"].to_numpy(dtype=np.float64) / ks,
            color=colour, linestyle=":",
        )  # fmt: skip
    ax.set_xscale("log")
    ax.set_xticks(list(config.WINDOW_RULE_KS))
    ax.set_xticklabels([str(k) for k in config.WINDOW_RULE_KS])
    ax.set_xlabel("K, the answers asked for")
    ax.set_ylabel("Certified window / K")
    ax.legend(
        title="median (solid), largest (dashed), model (dotted)", loc="upper right"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_path, format="pdf", metadata={"CreationDate": None}, bbox_inches="tight"
    )
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--rows", type=int, choices=config.OFFLINE_CORPUS_ROWS)
    group.add_argument("--verdict", action="store_true")
    group.add_argument("--figure", type=Path)
    args = parser.parse_args(argv)
    if args.rows is not None:
        rows: int = args.rows
        run(rows)
    elif args.verdict:
        for line in h10_verdicts(read_summary(config.OFFLINE_CORPUS_ROWS[-1])):
            print(line)
    else:
        figure: Path = args.figure
        draw_figure(figure)
        print(f"wrote {figure}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
