r"""Write docs/paper/midterm/generated/results.tex from the recorded results.

A number enters the paper only through ``\result{key}``. This module is the
only writer of the definitions: it reads the recorded tables, formats each
value for LaTeX and writes one ``\defresult{key}{value}`` per line, sorted by
key. The same inputs always give the same bytes.

Two sources feed it. The offline study (results/offline/) gives the quantizer,
the error bound (H3), the rescoring window (H4) and the rest of the SZ pipeline
(H5). The GPU jobs give calibration, H1, H2, H6, H7, the tree kernel and the
platform (analysis/gpu_keys.py), from whichever of their files are in results/:
a file that is absent defines nothing, and its keys print as PENDING in the
paper. That is the normal state until jobs C0, C1 and C2 have run.

Usage, from the repository root:
    uv run --project analysis python -m analysis.make_results_tex
    uv run --project analysis python -m analysis.make_results_tex --check

``--check`` writes nothing. It lists the keys the paper uses that are not
defined, and says whether the file on disk matches the recorded tables.

``--results-dir DIR`` reads the GPU result files from another directory, and
``--out FILE`` writes the definitions somewhere else. The two go together: the
paper's own file is written only from results/, so nothing but a recorded
measurement can reach the paper. The offline tables are always the recorded
ones.
"""

import argparse
import math
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from . import config, gpu_keys, quantize
from . import offline_tables as tables
from .analyze import (
    h8_combined,
    h8a_verdict,
    h8b_verdict,
    h8c_verdict,
    wilson_interval,
)
from .index_times import EffortTime, effort_times, matched_effort, null_call_us
from .load_results import IndexTiming, Sources, judging_index_timing, load_sources
from .offline_tables import Table, code_row
from .study_window import KS, predicted_widths

# The file's fixed header: the comment the Phase 1 placeholder carried, without
# its last line (which said that no definition existed yet).
HEADER_LINES: Final[tuple[str, ...]] = (
    "% generated/results.tex",
    "%",
    "% GENERATED FILE. DO NOT EDIT BY HAND.",
    "% Written by analysis/make_results_tex.py from results/*.csv and "
    "results/offline/*.csv",
    "% (Task 006, Phase 4). A hand edit is overwritten by the next run, and a "
    "hand-typed",
    "% number breaks the rule that the CSV is the single source of every number "
    "in the paper.",
    "%",
    "% Format, one definition per line:",
    r"%   \defresult{<key>}{<value>}",
    r"% main.tex inputs this file; \result{<key>} prints the value, or a bold red",
    "% [PENDING: <key>] marker while the key is undefined.",
    "%",
)

# Characters macros.tex allows in a key.
KEY_PATTERN: Final = re.compile(r"[A-Za-z0-9._-]+")
RESULT_USE: Final = re.compile(r"\\result\{([^{}]*)\}")
TEX_COMMENT: Final = re.compile(r"(?<!\\)%.*")

# Key suffix of each offline corpus, by nominal rows.
SIZE_TAGS: Final[Mapping[int, str]] = dict(
    zip(config.OFFLINE_CORPUS_ROWS, ("n1e4", "n1e5", "n1e6"), strict=True)
)
FP32_BYTES_PER_VECTOR: Final = 4 * config.DIMS
# The code range is +-CODE_LIMIT bins of width 2 eps: 254 eps from centre to edge.
CODE_RANGE_IN_EPS: Final = 2 * quantize.CODE_LIMIT

# Refutation thresholds, as registered in docs/spec/midterm_predictions.md.
H3_RMS_TOLERANCE: Final = 0.10  # RMS error within 10% of eps / sqrt(3)
H4_CERTIFIED_FACTOR: Final = 100  # median W_cert <= 100 K
H4_W99_FACTOR: Final = 8  # W_99 <= 8 K
H5_LOSSLESS_GAIN: Final = 1.3  # entropy gain and bitshuffle + zstd below 1.3
H5_SZ_RATIO: Final = 6.0  # SZ3 and SZx below 6x over FP32

NO_VALUE: Final = "none"

# H8's verdicts as a table cell and as the end of a sentence ("H8 (a) holds").
# "invalid" is registered: below the recall floor the clause is void
# (predictions file, H8, and its section 9 entry of 2026-10-27).
H8_VERDICT_WORDS: Final[Mapping[str, tuple[str, str]]] = {
    "holds": ("Holds", "holds"),
    "refuted": ("Refuted", "is refuted"),
    "unresolved": ("Unresolved", "is unresolved"),
    "unresolved (builds disagree)": (
        "Unresolved",
        "is unresolved, the two builds disagreeing",
    ),
    "invalid": ("Invalid", "is invalid by its registered recall floor"),
    "not tested": ("Not tested", "was not tested"),
}
ONE_BUILD: Final = " (one build)"


# --- LaTeX formatting --------------------------------------------------------
def _finite(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError(f"expected a finite number, found {value!r}")
    return value


def tex_count(value: float) -> str:
    """A whole number with LaTeX thousands separators: 9{,}897."""
    if _finite(value) != round(value):
        raise ValueError(f"expected a whole number, found {value!r}")
    return f"{round(value):,}".replace(",", "{,}")


def tex_fixed(value: float, decimals: int) -> str:
    return f"{_finite(value):.{decimals}f}"


def tex_median(value: float) -> str:
    """A whole value as an integer, any other with one decimal: 31, 331.5."""
    if _finite(value) == round(value):
        return tex_count(value)
    return f"{value:,.1f}".replace(",", "{,}")


def tex_sci(value: float, digits: int) -> str:
    r"""Scientific notation that works in text and in math.

    ``\ensuremath{6.99\times10^{-4}}`` for 0.000699 at three digits.
    """
    mantissa, exponent = f"{_finite(value):.{digits - 1}e}".split("e")
    return rf"\ensuremath{{{mantissa}\times10^{{{int(exponent)}}}}}"


def tex_significant(value: float, digits: int) -> str:
    """That many significant digits: 0.02157, or scientific when %g would be."""
    text = f"{_finite(value):#.{digits}g}"
    if "e" in text:
        return tex_sci(value, digits)
    return text.rstrip(".")


def tex_percent(fraction: float, decimals: int) -> str:
    return rf"{100.0 * _finite(fraction):.{decimals}f}\%"


def tex_verdict_sentence(holds: bool) -> str:
    """The verdict as the end of a sentence: "H3 holds", "H3 is refuted"."""
    return "holds" if holds else "is refuted"


def tex_verdict(holds: bool) -> str:
    return "Holds" if holds else "Refuted"


# --- The definitions ---------------------------------------------------------
class Definitions:
    """Result keys and their LaTeX values. A key is defined once."""

    def __init__(self) -> None:
        self._values: dict[str, str] = {}

    def add(self, key: str, value: str) -> None:
        if KEY_PATTERN.fullmatch(key) is None:
            raise ValueError(f"result key {key!r} has a character macros.tex forbids")
        if key in self._values:
            raise KeyError(f"result key {key!r} is defined twice")
        if not value:
            raise ValueError(f"result key {key!r} has an empty value")
        self._values[key] = value

    def keys(self) -> set[str]:
        return set(self._values)

    def render(self) -> str:
        lines = [
            rf"\defresult{{{key}}}{{{value}}}"
            for key, value in sorted(self._values.items())
        ]
        return "\n".join([*HEADER_LINES, *lines]) + "\n"


# --- Inputs ------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Inputs:
    error_grid: Table  # H3 on the eps grid, 10^5 corpus
    error_chosen: Table  # H3 at the chosen eps, 10^6 corpus
    window: Mapping[int, Table]  # H4 at the chosen eps, by nominal rows
    queries: int  # distinct held-out queries in the 10^6 per-query file
    per_query: Table  # H4 at the chosen eps, 10^6 corpus, one row per query
    compress: Mapping[int, Table]  # H5 entropy and lossless stages
    sz: Mapping[int, Table]  # H5 SZ3 and SZx
    eps: float  # the chosen eps, the same in every table above
    ann: Table | None  # H8 at 10^6, until its summary exists None


def load_inputs() -> Inputs:
    _, mid, large = config.OFFLINE_CORPUS_ROWS
    error_grid = tables.error_grid_summary(mid)
    grid_points = len(config.CLIP_MULTIPLES) + 1  # the clip multiples and "range"
    if len(error_grid.frame) != grid_points:
        raise ValueError(
            f"{error_grid.path}: {len(error_grid.frame)} rows; "
            f"expected {grid_points}, one per eps of the grid"
        )
    error_chosen = tables.error_chosen_summary(large).one()
    window = tables.window_chosen_summaries()
    compress = {rows: tables.compress_quantities(rows) for rows in (mid, large)}
    sz = {rows: tables.sz_summary(rows) for rows in (mid, large)}

    # Every table must describe the same code: one eps, chosen on the grid.
    eps = error_chosen.number("eps")
    if eps not in error_grid.numbers("eps"):
        raise ValueError(f"{error_grid.path}: chosen eps {eps!r} is not on the grid")
    primary = [
        table.where(family=tables.PRIMARY_FAMILY, bits=tables.PRIMARY_BITS)
        for table in window.values()
    ]
    for table in (*primary, *compress.values(), *sz.values()):
        if table.constant("eps") != eps:
            raise ValueError(
                f"{table.path}: eps {table.constant('eps')!r} is not the chosen "
                f"eps {eps!r} of {error_chosen.path}"
            )
    # The error study and the window study must be on the same corpora.
    for error, rows in ((error_grid, mid), (error_chosen, large)):
        if error.constant("corpus_rows") != window[rows].constant("corpus_rows"):
            raise ValueError(
                f"{error.path} and {window[rows].path} disagree on corpus_rows"
            )
    per_query = tables.window_chosen_queries(large)
    queries = per_query.distinct("query")
    ann: Table | None = None
    if tables.ann_summary_path(large).exists():
        ann = tables.ann_summary(large)
        if ann.constant("corpus_rows") != window[large].constant("corpus_rows"):
            raise ValueError(
                f"{ann.path} and {window[large].path} disagree on corpus_rows"
            )
    return Inputs(
        error_grid, error_chosen, window, queries, per_query, compress, sz, eps, ann
    )


def quantity(table: Table, name: str) -> float:
    return table.one(quantity=name).number("value")


def quantities(table: Table, keep: Callable[[str], bool]) -> list[float]:
    """Values of the quantities whose name passes the test; at least one."""
    names = [str(name) for name in table.frame["quantity"]]
    kept = [
        value
        for name, value in zip(names, table.numbers("value"), strict=True)
        if keep(name)
    ]
    if not kept:
        raise LookupError(f"{table.path}: no quantity passes the name test")
    return kept


def sz_ratios(table: Table, compressor: str) -> list[float]:
    return table.where(compressor=compressor).numbers("ratio_vs_fp32")


# --- Keys, one function per group ----------------------------------------------
def add_quantizer_keys(out: Definitions, inputs: Inputs) -> None:
    large = config.OFFLINE_CORPUS_ROWS[-1]
    sigma = inputs.error_chosen.number("pooled_sigma")
    out.add("eps.value", tex_sci(inputs.eps, 3))
    out.add("eps.clip", tex_fixed(inputs.eps * CODE_RANGE_IN_EPS / sigma, 2))
    out.add("eps.sigmabins", tex_fixed(sigma / (2.0 * inputs.eps), 1))
    headline = code_row(inputs.window[large], tables.PRIMARY_BITS, config.TOP_K)
    out.add("eps.delta", tex_fixed(headline.number("bound_median"), 4))


def add_data_keys(out: Definitions, inputs: Inputs) -> None:
    for rows, tag in SIZE_TAGS.items():
        corpus_rows = inputs.window[rows].constant("corpus_rows")
        out.add(f"data.rows.{tag}", tex_count(corpus_rows))
    out.add("data.queries", tex_count(inputs.queries))


def add_h3_keys(out: Definitions, inputs: Inputs) -> None:
    grid, chosen = inputs.error_grid, inputs.error_chosen
    for table, tag in ((grid, "n1e5"), (chosen, "n1e6")):
        pairs = table.constant("corpus_rows") * inputs.queries
        out.add(f"h3.pairs.{tag}", tex_sci(pairs, 3))
    violations = [*grid.numbers("violations"), chosen.number("violations")]
    rms_ratios = [*grid.numbers("rms_ratio"), chosen.number("rms_ratio")]
    worst = [
        *grid.numbers("worst_err_over_bound"),
        chosen.number("worst_err_over_bound"),
    ]
    out.add("h3.violations.grid", tex_count(sum(grid.numbers("violations"))))
    out.add("h3.violations.n1e6", tex_count(chosen.number("violations")))
    out.add("h3.rms.min", tex_fixed(min(grid.numbers("rms_ratio")), 3))
    out.add("h3.rms.max", tex_fixed(max(grid.numbers("rms_ratio")), 3))
    out.add("h3.rms.n1e6", tex_fixed(chosen.number("rms_ratio"), 3))
    out.add("h3.worst.max", tex_percent(max(worst), 1))
    out.add("h3.worst.n1e6", tex_percent(chosen.number("worst_err_over_bound"), 1))
    holds = all(count == 0 for count in violations) and all(
        abs(ratio - 1.0) <= H3_RMS_TOLERANCE for ratio in rms_ratios
    )
    out.add("h3.verdict", tex_verdict(holds))
    out.add("h3.verdict.s", tex_verdict_sentence(holds))


def add_h4_keys(out: Definitions, inputs: Inputs) -> None:
    large = config.OFFLINE_CORPUS_ROWS[-1]
    biggest = inputs.window[large]
    prediction = predicted_widths(
        inputs.eps,
        round(biggest.constant("corpus_rows")),
        config.OFFLINE_CORPUS_ROWS[:2],
    )
    cert_ok: list[float] = []
    for k in KS:
        for rows, tag in SIZE_TAGS.items():
            row = code_row(inputs.window[rows], tables.PRIMARY_BITS, k)
            out.add(f"h4.wcert.k{k}.{tag}", tex_median(row.number("w_cert_median")))
            cert_ok.append(row.number("cert_ok_rate"))
        row = code_row(biggest, tables.PRIMARY_BITS, k)
        out.add(f"h4.wcertmax.k{k}.n1e6", tex_count(row.number("w_cert_max")))
        out.add(
            f"h4.wcounted.k{k}.n1e6", tex_median(row.number("w_cert_counted_median"))
        )
        w_99 = tables.w99_from_queries(inputs.per_query, tables.PRIMARY_BITS, k)
        out.add(f"h4.w99.k{k}.n1e6", tex_median(w_99))
        out.add(f"h4.wneeded.k{k}.n1e6", tex_count(row.number("w_needed_max")))
        # Widest certified window over the queries, exception rows counted as
        # rescored: the fixed width that certifies every query of the sample.
        counted = inputs.per_query.where(
            family=tables.PRIMARY_FAMILY, bits=tables.PRIMARY_BITS, k=k
        ).numbers("w_cert_counted")
        out.add(f"h4.wcountedmax.k{k}.n1e6", tex_count(max(counted)))
        predicted = prediction.for_k(k)
        out.add(f"h4.pred.wcert.k{k}", tex_fixed(predicted.w_cert, 1))
        out.add(f"h4.pred.w99.k{k}", tex_fixed(predicted.w_99, 1))
    out.add("h4.certok", tex_fixed(min(cert_ok), 3))
    headline_w99 = tables.w99_from_queries(
        inputs.per_query, tables.PRIMARY_BITS, config.TOP_K
    )
    # What the guarantee costs over what the data needed: median certified
    # window over W_99, at K = 10 on the largest corpus.
    top = code_row(biggest, tables.PRIMARY_BITS, config.TOP_K)
    out.add(
        "h4.certoverw99",
        tex_fixed(top.number("w_cert_median") / headline_w99, 1),
    )
    primary = biggest.where(family=tables.PRIMARY_FAMILY, bits=tables.PRIMARY_BITS)
    out.add("h4.exceptions.n1e6", tex_count(primary.constant("exception_rows")))
    headline = code_row(biggest, tables.PRIMARY_BITS, config.TOP_K)
    holds = (
        headline.number("w_cert_median") <= H4_CERTIFIED_FACTOR * config.TOP_K
        and headline_w99 <= H4_W99_FACTOR * config.TOP_K
    )
    out.add("h4.verdict", tex_verdict(holds))
    out.add("h4.verdict.s", tex_verdict_sentence(holds))


def add_reduction_keys(out: Definitions, inputs: Inputs) -> None:
    large = config.OFFLINE_CORPUS_ROWS[-1]
    for bits in tables.CODE_BITS:
        row = code_row(inputs.window[large], bits, config.TOP_K)
        stored = row.number("bytes_per_vector")
        bound = row.number("bound_median")
        w_cert = row.number("w_cert_median")
        # A certified window as wide as the corpus certifies nothing.
        vacuous = w_cert == row.number("corpus_rows")
        out.add(f"red.b{bits}.bytes", tex_count(stored))
        out.add(f"red.b{bits}.ratio", tex_median(FP32_BYTES_PER_VECTOR / stored))
        out.add(
            f"red.b{bits}.delta",
            NO_VALUE if math.isinf(bound) else tex_significant(bound, 4),
        )
        out.add(f"red.b{bits}.recall", tex_fixed(row.number("recall_r1"), 3))
        out.add(f"red.b{bits}.wcert", NO_VALUE if vacuous else tex_median(w_cert))
        w_99 = tables.w99_from_queries(inputs.per_query, bits, config.TOP_K)
        out.add(f"red.b{bits}.w99", tex_median(w_99))
    ratios = {
        "sz3": max(sz_ratios(inputs.sz[large], "SZ3")),
        "szx": max(sz_ratios(inputs.sz[large], "SZx")),
        "entropy": quantity(inputs.compress[large], "ratio_vs_fp32_at_entropy"),
    }
    for name, ratio in ratios.items():
        out.add(f"red.{name}.ratio", tex_fixed(ratio, 2))
        out.add(f"red.{name}.bytes", tex_count(round(FP32_BYTES_PER_VECTOR / ratio)))


def add_h5_keys(out: Definitions, inputs: Inputs) -> None:
    mid, large = config.OFFLINE_CORPUS_ROWS[1:]
    c_mid, c_large = inputs.compress[mid], inputs.compress[large]
    both = (c_mid, c_large)
    out.add("h5.entropy.centre", tex_fixed(quantity(c_large, "entropy_centre_only"), 3))
    out.add(
        "h5.entropy.prev",
        tex_fixed(quantity(c_large, "entropy_previous_dimension"), 3),
    )
    gains = {
        "n1e5": quantity(c_mid, "entropy_gain_over_8bit"),
        "n1e6": quantity(c_large, "entropy_gain_over_8bit"),
    }
    for tag, gain in gains.items():
        out.add(f"h5.gain.{tag}", tex_fixed(gain, 3))
    out.add(
        "h5.gain.perdim",
        tex_fixed(quantity(c_large, "entropy_gain_per_dimension_tables"), 3),
    )

    def shuffled(name: str) -> bool:
        return name.startswith(("bitshuffle_", "zigzag_bitshuffle_"))

    shuffle_max = max(v for table in both for v in quantities(table, shuffled))
    out.add("h5.shuffle.max", tex_fixed(shuffle_max, 3))
    fp32_max = max(
        v for table in both for v in quantities(table, lambda n: n.endswith("_fp32"))
    )
    out.add("h5.zstdfp32.max", tex_fixed(fp32_max, 2))
    out.add("h5.lag1.dims", tex_fixed(quantity(c_large, "lag1_autocorr_dimensions"), 4))
    lag1_rows = max(abs(quantity(table, "lag1_autocorr_rows")) for table in both)
    out.add("h5.lag1.rows", tex_fixed(lag1_rows, 5))

    sz_tables = (inputs.sz[mid], inputs.sz[large])
    sz_all: list[float] = []
    for compressor, name in (("SZ3", "sz3"), ("SZx", "szx")):
        ratios = [r for table in sz_tables for r in sz_ratios(table, compressor)]
        out.add(f"h5.{name}.min", tex_fixed(min(ratios), 2))
        out.add(f"h5.{name}.max", tex_fixed(max(ratios), 2))
        sz_all.extend(ratios)
    error_fractions = [
        error / eps
        for table in sz_tables
        for error, eps in zip(
            table.where(compressor="SZx").numbers("max_abs_err"),
            table.where(compressor="SZx").numbers("eps"),
            strict=True,
        )
    ]
    out.add("h5.szx.errfrac", tex_fixed(max(error_fractions), 2))
    holds = (
        all(gain < H5_LOSSLESS_GAIN for gain in gains.values())
        and shuffle_max < H5_LOSSLESS_GAIN
        and all(ratio < H5_SZ_RATIO for ratio in sz_all)
    )
    out.add("h5.verdict", tex_verdict(holds))
    out.add("h5.verdict.s", tex_verdict_sentence(holds))


def h8_words(verdict: str) -> tuple[str, str]:
    """A verdict of the study as (table cell, end of sentence)."""
    one_build = verdict.endswith(ONE_BUILD)
    base = verdict.removesuffix(ONE_BUILD)
    if base not in H8_VERDICT_WORDS:
        raise ValueError(f"unknown H8 verdict {verdict!r}")
    cell, sentence = H8_VERDICT_WORDS[base]
    suffix = ONE_BUILD if one_build else ""
    return cell + suffix, sentence + suffix


def add_share_keys(out: Definitions, prefix: str, row: Table) -> None:
    """Recall, and the share of queries with a miss with its Wilson interval."""
    queries = round(row.number("queries"))
    missed = round(row.number("miss_queries_tol"))
    lower, upper = wilson_interval(missed, queries)
    out.add(f"{prefix}.recall", tex_fixed(row.number("recall_tol"), 3))
    out.add(f"{prefix}.missq", tex_count(missed))
    out.add(f"{prefix}.missshare", tex_percent(missed / queries, 1))
    out.add(f"{prefix}.missshare.lo", tex_percent(lower, 1))
    out.add(f"{prefix}.missshare.hi", tex_percent(upper, 1))


def add_ann_keys(out: Definitions, inputs: Inputs) -> list[str]:
    """H8 (spec v3 section 25) from the summary of the 10^6 run.

    Build A is the headline and build B the replicate. H8 (a) is reported as
    registered, "invalid" included; the observed shares stay available as keys,
    and the text labels them (predictions file, section 9, 2026-10-27).
    """
    large = config.OFFLINE_CORPUS_ROWS[-1]
    if inputs.ann is None:
        path = shown_path(tables.ann_summary_path(large))
        return [f"ann.* keys left out: {path} does not exist yet"]
    ann = inputs.ann
    corpus = ann.constant("corpus_rows")
    hnsw = {build: ann.where(family="hnsw", build=build) for build in ("A", "B")}
    for build, table in hnsw.items():
        efforts = sorted(round(e) for e in table.numbers("effort"))
        if efforts != sorted(config.ANN_HNSW_EF_SEARCH):
            raise ValueError(f"{ann.path}: build {build} has efSearch {efforts}")
    ivf = ann.where(family="ivf")
    default = {
        build: table.one(effort=config.ANN_HNSW_DEFAULT_EF_SEARCH)
        for build, table in hnsw.items()
    }

    head = default["A"]
    add_share_keys(out, "ann.hnsw.default", head)
    out.add("ann.hnsw.default.worst", tex_fixed(head.number("worst_recall_tol"), 1))
    out.add("ann.hnsw.default.ndis", tex_median(head.number("vectors_read_median")))
    out.add(
        "ann.hnsw.default.ndisfrac",
        tex_percent(head.number("vectors_read_median") / corpus, 3),
    )
    add_share_keys(out, "ann.hnsw.replicate", default["B"])
    out.add("ann.floor", tex_fixed(config.ANN_INSTRUMENT_RECALL_FLOOR, 2))

    top_effort = max(config.ANN_HNSW_EF_SEARCH)
    top = hnsw["A"].one(effort=top_effort)
    out.add("ann.hnsw.max.ef", tex_count(top_effort))
    out.add("ann.hnsw.max.recall", tex_fixed(top.number("recall_tol"), 3))
    out.add("ann.hnsw.max.missq", tex_count(top.number("miss_queries_tol")))
    out.add("ann.hnsw.max.ndis", tex_median(top.number("vectors_read_median")))

    notes: list[str] = []
    reached = [
        effort
        for effort in sorted(config.ANN_HNSW_EF_SEARCH)
        if hnsw["A"].one(effort=effort).number("recall_tol") >= 0.999
    ]
    if reached:
        r999 = hnsw["A"].one(effort=reached[0])
        out.add("ann.hnsw.r999.ef", tex_count(reached[0]))
        out.add("ann.hnsw.r999.ndis", tex_median(r999.number("vectors_read_median")))
    else:
        out.add("ann.hnsw.r999.ef", "not reached")
        notes.append(
            "ann.hnsw.r999.ndis left out: recall 0.999 not reached on the grid"
        )

    p1 = ivf.one(effort=config.ANN_IVF_DEFAULT_NPROBE)
    out.add("ann.ivf.p1.recall", tex_fixed(p1.number("recall_tol"), 3))
    out.add("ann.ivf.p1.missq", tex_count(p1.number("miss_queries_tol")))
    out.add(
        "ann.ivf.p1.missshare",
        tex_percent(p1.number("miss_queries_tol") / p1.number("queries"), 1),
    )
    out.add("ann.ivf.p1.ndis", tex_median(p1.number("vectors_read_median")))
    p32 = ivf.one(effort=32)
    out.add("ann.ivf.p32.recall", tex_fixed(p32.number("recall_tol"), 3))
    out.add("ann.ivf.p32.ndis", tex_median(p32.number("vectors_read_median")))

    scan = inputs.per_query.where(
        family=tables.PRIMARY_FAMILY, bits=tables.PRIMARY_BITS, k=config.TOP_K
    )
    out.add(
        "ann.scan8.missq",
        tex_count(sum(1 for recall in scan.numbers("recall_r1") if recall < 1.0)),
    )

    verdict_a = h8_combined(
        [
            h8a_verdict(
                row.number("recall_tol"),
                round(row.number("miss_queries_tol")),
                round(row.number("queries")),
            )
            for row in default.values()
        ]
    )
    verdict_b = h8_combined(
        [
            h8b_verdict([round(n) for n in table.numbers("miss_queries_tol")])
            for table in hnsw.values()
        ]
    )
    for clause, verdict in (("h8a", verdict_a), ("h8b", verdict_b)):
        cell, sentence = h8_words(verdict)
        out.add(f"ann.{clause}.verdict", cell)
        out.add(f"ann.{clause}.verdict.s", sentence)
    return notes


TEX_SPECIALS: Final = str.maketrans(
    {"#": r"\#", "%": r"\%", "&": r"\&", "_": r"\_", "$": r"\$"}
)
# Where each run timed its searches, as the end of a sentence ("timed on ...").
INDEX_TIME_PLACE: Final[Mapping[str, str]] = {
    "c3": "one core of an H100 node that ran nothing else",
    "c3b": "one core of an H100 node shared with other jobs, with no GPU allocated",
}
EFFORT_TAGS: Final[Mapping[str, str]] = {"hnsw": "ef", "ivf": "np"}
INSTRUMENT_DRIFT_QUERIES: Final = 20  # H8 (c): two percentage points of 1,000


def add_effort_keys(out: Definitions, effort: EffortTime) -> None:
    tag = f"ann.time.{EFFORT_TAGS[effort.family]}{effort.effort}"
    out.add(f"{tag}.ms", tex_significant(effort.median_ms, 3))
    out.add(f"{tag}.lo", tex_significant(effort.lower_ms, 3))
    out.add(f"{tag}.hi", tex_significant(effort.upper_ms, 3))
    out.add(f"{tag}.p99", tex_significant(effort.p99_query_ms, 3))
    out.add(f"{tag}.min", tex_significant(effort.min_ms, 3))
    out.add(f"{tag}.missq", tex_count(effort.miss_queries))
    out.add(f"{tag}.passes", tex_count(effort.passes))


def add_clause_keys(
    out: Definitions,
    clause: str,
    prefix: str,
    efforts: list[EffortTime],
    reference_ms: float,
    threshold: float,
) -> str:
    """One clause of H8 (c): its matched effort, the share there, the verdict."""
    out.add(f"{prefix}.ref", tex_significant(reference_ms, 4))
    out.add(f"{prefix}.threshold", tex_percent(threshold, 0))
    matched = matched_effort(efforts, "hnsw", reference_ms)
    if matched is None:
        verdict = "not tested"
        said = f"{clause}: not tested (every efSearch is slower than {reference_ms} ms)"
    else:
        lower, upper = wilson_interval(matched.miss_queries, matched.queries)
        out.add(f"{prefix}.ef", tex_count(matched.effort))
        out.add(f"{prefix}.ms", tex_significant(matched.median_ms, 3))
        out.add(f"{prefix}.missq", tex_count(matched.miss_queries))
        out.add(f"{prefix}.missshare", tex_percent(matched.miss_share, 1))
        out.add(f"{prefix}.missshare.lo", tex_percent(lower, 1))
        out.add(f"{prefix}.missshare.hi", tex_percent(upper, 1))
        verdict = h8c_verdict(matched.miss_queries, matched.queries, threshold)
        said = (
            f"{clause}: efSearch {matched.effort} ({matched.median_ms:.3f} ms <= "
            f"{reference_ms} ms), {matched.miss_queries} of {matched.queries} queries "
            f"miss -> {verdict}"
        )
    cell, sentence = h8_words(verdict)
    out.add(f"ann.{clause}.verdict", cell)
    out.add(f"ann.{clause}.verdict.s", sentence)
    return said


def add_ann_time_keys(out: Definitions, inputs: Inputs, results_dir: Path) -> list[str]:
    """H8 (c) from the run the registered rule names (predictions file, section 9)."""
    judged = judging_index_timing(results_dir)
    if judged.run is None:
        return [f"ann.time.* keys left out: {judged.reason}"]
    run: IndexTiming = judged.run
    notes = [
        f"H8 (c) is read from {run.path.name}: {judged.reason}"
        + ("; PRELIMINARY until the cutoff" if judged.preliminary else "")
    ]
    if judged.other is not None:
        notes.append(f"not used for H8 (c): {judged.other.path.name}")
    if run.text("git_commit").endswith("-dirty"):
        notes.append(f"WARNING: {run.path.name} ran uncommitted code; not to be quoted")
    if run.text("job_id") == "none":
        notes.append(
            f"WARNING: {run.path.name} is not from a SLURM job; not to be quoted"
        )
    registered_rows = config.OFFLINE_CORPUS_ROWS[-1]
    run_rows = run.sidecar.get("nominal_rows")
    efforts = effort_times(run)
    out.add("ann.time.run", "C3" if run.kind == "c3" else "C3b")
    out.add("ann.time.place.s", INDEX_TIME_PLACE[run.kind])
    out.add("ann.time.host", run.text("hostname").translate(TEX_SPECIALS))
    out.add("ann.time.cpu", run.text("cpu_model").translate(TEX_SPECIALS))
    out.add("ann.time.null.us", tex_significant(null_call_us(run), 2))
    for effort in efforts:
        add_effort_keys(out, effort)
    notes.append(
        add_clause_keys(
            out,
            "h8c1",
            "ann.time.pipe",
            efforts,
            config.ANN_TIME_T_PIPE_MS,
            config.ANN_TIME_MISS_PIPE,
        )
    )
    notes.append(
        add_clause_keys(
            out,
            "h8c2",
            "ann.time.scan",
            efforts,
            config.ANN_TIME_T_SCAN_MS,
            config.ANN_TIME_MISS_SCAN,
        )
    )
    # Instrument check, reported with no threshold (predictions file, H8 (c)).
    if run_rows != registered_rows:
        notes.append(
            f"WARNING: {run.path.name} timed a corpus of nominal size {run_rows}, not "
            f"{registered_rows:,}; H8 (c) is stated at {registered_rows:,}"
        )
    elif inputs.ann is not None:
        default = config.ANN_HNSW_DEFAULT_EF_SEARCH
        laptop = round(
            inputs.ann.one(family="hnsw", build="A", effort=default).number(
                "miss_queries_tol"
            )
        )
        here = [e for e in efforts if e.family == "hnsw" and e.effort == default]
        if here:
            drift = here[0].miss_queries - laptop
            notes.append(
                f"instrument check: efSearch {default} misses on "
                f"{here[0].miss_queries} queries here, {laptop} in Task 008's "
                "laptop build A"
                + (
                    f"; WARNING: {abs(drift)} apart, over {INSTRUMENT_DRIFT_QUERIES}: "
                    "name the build each number comes from"
                    if abs(drift) > INSTRUMENT_DRIFT_QUERIES
                    else ""
                )
            )
    return notes


def build(inputs: Inputs, gpu: Sources) -> tuple[Definitions, list[str]]:
    """The definitions, and the notes of the GPU keys (files used, keys left out)."""
    out = Definitions()
    add_quantizer_keys(out, inputs)
    add_data_keys(out, inputs)
    add_h3_keys(out, inputs)
    add_h4_keys(out, inputs)
    add_reduction_keys(out, inputs)
    add_h5_keys(out, inputs)
    notes = add_ann_keys(out, inputs)  # a note and no key while the summary is absent
    notes += add_ann_time_keys(out, inputs, gpu.results_dir)
    notes += gpu_keys.add_gpu_keys(out, gpu)
    return out, notes


# --- The check -----------------------------------------------------------------
def keys_used(paper_dir: Path) -> dict[str, list[str]]:
    r"""Every ``\result{key}`` outside a comment, with the files that use it."""
    sources = [paper_dir / "main.tex", *sorted((paper_dir / "sections").glob("*.tex"))]
    used: dict[str, set[str]] = {}
    for source in sources:
        name = source.relative_to(paper_dir).as_posix()
        for line in source.read_text(encoding="utf-8").splitlines():
            for key in RESULT_USE.findall(TEX_COMMENT.sub("", line)):
                used.setdefault(key, set()).add(name)
    return {key: sorted(files) for key, files in sorted(used.items())}


def shown_path(path: Path) -> str:
    """Relative to the repository when inside it, absolute otherwise."""
    resolved = path.resolve()
    if resolved.is_relative_to(config.REPO_ROOT):
        return resolved.relative_to(config.REPO_ROOT).as_posix()
    return resolved.as_posix()


def check(definitions: Definitions, rendered: str, path: Path) -> None:
    used = keys_used(config.PAPER_DIR)
    defined = definitions.keys()
    undefined = {key: files for key, files in used.items() if key not in defined}
    unused = defined - set(used)
    print(
        f"{len(defined)} keys defined from the recorded tables; {len(used)} keys "
        f"used in main.tex and sections/*.tex; {len(unused)} defined but not used"
    )
    print(f"used but not defined ({len(undefined)}):")
    width = max((len(key) for key in undefined), default=0)
    for key, files in undefined.items():
        print(f"  {key:<{width}}  {', '.join(files)}")
    on_disk = path.read_text(encoding="utf-8") if path.exists() else None
    shown = shown_path(path)
    if on_disk == rendered:
        print(f"{shown} matches the recorded tables")
    else:
        print(f"{shown} differs from the recorded tables; run without --check")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="write nothing; list the keys the paper uses that are not defined",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=config.RESULTS_DIR,
        help="directory of the GPU result files (default: results/)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=config.RESULTS_TEX_PATH,
        help="file to write (default: docs/paper/midterm/generated/results.tex)",
    )
    args = parser.parse_args(argv)
    check_only: bool = args.check
    results_dir: Path = args.results_dir
    path: Path = args.out
    if (
        results_dir.resolve() != config.RESULTS_DIR.resolve()
        and path.resolve().is_relative_to(config.PAPER_DIR)
    ):
        print(
            f"error: {shown_path(path)} belongs to the paper and is written only "
            "from results/; with --results-dir, give --out outside docs/paper/midterm/",
            file=sys.stderr,
        )
        return 2
    print(f"GPU result files: {shown_path(results_dir)}")
    definitions, notes = build(load_inputs(), load_sources(results_dir))
    for note in notes:
        print(f"  {note}")
    rendered = definitions.render()
    if check_only:
        check(definitions, rendered, path)
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(rendered, encoding="utf-8")
    print(f"wrote {len(definitions.keys())} keys to {shown_path(path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
