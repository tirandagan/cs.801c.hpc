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
import csv
import json
import math
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

from . import config, gpu_keys, quantize
from . import offline_tables as tables
from . import study_window_rule as window_rule
from .analyze import (
    Ratio,
    h8_combined,
    h8a_verdict,
    h8b_verdict,
    h8c_verdict,
    scope_times,
    wilson_interval,
)
from .c4_results import (
    ARM_TAGS,
    H12,
    N_TAGS,
    SCAN_TAGS,
    ArmTime,
    arm_phase_median,
    arm_time,
    calibration_median,
    h11,
    h12,
    h14,
    load_c4_truth,
    part_one,
    part_one_speedup,
    place,
    read_hardware,
    real_speedup,
)
from .index_times import EffortTime, effort_times, matched_effort, null_call_us
from .load_results import (
    C4Run,
    IndexTiming,
    RealRun,
    Run,
    Sources,
    judging_c4,
    judging_index_timing,
    load_sources,
)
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

# What each arm of job C4's real-data part keeps in GPU memory, in bytes per corpus
# row: the 8-bit codes, the fp32 vectors, or both (src/main.cpp, the --impl list).
REAL_GPU_BYTES_PER_ROW: Final[Mapping[str, int]] = {
    "two_stage": config.DIMS,
    "two_stage_gpu": config.DIMS,
    "two_stage_gpu_res": config.DIMS + FP32_BYTES_PER_VECTOR,
    "gpu_warp_topk": FP32_BYTES_PER_VECTOR,
}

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
        # Task 013: the fetch that would have been exact for every query with no
        # certificate (rows in coarse order down to the last member of the top K).
        needed = inputs.per_query.where(
            family=tables.code_family(bits), bits=bits, k=config.TOP_K
        ).numbers("w_needed")
        out.add(f"red.b{bits}.wneeded", tex_count(max(needed)))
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
    # Task 013, Phase 4: the same count as a share of the queries, for the abstract.
    out.add(
        "ann.hnsw.max.missshare",
        tex_percent(top.number("miss_queries_tol") / top.number("queries"), 1),
    )
    out.add("ann.hnsw.max.ndis", tex_median(top.number("vectors_read_median")))
    # Task 013: build A at every search effort of the grid, for the accuracy table.
    for effort in config.ANN_HNSW_EF_SEARCH:
        row = hnsw["A"].one(effort=effort)
        prefix = f"ann.grid.ef{effort}"
        out.add(f"{prefix}.recall", tex_fixed(row.number("recall_tol"), 3))
        out.add(f"{prefix}.missq", tex_count(row.number("miss_queries_tol")))
        out.add(f"{prefix}.read", tex_median(row.number("vectors_read_median")))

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
    # Task 013: the index table is read from the job that timed the index.
    out.add(f"{tag}.recall", tex_fixed(effort.recall, 3))
    out.add(f"{tag}.read", tex_median(effort.vectors_read))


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


def add_alt_time_keys(
    out: Definitions, other: IndexTiming, judging: Sequence[EffortTime]
) -> list[str]:
    """ann.time.alt.*: the index run that does not judge H8 (c), reported beside
    the one that does with the difference (the rule of 2026-10-27, 22:50). Each
    effort's median, and its relative difference from the judging run's."""
    out.add("ann.time.alt.place.s", INDEX_TIME_PLACE[other.kind])
    out.add("ann.time.alt.host", other.text("hostname").translate(TEX_SPECIALS))
    by_effort = {(e.family, e.effort): e for e in judging}
    differences: list[float] = []
    for effort in effort_times(other):
        letter = "ef" if effort.family == "hnsw" else "np"
        prefix = f"ann.time.alt.{letter}{effort.effort}"
        out.add(f"{prefix}.ms", tex_ms(effort.median_ms))
        base = by_effort.get((effort.family, effort.effort))
        if base is None:
            continue
        change = effort.median_ms / base.median_ms - 1.0
        out.add(f"{prefix}.diff", rf"\ensuremath{{{100.0 * change:+.1f}}}\%")
        if effort.family == "hnsw":
            differences.append(change)
    if not differences:
        return [f"ann.time.alt.*: {other.path.name} shares no efSearch with the judge"]
    for key, value in (("min", min(differences)), ("max", max(differences))):
        out.add(
            f"ann.time.alt.hnsw.diff{key}", rf"\ensuremath{{{100.0 * value:+.1f}}}\%"
        )
    return [
        f"ann.time.alt.* from {other.path.name}: HNSW medians "
        f"{100.0 * min(differences):+.1f}% to {100.0 * max(differences):+.1f}% "
        "against the judging run"
    ]


def add_agreement_keys(
    out: Definitions, inputs: Inputs, efforts: Sequence[EffortTime]
) -> list[str]:
    """ann.time.agree.*: does the job that timed the HNSW index count the same
    misses, and read the same number of vectors, as the registered laptop study
    of build A at every efSearch the two share? (Task 013: the paper takes its
    index table from the timed job and says how it relates to the study.)"""
    if inputs.ann is None:
        return ["ann.time.agree.* left out: the laptop study's summary is missing"]
    study = inputs.ann.where(family="hnsw", build="A")
    timed = {e.effort: e for e in efforts if e.family == "hnsw"}
    studied = sorted(round(e) for e in study.numbers("effort"))
    shared = [effort for effort in studied if effort in timed]
    if not shared:
        return ["ann.time.agree.* left out: no efSearch shared with the laptop study"]
    differing = 0
    for effort in shared:
        row, job = study.one(effort=effort), timed[effort]
        same_misses = round(row.number("miss_queries_tol")) == job.miss_queries
        same_read = row.number("vectors_read_median") == job.vectors_read
        differing += not (same_misses and same_read)
    out.add("ann.time.agree.settings", tex_count(len(shared)))
    out.add("ann.time.agree.differing", tex_count(differing))
    if differing:
        sentence = f"different counts at {differing} of the settings the two share"
    else:
        sentence = (
            "the same misses and the same vectors read at every setting the two share"
        )
    out.add("ann.time.agree.s", sentence)
    return [
        f"index accuracy, timed job against the laptop study: {len(shared)} shared "
        f"efSearch, {differing} differ"
    ]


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
    # Build times, context only: paid once before any query, never timed per query.
    families = run.sidecar.get("families")
    if isinstance(families, dict):
        for family, fields in families.items():
            seconds = (
                fields.get("build_seconds_context_only")
                if isinstance(fields, dict)
                else None
            )
            if isinstance(seconds, (int, float)):
                out.add(f"ann.time.{family}.build.s", tex_significant(seconds, 3))
    for effort in efforts:
        add_effort_keys(out, effort)
    notes += add_agreement_keys(out, inputs, efforts)
    if judged.other is not None:
        notes += add_alt_time_keys(out, judged.other, efforts)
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


# --- Job C4: selection on the device (H11, H12, H14; spec v4 section 17) -----------
C4_PHASE_TAGS: Final[Mapping[str, str]] = {
    "h2d_ms": "h2d",  # device arms: the query upload
    "kernel1_ms": "scan",
    "kernel2_ms": "select",  # device arms: the selection span
    "d2h_ms": "d2h",  # frozen two_stage: the N coarse scores back
    "select_ms": "host",  # frozen: host selection; device arms: prescale, final top K
    "gather_ms": "gather",
    "h2d2_ms": "h2d2",
    "rescore_ms": "rescore",
    "d2h2_ms": "d2h2",
}


def tex_ms(value: float) -> str:
    return tex_significant(value, 3)


LOG_PREPARATION: Final = re.compile(
    r"^real: .* loaded in ([0-9.]+) s\nencode: .* ([0-9.]+) s$", re.MULTILINE
)
# Queries served from one copy of the codes, for the amortized time per query.
COLD_AMORTIZED: Final = (1, 10, 100, 1_000)


def tex_times(ratio: float) -> str:
    """A multiple at two significant digits, whole from 100 up: 0.21, 2.5, 16, 195."""
    return tex_count(round(ratio)) if ratio >= 100.0 else tex_significant(ratio, 2)


def add_verdict(out: Definitions, prefix: str, verdict: str) -> None:
    cell, sentence = h8_words(verdict)
    out.add(f"{prefix}.verdict", cell)
    out.add(f"{prefix}.verdict.s", sentence)


def add_ratio(out: Definitions, prefix: str, ratio: Ratio) -> None:
    out.add(f"{prefix}.ratio", tex_significant(ratio.value, 3))
    out.add(f"{prefix}.ratio.lo", tex_significant(ratio.lower, 3))
    out.add(f"{prefix}.ratio.hi", tex_significant(ratio.upper, 3))


def add_hardware_keys(out: Definitions, run: C4Run, notes: list[str]) -> None:
    out.add("hw.gpu", run.real.gpu_name.translate(TEX_SPECIALS))
    if run.log is None:
        notes.append(f"hw.* from the job log left out: no slurm-{run.real.job_id}.out")
    else:
        hw = read_hardware(run.log)
        if hw.sms is None or hw.peak_gbs is None or hw.l2_mib is None:
            notes.append(f"{run.log.name}: no 'gpu 0: sms=...' line; hw.sms etc. out")
        else:
            out.add("hw.sms", tex_count(hw.sms))
            out.add("hw.peakbw.gbs", tex_count(round(hw.peak_gbs)))
            out.add("hw.l2.mib", tex_median(hw.l2_mib))
        if hw.cpu is not None:
            out.add("hw.cpu", hw.cpu.translate(TEX_SPECIALS))
        if hw.partition is not None:
            out.add("hw.partition", hw.partition.translate(TEX_SPECIALS))
        if hw.pcie_gen is not None and hw.pcie_width is not None:
            out.add("hw.pcie.s", f"PCIe Gen {hw.pcie_gen} x{hw.pcie_width}")
    if run.calibration is None:
        notes.append(f"hw.* from calibration left out: no {run.stamp}_{run.kind}cal")
        return
    cal = run.calibration
    gbs = 1e-9
    out.add(
        "hw.readbw.gbs", tex_count(round(gbs * calibration_median(cal, "B_read_int8")))
    )
    out.add(
        "hw.readbw.fp32.gbs",
        tex_count(round(gbs * calibration_median(cal, "B_read_fp32"))),
    )
    out.add(
        "hw.h2d.gbs", tex_significant(gbs * calibration_median(cal, "B_h2d_1GiB"), 3)
    )
    out.add(
        "hw.d2h.gbs", tex_significant(gbs * calibration_median(cal, "B_d2h_1GiB"), 3)
    )
    out.add("hw.t0.us", tex_significant(1e3 * calibration_median(cal, "t0"), 3))


def add_part_one_keys(out: Definitions, run: Run) -> list[str]:
    """sel.*: every configuration of part 1, and H11 at 10^6."""
    for (tag, n), arm in part_one(run).items():
        prefix = f"sel.{tag}.{N_TAGS[n]}"
        out.add(f"{prefix}.ms", tex_ms(arm.time.median))
        out.add(f"{prefix}.lo", tex_ms(arm.time.lower))
        out.add(f"{prefix}.hi", tex_ms(arm.time.upper))
        if tag in SCAN_TAGS.values():
            # The one-time copy of the whole corpus (codes or fp32) to the GPU,
            # which the device pipelines pay once and not per query.
            out.add(f"{prefix}.h2d.ms", tex_ms(arm.phases["h2d_ms"]))
            continue
        for column, median in arm.phases.items():
            if median > 0.0:
                out.add(f"{prefix}.{C4_PHASE_TAGS[column]}.ms", tex_ms(median))
    for n in config.C4_PART1_NS:
        speedup = part_one_speedup(run, n)
        out.add(f"sel.speedup.{N_TAGS[n]}", tex_significant(speedup.value, 3))
        out.add(f"sel.speedup.{N_TAGS[n]}.lo", tex_significant(speedup.lower, 3))
        out.add(f"sel.speedup.{N_TAGS[n]}.hi", tex_significant(speedup.upper, 3))
    result = h11(run)
    out.add("sel.h11a.ms", tex_ms(result.kernel2.median))
    out.add("sel.h11a.lo", tex_ms(result.kernel2.lower))
    out.add("sel.h11a.hi", tex_ms(result.kernel2.upper))
    out.add("sel.h11a.threshold", tex_significant(config.C4_H11_SELECT_MS, 1))
    add_verdict(out, "sel.h11a", result.a)
    add_ratio(out, "sel.h11b", result.scan_ratio)
    out.add("sel.h11b.threshold", tex_significant(config.C4_H11_SCAN_FACTOR, 2))
    add_verdict(out, "sel.h11b", result.b)
    add_ratio(out, "sel.h11c", result.speedup)
    out.add("sel.h11c.threshold", tex_count(config.C4_H11_SPEEDUP))
    add_verdict(out, "sel.h11c", result.c)
    return [
        f"H11 (a): selection {result.kernel2.median:.4f} ms "
        f"[{result.kernel2.lower:.4f}, {result.kernel2.upper:.4f}] -> {result.a}",
        f"H11 (b): whole query / int8 scan {result.scan_ratio.value:.3f} "
        f"[{result.scan_ratio.lower:.3f}, {result.scan_ratio.upper:.3f}] -> {result.b}",
        f"H11 (c): frozen / device {result.speedup.value:.2f} "
        f"[{result.speedup.lower:.2f}, {result.speedup.upper:.2f}] -> {result.c}",
    ]


def add_read_rate_keys(out: Definitions, run: C4Run) -> None:
    """scan8.readrate.*: the rate at which the 8-bit scan kernel read its codes at
    10^6 rows in part 1, to the nearest 10 GB/s, and its share of the read bandwidth
    the same job calibrated (Task 013: the kernel was not profiled)."""
    if run.synthetic is None:
        return
    n = config.C4_H11_N
    scan = part_one(run.synthetic)[("scan8", n)]
    rate = n * config.DIMS / (1e-3 * scan.time.median)  # bytes per second
    out.add("scan8.readrate.gbs", tex_count(round(1e-9 * rate, -1)))
    if run.calibration is not None:
        calibrated = calibration_median(run.calibration, "B_read_int8")
        out.add("scan8.readrate.share", tex_percent(rate / calibrated, 0))


def add_h12_keys(out: Definitions, result: H12, judging: str | None) -> list[str]:
    """real.h12.* and, for the judging run, each arm's exact and unstable queries."""
    add_verdict(out, "real.h12", result.verdict)
    out.add("real.h12.bound", tex_percent(result.bound, 1))
    out.add("real.h12.runs", tex_count(result.runs))
    if result.agree is None:
        out.add("real.h12.agree.s", "one run completed")
    elif result.agree:
        out.add(
            "real.h12.agree.s", "the two runs returned the same rows for every query"
        )
    else:
        out.add("real.h12.differing", tex_count(result.differing))
        out.add(
            "real.h12.agree.s",
            f"the two runs answered {tex_count(result.differing)} queries differently",
        )
    if judging is not None:
        for check in result.arms:
            if check.run == judging:
                tag = ARM_TAGS[check.impl]
                out.add(f"real.{tag}.exactq", tex_count(check.exact))
                out.add(f"real.{tag}.unstable", tex_count(check.unstable))
                # Task 013: the comparison table counts wrong answers for every method.
                out.add(f"real.{tag}.wrongq", tex_count(check.queries - check.exact))
    notes = [f"H12 over {result.runs} run(s) -> {result.verdict}"]
    for check in result.arms:
        if check.impl in config.C4_H12_IMPLS and not check.passed:
            notes.append(
                f"H12: {check.run} {check.impl}: {check.exact}/{check.queries} exact, "
                f"{check.unstable} unstable, {check.hash_mismatches} hash mismatches, "
                f"{check.violations} rows with violations"
            )
    if result.agree is False:
        notes.append(f"H12: the two runs differ on {result.differing} (arm, query)")
    return notes


def add_part_two_keys(out: Definitions, real: RealRun) -> dict[str, ArmTime]:
    """real.*: each arm's whole-query time over every query and repetition."""
    arms = {impl: arm_time(real, impl) for impl in config.C4_REAL_IMPLS}
    first = next(iter(arms.values()))
    out.add("real.queries", tex_count(first.queries))
    out.add("real.reps", tex_count(first.rows // first.queries))
    out.add("real.rows", tex_count(real.n))
    for impl, arm in arms.items():
        tag = f"real.{ARM_TAGS[impl]}"
        out.add(f"{tag}.ms", tex_ms(arm.median_ms))
        out.add(f"{tag}.lo", tex_ms(arm.lower_ms))
        out.add(f"{tag}.hi", tex_ms(arm.upper_ms))
        out.add(f"{tag}.min", tex_ms(arm.min_ms))
        out.add(f"{tag}.p99", tex_ms(arm.p99_query_ms))
        if impl in config.C4_CAPACITY_IMPLS:
            out.add(f"{tag}.fallbacks", tex_count(arm.fallbacks))
        if impl != "gpu_warp_topk":
            out.add(f"{tag}.wmax", tex_count(arm.window_max))
            out.add(f"{tag}.wmed", tex_median(arm.window_median))
        # Task 013: what the arm holds on the GPU, its scan, and its second pass.
        held = 1e-9 * real.n * REAL_GPU_BYTES_PER_ROW[impl]
        out.add(f"{tag}.gpu.gb", tex_significant(held, 3))
        out.add(f"{tag}.scan.ms", tex_ms(arm_phase_median(real, impl, "kernel1_ms")))
        rescore = arm_phase_median(real, impl, "rescore_ms")
        if rescore > 0.0:
            out.add(f"{tag}.rescore.ms", tex_significant(rescore, 2))
        # The selection: one host thread in two_stage (select_ms), the selection
        # span on the GPU in the others (kernel2_ms; their select_ms holds the
        # host's prescale and final pick, not the selection).
        column = "select_ms" if impl == "two_stage" else "kernel2_ms"
        out.add(f"{tag}.select.ms", tex_ms(arm_phase_median(real, impl, column)))
    speedup = real_speedup(arms["two_stage"], arms["two_stage_gpu_res"])
    out.add("real.speedup", tex_significant(speedup.value, 3))
    out.add("real.speedup.lo", tex_significant(speedup.lower, 3))
    out.add("real.speedup.hi", tex_significant(speedup.upper, 3))
    return arms


def add_h14_keys(
    out: Definitions, arms: Mapping[str, ArmTime], index: IndexTiming | None
) -> list[str]:
    """cmp.*: H14 against the HNSW run that judges H8 (c)."""
    gpu = arms["two_stage_gpu_res"]
    out.add("cmp.tgpu.ms", tex_ms(gpu.median_ms))
    out.add("cmp.tgpu.lo", tex_ms(gpu.lower_ms))
    out.add("cmp.tgpu.hi", tex_ms(gpu.upper_ms))
    out.add("cmp.h14a.threshold", tex_percent(config.C4_H14_MISS_SHARE, 0))
    out.add("cmp.h14b.threshold", tex_count(config.C4_H14_FACTOR))
    out.add("cmp.h14b.ef", tex_count(config.C4_H14_EF_SEARCH))
    if index is None:
        add_verdict(out, "cmp.h14a", "not tested")
        add_verdict(out, "cmp.h14b", "not tested")
        return ["H14: not tested (no C3 or C3b run)"]
    result = h14(gpu, index)
    notes: list[str] = []
    if result.matched is None:
        notes.append(
            f"H14 (a): not tested (every efSearch is slower than {gpu.median_ms})"
        )
    else:
        m = result.matched
        lower, upper = wilson_interval(m.miss_queries, m.queries)
        out.add("cmp.h14a.ef", tex_count(m.effort))
        out.add("cmp.h14a.ms", tex_ms(m.median_ms))
        out.add("cmp.h14a.missq", tex_count(m.miss_queries))
        out.add("cmp.h14a.missshare", tex_percent(m.miss_share, 1))
        out.add("cmp.h14a.missshare.lo", tex_percent(lower, 1))
        out.add("cmp.h14a.missshare.hi", tex_percent(upper, 1))
        notes.append(
            f"H14 (a): efSearch {m.effort} ({m.median_ms:.3f} ms <= "
            f"{gpu.median_ms:.3f} ms), {m.miss_queries} of {m.queries} miss -> "
            f"{result.a}"
        )
    add_verdict(out, "cmp.h14a", result.a)
    if result.best is None or result.ratio is None:
        notes.append(f"H14 (b): not tested (no efSearch {config.C4_H14_EF_SEARCH})")
    else:
        out.add("cmp.h14b.hnsw.ms", tex_ms(result.best.median_ms))
        out.add("cmp.h14b.missshare", tex_percent(result.best.miss_share, 1))
        add_ratio(out, "cmp.h14b", result.ratio)
        notes.append(
            f"H14 (b): HNSW efSearch {result.best.effort} {result.best.median_ms:.3f} "
            f"ms / T_gpu {gpu.median_ms:.4f} ms = {result.ratio.value:.1f} "
            f"[{result.ratio.lower:.1f}, {result.ratio.upper:.1f}] -> {result.b}"
        )
    add_verdict(out, "cmp.h14b", result.b)
    # Reported beside H14, no threshold: the other two device arms, and IVF.
    efforts = effort_times(index)
    for impl in ("two_stage_gpu", "gpu_warp_topk"):
        tag = f"cmp.{ARM_TAGS[impl]}"
        arm = arms[impl]
        fits = matched_effort(efforts, "hnsw", arm.median_ms)
        if fits is not None:
            out.add(f"{tag}.ef", tex_count(fits.effort))
            out.add(f"{tag}.missshare", tex_percent(fits.miss_share, 1))
            # Task 013: the comparison table's row at this setting, and IVF's.
            out.add(f"{tag}.ef.ms", tex_ms(fits.median_ms))
            out.add(f"{tag}.ef.missq", tex_count(fits.miss_queries))
        probes = matched_effort(efforts, "ivf", arm.median_ms)
        if probes is not None:
            out.add(f"{tag}.np", tex_count(probes.effort))
            out.add(f"{tag}.np.ms", tex_ms(probes.median_ms))
            out.add(f"{tag}.np.missq", tex_count(probes.miss_queries))
        if result.best is not None:
            out.add(
                f"{tag}.ratio",
                tex_significant(result.best.median_ms / arm.median_ms, 3),
            )
    if result.ivf is not None:
        out.add("cmp.ivf.np", tex_count(result.ivf.effort))
        out.add("cmp.ivf.missshare", tex_percent(result.ivf.miss_share, 1))
    # Reported beside H14, no threshold (results-5's top axis and callouts): every
    # index setting's time as a multiple of T_gpu; the first efSearch under 10%
    # wrong; the fewest wrong answers of any setting no slower than T_gpu.
    for effort in efforts:
        letter = "ef" if effort.family == "hnsw" else "np"
        out.add(
            f"cmp.{letter}{effort.effort}.ratio",
            tex_times(effort.median_ms / gpu.median_ms),
        )
    under = min(
        (e for e in efforts if e.family == "hnsw" and e.miss_share < 0.10),
        key=lambda e: e.effort,
        default=None,
    )
    if under is not None:
        out.add("cmp.u10.ef", tex_count(under.effort))
        out.add("cmp.u10.ms", tex_ms(under.median_ms))
        out.add("cmp.u10.missq", tex_count(under.miss_queries))
        out.add("cmp.u10.missshare", tex_percent(under.miss_share, 1))
        out.add("cmp.u10.ratio", tex_times(under.median_ms / gpu.median_ms))
    faster = [e.miss_share for e in efforts if e.median_ms <= gpu.median_ms]
    if faster:
        out.add("cmp.faster.missshare", tex_percent(min(faster), 1))
    return notes


def add_cold_keys(
    out: Definitions,
    arms: Mapping[str, ArmTime],
    copy_ms: float,
    index: IndexTiming | None,
) -> list[str]:
    """cmp.cold.*: a query that first copies the 8-bit codes to the GPU, reported
    beside H14 with no threshold. The codes' copy is C4 part 1's measured h2d_ms
    of the int8 scan at 10^6 rows (same job, same GPU); the query after it is the
    variant that keeps the fp32 rows in host memory (two_stage_gpu), so nothing
    else is copied first. Amortized over Q queries, the copy adds copy_ms / Q."""
    warm = arms["two_stage_gpu"].median_ms
    cold = copy_ms + warm
    reference = arms["two_stage_gpu_res"].median_ms
    out.add("cmp.cold.copy.ms", tex_ms(copy_ms))
    out.add("cmp.cold.warm.ms", tex_ms(warm))
    out.add("cmp.cold.ms", tex_ms(cold))
    out.add("cmp.cold.ratio", tex_times(cold / reference))
    for queries in COLD_AMORTIZED:
        out.add(f"cmp.cold.q{queries}.ms", tex_ms(warm + copy_ms / queries))
    notes = [f"cold query: copy {copy_ms:.2f} ms + warm {warm:.3f} ms = {cold:.2f} ms"]
    if index is None:
        return notes
    efforts = [e for e in effort_times(index) if e.family == "hnsw"]
    # The fewest queries on one load for which the amortized time is at most an
    # HNSW setting's: copy / Q + warm <= t, so Q >= copy / (t - warm).
    under = min(
        (e for e in efforts if e.miss_share < 0.10),
        key=lambda e: e.effort,
        default=None,
    )
    for tag, effort in (("u10", under), ("best", max(efforts, key=lambda e: e.effort))):
        if effort is None or effort.median_ms <= warm:
            continue
        queries = math.ceil(copy_ms / (effort.median_ms - warm))
        out.add(f"cmp.cold.even.{tag}.q", tex_count(queries))
        notes.append(
            f"cold query: {queries} queries on one load match HNSW efSearch "
            f"{effort.effort} ({effort.median_ms:.2f} ms)"
        )
    return notes


def add_c4_keys(out: Definitions, results_dir: Path) -> list[str]:
    """Job C4's keys from the runs the registered rule names (predictions file,
    section 9, 2026-10-28); none while no run exists."""
    judged = judging_c4(results_dir)
    notes = list(judged.notes)
    if not judged.runs:
        return [*notes, f"c4/hw/sel/real/cmp keys left out: {judged.reason}"]
    truth, corpus_rows = load_c4_truth()
    run = judged.run
    checked = h12(judged.runs, truth, corpus_rows)
    if checked is None:
        notes.append("real.h12.* left out: no C4 run has completed")
    else:
        notes += add_h12_keys(out, checked, None if run is None else run.label)
    if run is None:
        return [*notes, f"C4 timing keys left out: {judged.reason}"]
    notes.append(
        f"C4's timing clauses are read from {run.label} {run.stamp}: {judged.reason}"
        + ("; PRELIMINARY until the cutoff" if judged.preliminary else "")
    )
    if not judged.by_cutoff:
        notes.append(
            f"WARNING: {run.label} completed after 2026-10-30 12:00 EDT: by section "
            "9, H11, H12 and H14 are 'not tested' in the IWBDR-6 paper (the final "
            "may use the run)"
        )
    if run.real.git_commit.endswith("-dirty") or run.real.job_id == "none":
        notes.append(f"WARNING: {run.real.path.name} is not a committed SLURM run")
    if run.synthetic is None:
        raise ValueError(f"{run.label} is complete yet has no part 1")
    out.add("c4.run", run.label)
    out.add("c4.place.s", place(run))
    out.add(
        "c4.cutoff.s",
        "completed within the registered cutoff"
        if judged.by_cutoff
        else "completed after the registered cutoff",
    )
    out.add("c4.host", run.real.hostname.translate(TEX_SPECIALS))
    out.add("c4.commit", run.real.git_commit.translate(TEX_SPECIALS))
    if run.log is not None:
        # One-time preparation, context only: the binary's own lines for reading the
        # corpus into pinned host memory and encoding it; the last pair is part 2's.
        found = LOG_PREPARATION.findall(run.log.read_text(encoding="utf-8"))
        if found:
            loaded, encoded = found[-1]
            out.add("real.load.s", tex_significant(float(loaded), 2))
            out.add("real.encode.s", tex_significant(float(encoded), 2))
    add_hardware_keys(out, run, notes)
    notes += add_part_one_keys(out, run.synthetic)
    add_read_rate_keys(out, run)
    arms = add_part_two_keys(out, run.real)
    index = judging_index_timing(results_dir)
    if index.run is not None:
        notes.append(
            f"H14 reads HNSW from {index.run.path.name} ({index.reason})"
            + ("; PRELIMINARY" if index.preliminary else "")
        )
    notes += add_h14_keys(out, arms, index.run)
    copy_ms = part_one(run.synthetic)[("scan8", config.C4_H11_N)].phases["h2d_ms"]
    notes += add_cold_keys(out, arms, copy_ms, index.run)
    return notes


def add_rule_keys(out: Definitions) -> list[str]:
    """H10 and the window rule (Task 011 WP-A) from the offline summaries."""
    sizes = [
        n for n in config.OFFLINE_CORPUS_ROWS if window_rule.summary_path(n).exists()
    ]
    largest = config.OFFLINE_CORPUS_ROWS[-1]
    if largest not in sizes:
        return [
            "rule.* keys left out: no window rule summary at 10^6 "
            "(python -m analysis.study_window_rule --rows 1000000)"
        ]
    worst = (0.0, 0, 0)  # (W_cert / K, W_cert, N) of the widest query at K = 10
    for n in sizes:
        summary = window_rule.read_summary(n)
        tag = f"n1e{round(math.log10(n))}"
        for k in config.WINDOW_RULE_KS:
            got = {
                column: window_rule.summary_value(summary, "global", k, column)
                for column in (
                    "ratio_median", "ratio_max", "w_cert_median", "w_cert_max",
                    "model_within_factor",
                )
            }  # fmt: skip
            prefix = f"rule.{tag}.k{k}"
            out.add(f"{prefix}.ratio", tex_fixed(got["ratio_median"], 2))
            out.add(f"{prefix}.ratiomax", tex_significant(got["ratio_max"], 3))
            out.add(f"{prefix}.wmed", tex_median(got["w_cert_median"]))
            out.add(f"{prefix}.wmax", tex_count(got["w_cert_max"]))
            out.add(f"{prefix}.model", tex_percent(got["model_within_factor"], 1))
            if k == 10 and got["ratio_max"] > worst[0]:
                worst = (got["ratio_max"], round(got["w_cert_max"]), n)
    # Task 013: the range over K of the median rows per requested answer at 10^6.
    per_answer = [
        window_rule.summary_value(
            window_rule.read_summary(largest), "global", k, "ratio_median"
        )
        for k in config.WINDOW_RULE_KS
    ]
    out.add("rule.n1e6.ratio.min", tex_fixed(min(per_answer), 1))
    out.add("rule.n1e6.ratio.max", tex_fixed(max(per_answer), 1))
    out.add("rule.k.min", tex_count(min(config.WINDOW_RULE_KS)))
    out.add("rule.k.max", tex_count(max(config.WINDOW_RULE_KS)))
    out.add("rule.worst.k10.ratio", tex_significant(worst[0], 3))
    out.add("rule.worst.k10.rows", tex_count(worst[1]))
    out.add("rule.worst.k10.n", tex_count(worst[2]))

    summary = window_rule.read_summary(largest)
    queries = round(window_rule.summary_value(summary, "global", 10, "queries"))
    for column, key in (("capacity_0", "zero"), ("capacity_0.01", "p1")):
        capacity = window_rule.summary_value(summary, "global", 10, column)
        out.add(f"rule.cap.k10.{key}", tex_count(capacity))
    out.add("rule.cap.bound", tex_percent(3.0 / queries, 1))
    out.add("rule.queries", tex_count(queries))

    result = window_rule.h10(summary)
    out.add("rule.h10a.spread", tex_percent(config.WINDOW_RULE_H10_SPREAD, 0))
    for k in config.WINDOW_RULE_H10_KS:
        out.add(
            f"rule.h10a.k{k}.change",
            rf"\ensuremath{{{100.0 * result.change(k):+.1f}}}\%",
        )
    out.add("rule.h10a.verdict", tex_verdict(result.holds_a))
    out.add("rule.h10a.verdict.s", tex_verdict_sentence(result.holds_a))
    out.add("rule.h10b.factor", tex_count(config.WINDOW_RULE_H10_FACTOR))
    out.add("rule.h10b.threshold", tex_percent(config.WINDOW_RULE_H10_SHARE, 0))
    out.add("rule.h10b.share", tex_percent(result.share, 1))
    out.add("rule.h10b.verdict", tex_verdict(result.holds_b))
    out.add("rule.h10b.verdict.s", tex_verdict_sentence(result.holds_b))
    return [
        f"H10 from {', '.join(f'{n:,}' for n in sizes)} rows: (a) "
        f"{'holds' if result.holds_a else 'refuted'}, (b) "
        f"{'holds' if result.holds_b else 'refuted'} ({result.share:.1%} within "
        f"a factor of {config.WINDOW_RULE_H10_FACTOR:g})"
    ]


def add_fetch_keys(out: Definitions) -> list[str]:
    """fetch.*: fixed fetch sizes beside the certified window (Task 013), from the
    recorded per-query file of the window rule at 10^6. For each K: the queries
    whose exact top K lies in the first K, 1.1 K and 1.2 K rows by coarse score,
    the largest fetch any query needed, and the queries the certificate covers."""
    largest = config.OFFLINE_CORPUS_ROWS[-1]
    path = window_rule.per_query_path(largest)
    if not path.exists():
        return [f"fetch.* keys left out: no {shown_path(path)}"]
    per_query = window_rule.read_per_query(largest)
    tag = SIZE_TAGS[largest]
    shown: list[str] = []
    for k in config.WINDOW_RULE_KS:
        got = window_rule.fixed_fetch(per_query, "global", k)
        prefix = f"fetch.{tag}.k{k}"
        for tenths in config.FIXED_FETCH_TENTHS:
            out.add(f"{prefix}.f{tenths}", tex_count(got.exact[tenths]))
            out.add(f"{prefix}.f{tenths}.rows", tex_count(got.rows[tenths]))
        out.add(f"{prefix}.needed", tex_count(got.needed_max))
        out.add(f"{prefix}.certok", tex_count(got.certified))
        counts = "/".join(str(got.exact[t]) for t in config.FIXED_FETCH_TENTHS)
        shown.append(f"K={k}: {counts}, needed {got.needed_max}")
    return [
        f"fetch.* from {shown_path(path)} (exact at K, 1.1 K, 1.2 K rows of "
        f"{got.queries} queries): " + "; ".join(shown)
    ]


def add_rows_keys(out: Definitions, gpu: Sources) -> list[str]:
    """rows.*: what results-8 (time against rows) shows, as ratios of medians.
    The 16-thread host scan is C1 run A's (no top 10 timed); our whole query is
    C4 part 1's two_stage_gpu_res (top 10 included). The two ran on different
    H100s (C1 on SXM, C4 on NVL) with the same host processor model, which the
    text says beside these ratios."""
    judged = judging_c4(gpu.results_dir)
    if gpu.c1_a is None or judged.run is None or judged.run.synthetic is None:
        return ["rows.* keys left out: C1 run A or a judging C4 run is missing"]
    parts = part_one(judged.run.synthetic)
    threads = config.CPU_BASELINE_THREADS
    for n in config.C4_PART1_NS:
        tag = N_TAGS[n]
        query = parts[("res", n)]
        cpu = gpu.c1_a.find("cpu_simd_omp", "int8", n, threads=threads)
        if cpu is not None:
            host = float(np.median(scope_times(cpu, "kernel")))
            out.add(f"rows.cpu.over.query.{tag}", tex_times(host / query.time.median))
        scan = query.phases["kernel1_ms"]
        out.add(f"rows.scanshare.{tag}", tex_percent(scan / query.time.median, 0))
        # Task 013: the same share for the pipeline the camera-ready leads with.
        lead = parts[("pcie", n)]
        out.add(
            f"rows.pcie.scanshare.{tag}",
            tex_percent(lead.phases["kernel1_ms"] / lead.time.median, 0),
        )
    for fmt in config.FORMATS:
        cpu = gpu.c1_a.find("cpu_simd_omp", fmt, config.C4_H11_N, threads=threads)
        warp = gpu.c1_a.find("gpu_warp", fmt, config.C4_H11_N)
        if cpu is None or warp is None:
            continue
        ratio = float(np.median(scope_times(cpu, "kernel"))) / float(
            np.median(scope_times(warp, "resident"))
        )
        out.add(f"rows.scan.cpu.over.gpu.{fmt}.n1e6", tex_times(ratio))
    return []


def add_window_check_keys(out: Definitions) -> list[str]:
    """ann.wcheck.*: the follow-up check of H8 (research note of 2026-10-27).
    HNSW's top W candidates at efSearch 40 rescored at full precision: how many
    queries keep HNSW's own top 10, and how many still miss. A window wider than
    efSearch makes FAISS search wider (ef_effective), which is the only way the
    misses fall."""
    path = config.WINDOW_CHECK_SUMMARY
    if not path.exists():
        return [f"ann.wcheck.* keys left out: no {shown_path(path)}"]
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        found = list(reader.fieldnames or [])
        missing = [c for c in config.WINDOW_CHECK_COLUMNS if c not in found]
        if missing:
            raise KeyError(
                f"{path}: missing columns {missing}; expected "
                f"{list(config.WINDOW_CHECK_COLUMNS)}, found {found}"
            )
        rows = {(int(row["ef_search"]), int(row["window"])): row for row in reader}
    meta = json.loads(config.WINDOW_CHECK_META.read_text(encoding="utf-8"))
    queries = meta.get("queries") if isinstance(meta, dict) else None
    if not isinstance(queries, int):
        raise KeyError(f"{config.WINDOW_CHECK_META}: no integer 'queries'")
    ef = config.WINDOW_CHECK_EF
    own = rows[(ef, min(w for e, w in rows if e == ef))]
    window = rows[(ef, config.WINDOW_CHECK_W)]
    wide = rows[(ef, config.WINDOW_CHECK_WIDE)]
    out.add("ann.wcheck.ef", tex_count(ef))
    out.add("ann.wcheck.queries", tex_count(queries))
    out.add("ann.wcheck.default.missq", tex_count(int(own["miss_queries"])))
    out.add("ann.wcheck.w", tex_count(config.WINDOW_CHECK_W))
    out.add("ann.wcheck.same", tex_count(int(window["same_as_own"])))
    out.add("ann.wcheck.missq", tex_count(int(window["miss_queries"])))
    out.add("ann.wcheck.wide.w", tex_count(config.WINDOW_CHECK_WIDE))
    out.add("ann.wcheck.wide.efeff", tex_count(int(wide["ef_effective"])))
    out.add("ann.wcheck.wide.missq", tex_count(int(wide["miss_queries"])))
    out.add("ann.wcheck.wide.same", tex_count(int(wide["same_as_own"])))
    return [
        f"ann.wcheck.* from {shown_path(path)}: efSearch {ef}, top "
        f"{config.WINDOW_CHECK_W} rescored: {window['same_as_own']} of {queries} "
        "keep HNSW's top 10"
    ]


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
    notes += add_c4_keys(out, gpu.results_dir)
    notes += add_rule_keys(out)
    notes += add_fetch_keys(out)
    notes += gpu_keys.add_gpu_keys(out, gpu)
    notes += add_rows_keys(out, gpu)
    notes += add_window_check_keys(out)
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
