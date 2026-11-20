"""Draw the paper's data figures from the recorded results (Task 006, Phase 4).

Every figure is vector PDF at final size (one IEEEtran column, 3.5 in), styled
by analysis/benchmark.mplstyle alone, and written to docs/paper/midterm/figures/
as results-<n>-<slug>.pdf. A figure shows recorded values only: where a value
does not exist, nothing is drawn in its place.

From the offline study (results/offline/):
  results-2-window-vs-bits.pdf   certified and needed window against the
                                 bits per element of the code, at K = 10

From the GPU jobs, each drawn only when its results file is in results/:
  results-1-time-vs-n.pdf        gpu_warp's time against N in the three scopes
                                 and both formats (job C1: <stamp>_c1a, _c1b)
  results-3-shard-scaling.pdf    gpu_shard's scan time against the number of
                                 GPUs at a fixed total (job C2: <stamp>_c2)
  results-4-index-time.pdf       H8 (c): FAISS HNSW and IVF on one CPU core, time
                                 per query against the share of queries with a
                                 wrong top 10, beside the GPU's registered times
                                 (job C3 or its fallback C3b, by the registered rule)
  results-5-gpu-vs-index.pdf     H14: the same axes, with job C4's GPU arms measured
                                 on the same queries (their wrong share checked
                                 against the oracle) in place of the references
  results-6-phases.pdf           C4 part 1: the median phases of the frozen
                                 two_stage and the two device pipelines, stacked
  results-9-wrong-vs-time.pdf    results-5 redrawn for the camera-ready paper
                                 (Task 013): the hardware in every label, the
                                 pipeline with only the codes on the GPU as the
                                 lead mark, and no axis, band or table that ranks
                                 the GPU against the CPU core

A model line is drawn only from the calibration file of the job that wrote the
measurements beside it (<stamp>_c1cal, <stamp>_c2cal). Without that file the
measurements are drawn alone; no line is ever drawn from another job's
constants, from the literature or from a fit.

Usage, from the repository root:
    uv run --project analysis python -m analysis.plot_paper

``--results-dir DIR`` reads the GPU result files from another directory and
``--figures-dir DIR`` writes the figures somewhere else. The two go together:
the paper's figures are drawn only from results/.
"""

import argparse
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.font_manager import font_scalings
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import (
    FixedLocator,
    FuncFormatter,
    LogLocator,
    NullFormatter,
    NullLocator,
)
from matplotlib.transforms import (
    Bbox,
    ScaledTranslation,
    Transform,
    blended_transform_factory,
)
from matplotlib.typing import FillStyleType, LineStyleType

from . import config
from . import offline_tables as tables
from . import study_window_rule as window_rule
from .analyze import scope_times, summarize, wall_times
from .c4_results import (
    ArmTime,
    PartOneArm,
    arm_time,
    h12,
    load_c4_truth,
    part_one,
)
from .index_times import EffortTime, effort_times
from .load_results import (
    Block,
    Calibration,
    Run,
    Sources,
    judging_c4,
    judging_index_timing,
    load_sources,
)
from .predict_times import Constants, constants, model_ms

TIME_FIGURE: Final = "results-1-time-vs-n.pdf"
TIME_FIGURE_HEIGHT_IN: Final = 2.45
SHARD_FIGURE: Final = "results-3-shard-scaling.pdf"
SHARD_FIGURE_HEIGHT_IN: Final = 2.2
# Between the largest N of "re-rank depth" and the smallest of "exact search
# over a shard", halfway on a logarithmic axis.
REGIME_EDGE: Final = math.sqrt(config.RERANK_NS[-1] * config.SHARD_NS[0])
FORMAT_MARKERS: Final = {"fp32": "o", "int8": "s"}
MODEL_DASHES: Final = (0, (3.0, 1.6))
MODEL_LINEWIDTH: Final = 0.7
INTERVAL_LINEWIDTH: Final = 0.6
# The second run of C1 is drawn as a ring behind the first run's filled mark:
# where the two runs agree the ring sits around the mark.
FIRST_RUN_MARK_PT: Final = 2.6
SECOND_RUN_MARK_PT: Final = 4.6
AXIS_MARGIN: Final = 1.8  # factor of room beyond the extreme values, log axes
PLAIN_TICK_DECADES: Final = 2.5  # up to this span a log axis gets plain tick labels
WINDOW_FIGURE: Final = "results-2-window-vs-bits.pdf"
INDEX_TIME_FIGURE: Final = "results-4-index-time.pdf"
INDEX_TIME_FIGURE_HEIGHT_IN: Final = 2.7
INDEX_MARKERS: Final = {"hnsw": "o", "ivf": "s"}
INDEX_LABELS: Final = {
    "hnsw": "HNSW, FAISS, 1 CPU core",
    "ivf": "IVF-Flat, FAISS, 1 CPU core",
}
INDEX_NAMED_EFFORTS: Final = {"hnsw": (40, 640, 5_120), "ivf": (1, 128, 1_000)}
REFERENCE_MARK_PT: Final = 4.0
WINDOW_FIGURE_HEIGHT_IN: Final = 2.55
# The one production over-fetch factor the paper cites: rescore r K candidates.
OVERFETCH_FACTOR: Final = 8
# Horizontal placement inside one bits category (categories are 1 apart): the
# two quantities sit side by side, and the corpus sizes side by side within each.
QUANTITY_OFFSET: Final = 0.2
SIZE_STEP: Final = 0.125
POINTS_PER_INCH: Final = 72.0
# The window widths at K = 10 lie between K and the over-fetch reference.
Y_LIMITS: Final = (7.5, 125.0)
Y_MAJOR_TICKS: Final = (10, 20, 50, 100)
Y_MINOR_TICKS: Final = (8, 9, 30, 40, 60, 70, 80, 90)
NOTE_Y: Final = 8.6
# Legend rows above the axes, in points.
LEGEND_ROWS: Final = 2
LEGEND_ROW_PT: Final = 11.0
LEGEND_TOP_PT: Final = 2.0  # from the top edge of the page to the first row
LEGEND_GAP_PT: Final = 2.0  # between the last row and the layout below it


@dataclass(frozen=True, slots=True)
class Tokens:
    """Colour tokens of the style in force (analysis/benchmark.mplstyle)."""

    ink: str
    fp32: str
    reduced: str
    accent: str
    neutral: str
    surface: str


def style_tokens() -> Tokens:
    """Read the tokens from rcParams; the style file fixes the cycle's order."""
    cycle = [
        str(colour) for colour in plt.rcParams["axes.prop_cycle"].by_key()["color"]
    ]
    if len(cycle) != 4:
        raise ValueError(
            f"{config.STYLE_PATH}: expected the four-colour cycle fp32, reduced, "
            f"accent, neutral; found {cycle}"
        )
    fp32, reduced, accent, neutral = cycle
    return Tokens(
        ink=str(plt.rcParams["text.color"]),
        fp32=fp32,
        reduced=reduced,
        accent=accent,
        neutral=neutral,
        surface=str(plt.rcParams["axes.facecolor"]),
    )


@dataclass(frozen=True, slots=True)
class Fill:
    """How full a marker is drawn; the corpus size is encoded this way."""

    style: FillStyleType
    solid: bool  # False: the face takes the surface colour (an open marker)


# Smallest corpus first: open, half full, full. Readable without colour.
SIZE_FILLS: Final[tuple[Fill, ...]] = (
    Fill("full", solid=False),
    Fill("bottom", solid=True),
    Fill("full", solid=True),
)


def _marks(colour: str, marker: str, fill: Fill, tokens: Tokens) -> Line2D:
    """Markers without a line, for a series or for its legend entry."""
    return Line2D(
        [],
        [],
        linestyle="none",
        marker=marker,
        fillstyle=fill.style,
        color=colour,
        markeredgecolor=colour,
        markerfacecolor=colour if fill.solid else tokens.surface,
        markerfacecoloralt=tokens.surface,
        zorder=3,
    )


def _draw_series(
    ax: Axes,
    xs: Sequence[float],
    ys: Sequence[float],
    colour: str,
    marker: str,
    fill: Fill,
    tokens: Tokens,
) -> None:
    ax.plot(xs, ys, color=colour, linewidth=0.5, zorder=2)
    marks = _marks(colour, marker, fill, tokens)
    marks.set_data(xs, ys)
    ax.add_line(marks)


@dataclass(frozen=True, slots=True)
class WindowCurve:
    """Window widths of one corpus at one K, by bits per element."""

    corpus_rows: int
    bits: tuple[int, ...]
    w_99: tuple[float, ...]
    # None where no certificate exists: no bound at all (the 1-bit code), or a
    # certified window as wide as the corpus, which certifies nothing.
    w_cert: tuple[float | None, ...]


def window_curves(k: int) -> list[WindowCurve]:
    curves: list[WindowCurve] = []
    for nominal_rows, table in tables.window_chosen_summaries().items():
        corpus_rows = round(table.constant("corpus_rows"))
        per_query = tables.window_chosen_queries(nominal_rows)
        w_99: list[float] = []
        w_cert: list[float | None] = []
        for bits in tables.CODE_BITS:
            row = tables.code_row(table, bits, k)
            w_99.append(tables.w99_from_queries(per_query, bits, k))
            certified = row.number("w_cert_median")
            w_cert.append(certified if certified < corpus_rows else None)
        curves.append(
            WindowCurve(corpus_rows, tables.CODE_BITS, tuple(w_99), tuple(w_cert))
        )
    return curves


def first_certified_bits(curves: Sequence[WindowCurve]) -> int:
    """The narrowest code with a certificate, the same at every corpus size.

    The figure's note says that no narrower code has one, so the recorded
    tables must say exactly that: a certificate at this width and every wider
    one, none below, at every size.
    """
    firsts: set[int] = set()
    for curve in curves:
        certified = [
            b for b, w in zip(curve.bits, curve.w_cert, strict=True) if w is not None
        ]
        if not certified or certified != [b for b in curve.bits if b >= certified[0]]:
            raise ValueError(
                f"corpus of {curve.corpus_rows:,} rows: certificates at "
                f"{certified} bits do not form one range of widths"
            )
        firsts.add(certified[0])
    if len(firsts) != 1:
        raise ValueError(f"the narrowest certified code differs by corpus: {firsts}")
    return firsts.pop()


def plot_window_vs_bits(out_path: Path) -> Figure:
    """W_99 and median W_cert against bits per element, three corpus sizes."""
    plt.style.use(config.STYLE_PATH)
    tokens = style_tokens()
    k = config.TOP_K
    curves = window_curves(k)
    first_certified = first_certified_bits(curves)
    slot = {bits: float(i) for i, bits in enumerate(tables.CODE_BITS)}

    # The legend rows get a band of fixed height above the axes.
    height_pt = WINDOW_FIGURE_HEIGHT_IN * POINTS_PER_INCH
    band_pt = LEGEND_TOP_PT + LEGEND_ROWS * LEGEND_ROW_PT + LEGEND_GAP_PT
    fig = Figure(
        figsize=(config.COLUMN_WIDTH_IN, WINDOW_FIGURE_HEIGHT_IN),
        layout=ConstrainedLayoutEngine(rect=(0.0, 0.0, 1.0, 1.0 - band_pt / height_pt)),
    )
    ax = fig.add_subplot()

    # In each bits category: the needed window on the left, the certified
    # window on the right; within each, the corpus sizes from small to large.
    for index, (curve, fill) in enumerate(zip(curves, SIZE_FILLS, strict=True)):
        shift = (index - (len(curves) - 1) / 2) * SIZE_STEP
        needed_x = [slot[b] - QUANTITY_OFFSET + shift for b in curve.bits]
        _draw_series(ax, needed_x, curve.w_99, tokens.ink, "s", fill, tokens)
        certified = [
            (slot[b] + QUANTITY_OFFSET + shift, w)
            for b, w in zip(curve.bits, curve.w_cert, strict=True)
            if w is not None
        ]
        _draw_series(
            ax,
            [x for x, _ in certified],
            [w for _, w in certified],
            tokens.accent,
            "o",
            fill,
            tokens,
        )

    # The codes without a certificate: nothing is drawn for W_cert there, and
    # the band and its note say why the marks are absent.
    uncertified = [slot[b] for b in tables.CODE_BITS if b < first_certified]
    if not uncertified:
        raise ValueError("every code has a certificate; the figure's note is wrong")
    ax.axvspan(min(uncertified) - 0.5, max(uncertified) + 0.5, linewidth=0, zorder=0)
    ax.text(
        max(uncertified) + 0.5,
        NOTE_Y,
        f"no certificate below {first_certified} bits  ",
        ha="right",
        va="center",
        color=tokens.neutral,
        fontsize=7,
    )

    # The cited production practice: rescore r K candidates, with r = 8.
    reference = OVERFETCH_FACTOR * k
    ax.axhline(
        reference, color=tokens.neutral, linewidth=0.6, linestyle=(0, (4, 2)), zorder=1
    )
    ax.annotate(
        f"r = {OVERFETCH_FACTOR}",
        xy=(1.0, reference),
        xycoords=("axes fraction", "data"),
        xytext=(-1, 2),
        textcoords="offset points",
        ha="right",
        va="bottom",
        color=tokens.neutral,
        fontsize=7,
    )

    ax.set_yscale("log")
    ax.set_ylim(*Y_LIMITS)
    ax.yaxis.set_major_locator(FixedLocator(Y_MAJOR_TICKS))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.yaxis.set_minor_locator(FixedLocator(Y_MINOR_TICKS))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(axis="y", which="major")
    ax.set_xlim(-0.5, len(slot) - 0.5)
    ax.set_xticks(list(slot.values()), [str(bits) for bits in slot])
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Code width (bits per element)")
    ax.set_ylabel(f"Window width, K = {k} (candidates)")

    # Two legend rows in the band, left-aligned with the axes: what the two
    # marks are, then what the fill of a mark says.
    full = SIZE_FILLS[-1]
    left_of_axes = blended_transform_factory(ax.transAxes, fig.transFigure)

    def row(index: int) -> Transform:
        down = -(LEGEND_TOP_PT + index * LEGEND_ROW_PT) / POINTS_PER_INCH
        return left_of_axes + ScaledTranslation(0.0, down, fig.dpi_scale_trans)

    quantities = fig.legend(
        handles=[
            _marks(tokens.ink, "s", full, tokens),
            _marks(tokens.accent, "o", full, tokens),
        ],
        labels=["needed (99% of queries)", "certified (median query)"],
        handlelength=0.8,
        loc="upper left",
        bbox_to_anchor=(0.0, 1.0),
        bbox_transform=row(0),
        borderaxespad=0.0,
        ncols=2,
    )
    sizes = fig.legend(
        handles=[
            (
                _marks(tokens.ink, "s", fill, tokens),
                _marks(tokens.accent, "o", fill, tokens),
            )
            for fill in SIZE_FILLS
        ],
        labels=[f"{curve.corpus_rows:,} rows" for curve in curves],
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.4)},
        handlelength=2.2,
        loc="upper left",
        bbox_to_anchor=(0.0, 1.0),
        bbox_transform=row(1),
        borderaxespad=0.0,
        ncols=len(curves),
    )
    # The band is reserved above; the layout must not make room a second time.
    quantities.set_in_layout(False)
    sizes.set_in_layout(False)

    save(fig, out_path)
    return fig


# --- The figures of the GPU measurements -------------------------------------------
@dataclass(frozen=True, slots=True)
class Series:
    """Medians of one configuration family along an axis, with their intervals."""

    xs: tuple[float, ...]
    medians: tuple[float, ...]
    # The order-statistic 95% interval; None where the repetitions are too few
    # for one, and no bar is drawn there.
    intervals: tuple[tuple[float, float] | None, ...]

    def extremes(self) -> list[float]:
        ends = [end for pair in self.intervals if pair is not None for end in pair]
        return [*self.medians, *ends]


def _series(points: Sequence[tuple[float, npt.NDArray[np.float64]]]) -> Series:
    xs: list[float] = []
    medians: list[float] = []
    intervals: list[tuple[float, float] | None] = []
    for x, times in sorted(points, key=lambda point: point[0]):
        summary = summarize(times)
        xs.append(x)
        medians.append(summary.median)
        intervals.append((summary.lower, summary.upper) if summary.interval else None)
    return Series(tuple(xs), tuple(medians), tuple(intervals))


def _warp_blocks(run: Run, fmt: str) -> list[Block]:
    return [
        block
        for block in run.blocks
        if block.key.impl == "gpu_warp" and block.key.format == fmt
    ]


def time_series(run: Run, fmt: str, scope: str) -> Series:
    """gpu_warp's time in one scope at every N the run holds, one format."""
    return _series(
        [(float(b.key.n), scope_times(b, scope)) for b in _warp_blocks(run, fmt)]
    )


def shard_series(run: Run, fmt: str) -> Series:
    """gpu_shard's wall time at the fixed total, by number of GPUs.

    The wall time around the parallel region is the shard scan's time in the
    resident scope (spec v2, section 24) and what H7 reads. A configuration
    whose repetition holds several launches is not one scan and is left out.
    """
    return _series(
        [
            (float(block.key.gpus), wall_times(block))
            for block in run.blocks
            if block.key.impl == "gpu_shard"
            and block.key.format == fmt
            and block.key.n == config.SHARD_TOTAL_N
            and block.batch_m == 1
        ]
    )


def shard_model(calibration: Calibration, fmt: str, gpus: int) -> float | None:
    """What the single-device model gives for a scan split over ``gpus`` devices.

    Each device scans total / gpus vectors, and the region ends when the
    slowest one has returned its scores: the largest resident-scope prediction
    over devices 0 .. gpus - 1, each from its own calibrated constants. None
    when the calibration file does not hold all of those devices.
    """
    if any(device not in calibration.devices() for device in range(gpus)):
        return None
    shard = config.SHARD_TOTAL_N / gpus
    return max(
        model_ms(constants(calibration, device), shard, fmt, "resident")
        for device in range(gpus)
    )


def _draw_marks(
    ax: Axes, series: Series, colour: str, marker: str, size: float, *, filled: bool
) -> None:
    """Medians as marks, each with its interval as a vertical bar."""
    for x, pair in zip(series.xs, series.intervals, strict=True):
        if pair is not None:
            ax.plot(
                [x, x],
                list(pair),
                color=colour,
                linewidth=INTERVAL_LINEWIDTH,
                solid_capstyle="butt",
                zorder=2,
            )
    ax.add_line(
        Line2D(
            list(series.xs),
            list(series.medians),
            linestyle="none",
            marker=marker,
            markersize=size,
            color=colour,
            markeredgecolor=colour,
            markerfacecolor=colour if filled else "none",
            zorder=4 if filled else 3,
        )
    )


def _mark_handle(colour: str, marker: str, size: float, *, filled: bool) -> Line2D:
    return Line2D(
        [],
        [],
        linestyle="none",
        marker=marker,
        markersize=size,
        color=colour,
        markeredgecolor=colour,
        markerfacecolor=colour if filled else "none",
    )


def _model_handle(colour: str) -> Line2D:
    return Line2D(
        [], [], color=colour, linewidth=MODEL_LINEWIDTH, linestyle=MODEL_DASHES
    )


def _band_figure(height_in: float, rows: int) -> tuple[Figure, float]:
    """A column-wide figure with a band above the axes for ``rows`` legend rows."""
    band_pt = LEGEND_TOP_PT + rows * LEGEND_ROW_PT + LEGEND_GAP_PT
    fig = Figure(
        figsize=(config.COLUMN_WIDTH_IN, height_in),
        layout=ConstrainedLayoutEngine(
            rect=(0.0, 0.0, 1.0, 1.0 - band_pt / (height_in * POINTS_PER_INCH))
        ),
    )
    return fig, band_pt


def _band_row(fig: Figure, ax: Axes, index: int) -> Transform:
    """Top-left corner of a legend row in the band, aligned with the axes' left."""
    left_of_axes = blended_transform_factory(ax.transAxes, fig.transFigure)
    down = -(LEGEND_TOP_PT + index * LEGEND_ROW_PT) / POINTS_PER_INCH
    return left_of_axes + ScaledTranslation(0.0, down, fig.dpi_scale_trans)


def _log_limits(values: Sequence[float]) -> tuple[float, float]:
    positive = [value for value in values if value > 0.0]
    if not positive:
        raise ValueError("nothing positive to place on a logarithmic axis")
    return min(positive) / AXIS_MARGIN, max(positive) * AXIS_MARGIN


def plot_time_vs_n(
    first: Run, second: Run | None, model: Constants | None, out_path: Path
) -> Figure | None:
    """gpu_warp's time against N: one panel per scope, both formats, log-log.

    Marks are medians with their 95% intervals; run B of the same job, when it
    exists, is the ring behind run A's mark. The dashed lines are the bytes
    model from the constants of that job's calibration, drawn only when it
    exists. The shaded band is "re-rank depth" (N <= 10^4); the rest is "exact
    search over a shard". Returns None, and writes nothing, when the run holds
    no gpu_warp row.
    """
    plt.style.use(config.STYLE_PATH)
    tokens = style_tokens()
    colours = {"fp32": tokens.fp32, "int8": tokens.reduced}
    runs = [first] if second is None else [first, second]
    all_n = [
        float(b.key.n) for run in runs for f in colours for b in _warp_blocks(run, f)
    ]
    if not all_n:
        return None
    x_limits = _log_limits(all_n)
    grid = [float(value) for value in np.geomspace(*x_limits, num=200)]

    fig, _ = _band_figure(TIME_FIGURE_HEIGHT_IN, rows=1)
    axes: list[Axes] = []
    drawn: list[float] = []
    for index, scope in enumerate(config.SCOPES):
        ax = (
            fig.add_subplot(1, len(config.SCOPES), index + 1)
            if not axes
            else fig.add_subplot(
                1, len(config.SCOPES), index + 1, sharex=axes[0], sharey=axes[0]
            )
        )
        axes.append(ax)
        ax.axvspan(x_limits[0], REGIME_EDGE, linewidth=0, zorder=0)
        # fp32 last: where the two formats coincide (small N, the launch
        # constant), its round mark leaves the corners of int8's square in view.
        for fmt, colour in reversed(colours.items()):
            if model is not None:
                line = [model_ms(model, n, fmt, scope) for n in grid]
                ax.plot(
                    grid,
                    line,
                    color=colour,
                    linewidth=MODEL_LINEWIDTH,
                    linestyle=MODEL_DASHES,
                    zorder=1,
                )
                drawn.extend(line)
            marker = FORMAT_MARKERS[fmt]
            if second is not None:
                behind = time_series(second, fmt, scope)
                _draw_marks(
                    ax, behind, colour, marker, SECOND_RUN_MARK_PT, filled=False
                )
                drawn.extend(behind.extremes())
            front = time_series(first, fmt, scope)
            _draw_marks(ax, front, colour, marker, FIRST_RUN_MARK_PT, filled=True)
            drawn.extend(front.extremes())
        ax.set_title(scope)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(axis="y", which="major")
        if index > 0:
            ax.tick_params(axis="y", labelleft=False)

    axes[0].set_xlim(*x_limits)
    axes[0].set_ylim(*_log_limits(drawn))
    axes[0].xaxis.set_major_locator(LogLocator(base=100.0))
    axes[0].xaxis.set_minor_locator(LogLocator(base=10.0))
    axes[0].xaxis.set_minor_formatter(NullFormatter())
    axes[0].yaxis.set_major_locator(LogLocator(base=10.0, numticks=12))
    axes[0].yaxis.set_minor_locator(NullLocator())
    axes[0].set_ylabel("Time (ms)")
    fig.supxlabel(
        "Number of candidates N\n"
        "shaded: re-rank depth; unshaded: exact search over a shard"
    )

    handles: list[Line2D | tuple[Line2D, ...]] = [
        _mark_handle(colours[fmt], FORMAT_MARKERS[fmt], FIRST_RUN_MARK_PT, filled=True)
        for fmt in colours
    ]
    labels = list(colours)
    if second is not None:
        handles.append(
            tuple(
                _mark_handle(
                    colours[fmt], FORMAT_MARKERS[fmt], SECOND_RUN_MARK_PT, filled=False
                )
                for fmt in colours
            )
        )
        labels.append("second run")
    if model is not None:
        handles.append(tuple(_model_handle(colours[fmt]) for fmt in colours))
        labels.append("bytes model")
    legend = fig.legend(
        handles=handles,
        labels=labels,
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.5)},
        loc="upper left",
        bbox_to_anchor=(0.0, 1.0),
        bbox_transform=_band_row(fig, axes[0], 0),
        borderaxespad=0.0,
        ncols=len(labels),
    )
    legend.set_in_layout(False)
    save(fig, out_path)
    return fig


def plot_shard_scaling(
    run: Run, calibration: Calibration | None, out_path: Path
) -> Figure | None:
    """gpu_shard's scan time against the number of GPUs at the fixed total.

    Marks are medians of the wall time around the parallel region with their
    95% intervals, joined by a thin line. The dashed line is what the
    single-device model gives (shard_model), from the constants of the same
    job's calibration, drawn only when that file exists. Returns None, and
    writes nothing, when the run holds no strong-scaling row.
    """
    plt.style.use(config.STYLE_PATH)
    tokens = style_tokens()
    colours = {"fp32": tokens.fp32, "int8": tokens.reduced}
    measured = {fmt: shard_series(run, fmt) for fmt in colours}
    if not any(series.xs for series in measured.values()):
        return None

    fig, _ = _band_figure(SHARD_FIGURE_HEIGHT_IN, rows=1)
    ax = fig.add_subplot()
    drawn: list[float] = []
    any_model = False
    for fmt, colour in colours.items():
        series = measured[fmt]
        if calibration is not None:
            points = [
                (gpus, shard_model(calibration, fmt, gpus))
                for gpus in config.SHARD_GPUS
            ]
            line = [(float(g), value) for g, value in points if value is not None]
            if len(line) == len(config.SHARD_GPUS):
                ax.plot(
                    [g for g, _ in line],
                    [value for _, value in line],
                    color=colour,
                    linewidth=MODEL_LINEWIDTH,
                    linestyle=MODEL_DASHES,
                    zorder=1,
                )
                drawn.extend(value for _, value in line)
                any_model = True
        ax.plot(series.xs, series.medians, color=colour, linewidth=0.5, zorder=2)
        _draw_marks(ax, series, colour, FORMAT_MARKERS[fmt], 4.5, filled=True)
        drawn.extend(series.extremes())

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlim(config.SHARD_GPUS[0] / 1.25, config.SHARD_GPUS[-1] * 1.25)
    ax.set_ylim(*_log_limits(drawn))
    ax.xaxis.set_major_locator(FixedLocator(list(config.SHARD_GPUS)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    low, high = ax.get_ylim()
    if math.log10(high / low) <= PLAIN_TICK_DECADES:
        # A short range reads best with plain numbers at 1, 2 and 5 per decade.
        ax.yaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(axis="y", which="major")
    exponent = math.floor(math.log10(config.SHARD_TOTAL_N))
    lead = config.SHARD_TOTAL_N // 10**exponent
    if lead * 10**exponent != config.SHARD_TOTAL_N:
        raise ValueError(f"the total {config.SHARD_TOTAL_N} is not d x 10^e")
    ax.set_xlabel(
        f"Number of GPUs g ({lead}$\\times10^{{{exponent}}}$ vectors in total)"
    )
    ax.set_ylabel("Scan time, resident scope (ms)")

    handles: list[Line2D] = [
        _mark_handle(colours[fmt], FORMAT_MARKERS[fmt], 4.5, filled=True)
        for fmt in colours
    ]
    labels = list(colours)
    if any_model:
        handles.append(_model_handle(tokens.neutral))
        labels.append("single-device model")
    legend = fig.legend(
        handles=handles,
        labels=labels,
        loc="upper left",
        bbox_to_anchor=(0.0, 1.0),
        bbox_transform=_band_row(fig, ax, 0),
        borderaxespad=0.0,
        ncols=len(labels),
    )
    legend.set_in_layout(False)
    save(fig, out_path)
    return fig


def plot_index_time(
    efforts: Sequence[EffortTime], where: str, out_path: Path
) -> Figure:
    """H8 (c): median time per query against the share of queries that miss.

    One mark per search effort, the horizontal bar its 95% interval over queries;
    a few efforts are named. The GPU's two registered reference times (job C1)
    stand at zero misses: the 8-bit pipeline's whole query and the FP32 scan's
    resident time, which does not include picking the top 10.
    """
    plt.style.use(config.STYLE_PATH)
    tokens = style_tokens()
    colours = {"hnsw": tokens.accent, "ivf": tokens.neutral}
    fig, _ = _band_figure(INDEX_TIME_FIGURE_HEIGHT_IN, rows=2)
    ax = fig.add_subplot()
    xs_all: list[float] = [config.ANN_TIME_T_PIPE_MS, config.ANN_TIME_T_SCAN_MS]
    top = 0.0
    for family, colour in colours.items():
        rows = sorted(
            (e for e in efforts if e.family == family), key=lambda e: e.effort
        )
        if not rows:
            continue
        xs = [e.median_ms for e in rows]
        ys = [100.0 * e.miss_share for e in rows]
        ax.plot(xs, ys, color=colour, linewidth=0.5, zorder=2)
        for e, y in zip(rows, ys, strict=True):
            ax.plot(
                [e.lower_ms, e.upper_ms],
                [y, y],
                color=colour,
                linewidth=INTERVAL_LINEWIDTH,
                solid_capstyle="butt",
                zorder=2,
            )
            if e.effort in INDEX_NAMED_EFFORTS[family]:
                ax.annotate(
                    str(e.effort),
                    (e.median_ms, y),
                    xytext=(3.0, 3.0),
                    textcoords="offset points",
                    fontsize="x-small",
                    color=colour,
                )
        ax.add_line(
            Line2D(
                xs,
                ys,
                linestyle="none",
                marker=INDEX_MARKERS[family],
                markersize=FIRST_RUN_MARK_PT,
                color=colour,
                markerfacecolor=colour,
                zorder=4,
            )
        )
        xs_all.extend(e.lower_ms for e in rows)
        xs_all.extend(e.upper_ms for e in rows)
        top = max(top, *ys)
    references = (
        (config.ANN_TIME_T_PIPE_MS, tokens.reduced, True),
        (config.ANN_TIME_T_SCAN_MS, tokens.fp32, False),
    )
    for x, colour, filled in references:
        ax.add_line(
            Line2D(
                [x],
                [0.0],
                linestyle="none",
                marker="D",
                markersize=REFERENCE_MARK_PT,
                color=colour,
                markeredgecolor=colour,
                markerfacecolor=colour if filled else "none",
                zorder=5,
            )
        )
    ax.set_xscale("log")
    ax.set_xlim(*_log_limits(xs_all))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    # Room below zero for the label under the constant line.
    ax.set_ylim(-0.14 * max(top, 10.0), 1.08 * max(top, 10.0))
    ax.grid(axis="both", which="major")
    # The place on its own line: the shared node's wording is wider than the column.
    ax.set_xlabel(f"Median time per query (ms)\nIndexes: {where}")
    ax.set_ylabel("Queries with a wrong top 10 (%)")
    handles = [
        _mark_handle(colours[f], INDEX_MARKERS[f], FIRST_RUN_MARK_PT, filled=True)
        for f in colours
    ] + [
        _mark_handle(tokens.reduced, "D", REFERENCE_MARK_PT, filled=True),
        _mark_handle(tokens.fp32, "D", REFERENCE_MARK_PT, filled=False),
    ]
    labels = [INDEX_LABELS[f] for f in colours] + [
        "H100 8-bit, whole query",
        "H100 fp32, top 10 untimed",
    ]
    legend = fig.legend(
        handles=handles,
        labels=labels,
        loc="upper left",
        bbox_to_anchor=(0.0, 1.0),
        bbox_transform=_band_row(fig, ax, 0),
        borderaxespad=0.0,
        ncols=2,
    )
    legend.set_in_layout(False)
    save(fig, out_path)
    return fig


def draw_index_time_figure(results_dir: Path, figures_dir: Path) -> list[str]:
    """results-4-index-time.pdf from the run the registered rule names."""
    path = figures_dir / INDEX_TIME_FIGURE
    judged = judging_index_timing(results_dir)
    if judged.run is None:
        return _not_drawn(path, judged.reason)
    where = (
        "one core of an H100 node"
        if judged.run.kind == "c3"
        else "one core of a shared H100 node"
    )
    plot_index_time(effort_times(judged.run), where, path)
    return [
        f"wrote {shown_path(path)} from {judged.run.path.name} ({judged.reason})"
        + ("; PRELIMINARY until the cutoff" if judged.preliminary else "")
    ]


# --- Job C4: the GPU pipeline beside the indexes, and its phases --------------------
@dataclass(frozen=True, slots=True)
class C4Arm:
    """One arm of C4's real part as drawn: its whole-query time and its share of
    queries whose top 10 the oracle did not accept."""

    impl: str
    time: ArmTime
    wrong_share: float


# label, marker, colour token, filled
C4_ARM_STYLE: Final[dict[str, tuple[str, str, str, bool]]] = {
    "two_stage_gpu_res": ("ours: 8-bit, rows on GPU", "D", "reduced", True),
    "two_stage_gpu": ("ours: 8-bit, rows over PCIe", "D", "reduced", False),
    "gpu_warp_topk": ("fp32 scan on GPU, no code", "^", "fp32", True),
    "two_stage": ("8-bit, select on host", "v", "ink", False),
}
RING_MARK_PT: Final = 6.4  # an open GPU mark, drawn as a ring behind a filled one
# Phase groups of the stacked bars: the frozen arm's columns, the device arms'.
PHASE_GROUPS: Final[tuple[tuple[str, tuple[str, ...], tuple[str, ...], str], ...]] = (
    ("8-bit scan", ("kernel1_ms",), ("kernel1_ms",), "reduced"),
    ("selection", ("d2h_ms", "select_ms"), ("kernel2_ms",), "accent"),
    ("rescore", ("gather_ms", "h2d2_ms", "rescore_ms", "d2h2_ms"),
     ("rescore_ms", "d2h2_ms"), "fp32"),
    ("query, final top 10", (), ("h2d_ms", "select_ms"), "neutral"),
)  # fmt: skip
PHASE_ARMS: Final[tuple[tuple[str, str], ...]] = (
    ("host", "host"),
    ("res", "GPU"),
    ("pcie", "GPU, PCIe"),
)
PHASE_NS: Final[tuple[tuple[int, str], ...]] = ((1_000_000, "1M"), (3_000_000, "3M"))
GPU_INDEX_FIGURE: Final = "results-5-gpu-vs-index.pdf"
GPU_INDEX_FIGURE_HEIGHT_IN: Final = 4.65
# The arms drawn beside the indexes; the frozen host-selection arm (9 ms) is left to
# the text. The reference for the top axis is the registered T_gpu (H14).
GPU_INDEX_ARMS: Final = ("two_stage_gpu_res", "two_stage_gpu", "gpu_warp_topk")
GPU_INDEX_REFERENCE: Final = "two_stage_gpu_res"
GPU_INDEX_TEN_PERCENT: Final = 10.0
# The chart above the comparison table; pgvector's default efSearch; the arms the
# table lists first.
GPU_INDEX_HEIGHT_RATIOS: Final = (3.4, 1.4)
GPU_INDEX_DEFAULT_EF: Final = 40
GPU_INDEX_TABLE_ARMS: Final = ("two_stage_gpu_res", "two_stage_gpu")
# The camera-ready drawing of results-5 (Task 013). The same curves and marks, with
# the hardware in every label and nothing that ranks the two kinds of hardware: no
# axis in multiples of the GPU time, no shaded bands, no cold point and no table
# (the paper's comparison table holds those rows). results-5 stays as submitted.
WRONG_TIME_FIGURE: Final = "results-9-wrong-vs-time.pdf"
WRONG_TIME_FIGURE_HEIGHT_IN: Final = 2.6
# label, marker, colour token, filled; the first is the pipeline the paper leads with
WRONG_TIME_ARMS: Final[dict[str, tuple[str, str, str, bool]]] = {
    "two_stage_gpu": ("8-bit, vectors on the host, 1 GPU", "D", "reduced", True),
    "two_stage_gpu_res": ("8-bit, vectors on the GPU, 1 GPU", "D", "reduced", False),
    "gpu_warp_topk": ("full-precision scan, 1 GPU", "^", "fp32", True),
}
WRONG_TIME_LEAD: Final = "two_stage_gpu"
PHASES_FIGURE: Final = "results-6-phases.pdf"
RULE_FIGURE: Final = "results-7-window-rule.pdf"
PHASES_FIGURE_HEIGHT_IN: Final = 2.4
BAR_HEIGHT: Final = 0.62
TIME_ROWS_FIGURE: Final = "results-8-time-vs-rows.pdf"
TIME_ROWS_FIGURE_HEIGHT_IN: Final = 3.2
# C1's measured points either side of the CPU/GPU crossover, in both formats.
CROSSOVER_BRACKET: Final = (1_000.0, 10_000.0)
HOST_DASHES: Final[LineStyleType] = (0, (3.0, 1.6))
# The whole query's terms (C4 part 1, two_stage_gpu_res): label, columns, dashes.
QUERY_TERMS: Final[tuple[tuple[str, tuple[str, ...], tuple[float, ...]], ...]] = (
    ("scan", ("kernel1_ms",), (1.0, 1.2)),
    ("selection", ("kernel2_ms",), (4.0, 1.4)),
    ("fixed rest", ("h2d_ms", "rescore_ms", "d2h2_ms", "select_ms"),
     (4.0, 1.2, 1.0, 1.2)),
)  # fmt: skip
TIME_ROWS_EFFORTS: Final = (40, 200, 5_120)  # HNSW's efSearch, at 10^6 rows


def short_gpu(name: str) -> str:
    """ "H100 SXM" or "H100 NVL" from the driver's name; otherwise the name."""
    if "H100" in name and "NVL" in name:
        return "H100 NVL"
    if "H100" in name and "HBM3" in name:
        return "H100 SXM"
    return name.removeprefix("NVIDIA ").strip()


def _token(tokens: Tokens, name: str) -> str:
    return {
        "ink": tokens.ink,
        "fp32": tokens.fp32,
        "reduced": tokens.reduced,
        "accent": tokens.accent,
        "neutral": tokens.neutral,
    }[name]


def _times_text(ratio: float) -> str:
    """A time as a multiple of the GPU query's: 0.21x, 2.5x, 16x."""
    if ratio >= 10.0:
        return f"{ratio:.0f}\u00d7"
    if ratio >= 1.0:
        return f"{ratio:.1f}\u00d7"
    return f"{ratio:.2f}\u00d7"


def plot_gpu_vs_index(
    efforts: Sequence[EffortTime],
    arms: Sequence[C4Arm],
    index_where: str,
    gpu: str,
    out_path: Path,
    cold_ms: float | None = None,
) -> Figure:
    """H14: FAISS HNSW and IVF on one CPU core (job C3 or C3b) and the GPU arms of
    job C4 on the same queries: median time per query against the share of
    queries with a wrong top 10. The top axis gives each time as a multiple of
    the registered GPU time (two_stage_gpu_res); the shaded band is every time
    below it, labelled with the fewest wrong answers any index setting there
    reached. Ours is drawn as a constant from T_gpu on (0 wrong at any budget
    from there), and the gap between it and HNSW's curve is shaded. A table under
    the chart gives the compared settings' times, multiples and wrong shares.
    ``cold_ms``, when given, is a query that first copies the 8-bit codes to the
    GPU, drawn as an open mark on the constant line and listed in the table."""
    plt.style.use(config.STYLE_PATH)
    tokens = style_tokens()
    colours = {"hnsw": tokens.accent, "ivf": tokens.neutral}
    t_gpu = next(arm.time.median_ms for arm in arms if arm.impl == GPU_INDEX_REFERENCE)
    fig, _ = _band_figure(GPU_INDEX_FIGURE_HEIGHT_IN, rows=2)
    grid = fig.add_gridspec(2, 1, height_ratios=GPU_INDEX_HEIGHT_RATIOS)
    ax = fig.add_subplot(grid[0])
    xs_all: list[float] = []
    top = 0.0
    families: dict[str, list[EffortTime]] = {}
    for family, colour in colours.items():
        rows = sorted(
            (e for e in efforts if e.family == family), key=lambda e: e.effort
        )
        families[family] = rows
        if not rows:
            continue
        xs = [e.median_ms for e in rows]
        ys = [100.0 * e.miss_share for e in rows]
        ax.plot(xs, ys, color=colour, linewidth=0.5, zorder=2)
        for e, y in zip(rows, ys, strict=True):
            ax.plot(
                [e.lower_ms, e.upper_ms],
                [y, y],
                color=colour,
                linewidth=INTERVAL_LINEWIDTH,
                solid_capstyle="butt",
                zorder=2,
            )
        ax.add_line(
            Line2D(
                xs,
                ys,
                linestyle="none",
                marker=INDEX_MARKERS[family],
                markersize=FIRST_RUN_MARK_PT if family == "hnsw" else 2.0,
                color=colour,
                markerfacecolor=colour,
                zorder=4,
            )
        )
        xs_all.extend(e.lower_ms for e in rows)
        xs_all.extend(e.upper_ms for e in rows)
        top = max(top, *ys)

    handles: list[Line2D | Patch] = [
        _mark_handle(colours[f], INDEX_MARKERS[f], FIRST_RUN_MARK_PT, filled=True)
        for f in colours
    ]
    labels = [INDEX_LABELS[f] for f in colours]
    for arm in arms:
        if arm.impl not in GPU_INDEX_ARMS:
            continue
        label, marker, token, filled = C4_ARM_STYLE[arm.impl]
        colour = _token(tokens, token)
        y = 100.0 * arm.wrong_share
        size = REFERENCE_MARK_PT if filled else RING_MARK_PT
        ax.add_line(
            Line2D(
                [arm.time.median_ms],
                [y],
                linestyle="none",
                marker=marker,
                markersize=size,
                color=colour,
                markeredgecolor=colour,
                markerfacecolor=colour if filled else "none",
                zorder=7 if filled else 6,
            )
        )
        xs_all.extend([arm.time.lower_ms, arm.time.upper_ms])
        handles.append(_mark_handle(colour, marker, size, filled=filled))
        labels.append(label)

    ax.set_xscale("log")
    low, high = _log_limits(xs_all)
    ax.set_xlim(low, high)
    ax.set_ylim(-0.05 * max(top, 10.0), 1.08 * max(top, 10.0))
    # Everything faster than the GPU query, and the best any index did there.
    ax.axvspan(low, t_gpu, linewidth=0, zorder=0)
    faster = [e.miss_share for e in efforts if e.median_ms <= t_gpu]
    if faster:
        ax.annotate(
            f"faster than ours:\nat least {min(faster):.0%} wrong",
            (t_gpu, 50.0),
            xytext=(-3.0, 0.0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize="x-small",
            color=tokens.ink,
        )
    ax.axhline(
        GPU_INDEX_TEN_PERCENT,
        color=tokens.neutral,
        linewidth=0.5,
        linestyle=(0, (1.0, 1.5)),
        zorder=1,
    )
    ax.annotate(
        f"{GPU_INDEX_TEN_PERCENT:.0f}% wrong",
        (1.0, GPU_INDEX_TEN_PERCENT),
        xycoords=("axes fraction", "data"),
        xytext=(-2.0, 1.5),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize="x-small",
        color=tokens.neutral,
    )
    hnsw = families.get("hnsw", [])
    # Ours is constant: 0 wrong at T_gpu, so 0 wrong for any budget at or above it.
    # The shaded gap is HNSW's wrong answers where ours are all right.
    ours = _token(tokens, C4_ARM_STYLE[GPU_INDEX_REFERENCE][2])
    ax.plot([t_gpu, high], [0.0, 0.0], color=ours, linewidth=2.2, zorder=3)
    gap = [(e.median_ms, 100.0 * e.miss_share) for e in hnsw if e.median_ms > t_gpu]
    before = [e for e in hnsw if e.median_ms <= t_gpu]
    if gap and before:
        x0, y0 = before[-1].median_ms, 100.0 * before[-1].miss_share
        x1, y1 = gap[0]
        # The curve's value at T_gpu, linear in log time as the line is drawn.
        at = y0 + (y1 - y0) * math.log(t_gpu / x0) / math.log(x1 / x0)
        gap.insert(0, (t_gpu, at))
    if gap:
        ax.fill_between(
            [x for x, _ in gap],
            0.0,
            [y for _, y in gap],
            color=tokens.accent,
            alpha=0.18,
            linewidth=0,
            zorder=1,
        )
    ax.annotate(
        "ours: 0 wrong from here on",
        (t_gpu, 0.0),
        xytext=(2.0, -3.0),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize="x-small",
        color=tokens.ink,
    )
    if cold_ms is not None:
        ax.add_line(
            Line2D(
                [cold_ms],
                [0.0],
                linestyle="none",
                marker="o",
                markersize=RING_MARK_PT,
                color=tokens.ink,
                markerfacecolor=tokens.surface,
                zorder=8,
            )
        )
        ax.annotate(
            "cold",
            (cold_ms, 0.0),
            xytext=(0.0, -4.0),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize="x-small",
            color=tokens.ink,
        )
    # The settings the table compares, each named on the chart by its effort.
    under = next(
        (e for e in hnsw if 100.0 * e.miss_share < GPU_INDEX_TEN_PERCENT), None
    )
    at_ours = max(
        (e for e in hnsw if e.median_ms <= t_gpu),
        key=lambda e: e.effort,
        default=None,
    )
    compared = [
        e
        for e in (
            next((e for e in hnsw if e.effort == GPU_INDEX_DEFAULT_EF), None),
            at_ours,
            under,
            hnsw[-1] if hnsw else None,
        )
        if e is not None
    ]
    ivf = families.get("ivf", [])
    if ivf:
        compared.append(ivf[-1])
    for e in compared:
        ax.annotate(
            f"{e.effort:,}",
            (e.median_ms, 100.0 * e.miss_share),
            xytext=(3.0, 3.0),
            textcoords="offset points",
            fontsize="x-small",
            color=colours[e.family],
        )

    relative = ax.secondary_xaxis(
        "top",
        functions=(
            lambda x: np.asarray(x, dtype=np.float64) / t_gpu,
            lambda r: np.asarray(r, dtype=np.float64) * t_gpu,
        ),
    )
    relative.xaxis.set_major_formatter(
        FuncFormatter(lambda value, _: f"{value:g}\u00d7")
    )
    relative.set_xlabel("Time per query as a multiple of ours", fontsize="small")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.grid(axis="both", which="major")
    ax.set_xlabel(f"Median time per query (ms)\nGPU: {gpu}; indexes: {index_where}")
    ax.set_ylabel("Queries with a wrong top 10 (%)")
    handles.append(Patch(facecolor=tokens.accent, alpha=0.18, linewidth=0))
    labels.append("HNSW wrong where ours is exact")
    legend = fig.legend(
        handles=handles,
        labels=labels,
        loc="upper left",
        bbox_to_anchor=(0.0, 1.0),
        bbox_transform=_band_row(fig, ax, 0),
        borderaxespad=0.0,
        ncols=2,
        fontsize="x-small",
    )
    legend.set_in_layout(False)

    table = fig.add_subplot(grid[1])
    table.axis("off")
    cells = [
        [
            C4_ARM_STYLE[arm.impl][0].replace("ours: ", "Ours, "),
            _ms_text(arm.time.median_ms),
            _times_text(arm.time.median_ms / t_gpu),
            _wrong_text(arm.wrong_share),
        ]
        for arm in arms
        if arm.impl in GPU_INDEX_TABLE_ARMS
    ]
    if cold_ms is not None:
        cells.append(
            [
                "Ours, cold: codes copied first",
                _ms_text(cold_ms),
                _times_text(cold_ms / t_gpu),
                "0",
            ]
        )
    for e in compared:
        name = (
            f"HNSW, efSearch {e.effort:,}"
            if e.family == "hnsw"
            else f"IVF, nprobe {e.effort:,}"
        )
        if e.family == "hnsw" and e.effort == GPU_INDEX_DEFAULT_EF:
            name += " (default)"
        cells.append(
            [
                name,
                _ms_text(e.median_ms),
                _times_text(e.median_ms / t_gpu),
                _wrong_text(e.miss_share),
            ]
        )
    drawn = table.table(
        cellText=cells,
        colLabels=["Method", "Median (ms)", "\u00d7 ours", "Wrong top 10"],
        colWidths=[0.52, 0.16, 0.14, 0.18],
        cellLoc="right",
        colLoc="right",
        edges="horizontal",
        bbox=Bbox.from_bounds(0.0, 0.0, 1.0, 1.0),
    )
    drawn.auto_set_font_size(False)
    size = font_scalings["x-small"] * float(plt.rcParams["font.size"])
    for (row, column), cell in drawn.get_celld().items():
        cell.get_text().set_fontsize(size)
        cell.set_linewidth(0.4)
        if column == 0:
            cell.get_text().set_horizontalalignment("left")
            cell.PAD = 0.02
        if row == 0:
            cell.get_text().set_fontweight("bold")
    save(fig, out_path)
    return fig


def plot_wrong_vs_time(
    efforts: Sequence[EffortTime],
    arms: Sequence[C4Arm],
    index_where: str,
    gpu: str,
    out_path: Path,
) -> Figure:
    """The share of queries with a wrong top 10 against the median time per query:
    FAISS HNSW and IVF on one CPU core (job C3 or C3b) and the GPU pipelines of job
    C4 on the same queries. Every label names its hardware. The index settings named
    on the chart are the rows of the paper's comparison table: the default, the
    largest no slower than the lead pipeline, the first under 10% wrong, and the
    widest tried."""
    plt.style.use(config.STYLE_PATH)
    tokens = style_tokens()
    colours = {"hnsw": tokens.accent, "ivf": tokens.neutral}
    lead_ms = next(arm.time.median_ms for arm in arms if arm.impl == WRONG_TIME_LEAD)
    fig, _ = _band_figure(WRONG_TIME_FIGURE_HEIGHT_IN, rows=2)
    ax = fig.add_subplot()
    xs_all: list[float] = []
    top = 0.0
    families: dict[str, list[EffortTime]] = {}
    for family, colour in colours.items():
        rows = sorted(
            (e for e in efforts if e.family == family), key=lambda e: e.effort
        )
        families[family] = rows
        if not rows:
            continue
        xs = [e.median_ms for e in rows]
        ys = [100.0 * e.miss_share for e in rows]
        ax.plot(xs, ys, color=colour, linewidth=0.5, zorder=2)
        for e, y in zip(rows, ys, strict=True):
            ax.plot(
                [e.lower_ms, e.upper_ms],
                [y, y],
                color=colour,
                linewidth=INTERVAL_LINEWIDTH,
                solid_capstyle="butt",
                zorder=2,
            )
        ax.add_line(
            Line2D(
                xs,
                ys,
                linestyle="none",
                marker=INDEX_MARKERS[family],
                markersize=FIRST_RUN_MARK_PT if family == "hnsw" else 2.0,
                color=colour,
                markerfacecolor=colour,
                zorder=4,
            )
        )
        xs_all.extend(e.lower_ms for e in rows)
        xs_all.extend(e.upper_ms for e in rows)
        top = max(top, *ys)

    handles = [
        _mark_handle(colours[f], INDEX_MARKERS[f], FIRST_RUN_MARK_PT, filled=True)
        for f in colours
    ]
    labels = [INDEX_LABELS[f] for f in colours]
    drawn = {arm.impl: arm for arm in arms}
    for impl, (label, marker, token, filled) in WRONG_TIME_ARMS.items():
        arm = drawn[impl]
        colour = _token(tokens, token)
        ax.add_line(
            Line2D(
                [arm.time.median_ms],
                [100.0 * arm.wrong_share],
                linestyle="none",
                marker=marker,
                markersize=REFERENCE_MARK_PT,
                color=colour,
                markeredgecolor=colour,
                markerfacecolor=colour if filled else tokens.surface,
                zorder=7 if filled else 6,
            )
        )
        xs_all.extend([arm.time.lower_ms, arm.time.upper_ms])
        handles.append(_mark_handle(colour, marker, REFERENCE_MARK_PT, filled=filled))
        labels.append(label)

    ax.set_xscale("log")
    low, high = _log_limits(xs_all)
    ax.set_xlim(low, high)
    ax.set_ylim(-0.07 * max(top, 10.0), 1.08 * max(top, 10.0))
    ax.axhline(
        GPU_INDEX_TEN_PERCENT,
        color=tokens.neutral,
        linewidth=0.5,
        linestyle=(0, (1.0, 1.5)),
        zorder=1,
    )
    ax.annotate(
        f"{GPU_INDEX_TEN_PERCENT:.0f}% wrong",
        (1.0, GPU_INDEX_TEN_PERCENT),
        xycoords=("axes fraction", "data"),
        xytext=(-2.0, 1.5),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize="x-small",
        color=tokens.neutral,
    )
    if all(drawn[impl].wrong_share == 0.0 for impl in WRONG_TIME_ARMS):
        ax.annotate(
            "GPU pipelines: 0 wrong",
            (lead_ms, 0.0),
            xytext=(-5.0, 3.0),
            textcoords="offset points",
            ha="right",
            va="bottom",
            fontsize="x-small",
            color=tokens.ink,
        )
    hnsw = families.get("hnsw", [])
    named = [
        next((e for e in hnsw if e.effort == GPU_INDEX_DEFAULT_EF), None),
        max(
            (e for e in hnsw if e.median_ms <= lead_ms),
            key=lambda e: e.effort,
            default=None,
        ),
        next((e for e in hnsw if 100.0 * e.miss_share < GPU_INDEX_TEN_PERCENT), None),
        hnsw[-1] if hnsw else None,
    ]
    ivf = families.get("ivf", [])
    if ivf:
        named.append(ivf[-1])
    for setting in named:
        if setting is None:
            continue
        ax.annotate(
            f"{setting.effort:,}",
            (setting.median_ms, 100.0 * setting.miss_share),
            xytext=(3.0, 3.0),
            textcoords="offset points",
            fontsize="x-small",
            color=colours[setting.family],
        )
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.grid(axis="both", which="major")
    ax.set_xlabel(f"Median time per query (ms)\nGPU: {gpu}; indexes: {index_where}")
    ax.set_ylabel("Queries with a wrong top 10 (%)")
    legend = fig.legend(
        handles=handles,
        labels=labels,
        loc="upper left",
        bbox_to_anchor=(0.0, 1.0),
        bbox_transform=_band_row(fig, ax, 0),
        borderaxespad=0.0,
        ncols=2,
        fontsize="x-small",
    )
    legend.set_in_layout(False)
    save(fig, out_path)
    return fig


def _ms_text(ms: float) -> str:
    return f"{ms:#.3g}".rstrip(".")


def _wrong_text(share: float) -> str:
    return "0" if share == 0.0 else f"{100.0 * share:.1f}%"


def plot_phases(
    parts: Mapping[tuple[str, int], PartOneArm], gpu: str, out_path: Path
) -> Figure:
    """C4 part 1: the median of each phase of the frozen two_stage (selection on
    the host) and of the two device pipelines, stacked, at 10^6 and 3x10^6 rows;
    the tick and the number at a bar's end are the median whole query."""
    plt.style.use(config.STYLE_PATH)
    tokens = style_tokens()
    fig, _ = _band_figure(PHASES_FIGURE_HEIGHT_IN, rows=2)
    ax = fig.add_subplot()
    labels: list[str] = []
    widest = 0.0
    position = 0.0
    positions: list[float] = []
    for n, n_label in PHASE_NS:
        for tag, arm_label in PHASE_ARMS:
            arm = parts[(tag, n)]
            left = 0.0
            for _, frozen, device, token in PHASE_GROUPS:
                columns = frozen if tag == "host" else device
                width = sum(arm.phases[column] for column in columns)
                if width > 0.0:
                    ax.barh(
                        position,
                        width,
                        left=left,
                        height=BAR_HEIGHT,
                        color=_token(tokens, token),
                        linewidth=0,
                        zorder=3,
                    )
                left += width
            total = arm.time.median
            ax.plot(
                [total, total],
                [position - BAR_HEIGHT / 2, position + BAR_HEIGHT / 2],
                color=tokens.ink,
                linewidth=0.6,
                zorder=4,
            )
            ax.annotate(
                f"{total:#.3g}".rstrip("."),
                (max(total, left), position),
                xytext=(3.0, 0.0),
                textcoords="offset points",
                va="center",
                fontsize="x-small",
                color=tokens.ink,
            )
            widest = max(widest, total, left)
            labels.append(f"{n_label} rows, {arm_label}")
            positions.append(position)
            position += 1.0
        position += 0.5
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set_xlim(0.0, widest * 1.15)
    ax.grid(axis="x", which="major")
    ax.set_xlabel(f"Median time per query (ms), synthetic, {gpu}")
    handles = [
        Line2D([], [], linestyle="none", marker="s", color=_token(tokens, token))
        for _, _, _, token in PHASE_GROUPS
    ]
    legend = fig.legend(
        handles=handles,
        labels=[group for group, _, _, _ in PHASE_GROUPS],
        loc="upper left",
        bbox_to_anchor=(0.0, 1.0),
        bbox_transform=_band_row(fig, ax, 0),
        borderaxespad=0.0,
        ncols=2,
    )
    legend.set_in_layout(False)
    save(fig, out_path)
    return fig


def _share_text(share: float) -> str:
    return f"{share:.0%}" if share >= 0.1 else f"{share:.1%}"


def _format_pair(
    colours: Mapping[str, str], linestyle: LineStyleType, *, filled: bool
) -> tuple[Line2D, ...]:
    """One legend entry for a line drawn in both formats: fp32's mark, int8's."""
    return tuple(
        Line2D(
            [],
            [],
            color=colour,
            linewidth=0.5,
            linestyle=linestyle,
            marker=FORMAT_MARKERS[fmt],
            markersize=FIRST_RUN_MARK_PT,
            markerfacecolor=colour if filled else "none",
        )
        for fmt, colour in colours.items()
    )


def plot_time_vs_rows(
    c1: Run,
    query: Mapping[tuple[str, int], PartOneArm],
    hnsw: Sequence[EffortTime],
    hnsw_rows: int,
    hardware: str,
    out_path: Path,
) -> Figure:
    """Median time per query against rows, every line measured and none fitted.

    C1's host scan (cpu_simd_omp, 16 threads, its scoring time) and GPU scan
    (gpu_warp, resident scope), both formats, neither timing a top-K pick; at
    N <= 10^4 the GPU's kernel is a per-launch average over a batch. C4 part 1's
    whole query with selection on the device (two_stage_gpu_res) and its terms.
    HNSW at three efSearch values, each labelled with its share of queries
    wrong. The band brackets the CPU/GPU crossover between C1's points.
    """
    plt.style.use(config.STYLE_PATH)
    tokens = style_tokens()
    colours = {"fp32": tokens.fp32, "int8": tokens.reduced}
    # Three legend rows in x-small type fit the band of two rows at full size.
    fig, _ = _band_figure(TIME_ROWS_FIGURE_HEIGHT_IN, rows=2)
    ax = fig.add_subplot()
    ax.axvspan(*CROSSOVER_BRACKET, linewidth=0, zorder=0)
    ax.annotate(
        "crossover",
        (math.sqrt(CROSSOVER_BRACKET[0] * CROSSOVER_BRACKET[1]), 1.0),
        xycoords=("data", "axes fraction"),
        xytext=(0.0, -3.0),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize="x-small",
        color=tokens.neutral,
    )
    drawn: list[float] = []
    xs_all: list[float] = []
    for fmt, colour in colours.items():
        for impl, scope, filled in (
            ("cpu_simd_omp", "kernel", False),
            ("gpu_warp", "resident", True),
        ):
            series = _series(
                [
                    (float(block.key.n), scope_times(block, scope))
                    for block in c1.blocks
                    if block.key.impl == impl
                    and block.key.format == fmt
                    and (
                        impl != "cpu_simd_omp"
                        or block.key.threads == config.CPU_BASELINE_THREADS
                    )
                ]
            )
            ax.plot(
                series.xs,
                series.medians,
                color=colour,
                linewidth=0.5,
                linestyle="solid" if filled else HOST_DASHES,
                zorder=2,
            )
            _draw_marks(
                ax,
                series,
                colour,
                FORMAT_MARKERS[fmt],
                FIRST_RUN_MARK_PT,
                filled=filled,
            )
            drawn.extend(series.extremes())
            xs_all.extend(series.xs)

    arms = sorted(
        (arm for (tag, _), arm in query.items() if tag == "res"), key=lambda a: a.n
    )
    xs = [float(arm.n) for arm in arms]
    whole = [arm.time.median for arm in arms]
    ax.plot(xs, whole, color=tokens.ink, linewidth=1.0, zorder=5)
    ax.add_line(
        Line2D(
            xs,
            whole,
            linestyle="none",
            marker="D",
            markersize=REFERENCE_MARK_PT,
            color=tokens.ink,
            zorder=6,
        )
    )
    ends: list[tuple[str, float]] = [("whole query", whole[-1])]
    for label, columns, dashes in QUERY_TERMS:
        ys = [sum(arm.phases[column] for column in columns) for arm in arms]
        ax.plot(
            xs, ys, color=tokens.ink, linewidth=0.5, linestyle=(0, dashes), zorder=4
        )
        ends.append((label, ys[-1]))
        drawn.extend(ys)
    drawn.extend(whole)
    # The whole query and its scan end close together: one label above, one below.
    for label, y in ends:
        above, below = label == "whole query", label == "scan"
        ax.annotate(
            label,
            (xs[-1], y),
            xytext=(4.0, 1.5 if above else -1.5 if below else 0.0),
            textcoords="offset points",
            va="bottom" if above else "top" if below else "center",
            fontsize="x-small",
            color=tokens.ink,
        )

    for effort in sorted(
        (e for e in hnsw if e.family == "hnsw" and e.effort in TIME_ROWS_EFFORTS),
        key=lambda e: e.effort,
    ):
        ax.add_line(
            Line2D(
                [float(hnsw_rows)],
                [effort.median_ms],
                linestyle="none",
                marker="o",
                markersize=RING_MARK_PT,
                color=tokens.accent,
                markerfacecolor="none",
                zorder=3,
            )
        )
        ax.annotate(
            _share_text(effort.miss_share),
            (float(hnsw_rows), effort.median_ms),
            xytext=(-4.5, 0.0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize="x-small",
            color=tokens.accent,
            # The host scans' lines pass behind these labels.
            bbox={"boxstyle": "square,pad=0.1", "fc": tokens.surface, "ec": "none"},
            zorder=7,
        )
        drawn.append(effort.median_ms)

    ax.set_xscale("log")
    ax.set_yscale("log")
    low, high = _log_limits(xs_all)
    ax.set_xlim(low, high * 4.0)  # room for the terms' labels
    ax.set_ylim(*_log_limits(drawn))
    # Ticks stop at the last decade with data; the room beyond holds labels only.
    decades = range(math.ceil(math.log10(low)), math.floor(math.log10(high)) + 1)
    ax.xaxis.set_major_locator(FixedLocator([10.0**d for d in decades]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=12))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.grid(axis="y", which="major")
    ax.set_xlabel(f"Rows N\n{hardware}")
    ax.set_ylabel("Median time per query (ms)")

    handles: list[Line2D | tuple[Line2D, ...]] = [
        _mark_handle(
            colours["fp32"], FORMAT_MARKERS["fp32"], FIRST_RUN_MARK_PT, filled=True
        ),
        _mark_handle(
            colours["int8"], FORMAT_MARKERS["int8"], FIRST_RUN_MARK_PT, filled=True
        ),
        _format_pair(colours, "solid", filled=True),
        _format_pair(colours, HOST_DASHES, filled=False),
        Line2D(
            [],
            [],
            color=tokens.ink,
            linewidth=1.0,
            marker="D",
            markersize=REFERENCE_MARK_PT,
        ),
        _mark_handle(tokens.accent, "o", RING_MARK_PT, filled=False),
    ]
    labels = [
        "fp32",
        "8-bit",
        "GPU scan, top 10 untimed",
        "host scan, 16 threads, top 10 untimed",
        "8-bit query, select on GPU",
        "HNSW, 1 core: share wrong",
    ]
    legend = fig.legend(
        handles=handles,
        labels=labels,
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.5)},
        loc="upper left",
        bbox_to_anchor=(0.0, 1.0),
        bbox_transform=_band_row(fig, ax, 0),
        borderaxespad=0.0,
        ncols=2,
        fontsize="x-small",
    )
    legend.set_in_layout(False)
    save(fig, out_path)
    return fig


def draw_time_rows_figure(
    sources: Sources, results_dir: Path, figures_dir: Path
) -> list[str]:
    """results-8 from C1 run A, the judging C4 run's part 1 and the index run
    that judges H8 (c)."""
    path = figures_dir / TIME_ROWS_FIGURE
    if sources.c1_a is None:
        return _not_drawn(path, "no C1 results file")
    judged = judging_c4(results_dir)
    if judged.run is None or judged.run.synthetic is None:
        return _not_drawn(path, judged.reason)
    index = judging_index_timing(results_dir)
    if index.run is None:
        return _not_drawn(path, index.reason)
    c1_gpu = short_gpu(sources.c1_a.gpu_name)
    c4_gpu = short_gpu(judged.run.real.gpu_name)
    where = "1 core" if index.run.kind == "c3" else "1 core, shared node"
    hardware = f"GPU scans: {c1_gpu}; GPU query: {c4_gpu}; HNSW: {where}"
    plot_time_vs_rows(
        sources.c1_a,
        part_one(judged.run.synthetic),
        effort_times(index.run),
        config.OFFLINE_CORPUS_ROWS[-1],
        hardware,
        path,
    )
    return [
        f"wrote {shown_path(path)} from {sources.c1_a.path.name}, "
        f"{judged.run.synthetic.path.name} and {index.run.path.name}"
        + ("; the index run is PRELIMINARY" if index.preliminary else "")
    ]


def draw_c4_figures(results_dir: Path, figures_dir: Path) -> list[str]:
    """results-5 and results-6 from the C4 run the registered rule names."""
    gpu_path = figures_dir / GPU_INDEX_FIGURE
    phases_path = figures_dir / PHASES_FIGURE
    judged = judging_c4(results_dir)
    run = judged.run
    if run is None or run.synthetic is None:
        return [
            *_not_drawn(gpu_path, judged.reason),
            *_not_drawn(phases_path, judged.reason),
        ]
    gpu = short_gpu(run.real.gpu_name)
    when = "; PRELIMINARY until the cutoff" if judged.preliminary else ""
    said: list[str] = []
    plot_phases(part_one(run.synthetic), gpu, phases_path)
    said.append(f"wrote {shown_path(phases_path)} from {run.synthetic.path.name}{when}")
    index = judging_index_timing(results_dir)
    if index.run is None:
        return [*said, *_not_drawn(gpu_path, index.reason)]
    truth, corpus_rows = load_c4_truth()
    checked = h12([run], truth, corpus_rows)
    if checked is None:
        return [*said, *_not_drawn(gpu_path, f"{run.label} has not completed")]
    arms = [
        C4Arm(impl, arm_time(run.real, impl), checked.arm(run.label, impl).wrong_share)
        for impl in config.C4_REAL_IMPLS
    ]
    where = (
        "1 core, H100 node" if index.run.kind == "c3" else "1 core, shared H100 node"
    )
    # A cold query: the 8-bit codes' copy to the GPU (part 1's int8 scan at 10^6
    # rows, same job and GPU), then the variant whose fp32 rows stay on the host.
    copy_ms = part_one(run.synthetic)[("scan8", config.C4_H11_N)].phases["h2d_ms"]
    cold_ms = copy_ms + arm_time(run.real, "two_stage_gpu").median_ms
    plot_gpu_vs_index(effort_times(index.run), arms, where, gpu, gpu_path, cold_ms)
    wrong_path = figures_dir / WRONG_TIME_FIGURE
    plot_wrong_vs_time(effort_times(index.run), arms, where, gpu, wrong_path)
    for path in (gpu_path, wrong_path):
        said.append(
            f"wrote {shown_path(path)} from {run.real.path.name} and "
            f"{index.run.path.name}{when}"
            + ("; the index run is PRELIMINARY" if index.preliminary else "")
        )
    return said


def draw_rule_figure(figures_dir: Path) -> list[str]:
    """results-7-window-rule.pdf: H10 from the offline window rule summaries."""
    path = figures_dir / RULE_FIGURE
    if not window_rule.summary_path(config.OFFLINE_CORPUS_ROWS[-1]).exists():
        return _not_drawn(path, "no window rule summary at 10^6")
    window_rule.draw_figure(path)
    return [f"wrote {shown_path(path)} from the window rule summaries"]


def _not_drawn(path: Path, why: str) -> list[str]:
    """What to say for a figure that was not drawn; an older file is left alone."""
    said = [f"not drawn: {path.name} ({why})"]
    if path.exists():
        said.append(
            f"WARNING: {shown_path(path)} exists from an earlier run and was left "
            "as it is; it does not show the files read now"
        )
    return said


def draw_gpu_figures(sources: Sources, figures_dir: Path) -> list[str]:
    """Draw the figures whose files exist; return what there is to say."""
    said = list(sources.notes)
    if sources.c1_a is None:
        said += _not_drawn(figures_dir / TIME_FIGURE, "no C1 results file")
    else:
        model = (
            None
            if sources.c1_calibration is None
            else constants(sources.c1_calibration, config.SINGLE_GPU_DEVICE)
        )
        path = figures_dir / TIME_FIGURE
        if plot_time_vs_n(sources.c1_a, sources.c1_b, model, path) is None:
            said += _not_drawn(path, f"{sources.c1_a.path.name} has no gpu_warp row")
        else:
            said.append(
                f"wrote {shown_path(path)}"
                + ("" if sources.c1_b is not None else "; one run only")
                + (
                    ""
                    if model is not None
                    else "; NO model lines (the job's calibration file is absent)"
                )
            )
    if sources.c2 is None:
        said += _not_drawn(figures_dir / SHARD_FIGURE, "no C2 results file")
    else:
        path = figures_dir / SHARD_FIGURE
        if plot_shard_scaling(sources.c2, sources.c2_calibration, path) is None:
            said += _not_drawn(
                path,
                f"{sources.c2.path.name} has no gpu_shard row at a total of "
                f"{config.SHARD_TOTAL_N:,}",
            )
        else:
            said.append(
                f"wrote {shown_path(path)}"
                + (
                    ""
                    if sources.c2_calibration is not None
                    else "; NO model line (the job's calibration file is absent)"
                )
            )
    return said


def shown_path(path: Path) -> str:
    """Relative to the repository when inside it, absolute otherwise."""
    resolved = path.resolve()
    if resolved.is_relative_to(config.REPO_ROOT):
        return resolved.relative_to(config.REPO_ROOT).as_posix()
    return resolved.as_posix()


def save(fig: Figure, path: Path) -> None:
    """Write the figure at its exact size, with no creation date in the file,
    so the same tables always give the same bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", metadata={"CreationDate": None})


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=config.RESULTS_DIR,
        help="directory of the GPU result files (default: results/)",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=config.FIGURES_DIR,
        help="directory to write the figures to (default: docs/paper/midterm/figures/)",
    )
    args = parser.parse_args(argv)
    results_dir: Path = args.results_dir
    figures_dir: Path = args.figures_dir
    if (
        results_dir.resolve() != config.RESULTS_DIR.resolve()
        and figures_dir.resolve().is_relative_to(config.PAPER_DIR)
    ):
        print(
            f"error: {shown_path(figures_dir)} belongs to the paper, whose figures "
            "are drawn only from results/; with --results-dir, give --figures-dir "
            "outside docs/paper/midterm/",
            file=sys.stderr,
        )
        return 2
    path = figures_dir / WINDOW_FIGURE
    plot_window_vs_bits(path)
    print(f"wrote {shown_path(path)}")
    print(f"GPU result files: {shown_path(results_dir)}")
    sources = load_sources(results_dir)
    for line in draw_gpu_figures(sources, figures_dir):
        print(f"  {line}")
    for line in draw_time_rows_figure(sources, results_dir, figures_dir):
        print(f"  {line}")
    for line in draw_index_time_figure(results_dir, figures_dir):
        print(f"  {line}")
    for line in draw_c4_figures(results_dir, figures_dir):
        print(f"  {line}")
    for line in draw_rule_figure(figures_dir):
        print(f"  {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
