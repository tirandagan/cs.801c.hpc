"""Draw the paper's data figures from the recorded results (Task 006, Phase 4).

Every figure is vector PDF at final size (one IEEEtran column, 3.5 in), styled
by analysis/benchmark.mplstyle alone, and written to report/midterm/figures/
as results-<n>-<slug>.pdf. A figure shows recorded values only: where a value
does not exist, nothing is drawn in its place.

Drawn today, from the offline study (results/offline/):
  results-2-window-vs-bits.pdf   certified and needed window against the
                                 bits per element of the code, at K = 10

Not drawn: the two figures of the GPU measurements (time against N, scan time
against the number of GPUs). Their CSVs do not exist until jobs C1 and C2 have
run, and this module has no code that could draw them without data.

Usage, from the repository root:
    uv run --project analysis python -m analysis.plot_paper
"""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
from matplotlib.transforms import (
    ScaledTranslation,
    Transform,
    blended_transform_factory,
)
from matplotlib.typing import FillStyleType

from . import config
from . import offline_tables as tables

WINDOW_FIGURE: Final = "results-2-window-vs-bits.pdf"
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


def save(fig: Figure, path: Path) -> None:
    """Write the figure at its exact size, with no creation date in the file,
    so the same tables always give the same bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", metadata={"CreationDate": None})


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.parse_args(argv)
    path = config.FIGURES_DIR / WINDOW_FIGURE
    plot_window_vs_bits(path)
    print(f"wrote {path.relative_to(config.REPO_ROOT).as_posix()}")
    print(
        "not drawn: the figures of the GPU measurements "
        "(no results/*.csv from jobs C1 and C2 yet)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
