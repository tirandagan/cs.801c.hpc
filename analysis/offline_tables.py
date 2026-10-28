"""Readers of the offline study's recorded tables (results/offline/).

The paper pipeline (make_results_tex, plot_paper) reads the summaries through
this module, so that the three ways a table can disappoint fail in one place:

  * a column is missing        -> KeyError listing expected and found columns;
  * a value is missing         -> ValueError naming the columns;
  * a filter does not match
    exactly one row            -> LookupError saying how many rows matched.

Nothing is guessed, nothing is filled in, and no file is written here.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pandas as pd

from . import config

# Column -> dtype, for the columns the paper pipeline reads. A table may hold
# more columns; these must exist.
ERROR_COLUMNS: Final[Mapping[str, str]] = {
    "corpus_rows": "int64",
    "eps": "float64",
    "pooled_sigma": "float64",
    "violations": "int64",
    "worst_err_over_bound": "float64",
    "rms_ratio": "float64",
}
WINDOW_COLUMNS: Final[Mapping[str, str]] = {
    "corpus_rows": "int64",
    "family": "string",
    "bits": "int64",
    "bytes_per_vector": "int64",
    "eps": "float64",
    "k": "int64",
    "bound_median": "float64",
    "w_cert_median": "float64",
    "w_cert_max": "int64",
    "w_cert_counted_median": "float64",
    "w_99": "float64",
    "w_needed_max": "int64",
    "cert_ok_rate": "float64",
    "exception_rows": "int64",
    "recall_r1": "float64",
}
WINDOW_QUERY_COLUMNS: Final[Mapping[str, str]] = {
    "family": "string",
    "bits": "int64",
    "k": "int64",
    "query": "int64",
    "w_cert_counted": "int64",
    "w_needed": "int64",
    "recall_r1": "float64",  # the 8-bit scan's own top K, before any rescoring
}
COMPRESS_COLUMNS: Final[Mapping[str, str]] = {
    "eps": "float64",
    "quantity": "string",
    "value": "float64",
}
SZ_COLUMNS: Final[Mapping[str, str]] = {
    "eps": "float64",
    "compressor": "string",
    "max_abs_err": "float64",
    "ratio_vs_fp32": "float64",
}
ANN_COLUMNS: Final[Mapping[str, str]] = {
    "corpus_rows": "int64",
    "family": "string",
    "build": "string",
    "effort_name": "string",
    "effort": "int64",
    "is_default": "int64",
    "queries": "int64",
    "recall_tol": "float64",
    "recall_strict": "float64",
    "miss_queries_tol": "int64",
    "worst_recall_tol": "float64",
    "vectors_read_median": "float64",
}

# The codes of the window study: "the 8-bit code" is the primary code (one
# global bin width); the other widths are the bit ladder at the same clip range.
PRIMARY_FAMILY: Final = "global"
# The compression study's second run. It repeats every row of the first files
# and adds the block-wise bit shuffle (see analysis/study_compress.py).
COMPRESS_TAG: Final = "r2"
LADDER_FAMILY: Final = "ladder"
PRIMARY_BITS: Final = 8
CODE_BITS: Final = (1, 4, 8, 16)  # bits per element of every code studied


@dataclass(frozen=True, slots=True)
class Table:
    """Rows of one recorded file, with lookups that refuse to guess."""

    path: Path
    frame: pd.DataFrame

    def where(self, **equals: str | int) -> "Table":
        """The rows whose columns equal the given values; at least one."""
        keep = pd.Series(True, index=self.frame.index)
        for column, wanted in equals.items():
            keep &= self.frame[column] == wanted
        rows = self.frame[keep]
        if rows.empty:
            raise LookupError(f"{self.path}: no row matches {equals}")
        return Table(self.path, rows)

    def one(self, **equals: str | int) -> "Table":
        """The single row matching the filter; any other count is an error."""
        rows = self.where(**equals) if equals else self
        if len(rows.frame) != 1:
            raise LookupError(
                f"{self.path}: {len(rows.frame)} rows match {equals}; "
                "expected exactly 1"
            )
        return rows

    def number(self, column: str) -> float:
        """The value of a column in a one-row table."""
        if len(self.frame) != 1:
            raise LookupError(
                f"{self.path}: {column!r} asked of {len(self.frame)} rows; "
                "expected exactly 1"
            )
        return float(self.frame[column].iloc[0])

    def numbers(self, column: str) -> list[float]:
        """Every value of a column, in file order."""
        return [float(v) for v in self.frame[column]]

    def constant(self, column: str) -> float:
        """The value a column holds in every row; an error when rows differ."""
        distinct = sorted(set(self.numbers(column)))
        if len(distinct) != 1:
            raise ValueError(
                f"{self.path}: {column!r} should hold one value, found {distinct}"
            )
        return distinct[0]

    def distinct(self, column: str) -> int:
        """Number of distinct values in a column."""
        return int(self.frame[column].nunique())


def read_table(path: Path, columns: Mapping[str, str]) -> Table:
    """Read the named columns with fixed dtypes; fail fast when one is absent."""
    found = [str(name) for name in pd.read_csv(path, nrows=0).columns]
    missing = [name for name in columns if name not in found]
    if missing:
        raise KeyError(
            f"{path}: missing columns {missing}; "
            f"expected {list(columns)}, found {found}"
        )
    frame = pd.read_csv(path, usecols=list(columns), dtype=dict(columns))
    if frame.empty:
        raise ValueError(f"{path}: no rows")
    holes = [name for name in columns if bool(frame[name].isna().any())]
    if holes:
        raise ValueError(f"{path}: missing values in columns {holes}")
    return Table(path, frame)


def _offline(name: str) -> Path:
    return config.OFFLINE_RESULTS_DIR / name


def error_grid_summary(nominal_rows: int) -> Table:
    """H3 on the pre-registered eps grid: one row per eps."""
    return read_table(
        _offline(f"error_rows{nominal_rows:07d}_summary.csv"), ERROR_COLUMNS
    )


def error_chosen_summary(nominal_rows: int) -> Table:
    """H3 at the chosen eps: one row."""
    return read_table(
        _offline(f"error_rows{nominal_rows:07d}_chosen_summary.csv"), ERROR_COLUMNS
    )


def window_chosen_summary(nominal_rows: int) -> Table:
    """H4 at the chosen eps: one row per (family, bits, K)."""
    return read_table(
        _offline(f"window_rows{nominal_rows:07d}_chosen_summary.csv"), WINDOW_COLUMNS
    )


def window_chosen_summaries() -> dict[int, Table]:
    """The window study at every offline corpus size, by nominal rows.

    The sizes are compared with one another, so the primary code must be the
    same code (the same eps) in all of them.
    """
    window = {rows: window_chosen_summary(rows) for rows in config.OFFLINE_CORPUS_ROWS}
    eps = {
        rows: table.where(family=PRIMARY_FAMILY, bits=PRIMARY_BITS).constant("eps")
        for rows, table in window.items()
    }
    if len(set(eps.values())) != 1:
        raise ValueError(f"the window tables were run at different eps: {eps}")
    return window


def window_chosen_queries(nominal_rows: int) -> Table:
    """H4 at the chosen eps: one row per (family, bits, K, query)."""
    return read_table(
        _offline(f"window_rows{nominal_rows:07d}_chosen.csv"), WINDOW_QUERY_COLUMNS
    )


def compress_quantities(nominal_rows: int) -> Table:
    """H5, entropy and lossless stages: one row per measured quantity."""
    return read_table(
        _offline(f"compress_rows{nominal_rows:07d}_{COMPRESS_TAG}.csv"),
        COMPRESS_COLUMNS,
    )


def sz_summary(nominal_rows: int) -> Table:
    """H5, SZ3 and SZx: one row per (compressor, configuration, layout)."""
    return read_table(
        _offline(f"compress_sz_rows{nominal_rows:07d}_summary.csv"), SZ_COLUMNS
    )


def ann_summary_path(nominal_rows: int) -> Path:
    return _offline(f"ann_rows{nominal_rows:07d}_summary.csv")


def ann_summary(nominal_rows: int) -> Table:
    """H8: one row per (index part, search effort), exhaustive control rows included."""
    return read_table(ann_summary_path(nominal_rows), ANN_COLUMNS)


def code_family(bits: int) -> str:
    return PRIMARY_FAMILY if bits == PRIMARY_BITS else LADDER_FAMILY


def code_row(window: Table, bits: int, k: int) -> Table:
    """The row of the code with that many bits per element, at one K."""
    return window.one(family=code_family(bits), bits=bits, k=k)


def w99_from_queries(per_query: Table, bits: int, k: int) -> float:
    """Smallest window that was enough for at least 99% of the queries.

    Taken from the per-query records, not from the summary's ``w_99`` column:
    the summary files written before 2026-10-05 hold the next order statistic
    up (the 991st of 1,000 where this is the 990th).
    """
    needed = sorted(
        per_query.where(family=code_family(bits), bits=bits, k=k).numbers("w_needed")
    )
    return needed[math.ceil(0.99 * len(needed)) - 1]
