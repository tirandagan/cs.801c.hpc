"""The bytes model, and the table of predicted times for the pre-registration.

Section 8 of ai_docs/prep/midterm_predictions.md is filled from job C0's
calibration file before job C1 is submitted. This module prints those rows as
Markdown, ready to paste: the calibrated constants with their 95% intervals,
then for each N of "exact search over a shard" the predicted kernel, resident
and streamed time in both formats and the predicted ratio R(N). It prints and
does nothing else: the predictions file is edited by its author.

The model (predictions file, section 3; spec v2, section 23), for N candidates
of b bytes per element:

    T_kernel(N, b)   = t0 + N * DIMS * b / B_read
    T_resident(N, b) = T_kernel(N, b) + 4N / B_d2h
    T_streamed(N, b) = T_resident(N, b) + N * DIMS * b / B_h2d

Every constant is the median of its calibration repetitions. Nothing is fitted,
and no results file is read here. Which calibration rows are t0, B_read and the
copy rates is fixed in analysis/config.py (MODEL_*).

Usage, from the repository root:
    uv run --project analysis python -m analysis.predict_times results/<cal>.csv
"""

import argparse
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

from . import config
from .analyze import Summary, summarize
from .load_results import Calibration, NotMeasured, read_calibration

MS_PER_S: Final = 1e3
# Constants printed beside the registered table. They are not inputs of the model.
REPORTED_ONLY: Final[tuple[str, ...]] = (
    "B_read_int8", "B_h2d_256MiB", "B_d2h_256MiB", "t0_host", "t0_batched",
    "event_floor",
)  # fmt: skip
# Row labels as section 8 of the predictions file writes them.
TIMES: Final = "\N{MULTIPLICATION SIGN}"
N_LABELS: Final = {
    100_000: "10^5",
    300_000: f"3{TIMES}10^5",
    1_000_000: "10^6",
    3_000_000: f"3{TIMES}10^6",
}


# --- The model -------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Constants:
    """The calibrated constants of one device: medians of the repetitions."""

    t0_ms: float  # launch constant
    b_read: float  # read bandwidth from device memory, bytes per second
    b_h2d: float  # pinned copy rate, host to device, bytes per second
    b_d2h: float  # pinned copy rate, device to host, bytes per second


def constant_summary(
    calibration: Calibration, constant: str, gpu_index: int
) -> Summary:
    """Median and interval of one constant; NotMeasured without a 95% interval."""
    summary = summarize(calibration.reps(constant, gpu_index))
    if not summary.interval:
        raise NotMeasured(
            f"{calibration.path.name}: {summary.count} repetitions of {constant} on "
            f"gpu_index {gpu_index} give no 95% interval (at least 6 are needed)"
        )
    return summary


def constants(calibration: Calibration, gpu_index: int) -> Constants:
    def median(constant: str) -> float:
        value = float(np.median(calibration.reps(constant, gpu_index)))
        if not value > 0.0:
            raise ValueError(
                f"{calibration.path}: the median of {constant} on gpu_index "
                f"{gpu_index} is {value!r}; the model needs a positive constant"
            )
        return value

    return Constants(
        t0_ms=median(config.MODEL_T0),
        b_read=median(config.MODEL_B_READ),
        b_h2d=median(config.MODEL_B_H2D),
        b_d2h=median(config.MODEL_B_D2H),
    )


def model_ms(constants: Constants, n: float, fmt: str, scope: str) -> float:
    """Predicted time of one scan in a scope, in milliseconds."""
    scan_bytes = n * config.DIMS * config.BYTES_PER_ELEMENT[fmt]
    kernel = constants.t0_ms + MS_PER_S * scan_bytes / constants.b_read
    if scope == "kernel":
        return kernel
    resident = kernel + MS_PER_S * config.SCORE_BYTES * n / constants.b_d2h
    if scope == "resident":
        return resident
    if scope == "streamed":
        return resident + MS_PER_S * scan_bytes / constants.b_h2d
    raise ValueError(f"unknown scope {scope!r}; expected one of {config.SCOPES}")


def model_ratio(constants: Constants, n: float) -> float:
    """R(N): predicted fp32 kernel time over predicted int8 kernel time."""
    return model_ms(constants, n, "fp32", "kernel") / model_ms(
        constants, n, "int8", "kernel"
    )


# --- Numbers a reader can take in ----------------------------------------------
def significant(value: float, digits: int) -> str:
    """That many significant digits in fixed notation: 12.3, 0.00512, 1235."""
    if not math.isfinite(value):
        raise ValueError(f"expected a finite number, found {value!r}")
    if value == 0.0:
        return "0"
    exponent = math.floor(math.log10(abs(value)))
    decimals = digits - 1 - exponent
    rounded = round(value, decimals)
    # 9.996 at three digits rounds up to 10.0, which has one decimal, not two.
    if math.floor(math.log10(abs(rounded))) > exponent:
        decimals -= 1
    return f"{rounded:.{max(decimals, 0)}f}"


def interval_ends(lower: float, upper: float, digits: int) -> tuple[str, str]:
    """Both ends of an interval, with enough digits to tell them apart.

    A tight interval printed at the median's precision reads "12.0 to 12.0";
    up to two further significant digits are used until the ends differ.
    """
    low, high = significant(lower, digits), significant(upper, digits)
    for more in (digits + 1, digits + 2):
        if low != high:
            break
        low, high = significant(lower, more), significant(upper, more)
    return low, high


def time_scale(ms: float) -> tuple[float, str]:
    """Factor and unit that put a time in milliseconds between 1 and 1000."""
    if ms < 1e-3:
        return 1e6, "ns"
    if ms < 1.0:
        return 1e3, "us"
    if ms < 1e3:
        return 1.0, "ms"
    return 1e-3, "s"


def rate_scale(bytes_per_s: float) -> tuple[float, str]:
    """Factor and unit for a rate in bytes per second (decimal prefixes)."""
    if bytes_per_s < 1e9:
        return 1e-6, "MB/s"
    if bytes_per_s < 1e12:
        return 1e-9, "GB/s"
    return 1e-12, "TB/s"


def scale_for(constant: str, median: float) -> tuple[float, str]:
    """Display unit of a calibration constant, chosen from its median."""
    unit = config.CALIBRATION_UNITS[constant]
    if unit == "ms":
        return time_scale(median)
    if unit == "bytes_per_s":
        return rate_scale(median)
    raise ValueError(f"constant {constant!r} has the unit {unit!r}, which has no scale")


def _plain(unit: str) -> str:
    return "µs" if unit == "us" else unit


def _time(ms: float) -> str:
    factor, unit = time_scale(ms)
    return f"{significant(factor * ms, 4)} {_plain(unit)}"


def _constant_row(label: str, constant: str, summary: Summary) -> str:
    factor, unit = scale_for(constant, summary.median)
    low, high = interval_ends(factor * summary.lower, factor * summary.upper, 3)
    return (
        f"| {label} | {significant(factor * summary.median, 3)} {_plain(unit)} | "
        f"{low} to {high} {_plain(unit)} |"
    )


# --- The table -------------------------------------------------------------------
def markdown(calibration: Calibration, gpu_index: int) -> str:
    registered = (
        ("t0", config.MODEL_T0),
        ("B_h2d", config.MODEL_B_H2D),
        ("B_d2h", config.MODEL_B_D2H),
        ("B_read", config.MODEL_B_READ),
    )
    reps = {calibration.reps(name, gpu_index).size for _, name in registered}
    count = "/".join(str(value) for value in sorted(reps))
    lines = [
        f"**Calibrated constants (from `{calibration.path.name}`, device "
        f"{gpu_index}, {count} repetitions each; decimal units, 1 GB = 10^9 bytes)**",
        "",
        "| Constant | Median | 95% interval |",
        "|---|---|---|",
    ]
    for label, name in registered:
        lines.append(
            _constant_row(label, name, constant_summary(calibration, name, gpu_index))
        )

    model = constants(calibration, gpu_index)
    lines += [
        "",
        "**Predicted times and ratio**",
        "",
        "| N | T_kernel fp32 | T_kernel int8 | R(N) | T_resident fp32 | "
        "T_resident int8 | T_streamed fp32 | T_streamed int8 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for n in config.SHARD_NS:
        cells = [
            N_LABELS[n],
            _time(model_ms(model, n, "fp32", "kernel")),
            _time(model_ms(model, n, "int8", "kernel")),
            f"{model_ratio(model, n):.3f}",
            _time(model_ms(model, n, "fp32", "resident")),
            _time(model_ms(model, n, "int8", "resident")),
            _time(model_ms(model, n, "fp32", "streamed")),
            _time(model_ms(model, n, "int8", "streamed")),
        ]
        lines.append("| " + " | ".join(cells) + " |")

    lines += [
        "",
        "**Measured in the same file, not inputs of the model**",
        "",
        "| Constant | Median | 95% interval |",
        "|---|---|---|",
    ]
    for name in REPORTED_ONLY:
        lines.append(
            _constant_row(name, name, constant_summary(calibration, name, gpu_index))
        )
    read_fp32 = float(np.median(calibration.reps("B_read_fp32", gpu_index)))
    read_int8 = float(np.median(calibration.reps("B_read_int8", gpu_index)))
    lines += [
        "",
        f"B_read_int8 / B_read_fp32 = {read_int8 / read_fp32:.3f} (section 2 claims "
        "one read bandwidth for both formats; a check, not a registered test).",
    ]
    return "\n".join(lines)


def notes(calibration: Calibration, gpu_index: int) -> str:
    devices = calibration.devices()
    lines = [
        f"Model inputs, as rows of the calibration file: t0 = {config.MODEL_T0}, "
        f"B_read = {config.MODEL_B_READ} for both formats (predictions file, "
        "section 9, 2026-10-05),",
        f"B_h2d = {config.MODEL_B_H2D}, B_d2h = {config.MODEL_B_D2H}. The "
        "predictions file measures copies of 256 MiB and 1 GiB and does not say "
        "which the model uses;",
        "the 1 GiB rows are used here (analysis/config.py, MODEL_B_H2D and "
        "MODEL_B_D2H). Enter that choice in section 9 before job C0 is submitted.",
    ]
    if len(devices) > 1:
        lines.append(
            f"The file holds devices {list(devices)}; the table is for device "
            f"{gpu_index} (--gpu-index)."
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "calibration", type=Path, help="a calibration CSV written by bin/vecsim"
    )
    parser.add_argument(
        "--gpu-index", type=int, default=0, help="device of the file (default 0)"
    )
    args = parser.parse_args(argv)
    path: Path = args.calibration
    gpu_index: int = args.gpu_index
    try:
        calibration = read_calibration(path)
    except FileNotFoundError:
        print(f"error: no such file: {path}", file=sys.stderr)
        return 1
    if gpu_index not in calibration.devices():
        print(
            f"error: {path} has no gpu_index {gpu_index}; found "
            f"{list(calibration.devices())}",
            file=sys.stderr,
        )
        return 1
    try:
        table = markdown(calibration, gpu_index)
    except NotMeasured as missing:
        print(f"error: {missing}", file=sys.stderr)
        return 1
    print(table)
    print()
    print(notes(calibration, gpu_index))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
