r"""Result keys of the GPU measurements, for analysis/make_results_tex.py.

Calibration, H1, H2, H6, H7, the tree kernel and the platform, computed from
the files jobs C0, C1 and C2 write to results/ and from nothing else. The
registered tests are those of docs/spec/midterm_predictions.md; where that
file and a looser description differ, that file wins.

Which file feeds which keys:

  cal.*                 the newest C1 calibration file, else the newest C0 one
  h1.* h2.* h6.* tree.* the newest C1 run A (<stamp>_c1a) and the run B of the
                        same job (<stamp>_c1b); the model of H1 reads the
                        calibration file of that job (<stamp>_c1cal) only
  h7.*                  the newest C2 sweep (<stamp>_c2)
  platform.*            the job-level columns of those results files

A file that is absent defines nothing: its keys stay undefined and the paper
prints PENDING for them. A file that is present but does not hold a needed
configuration is handled the same way, key by key, and said so in the notes.

Two runs (predictions file, section 1, rule 4). Each run of C1 is analysed on
its own. A verdict is Holds or Refuted only if both runs give it; otherwise it
is Unresolved. For numbers, ``<key>.a`` and ``<key>.b`` hold the two runs'
values. The unsuffixed key, which the paper quotes, is run A's value for a
single point, and the extreme over both runs for the keys that are a largest
or smallest value over the sweep.

Where the CSV is not enough. Whether the allowed CPUs are local to the GPU (H2)
cannot be read from a results row: the row records ``cpus_allowed`` but not the
GPU's local CPU list. That list is taken from the job's own log,
results/slurm-<job_id>.out, where the binary prints it; without the log the H2
verdict is left undefined. No other key reads a log.
"""

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Final, Protocol

import numpy as np
import numpy.typing as npt

from . import config
from .analyze import (
    Ratio,
    composed_times,
    interval_of,
    ratio_of_medians,
    scope_times,
    wall_times,
)
from .load_results import Block, NotMeasured, Run, Sources
from .predict_times import (
    Constants,
    constant_summary,
    constants,
    interval_ends,
    model_ms,
    model_ratio,
    scale_for,
    significant,
    time_scale,
)

# Refutation thresholds, as registered in docs/spec/midterm_predictions.md.
H1_TOLERANCE: Final = 0.20  # D > 0.20 refutes; D < -0.20 is a calibration failure
H1_RATIO_FLOOR: Final = 3.0  # upper end of the interval of R(N) below 3.0 refutes
H1_SMALL_N_RATIO: Final = 1.5  # R(N) <= 1.5 at N <= 10^3: registered, no rule
H6_TOLERANCE: Final = 0.20  # |executed - composed| / composed above 0.20 refutes
H7_EFFICIENCY_FLOOR: Final = 0.8  # upper end of the interval of E(4) below 0.8
H7_WEAK_CEILING: Final = 1.25  # T4(4x10^6) / T1(10^6): registered, no rule

HEADLINE_N: Final = 1_000_000
SMALL_N: Final = 1_000
CALIBRATION_DEVICE: Final = config.SINGLE_GPU_DEVICE
CALIBRATION_KEYS: Final[Mapping[str, str]] = {
    "t0": config.MODEL_T0,
    "bh2d": config.MODEL_B_H2D,
    "bd2h": config.MODEL_B_D2H,
    "bread": config.MODEL_B_READ,
}
# What the job log records that no CSV column does (jobs/*.sbatch sections
# job, cpu, toolchain, identity, limits, gpu_static, binding; the run header).
LOG_BIND_LINE: Final = re.compile(
    r"^bind_command=numactl --physcpubind=(?P<cpus>[\d,\-]+)"
)
LOG_PLACEMENT_VERDICT: Final = re.compile(
    r"^placement=(?P<verdict>local|SPLIT|unknown)"
)
LOG_DEVICE_LINE: Final = re.compile(r"^gpu 0: .* memory=(?P<gib>[\d.]+) GiB")
LOG_GPU_STATIC_ROW: Final = re.compile(r"^0, GPU-")
# The line the binary prints in every run header (src/main.cpp, print_header).
LOG_PLACEMENT_LINE: Final = re.compile(
    r"^cpus_allowed=(?P<allowed>\S+) processors=\d+ "
    r"gpu0_local_cpulist=(?P<local>\S+) gpu0_numa_node=(?P<node>\S+)\s*$"
)
TEX_SPECIAL: Final[Mapping[str, str]] = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


class KeySink(Protocol):
    """Where the definitions go (make_results_tex.Definitions)."""

    def add(self, key: str, value: str) -> None: ...


class Verdict(Enum):
    HOLDS = "Holds"
    REFUTED = "Refuted"
    UNRESOLVED = "Unresolved"

    @property
    def sentence(self) -> str:
        """The verdict as the end of a sentence: "H1 holds", "H1 is refuted"."""
        return {
            Verdict.HOLDS: "holds",
            Verdict.REFUTED: "is refuted",
            Verdict.UNRESOLVED: "is unresolved",
        }[self]


# --- LaTeX formatting --------------------------------------------------------
def tex_escape(text: str) -> str:
    return "".join(TEX_SPECIAL.get(character, character) for character in text)


def tex_number(value: float, digits: int) -> str:
    """Significant digits, with LaTeX thousands separators from 1,000 up."""
    if abs(value) >= 1000.0:
        return f"{round(value):,}".replace(",", "{,}")
    return significant(value, digits)


def tex_unit(unit: str) -> str:
    return r"\ensuremath{\mu}s" if unit == "us" else unit


def tex_time(ms: float, digits: int) -> str:
    """A time with the unit that keeps it between 1 and 1000: 12.34~ms."""
    factor, unit = time_scale(ms)
    return f"{tex_number(factor * ms, digits)}~{tex_unit(unit)}"


def tex_magnitude_percent(fraction: float, decimals: int) -> str:
    r"""The size of a relative difference, without its sign: 12.3\%.

    The paper's sentences read "a difference of ..." and "within ... of the
    model"; which way a difference goes is printed in the generator's notes.
    """
    return rf"{abs(100.0 * fraction):.{decimals}f}\%"


def tex_interval(lower: str, upper: str) -> str:
    return f"{lower} to {upper}"


def tex_fixed_interval(lower: float, upper: float, decimals: int) -> str:
    """An interval at fixed decimals, with up to two more until the ends differ."""
    low, high = f"{lower:.{decimals}f}", f"{upper:.{decimals}f}"
    for more in (decimals + 1, decimals + 2):
        if low != high:
            break
        low, high = f"{lower:.{more}f}", f"{upper:.{more}f}"
    return tex_interval(low, high)


def tex_cpu_list(cpus_allowed: str) -> str:
    """The column's CPU list as LaTeX, ranges with an en dash: 48--63, 96."""
    return tex_escape(cpus_allowed).replace("-", "--").replace(",", ", ")


# --- What one run gives --------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Value:
    number: float  # what an extreme over both runs is chosen by
    text: str  # the LaTeX value


@dataclass(slots=True)
class Tally:
    """Outcome of a registered test over its points, in one run."""

    refuted: bool = False
    invalid: bool = False  # a comparison that rule 5 declares invalid
    missing: bool = False  # a point the run does not hold

    def verdict(self) -> Verdict | None:
        """None: the run cannot give a verdict (a point was not measured)."""
        if self.refuted:
            return Verdict.REFUTED
        if self.invalid:
            return Verdict.UNRESOLVED
        if self.missing:
            return None
        return Verdict.HOLDS


@dataclass(slots=True)
class RunKeys:
    """Keys and per-run verdicts computed from one results file."""

    name: str
    values: dict[str, Value] = field(default_factory=dict)
    texts: dict[str, str] = field(default_factory=dict)  # keys that are not numbers
    verdicts: dict[str, Verdict | None] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def put(self, key: str, number: float, text: str) -> None:
        self.values[key] = Value(number, text)

    def note(self, text: str) -> None:
        self.notes.append(f"{self.name}: {text}")

    def attempt(self, what: str, compute: Callable[[], None]) -> bool:
        """Run a group of definitions; a value not measured leaves them out."""
        try:
            compute()
        except NotMeasured as missing:
            self.note(f"not defined: {what}: {missing}")
            return False
        return True


def _median(times: npt.NDArray[np.float64]) -> float:
    return float(np.median(times))


def _single_pass(block: Block) -> Block:
    """A block whose wall time is one pass; batched launches make it several."""
    if block.batch_m != 1:
        raise NotMeasured(
            f"{block.key.label()}: batch_m is {block.batch_m}, so total_ms covers "
            "several launches and is not the time of one pass"
        )
    return block


# --- H1 ------------------------------------------------------------------------
def h1_keys(run: Run, model: Constants | None, keys: RunKeys) -> None:
    """The bytes model against gpu_warp at N >= 10^5, and the format ratio.

    Registered test: refuted if D = (measured - model) / model exceeds 0.20 at
    any point of {fp32, int8} x SHARD_NS in the kernel or resident scope, or if
    the upper end of the bootstrap interval of R(N) is below 3.0 at any of those
    N. A point more than 20% below the model is a calibration failure (rule 5):
    that comparison is invalid, and a run with one cannot be said to hold.
    """
    tally = Tally()
    if model is None:
        tally.missing = True
        keys.note(
            "not defined: H1 model comparison: the job's calibration file is absent"
        )

    def deviation_key(scope: str, key: str) -> None:
        worst: float | None = None
        complete = model is not None
        below: list[str] = []
        points: list[str] = []
        by_format: dict[str, list[float]] = {fmt: [] for fmt in config.FORMATS}
        for fmt in config.FORMATS:
            for n in config.SHARD_NS:
                block = run.find("gpu_warp", fmt, n)
                if block is None or model is None:
                    complete = False
                    continue
                predicted = model_ms(model, n, fmt, scope)
                deviation = (_median(scope_times(block, scope)) - predicted) / predicted
                points.append(f"{fmt} N={n}: {100.0 * deviation:+.1f}%")
                if deviation > H1_TOLERANCE:
                    tally.refuted = True
                elif deviation < -H1_TOLERANCE:
                    tally.invalid = True
                    below.append(f"{fmt} N={n}: {100.0 * deviation:.1f}%")
                if worst is None or abs(deviation) > abs(worst):
                    worst = deviation
                by_format[fmt].append(deviation)
        if points:
            keys.note(f"H1 D, {scope} scope: {'; '.join(points)}")
        if below:
            keys.note(
                f"calibration failure (rule 5): the {scope} time of gpu_warp is more "
                f"than {100.0 * H1_TOLERANCE:.0f}% below the model at {len(below)} "
                f"points ({'; '.join(below)}); those comparisons are invalid"
            )
        if not complete or worst is None:
            tally.missing = True
            if model is not None:
                keys.note(
                    f"not defined: {key}: a gpu_warp point at N >= 10^5 is absent"
                )
            return
        keys.put(key, abs(worst), tex_magnitude_percent(worst, 1))
        if scope == "kernel":
            # Per format, so the text can say which format left the model.
            for fmt, deviations in by_format.items():
                largest = max(deviations, key=abs)
                smallest = min(deviations, key=abs)
                keys.put(
                    f"h1.dev.{fmt}.max", abs(largest), tex_magnitude_percent(largest, 1)
                )
                keys.put(
                    f"h1.dev.{fmt}.min",
                    abs(smallest),
                    tex_magnitude_percent(smallest, 1),
                )

    deviation_key("kernel", "h1.dev.max")
    deviation_key("resident", "h1.dev.resident.max")

    def ratio(n: int) -> Ratio:
        fp32 = run.require("gpu_warp", "fp32", n)
        int8 = run.require("gpu_warp", "int8", n)
        return ratio_of_medians(
            scope_times(fp32, "kernel"), scope_times(int8, "kernel")
        )

    ratios: list[str] = []
    for n in config.SHARD_NS:
        try:
            at = ratio(n)
        except NotMeasured:
            tally.missing = True
            continue
        ratios.append(f"N={n}: {at.value:.3f} [{at.lower:.3f}, {at.upper:.3f}]")
        if at.upper < H1_RATIO_FLOOR:
            tally.refuted = True
    if ratios:
        keys.note(f"H1 R(N) with its 95% bootstrap interval: {'; '.join(ratios)}")

    def headline() -> None:
        at = ratio(HEADLINE_N)
        keys.put("h1.ratio.n1e6", at.value, f"{at.value:.2f}")
        keys.put(
            "h1.ratio.n1e6.ci", at.value, tex_fixed_interval(at.lower, at.upper, 2)
        )

    def small() -> None:
        at = ratio(SMALL_N)
        keys.put("h1.ratio.n1e3", at.value, f"{at.value:.2f}")
        if at.value > H1_SMALL_N_RATIO:
            keys.note(
                f"R(10^3) = {at.value:.2f} is above {H1_SMALL_N_RATIO}, the value "
                "registered without a refutation rule"
            )

    keys.attempt("h1.ratio.n1e6, h1.ratio.n1e6.ci", headline)
    keys.attempt("h1.ratio.n1e3", small)
    if model is not None:
        keys.texts["h1.ratio.model.n1e6"] = f"{model_ratio(model, HEADLINE_N):.2f}"
    keys.verdicts["h1"] = tally.verdict()


# --- H2 ------------------------------------------------------------------------
def parse_cpu_list(text: str) -> tuple[int, ...] | None:
    """Expand "0-3,8" to (0, 1, 2, 3, 8); None when it is not a CPU list."""
    cpus: list[int] = []
    for part in text.split(","):
        ends = part.split("-")
        if not 1 <= len(ends) <= 2 or not all(end.isdecimal() for end in ends):
            return None
        low, high = int(ends[0]), int(ends[-1])
        if high < low:
            return None
        cpus.extend(range(low, high + 1))
    return tuple(cpus)


@dataclass(frozen=True, slots=True)
class Placement:
    """Where the CPU arm could run, and whether that is next to the GPU."""

    cpus_allowed: str  # the column, as written
    allowed: tuple[int, ...] | None  # None: the column holds no CPU list
    local: tuple[int, ...] | None  # the GPU's local CPUs; None: not established
    source: str  # where ``local`` came from, or why it is missing

    @property
    def local_count(self) -> int | None:
        if self.allowed is None or self.local is None:
            return None
        return sum(1 for cpu in self.allowed if cpu in self.local)

    @property
    def is_local(self) -> bool | None:
        """True: every allowed CPU is local to the GPU. None: not established."""
        if self.allowed is None or self.local_count is None:
            return None
        return self.local_count == len(self.allowed)


def job_log(run: Run, results_dir: Path) -> Path:
    return results_dir / config.SLURM_LOG_NAME.format(job_id=run.job_id)


def read_placement(run: Run, results_dir: Path) -> Placement:
    """Where the CPU arm ran, from the job's log in the results directory.

    The cpus_allowed column of the recorded files holds the process's list cut
    at its first "-" ("16" for CPUs 16-31), so the column is not read for the
    list. The log holds three things the binary and the job script printed:
    the numactl bind line (the CPUs the binary was confined to), the GPU's
    local CPU list from the run header, and the binary's own placement verdict
    (src/main.cpp, placement(): local when every allowed CPU is in the GPU's
    list, split otherwise). The verdict decides; the lists are reported.
    """
    log = job_log(run, results_dir)

    def result(
        allowed: tuple[int, ...] | None, local: tuple[int, ...] | None, source: str
    ) -> Placement:
        return Placement(run.cpus_allowed, allowed, local, source)

    if not log.is_file():
        return result(None, None, f"{log.name} is not in the results directory")
    allowed: tuple[int, ...] | None = None
    locals_seen: set[str] = set()
    verdicts: list[str] = []
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        bind = LOG_BIND_LINE.match(line)
        if bind is not None:
            allowed = parse_cpu_list(bind["cpus"])
        header = LOG_PLACEMENT_LINE.match(line)
        if header is not None:
            locals_seen.add(header["local"])
        verdict = LOG_PLACEMENT_VERDICT.match(line)
        if verdict is not None:
            verdicts.append(verdict["verdict"])
    if not verdicts:
        return result(allowed, None, f"{log.name} holds no placement= line")
    if len(locals_seen) != 1:
        return result(
            allowed,
            None,
            f"{log.name} has {len(locals_seen)} distinct gpu0_local_cpulist "
            "values; expected 1",
        )
    local = parse_cpu_list(locals_seen.pop())
    if local is None or "unknown" in verdicts:
        return result(allowed, None, f"{log.name}: the binary could not place the GPU")
    if allowed is None:
        # No numactl line: the binary ran on the allocation as given. Its verdict
        # still says whether that was local; the list itself is not recorded.
        allowed = local if all(v == "local" for v in verdicts) else ()
    return result(
        allowed,
        local,
        f"bind line and placement={'/'.join(dict.fromkeys(verdicts))} from {log.name}",
    )


def compress_cpu_list(cpus: Sequence[int]) -> str:
    """(16, 17, 18, 31) -> "16--18, 31", for LaTeX."""
    runs: list[str] = []
    start = prev = None
    for cpu in sorted(cpus):
        if start is None:
            start = prev = cpu
        elif prev is not None and cpu == prev + 1:
            prev = cpu
        else:
            runs.append(f"{start}--{prev}" if start != prev else f"{start}")
            start = prev = cpu
    if start is not None:
        runs.append(f"{start}--{prev}" if start != prev else f"{start}")
    return ", ".join(runs)


def placement_phrase(placement: Placement, threads: int) -> str | None:
    """The end of "With the CPU threads placed on ..."; None when nothing is known."""
    if placement.allowed is None:
        return None
    cores = len(placement.allowed)
    cpus = compress_cpu_list(placement.allowed)
    if placement.is_local is None:
        return f"{cores} allowed cores (CPUs {cpus})"
    if placement.is_local:
        if cores == threads:
            return f"{cores} cores on the GPU's NUMA node (CPUs {cpus})"
        return (
            f"{threads} threads on {cores} cores of the GPU's NUMA node (CPUs {cpus})"
        )
    return f"{cores} cores, {placement.local_count} of them on the GPU's NUMA node"


def h2_keys(run: Run, results_dir: Path, keys: RunKeys) -> None:
    """Streamed gpu_warp against cpu_simd_omp at 16 threads, every N, both formats.

    Registered test: refuted if at any N, in either format, the GPU's interval
    lies entirely below the CPU's (order-statistic intervals of the two
    medians). Unresolved, with the placement reported, if the 16 CPU threads
    were not on GPU-local cores. The ratios are descriptive; the test does not
    read them.
    """
    tally = Tally()
    threads = config.CPU_BASELINE_THREADS
    ran = sorted(
        {block.key.threads for block in run.blocks if block.key.impl == "cpu_simd_omp"}
    )
    ratios: list[float] = []
    points: list[str] = []
    for fmt in config.FORMATS:
        for n in config.SWEEP_NS:
            gpu = run.find("gpu_warp", fmt, n)
            cpu = run.find("cpu_simd_omp", fmt, n, threads=threads)
            if gpu is None or cpu is None:
                tally.missing = True
                continue
            gpu_times, cpu_times = (
                scope_times(gpu, "streamed"),
                scope_times(cpu, "kernel"),
            )
            ratios.append(_median(gpu_times) / _median(cpu_times))
            points.append(f"{fmt} N={n}: {ratios[-1]:.3g}")
            try:
                gpu_upper = interval_of(gpu, gpu_times).upper
                cpu_lower = interval_of(cpu, cpu_times).lower
            except NotMeasured as missing:
                tally.missing = True
                keys.note(f"H2 interval test not applied: {missing}")
                continue
            if gpu_upper < cpu_lower:
                tally.refuted = True
                keys.note(
                    f"H2 refuting point: {fmt} at N={n}: the GPU's streamed "
                    f"interval ends at {gpu_upper:.6f} ms, the CPU's starts at "
                    f"{cpu_lower:.6f} ms"
                )
    if points:
        keys.note(f"H2 streamed GPU / CPU at {threads} threads: {'; '.join(points)}")
    if len(ratios) == len(config.FORMATS) * len(config.SWEEP_NS):
        low, high = min(ratios), max(ratios)
        keys.put("h2.rel.min", low, tex_number(low, 3))
        keys.put("h2.rel.max", high, tex_number(high, 3))
    else:
        keys.note(
            "not defined: h2.rel.min, h2.rel.max: the run does not hold gpu_warp "
            f"and cpu_simd_omp at {threads} threads at every N in both formats "
            f"(cpu_simd_omp thread counts found: {ran})"
        )

    def resident() -> None:
        gpu = run.require("gpu_warp", "fp32", HEADLINE_N)
        cpu = run.require("cpu_simd_omp", "fp32", HEADLINE_N, threads=threads)
        value = _median(scope_times(gpu, "resident")) / _median(
            scope_times(cpu, "kernel")
        )
        keys.put("h2.resident.rel.n1e6", value, tex_number(value, 3))

    keys.attempt("h2.resident.rel.n1e6", resident)

    placement = read_placement(run, results_dir)
    # The phrase names the team that ran, which is smaller than 16 when the
    # allocation had fewer cores.
    team = threads if threads in ran or not ran else max(ran)
    phrase = placement_phrase(placement, team)
    if phrase is not None:
        keys.texts["h2.placement"] = phrase
    keys.note(f"CPU placement: cpus_allowed={run.cpus_allowed}; {placement.source}")
    if ran and threads not in ran:
        # The team was smaller than registered: the 16 threads could not be
        # bound to GPU-local cores.
        keys.note(f"H2: cpu_simd_omp ran {ran} threads, not {threads}: unresolved")
        keys.verdicts["h2"] = Verdict.UNRESOLVED
    elif placement.is_local is None:
        keys.note(
            "H2: no verdict, because it is not established that the allowed CPUs "
            "are local to the GPU"
        )
        keys.verdicts["h2"] = None
    elif not placement.is_local:
        keys.note("H2: split placement: unresolved")
        keys.verdicts["h2"] = Verdict.UNRESOLVED
    else:
        keys.verdicts["h2"] = tally.verdict()


# --- H6 and the tree kernel ------------------------------------------------------
def h6_keys(run: Run, keys: RunKeys) -> None:
    """two_stage: executed wall time against the sum of its seven phases.

    Registered test: refuted if |executed - composed| / composed exceeds 0.20
    at any point of TWO_STAGE_NS x TWO_STAGE_WINDOWS (medians). The break-even
    ladder is reported and has no threshold.
    """
    tally = Tally()
    default_window = config.TWO_STAGE_WINDOWS[-1]

    def stage(n: int, window: int) -> Block:
        return _single_pass(run.require("two_stage", "int8", n, window_w=window))

    def difference(n: int, window: int) -> float:
        block = stage(n, window)
        composed = _median(composed_times(block))
        return (_median(wall_times(block)) - composed) / composed

    points: list[str] = []
    for n in config.TWO_STAGE_NS:
        for window in config.TWO_STAGE_WINDOWS:
            try:
                value = difference(n, window)
            except NotMeasured:
                tally.missing = True
                continue
            points.append(f"N={n} W={window}: {100.0 * value:+.1f}%")
            if abs(value) > H6_TOLERANCE:
                tally.refuted = True
    for window in config.TWO_STAGE_LADDER:  # reported; not part of the test
        try:
            value = difference(HEADLINE_N, window)
        except NotMeasured:
            continue
        points.append(f"N={HEADLINE_N} W={window} (ladder): {100.0 * value:+.1f}%")
    if points:
        keys.note(f"H6 executed against composed: {'; '.join(points)}")
    keys.verdicts["h6"] = tally.verdict()

    def times() -> None:
        block = stage(HEADLINE_N, default_window)
        executed, composed = _median(wall_times(block)), _median(composed_times(block))
        keys.put("h6.exec.n1e6", executed, tex_time(executed, 4))
        keys.put("h6.sum.n1e6", composed, tex_time(composed, 4))

    def phases() -> None:
        # Where the pipeline's time goes at the headline point: the host
        # selection on its own, and the five device-side phases together.
        block = stage(HEADLINE_N, default_window)
        select = _median(block.phase("select_ms"))
        device = _median(
            block.phase("kernel1_ms")
            + block.phase("d2h_ms")
            + block.phase("h2d2_ms")
            + block.phase("rescore_ms")
            + block.phase("d2h2_ms")
        )
        keys.put("h6.select.n1e6", select, tex_time(select, 3))
        keys.put("h6.device.n1e6", device, tex_time(device, 2))

    def difference_key(n: int, key: str) -> Callable[[], None]:
        def compute() -> None:
            value = difference(n, default_window)
            keys.put(key, value, tex_magnitude_percent(value, 1))

        return compute

    def scan_ms() -> float:
        scan = run.require("gpu_warp", "fp32", HEADLINE_N)
        return _median(scope_times(scan, "resident"))

    def relative() -> None:
        value = _median(wall_times(stage(HEADLINE_N, default_window))) / scan_ms()
        keys.put("h6.rel.fp32.n1e6", value, rf"{100.0 * value:.1f}\%")

    def break_even() -> None:
        scan = scan_ms()
        ladder = sorted({*config.TWO_STAGE_WINDOWS, *config.TWO_STAGE_LADDER})
        for window in ladder:
            if _median(wall_times(stage(HEADLINE_N, window))) >= scan:
                count = f"{window:,}".replace(",", "{,}")
                keys.put("h6.breakeven.n1e6", float(window), count)
                return
        widest = f"{ladder[-1]:,}".replace(",", "{,}")
        keys.put("h6.breakeven.n1e6", math.inf, f"more than {widest}")

    keys.attempt("h6.exec.n1e6, h6.sum.n1e6", times)
    keys.attempt("h6.select.n1e6, h6.device.n1e6", phases)
    keys.attempt("h6.diff.n1e6", difference_key(HEADLINE_N, "h6.diff.n1e6"))
    keys.attempt(
        "h6.diff.n3e6", difference_key(config.TWO_STAGE_NS[-1], "h6.diff.n3e6")
    )
    keys.attempt("h6.rel.fp32.n1e6", relative)
    keys.attempt("h6.breakeven.n1e6", break_even)


def tree_keys(run: Run, keys: RunKeys) -> None:
    """gpu_tree's two kernels over gpu_warp's one, fp32, at the tree's only N."""

    def compute() -> None:
        tree = run.require("gpu_tree", "fp32", config.TREE_N)
        warp = run.require("gpu_warp", "fp32", config.TREE_N)
        value = _median(scope_times(tree, "kernel")) / _median(
            scope_times(warp, "kernel")
        )
        keys.put("tree.rel.n1e5", value, tex_number(value, 3))

    keys.attempt("tree.rel.n1e5", compute)


def n_tag(n: int) -> str:
    """A corpus size as a key's name for it: 300000 -> n3e5."""
    exponent = math.floor(math.log10(n))
    return f"n{round(n / 10**exponent)}e{exponent}"


def scan_keys(run: Run, keys: RunKeys) -> None:
    """The scans of the time-against-rows figure (results-8), every N, both
    formats: cpu_simd_omp at 16 threads (its scoring time) and gpu_warp in the
    resident scope. Neither times a top-K pick."""
    for fmt in config.FORMATS:
        for n in config.SWEEP_NS:
            for key, block, scope in (
                (
                    f"c1.cpu16.{fmt}.{n_tag(n)}.ms",
                    run.find(
                        "cpu_simd_omp", fmt, n, threads=config.CPU_BASELINE_THREADS
                    ),
                    "kernel",
                ),
                (
                    f"c1.gpu.{fmt}.res.{n_tag(n)}.ms",
                    run.find("gpu_warp", fmt, n),
                    "resident",
                ),
            ):
                if block is None:
                    keys.note(f"not defined: {key}: not measured")
                    continue
                median = _median(scope_times(block, scope))
                keys.put(key, median, tex_number(median, 3))


def c1_run_keys(
    run: Run, model: Constants | None, results_dir: Path, name: str
) -> RunKeys:
    keys = RunKeys(name)
    h1_keys(run, model, keys)
    h2_keys(run, results_dir, keys)
    h6_keys(run, keys)
    tree_keys(run, keys)
    scan_keys(run, keys)
    return keys


# --- Two runs into one set of keys -----------------------------------------------
def _largest(values: Sequence[Value]) -> Value:
    return max(values, key=lambda value: value.number)


def _smallest(values: Sequence[Value]) -> Value:
    return min(values, key=lambda value: value.number)


# Keys that are an extreme over the sweep: the paper's value is the extreme
# over both runs. Every other key quotes run A.
EXTREMES: Final[Mapping[str, Callable[[Sequence[Value]], Value]]] = {
    "h1.dev.max": _largest,  # by magnitude: Value.number is |D|
    "h1.dev.resident.max": _largest,
    "h1.dev.fp32.max": _largest,
    "h1.dev.fp32.min": _smallest,
    "h1.dev.int8.max": _largest,
    "h1.dev.int8.min": _smallest,
    "h2.rel.min": _smallest,
    "h2.rel.max": _largest,
}


def combine_verdicts(first: Verdict | None, second: Verdict | None) -> Verdict | None:
    """Rule 4: a verdict needs both runs to give it; otherwise unresolved.

    None when run A gives no verdict at all: the test was not carried out, and
    the key stays undefined.
    """
    if first is None:
        return None
    if second is None or first is not second:
        return Verdict.UNRESOLVED
    return first


def _said(verdict: Verdict | None) -> str:
    return "no verdict" if verdict is None else verdict.value


def add_c1_keys(out: KeySink, sources: Sources, notes: list[str]) -> None:
    if sources.c1_a is None:
        return
    model = (
        None
        if sources.c1_calibration is None
        else constants(sources.c1_calibration, CALIBRATION_DEVICE)
    )
    first = c1_run_keys(sources.c1_a, model, sources.results_dir, "run A")
    second = (
        None
        if sources.c1_b is None
        else c1_run_keys(sources.c1_b, model, sources.results_dir, "run B")
    )
    notes.extend(first.notes)
    if second is not None:
        notes.extend(second.notes)

    for key, value in first.values.items():
        both = [value]
        if second is not None and key in second.values:
            both.append(second.values[key])
        chosen = EXTREMES[key](both) if key in EXTREMES else value
        out.add(key, chosen.text)
        out.add(f"{key}.a", value.text)
    if second is not None:
        for key, value in second.values.items():
            out.add(f"{key}.b", value.text)
            if key not in first.values:
                notes.append(f"{key}: run B has a value and run A has none")
    for key, text in first.texts.items():
        out.add(key, text)

    for name in ("h1", "h2", "h6"):
        verdict_a = first.verdicts[name]
        verdict_b = None if second is None else second.verdicts[name]
        verdict = combine_verdicts(verdict_a, verdict_b)
        tail = "run B absent" if second is None else f"run B {_said(verdict_b)}"
        notes.append(
            f"{name.upper()}: run A {_said(verdict_a)}, {tail} -> "
            f"{'key not defined' if verdict is None else verdict.value}"
        )
        if verdict is not None:
            out.add(f"{name}.verdict", verdict.value)
            out.add(f"{name}.verdict.s", verdict.sentence)


# --- Calibration -----------------------------------------------------------------
def add_calibration_keys(out: KeySink, sources: Sources, notes: list[str]) -> None:
    calibration = sources.calibration
    if calibration is None:
        return
    device = CALIBRATION_DEVICE
    if calibration.devices() != (device,):
        notes.append(
            f"{calibration.path.name} holds devices {list(calibration.devices())}; "
            f"the calibration table is device {device}"
        )
    for key, constant in CALIBRATION_KEYS.items():
        try:
            summary = constant_summary(calibration, constant, device)
        except NotMeasured as missing:
            notes.append(f"not defined: cal.{key}, cal.{key}.ci: {missing}")
            continue
        factor, unit = scale_for(constant, summary.median)
        median = significant(factor * summary.median, 3)
        ends = interval_ends(factor * summary.lower, factor * summary.upper, 3)
        out.add(f"cal.{key}", f"{median}~{tex_unit(unit)}")
        out.add(f"cal.{key}.ci", f"{tex_interval(*ends)}~{tex_unit(unit)}")


def calibration_drift(sources: Sources) -> str | None:
    """The model's constants in C1's own calibration against C0's, as a note.

    H1 is judged with the constants the C1 job measured itself. The predicted
    times of the predictions file's section 8 were computed from C0's. How far
    the two sets of constants are apart says how far those two models are.
    """
    first, later = sources.c0_calibration, sources.c1_calibration
    if first is None or later is None:
        return None
    before = constants(first, CALIBRATION_DEVICE)
    after = constants(later, CALIBRATION_DEVICE)
    pairs = (
        (config.MODEL_T0, before.t0_ms, after.t0_ms),
        (config.MODEL_B_READ, before.b_read, after.b_read),
        (config.MODEL_B_H2D, before.b_h2d, after.b_h2d),
        (config.MODEL_B_D2H, before.b_d2h, after.b_d2h),
    )
    changes = "; ".join(
        f"{name} {100.0 * (new - old) / old:+.1f}%" for name, old, new in pairs
    )
    return (
        f"model constants in {later.path.name} against {first.path.name} (the "
        f"source of the predictions file's section 8): {changes}. H1 is judged "
        "with the former"
    )


# --- H7 ------------------------------------------------------------------------
def add_h7_keys(out: KeySink, sources: Sources, notes: list[str]) -> None:
    """gpu_shard: efficiency T1 / (4 T4) at a fixed total, wall time around the region.

    Registered test: refuted if the upper end of the bootstrap interval of E(4)
    is below 0.8 in either format. C2 runs its sweep once, so rule 4 does not
    apply. The weak-scaling ratio is registered without a refutation rule.
    """
    run = sources.c2
    if run is None:
        return
    keys = RunKeys("C2")
    tally = Tally()
    most = config.SHARD_GPUS[-1]

    def wall(fmt: str, n: int, gpus: int) -> npt.NDArray[np.float64]:
        return wall_times(_single_pass(run.require("gpu_shard", fmt, n, gpus=gpus)))

    def efficiency(fmt: str) -> Callable[[], None]:
        def compute() -> None:
            ratio = ratio_of_medians(
                wall(fmt, config.SHARD_TOTAL_N, 1),
                wall(fmt, config.SHARD_TOTAL_N, most),
                scale=1.0 / most,
            )
            out.add(f"h7.eff.{fmt}", f"{ratio.value:.2f}")
            keys.note(
                f"E({most}) {fmt} = {ratio.value:.3f}, 95% interval "
                f"{ratio.lower:.3f} to {ratio.upper:.3f}"
            )
            if ratio.upper < H7_EFFICIENCY_FLOOR:
                tally.refuted = True
            elif ratio.value < H7_EFFICIENCY_FLOOR:
                keys.note(
                    f"E({most}) {fmt} is below {H7_EFFICIENCY_FLOOR} but its "
                    "interval reaches it: the refutation rule does not fire"
                )

        return compute

    for fmt in config.FORMATS:
        if not keys.attempt(f"h7.eff.{fmt}", efficiency(fmt)):
            tally.missing = True

    def weak(fmt: str) -> float:
        return _median(wall(fmt, config.SHARD_TOTAL_N, most)) / _median(
            wall(fmt, config.SHARD_PER_DEVICE_N, 1)
        )

    def weak_key() -> None:
        value = weak("int8")
        out.add("h7.weak.rel", f"{value:.2f}")

    def weak_notes() -> None:
        for fmt in config.FORMATS:
            value = weak(fmt)
            side = "within" if value <= H7_WEAK_CEILING else "ABOVE"
            keys.note(
                f"weak scaling {fmt}: T{most}(4x10^6) / T1(10^6) = {value:.3f}, "
                f"{side} the registered {H7_WEAK_CEILING} (no refutation rule)"
            )

    keys.attempt("h7.weak.rel", weak_key)
    keys.attempt("weak-scaling note", weak_notes)
    verdict = tally.verdict()
    keys.note(f"H7: {'key not defined' if verdict is None else verdict.value}")
    if verdict is not None:
        out.add("h7.verdict", verdict.value)
        out.add("h7.verdict.s", verdict.sentence)
    notes.extend(keys.notes)


# --- Platform --------------------------------------------------------------------
def _one_value(values: Sequence[str], what: str, notes: list[str]) -> str:
    distinct = list(dict.fromkeys(values))
    if len(distinct) > 1:
        notes.append(f"WARNING: the results files disagree on {what}: {distinct}")
    return "; ".join(tex_escape(value) for value in distinct)


@dataclass(frozen=True, slots=True)
class LogFacts:
    """What a job's log records about the platform; None where a line is absent."""

    cpu_model: str | None = None
    sockets: int | None = None
    cores_per_socket: int | None = None
    mem_total_gib: int | None = None  # free -g, the Mem: total
    mem_job_mb: int | None = None  # the job section's mem_per_node_mb
    pcie_gen: str | None = None  # pcie.link.gen.current
    pcie_width: str | None = None  # pcie.link.width.current
    os_release: str | None = None
    kernel: str | None = None
    driver: str | None = None
    cxx: str | None = None
    flags: str | None = None  # the nvcc line of the identity section
    device_mem_gib: float | None = None  # memory= in the run header


def read_log_facts(log: Path) -> LogFacts:
    """Read the platform lines of a job log; each field is None when not found."""
    cpu_model = os_release = kernel = cxx = flags = None
    driver = pcie_gen = pcie_width = None
    sockets = cores_per_socket = mem_total_gib = mem_job_mb = None
    device_mem_gib = None
    static_header: list[str] | None = None
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("Model name:"):
            cpu_model = line.split(":", 1)[1].strip()
        elif line.startswith("Socket(s):"):
            sockets = int(line.split(":", 1)[1])
        elif line.startswith("Core(s) per socket:"):
            cores_per_socket = int(line.split(":", 1)[1])
        elif line.startswith("Mem:"):
            mem_total_gib = int(line.split()[1])
        elif "mem_per_node_mb=" in line:
            mem_job_mb = int(line.split("mem_per_node_mb=")[1].split()[0])
        elif line.startswith("index, uuid, name,"):
            static_header = [field.strip() for field in line.split(",")]
        elif LOG_GPU_STATIC_ROW.match(line) and static_header is not None:
            cells = [cell.strip() for cell in line.split(",")]
            row = dict(zip(static_header, cells, strict=False))
            driver = row.get("driver_version")
            pcie_gen = row.get("pcie.link.gen.current")
            pcie_width = row.get("pcie.link.width.current")
        elif line.startswith("Rocky Linux release"):
            os_release = line.strip()
        elif re.match(r"^\d+\.\d+\.\d+-\S+$", line.strip()):
            kernel = line.strip()
        elif line.startswith("gcc (GCC) "):
            cxx = "GCC " + line.split()[-1]
        elif line.startswith("nvcc -O3 ") and flags is None:
            flags = line.strip()
        elif device_mem_gib is None:
            device = LOG_DEVICE_LINE.match(line)
            if device is not None:
                device_mem_gib = float(device["gib"])
    return LogFacts(
        cpu_model=cpu_model,
        sockets=sockets,
        cores_per_socket=cores_per_socket,
        mem_total_gib=mem_total_gib,
        mem_job_mb=mem_job_mb,
        pcie_gen=pcie_gen,
        pcie_width=pcie_width,
        os_release=os_release,
        kernel=kernel,
        driver=driver,
        cxx=cxx,
        flags=flags,
        device_mem_gib=device_mem_gib,
    )


def tex_flags(nvcc_line: str) -> str:
    """The compile flags of the identity section as LaTeX, breakable at commas."""
    tokens = [
        tok
        for tok in nvcc_line.split()
        if tok != "nvcc" and not tok.startswith("-I") and tok != "-lgomp"
    ]
    body = tex_escape(" ".join(tokens)).replace(",", ",\\allowbreak{}")
    return f"\\texttt{{{body}}}; link \\texttt{{-lgomp}}"


def add_platform_keys(out: KeySink, sources: Sources, notes: list[str]) -> None:
    """The platform table, from the results columns and the C1 job's log.

    platform.gpu    the gpu_name column: device 0's name as the CUDA runtime
                    reports it
    platform.cuda   the cuda_version column: major.minor of the CUDA runtime
                    library the binary ran with (cudaRuntimeGetVersion)
    platform.cores  the numactl bind line and the placement verdict of the C1
                    log (the cpus_allowed column is cut at its first "-")
    the rest        the C1 log's cpu, toolchain, identity, limits and
                    gpu_static sections, written by jobs/c1_sweep.sbatch
    cap.*           the device memory of the run header, divided by the bytes
                    of one vector in each format
    """
    runs = [run for run in (sources.c1_a, sources.c1_b, sources.c2) if run is not None]
    if not runs:
        return
    out.add(
        "platform.gpu", _one_value([run.gpu_name for run in runs], "gpu_name", notes)
    )
    out.add(
        "platform.cuda",
        _one_value([run.cuda_version for run in runs], "cuda_version", notes),
    )
    first = sources.c1_a
    if first is None:
        notes.append(
            "not defined: platform.cores and the log-backed platform keys: no C1 run A"
        )
        return
    log = job_log(first, sources.results_dir)
    if not log.is_file():
        notes.append(
            f"not defined: the log-backed platform keys: {log.name} is not in results/"
        )
        return
    placement = read_placement(first, sources.results_dir)
    if placement.allowed is not None and placement.is_local is not None:
        cores = len(placement.allowed)
        where = (
            "the GPU's NUMA node"
            if placement.is_local
            else f"{placement.local_count} of them on the GPU's NUMA node"
        )
        out.add(
            "platform.cores",
            f"{cores} cores, {where} (CPUs {compress_cpu_list(placement.allowed)}), "
            "bound with numactl, memory on the same node",
        )
    else:
        notes.append(f"not defined: platform.cores: {placement.source}")
    facts = read_log_facts(log)
    if facts.cpu_model is not None:
        model = facts.cpu_model.replace("(R)", "").replace("(TM)", "")
        sockets = (
            f", {facts.sockets} sockets of {facts.cores_per_socket} cores"
            if facts.sockets is not None and facts.cores_per_socket is not None
            else ""
        )
        out.add("platform.cpu", tex_escape(model + sockets))
    if facts.mem_total_gib is not None:
        job = (
            f", {facts.mem_job_mb // 1024} GB allocated to the job"
            if facts.mem_job_mb is not None
            else ""
        )
        out.add("platform.mem", f"{facts.mem_total_gib} GB on the node{job}")
    if facts.pcie_gen is not None and facts.pcie_width is not None:
        out.add("platform.link", f"PCIe Gen{facts.pcie_gen} x{facts.pcie_width}")
    if facts.os_release is not None:
        kernel = (
            f", kernel {tex_escape(facts.kernel)}" if facts.kernel is not None else ""
        )
        out.add("platform.os", tex_escape(facts.os_release) + kernel)
    if facts.driver is not None:
        out.add("platform.driver", tex_escape(facts.driver))
    if facts.cxx is not None:
        out.add("platform.cxx", tex_escape(facts.cxx))
    if facts.flags is not None:
        out.add("platform.flags", tex_flags(facts.flags))
    if facts.device_mem_gib is not None:
        total = facts.device_mem_gib * 2**30
        for fmt in config.FORMATS:
            count = total / (config.DIMS * config.BYTES_PER_ELEMENT[fmt])
            out.add(f"cap.{fmt}", f"{count / 1e6:.1f} million")
    missing = [
        name
        for name, value in (
            ("platform.cpu", facts.cpu_model),
            ("platform.mem", facts.mem_total_gib),
            ("platform.link", facts.pcie_gen),
            ("platform.os", facts.os_release),
            ("platform.driver", facts.driver),
            ("platform.cxx", facts.cxx),
            ("platform.flags", facts.flags),
            ("cap.*", facts.device_mem_gib),
        )
        if value is None
    ]
    if missing:
        notes.append(f"not defined: {', '.join(missing)}: line not found in {log.name}")


def add_gpu_keys(out: KeySink, sources: Sources) -> list[str]:
    """Define every GPU key the files allow; return what there is to say."""
    notes = list(sources.notes)
    add_calibration_keys(out, sources, notes)
    drift = calibration_drift(sources)
    if drift is not None:
        notes.append(drift)
    add_c1_keys(out, sources, notes)
    add_h7_keys(out, sources, notes)
    add_platform_keys(out, sources, notes)
    return notes
