"""Summarize a results CSV: per configuration, the registered statistics.

For each configuration of the file and each of its timed quantities this prints
the median, the 95% interval from order statistics and the minimum
(predictions file, section 1, rule 2). The quantities are derived here from the
phase columns of each repetition and are never stored (spec v2, section 15):

  kernel    kernel1_ms + kernel2_ms      per launch; kernel2 is gpu_tree's
  resident  kernel + d2h_ms              the scores return to the host
  streamed  h2d_ms + kernel + d2h_ms     the candidates arrive for every query
  composed  the seven phases of two_stage, added (H6)
  wall      total_ms: host wall time of the repetition

What applies to which arm follows from what its columns hold (src/main.cpp):
the CPU arms have one time, which is their time in every scope; gpu_shard keeps
its shards resident, its phase columns are the slowest device's, and its wall
time around the parallel region is what H7 reads; two_stage is a pipeline, not
a scan, so it has a composed and an executed (wall) time. Task 011's device
pipeline arms (two_stage_gpu, two_stage_gpu_res, gpu_warp_topk) show their wall
time only.

The module also holds the statistics the paper pipeline shares: the
order-statistic interval, the percentile bootstrap of a ratio of medians, and
the Wilson interval of a share of queries (H8).

Usage, from the repository root:
    uv run --project analysis python -m analysis.analyze results/<file>.csv
"""

import argparse
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Final

import numpy as np
import numpy.typing as npt

from . import config
from .load_results import Block, NotMeasured, Run, read_results

# The phases of two_stage that H6 adds (include/timing.h, composed_two_stage_ms).
TWO_STAGE_PHASES: Final[tuple[str, ...]] = (
    "kernel1_ms", "d2h_ms", "select_ms", "gather_ms", "h2d2_ms", "rescore_ms",
    "d2h2_ms",
)  # fmt: skip
COMPOSED: Final = "composed"
WALL: Final = "wall"
# Quantities printed for each arm, in print order.
QUANTITIES: Final[Mapping[str, tuple[str, ...]]] = {
    "cpu_oracle": ("kernel",),
    "cpu_simd_omp": ("kernel",),
    "gpu_warp": config.SCOPES,
    "gpu_tree": config.SCOPES,
    "gpu_shard": ("kernel", "resident", WALL),
    "two_stage": (COMPOSED, WALL),
    # Task 011's device pipeline: its phase columns mean other things (section 9),
    # so only the recorded wall time until WP-B's quantities are registered.
    "two_stage_gpu": (WALL,),
    "two_stage_gpu_res": (WALL,),
    "gpu_warp_topk": (WALL,),
}


# --- Statistics ------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Summary:
    """Median, minimum and the order-statistic 95% interval of the median.

    ``interval`` is False when the repetitions are too few for any pair of
    order statistics to reach 95% coverage (fewer than 6); ``lower`` and
    ``upper`` are then the smallest and largest value, a range and not an
    interval.
    """

    count: int
    median: float
    lower: float
    upper: float
    minimum: float
    interval: bool


def interval_rank(count: int) -> int | None:
    """The 1-based rank j of the registered interval, or None when none exists.

    The interval is the narrowest symmetric pair of order statistics, the j-th
    smallest and the j-th largest, whose coverage of the median under
    Binomial(n, 1/2) is at least 95%: the largest j with
    P(j <= B <= n - j) >= 0.95. For n = 30 it is the 10th and 21st smallest.
    The same rule as summarize() in include/timing.h.
    """
    for rank in range(count // 2, 0, -1):
        coverage = sum(
            math.comb(count, successes) for successes in range(rank, count - rank + 1)
        ) / (2.0**count)
        if coverage >= config.INTERVAL_COVERAGE:
            return rank
    return None


def summarize(values: npt.NDArray[np.float64]) -> Summary:
    if values.size == 0:
        raise ValueError("no repetitions to summarize")
    ordered = np.sort(values)
    count = int(ordered.size)
    rank = interval_rank(count)
    lower = float(ordered[0] if rank is None else ordered[rank - 1])
    upper = float(ordered[-1] if rank is None else ordered[count - rank])
    return Summary(
        count=count,
        median=float(np.median(ordered)),
        lower=lower,
        upper=upper,
        minimum=float(ordered[0]),
        interval=rank is not None,
    )


@dataclass(frozen=True, slots=True)
class Ratio:
    """A ratio of medians and its 95% percentile-bootstrap interval."""

    value: float
    lower: float
    upper: float


def percentile_interval(samples: npt.NDArray[np.float64]) -> tuple[float, float]:
    tail = 100.0 * (1.0 - config.INTERVAL_COVERAGE) / 2.0
    lower, upper = np.percentile(samples, [tail, 100.0 - tail])
    return float(lower), float(upper)


def wilson_interval(successes: int, count: int) -> tuple[float, float]:
    """The 95% Wilson score interval of a share: successes out of count.

    For a share of queries (predictions file, H8). The order-statistic
    interval above is for a median and does not apply to a count out of n.
    """
    if count <= 0 or not 0 <= successes <= count:
        raise ValueError(f"{successes} successes out of {count} is not a share")
    z = NormalDist().inv_cdf(0.5 + config.INTERVAL_COVERAGE / 2.0)
    share = successes / count
    scale = 1.0 + z * z / count
    centre = (share + z * z / (2.0 * count)) / scale
    half = (
        z
        * math.sqrt(share * (1.0 - share) / count + z * z / (4.0 * count * count))
        / scale
    )
    return max(0.0, centre - half), min(1.0, centre + half)


def h8a_verdict(recall_tol: float, miss_queries: int, queries: int) -> str:
    """H8 (a) for one build, at the default effort (predictions file, H8).

    "invalid" when the build's mean recall is below the instrument floor,
    whatever its share of queries with a miss.
    """
    if recall_tol < config.ANN_INSTRUMENT_RECALL_FLOOR:
        return "invalid"
    threshold = config.ANN_MISS_SHARE_THRESHOLD
    if miss_queries / queries >= threshold:
        return "holds"
    _, upper = wilson_interval(miss_queries, queries)
    return "refuted" if upper < threshold else "unresolved"


def h8b_verdict(miss_queries: Sequence[int]) -> str:
    """H8 (b) for one build, from the queries with a miss at every effort."""
    return "holds" if all(count >= 1 for count in miss_queries) else "refuted"


def h8c_verdict(miss_queries: int, queries: int, threshold: float) -> str:
    """H8 (c1) or (c2) at its matched effort: at least ``threshold`` of queries miss.

    Refuted only when the upper end of the 95% Wilson interval is below the
    threshold; a share below it whose interval still reaches it is unresolved.
    """
    if miss_queries / queries >= threshold:
        return "holds"
    _, upper = wilson_interval(miss_queries, queries)
    return "refuted" if upper < threshold else "unresolved"


def median_interval_over_clusters(
    values: npt.NDArray[np.float64], clusters: npt.NDArray[np.int64]
) -> tuple[float, float]:
    """95% interval of the median of all values, resampling whole clusters.

    Job C3 repeats each query in every pass, so its timed searches are not
    independent; the registered interval (predictions file, section 9,
    2026-10-27) resamples the queries, with every timed search of a drawn
    query, 10,000 times from the registered seed. Each resample's median is
    the lower middle value of its weighted sample.
    """
    rng = np.random.default_rng(config.BOOTSTRAP_SEED)
    return percentile_interval(cluster_medians(values, clusters, rng))


def cluster_medians(
    values: npt.NDArray[np.float64],
    clusters: npt.NDArray[np.int64],
    rng: np.random.Generator,
) -> npt.NDArray[np.float64]:
    """The median of each of the registered number of resamples of whole clusters.

    Each resample draws as many clusters as there are, with replacement, and
    keeps every value of a drawn cluster; its median is the lower middle value
    of the weighted sample. The draws come from ``rng`` in order, so a caller
    that resamples two samples draws the first one's clusters first.
    """
    if values.size == 0 or values.size != clusters.size:
        raise ValueError("values and clusters must be non-empty and the same size")
    names, cluster_of = np.unique(clusters, return_inverse=True)
    order = np.argsort(values, kind="stable")
    ordered = values[order]
    owner = cluster_of[order]
    count = names.size
    resamples = config.BOOTSTRAP_RESAMPLES
    chunk = max(1, 3_000_000 // values.size)
    medians = np.empty(resamples, dtype=np.float64)
    for start in range(0, resamples, chunk):
        size = min(chunk, resamples - start)
        drawn = rng.multinomial(count, np.full(count, 1.0 / count), size=size)
        cumulative = np.cumsum(drawn[:, owner], axis=1)
        half = cumulative[:, -1] / 2.0
        middle = np.argmax(cumulative >= half[:, None], axis=1)
        medians[start : start + size] = ordered[middle]
    return medians


def ratio_over_clusters(
    numerator: npt.NDArray[np.float64],
    numerator_clusters: npt.NDArray[np.int64],
    denominator: npt.NDArray[np.float64],
    denominator_clusters: npt.NDArray[np.int64],
) -> Ratio:
    """median(numerator) / median(denominator), its interval over clusters.

    H14 (b): each side's queries are resampled on their own, with every
    timed search of a drawn query (10,000 resamples, seed 810); the
    numerator's clusters are drawn first, as ratio_of_medians draws its
    numerator first.
    """
    value = float(np.median(numerator)) / float(np.median(denominator))
    rng = np.random.default_rng(config.BOOTSTRAP_SEED)
    top = cluster_medians(numerator, numerator_clusters, rng)
    bottom = cluster_medians(denominator, denominator_clusters, rng)
    lower, upper = percentile_interval(top / bottom)
    return Ratio(value, lower, upper)


# --- Job C4's verdicts (predictions file, H11, H12, H14) ---------------------------
def at_most_verdict(value: float, lower: float, threshold: float) -> str:
    """A prediction "at most ``threshold``": refuted only when the whole 95%
    interval lies above it; a value above it whose interval still reaches it
    is unresolved."""
    if value <= threshold:
        return "holds"
    return "refuted" if lower > threshold else "unresolved"


def at_least_verdict(value: float, upper: float, threshold: float) -> str:
    """A prediction "at least ``threshold``": refuted only when the whole 95%
    interval lies below it; a value below it whose interval reaches it is
    unresolved."""
    if value >= threshold:
        return "holds"
    return "refuted" if upper < threshold else "unresolved"


def h11a_verdict(kernel2: Summary) -> str:
    """H11 (a): two_stage_gpu_res's selection span, median at most 0.1 ms,
    refuted when the order-statistic interval's lower end is above it."""
    return at_most_verdict(kernel2.median, kernel2.lower, config.C4_H11_SELECT_MS)


def h11b_verdict(ratio: Ratio) -> str:
    """H11 (b): its whole query over the int8 scan's kernel, at most 1.2."""
    return at_most_verdict(ratio.value, ratio.lower, config.C4_H11_SCAN_FACTOR)


def h11c_verdict(ratio: Ratio) -> str:
    """H11 (c): the frozen two_stage over two_stage_gpu_res, at least 8."""
    return at_least_verdict(ratio.value, ratio.upper, config.C4_H11_SPEEDUP)


def h12_verdict(arms_pass: Sequence[bool], runs_agree: bool | None) -> str:
    """H12: one wrong or unstable answer, one recorded violation, or (with both
    C4 runs) one disagreement between their answers refutes it."""
    if not arms_pass:
        raise ValueError("H12 needs at least one arm of one run")
    return "holds" if all(arms_pass) and runs_agree is not False else "refuted"


def h14a_verdict(miss_queries: int, queries: int) -> str:
    """H14 (a): at the matched efSearch, at least 10% of queries miss."""
    return h8c_verdict(miss_queries, queries, config.C4_H14_MISS_SHARE)


def h14b_verdict(ratio: Ratio) -> str:
    """H14 (b): HNSW at efSearch 5,120 over T_gpu, at least 10."""
    return at_least_verdict(ratio.value, ratio.upper, config.C4_H14_FACTOR)


def rule_of_three(count: int) -> float:
    """The 95% upper bound on a failure rate when none of ``count`` fails."""
    if count <= 0:
        raise ValueError("the rule of three needs at least one trial")
    return 3.0 / count


def h8_combined(verdicts: Sequence[str]) -> str:
    """Both builds must agree; one build alone is reported as one build."""
    if "invalid" in verdicts:
        return "invalid"
    if len(verdicts) == 1:
        return f"{verdicts[0]} (one build)"
    return verdicts[0] if len(set(verdicts)) == 1 else "unresolved (builds disagree)"


def ratio_of_medians(
    numerator: npt.NDArray[np.float64],
    denominator: npt.NDArray[np.float64],
    scale: float = 1.0,
) -> Ratio:
    """scale * median(numerator) / median(denominator), with its interval.

    The interval is the 2.5th to 97.5th percentile of the same ratio over
    10,000 resamples, with replacement, of the repetitions of each sample
    (predictions file, section 1, rule 3); never an average of ratios. Every
    call starts one generator from the registered seed, so a result does not
    depend on what was computed before it. The numerator's indices are drawn
    first and the denominator's after them from the same generator: the two
    configurations were not measured together, and two generators started from
    the same seed would resample them with identical indices, as if paired.
    """
    if numerator.size == 0 or denominator.size == 0:
        raise ValueError("no repetitions to resample")
    value = scale * float(np.median(numerator)) / float(np.median(denominator))
    rng = np.random.default_rng(config.BOOTSTRAP_SEED)
    resamples = config.BOOTSTRAP_RESAMPLES
    top = np.median(
        numerator[rng.integers(0, numerator.size, size=(resamples, numerator.size))],
        axis=1,
    )
    bottom = np.median(
        denominator[
            rng.integers(0, denominator.size, size=(resamples, denominator.size))
        ],
        axis=1,
    )
    lower, upper = percentile_interval(scale * top / bottom)
    return Ratio(value, lower, upper)


# --- Scopes and other derived times ----------------------------------------------
def scope_times(block: Block, scope: str) -> npt.NDArray[np.float64]:
    """One repetition's time in a scope, for every repetition (milliseconds).

    kernel1_ms and kernel2_ms are per launch (the event span divided by
    batch_m); the two copies happen once per repetition whatever batch_m is, so
    every scope is the time of one pass.
    """
    kernel = block.phase("kernel1_ms") + block.phase("kernel2_ms")
    if scope == "kernel":
        return kernel
    if scope == "resident":
        return kernel + block.phase("d2h_ms")
    if scope == "streamed":
        return block.phase("h2d_ms") + kernel + block.phase("d2h_ms")
    raise ValueError(f"unknown scope {scope!r}; expected one of {config.SCOPES}")


def composed_times(block: Block) -> npt.NDArray[np.float64]:
    """Sum of the seven timed phases of two_stage, per repetition."""
    total = np.zeros(block.reps, dtype=np.float64)
    for column in TWO_STAGE_PHASES:
        total = total + block.phase(column)
    return total


def wall_times(block: Block) -> npt.NDArray[np.float64]:
    """Host wall time of each repetition; it covers all batch_m launches."""
    return block.phase("total_ms")


def quantity_times(block: Block, quantity: str) -> npt.NDArray[np.float64]:
    if quantity == COMPOSED:
        return composed_times(block)
    if quantity == WALL:
        return wall_times(block)
    return scope_times(block, quantity)


def interval_of(block: Block, times: npt.NDArray[np.float64]) -> Summary:
    """The summary of a block's times; NotMeasured when no 95% interval exists."""
    summary = summarize(times)
    if not summary.interval:
        raise NotMeasured(
            f"{block.key.label()}: {summary.count} repetitions give no 95% interval "
            "(at least 6 are needed)"
        )
    return summary


# --- The table -------------------------------------------------------------------
def _sort_key(block: Block) -> tuple[int, str, int, int, int, int]:
    key = block.key
    return (
        config.IMPLS.index(key.impl),
        key.format,
        key.n,
        key.window_w,
        key.threads,
        key.gpus,
    )


def table_lines(run: Run) -> list[str]:
    header = (
        f"{'impl':<18}{'format':<7}{'n':>9}{'window':>8}{'thr':>4}{'gpus':>5}"
        f"{'batch':>6}{'reps':>5}  {'quantity':<9}{'median_ms':>14}"
        f"{'ci95_low_ms':>14}{'ci95_high_ms':>14}{'min_ms':>14}"
    )
    lines = [header, "-" * len(header)]
    too_few = False
    for block in sorted(run.blocks, key=_sort_key):
        key = block.key
        lead = (
            f"{key.impl:<18}{key.format:<7}{key.n:>9}{key.window_w:>8}"
            f"{key.threads:>4}{key.gpus:>5}{block.batch_m:>6}{block.reps:>5}  "
        )
        for quantity in QUANTITIES[key.impl]:
            summary = summarize(quantity_times(block, quantity))
            mark = "" if summary.interval else "  *"
            too_few = too_few or not summary.interval
            lines.append(
                f"{lead}{quantity:<9}{summary.median:>14.6f}{summary.lower:>14.6f}"
                f"{summary.upper:>14.6f}{summary.minimum:>14.6f}{mark}"
            )
            lead = " " * len(lead)
    if too_few:
        lines.append(
            "* fewer than 6 repetitions: no pair of order statistics covers 95%; "
            "the two bounds are the smallest and largest value"
        )
    return lines


def report(run: Run) -> str:
    shown = run.path.name
    lines = [
        f"{shown}: {run.rows} rows, {len(run.blocks)} configurations",
        f"job_id={run.job_id} hostname={run.hostname} git_commit={run.git_commit} "
        f"seed={run.seed} k={run.k}",
        f"gpu_name={run.gpu_name} cuda_version={run.cuda_version} "
        f"cpus_allowed={run.cpus_allowed}",
        "",
        "Times in milliseconds: median, 95% interval from order statistics, minimum.",
        "kernel = kernel1 + kernel2, per launch; resident = kernel + d2h; "
        "streamed = h2d + kernel + d2h.",
        "CPU arms: kernel is the scoring time, their time in every scope. gpu_shard: "
        "kernel and",
        "resident use the slowest device's phases; wall (total_ms, around the "
        "parallel region) is",
        "what H7 reads. two_stage: composed is the sum of its seven phases, wall "
        "the executed time.",
        "wall covers all batch launches of a repetition; the scopes are one pass.",
        "",
        *table_lines(run),
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("csv", type=Path, help="a results CSV written by bin/vecsim")
    args = parser.parse_args(argv)
    csv_path: Path = args.csv
    try:
        run = read_results(csv_path)
    except FileNotFoundError:
        print(f"error: no such file: {csv_path}", file=sys.stderr)
        return 1
    print(report(run))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
