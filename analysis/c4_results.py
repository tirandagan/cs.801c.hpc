"""Job C4's verdicts and summaries (Task 011's IWBDR-6 fast path; spec v4, section 17).

From the run the registered rule names (load_results.judging_c4) and, for H14,
the HNSW run that judges H8 (c) (load_results.judging_index_timing):

  H11  part 1, synthetic, N = 10^6, W = 101: the selection span of
       two_stage_gpu_res; its whole query over the int8 scan's kernel; the
       frozen two_stage's whole query over it
  H12  part 2, every run that completed: every answer of the three device arms
       exact under H8's tie rule and the same in every repetition, no violation
       recorded by the binary, and, with both runs, the same answers in both
  H14  part 2 beside HNSW: the share of wrong answers at the efSearch that fits
       the GPU's time, and HNSW's most accurate efSearch over the GPU's time

The intervals are the registered ones (predictions file, section 1): the
order-statistic interval of a median (rule 2) and the bootstrap of a ratio of
medians over repetitions (rule 3) for the synthetic part; for the real part,
whose repetitions are grouped by query, the bootstrap over queries that H8 (c)
and H14 register.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt

from . import config
from .analyze import (
    Ratio,
    Summary,
    h11a_verdict,
    h11b_verdict,
    h11c_verdict,
    h12_verdict,
    h14a_verdict,
    h14b_verdict,
    median_interval_over_clusters,
    ratio_of_medians,
    ratio_over_clusters,
    rule_of_three,
    summarize,
)
from .check_answers import RunCheck, check_run
from .data_real import corpus_row_count, load_manifest, load_queries
from .index_times import NS_PER_MS, EffortTime, effort_times, matched_effort
from .load_results import (
    C4Run,
    Calibration,
    IndexTiming,
    RealRun,
    Run,
    c4_order_configs,
)
from .study_ann import Truth, load_truth

# Short names for keys and labels.
ARM_TAGS: Final[Mapping[str, str]] = {
    "two_stage": "host",
    "two_stage_gpu_res": "res",
    "two_stage_gpu": "pcie",
    "gpu_warp_topk": "topk",
}
SCAN_TAGS: Final[Mapping[str, str]] = {"int8": "scan8", "fp32": "scan32"}
N_TAGS: Final[Mapping[int, str]] = {
    100_000: "n1e5",
    1_000_000: "n1e6",
    3_000_000: "n3e6",
}
PHASES: Final[tuple[str, ...]] = tuple(
    column for column in config.PHASE_COLUMNS if column != "total_ms"
)

# The binary's run header (src/main.cpp, print_header) and the job's hardware
# section (jobs/c4_select.sbatch): the hardware record.
LOG_GPU_RECORD: Final = re.compile(
    r"^gpu 0: sms=(?P<sms>\d+) sm_clock_mhz=(?P<sm>\d+) memory_clock_mhz=(?P<mem>\d+) "
    r"memory_bus_bits=(?P<bus>\d+) peak_bandwidth_gbs=(?P<bw>[\d.]+) "
    r"l2_mib=(?P<l2>[\d.]+)"
)
LOG_CPU: Final = re.compile(r"^Model name:\s+(?P<cpu>\S.*?)\s*$")
LOG_PARTITION: Final = re.compile(r"\bpartition=(?P<partition>\S+)")
LOG_SMI_HEADER: Final = "index, uuid, name, compute_cap"


# --- Part 1: the synthetic sweep ---------------------------------------------------
@dataclass(frozen=True, slots=True)
class PartOneArm:
    """One configuration of part 1: its time and the median of each phase."""

    tag: str  # host, res, pcie, topk; scan8 and scan32 for gpu_warp's kernel
    n: int
    time: Summary  # total_ms; gpu_warp: kernel1_ms, the scan alone
    phases: Mapping[str, float]  # median of each phase column, ms


def part_one(run: Run) -> dict[tuple[str, int], PartOneArm]:
    """Every configuration of jobs/c4_order_a.txt, by (tag, n)."""
    found: dict[tuple[str, int], PartOneArm] = {}
    for key in c4_order_configs():
        block = run.require(key.impl, key.format, key.n, window_w=key.window_w)
        if key.impl == "gpu_warp":
            tag, time = SCAN_TAGS[key.format], summarize(block.phase("kernel1_ms"))
        else:
            tag, time = ARM_TAGS[key.impl], summarize(block.phase("total_ms"))
        phases = {column: float(np.median(block.phase(column))) for column in PHASES}
        found[(tag, key.n)] = PartOneArm(tag, key.n, time, phases)
    return found


@dataclass(frozen=True, slots=True)
class H11:
    kernel2: Summary  # two_stage_gpu_res's selection span at 10^6
    scan_ratio: Ratio  # its total_ms over gpu_warp int8's kernel1_ms
    speedup: Ratio  # the frozen two_stage's total_ms over its total_ms
    a: str
    b: str
    c: str


def h11(run: Run) -> H11:
    n, window = config.C4_H11_N, config.C4_WINDOW
    res = run.require("two_stage_gpu_res", "int8", n, window_w=window)
    host = run.require("two_stage", "int8", n, window_w=window)
    scan = run.require("gpu_warp", "int8", n)
    kernel2 = summarize(res.phase("kernel2_ms"))
    scan_ratio = ratio_of_medians(res.phase("total_ms"), scan.phase("kernel1_ms"))
    speedup = ratio_of_medians(host.phase("total_ms"), res.phase("total_ms"))
    return H11(
        kernel2,
        scan_ratio,
        speedup,
        h11a_verdict(kernel2),
        h11b_verdict(scan_ratio),
        h11c_verdict(speedup),
    )


def part_one_speedup(run: Run, n: int) -> Ratio:
    """The frozen two_stage over two_stage_gpu_res at one N (reported; H11 (c)
    at 10^6)."""
    window = config.C4_WINDOW
    host = run.require("two_stage", "int8", n, window_w=window)
    res = run.require("two_stage_gpu_res", "int8", n, window_w=window)
    return ratio_of_medians(host.phase("total_ms"), res.phase("total_ms"))


# --- Part 2: the real corpus -------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ArmTime:
    """One arm's whole-query times over every query and repetition of a run."""

    impl: str
    median_ms: float
    lower_ms: float  # the 95% interval of the median, resampling queries
    upper_ms: float
    min_ms: float
    p99_query_ms: float  # over queries, of each query's median
    rows: int
    queries: int
    fallbacks: int  # repetitions with a second rescore pass
    window_max: int
    window_median: float
    totals: npt.NDArray[np.float64]
    clusters: npt.NDArray[np.int64]  # the query of each total


def arm_time(real: RealRun, impl: str) -> ArmTime:
    mine = real.times[real.times["impl"].astype(str) == impl]
    if mine.empty:
        raise ValueError(f"{real.path.name} holds no rows of {impl}")
    totals = mine["total_ms"].to_numpy(dtype=np.float64)
    queries = mine["query"].to_numpy(dtype=np.int64)
    lower, upper = median_interval_over_clusters(totals, queries)
    per_query = mine.groupby("query")["total_ms"].median().to_numpy(dtype=np.float64)
    windows = mine["window_w"].to_numpy(dtype=np.int64)
    return ArmTime(
        impl=impl,
        median_ms=float(np.median(totals)),
        lower_ms=lower,
        upper_ms=upper,
        min_ms=float(totals.min()),
        p99_query_ms=float(np.percentile(per_query, 99)),
        rows=int(totals.size),
        queries=int(per_query.size),
        fallbacks=int(mine["fallback"].to_numpy(dtype=np.int64).sum()),
        window_max=int(windows.max()),
        window_median=float(np.median(windows)),
        totals=totals,
        clusters=queries,
    )


def arm_phase_median(real: RealRun, impl: str, column: str) -> float:
    """The median of one phase column over every query and repetition of an arm."""
    mine = real.times[real.times["impl"].astype(str) == impl]
    if mine.empty:
        raise ValueError(f"{real.path.name} holds no rows of {impl}")
    if column not in mine.columns:
        raise KeyError(
            f"{real.path.name}: no column {column!r}; found {list(mine.columns)}"
        )
    return float(np.median(mine[column].to_numpy(dtype=np.float64)))


def real_speedup(host: ArmTime, res: ArmTime) -> Ratio:
    """The frozen two_stage over two_stage_gpu_res on the real queries (reported),
    each side's queries resampled on their own."""
    return ratio_over_clusters(host.totals, host.clusters, res.totals, res.clusters)


def load_c4_truth() -> tuple[Truth, int]:
    """The saved FP64 ranking under H8's tie rule, and the corpus rows it ranks."""
    loaded = load_queries(load_manifest())
    truth = load_truth(config.C4_NOMINAL_ROWS, loaded.dataset_rows, config.TOP_K)
    return truth, corpus_row_count(config.C4_NOMINAL_ROWS, loaded.dataset_rows)


@dataclass(frozen=True, slots=True)
class ArmCheck:
    """H12's look at one arm of one run."""

    run: str  # C4 or C4b
    impl: str
    queries: int
    exact: int
    unstable: int
    hash_mismatches: int
    violations: int  # rows whose violations column is not 0
    passed: bool

    @property
    def wrong_share(self) -> float:
        return 1.0 - self.exact / self.queries


@dataclass(frozen=True, slots=True)
class H12:
    verdict: str
    arms: tuple[ArmCheck, ...]  # every arm of every run, the frozen one included
    runs: int  # runs judged: every run that completed
    agree: bool | None  # None with one run
    differing: int  # (arm, query) pairs answered differently by the two runs
    bound: float  # rule of three, per arm and run

    def arm(self, run: str, impl: str) -> ArmCheck:
        for check in self.arms:
            if check.run == run and check.impl == impl:
                return check
        raise KeyError(f"no H12 check of {impl} in {run}")


def h12(runs: Sequence[C4Run], truth: Truth, corpus_rows: int) -> H12 | None:
    """Every run that completed (a run that failed its own check counts and
    refutes); None when no run has completed."""
    judged = [run for run in runs if not run.gaps]
    if not judged:
        return None
    checks: list[tuple[C4Run, RunCheck]] = [
        (run, check_run(run.real, truth, corpus_rows)) for run in judged
    ]
    arms: list[ArmCheck] = []
    for run, result in checks:
        times = run.real.times
        for verdict in result.arms:
            mine = times[times["impl"].astype(str) == verdict.impl]
            flagged = int((mine["violations"].to_numpy(dtype=np.int64) != 0).sum())
            arms.append(
                ArmCheck(
                    run=run.label,
                    impl=verdict.impl,
                    queries=verdict.queries,
                    exact=verdict.exact,
                    unstable=verdict.unstable,
                    hash_mismatches=verdict.hash_mismatches,
                    violations=flagged,
                    passed=verdict.passed and not result.problems and flagged == 0,
                )
            )
    agree: bool | None = None
    differing = 0
    if len(checks) == 2:
        rows = [
            {
                (c.impl, c.query): c.rows
                for c in result.checks
                if c.impl in config.C4_H12_IMPLS
            }
            for _, result in checks
        ]
        differing = sum(
            rows[0].get(key) != rows[1].get(key) for key in set(rows[0]) | set(rows[1])
        )
        agree = differing == 0
    passes = [a.passed for a in arms if a.impl in config.C4_H12_IMPLS]
    queries = min(a.queries for a in arms)
    return H12(
        h12_verdict(passes, agree), tuple(arms), len(checks), agree, differing,
        rule_of_three(queries),
    )  # fmt: skip


@dataclass(frozen=True, slots=True)
class H14:
    gpu: ArmTime  # two_stage_gpu_res: T_gpu and its interval
    matched: EffortTime | None  # the largest efSearch whose median fits T_gpu
    a: str
    best: EffortTime | None  # efSearch 5,120
    ratio: Ratio | None  # its median over T_gpu
    b: str
    ivf: EffortTime | None  # the largest nprobe that fits T_gpu (reported)


def _index_rows(
    index: IndexTiming, family: str, effort: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    times = index.times
    rows = times[(times["family"] == family) & (times["effort"] == effort)]
    return (
        rows["search_ns"].to_numpy(dtype=np.float64) / NS_PER_MS,
        rows["query"].to_numpy(dtype=np.int64),
    )


def h14(gpu: ArmTime, index: IndexTiming) -> H14:
    efforts = effort_times(index)
    t_gpu = gpu.median_ms
    matched = matched_effort(efforts, "hnsw", t_gpu)
    a = (
        "not tested"
        if matched is None
        else h14a_verdict(matched.miss_queries, matched.queries)
    )
    best = next(
        (
            e
            for e in efforts
            if e.family == "hnsw" and e.effort == config.C4_H14_EF_SEARCH
        ),
        None,
    )
    ratio: Ratio | None = None
    b = "not tested"
    if best is not None:
        values, queries = _index_rows(index, "hnsw", best.effort)
        ratio = ratio_over_clusters(values, queries, gpu.totals, gpu.clusters)
        b = h14b_verdict(ratio)
    return H14(gpu, matched, a, best, ratio, b, matched_effort(efforts, "ivf", t_gpu))


# --- The hardware record -----------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Hardware:
    """What the job log says the run ran on (any field the log lacks is None)."""

    sms: int | None
    sm_clock_mhz: int | None
    memory_clock_mhz: int | None
    bus_bits: int | None
    peak_gbs: float | None  # theoretical device-memory bandwidth
    l2_mib: float | None
    cpu: str | None
    partition: str | None
    pcie_gen: str | None
    pcie_width: str | None
    power_limit: str | None


def read_hardware(log: Path) -> Hardware:
    gpu: re.Match[str] | None = None
    cpu = partition = None
    smi: dict[str, str] = {}
    header: list[str] | None = None
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        if gpu is None:
            gpu = LOG_GPU_RECORD.match(line)
        if cpu is None and (found := LOG_CPU.match(line)) is not None:
            cpu = found["cpu"]
        if partition is None and (part := LOG_PARTITION.search(line)) is not None:
            partition = part["partition"]
        if line.startswith(LOG_SMI_HEADER) and "pcie.link.gen.max" in line:
            header = [name.strip() for name in line.split(",")]
        elif header is not None and not smi and line.startswith("0, GPU-"):
            values = [value.strip() for value in line.split(",")]
            smi = dict(zip(header, values, strict=False))
    return Hardware(
        sms=None if gpu is None else int(gpu["sms"]),
        sm_clock_mhz=None if gpu is None else int(gpu["sm"]),
        memory_clock_mhz=None if gpu is None else int(gpu["mem"]),
        bus_bits=None if gpu is None else int(gpu["bus"]),
        peak_gbs=None if gpu is None else float(gpu["bw"]),
        l2_mib=None if gpu is None else float(gpu["l2"]),
        cpu=cpu,
        partition=partition,
        pcie_gen=smi.get("pcie.link.gen.max"),
        pcie_width=smi.get("pcie.link.width.max"),
        power_limit=smi.get("power.limit [W]"),
    )


def calibration_median(calibration: Calibration, constant: str) -> float:
    return float(np.median(calibration.reps(constant, config.SINGLE_GPU_DEVICE)))


def place(run: C4Run) -> str:
    """Where the run ran, as the end of a sentence ("measured on ...")."""
    if run.kind == "c4":
        return "one GPU of an H100 node whose cores were all allocated to the job"
    return "one GPU and 16 cores of an H100 node shared with other jobs"
