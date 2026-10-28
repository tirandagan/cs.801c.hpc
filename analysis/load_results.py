"""Typed readers of the benchmark's CSV files (spec v2, section 17).

bin/vecsim writes two kinds of file, and src/main.cpp is the authority on both:

  results      one row per timed repetition, 31 columns (config.RESULTS_COLUMNS)
  calibration  one row per constant, device and repetition
               (config.CALIBRATION_COLUMNS)

The readers refuse to guess:

  * a column is missing            -> KeyError listing expected and found columns;
  * a value cannot be what the
    writer writes, or a job-level
    column changes inside a file   -> ValueError naming the file and the column;
  * a row reports a bound violation -> ValueError: no timing is read from a run
                                       that failed validation.

Beside them it reads job C3's index timing (one CPU core) and job C4's real-data
files (Task 011): the K rows each arm returned per query, and per-query times.

A value that a well-formed file simply does not hold (a configuration that was
not run, a calibration file that does not exist) is not an error of the file.
Callers get ``None`` from the lookups here and raise ``NotMeasured`` where the
value was needed; it is then reported as not measured and never filled in.

Results files are lab records. Nothing in this module writes.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import numpy.typing as npt
import pandas as pd

from . import config
from .data_real import JsonValue, read_json_object

# How the Makefile marks a binary built from a tree with uncommitted changes.
DIRTY_SUFFIX = "-dirty"


class NotMeasured(LookupError):
    """A value the recorded files do not hold. Reported, never estimated."""


# --- Results -------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ConfigKey:
    """What identifies one configuration inside a results file.

    The columns are the writer's (src/main.cpp): ``n`` is the candidates scored,
    for gpu_shard the total over all devices; ``window_w`` is the rows rescored
    by two_stage and 0 for every other arm; ``threads`` is the OpenMP team that
    ran (cpu_simd_omp), one per device (gpu_shard), 1 otherwise; ``gpus`` is 0
    for the CPU arms.
    """

    impl: str
    format: str
    n: int
    window_w: int
    threads: int
    gpus: int

    def label(self) -> str:
        parts = [f"{self.impl} {self.format} n={self.n}"]
        if self.window_w:
            parts.append(f"window={self.window_w}")
        if self.impl == "cpu_simd_omp":
            parts.append(f"threads={self.threads}")
        if self.impl == "gpu_shard":
            parts.append(f"gpus={self.gpus}")
        return " ".join(parts)


@dataclass(frozen=True, slots=True)
class Block:
    """The timed repetitions of one configuration, in file order."""

    key: ConfigKey
    batch_m: int  # launches (or CPU passes) inside the kernel timing
    phases: Mapping[str, npt.NDArray[np.float64]]  # by column of PHASE_COLUMNS

    @property
    def reps(self) -> int:
        return len(self.phases["total_ms"])

    def phase(self, column: str) -> npt.NDArray[np.float64]:
        return self.phases[column]


@dataclass(frozen=True, slots=True)
class Run:
    """One results file: its job-level columns and its configurations."""

    path: Path
    git_commit: str
    job_id: str
    hostname: str
    gpu_name: str
    cuda_version: str
    cpus_allowed: str
    seed: int
    k: int
    rows: int
    blocks: tuple[Block, ...]

    def find(
        self,
        impl: str,
        fmt: str,
        n: int,
        *,
        window_w: int = 0,
        threads: int | None = None,
        gpus: int | None = None,
    ) -> Block | None:
        """The configuration with these values, or None when it was not run.

        ``threads`` and ``gpus`` are compared only when given. More than one
        match means the file holds a configuration the caller did not tell
        apart, which is an error and not a choice to make here.
        """
        matches = [
            block
            for block in self.blocks
            if block.key.impl == impl
            and block.key.format == fmt
            and block.key.n == n
            and block.key.window_w == window_w
            and (threads is None or block.key.threads == threads)
            and (gpus is None or block.key.gpus == gpus)
        ]
        if len(matches) > 1:
            found = [block.key.label() for block in matches]
            raise ValueError(
                f"{self.path}: {len(matches)} configurations match {impl} {fmt} "
                f"n={n} window_w={window_w} threads={threads} gpus={gpus}: {found}"
            )
        return matches[0] if matches else None

    def require(
        self,
        impl: str,
        fmt: str,
        n: int,
        *,
        window_w: int = 0,
        threads: int | None = None,
        gpus: int | None = None,
    ) -> Block:
        block = self.find(impl, fmt, n, window_w=window_w, threads=threads, gpus=gpus)
        if block is None:
            wanted = ConfigKey(impl, fmt, n, window_w, threads or 0, gpus or 0)
            raise NotMeasured(f"{self.path.name} has no rows for {wanted.label()}")
        return block


def _check_columns(path: Path, expected: Sequence[str]) -> None:
    found = [str(name) for name in pd.read_csv(path, nrows=0).columns]
    missing = [name for name in expected if name not in found]
    if missing:
        raise KeyError(
            f"{path}: missing columns {missing}; "
            f"expected {list(expected)}, found {found}"
        )


def _read(path: Path, columns: Mapping[str, str]) -> pd.DataFrame:
    """The named columns with fixed dtypes; text stays text ("none", "NA")."""
    _check_columns(path, list(columns))
    try:
        frame = pd.read_csv(
            path, usecols=list(columns), dtype=dict(columns), keep_default_na=False
        )
    except ValueError as error:
        raise ValueError(f"{path}: a value does not fit its column: {error}") from error
    if frame.empty:
        raise ValueError(f"{path}: no rows")
    return frame


def _texts(frame: pd.DataFrame, column: str) -> list[str]:
    return [str(value) for value in frame[column]]


def _ints(frame: pd.DataFrame, column: str) -> npt.NDArray[np.int64]:
    return frame[column].to_numpy(dtype=np.int64)


def _floats(frame: pd.DataFrame, column: str) -> npt.NDArray[np.float64]:
    return frame[column].to_numpy(dtype=np.float64)


def _job_value(path: Path, frame: pd.DataFrame, column: str) -> str:
    distinct = sorted(set(_texts(frame, column)))
    if len(distinct) != 1:
        raise ValueError(
            f"{path}: {column!r} should hold one value per file, found {distinct}"
        )
    return distinct[0]


def _check_reps(path: Path, what: str, reps: Sequence[int]) -> None:
    if list(reps) != list(range(len(reps))):
        raise ValueError(
            f"{path}: repetitions of {what} are {list(reps)}; expected 0, 1, 2, ... "
            "once (the same configuration written twice, or rows missing)"
        )


def read_results(path: Path) -> Run:
    """Read a results file: every column of the schema, one Block per configuration."""
    frame = _read(path, config.RESULTS_COLUMNS)

    for column, allowed in (("impl", config.IMPLS), ("format", config.FORMATS)):
        unknown = sorted(set(_texts(frame, column)) - set(allowed))
        if unknown:
            raise ValueError(
                f"{path}: unknown {column} values {unknown}; expected {list(allowed)}"
            )
    job = {column: _job_value(path, frame, column) for column in config.JOB_COLUMNS}
    if int(job["dims"]) != config.DIMS:
        raise ValueError(f"{path}: dims is {job['dims']}, expected {config.DIMS}")

    violations = _ints(frame, "bound_violations")
    if bool((violations != 0).any()):
        raise ValueError(
            f"{path}: {int((violations != 0).sum())} rows report bound violations; "
            "no timing is read from a run that failed validation"
        )
    phases = {column: _floats(frame, column) for column in config.PHASE_COLUMNS}
    for column, values in phases.items():
        if not bool(np.isfinite(values).all()) or bool((values < 0.0).any()):
            raise ValueError(f"{path}: {column!r} holds a negative or non-finite time")
    batch = _ints(frame, "batch_m")
    if bool((batch < 1).any()):
        raise ValueError(f"{path}: 'batch_m' below 1")

    impls, formats = _texts(frame, "impl"), _texts(frame, "format")
    ns, windows = _ints(frame, "n"), _ints(frame, "window_w")
    threads, gpus, reps = (
        _ints(frame, "threads"),
        _ints(frame, "gpus"),
        _ints(frame, "rep"),
    )
    members: dict[ConfigKey, list[int]] = {}
    for row in range(len(frame)):
        key = ConfigKey(
            impls[row],
            formats[row],
            int(ns[row]),
            int(windows[row]),
            int(threads[row]),
            int(gpus[row]),
        )
        members.setdefault(key, []).append(row)

    blocks: list[Block] = []
    for key, rows in members.items():
        index = np.asarray(rows, dtype=np.int64)
        _check_reps(path, key.label(), [int(rep) for rep in reps[index]])
        batches = sorted({int(value) for value in batch[index]})
        if len(batches) != 1:
            raise ValueError(f"{path}: {key.label()} has several batch_m: {batches}")
        blocks.append(
            Block(
                key,
                batches[0],
                {name: values[index] for name, values in phases.items()},
            )
        )
    return Run(
        path=path,
        git_commit=job["git_commit"],
        job_id=job["job_id"],
        hostname=job["hostname"],
        gpu_name=job["gpu_name"],
        cuda_version=job["cuda_version"],
        cpus_allowed=job["cpus_allowed"],
        seed=int(job["seed"]),
        k=int(job["k"]),
        rows=len(frame),
        blocks=tuple(blocks),
    )


# --- Calibration ---------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Calibration:
    """One calibration file: the repetitions of each constant on each device."""

    path: Path
    values: Mapping[tuple[str, int], npt.NDArray[np.float64]]

    def devices(self) -> tuple[int, ...]:
        return tuple(sorted({device for _, device in self.values}))

    def reps(self, constant: str, gpu_index: int) -> npt.NDArray[np.float64]:
        """The repetitions of one constant on one device, in file order."""
        try:
            return self.values[(constant, gpu_index)]
        except KeyError:
            raise KeyError(
                f"{self.path}: no rows for constant {constant!r} on gpu_index "
                f"{gpu_index}; found {sorted(self.values)}"
            ) from None


def read_calibration(path: Path) -> Calibration:
    """Read a calibration file; every documented constant must be present."""
    frame = _read(path, config.CALIBRATION_COLUMNS)
    constants, units = _texts(frame, "constant"), _texts(frame, "unit")
    devices, reps = _ints(frame, "gpu_index"), _ints(frame, "rep")
    numbers = _floats(frame, "value")
    if not bool(np.isfinite(numbers).all()) or bool((numbers < 0.0).any()):
        raise ValueError(f"{path}: 'value' holds a negative or non-finite number")

    found = sorted(set(constants))
    missing = [name for name in config.CALIBRATION_UNITS if name not in found]
    if missing:
        raise KeyError(
            f"{path}: missing constants {missing}; "
            f"expected {list(config.CALIBRATION_UNITS)}, found {found}"
        )
    members: dict[tuple[str, int], list[int]] = {}
    for row, (constant, unit) in enumerate(zip(constants, units, strict=True)):
        expected = config.CALIBRATION_UNITS.get(constant)
        if expected is not None and unit != expected:
            raise ValueError(
                f"{path}: constant {constant!r} has unit {unit!r}, "
                f"expected {expected!r}"
            )
        members.setdefault((constant, int(devices[row])), []).append(row)

    values: dict[tuple[str, int], npt.NDArray[np.float64]] = {}
    for (constant, device), rows in members.items():
        index = np.asarray(rows, dtype=np.int64)
        _check_reps(
            path, f"{constant} on gpu_index {device}", [int(r) for r in reps[index]]
        )
        values[(constant, device)] = numbers[index]
    calibration = Calibration(path, values)
    for device in calibration.devices():
        absent = [
            name for name in config.CALIBRATION_UNITS if (name, device) not in values
        ]
        if absent:
            raise KeyError(
                f"{path}: gpu_index {device} has no rows for {absent}; "
                f"expected {list(config.CALIBRATION_UNITS)}"
            )
    return calibration


# --- Finding the files of a job --------------------------------------------------
def kind_tail(kind: str) -> str:
    return f"_{kind}{config.RESULT_FILE_TAIL}"


def stamp_of(path: Path, kind: str) -> str:
    """The job's stamp: the file name without its ``_<kind>_h100.csv`` tail."""
    tail = kind_tail(kind)
    if not path.name.endswith(tail):
        raise ValueError(f"{path.name} is not a file of kind {kind!r}")
    return path.name[: -len(tail)]


def has_rows(path: Path) -> bool:
    """False for a file that holds its header and nothing else."""
    with path.open(encoding="utf-8") as handle:
        handle.readline()
        return bool(handle.readline().strip())


@dataclass(frozen=True, slots=True)
class Found:
    """The newest file of one kind, and what was passed over to reach it."""

    path: Path | None
    older: tuple[Path, ...]  # files of the kind with an earlier name: not used
    empty: tuple[Path, ...]  # newer files that hold a header and no row: skipped


def newest(results_dir: Path, kind: str) -> Found:
    """The newest file of a kind, by name; the stamp sorts chronologically.

    A job that stopped before its first repetition leaves a header and no row.
    Such a file has nothing to read and is passed over, and reported.
    """
    files = sorted(results_dir.glob(f"*{kind_tail(kind)}"), reverse=True)
    empty: list[Path] = []
    for position, path in enumerate(files):
        if has_rows(path):
            return Found(path, tuple(files[position + 1 :]), tuple(empty))
        empty.append(path)
    return Found(None, (), tuple(empty))


def same_job(path: Path, kind: str, other_kind: str) -> Path | None:
    """The file of another kind written by the same job (the same stamp)."""
    sibling = path.with_name(stamp_of(path, kind) + kind_tail(other_kind))
    return sibling if sibling.is_file() and has_rows(sibling) else None


# --- The files the paper is built from ------------------------------------------
@dataclass(frozen=True, slots=True)
class Sources:
    """The files the keys are computed from, and what was said while choosing."""

    results_dir: Path
    calibration: Calibration | None  # for cal.*: newest C1 calibration, else C0's
    c1_a: Run | None
    c1_b: Run | None  # run B of the job that wrote c1_a
    c1_calibration: Calibration | None  # calibration of the job that wrote c1_a
    c2: Run | None
    c2_calibration: Calibration | None  # calibration of the job that wrote c2
    c0_calibration: Calibration | None  # newest C0 calibration: section 8's source
    notes: tuple[str, ...]


def load_sources(results_dir: Path) -> Sources:
    notes: list[str] = []

    def pick(kind: str, what: str) -> Path | None:
        found = newest(results_dir, kind)
        for path in found.empty:
            notes.append(f"skipped {path.name}: a header and no row")
        if found.path is None:
            notes.append(f"{what}: no *{kind_tail(kind)}")
            return None
        note = f"{what}: {found.path.name}"
        if found.older:
            names = ", ".join(path.name for path in found.older)
            note += f" (the newest of {1 + len(found.older)}; not used: {names})"
        notes.append(note)
        return found.path

    def sibling(path: Path, kind: str, other_kind: str, what: str) -> Path | None:
        other = same_job(path, kind, other_kind)
        if other is None:
            notes.append(
                f"{what}: no {stamp_of(path, kind)}{kind_tail(other_kind)} "
                "(the same job wrote none, or it holds no row)"
            )
        else:
            notes.append(f"{what}: {other.name}")
        return other

    kind_a, kind_b = config.KIND_C1_RUN_A, config.KIND_C1_RUN_B
    c1_a = pick(kind_a, "C1 run A")
    c1_b = c1_cal = None
    if c1_a is not None:
        c1_b = sibling(c1_a, kind_a, kind_b, "C1 run B")
        c1_cal = sibling(c1_a, kind_a, config.KIND_C1_CALIBRATION, "C1 calibration")
    c2 = pick(config.KIND_C2_SWEEP, "C2 shard sweep")
    c2_cal = None
    if c2 is not None:
        c2_cal = sibling(
            c2, config.KIND_C2_SWEEP, config.KIND_C2_CALIBRATION, "C2 calibration"
        )
    newest_c1_cal = pick(config.KIND_C1_CALIBRATION, "newest C1 calibration")
    c0_cal = pick(config.KIND_C0_CALIBRATION, "newest C0 calibration")
    cal = c0_cal if newest_c1_cal is None else newest_c1_cal
    if cal is not None:
        notes.append(f"calibration table (cal.*): {cal.name}")
    if cal is not None and c1_a is not None and cal != c1_cal:
        notes.append(
            f"WARNING: the calibration table is from {cal.name}, which is not the "
            f"calibration of the job that wrote {c1_a.name}"
        )
    runs = {
        kind: None if path is None else read_results(path)
        for kind, path in ((kind_a, c1_a), (kind_b, c1_b), (config.KIND_C2_SWEEP, c2))
    }
    for run in runs.values():
        if run is not None and run.git_commit.endswith(DIRTY_SUFFIX):
            notes.append(
                f"WARNING: {run.path.name} was written by a binary built from an "
                f"uncommitted tree (git_commit={run.git_commit}); such a file is a "
                "record and is not to be quoted"
            )
    return Sources(
        results_dir=results_dir,
        calibration=None if cal is None else read_calibration(cal),
        c1_a=runs[kind_a],
        c1_b=runs[kind_b],
        c1_calibration=None if c1_cal is None else read_calibration(c1_cal),
        c2=runs[config.KIND_C2_SWEEP],
        c2_calibration=None if c2_cal is None else read_calibration(c2_cal),
        c0_calibration=None if c0_cal is None else read_calibration(c0_cal),
        notes=tuple(notes),
    )


# --- Job C3 and its fallback C3b (spec v4 section 17) ------------------------------
# One CPU core timing H8's FAISS indexes. Each run writes four files with one stamp:
# <stamp>_<kind>hnsw_h100.csv (one row per timed search), <kind>acc (the untimed
# pass's accuracy), <kind>cal (the null calls) and <stamp>_<kind>hnsw_h100.json.
@dataclass(frozen=True, slots=True)
class IndexTiming:
    """The four files of one run of job C3 or C3b."""

    kind: str  # "c3" or "c3b"
    stamp: str
    path: Path  # the per-search file
    times: pd.DataFrame  # config.C3_TIME_COLUMNS
    accuracy: pd.DataFrame  # config.C3_ACC_COLUMNS
    null_calls: pd.DataFrame  # config.C3_CAL_COLUMNS
    sidecar: dict[str, JsonValue]
    finished_utc: datetime | None
    finished_source: str  # "recorded", or how it was derived for an older sidecar

    def text(self, key: str) -> str:
        """A text field of the sidecar; anything else is an error of the file."""
        value = self.sidecar.get(key)
        if not isinstance(value, str):
            raise ValueError(f"{self.path.name}: sidecar field {key!r} is not text")
        return value


def index_timing_path(results_dir: Path, kind: str) -> Path | None:
    """The newest per-search file of a kind that holds rows, by name."""
    if kind not in config.ANN_TIME_KINDS:
        raise ValueError(f"unknown index timing kind {kind!r}")
    return newest(results_dir, f"{kind}hnsw").path


def read_index_timing(path: Path, kind: str) -> IndexTiming:
    """Read one run; its other three files must exist and agree with it."""
    stamp = stamp_of(path, f"{kind}hnsw")
    acc_path = path.with_name(stamp + kind_tail(f"{kind}acc"))
    cal_path = path.with_name(stamp + kind_tail(f"{kind}cal"))
    side_path = path.with_name(f"{stamp}_{kind}hnsw_h100.json")
    for other in (acc_path, cal_path, side_path):
        if not other.is_file():
            raise FileNotFoundError(f"{other} is missing beside {path.name}")
    times = _read(path, config.C3_TIME_COLUMNS)
    accuracy = _read(acc_path, config.C3_ACC_COLUMNS)
    null_calls = _read(cal_path, config.C3_CAL_COLUMNS)
    sidecar = read_json_object(side_path)
    recorded_kind = sidecar.get("kind", "c3")
    if recorded_kind != kind:
        raise ValueError(
            f"{side_path.name}: kind {recorded_kind!r}, file says {kind!r}"
        )
    finished_utc, finished_source = _finished(sidecar)
    timed = set(
        zip(_texts(times, "family"), _ints(times, "effort").tolist(), strict=True)
    )
    scored = set(
        zip(_texts(accuracy, "family"), _ints(accuracy, "effort").tolist(), strict=True)
    )
    if timed != scored:
        raise ValueError(
            f"{path.name} and {acc_path.name} cover different efforts: "
            f"timed only {sorted(timed - scored)}, scored only {sorted(scored - timed)}"
        )
    return IndexTiming(
        kind,
        stamp,
        path,
        times,
        accuracy,
        null_calls,
        sidecar,
        finished_utc,
        finished_source,
    )


def _finished(sidecar: Mapping[str, JsonValue]) -> tuple[datetime | None, str]:
    """When the measurement ended. A sidecar written before 2026-10-28 holds no
    ``finished_utc``. For it, the start plus the timed seconds is used: a lower
    bound only, earlier than the true end by the builds, the gates and the
    untimed pass before the timed passes (tens of minutes at 10^6) and by the
    writing after them. The reason the rule gives says so whenever it is used."""
    finished = sidecar.get("finished_utc")
    if isinstance(finished, str):
        return datetime.fromisoformat(finished), "recorded"
    started = sidecar.get("started_utc")
    seconds = sidecar.get("timed_seconds")
    if isinstance(started, str) and isinstance(seconds, (int, float)):
        derived = datetime.fromisoformat(started) + timedelta(seconds=float(seconds))
        return derived, "a lower bound: started_utc + timed_seconds (no finished_utc)"
    return None, "unknown"


@dataclass(frozen=True, slots=True)
class JudgedTiming:
    """The run that judges H8 (c) under the registered rule, and why."""

    run: IndexTiming | None
    other: IndexTiming | None  # the run not used, when both exist
    reason: str
    preliminary: bool  # True while the rule could still choose the other run


def judging_index_timing(
    results_dir: Path, now: datetime | None = None
) -> JudgedTiming:
    """C3 if it completed by the cutoff; otherwise C3b (predictions file, section 9).

    Before the cutoff, with no completed C3, C3b's numbers are preliminary.
    """
    found: dict[str, IndexTiming | None] = {}
    for kind in config.ANN_TIME_KINDS:
        path = index_timing_path(results_dir, kind)
        found[kind] = None if path is None else read_index_timing(path, kind)
    c3, c3b = found["c3"], found["c3b"]
    cutoff = datetime.fromisoformat(config.ANN_TIME_CUTOFF_UTC)
    moment = datetime.now(UTC) if now is None else now
    if c3 is not None and c3.finished_utc is not None and c3.finished_utc <= cutoff:
        return JudgedTiming(
            c3,
            c3b,
            f"C3 completed by the cutoff ({c3.stamp}; end {c3.finished_source})",
            False,
        )
    if c3b is not None:
        if moment < cutoff:
            return JudgedTiming(
                c3b,
                c3,
                f"C3b ({c3b.stamp}); C3 has not completed, before the cutoff",
                True,
            )
        return JudgedTiming(
            c3b, c3, f"C3b ({c3b.stamp}); C3 did not complete by the cutoff", False
        )
    if c3 is not None:
        when = (
            "after the cutoff"
            if c3.finished_utc is not None
            else "at an unrecorded time"
        )
        return JudgedTiming(
            c3, None, f"C3 ({c3.stamp}) completed {when} and no C3b exists", False
        )
    return JudgedTiming(None, None, "no *_c3hnsw_h100.csv or *_c3bhnsw_h100.csv", True)


# --- Job C4, real-data part (Task 011, sections 0.5 and 9; spec C17) ---------------
# A run of kind "c4" (whole node) or "c4b" (one GPU) writes, with one stamp,
# <stamp>_<kind>real_h100.csv (one row per impl, query and timed repetition) and
# <stamp>_<kind>ans_h100.csv (the K rows each arm returned for each query,
# repetition 0). Each run is read on its own.
def real_kind(kind: str) -> str:
    """The file kind of a run's per-repetition file: "c4real" or "c4breal"."""
    if kind not in config.C4_KINDS:
        raise ValueError(f"unknown C4 kind {kind!r}; expected {list(config.C4_KINDS)}")
    return kind + config.C4_REAL_SUFFIX


def answers_kind(kind: str) -> str:
    """The file kind of a run's answers file: "c4ans" or "c4bans"."""
    if kind not in config.C4_KINDS:
        raise ValueError(f"unknown C4 kind {kind!r}; expected {list(config.C4_KINDS)}")
    return kind + config.C4_ANSWERS_SUFFIX


@dataclass(frozen=True, slots=True)
class RealRun:
    """The two files of one run of job C4's real-data part.

    ``times`` keeps every column of config.C4_REAL_COLUMNS, one row per (impl,
    query, rep); ``answers`` every column of config.C4_ANS_COLUMNS, one row per
    (impl, query, rank). Coverage (which queries and repetitions each arm holds)
    is not judged here: analysis.check_answers reports it.
    """

    kind: str  # "c4" (whole node) or "c4b" (one GPU)
    stamp: str
    path: Path  # <stamp>_<kind>real_h100.csv
    answers_path: Path  # <stamp>_<kind>ans_h100.csv
    times: pd.DataFrame
    answers: pd.DataFrame
    git_commit: str
    job_id: str
    hostname: str
    gpu_name: str
    corpus: str
    n: int  # corpus rows scored per query
    k: int
    capacity: Mapping[str, int]  # by impl: rescore slots, 0 for arms without them

    @property
    def impls(self) -> tuple[str, ...]:
        """The arms the run holds, in the order of config.C4_REAL_IMPLS."""
        present = set(_texts(self.times, "impl")) | set(_texts(self.answers, "impl"))
        return tuple(impl for impl in config.C4_REAL_IMPLS if impl in present)


@dataclass(frozen=True, slots=True)
class RealRunFile:
    """Where one run's per-repetition file is, and its kind."""

    kind: str  # "c4" or "c4b"
    path: Path  # <stamp>_<kind>real_h100.csv


@dataclass(frozen=True, slots=True)
class RealRunsFound:
    """Every run of job C4's real-data part in a directory, by stamp then kind."""

    runs: tuple[RealRunFile, ...]  # runs whose two files hold rows
    empty: tuple[RealRunFile, ...]  # runs whose two files hold a header and no row


def real_run_path(results_dir: Path, stamp: str, kind: str) -> Path:
    """The per-repetition file of a run (not checked to exist)."""
    return results_dir / f"{stamp}{kind_tail(real_kind(kind))}"


def real_run_paths(
    results_dir: Path, kinds: Sequence[str] = config.C4_KINDS
) -> RealRunsFound:
    """Every run of the given kinds. Both files of a stamp must exist; a run whose
    files hold a header and no row (the job stopped before its first query) is
    passed over and reported."""
    runs: list[RealRunFile] = []
    empty: list[RealRunFile] = []
    for kind in kinds:
        timed_kind, ans_kind = real_kind(kind), answers_kind(kind)
        timed = {
            stamp_of(path, timed_kind): path
            for path in results_dir.glob(f"*{kind_tail(timed_kind)}")
        }
        answers = {
            stamp_of(path, ans_kind): path
            for path in results_dir.glob(f"*{kind_tail(ans_kind)}")
        }
        unpaired = sorted(set(timed) ^ set(answers))
        if unpaired:
            raise FileNotFoundError(
                f"{results_dir}: stamps {unpaired} have one of "
                f"*{kind_tail(timed_kind)} and *{kind_tail(ans_kind)} but not the "
                "other; a run writes both"
            )
        for stamp in sorted(timed):
            holds = has_rows(timed[stamp]), has_rows(answers[stamp])
            if holds == (True, True):
                runs.append(RealRunFile(kind, timed[stamp]))
            elif holds == (False, False):
                empty.append(RealRunFile(kind, timed[stamp]))
            else:
                which = timed[stamp] if holds[1] else answers[stamp]
                raise ValueError(
                    f"{which.name} holds no row while the other file of {stamp} does"
                )
    runs.sort(key=lambda found: (found.path.name, found.kind))
    return RealRunsFound(tuple(runs), tuple(empty))


def _check_unique(path: Path, frame: pd.DataFrame, columns: Sequence[str]) -> None:
    repeated = frame[frame.duplicated(subset=list(columns), keep=False)]
    if not repeated.empty:
        first = repeated.iloc[0]
        example = ", ".join(f"{name}={first[name]}" for name in columns)
        raise ValueError(
            f"{path}: {len(repeated)} rows repeat a ({', '.join(columns)}) key, "
            f"for example {example}; each is written once"
        )


def _check_impls(path: Path, frame: pd.DataFrame) -> None:
    unknown = sorted(set(_texts(frame, "impl")) - set(config.C4_REAL_IMPLS))
    if unknown:
        raise ValueError(
            f"{path}: unknown impl values {unknown}; "
            f"expected {list(config.C4_REAL_IMPLS)}"
        )


def _check_finite(path: Path, frame: pd.DataFrame, column: str, *, sign: bool) -> None:
    values = _floats(frame, column)
    if not bool(np.isfinite(values).all()) or (sign and bool((values < 0.0).any())):
        what = "a negative or non-finite" if sign else "a non-finite"
        raise ValueError(f"{path}: {column!r} holds {what} value")


def _check_times(path: Path, times: pd.DataFrame, k: int) -> dict[str, int]:
    """Value checks of the per-repetition file; returns the capacity of each arm."""
    _check_impls(path, times)
    _check_unique(path, times, ("impl", "query", "rep"))
    for column in config.PHASE_COLUMNS:
        _check_finite(path, times, column, sign=True)
    for column in ("kth_coarse", "threshold"):
        _check_finite(path, times, column, sign=False)
    for column in ("query", "rep", "window_w", "capacity"):
        if bool((_ints(times, column) < 0).any()):
            raise ValueError(f"{path}: {column!r} holds a negative value")
    fallback = _ints(times, "fallback")
    if not bool(np.isin(fallback, (0, 1)).all()):
        raise ValueError(f"{path}: 'fallback' holds a value other than 0 and 1")
    pattern = re.compile(config.C4_HASH_PATTERN)
    malformed = sorted(
        {text for text in _texts(times, "answer_hash") if not pattern.fullmatch(text)}
    )
    if malformed:
        raise ValueError(
            f"{path}: {len(malformed)} answer_hash values are not 16 lowercase hex "
            f"digits, for example {malformed[:3]}"
        )

    capacity: dict[str, int] = {}
    impls = np.asarray(_texts(times, "impl"))
    for impl in sorted(set(impls.tolist())):
        mine = times[impls == impl]
        values = sorted({int(value) for value in _ints(mine, "capacity")})
        if len(values) != 1:
            raise ValueError(f"{path}: {impl} has several capacities: {values}")
        slots = values[0]
        windows, falls = _ints(mine, "window_w"), _ints(mine, "fallback")
        if impl in config.C4_CAPACITY_IMPLS:
            if slots < k:
                raise ValueError(f"{path}: {impl} has capacity {slots} below K = {k}")
            # Without a second pass the rescore grid holds every row rescored.
            over = int(((falls == 0) & (windows > slots)).sum())
            if over:
                raise ValueError(
                    f"{path}: {impl}: {over} rows rescore more than the capacity "
                    f"{slots} with fallback 0"
                )
        else:
            if slots != 0 or bool((falls != 0).any()):
                raise ValueError(
                    f"{path}: {impl} has no rescore grid, yet holds capacity {slots} "
                    "or a fallback pass"
                )
            if impl == "gpu_warp_topk" and bool((windows != 0).any()):
                raise ValueError(f"{path}: gpu_warp_topk rescores rows (window_w > 0)")
        capacity[impl] = slots
    return capacity


def _check_answers(path: Path, answers: pd.DataFrame, n: int, k: int) -> None:
    _check_impls(path, answers)
    _check_unique(path, answers, ("impl", "query", "rank"))
    _check_finite(path, answers, "score", sign=False)
    if bool((_ints(answers, "query") < 0).any()):
        raise ValueError(f"{path}: 'query' holds a negative value")
    ranks = _ints(answers, "rank")
    if bool(((ranks < 0) | (ranks >= k)).any()):
        raise ValueError(f"{path}: 'rank' outside 0..{k - 1}")
    rows = _ints(answers, "row")
    if bool(((rows < 0) | (rows >= n)).any()):
        raise ValueError(f"{path}: 'row' outside the corpus rows 0..{n - 1}")


def read_real_run(path: Path, kind: str) -> RealRun:
    """Read one run from its per-repetition file; the answers file of the same
    stamp and kind must exist and agree with it on every job-level column."""
    stamp = stamp_of(path, real_kind(kind))
    answers_path = path.with_name(stamp + kind_tail(answers_kind(kind)))
    if not answers_path.is_file():
        raise FileNotFoundError(f"{answers_path} is missing beside {path.name}")
    times = _read(path, config.C4_REAL_COLUMNS)
    answers = _read(answers_path, config.C4_ANS_COLUMNS)

    job = {
        column: _job_value(path, times, column)
        for column in (*config.C4_JOB_COLUMNS, "gpu_name", "n", "k")
    }
    for column in config.C4_JOB_COLUMNS:
        other = _job_value(answers_path, answers, column)
        if other != job[column]:
            raise ValueError(
                f"{answers_path.name} has {column} {other!r}, "
                f"{path.name} has {job[column]!r}: not the same run"
            )
    n, k = int(job["n"]), int(job["k"])
    if k != config.TOP_K:
        raise ValueError(f"{path}: k is {k}, expected {config.TOP_K}")
    if n <= k:
        raise ValueError(f"{path}: n is {n}, no larger than K = {k}")
    capacity = _check_times(path, times, k)
    _check_answers(answers_path, answers, n, k)
    return RealRun(
        kind=kind,
        stamp=stamp,
        path=path,
        answers_path=answers_path,
        times=times,
        answers=answers,
        git_commit=job["git_commit"],
        job_id=job["job_id"],
        hostname=job["hostname"],
        gpu_name=job["gpu_name"],
        corpus=job["corpus"],
        n=n,
        k=k,
        capacity=capacity,
    )


# --- Job C4: a whole run, and which run judges (predictions file, section 9) -------
# A run of kind <kind> writes, with one stamp, its real-data files (above), its
# synthetic part (<stamp>_<kind>_h100.csv, ordinary results rows), its calibration
# (<stamp>_<kind>cal_h100.csv), and the job log results/slurm-<job_id>.out.
@dataclass(frozen=True, slots=True)
class C4Run:
    """Every file of one run of job C4, and whether it is complete."""

    kind: str  # "c4" (whole node) or "c4b" (one GPU)
    stamp: str
    real: RealRun
    synthetic: Run | None  # part 1; None when absent or when it failed to read
    calibration: Calibration | None
    log: Path | None  # the job log, for the hardware record of the run header
    finished_utc: datetime  # the last row of the real-data file
    gaps: tuple[str, ...]  # what is missing for the run to be complete
    failures: tuple[str, ...]  # recorded violations: nothing is read from the run

    @property
    def complete(self) -> bool:
        return not self.gaps and not self.failures

    @property
    def label(self) -> str:
        return "C4" if self.kind == "c4" else "C4b"


def c4_order_configs(path: Path = config.C4_ORDER_FILE) -> tuple[ConfigKey, ...]:
    """The configurations of part 1, as the writer keys them (src/main.cpp): the
    two_stage arms scan int8 and record their window, gpu_warp_topk is fp32 with
    no window, every GPU arm one thread and one device."""
    keys: list[ConfigKey] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.split("#", 1)[0].split()
        if not text:
            continue
        flags = dict(zip(text[::2], text[1::2], strict=True))
        impl = flags["--impl"]
        if impl in ("two_stage", "two_stage_gpu", "two_stage_gpu_res"):
            fmt, window = "int8", int(flags["--window"])
        elif impl == "gpu_warp_topk":
            fmt, window = "fp32", 0
        elif impl == "gpu_warp":
            fmt, window = flags["--format"], 0
        else:
            raise ValueError(f"{path}: {impl} is not an arm of job C4")
        keys.append(ConfigKey(impl, fmt, int(flags["--n"]), window, 1, 1))
    if len(set(keys)) != len(keys):
        raise ValueError(f"{path}: a configuration is listed twice")
    return tuple(keys)


def _local_to_utc(text: str) -> datetime:
    """A timestamp the binary wrote (the node's local time, no zone) in UTC."""
    local = datetime.fromisoformat(text)
    if local.tzinfo is not None:
        return local.astimezone(UTC)
    return local.replace(tzinfo=ZoneInfo(config.C4_CLOCK_ZONE)).astimezone(UTC)


def _real_gaps(real: RealRun) -> list[str]:
    """Coverage of part 2: all four arms, every held-out query, one set of reps."""
    gaps: list[str] = []
    times = real.times
    missing = [impl for impl in config.C4_REAL_IMPLS if impl not in real.impls]
    if missing:
        gaps.append(f"{real.path.name}: no rows for {missing}")
    queries = sorted({int(q) for q in _ints(times, "query")})
    if queries != list(range(config.N_QUERIES)):
        gaps.append(
            f"{real.path.name}: {len(queries)} queries, not the "
            f"{config.N_QUERIES:,} held out (0..{config.N_QUERIES - 1})"
        )
    reps = times.groupby(["impl", "query"])["rep"].agg(["count", "max", "min"])
    pairs = len(config.C4_REAL_IMPLS) * config.N_QUERIES
    if len(reps) != pairs:
        gaps.append(
            f"{real.path.name}: {len(reps):,} (arm, query) pairs timed, not {pairs:,}"
        )
    counts = sorted({int(c) for c in reps["count"]})
    uneven = (reps["min"] != 0) | (reps["max"] != reps["count"] - 1)
    if len(counts) != 1 or bool(uneven.any()):
        gaps.append(
            f"{real.path.name}: repetitions differ between arms or queries "
            f"(counts {counts[:5]})"
        )
    answered = real.answers.groupby(["impl", "query"])["rank"].count()
    if len(answered) != pairs or bool((answered != real.k).any()):
        gaps.append(f"{real.path.name}: the answers do not hold K rows per query")
    return gaps


def read_c4_run(found: RealRunFile, results_dir: Path) -> C4Run:
    """One run, its four files paired by stamp and its job log by job id."""
    real = read_real_run(found.path, found.kind)
    gaps = _real_gaps(real)
    failures: list[str] = []
    flagged = int((_ints(real.times, "violations") != 0).sum())
    if flagged:
        failures.append(
            f"{real.path.name}: {flagged} rows record violations; the run failed its "
            "own check and no number is read from it"
        )
    synthetic: Run | None = None
    part1 = results_dir / f"{real.stamp}{kind_tail(found.kind)}"
    if not part1.is_file() or not has_rows(part1):
        gaps.append(f"no {part1.name} (part 1)")
    else:
        try:
            synthetic = read_results(part1)
        except ValueError as error:
            if "bound violations" not in str(error):
                raise
            failures.append(str(error))
    if synthetic is not None:
        absent = [
            key.label()
            for key in c4_order_configs()
            if synthetic.find(
                key.impl, key.format, key.n, window_w=key.window_w, gpus=key.gpus
            )
            is None
        ]
        if absent:
            gaps.append(f"{part1.name}: no rows for {absent}")
    cal_path = results_dir / f"{real.stamp}{kind_tail(found.kind + 'cal')}"
    calibration = (
        read_calibration(cal_path)
        if cal_path.is_file() and has_rows(cal_path)
        else None
    )
    log = results_dir / f"slurm-{real.job_id}.out"
    finished = max(_local_to_utc(text) for text in _texts(real.times, "timestamp"))
    return C4Run(
        kind=found.kind,
        stamp=real.stamp,
        real=real,
        synthetic=synthetic,
        calibration=calibration,
        log=log if log.is_file() else None,
        finished_utc=finished,
        gaps=tuple(gaps),
        failures=tuple(failures),
    )


@dataclass(frozen=True, slots=True)
class JudgedC4:
    """The C4 run that judges the timing clauses (H11, H14) under the registered
    rule, every run read (H12 is judged on each complete one), and why."""

    run: C4Run | None
    runs: tuple[C4Run, ...]  # the newest run of each kind, complete or not
    reason: str
    preliminary: bool  # True while the rule could still choose the other run
    by_cutoff: bool  # the judging run completed by 2026-10-30 12:00 EDT
    notes: tuple[str, ...]


def judging_c4(results_dir: Path, now: datetime | None = None) -> JudgedC4:
    """The whole-node run if it completed by the cutoff, otherwise the 1-GPU run
    (predictions file, section 9, 2026-10-28). Before the cutoff, with no
    completed whole-node run, the 1-GPU run's numbers are preliminary."""
    notes: list[str] = []
    found = real_run_paths(results_dir)
    for empty in found.empty:
        notes.append(f"skipped {empty.path.name}: a header and no row")
    newest_of: dict[str, RealRunFile] = {}
    for candidate in found.runs:
        kept = newest_of.get(candidate.kind)
        if kept is not None:
            older = min(kept, candidate, key=lambda f: f.path.name)
            notes.append(f"not used: {older.path.name} (an older run of its kind)")
        if kept is None or candidate.path.name > kept.path.name:
            newest_of[candidate.kind] = candidate
    runs = {kind: read_c4_run(f, results_dir) for kind, f in newest_of.items()}
    for run in runs.values():
        for gap in run.gaps:
            notes.append(f"{run.label} incomplete: {gap}")
        for failure in run.failures:
            notes.append(f"{run.label} FAILED: {failure}")
    whole, shared = runs.get("c4"), runs.get("c4b")
    cutoff = datetime.fromisoformat(config.C4_CUTOFF_UTC)
    moment = datetime.now(UTC) if now is None else now
    every = tuple(run for run in (whole, shared) if run is not None)

    def by(run: C4Run) -> bool:
        return run.finished_utc <= cutoff

    if whole is not None and whole.complete and by(whole):
        return JudgedC4(
            whole, every, f"C4 completed by the cutoff ({whole.stamp})", False, True,
            tuple(notes),
        )  # fmt: skip
    if shared is not None and shared.complete:
        if moment < cutoff:
            return JudgedC4(
                shared, every,
                f"C4b ({shared.stamp}); C4 has not completed (or failed its own "
                "check), before the cutoff",
                True, by(shared), tuple(notes),
            )  # fmt: skip
        return JudgedC4(
            shared, every,
            f"C4b ({shared.stamp}); C4 did not complete (and pass its own check) "
            "by the cutoff",
            False, by(shared), tuple(notes),
        )  # fmt: skip
    if whole is not None and whole.complete:
        return JudgedC4(
            whole, every,
            f"C4 ({whole.stamp}) completed after the cutoff and no complete C4b exists",
            False, False, tuple(notes),
        )  # fmt: skip
    reason = (
        "no complete run of job C4"
        if every
        else "no *_c4real_h100.csv or *_c4breal_h100.csv"
    )
    return JudgedC4(None, every, reason, moment < cutoff, False, tuple(notes))
