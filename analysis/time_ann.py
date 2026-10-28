"""Job C3: H8's indexes timed on one core (spec v4 C14; predictions file, H8 (c)).

Builds H8's HNSW build A and its IVF-Flat index on the 10^6 corpus with every
core this process may use, and holds each to H8's gate. Then it pins its
searching thread to one core, sets FAISS to one thread, and searches one query
per call:

  1. A null-call calibration: a one-row index, clocked the same way, measures
     what the call itself costs (the analogue of the launch constant).
  2. An untimed pass: every query at every effort, through the checked search
     path, scored with H8's tie rule. The accuracy beside each time comes from
     this build in this job, and the pass warms the caches.
  3. Timed passes: efforts interleaved within each pass, queries in stored
     order, time.perf_counter_ns around the library's search call alone (the
     Python binding and its two output arrays included). An effort gets
     ANN_TIME_REPS_CHEAP passes if its untimed median is at most
     ANN_TIME_CHEAP_MS, ANN_TIME_REPS_COSTLY up to ANN_TIME_COSTLY_MS and
     ANN_TIME_REPS_COSTLIEST above; the sidecar records the counts.

Provenance that is constant over the job is in the sidecar; each row holds
only what varies, so that the per-search file stays within a git host's file
limit (spec v4 section 17, amended 2026-10-27).

Outputs under --out-dir (never overwritten), named by the job's --stamp and --kind
(c3 below; c3b, the shared-node fallback, writes the same files as c3b...):
  <stamp>_c3hnsw_h100.csv   family, effort, rep, query, search_ns
  <stamp>_c3acc_h100.csv    family, effort, query, tol_hits, strict_hits, ndis,
                            coarse_ndis
  <stamp>_c3cal_h100.csv    rep, call, null_ns
  <stamp>_c3hnsw_h100.json  the sidecar

From the repository root, in job C3 (jobs/c3_hnsw_time.sbatch):
    python -m analysis.time_ann --rows 1000000 --stamp <stamp> --search-cpu <core> \\
        --out-dir results --require-clean
"""

import argparse
import gc
import hashlib
import importlib.metadata
import os
import platform
import re
import resource
import socket
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
import pandas as pd

from . import ann_faiss, config
from .data_real import (
    Corpus,
    JsonValue,
    Manifest,
    data_sha256,
    load_corpus,
    load_manifest,
    load_queries,
    write_json_atomic,
)
from .study_ann import (
    PARTS,
    Built,
    CorpusRows,
    Gate,
    Truth,
    build_hnsw,
    build_ivf,
    load_truth,
    run_gate,
    score_hit,
)

SCHEMA_VERSION: Final = 1
FAMILIES: Final = ("hnsw", "ivf")
EFFORT_NAMES: Final[Mapping[str, str]] = {"hnsw": "efSearch", "ivf": "nprobe"}
GRIDS: Final[Mapping[str, tuple[int, ...]]] = {
    "hnsw": config.ANN_TIME_EF_SEARCH,
    "ivf": config.ANN_TIME_NPROBE,
}
STAMP_PATTERN: Final = re.compile(r"[A-Za-z0-9_-]+")
# c3: a whole gpu-h100sxm node with its GPU allocated, the run spec v4 registers.
# c3b: the fallback without a GPU, on cores of a node other jobs share (spec v4 §17,
# amended 2026-10-27); its files carry their own kind so the two never mix.
KINDS: Final = config.ANN_TIME_KINDS
ANALYSIS_INFO: Final = config.REPO_ROOT / "ANALYSIS_INFO"  # written by jarvis-sync
TIME_COLUMNS: Final = tuple(config.C3_TIME_COLUMNS)
ACC_COLUMNS: Final = tuple(config.C3_ACC_COLUMNS)
CAL_COLUMNS: Final = tuple(config.C3_CAL_COLUMNS)
NS_PER_MS: Final = 1_000_000


# --- Provenance --------------------------------------------------------------------
def git_commit() -> str:
    """The analysis code's commit: ANALYSIS_INFO on JARVIS, git on the laptop."""
    if ANALYSIS_INFO.exists():
        for line in ANALYSIS_INFO.read_text().splitlines():
            if line.startswith("git="):
                return line.removeprefix("git=").strip() or "unknown"
        return "unknown"
    try:
        head = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=config.REPO_ROOT,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--", "analysis"],
            capture_output=True,
            text=True,
            check=True,
            cwd=config.REPO_ROOT,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{head}-dirty" if dirty else head


def cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    try:
        return subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def cpus_allowed() -> str:
    status = Path("/proc/self/status")
    if status.exists():
        for line in status.read_text().splitlines():
            if line.startswith("Cpus_allowed_list:"):
                return line.split(":", 1)[1].strip()
    return "unknown"


def pin_to(cpu: int | None) -> str:
    """Pin the searching thread to one core; returns what was done.

    On Linux sched_setaffinity(0, ...) applies to the calling thread. FAISS's
    OpenMP workers from the build keep their cores and sit idle while the
    searches run on one FAISS thread (the job sets OMP_WAIT_POLICY=PASSIVE).
    """
    if cpu is None:
        return "not pinned"
    if sys.platform == "linux":
        os.sched_setaffinity(0, {cpu})
        if os.sched_getaffinity(0) != {cpu}:
            raise RuntimeError(f"pinning to core {cpu} did not take")
        return f"searching thread pinned to core {cpu} with sched_setaffinity"
    raise RuntimeError("--search-cpu needs Linux; this platform cannot pin a thread")


def first_line(path: Path) -> str:
    try:
        return path.read_text().splitlines()[0].strip()
    except (OSError, IndexError):
        return "unknown"


def core_state(cpu: int | None) -> dict[str, JsonValue]:
    """Frequency settings of the search core and the huge-page policy, as read now."""
    state: dict[str, JsonValue] = {
        "transparent_hugepage": first_line(
            Path("/sys/kernel/mm/transparent_hugepage/enabled")
        )
    }
    if cpu is not None:
        freq = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq")
        state["scaling_governor"] = first_line(freq / "scaling_governor")
        state["scaling_cur_freq_khz"] = first_line(freq / "scaling_cur_freq")
    return state


def installed_packages() -> list[JsonValue]:
    """Every distribution in this interpreter's environment, as name==version."""
    found = {
        f"{dist.metadata['Name']}=={dist.version}"
        for dist in importlib.metadata.distributions()
    }
    return [*sorted(found)]


def environment_settings() -> dict[str, JsonValue]:
    """Variables that can change threads, SIMD level or imports, and the job's own."""
    prefixes = ("OMP_", "GOMP_", "KMP_", "OPENBLAS", "MKL_", "FAISS_", "PYTHON", "C3_")
    return {
        name: value
        for name, value in sorted(os.environ.items())
        if name.startswith(prefixes)
    }


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def peak_rss_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak) if sys.platform == "darwin" else int(peak) * 1024


# --- Inputs ------------------------------------------------------------------------
def verify_shards(manifest: Manifest, nominal_rows: int) -> list[JsonValue]:
    """Hash every shard the corpus uses against the manifest; returns the hashes."""
    checked: list[JsonValue] = []
    for record in manifest.shards:
        if record.dataset_row_start >= nominal_rows:
            break
        shard: npt.NDArray[np.float32] = np.load(
            config.SHARDS_DIR / record.file, mmap_mode="r"
        )
        digest = data_sha256(shard)
        if digest != record.data_sha256:
            raise ValueError(f"{record.file} does not match the manifest's checksum")
        checked.append({"file": record.file, "data_sha256": digest})
    return checked


@dataclass(frozen=True, slots=True)
class Family:
    name: str
    built: Built
    identity_sha256: str  # HNSW: the graph; IVF: centroids and list sizes
    gate: Gate


def build_family(name: str, corpus: Corpus, vectors: CorpusRows) -> Built:
    """H8's build A of the HNSW index, or its IVF-Flat index, on every core."""
    if name == "hnsw":
        return build_hnsw(PARTS["hnsw_a"], corpus, vectors, check_threads=False)
    return build_ivf(PARTS["ivf"], corpus, vectors)


def identity_of(built: Built) -> str:
    index = built.index
    if isinstance(index, ann_faiss.IvfIndex):
        return index.content_sha256()
    return index.graph_sha256()


# --- Measurement -------------------------------------------------------------------
def passes_for(median_ms: float, cap: int | None) -> int:
    if median_ms <= config.ANN_TIME_CHEAP_MS:
        reps = config.ANN_TIME_REPS_CHEAP
    elif median_ms <= config.ANN_TIME_COSTLY_MS:
        reps = config.ANN_TIME_REPS_COSTLY
    else:
        reps = config.ANN_TIME_REPS_COSTLIEST
    return reps if cap is None else min(reps, cap)


def null_calls(queries: Sequence[npt.NDArray[np.float32]], passes: int) -> pd.DataFrame:
    """The call's own cost, clocked as the searches are; warmed first, untimed."""
    index = ann_faiss.NullIndex(config.DIMS)
    calls = config.ANN_TIME_NULL_CALLS
    k = 1
    for call in range(calls):
        index.search_raw(queries[call % len(queries)], k)
    clock = time.perf_counter_ns
    search = index.search_raw
    rep_col = np.empty(passes * calls, dtype=np.int64)
    call_col = np.empty(passes * calls, dtype=np.int64)
    ns_col = np.empty(passes * calls, dtype=np.int64)
    i = 0
    for rep in range(passes):
        for call in range(calls):
            query = queries[call % len(queries)]
            t0 = clock()
            search(query, k)
            t1 = clock()
            rep_col[i], call_col[i], ns_col[i] = rep, call, t1 - t0
            i += 1
    return pd.DataFrame({"rep": rep_col, "call": call_col, "null_ns": ns_col})


def untimed_pass(
    family: Family,
    queries: npt.NDArray[np.float32],
    truth: Truth,
    vectors: CorpusRows,
    k: int,
) -> tuple[list[dict[str, int | str]], dict[int, float]]:
    """Accuracy under H8's tie rule at every effort, and each effort's median ms."""
    rows: list[dict[str, int | str]] = []
    medians: dict[int, float] = {}
    clock = time.perf_counter_ns
    for effort in GRIDS[family.name]:
        spent: list[int] = []
        for q in range(queries.shape[0]):
            query = queries[q]
            t0 = clock()
            hit = family.built.search(query, effort)
            spent.append(clock() - t0)
            item = score_hit(hit, q, query, family.built.row_of_id, truth, vectors, k)
            rows.append(
                {
                    "family": family.name,
                    "effort": effort,
                    "query": q,
                    "tol_hits": item.tol_hits,
                    "strict_hits": item.strict_hits,
                    "ndis": item.ndis,
                    "coarse_ndis": item.coarse_ndis,
                }
            )
        medians[effort] = float(np.median(spent)) / NS_PER_MS
        missed = sum(1 for row in rows[-queries.shape[0] :] if int(row["tol_hits"]) < k)
        print(
            f"  {family.name} {EFFORT_NAMES[family.name]} {effort}: untimed median "
            f"{medians[effort]:.3f} ms, {missed} queries with a miss",
            flush=True,
        )
    return rows, medians


def raw_warmup(
    families: Sequence[Family],
    queries: Sequence[npt.NDArray[np.float32]],
    k: int,
) -> None:
    """The exact timed call, untimed, at every effort, before the first pass."""
    for family in families:
        index = family.built.index
        for effort in GRIDS[family.name]:
            index.set_effort(effort)
            for query in queries[: config.ANN_TIME_RAW_WARMUP]:
                index.search_raw(query, k)


def timed_passes(
    families: Sequence[Family],
    queries: Sequence[npt.NDArray[np.float32]],
    reps: Mapping[str, Mapping[int, int]],
    k: int,
) -> pd.DataFrame:
    """One row per timed search; efforts interleaved within each pass."""
    total = sum(n * len(queries) for grid in reps.values() for n in grid.values())
    family_col = np.empty(total, dtype=np.int64)
    effort_col = np.empty(total, dtype=np.int64)
    rep_col = np.empty(total, dtype=np.int64)
    query_col = np.empty(total, dtype=np.int64)
    ns_col = np.empty(total, dtype=np.int64)
    clock = time.perf_counter_ns
    passes = max(n for grid in reps.values() for n in grid.values())
    i = 0
    for rep in range(passes):
        for code, family in enumerate(families):
            index = family.built.index
            search = index.search_raw
            for effort in GRIDS[family.name]:
                if rep >= reps[family.name][effort]:
                    continue
                index.set_effort(effort)
                for q, query in enumerate(queries):
                    t0 = clock()
                    search(query, k)
                    t1 = clock()
                    family_col[i] = code
                    effort_col[i] = effort
                    rep_col[i] = rep
                    query_col[i] = q
                    ns_col[i] = t1 - t0
                    i += 1
        print(f"  pass {rep + 1}/{passes} done", flush=True)
    if i != total:
        raise RuntimeError(f"{i} searches timed where {total} were planned")
    names = np.array([family.name for family in families])
    return pd.DataFrame(
        {
            "family": names[family_col],
            "effort": effort_col,
            "rep": rep_col,
            "query": query_col,
            "search_ns": ns_col,
        }
    )


# --- Output ------------------------------------------------------------------------
def publish(tmp: Path, path: Path) -> None:
    """Give a finished file its name; fails, never overwrites, if the name exists."""
    os.link(tmp, path)
    tmp.unlink()


def write_csv(frame: pd.DataFrame, path: Path, columns: Sequence[str]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    frame.to_csv(tmp, index=False, columns=list(columns))
    publish(tmp, path)


def gate_record(gate: Gate) -> dict[str, JsonValue]:
    return {
        "passed": True,
        "max_abs_score_diff": gate.max_abs_score_diff,
        "max_diff_over_tolerance": gate.max_diff_over_tolerance,
        "queries_differing_by_row_identity": gate.strict_mismatch_queries,
    }


def run(args: argparse.Namespace) -> None:
    rows: int = args.rows
    stamp: str = args.stamp
    out_dir: Path = args.out_dir
    cap: int | None = args.passes_cap
    kind: str = args.kind
    paths = {
        "time": out_dir / f"{stamp}_{kind}hnsw_h100.csv",
        "acc": out_dir / f"{stamp}_{kind}acc_h100.csv",
        "cal": out_dir / f"{stamp}_{kind}cal_h100.csv",
        "sidecar": out_dir / f"{stamp}_{kind}hnsw_h100.json",
    }
    for path in paths.values():
        if path.exists():
            raise FileExistsError(f"{path} exists; results are never overwritten")
    commit = git_commit()
    if args.require_clean and (commit == "unknown" or commit.endswith("-dirty")):
        raise RuntimeError(
            f"the analysis code is at '{commit}'. Commit, push again and resubmit: "
            "a measurement job runs committed code only."
        )
    started_at = datetime.now(UTC).isoformat(timespec="seconds")
    allowed_at_start = cpus_allowed()

    k = config.TOP_K
    manifest = load_manifest()
    shards = verify_shards(manifest, rows)
    loaded = load_queries(manifest)
    queries = loaded.vectors
    corpus = load_corpus(rows, manifest)
    vectors = CorpusRows(corpus)
    truth = load_truth(rows, loaded.dataset_rows, k)
    info = ann_faiss.library()
    print(
        f"{kind}: {corpus.n_rows:,} rows, {queries.shape[0]:,} queries, faiss "
        f"{info.version}, {info.max_threads} threads to build, commit {commit}; "
        f"{len(shards)} shards match the manifest",
        flush=True,
    )

    families: list[Family] = []
    for name in FAMILIES:
        built = build_family(name, corpus, vectors)
        gate = run_gate(built, queries, truth, vectors, k)
        families.append(Family(name, built, identity_of(built), gate))
        print(
            f"  {name}: built in {built.build_seconds:.1f} s; gate passed "
            f"({gate.max_diff_over_tolerance:.3f} of the tolerance at worst)",
            flush=True,
        )

    ann_faiss.set_threads(1)
    pinned = pin_to(args.search_cpu)
    allowed_while_timing = cpus_allowed()
    one_row = [
        np.ascontiguousarray(queries[q : q + 1]) for q in range(queries.shape[0])
    ]
    print(f"  searching on one FAISS thread, {pinned}", flush=True)

    gc.disable()  # the null calls are clocked as the searches will be
    try:
        calibration = null_calls(one_row, config.ANN_TIME_REPS_CHEAP)
    finally:
        gc.enable()
    write_csv(calibration, paths["cal"], CAL_COLUMNS)
    accuracy: list[dict[str, int | str]] = []
    medians: dict[str, dict[int, float]] = {}
    for family in families:
        found, medians[family.name] = untimed_pass(family, queries, truth, vectors, k)
        accuracy.extend(found)
    write_csv(pd.DataFrame(accuracy), paths["acc"], ACC_COLUMNS)
    reps = {
        name: {effort: passes_for(ms, cap) for effort, ms in grid.items()}
        for name, grid in medians.items()
    }
    for name, grid in reps.items():
        counts = ", ".join(f"{effort}:{n}" for effort, n in grid.items())
        print(f"  timed passes, {EFFORT_NAMES[name]}: {counts}", flush=True)

    raw_warmup(families, one_row, k)
    state_before = core_state(args.search_cpu)
    load_before = os.getloadavg()
    gc.disable()
    began = time.perf_counter()
    try:
        timed = timed_passes(families, one_row, reps, k)
    finally:
        gc.enable()
    timed_seconds = time.perf_counter() - began
    load_after = os.getloadavg()
    state_after = core_state(args.search_cpu)
    write_csv(timed, paths["time"], TIME_COLUMNS)

    family_records: dict[str, JsonValue] = {}
    for family in families:
        family_records[family.name] = {
            "effort_name": EFFORT_NAMES[family.name],
            "details": family.built.details,
            "identity_sha256": family.identity_sha256,
            "build_seconds_context_only": round(family.built.build_seconds, 1),
            "gate": gate_record(family.gate),
            "grid": list(GRIDS[family.name]),
            # An input to the pass rule, from the checked path: not a result.
            "pass_rule_input_median_ms": {
                str(e): ms for e, ms in medians[family.name].items()
            },
            "timed_passes": {str(e): n for e, n in reps[family.name].items()},
        }
    sidecar: dict[str, JsonValue] = {
        "schema_version": SCHEMA_VERSION,
        "what": (
            "Job C3: per-query search time of H8's FAISS indexes on one core of the "
            "node type that ran the GPU scan, and their accuracy in the same job"
        ),
        "spec": "spec v4 C14; predictions file, H8 clause (c)",
        "stamp": stamp,
        "kind": kind,
        "started_utc": started_at,
        "job_id": os.environ.get("SLURM_JOB_ID", "none"),
        "hostname": socket.gethostname(),
        "git_commit": commit,
        "cpu_model": cpu_model(),
        "search_cpu": args.search_cpu if args.search_cpu is not None else "none",
        "pinning": pinned,
        "bind_command": os.environ.get("C3_BIND", "none"),
        "membind_node": os.environ.get("C3_MEMBIND_NODE", "none"),
        "core_state_before_timing": state_before,
        "core_state_after_timing": state_after,
        "environment": environment_settings(),
        "installed_packages": installed_packages(),
        "cpus_allowed_at_start": allowed_at_start,
        "cpus_allowed_while_timing": allowed_while_timing,
        "library": {
            "name": "faiss-cpu",
            "version": info.version,
            "compile_options": info.compile_options,
            "threads_at_build": info.max_threads,
            "threads_while_timing": 1,
        },
        "python": platform.python_version(),
        "numpy": np.__version__,
        "os": platform.platform(),
        "inputs": {
            "manifest": str(config.MANIFEST_PATH.relative_to(config.REPO_ROOT)),
            "manifest_sha256": file_sha256(config.MANIFEST_PATH),
            "shards_matching_manifest": shards,
            "query_vectors_sha256": manifest.query_vectors_sha256,
            "oracle_file": truth.oracle_file,
            "oracle_sha256": file_sha256(
                config.OFFLINE_RESULTS_DIR / truth.oracle_file
            ),
        },
        "nominal_rows": rows,
        "corpus_rows": corpus.n_rows,
        "queries": int(queries.shape[0]),
        "k": k,
        "tie_tolerance": config.ANN_TIE_TOLERANCE,
        "families": family_records,
        "passes_rule": (
            f"{config.ANN_TIME_REPS_CHEAP} timed passes where the untimed median is at "
            f"most {config.ANN_TIME_CHEAP_MS} ms, {config.ANN_TIME_REPS_COSTLY} up to "
            f"{config.ANN_TIME_COSTLY_MS} ms, {config.ANN_TIME_REPS_COSTLIEST} above"
        ),
        "passes_cap": cap if cap is not None else "none",
        "clock": (
            "time.perf_counter_ns around the library's search call alone, the Python "
            "binding and its two output arrays included; one query per call; one "
            "FAISS thread; Python's garbage collector off during the null calls and "
            "the timed passes; before the first pass, "
            f"{config.ANN_TIME_RAW_WARMUP} untimed calls of the timed path per effort"
        ),
        "order": (
            "passes outermost; within a pass HNSW then IVF, efforts interleaved, "
            "queries in stored order"
        ),
        "null_calls": {
            "index": "IndexFlatIP holding one vector, k = 1",
            "passes": config.ANN_TIME_REPS_CHEAP,
            "calls_per_pass": config.ANN_TIME_NULL_CALLS,
        },
        "timed_searches": len(timed),
        "timed_seconds": round(timed_seconds, 1),
        "load_average_before": [round(v, 2) for v in load_before],
        "load_average_after": [round(v, 2) for v in load_after],
        "peak_rss_bytes": peak_rss_bytes(),
        "files": {key: path.name for key, path in paths.items()},
        # When the measurement ended: which run judges H8 (c) depends on it.
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    tmp = paths["sidecar"].with_name(paths["sidecar"].name + ".tmp")
    write_json_atomic(tmp, sidecar)
    publish(tmp, paths["sidecar"])
    print(f"{kind}: wrote {', '.join(p.name for p in paths.values())}", flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m analysis.time_ann", description=__doc__.split("\n\n")[0]
    )
    parser.add_argument(
        "--rows", type=int, required=True, choices=config.OFFLINE_CORPUS_ROWS
    )
    parser.add_argument("--stamp", required=True, help="file-name prefix from the job")
    parser.add_argument(
        "--kind",
        choices=KINDS,
        default="c3",
        help="c3: the registered run; c3b: the shared-node fallback",
    )
    parser.add_argument("--out-dir", type=Path, default=config.RESULTS_DIR)
    parser.add_argument(
        "--search-cpu", type=int, default=None, help="core to pin the searches to"
    )
    parser.add_argument(
        "--passes-cap",
        type=int,
        default=None,
        help="pilot runs only: at most this many timed passes per effort",
    )
    parser.add_argument(
        "--require-clean",
        action="store_true",
        help="refuse to run unless the analysis code is committed (the job sets it)",
    )
    args = parser.parse_args(argv)
    if STAMP_PATTERN.fullmatch(args.stamp) is None:
        parser.error(f"--stamp {args.stamp!r} is not a file-name prefix")
    if args.passes_cap is not None and args.passes_cap < 1:
        parser.error("--passes-cap must be at least 1")
    if not args.out_dir.is_dir():
        parser.error(f"--out-dir {args.out_dir} is not a directory")
    run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
