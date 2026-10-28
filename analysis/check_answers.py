"""Job C4: does every arm return the exact top K for every real query, every time?

Reads each run of job C4's real-data part (Task 011, sections 0.5 and 6 WP-C), of
either kind: "c4" (a whole node) or "c4b" (one GPU). A run writes
<stamp>_<kind>real_h100.csv, one row per (impl, query, timed repetition) with the
answer's hash, and <stamp>_<kind>ans_h100.csv, the K corpus rows each arm
returned for each query in repetition 0. For every arm and query it checks:

  exact       K distinct rows at ranks 0..K-1, every one within H8's tie rule of
              the saved FP64 ranking (study_ann.load_truth: a row counts when it
              scores at least s_K - tau, the lossless tolerance at its largest);
  stable      every repetition's answer_hash is the same;
  hash_match  repetition 0's answer_hash is the FNV-1a hash of the answers file's
              rows in rank order, so the answers written are the answers timed.

and, per run, that the queries are 0..Q-1 with Q at most the 1,000 held out and
that every arm holds the same queries and repetitions. An arm passes when all of
its queries are exact, stable and matched and its coverage is complete. An arm
the run does not hold is reported as not measured, not as a failure.

Printed beside the verdict for information only, with no verdict resting on
them: the median total_ms over all rows and the median of the per-query medians;
and, when several runs are checked (the c4 and the c4b run), whether they
returned the same rows, query for query and arm for arm. Two runs may differ on a
query with a tie at rank K and both be exact.

Output under --out-dir, one file per run, never overwritten:
  answers_<kind>_<stamp>_check.csv  stamp, impl, query, tol_hits, strict_hits,
                                    exact, stable, hash_match (per arm and query)
A file that already exists is kept if this check reproduces it byte for byte and
refused otherwise, as analysis.oracle treats its saved ranking.

Usage, from the repository root:
    uv run --project analysis python -m analysis.check_answers
    uv run --project analysis python -m analysis.check_answers --stamp <stamp>
    uv run --project analysis python -m analysis.check_answers --kind c4b
The last line is ANSWERS=PASS or ANSWERS=FAIL; the exit status is 1 on FAIL.
"""

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations, pairwise
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

from . import config
from .data_real import DataError, corpus_row_count, load_manifest, load_queries
from .load_results import (
    DIRTY_SUFFIX,
    RealRun,
    RealRunFile,
    read_real_run,
    real_kind,
    real_run_path,
    real_run_paths,
)
from .oracle import OracleError
from .study_ann import Truth, load_truth

# FNV-1a, 64-bit (the binary's answer_hash).
FNV_OFFSET_BASIS: Final = 0xCBF29CE484222325
FNV_PRIME: Final = 0x100000001B3
MASK_64: Final = (1 << 64) - 1
UINT32_MAX: Final = 0xFFFFFFFF

CHECK_COLUMNS: Final = (
    "stamp", "impl", "query", "tol_hits", "strict_hits", "exact", "stable",
    "hash_match",
)  # fmt: skip
EXAMPLES: Final = 5  # failing queries printed per arm


def check_path(out_dir: Path, kind: str, stamp: str) -> Path:
    return out_dir / f"answers_{kind}_{stamp}_check.csv"


def run_label(run: RealRun) -> str:
    return f"{run.kind} {run.stamp}"


# --- The hash -------------------------------------------------------------------------
def fnv1a64(data: bytes) -> int:
    """FNV-1a, 64-bit, byte by byte."""
    value = FNV_OFFSET_BASIS
    for byte in data:
        value = ((value ^ byte) * FNV_PRIME) & MASK_64
    return value


def answer_hash(rows: Sequence[int]) -> str:
    """The binary's answer_hash of K corpus rows in rank order: FNV-1a 64 over
    their little-endian uint32 bytes, as 16 lowercase hex digits."""
    if any(row < 0 or row > UINT32_MAX for row in rows):
        raise ValueError(f"a corpus row outside uint32: {list(rows)}")
    return f"{fnv1a64(np.asarray(rows, dtype='<u4').tobytes()):016x}"


# --- One query of one arm -------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class QueryCheck:
    impl: str
    query: int
    rows: tuple[int, ...]  # the answers file's rows in rank order
    ranks_ok: bool  # the ranks are 0, 1, ..., len(rows) - 1
    distinct: bool
    tol_hits: int  # rows within the tie rule (truth.accepted)
    strict_hits: int  # rows of the oracle's own top K (truth.strict)
    exact: bool
    reps: int  # timed repetitions recorded
    hashes: int  # distinct answer_hash values over them
    stable: bool
    hash_match: bool
    # max |score - FP64 oracle| over the rows the oracle saved; nan if none
    score_diff: float
    ordered: bool  # scores do not increase with rank


@dataclass(frozen=True, slots=True)
class ArmVerdict:
    impl: str
    queries: int  # Q of the run
    exact: int
    unstable: int
    hash_mismatches: int
    problems: tuple[str, ...]  # coverage of this arm

    @property
    def passed(self) -> bool:
        return (
            self.exact == self.queries
            and self.unstable == 0
            and self.hash_mismatches == 0
            and not self.problems
        )


@dataclass(frozen=True, slots=True)
class RunCheck:
    run: RealRun
    queries: int  # Q: the queries are 0..Q-1
    reps: int  # R: the largest repetition count of any (arm, query)
    checks: tuple[QueryCheck, ...]  # arm order of config.C4_REAL_IMPLS, then query
    arms: tuple[ArmVerdict, ...]
    problems: tuple[str, ...]  # of the run as a whole

    @property
    def passed(self) -> bool:
        return not self.problems and all(arm.passed for arm in self.arms)


def _fmt_list(values: Sequence[int], limit: int = 10) -> str:
    shown = ", ".join(str(v) for v in values[:limit])
    return f"[{shown}{', ...' if len(values) > limit else ''}] ({len(values)})"


def _query_check(
    impl: str,
    q: int,
    answered: Sequence[tuple[int, int, float]],
    hashes: dict[int, str],
    truth: Truth,
    k: int,
) -> QueryCheck:
    ranked = sorted(answered)
    ranks = [rank for rank, _, _ in ranked]
    rows = tuple(row for _, row, _ in ranked)
    scores = [score for _, _, score in ranked]
    ranks_ok = ranks == list(range(len(ranks)))
    distinct = len(set(rows)) == len(rows)
    returned = set(rows)
    tol_hits = len(truth.accepted[q] & returned)
    strict_hits = len(truth.strict[q] & returned)
    saved = truth.scores[q]
    diffs = [
        abs(score - saved[row])
        for row, score in zip(rows, scores, strict=True)
        if row in saved
    ]
    rep_list = sorted(hashes)
    stable = bool(rep_list) and len(set(hashes.values())) == 1
    hash_match = bool(rows) and 0 in hashes and hashes[0] == answer_hash(rows)
    return QueryCheck(
        impl=impl,
        query=q,
        rows=rows,
        ranks_ok=ranks_ok,
        distinct=distinct,
        tol_hits=tol_hits,
        strict_hits=strict_hits,
        exact=len(rows) == k and ranks_ok and distinct and tol_hits == k,
        reps=len(rep_list),
        hashes=len(set(hashes.values())),
        stable=stable,
        hash_match=hash_match,
        score_diff=max(diffs) if diffs else float("nan"),
        ordered=all(a >= b for a, b in pairwise(scores)),
    )


def check_run(run: RealRun, truth: Truth, corpus_rows: int) -> RunCheck:
    """Every arm and query of one run against the saved ranking."""
    times, answers = run.times, run.answers
    problems: list[str] = []
    if run.n != corpus_rows:
        problems.append(
            f"n is {run.n:,}; the saved ranking is of a corpus of {corpus_rows:,} "
            "rows, so these answers cannot be checked against it"
        )

    hashes: dict[tuple[str, int], dict[int, str]] = {}
    for impl, q, rep, value in zip(
        times["impl"].astype(str),
        times["query"].to_numpy(dtype=np.int64).tolist(),
        times["rep"].to_numpy(dtype=np.int64).tolist(),
        times["answer_hash"].astype(str),
        strict=True,
    ):
        hashes.setdefault((impl, q), {})[rep] = value
    answered: dict[tuple[str, int], list[tuple[int, int, float]]] = {}
    for impl, q, rank, row, score in zip(
        answers["impl"].astype(str),
        answers["query"].to_numpy(dtype=np.int64).tolist(),
        answers["rank"].to_numpy(dtype=np.int64).tolist(),
        answers["row"].to_numpy(dtype=np.int64).tolist(),
        answers["score"].to_numpy(dtype=np.float64).tolist(),
        strict=True,
    ):
        answered.setdefault((impl, q), []).append((rank, row, score))

    seen = {q for _, q in hashes} | {q for _, q in answered}
    count = max(seen) + 1
    absent = sorted(set(range(count)) - seen)
    if absent:
        problems.append(
            f"the queries are not 0..{count - 1}: missing {_fmt_list(absent)}"
        )
    held_out = len(truth.accepted)
    if count > held_out:
        problems.append(
            f"queries up to {count - 1} recorded; only {held_out:,} are held out, "
            f"so queries {held_out} and above are not checked"
        )
        count = held_out
    reps = max((len(by_rep) for by_rep in hashes.values()), default=0)

    checks: list[QueryCheck] = []
    arms: list[ArmVerdict] = []
    for impl in run.impls:
        arm_problems: list[str] = []
        untimed = [q for q in range(count) if (impl, q) not in hashes]
        unanswered = [q for q in range(count) if (impl, q) not in answered]
        uneven = [
            q
            for q in range(count)
            if (impl, q) in hashes and sorted(hashes[(impl, q)]) != list(range(reps))
        ]
        if untimed:
            arm_problems.append(f"no timed rows for queries {_fmt_list(untimed)}")
        if unanswered:
            arm_problems.append(f"no answers for queries {_fmt_list(unanswered)}")
        if uneven:
            arm_problems.append(
                f"repetitions other than 0..{reps - 1} for queries {_fmt_list(uneven)}"
            )
        flagged = times[(times["impl"].astype(str) == impl) & (times["violations"] > 0)]
        if not flagged.empty:
            arm_problems.append(
                f"the binary recorded {int(flagged['violations'].sum())} violations on "
                f"{len(flagged)} timed rows, queries "
                f"{_fmt_list(sorted(set(flagged['query'].astype(int).tolist())))}"
            )
        mine = [
            _query_check(
                impl,
                q,
                answered.get((impl, q), []),
                hashes.get((impl, q), {}),
                truth,
                run.k,
            )
            for q in range(count)
        ]
        checks.extend(mine)
        arms.append(
            ArmVerdict(
                impl=impl,
                queries=count,
                exact=sum(c.exact for c in mine),
                unstable=sum(not c.stable for c in mine),
                hash_mismatches=sum(not c.hash_match for c in mine),
                problems=tuple(arm_problems),
            )
        )
    return RunCheck(run, count, reps, tuple(checks), tuple(arms), tuple(problems))


# --- Reporting ------------------------------------------------------------------------
def _why(check: QueryCheck, truth: Truth, k: int) -> str:
    reasons: list[str] = []
    if len(check.rows) != k:
        reasons.append(f"{len(check.rows)} rows in the answers file")
    if not check.ranks_ok:
        reasons.append(f"ranks are not 0..{len(check.rows) - 1}")
    if not check.distinct:
        reasons.append("a row returned twice")
    if check.rows and check.tol_hits < k:
        outside = [row for row in check.rows if row not in truth.accepted[check.query]]
        reasons.append(
            f"{check.tol_hits}/{k} within the tie rule ({check.strict_hits} of the "
            f"oracle's own top {k}); outside it: rows {outside}"
        )
    if not check.stable:
        reasons.append(
            f"{check.hashes} different answers over {check.reps} repetitions"
            if check.reps
            else "no timed repetition"
        )
    if not check.hash_match:
        reasons.append(
            "repetition 0's answer_hash is not the hash of the answers written"
            if check.rows and check.reps
            else "nothing to compare the hash with"
        )
    return "; ".join(reasons)


def verdict_lines(result: RunCheck, truth: Truth) -> list[str]:
    run = result.run
    lines = [
        f"{run_label(run)}: {run.gpu_name} on {run.hostname}, job {run.job_id}, "
        f"commit {run.git_commit}, corpus {run.corpus}, n = {run.n:,}, K = {run.k}",
        f"  {result.queries:,} queries x {result.reps} repetitions"
        + (
            f" (the first {result.queries:,} of {config.N_QUERIES:,})"
            if result.queries < config.N_QUERIES
            else ""
        )
        + f"; arms {', '.join(run.impls)}",
    ]
    absent = [impl for impl in config.C4_REAL_IMPLS if impl not in run.impls]
    if absent:
        lines.append(f"  not in this run (not measured): {', '.join(absent)}")
    if run.git_commit.endswith(DIRTY_SUFFIX):
        lines.append(
            f"  WARNING: written by a binary built from an uncommitted tree "
            f"({run.git_commit}); a record, not to be quoted"
        )
    lines.extend(f"  FAIL: {problem}" for problem in result.problems)
    for arm in result.arms:
        lines.append(
            f"{run_label(run)} {arm.impl}: {arm.exact}/{arm.queries} queries "
            f"exact under the tie rule; {arm.unstable} unstable; "
            f"{arm.hash_mismatches} hash mismatches -> "
            f"{'PASS' if arm.passed else 'FAIL'}"
        )
        lines.extend(f"    FAIL: {problem}" for problem in arm.problems)
        failing = [
            c
            for c in result.checks
            if c.impl == arm.impl and not (c.exact and c.stable and c.hash_match)
        ]
        for check in failing[:EXAMPLES]:
            lines.append(f"    query {check.query}: {_why(check, truth, run.k)}")
        if len(failing) > EXAMPLES:
            lines.append(f"    ... and {len(failing) - EXAMPLES} more queries")
    return lines


def info_lines(result: RunCheck) -> list[str]:
    """Times and score checks, for information; no verdict rests on them."""
    run = result.run
    lines = [f"{run_label(run)}, for information (no verdict):"]
    impls = run.times["impl"].astype(str)
    for impl in run.impls:
        mine = run.times[impls == impl]
        if mine.empty:
            lines.append(f"    {impl:<18} no timed rows")
            continue
        total = mine["total_ms"].to_numpy(dtype=np.float64)
        per_query = (
            mine.groupby("query")["total_ms"].median().to_numpy(dtype=np.float64)
        )
        line = (
            f"    {impl:<18} total_ms median {float(np.median(total)):.4f} over "
            f"{total.size:,} rows; median of per-query medians "
            f"{float(np.median(per_query)):.4f} ({per_query.size:,} queries)"
        )
        if impl in config.C4_CAPACITY_IMPLS:
            windows = mine["window_w"].to_numpy(dtype=np.int64)
            falls = int(mine["fallback"].to_numpy(dtype=np.int64).sum())
            line += (
                f"; capacity {run.capacity[impl]}, window_w median "
                f"{float(np.median(windows)):g}, max {int(windows.max())}; "
                f"fallback in {falls:,} rows"
            )
        lines.append(line)
        checks = [c for c in result.checks if c.impl == impl]
        diffs = [c.score_diff for c in checks if not np.isnan(c.score_diff)]
        unordered = sum(not c.ordered for c in checks)
        lines.append(
            f"    {'':<18} score vs FP64 oracle: max |diff| "
            + (f"{max(diffs):.3e}" if diffs else "n/a")
            + f"; {unordered} queries with scores not in rank order"
        )
    return lines


def agreement_lines(results: Sequence[RunCheck], truth: Truth) -> list[str]:
    """Whether two runs returned the same rows in the same rank order, query for
    query and arm for arm (the answers files). For information: a query with a
    tie at rank K may be answered differently by two runs that are both exact."""
    lines: list[str] = []
    for first, second in combinations(results, 2):
        a, b = run_label(first.run), run_label(second.run)
        lines.append(f"same answers, {a} vs {b} (no verdict):")
        for impl in config.C4_REAL_IMPLS:
            held = (impl in first.run.impls, impl in second.run.impls)
            if held == (False, False):
                continue
            if held != (True, True):
                lines.append(f"    {impl:<18} only in {a if held[0] else b}")
                continue
            ours = {c.query: c.rows for c in first.checks if c.impl == impl and c.rows}
            theirs = {
                c.query: c.rows for c in second.checks if c.impl == impl and c.rows
            }
            common = sorted(set(ours) & set(theirs))
            differ = [q for q in common if ours[q] != theirs[q]]
            line = (
                f"    {impl:<18} {'AGREE' if not differ else 'DIFFER'}: "
                f"{len(common) - len(differ):,}/{len(common):,} queries identical"
            )
            if differ:
                ties = sum(len(truth.accepted[q]) > first.run.k for q in differ)
                line += f"; differ on {_fmt_list(differ)}, {ties} of them with a tie"
            unmatched = len(set(ours) ^ set(theirs))
            if unmatched:
                line += f"; {unmatched} queries answered in one run only"
            lines.append(line)
    return lines


# --- Output ---------------------------------------------------------------------------
def check_frame(result: RunCheck) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "stamp": [result.run.stamp] * len(result.checks),
            "impl": [c.impl for c in result.checks],
            "query": [c.query for c in result.checks],
            "tol_hits": [c.tol_hits for c in result.checks],
            "strict_hits": [c.strict_hits for c in result.checks],
            "exact": [int(c.exact) for c in result.checks],
            "stable": [int(c.stable) for c in result.checks],
            "hash_match": [int(c.hash_match) for c in result.checks],
        },
        columns=list(CHECK_COLUMNS),
    )


def write_check(result: RunCheck, out_dir: Path) -> str:
    """Write the run's check file; an existing file is kept only if identical."""
    path = check_path(out_dir, result.run.kind, result.run.stamp)
    text = check_frame(result).to_csv(index=False, lineterminator="\n")
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise FileExistsError(
                f"{path} exists and differs from this check. Results are never "
                "overwritten: move the old file aside if this check replaces it."
            )
        return f"  {path}: reproduced, kept"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return f"  wrote {path}"


# --- CLI ------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m analysis.check_answers",
        description=(
            "Check job C4's real-query answers against the saved FP64 ranking "
            "under H8's tie rule, their stability over repetitions and their "
            "hashes. Last line: ANSWERS=PASS or ANSWERS=FAIL."
        ),
    )
    parser.add_argument(
        "--stamp",
        action="append",
        default=None,
        help="the run to check (repeatable); default: every run in --results-dir",
    )
    parser.add_argument(
        "--kind",
        action="append",
        choices=config.C4_KINDS,
        default=None,
        help="c4 (whole node) or c4b (one GPU), repeatable; default: both",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=config.RESULTS_DIR,
        help=f"where the run's files are (default {config.RESULTS_DIR})",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=config.OFFLINE_RESULTS_DIR,
        help=f"where the check files go (default {config.OFFLINE_RESULTS_DIR})",
    )
    return parser


def _run_files(
    results_dir: Path, stamps: Sequence[str] | None, kinds: Sequence[str]
) -> list[RealRunFile]:
    if stamps:
        files: list[RealRunFile] = []
        for stamp in stamps:
            mine = [
                RealRunFile(kind, real_run_path(results_dir, stamp, kind))
                for kind in kinds
                if real_run_path(results_dir, stamp, kind).is_file()
            ]
            if not mine:
                tails = [f"{stamp}_{real_kind(kind)}_h100.csv" for kind in kinds]
                raise FileNotFoundError(f"{results_dir} holds none of {tails}")
            files.extend(mine)
        return files
    found = real_run_paths(results_dir, kinds)
    for empty in found.empty:
        print(f"skipped {empty.path.name} and its answers: a header and no row")
    return list(found.runs)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    results_dir: Path = args.results_dir
    out_dir: Path = args.out_dir
    stamps: list[str] | None = args.stamp
    kinds: list[str] = args.kind or list(config.C4_KINDS)
    if not out_dir.is_dir():
        print(f"error: --out-dir {out_dir} is not a directory", file=sys.stderr)
        return 2
    try:
        files = _run_files(results_dir, stamps, kinds)
        if not files:
            wanted = " or ".join(f"*_{real_kind(kind)}_h100.csv" for kind in kinds)
            print(
                f"no {wanted} with rows in {results_dir}: nothing to check "
                "(not measured)",
                file=sys.stderr,
            )
            return 2
        runs = [read_real_run(found.path, found.kind) for found in files]
        manifest = load_manifest()
        loaded = load_queries(manifest)
        truth = load_truth(config.C4_NOMINAL_ROWS, loaded.dataset_rows, config.TOP_K)
        corpus_rows = corpus_row_count(config.C4_NOMINAL_ROWS, loaded.dataset_rows)
    except KeyError as error:
        print(f"error: {error.args[0]}", file=sys.stderr)
        print("ANSWERS=FAIL")
        return 1
    except (ValueError, OSError, DataError, OracleError) as error:
        print(f"error: {error}", file=sys.stderr)
        print("ANSWERS=FAIL")
        return 1

    print(
        f"oracle {truth.oracle_file}: {len(truth.accepted):,} queries, corpus "
        f"{corpus_rows:,} rows, tie tolerance {config.ANN_TIE_TOLERANCE:.3e} "
        f"({truth.queries_with_ties} queries with ties at rank {config.TOP_K})"
    )
    results = [check_run(run, truth, corpus_rows) for run in runs]
    for result in results:
        print("\n".join(verdict_lines(result, truth)))
    for result in results:
        print("\n".join(info_lines(result)))
    if len(results) > 1:
        print("\n".join(agreement_lines(results, truth)))

    refused = False
    for result in results:
        try:
            print(write_check(result, out_dir))
        except FileExistsError as error:
            print(f"error: {error}", file=sys.stderr)
            refused = True
    passed = all(result.passed for result in results)
    print(f"ANSWERS={'PASS' if passed else 'FAIL'}")
    return 0 if passed and not refused else 1


if __name__ == "__main__":
    sys.exit(main())
