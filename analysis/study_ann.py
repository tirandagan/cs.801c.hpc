"""H8: what does an approximate index return on the queries of the offline study?

An HNSW index and an IVF-Flat index are built with FAISS (analysis/ann_faiss.py)
over the corpus of one nominal size, searched one query at a time, and scored
against the saved exact ranking. The registered statement is hypothesis H8 of
ai_docs/prep/midterm_predictions.md; spec v3, section 25, says what the
measurement is for and what it cannot support.

The index measured is FAISS's implementation. Its HNSW parameter values are the
ones pgvector documents as its defaults; that does not make it pgvector's index.

Parts, one process each, so that one index is in memory at a time:
  hnsw_a   HNSW, the corpus added in stored order
  hnsw_b   HNSW, the corpus added in a permutation drawn with the registered seed
  ivf      IVF-Flat, reported with no threshold

Order inside a part: build, then the gate, then the sweep. The gate searches
the index's own stored vectors exhaustively. Unless it passes, no index number
is computed and nothing is written.

Outputs under results/offline/ (never overwritten):
  ann_rows<N>_<part>.csv    one row per (search effort, query); the gate's
                            exhaustive search is the rows of family "flat"
  ann_rows<N>_<part>.json   library, parameters, seeds, input hashes, the gate
  ann_rows<N>_summary.csv   --summarise: one row per (part, search effort)
  VERDICT_H8.md             --summarise at the registered corpus size only

No time is a result. Build and search seconds are in the sidecar as context.

Usage, from the repository root:
    uv run --project analysis python -m analysis.study_ann --rows 100000 --part hnsw_a
    uv run --project analysis python -m analysis.study_ann --rows 1000000 --summarise
"""

import argparse
import math
import platform
import resource
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
import pandas as pd

from . import ann_faiss, config
from . import offline_tables as tables
from .analyze import wilson_interval
from .data_real import (
    Corpus,
    JsonValue,
    Manifest,
    load_corpus,
    load_manifest,
    load_queries,
    write_json_atomic,
)
from .oracle import exact_scores, load_top_k, top_k_path

LIBRARY_NAME: Final = "faiss-cpu"
METRIC: Final = "inner_product"
FLAT: Final = "flat"  # family of the gate's exhaustive rows
EXHAUSTIVE: Final = "exhaustive"
SIDECAR_SCHEMA_VERSION: Final = 1
# The lossless tolerance of the predictions file, section 7, per candidate:
# LOSSLESS_ABS + DIMS * LOSSLESS_UNIT * sum_d |q_d c_d|.
LOSSLESS_ABS: Final = 1e-6
LOSSLESS_UNIT: Final = 2.0**-24
REGISTERED_ROWS: Final = config.OFFLINE_CORPUS_ROWS[-1]  # H8 is stated at 10^6
RECALL_TARGET: Final = 0.999  # H8, reported: the smallest effort that reaches it
VERDICT_PATH: Final = config.OFFLINE_RESULTS_DIR / "VERDICT_H8.md"

IDENTITY_COLUMNS: Final[Mapping[str, str]] = {
    "nominal_rows": "int64",
    "corpus_rows": "int64",
    "library": "string",
    "library_version": "string",
    "family": "string",
    "build": "string",
    "m": "int64",
    "ef_construction": "int64",
    "nlist": "int64",
    "metric": "string",
    "effort_name": "string",
    "effort": "int64",
    "is_default": "int64",
    "k": "int64",
}
QUERY_COLUMNS: Final[Mapping[str, str]] = {
    **IDENTITY_COLUMNS,
    "query": "int64",
    "n_returned": "int64",
    "strict_hits": "int64",
    "tol_hits": "int64",
    "ndis": "int64",
    "coarse_ndis": "int64",
    "rank10_shortfall": "float64",
}

type Row = dict[str, str | int | float]


class GateError(Exception):
    """The instrument check failed; no index number may be read."""


@dataclass(frozen=True, slots=True)
class Part:
    name: str
    family: str  # "hnsw" or "ivf"
    build: str  # "A": stored order; "B": the registered permutation
    effort_name: str
    efforts: tuple[int, ...]
    default_effort: int


PARTS: Final[Mapping[str, Part]] = {
    "hnsw_a": Part(
        "hnsw_a",
        "hnsw",
        "A",
        "efSearch",
        config.ANN_HNSW_EF_SEARCH,
        config.ANN_HNSW_DEFAULT_EF_SEARCH,
    ),
    "hnsw_b": Part(
        "hnsw_b",
        "hnsw",
        "B",
        "efSearch",
        config.ANN_HNSW_EF_SEARCH,
        config.ANN_HNSW_DEFAULT_EF_SEARCH,
    ),
    "ivf": Part(
        "ivf",
        "ivf",
        "A",
        "nprobe",
        config.ANN_IVF_NPROBE,
        config.ANN_IVF_DEFAULT_NPROBE,
    ),
}


def part_path(nominal_rows: int, tail: str) -> Path:
    return config.OFFLINE_RESULTS_DIR / f"ann_rows{nominal_rows:07d}_{tail}"


def _refuse_overwrite(path: Path) -> None:
    if path.exists():
        raise FileExistsError(
            f"{path} exists; results are not overwritten. Move it aside to rerun."
        )


# --- Corpus rows by number -------------------------------------------------------
class CorpusRows:
    """Rows of the corpus by corpus row number, across the shard memory maps."""

    def __init__(self, corpus: Corpus) -> None:
        sizes = np.array([shard.shape[0] for shard in corpus.shards], dtype=np.int64)
        starts = np.zeros(sizes.size + 1, dtype=np.int64)
        starts[1:] = np.cumsum(sizes)
        self._shards = corpus.shards
        self._starts = starts
        self.n_rows = int(starts[-1])

    def take(self, rows: npt.NDArray[np.int64]) -> npt.NDArray[np.float32]:
        """The vectors of the given corpus rows, in the order asked for."""
        if rows.size and (int(rows.min()) < 0 or int(rows.max()) >= self.n_rows):
            raise IndexError(f"corpus row outside 0..{self.n_rows - 1}")
        out = np.empty((rows.size, config.DIMS), dtype=np.float32)
        shard_of = np.searchsorted(self._starts, rows, side="right") - 1
        for number, shard in enumerate(self._shards):
            wanted = np.flatnonzero(shard_of == number)
            if wanted.size == 0:
                continue
            local = rows[wanted] - self._starts[number]
            order = np.argsort(local, kind="stable")  # read the file front to back
            out[wanted[order]] = shard[local[order]]
        return out


# --- The exact ranking and the tie rule ------------------------------------------
@dataclass(frozen=True, slots=True)
class Truth:
    """The saved exact ranking, as H8's scoring rule reads it."""

    strict: tuple[frozenset[int], ...]  # the oracle's top K rows, per query
    accepted: tuple[frozenset[int], ...]  # rows scoring at least s10 - tau
    tenth: npt.NDArray[np.float64]  # s10: the oracle's K-th score, per query
    scores: tuple[dict[int, float], ...]  # FP64 score of every saved row
    oracle_file: str
    queries_with_ties: int  # queries whose accepted set holds more than K rows


def load_truth(nominal_rows: int, query_rows: npt.NDArray[np.int64], k: int) -> Truth:
    path = top_k_path(nominal_rows, config.ORACLE_TOP_K)
    saved = load_top_k(path)
    if not np.array_equal(saved.query_rows, query_rows):
        raise ValueError(f"{path} was computed for other queries than the ones loaded")
    if saved.scores.shape[1] <= k:
        raise ValueError(f"{path} is no deeper than K = {k}")
    tenth = saved.scores[:, k - 1].copy()
    tau = config.ANN_TIE_TOLERANCE
    # A row outside the saved ranking scores at most the last saved score. The
    # rule needs every such row to be below s10 - tau, so that it is never a hit.
    margin = float((tenth - saved.scores[:, -1]).min())
    if margin <= tau:
        raise ValueError(
            f"{path}: the saved depth does not cover the tie rule "
            f"(smallest s{k} - s{saved.scores.shape[1]} is {margin:.3e}, tau {tau:.3e})"
        )
    strict: list[frozenset[int]] = []
    accepted: list[frozenset[int]] = []
    scores: list[dict[int, float]] = []
    for q in range(saved.indices.shape[0]):
        rows = saved.indices[q].tolist()
        values = saved.scores[q].tolist()
        strict.append(frozenset(rows[:k]))
        accepted.append(
            frozenset(
                row
                for row, value in zip(rows, values, strict=True)
                if value >= tenth[q] - tau
            )
        )
        scores.append(dict(zip(rows, values, strict=True)))
    return Truth(
        strict=tuple(strict),
        accepted=tuple(accepted),
        tenth=tenth,
        scores=tuple(scores),
        oracle_file=path.name,
        queries_with_ties=sum(len(rows) > k for rows in accepted),
    )


# --- One search, scored ----------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Scored:
    rows: npt.NDArray[np.int64]  # corpus rows returned; -1 where none was found
    n_returned: int
    strict_hits: int
    tol_hits: int
    ndis: int
    coarse_ndis: int
    shortfall: float  # s10 minus the lowest FP64 score returned; 0.0 with no miss


def corpus_rows_of(
    ids: npt.NDArray[np.int64], row_of_id: npt.NDArray[np.int64] | None
) -> npt.NDArray[np.int64]:
    """The library's ids as corpus rows; -1 (not found) stays -1."""
    if row_of_id is None:
        return ids.copy()
    rows = np.full(ids.shape, -1, dtype=np.int64)
    found = ids >= 0
    rows[found] = row_of_id[ids[found]]
    return rows


def fp64_scores(
    query: npt.NDArray[np.float32],
    rows: Sequence[int],
    known: Mapping[int, float],
    vectors: CorpusRows,
) -> list[float]:
    """Exact scores of the rows: saved where the oracle has them, else computed."""
    unknown = [row for row in rows if row not in known]
    computed: dict[int, float] = {}
    if unknown:
        block = vectors.take(np.array(unknown, dtype=np.int64))
        exact = exact_scores(query.reshape(1, -1), block)[0]
        computed = dict(zip(unknown, exact.tolist(), strict=True))
    return [known[row] if row in known else computed[row] for row in rows]


def score_hit(
    hit: ann_faiss.Hit,
    q: int,
    query: npt.NDArray[np.float32],
    row_of_id: npt.NDArray[np.int64] | None,
    truth: Truth,
    vectors: CorpusRows,
    k: int,
) -> Scored:
    rows = corpus_rows_of(hit.ids, row_of_id)
    returned = [int(row) for row in rows if row >= 0]
    if len(set(returned)) != len(returned):
        raise ValueError(f"query {q}: the index returned a row twice")
    tol_hits = len(truth.accepted[q].intersection(returned))
    shortfall = 0.0
    if tol_hits < k and returned:
        lowest = min(fp64_scores(query, returned, truth.scores[q], vectors))
        shortfall = float(truth.tenth[q]) - lowest
    return Scored(
        rows=rows,
        n_returned=len(returned),
        strict_hits=len(truth.strict[q].intersection(returned)),
        tol_hits=tol_hits,
        ndis=hit.ndis,
        coarse_ndis=hit.coarse_ndis,
        shortfall=shortfall,
    )


# --- Building --------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Built:
    search: Callable[[npt.NDArray[np.float32], int], ann_faiss.Hit]
    exhaustive: Callable[[npt.NDArray[np.float32]], ann_faiss.Hit]
    row_of_id: npt.NDArray[np.int64] | None  # None: the ids are corpus rows
    counter_reads_all: bool  # the exhaustive search goes through the counter
    m: int
    ef_construction: int
    nlist: int
    details: dict[str, JsonValue]
    build_seconds: float


def _batches(
    corpus: Corpus, vectors: CorpusRows, order: npt.NDArray[np.int64] | None
) -> Iterator[npt.NDArray[np.float32]]:
    """The corpus in batches of one shard's size, in stored or in given order."""
    if order is None:
        yield from corpus.shards
        return
    for start in range(0, order.size, config.SHARD_ROWS):
        yield vectors.take(order[start : start + config.SHARD_ROWS])


def _add_all(
    corpus: Corpus, vectors: CorpusRows, order: npt.NDArray[np.int64] | None
) -> tuple[ann_faiss.HnswIndex, list[int]]:
    index = ann_faiss.HnswIndex(
        config.DIMS, config.ANN_HNSW_M, config.ANN_HNSW_EF_CONSTRUCTION
    )
    sizes: list[int] = []
    for batch in _batches(corpus, vectors, order):
        index.add(batch)
        sizes.append(int(batch.shape[0]))
    return index, sizes


def build_hnsw(
    part: Part, corpus: Corpus, vectors: CorpusRows, check_threads: bool
) -> Built:
    k = config.TOP_K
    limit = ann_faiss.library().max_threads
    order: npt.NDArray[np.int64] | None = None
    if part.build == "B":
        rng = np.random.default_rng(config.ANN_SEED)
        order = rng.permutation(corpus.n_rows).astype(np.int64)

    serial_hash: str | None = None
    if check_threads:
        ann_faiss.set_threads(1)
        serial, _ = _add_all(corpus, vectors, order)
        serial_hash = serial.graph_sha256()
        del serial
    ann_faiss.set_threads(limit)
    started = time.perf_counter()
    index, sizes = _add_all(corpus, vectors, order)
    seconds = time.perf_counter() - started
    if index.rows != corpus.n_rows:
        raise ValueError(f"the index holds {index.rows} of {corpus.n_rows} rows")
    graph_hash = index.graph_sha256()
    if serial_hash is not None and serial_hash != graph_hash:
        raise GateError(
            "the HNSW build depends on the thread count: graph hash "
            f"{serial_hash[:16]} at 1 thread, {graph_hash[:16]} at {limit}"
        )

    insertion = (
        "stored order"
        if order is None
        else f"numpy default_rng({config.ANN_SEED}).permutation(corpus_rows)"
    )
    add_batches: list[JsonValue] = [*sizes]
    details: dict[str, JsonValue] = {
        "family": part.family,
        "class": "IndexHNSWFlat",
        "metric": METRIC,
        "m": config.ANN_HNSW_M,
        "ef_construction": config.ANN_HNSW_EF_CONSTRUCTION,
        "build": part.build,
        "insertion_order": insertion,
        "add_batches": add_batches,
        "graph_sha256": graph_hash,
        "threads_at_build": limit,
        "graph_sha256_at_one_thread": serial_hash,
    }
    return Built(
        search=lambda query, effort: index.search(query, k, effort),
        exhaustive=lambda query: index.exhaustive(query, k),
        row_of_id=order,
        counter_reads_all=False,
        m=config.ANN_HNSW_M,
        ef_construction=config.ANN_HNSW_EF_CONSTRUCTION,
        nlist=0,
        details=details,
        build_seconds=seconds,
    )


def build_ivf(part: Part, corpus: Corpus, vectors: CorpusRows) -> Built:
    k = config.TOP_K
    ann_faiss.set_threads(ann_faiss.library().max_threads)
    index = ann_faiss.IvfIndex(config.DIMS, config.ANN_IVF_NLIST)
    rng = np.random.default_rng(config.ANN_SEED)
    sample_rows = min(config.ANN_IVF_TRAIN_ROWS, corpus.n_rows)
    picked = np.sort(rng.choice(corpus.n_rows, sample_rows, replace=False)).astype(
        np.int64
    )
    started = time.perf_counter()
    index.train(vectors.take(picked))
    sizes: list[int] = []
    for shard in corpus.shards:
        index.add(shard)
        sizes.append(int(shard.shape[0]))
    seconds = time.perf_counter() - started
    if index.rows != corpus.n_rows:
        raise ValueError(f"the index holds {index.rows} of {corpus.n_rows} rows")

    training = index.training()
    nlist = index.nlist
    add_batches: list[JsonValue] = [*sizes]
    details: dict[str, JsonValue] = {
        "family": part.family,
        "class": "IndexIVFFlat",
        "metric": METRIC,
        "nlist": nlist,
        "build": part.build,
        "insertion_order": "stored order",
        "add_batches": add_batches,
        "training_sample": (
            f"numpy default_rng({config.ANN_SEED}).choice(corpus_rows, "
            f"{sample_rows}, replace=False), sorted"
        ),
        "training_rows": sample_rows,
        "kmeans": {
            "iterations": training.iterations,
            "seed": training.seed,
            "min_points_per_centroid": training.min_points_per_centroid,
            "max_points_per_centroid": training.max_points_per_centroid,
            "spherical": training.spherical,
        },
    }
    return Built(
        search=lambda query, effort: index.search(query, k, effort),
        exhaustive=lambda query: index.search(query, k, nlist),
        row_of_id=None,
        counter_reads_all=True,
        m=0,
        ef_construction=0,
        nlist=nlist,
        details=details,
        build_seconds=seconds,
    )


# --- The gate --------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Gate:
    scored: tuple[Scored, ...]  # the exhaustive search of every query
    max_abs_score_diff: float
    max_diff_over_tolerance: float
    strict_mismatch_queries: int  # queries whose ten rows differ by identity


def run_gate(
    built: Built,
    queries: npt.NDArray[np.float32],
    truth: Truth,
    vectors: CorpusRows,
    k: int,
) -> Gate:
    """Search the index's own vectors exhaustively and hold it to the oracle.

    Raises GateError unless every query has K hits, every FP32 score agrees
    with the oracle's within the lossless tolerance, and, where the search goes
    through the library's counter, the counter equals the corpus size.
    """
    failures: list[str] = []
    scored: list[Scored] = []
    worst_diff = 0.0
    worst_ratio = 0.0
    for q in range(queries.shape[0]):
        query = queries[q]
        hit = built.exhaustive(query)
        result = score_hit(hit, q, query, built.row_of_id, truth, vectors, k)
        scored.append(result)
        if result.tol_hits != k:
            failures.append(f"query {q}: {result.tol_hits} of {k} hits")
            continue
        if built.counter_reads_all and hit.ndis != vectors.n_rows:
            failures.append(
                f"query {q}: counter {hit.ndis}, corpus {vectors.n_rows} rows"
            )
        wide = query.astype(np.float64)
        candidates = vectors.take(result.rows).astype(np.float64)
        tolerance = LOSSLESS_ABS + config.DIMS * LOSSLESS_UNIT * np.abs(
            candidates * wide
        ).sum(axis=1)
        exact = np.array([truth.scores[q][int(row)] for row in result.rows])
        diff = np.abs(hit.scores.astype(np.float64) - exact)
        worst_diff = max(worst_diff, float(diff.max()))
        worst_ratio = max(worst_ratio, float((diff / tolerance).max()))
    if worst_ratio > 1.0:
        failures.append(
            f"an FP32 score is {worst_ratio:.2f} times its tolerance from the oracle"
        )
    if failures:
        shown = "; ".join(failures[:5])
        raise GateError(f"{len(failures)} gate failures, first: {shown}")
    return Gate(
        scored=tuple(scored),
        max_abs_score_diff=worst_diff,
        max_diff_over_tolerance=worst_ratio,
        strict_mismatch_queries=sum(item.strict_hits != k for item in scored),
    )


# --- One part --------------------------------------------------------------------
def _identity(
    part: Part,
    built: Built,
    corpus: Corpus,
    version: str,
    family: str,
    effort_name: str,
    effort: int,
) -> Row:
    is_default = int(family != FLAT and effort == part.default_effort)
    return {
        "nominal_rows": corpus.nominal_rows,
        "corpus_rows": corpus.n_rows,
        "library": LIBRARY_NAME,
        "library_version": version,
        "family": family,
        "build": part.build,
        "m": built.m,
        "ef_construction": built.ef_construction,
        "nlist": built.nlist,
        "metric": METRIC,
        "effort_name": effort_name,
        "effort": effort,
        "is_default": is_default,
        "k": config.TOP_K,
    }


def _measured(q: int, item: Scored) -> Row:
    return {
        "query": q,
        "n_returned": item.n_returned,
        "strict_hits": item.strict_hits,
        "tol_hits": item.tol_hits,
        "ndis": item.ndis,
        "coarse_ndis": item.coarse_ndis,
        "rank10_shortfall": item.shortfall,
    }


def _peak_rss_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024  # Linux reports KiB


def _sidecar(
    part: Part,
    manifest: Manifest,
    corpus: Corpus,
    truth: Truth,
    built: Built,
    gate: Gate,
    info: ann_faiss.Library,
    per_query: Path,
    search_seconds: float,
) -> dict[str, JsonValue]:
    shards: list[JsonValue] = [
        {
            "file": record.file,
            "rows_used": int(shard.shape[0]),
            "rows_in_file": record.rows,
            "data_sha256": record.data_sha256,
        }
        for record, shard in zip(manifest.shards, corpus.shards, strict=False)
    ]
    grid: list[JsonValue] = [*part.efforts]
    return {
        "schema_version": SIDECAR_SCHEMA_VERSION,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "per_query_file": per_query.name,
        "part": part.name,
        "hypothesis": "H8, ai_docs/prep/midterm_predictions.md",
        "what_is_measured": (
            "FAISS's implementation of the index. Parameter values taken from "
            "pgvector's documentation do not make it pgvector's index."
        ),
        "nominal_rows": corpus.nominal_rows,
        "corpus_rows": corpus.n_rows,
        "n_queries": len(truth.strict),
        "k": config.TOP_K,
        "library": {
            "name": LIBRARY_NAME,
            "version": info.version,
            "compile_options": info.compile_options,
            "max_threads": info.max_threads,
        },
        "index": built.details,
        "efforts": {
            "name": part.effort_name,
            "grid": grid,
            "default": part.default_effort,
            "search": "one query per call; the counter is reset before each call",
        },
        "scoring": {
            "tie_tolerance": config.ANN_TIE_TOLERANCE,
            "rule": "a returned row is a hit if its FP64 score is at least s10 - tau",
            "oracle_file": truth.oracle_file,
            "queries_with_more_than_k_accepted_rows": truth.queries_with_ties,
        },
        "gate": {
            "passed": True,
            "exhaustive_search": (
                "every list probed"
                if built.counter_reads_all
                else "the flat storage of the index"
            ),
            "max_abs_score_diff": gate.max_abs_score_diff,
            "max_diff_over_tolerance": gate.max_diff_over_tolerance,
            "queries_differing_by_row_identity": gate.strict_mismatch_queries,
            "counter_equals_corpus_rows": True if built.counter_reads_all else None,
        },
        "dataset": {
            "repo_id": manifest.dataset_repo_id,
            "revision": manifest.dataset_revision,
        },
        "inputs": {
            "shards": shards,
            "query_vectors_sha256": manifest.query_vectors_sha256,
            "query_rows_sha256": manifest.query_rows_sha256,
        },
        "environment": {
            "python": platform.python_version(),
            "machine": platform.machine(),
            "numpy": np.__version__,
        },
        "build_seconds_context_only": round(built.build_seconds, 3),
        "search_seconds_context_only": round(search_seconds, 3),
        "peak_rss_bytes_context_only": _peak_rss_bytes(),
    }


def run_part(nominal_rows: int, part: Part, check_threads: bool) -> None:
    per_query_path = part_path(nominal_rows, f"{part.name}.csv")
    sidecar_path = part_path(nominal_rows, f"{part.name}.json")
    for path in (per_query_path, sidecar_path):
        _refuse_overwrite(path)
    if check_threads and part.family != "hnsw":
        raise ValueError("--check-threads applies to the HNSW parts only")

    k = config.TOP_K
    manifest = load_manifest()
    loaded = load_queries(manifest)
    queries = loaded.vectors
    corpus = load_corpus(nominal_rows, manifest)
    vectors = CorpusRows(corpus)
    truth = load_truth(nominal_rows, loaded.dataset_rows, k)
    info = ann_faiss.library()
    print(
        f"{part.name}: {corpus.n_rows:,} rows, {queries.shape[0]:,} queries, "
        f"faiss {info.version}, {info.max_threads} threads"
    )

    built = (
        build_hnsw(part, corpus, vectors, check_threads)
        if part.family == "hnsw"
        else build_ivf(part, corpus, vectors)
    )
    print(f"  built in {built.build_seconds:.1f} s (context only, not a benchmark)")

    started = time.perf_counter()
    gate = run_gate(built, queries, truth, vectors, k)
    print(
        f"  gate passed: {k} hits for every query; largest FP32 score difference "
        f"{gate.max_abs_score_diff:.2e}, {gate.max_diff_over_tolerance:.3f} of its "
        f"tolerance; {gate.strict_mismatch_queries} queries differ by row identity"
    )

    rows: list[Row] = []
    flat = _identity(part, built, corpus, info.version, FLAT, EXHAUSTIVE, 0)
    rows.extend({**flat, **_measured(q, item)} for q, item in enumerate(gate.scored))
    for effort in part.efforts:
        identity = _identity(
            part, built, corpus, info.version, part.family, part.effort_name, effort
        )
        for q in range(queries.shape[0]):
            query = queries[q]
            hit = built.search(query, effort)
            item = score_hit(hit, q, query, built.row_of_id, truth, vectors, k)
            rows.append({**identity, **_measured(q, item)})
    search_seconds = time.perf_counter() - started

    frame = pd.DataFrame(rows, columns=list(QUERY_COLUMNS))
    tmp = per_query_path.with_name(per_query_path.name + ".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(per_query_path)
    write_json_atomic(
        sidecar_path,
        _sidecar(
            part,
            manifest,
            corpus,
            truth,
            built,
            gate,
            info,
            per_query_path,
            search_seconds,
        ),
    )
    print(
        f"  wrote {per_query_path.name} ({len(frame):,} rows) and {sidecar_path.name}"
    )


# --- Summary and verdict ---------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Cell:
    """One (part, search effort): what the summary file holds a row for."""

    part: Part
    identity: Row
    queries: int
    recall_strict: float
    recall_tol: float
    miss_queries_strict: int
    miss_queries_tol: int
    worst_recall_tol: float
    read_median: float
    read_p99: int
    read_max: int
    shortfall_median_missed: float
    shortfall_max: float

    @property
    def family(self) -> str:
        return str(self.identity["family"])

    @property
    def effort(self) -> int:
        return int(self.identity["effort"])

    def to_row(self) -> Row:
        return {
            **self.identity,
            "queries": self.queries,
            "tau": config.ANN_TIE_TOLERANCE,
            "recall_strict": self.recall_strict,
            "recall_tol": self.recall_tol,
            "miss_queries_strict": self.miss_queries_strict,
            "miss_queries_tol": self.miss_queries_tol,
            "worst_recall_tol": self.worst_recall_tol,
            "vectors_read_median": self.read_median,
            "vectors_read_p99": self.read_p99,
            "vectors_read_max": self.read_max,
            "shortfall_median_missed": self.shortfall_median_missed,
            "shortfall_max": self.shortfall_max,
        }


def _column(
    table: tables.Table, name: str, dtype: type[np.int64]
) -> npt.NDArray[np.int64]:
    values: npt.NDArray[np.int64] = table.frame[name].to_numpy(dtype=dtype)
    return values


def _cell(part: Part, table: tables.Table, k: int) -> Cell:
    """Summarise the rows of one (family, search effort) of one part."""
    identity: Row = {}
    for name, dtype in IDENTITY_COLUMNS.items():
        distinct = table.frame[name].unique().tolist()
        if len(distinct) != 1:
            raise ValueError(f"{table.path}: {name!r} varies inside a cell: {distinct}")
        identity[name] = str(distinct[0]) if dtype == "string" else int(distinct[0])
    queries = table.distinct("query")
    if queries != len(table.frame):
        raise ValueError(f"{table.path}: a query appears twice in a cell")
    strict = _column(table, "strict_hits", np.int64)
    tol = _column(table, "tol_hits", np.int64)
    # Vectors read: stored vectors scored, plus centroids compared (IVF).
    read = np.sort(
        _column(table, "ndis", np.int64) + _column(table, "coarse_ndis", np.int64)
    )
    shortfall = np.array(table.numbers("rank10_shortfall"), dtype=np.float64)
    missed = shortfall[tol < k]
    return Cell(
        part=part,
        identity=identity,
        queries=queries,
        recall_strict=float(strict.mean()) / k,
        recall_tol=float(tol.mean()) / k,
        miss_queries_strict=int((strict < k).sum()),
        miss_queries_tol=int((tol < k).sum()),
        worst_recall_tol=float(tol.min()) / k,
        read_median=float(np.median(read)),
        # The smallest count that covered 99% of the queries.
        read_p99=int(read[math.ceil(0.99 * read.size) - 1]),
        read_max=int(read[-1]),
        shortfall_median_missed=float(np.median(missed)) if missed.size else 0.0,
        shortfall_max=float(shortfall.max()),
    )


def load_cells(nominal_rows: int) -> list[Cell]:
    """Every (part, search effort) of the part files that exist; hnsw_a must."""
    k = config.TOP_K
    cells: list[Cell] = []
    for part in PARTS.values():
        path = part_path(nominal_rows, f"{part.name}.csv")
        if not path.exists():
            if part.name == "hnsw_a":
                found = sorted(p.name for p in path.parent.glob("ann_rows*"))
                raise FileNotFoundError(f"expected {path}, found {found}")
            continue
        table = tables.read_table(path, QUERY_COLUMNS)
        cells.append(_cell(part, table.where(family=FLAT), k))
        cells.extend(
            _cell(part, table.where(family=part.family, effort=effort), k)
            for effort in part.efforts
        )
    return cells


def verdict_a(cell: Cell) -> str:
    """H8 (a) for one build, from its default-effort cell."""
    if cell.recall_tol < config.ANN_INSTRUMENT_RECALL_FLOOR:
        return "invalid"
    threshold = config.ANN_MISS_SHARE_THRESHOLD
    if cell.miss_queries_tol / cell.queries >= threshold:
        return "holds"
    _, upper = wilson_interval(cell.miss_queries_tol, cell.queries)
    return "refuted" if upper < threshold else "unresolved"


def verdict_b(cells: Sequence[Cell]) -> str:
    """H8 (b) for one build, from every effort of the grid."""
    return "holds" if all(cell.miss_queries_tol >= 1 for cell in cells) else "refuted"


def combined(verdicts: Sequence[str]) -> str:
    """Both builds must agree; one build alone is reported as one build."""
    if "invalid" in verdicts:
        return "invalid"
    if len(verdicts) == 1:
        return f"{verdicts[0]} (one build)"
    return verdicts[0] if len(set(verdicts)) == 1 else "unresolved (builds disagree)"


def _grid(cells: Sequence[Cell], part: Part) -> list[Cell]:
    return [c for c in cells if c.part == part and c.family == part.family]


def _default(cells: Sequence[Cell], part: Part) -> Cell:
    (cell,) = [c for c in _grid(cells, part) if c.effort == part.default_effort]
    return cell


def _effort_table(cells: Sequence[Cell], part: Part, corpus_rows: int) -> list[str]:
    lines = [
        f"| {part.effort_name} | Recall at 10 | By row identity | Queries with a miss "
        "| Worst query | Vectors read: median | 99% of queries | Largest "
        "| Median as share of corpus |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for cell in _grid(cells, part):
        mark = " (default)" if cell.effort == part.default_effort else ""
        lines.append(
            f"| {cell.effort}{mark} | {cell.recall_tol:.4f} | {cell.recall_strict:.4f} "
            f"| {cell.miss_queries_tol} of {cell.queries} "
            f"| {cell.worst_recall_tol:.1f} | {cell.read_median:,.0f} "
            f"| {cell.read_p99:,} | {cell.read_max:,} "
            f"| {100.0 * cell.read_median / corpus_rows:.3f}% |"
        )
    return lines


def verdict_text(cells: Sequence[Cell], nominal_rows: int) -> str:
    """The verdict file: H8 by its registered rules, from the recorded cells."""
    hnsw = [part for part in PARTS.values() if part.family == "hnsw"]
    present = [part for part in hnsw if _grid(cells, part)]
    corpus_rows = int(cells[0].identity["corpus_rows"])
    version = str(cells[0].identity["library_version"])
    threshold = config.ANN_MISS_SHARE_THRESHOLD
    a = [verdict_a(_default(cells, part)) for part in present]
    b = [verdict_b(_grid(cells, part)) for part in present]

    observed_a: list[str] = []
    observed_b: list[str] = []
    for part in present:
        cell = _default(cells, part)
        lower, upper = wilson_interval(cell.miss_queries_tol, cell.queries)
        observed_a.append(
            f"build {part.build}: {cell.miss_queries_tol} of {cell.queries} "
            f"({100.0 * cell.miss_queries_tol / cell.queries:.1f}%, 95% interval "
            f"{100.0 * lower:.1f}% to {100.0 * upper:.1f}%), mean recall "
            f"{cell.recall_tol:.4f}"
        )
        fewest = min(_grid(cells, part), key=lambda c: c.miss_queries_tol)
        observed_b.append(
            f"build {part.build}: fewest queries with a miss "
            f"{fewest.miss_queries_tol}, at {part.effort_name} {fewest.effort}"
        )

    window = tables.window_chosen_summary(nominal_rows).one(
        family=tables.PRIMARY_FAMILY, bits=tables.PRIMARY_BITS, k=config.TOP_K
    )
    counted = tables.window_chosen_queries(nominal_rows).where(
        family=tables.PRIMARY_FAMILY, bits=tables.PRIMARY_BITS, k=config.TOP_K
    )
    files = ", ".join(
        f"`ann_rows{nominal_rows:07d}_{part.name}.csv`" for part in present
    )
    lines = [
        "# H8: an index on the queries of the offline study",
        "",
        f"Written {datetime.now(UTC).date().isoformat()} by `analysis/study_ann.py` "
        "for Task 008. Every value is computed from the per-query files named below. "
        "The rules are those of `ai_docs/prep/midterm_predictions.md`, H8, committed "
        "before any index was built on the corpus.",
        "",
        f"**Scope.** A laptop. {corpus_rows:,} corpus rows, {cells[0].queries:,} "
        f"held-out queries, K = {config.TOP_K}. The index is FAISS {version}, "
        f"`IndexHNSWFlat`, inner product, M = {config.ANN_HNSW_M}, efConstruction = "
        f"{config.ANN_HNSW_EF_CONSTRUCTION}: the parameter values pgvector documents "
        "as its defaults, in FAISS's implementation. It is not pgvector's index. "
        "A returned row is a hit if its exact score is within the tie tolerance of "
        "the tenth exact score.",
        "",
        "## Verdicts",
        "",
        "| | Registered test | Observed | Verdict | Source |",
        "|---|---|---|---|---|",
        f"| H8 (a) | At efSearch = {config.ANN_HNSW_DEFAULT_EF_SEARCH}, at least "
        f"{100.0 * threshold:.0f}% of the queries miss a neighbour. Refuted if the "
        f"upper end of the 95% Wilson interval is below {100.0 * threshold:.0f}% "
        f"| {'; '.join(observed_a)} | **{combined(a).capitalize()}** | {files} |",
        "| H8 (b) | At every efSearch on the grid at least one query misses. "
        f"Refuted if some effort has no miss | {'; '.join(observed_b)} "
        f"| **{combined(b).capitalize()}** | the same files |",
        "",
    ]
    for part in present:
        reached = [c for c in _grid(cells, part) if c.recall_tol >= RECALL_TARGET]
        first = (
            f"{part.effort_name} {reached[0].effort}, a median of "
            f"{reached[0].read_median:,.0f} vectors read"
            if reached
            else "not reached on the grid"
        )
        missing = [c for c in _grid(cells, part) if c.miss_queries_tol]
        gap = max((c.shortfall_max for c in missing), default=0.0)
        lines += [
            f"## HNSW, build {part.build}",
            "",
            *_effort_table(cells, part, corpus_rows),
            "",
            f"Smallest effort whose mean recall reaches {RECALL_TARGET}: {first}. "
            "Largest shortfall at rank 10 among queries that miss, at any effort: "
            f"{gap:.4f} in cosine.",
            "",
        ]
    ivf = PARTS["ivf"]
    if _grid(cells, ivf):
        lines += [
            f"## IVF-Flat, {config.ANN_IVF_NLIST:,} lists (reported, no threshold)",
            "",
            *_effort_table(cells, ivf, corpus_rows),
            "",
            "The vectors read include the comparisons with the list centroids.",
            "",
        ]
    lines += [
        "## The certified scan on the same queries",
        "",
        f"From `window_rows{nominal_rows:07d}_chosen_summary.csv` and "
        f"`window_rows{nominal_rows:07d}_chosen.csv`: rescoring the certified window "
        f"returned the exact top {config.TOP_K} for a share of "
        f"{window.number('cert_ok_rate'):.3f} of the queries, and the bound "
        f"guarantees it. It reads all {corpus_rows:,} codes at a quarter of the "
        "bytes of a full-precision vector, then a median of "
        f"{window.number('w_cert_counted_median'):.0f} and at most "
        f"{max(counted.numbers('w_cert_counted')):.0f} full-precision vectors.",
        "",
        "## What this does not cover",
        "",
        "- pgvector, or any other product. Equal parameter values in another "
        "library do not give that product's recall.",
        "- Time. The index was not timed, and the bytes model of the paper is for "
        "sequential reads, which a graph search does not make.",
        "- Relevance. A missed neighbour is a difference from the exact ranking and "
        "nothing more is claimed about it.",
        "- Other queries. The queries are held-out corpus rows, usually the easy "
        "case for an index.",
        "- Novelty. That an approximate index misses neighbours is its definition, "
        "and a plain full-precision scan is exact as well.",
        "",
    ]
    return "\n".join(lines)


def summarise(nominal_rows: int) -> None:
    summary_path = part_path(nominal_rows, "summary.csv")
    registered = nominal_rows == REGISTERED_ROWS
    _refuse_overwrite(summary_path)
    if registered:
        _refuse_overwrite(VERDICT_PATH)
    cells = load_cells(nominal_rows)
    frame = pd.DataFrame([cell.to_row() for cell in cells])
    tmp = summary_path.with_name(summary_path.name + ".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(summary_path)
    shown = frame[
        [
            "family",
            "build",
            "effort_name",
            "effort",
            "recall_tol",
            "recall_strict",
            "miss_queries_tol",
            "worst_recall_tol",
            "vectors_read_median",
            "vectors_read_p99",
            "vectors_read_max",
        ]
    ]
    print(shown.to_string(index=False))
    print(f"wrote {summary_path.name}")
    if registered:
        VERDICT_PATH.write_text(verdict_text(cells, nominal_rows), encoding="utf-8")
        print(f"wrote {VERDICT_PATH.name}")
    else:
        print(
            f"H8 is stated at {REGISTERED_ROWS:,} rows; this size is a pilot and "
            "gets no verdict"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--rows", type=int, required=True, help="nominal corpus rows")
    parser.add_argument("--part", choices=sorted(PARTS), help="the index part to run")
    parser.add_argument(
        "--check-threads",
        action="store_true",
        help="HNSW parts: also build at one thread and require the same graph",
    )
    parser.add_argument(
        "--summarise",
        action="store_true",
        help="write the summary (and, at the registered size, the verdict)",
    )
    args = parser.parse_args(argv)
    rows: int = args.rows
    part_name: str | None = args.part
    check_threads: bool = args.check_threads
    do_summary: bool = args.summarise
    if do_summary == (part_name is not None):
        parser.error("give exactly one of --part and --summarise")
    config.OFFLINE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if part_name is None:
        summarise(rows)
    else:
        run_part(rows, PARTS[part_name], check_threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
