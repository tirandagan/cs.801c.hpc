"""Exact reference scores and ranking, computed in FP64.

The score of a (query, candidate) pair is the dot product of the two FP32
vectors as stored on disk, evaluated in double precision. It equals the cosine
similarity only if both vectors have unit norm; this module never normalises.
The CLI reads the norms recorded in the data manifest and states which case
holds.

The corpus is never widened to FP64 as a whole: ``exact_scores`` widens one
chunk of corpus rows at a time, and callers bound the size of the score matrix
by choosing how many queries they pass in one call.

Ranking order is total and deterministic: score descending, then corpus row
ascending.

Usage, from the repository root (after ``analysis.data_real``)::

    uv run --project analysis python -m analysis.oracle --rows 10000 100000
"""

import argparse
import math
import platform
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt

from . import config
from .data_real import (
    Corpus,
    DataError,
    JsonValue,
    Manifest,
    Queries,
    load_corpus,
    load_manifest,
    load_queries,
    write_json_atomic,
)

DEFAULT_CHUNK_ROWS: Final = 8_192  # corpus rows widened to FP64 at a time
DEFAULT_QUERY_BLOCK: Final = 250  # queries scored per call by exact_top_k
DEFAULT_CHECK_QUERIES: Final = 8
UNIT_NORM_TOLERANCE: Final = 1e-6  # on |norm - 1| of the stored FP32 vectors
# Two FP64 evaluations of one score may differ in their last bits (summation
# order); anything above this is a real disagreement.
FP64_AGREEMENT_TOLERANCE: Final = 1e-12
SIDECAR_SCHEMA_VERSION: Final = 1
ARRAY_NAMES: Final = ("query_rows", "indices", "dataset_rows", "scores")
SCORE_DEFINITION: Final = (
    "dot product of the FP32 vectors as stored, evaluated in FP64; equal to "
    "the cosine similarity only for unit-norm vectors; nothing is normalised"
)
ORDER_DEFINITION: Final = "score descending, then corpus row ascending"


class OracleError(Exception):
    """The exact reference could not be computed, saved or reproduced."""


@dataclass(frozen=True, slots=True)
class TopK:
    """The k best candidates of each query, best first.

    ``indices[q, r]`` is the corpus row ranked ``r`` for query ``q`` and
    ``scores[q, r]`` its exact score.
    """

    indices: npt.NDArray[np.int64]
    scores: npt.NDArray[np.float64]


def exact_scores(
    queries: npt.NDArray[np.float32],
    corpus: npt.NDArray[np.float32],
    *,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> npt.NDArray[np.float64]:
    """Exact (n_queries, n_corpus) score matrix of one block of queries.

    ``corpus`` may be a memory map; it is read and widened ``chunk_rows`` rows
    at a time. The caller bounds the result (8 bytes per pair) by choosing how
    many queries to pass.
    """
    if queries.ndim != 2 or corpus.ndim != 2 or queries.shape[1] != corpus.shape[1]:
        raise ValueError(
            "expected queries (n_queries, dims) and corpus (n_corpus, dims); "
            f"found {queries.shape} and {corpus.shape}"
        )
    if chunk_rows < 1:
        raise ValueError(f"chunk_rows must be positive, found {chunk_rows}")
    wide_queries = np.ascontiguousarray(queries, dtype=np.float64)
    n_corpus = corpus.shape[0]
    scores = np.empty((queries.shape[0], n_corpus), dtype=np.float64)
    for start in range(0, n_corpus, chunk_rows):
        stop = min(start + chunk_rows, n_corpus)
        wide_chunk = np.asarray(corpus[start:stop], dtype=np.float64)
        scores[:, start:stop] = wide_queries @ wide_chunk.T
    if not np.isfinite(scores).all():
        raise ValueError("non-finite exact score: the inputs hold NaN or infinity")
    return scores


def top_k(scores: npt.NDArray[np.float64], k: int) -> TopK:
    """The k largest scores of each row: score descending, then column ascending.

    Ties are resolved by the column index, including ties that straddle the
    k-th place, so the result does not depend on the selection algorithm.
    """
    n_queries, n_corpus = scores.shape
    if not 1 <= k <= n_corpus:
        raise ValueError(f"k must be in [1, {n_corpus}], found {k}")
    kth_largest = np.partition(scores, n_corpus - k, axis=1)[:, n_corpus - k]
    indices = np.empty((n_queries, k), dtype=np.int64)
    best = np.empty((n_queries, k), dtype=np.float64)
    for q in range(n_queries):
        row = scores[q]
        candidates = np.flatnonzero(row >= kth_largest[q])
        order = np.lexsort((candidates, -row[candidates]))[:k]
        indices[q] = candidates[order]
        best[q] = row[indices[q]]
    return TopK(indices, best)


def _merge(parts: Sequence[TopK], k: int) -> TopK:
    """Combine per-shard results (indices already global) into the global top k."""
    if len(parts) == 1:
        return parts[0]
    all_indices = np.concatenate([part.indices for part in parts], axis=1)
    all_scores = np.concatenate([part.scores for part in parts], axis=1)
    order = np.lexsort((all_indices, -all_scores), axis=1)[:, :k]
    return TopK(
        np.take_along_axis(all_indices, order, axis=1),
        np.take_along_axis(all_scores, order, axis=1),
    )


def exact_top_k(
    queries: npt.NDArray[np.float32],
    shards: Sequence[npt.NDArray[np.float32]],
    k: int,
    *,
    query_block: int = DEFAULT_QUERY_BLOCK,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> TopK:
    """Exact top k of every query against the concatenation of ``shards``.

    Peak memory is about two score blocks of ``query_block`` x (rows of the
    largest shard) doubles, plus one widened corpus chunk.
    """
    n_corpus = sum(shard.shape[0] for shard in shards)
    if not 1 <= k <= n_corpus:
        raise ValueError(f"k must be in [1, {n_corpus}], found {k}")
    if query_block < 1:
        raise ValueError(f"query_block must be positive, found {query_block}")
    blocks: list[TopK] = []
    for q_start in range(0, queries.shape[0], query_block):
        block = queries[q_start : q_start + query_block]
        parts: list[TopK] = []
        offset = 0
        for shard in shards:
            scores = exact_scores(block, shard, chunk_rows=chunk_rows)
            part = top_k(scores, min(k, shard.shape[0]))
            parts.append(TopK(part.indices + offset, part.scores))
            offset += shard.shape[0]
        blocks.append(_merge(parts, k))
    return TopK(
        np.concatenate([b.indices for b in blocks], axis=0),
        np.concatenate([b.scores for b in blocks], axis=0),
    )


# --- Self-check against plain computations ------------------------------------


def plain_scores(
    query: npt.NDArray[np.float32], shards: Sequence[npt.NDArray[np.float32]]
) -> npt.NDArray[np.float64]:
    """Reference for the self-check: widen, multiply element by element, sum.

    No BLAS call, no chunking of the sum, no selection: one query against every
    corpus row.
    """
    wide_query = query.astype(np.float64)
    parts = [
        (np.asarray(shard, dtype=np.float64) * wide_query).sum(axis=1)
        for shard in shards
    ]
    return np.concatenate(parts)


def fsum_score(
    query: npt.NDArray[np.float32], candidate: npt.NDArray[np.float32]
) -> float:
    """The dot product of two FP32 vectors, correctly rounded to FP64.

    A product of two FP32 values has at most 48 significant bits, so it is
    exact in FP64; ``math.fsum`` then returns the correctly rounded sum.
    """
    products = query.astype(np.float64) * candidate.astype(np.float64)
    return math.fsum(products.tolist())


@dataclass(frozen=True, slots=True)
class CheckResult:
    """Outcome of comparing the oracle with the plain computations."""

    query_indices: tuple[int, ...]
    pairs_vs_plain: int
    max_abs_diff_vs_plain: float
    top_k_indices_identical: bool
    max_abs_top_k_score_diff: float
    pairs_vs_fsum: int
    max_abs_diff_vs_fsum: float

    @property
    def passed(self) -> bool:
        return (
            self.top_k_indices_identical
            and self.max_abs_diff_vs_plain <= FP64_AGREEMENT_TOLERANCE
            and self.max_abs_diff_vs_fsum <= FP64_AGREEMENT_TOLERANCE
        )

    def to_json(self) -> dict[str, JsonValue]:
        return {
            "queries_checked": len(self.query_indices),
            "query_indices": list(self.query_indices),
            "plain_reference": (
                "numpy, per query: (float64(corpus) * float64(query)).sum(axis=1); "
                "ranking by a stable argsort of the negated scores"
            ),
            "pairs_vs_plain": self.pairs_vs_plain,
            "max_abs_diff_vs_plain": self.max_abs_diff_vs_plain,
            "top_k_indices_identical": self.top_k_indices_identical,
            "max_abs_top_k_score_diff": self.max_abs_top_k_score_diff,
            "fsum_reference": (
                "math.fsum of the exact FP64 products: the correctly rounded "
                "dot product, for every saved (query, candidate) pair of the "
                "checked queries"
            ),
            "pairs_vs_fsum": self.pairs_vs_fsum,
            "max_abs_diff_vs_fsum": self.max_abs_diff_vs_fsum,
            "tolerance": FP64_AGREEMENT_TOLERANCE,
            "passed": self.passed,
        }


def self_check(
    queries: npt.NDArray[np.float32],
    shards: Sequence[npt.NDArray[np.float32]],
    result: TopK,
    n_check: int,
    *,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> CheckResult:
    """Compare ``result`` for a handful of queries with plain computations."""
    n_queries = queries.shape[0]
    k = result.indices.shape[1]
    picks = np.unique(np.linspace(0, n_queries - 1, min(n_check, n_queries)).round())
    query_indices = tuple(int(i) for i in picks)
    offsets = np.cumsum([0, *(shard.shape[0] for shard in shards)])

    max_plain = 0.0
    max_top = 0.0
    max_fsum = 0.0
    pairs_plain = 0
    pairs_fsum = 0
    identical = True
    for q in query_indices:
        plain = plain_scores(queries[q], shards)
        oracle = np.concatenate(
            [
                exact_scores(queries[q : q + 1], shard, chunk_rows=chunk_rows)[0]
                for shard in shards
            ]
        )
        max_plain = max(max_plain, float(np.abs(oracle - plain).max()))
        pairs_plain += int(plain.size)

        plain_order = np.argsort(-plain, kind="stable")[:k]
        identical = identical and bool(np.array_equal(plain_order, result.indices[q]))
        top_diff = np.abs(plain[result.indices[q]] - result.scores[q])
        max_top = max(max_top, float(top_diff.max()))

        for rank in range(k):
            index = int(result.indices[q, rank])
            shard_id = int(np.searchsorted(offsets, index, side="right")) - 1
            candidate = shards[shard_id][index - int(offsets[shard_id])]
            exact = fsum_score(queries[q], candidate)
            max_fsum = max(max_fsum, abs(exact - float(result.scores[q, rank])))
            pairs_fsum += 1
    return CheckResult(
        query_indices=query_indices,
        pairs_vs_plain=pairs_plain,
        max_abs_diff_vs_plain=max_plain,
        top_k_indices_identical=identical,
        max_abs_top_k_score_diff=max_top,
        pairs_vs_fsum=pairs_fsum,
        max_abs_diff_vs_fsum=max_fsum,
    )


# --- Saved results ------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SavedTopK:
    """The exact top k as stored in ``results/offline/``.

    ``indices`` are corpus rows (valid at every corpus size, because corpora
    are nested prefixes); ``dataset_rows`` are the same candidates as rows of
    the source dataset.
    """

    query_rows: npt.NDArray[np.int64]
    indices: npt.NDArray[np.int64]
    dataset_rows: npt.NDArray[np.int64]
    scores: npt.NDArray[np.float64]


def top_k_path(nominal_rows: int, k: int) -> Path:
    return config.OFFLINE_RESULTS_DIR / f"oracle_rows{nominal_rows:07d}_top{k}.npz"


def save_top_k(path: Path, saved: SavedTopK) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(
            handle,
            query_rows=saved.query_rows,
            indices=saved.indices,
            dataset_rows=saved.dataset_rows,
            scores=saved.scores,
        )
    tmp.replace(path)


def load_top_k(path: Path) -> SavedTopK:
    """Read a saved exact top k; fails fast on a missing file or array."""
    if not path.exists():
        found = sorted(p.name for p in path.parent.glob("oracle_*.npz"))
        raise OracleError(
            f"expected {path}, found {found}; create it with: uv run --project "
            "analysis python -m analysis.oracle"
        )
    with np.load(path) as archive:
        missing = [name for name in ARRAY_NAMES if name not in archive.files]
        if missing:
            raise KeyError(
                f"{path}: missing arrays {missing}; expected {list(ARRAY_NAMES)}, "
                f"found {archive.files}"
            )
        query_rows: npt.NDArray[np.int64] = archive["query_rows"]
        indices: npt.NDArray[np.int64] = archive["indices"]
        dataset_rows: npt.NDArray[np.int64] = archive["dataset_rows"]
        scores: npt.NDArray[np.float64] = archive["scores"]
    shape = indices.shape
    consistent = (
        indices.ndim == 2
        and query_rows.shape == (shape[0],)
        and dataset_rows.shape == shape
        and scores.shape == shape
        and query_rows.dtype == np.int64
        and indices.dtype == np.int64
        and dataset_rows.dtype == np.int64
        and scores.dtype == np.float64
    )
    if not consistent:
        raise OracleError(
            f"{path}: expected int64 query_rows (Q,), int64 indices and "
            f"dataset_rows (Q, K), float64 scores (Q, K); found shapes "
            f"{query_rows.shape}, {indices.shape}, {dataset_rows.shape}, "
            f"{scores.shape}"
        )
    return SavedTopK(query_rows, indices, dataset_rows, scores)


def _same_result(old: SavedTopK, new: SavedTopK) -> tuple[bool, float]:
    """Whether two results agree: same candidates, scores within the last bits."""
    same_candidates = (
        old.indices.shape == new.indices.shape
        and np.array_equal(old.query_rows, new.query_rows)
        and np.array_equal(old.indices, new.indices)
        and np.array_equal(old.dataset_rows, new.dataset_rows)
    )
    if not same_candidates:
        return False, math.inf
    diff = float(np.abs(old.scores - new.scores).max())
    return diff <= FP64_AGREEMENT_TOLERANCE, diff


# --- CLI ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RunSettings:
    k: int
    query_block: int
    chunk_rows: int
    check_queries: int
    overwrite: bool


def _unit_norm(manifest: Manifest) -> bool:
    """Whether the stored vectors are unit norm, from the manifest's numbers."""
    return manifest.norms_stored_all.max_deviation_from_unit <= UNIT_NORM_TOLERANCE


def _sidecar(
    manifest: Manifest,
    corpus: Corpus,
    saved: SavedTopK,
    check: CheckResult,
    settings: RunSettings,
    wall_seconds: float,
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
    norms = manifest.norms_stored_all
    return {
        "schema_version": SIDECAR_SCHEMA_VERSION,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "arrays_file": top_k_path(corpus.nominal_rows, settings.k).name,
        "arrays": {
            "query_rows": "int64 (Q,): dataset row of each query",
            "indices": "int64 (Q, K): corpus row of each candidate, best first",
            "dataset_rows": "int64 (Q, K): the same candidates as dataset rows",
            "scores": "float64 (Q, K): exact scores",
        },
        "score_definition": SCORE_DEFINITION,
        "order": ORDER_DEFINITION,
        "nominal_rows": corpus.nominal_rows,
        "corpus_rows": corpus.n_rows,
        "n_queries": int(saved.query_rows.size),
        "k": settings.k,
        "dataset": {
            "repo_id": manifest.dataset_repo_id,
            "revision": manifest.dataset_revision,
        },
        "inputs": {
            "shards": shards,
            "query_vectors_sha256": manifest.query_vectors_sha256,
            "query_rows_sha256": manifest.query_rows_sha256,
            "query_sample": str(config.QUERY_SAMPLE_PATH.relative_to(config.REPO_ROOT)),
        },
        "norms_stored_all_rows": norms.to_json(),
        "unit_norm_tolerance": UNIT_NORM_TOLERANCE,
        "unit_norm": _unit_norm(manifest),
        "self_check": check.to_json(),
        "parameters": {
            "query_block": settings.query_block,
            "chunk_rows": settings.chunk_rows,
        },
        "environment": {
            "python": platform.python_version(),
            "machine": platform.machine(),
            "numpy": np.__version__,
        },
        "wall_seconds_context_only": round(wall_seconds, 3),
    }


def run_one(
    nominal_rows: int, manifest: Manifest, queries: Queries, settings: RunSettings
) -> None:
    """Compute, check and save the exact top k for one corpus size."""
    corpus = load_corpus(nominal_rows, manifest)
    if np.isin(queries.dataset_rows, corpus.dataset_rows).any():
        raise OracleError("a query row is present in the corpus; the split is broken")

    started = time.perf_counter()
    result = exact_top_k(
        queries.vectors,
        corpus.shards,
        settings.k,
        query_block=settings.query_block,
        chunk_rows=settings.chunk_rows,
    )
    wall_seconds = time.perf_counter() - started
    print(
        f"rows {nominal_rows:>9,}: {queries.vectors.shape[0]:,} queries x "
        f"{corpus.n_rows:,} corpus rows, top {settings.k}: {wall_seconds:.1f} s "
        "(context only, not a benchmark)"
    )

    bound = (1.0 + UNIT_NORM_TOLERANCE) ** 2
    if _unit_norm(manifest) and float(result.scores.max()) > bound:
        raise OracleError(
            f"an exact score exceeds {bound}, impossible for unit-norm vectors"
        )

    check_started = time.perf_counter()
    check = self_check(
        queries.vectors,
        corpus.shards,
        result,
        settings.check_queries,
        chunk_rows=settings.chunk_rows,
    )
    print(
        f"  self-check on {len(check.query_indices)} queries: "
        f"{check.pairs_vs_plain:,} scores vs plain numpy, max |diff| "
        f"{check.max_abs_diff_vs_plain:.3e}; top-{settings.k} lists identical: "
        f"{check.top_k_indices_identical}; {check.pairs_vs_fsum:,} saved scores vs "
        f"math.fsum, max |diff| {check.max_abs_diff_vs_fsum:.3e} "
        f"({time.perf_counter() - check_started:.1f} s)"
    )
    if not check.passed:
        raise OracleError(
            f"self-check failed for nominal rows {nominal_rows:,}: {check.to_json()}"
        )

    saved = SavedTopK(
        query_rows=queries.dataset_rows,
        indices=result.indices,
        dataset_rows=corpus.dataset_rows[result.indices],
        scores=result.scores,
    )
    path = top_k_path(nominal_rows, settings.k)
    sidecar_path = path.with_suffix(".json")
    sidecar = _sidecar(manifest, corpus, saved, check, settings, wall_seconds)
    if path.exists() and not settings.overwrite:
        same, diff = _same_result(load_top_k(path), saved)
        if not same:
            raise OracleError(
                f"{path} exists and differs from this run (max score |diff| "
                f"{diff:.3e}). It is not overwritten; pass --overwrite to "
                "replace it deliberately."
            )
        if not sidecar_path.exists():
            write_json_atomic(sidecar_path, sidecar)
        print(f"  {path.name}: reproduced (max score |diff| {diff:.3e}), kept")
        return
    save_top_k(path, saved)
    write_json_atomic(sidecar_path, sidecar)
    print(f"  wrote {path} and {sidecar_path.name}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m analysis.oracle",
        description=(
            "Compute the exact FP64 top-K of the held-out queries against the "
            "corpus of each nominal size and save it under results/offline/."
        ),
    )
    parser.add_argument(
        "--rows",
        type=int,
        nargs="+",
        default=[10_000, 100_000],
        help="nominal corpus sizes (dataset rows before the queries are removed)",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=config.ORACLE_TOP_K,
        help="ranking depth to save",
    )
    parser.add_argument(
        "--query-block",
        type=int,
        default=DEFAULT_QUERY_BLOCK,
        help="queries scored per block; bounds the score matrix held in memory",
    )
    parser.add_argument(
        "--chunk-rows",
        type=int,
        default=DEFAULT_CHUNK_ROWS,
        help="corpus rows widened to FP64 at a time",
    )
    parser.add_argument(
        "--check-queries",
        type=int,
        default=DEFAULT_CHECK_QUERIES,
        help="queries compared against the plain numpy and math.fsum references",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing result that this run does not reproduce",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    nominal_sizes: list[int] = args.rows
    settings = RunSettings(
        k=args.k,
        query_block=args.query_block,
        chunk_rows=args.chunk_rows,
        check_queries=args.check_queries,
        overwrite=args.overwrite,
    )
    started = time.perf_counter()
    try:
        manifest = load_manifest()
        queries = load_queries(manifest)
        norms = manifest.norms_stored_all
        unit = _unit_norm(manifest)
        print(
            f"norms of the stored FP32 vectors (manifest, {norms.count:,} rows): "
            f"min {norms.min:.12f}  max {norms.max:.12f}  mean {norms.mean:.12f}"
        )
        print(
            f"unit norm within {UNIT_NORM_TOLERANCE:g}: {'yes' if unit else 'NO'}"
            + ("" if unit else " -- scores are dot products, NOT cosines")
        )
        for nominal_rows in nominal_sizes:
            run_one(nominal_rows, manifest, queries, settings)
    except KeyError as e:
        print(f"error: {e.args[0]}", file=sys.stderr)
        return 1
    except (DataError, OracleError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    elapsed = time.perf_counter() - started
    print(f"wall time: {elapsed:.1f} s (context only, not a benchmark)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
