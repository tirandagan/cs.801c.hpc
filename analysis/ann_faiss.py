"""FAISS behind a typed boundary (Task 008; hypothesis H8 of the predictions file).

This is the only module that imports faiss. The type stubs the pinned release
ships are used as they are, with one gap closed by hand: they leave out the two
counters this study reads (cvar.hnsw_stats, cvar.indexIVF_stats) and the link
arrays of the graph. Those members are read by name, and the counters are
bound to a Protocol written from what release 1.15.1 exposes. Callers see
NumPy arrays, ints and the classes below; no FAISS object leaves this module.

Both indexes score by inner product. The corpus is unit norm, so that is the
cosine, and it is the score of the exact ranking (analysis/oracle.py).

Vectors read. FAISS keeps process-wide totals of the distance evaluations its
searches make. A search here is one query: the total is reset before it and
read after it, which makes the value that query's own. The value is the
library's count as it stands; for the IVF index the comparisons with the list
centroids are not in it and are returned beside it.

The measured index is FAISS's implementation. Parameter values taken from
another system's documentation do not make it that system's index.

Self-check on seeded random vectors, with no corpus data:
    uv run --project analysis python -m analysis.ann_faiss
"""

import hashlib
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Protocol

import faiss
import numpy as np
import numpy.typing as npt

from . import config

# --- What the shipped stubs leave out of release 1.15.1 ------------------------
# These members exist in the library and are not declared in its stubs, so they
# are read by name. A name that stops existing fails where the index is made.
HNSW_COUNTERS: Final = "hnsw_stats"
IVF_COUNTERS: Final = "indexIVF_stats"
GRAPH_VECTORS: Final = ("neighbors", "offsets", "levels")


class _Counters(Protocol):
    ndis: int

    def reset(self) -> None: ...


def _counters(name: str) -> _Counters:
    counters: _Counters = getattr(faiss.cvar, name)
    counters.reset()
    return counters


# --- What the study sees ---------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Hit:
    """What one search of one query returned."""

    ids: npt.NDArray[np.int64]  # (k,) positions in insertion order; -1 = not found
    scores: npt.NDArray[np.float32]  # (k,) the library's FP32 inner products
    ndis: int  # distance evaluations to stored vectors, as the library counts them
    coarse_ndis: int  # comparisons with list centroids (IVF); 0 otherwise


@dataclass(frozen=True, slots=True)
class Library:
    version: str
    compile_options: str
    max_threads: int


@dataclass(frozen=True, slots=True)
class Training:
    """The k-means settings the IVF index was trained with (library defaults)."""

    iterations: int
    seed: int
    min_points_per_centroid: int
    max_points_per_centroid: int
    spherical: bool


def library() -> Library:
    version: str = faiss.__version__
    options: str = faiss.get_compile_options()
    threads: int = faiss.omp_get_max_threads()
    return Library(version, options.strip(), threads)


def set_threads(count: int) -> None:
    if count < 1:
        raise ValueError(f"thread count must be at least 1, got {count}")
    faiss.omp_set_num_threads(count)


def _rows(rows: npt.NDArray[np.float32], dims: int) -> npt.NDArray[np.float32]:
    """The array as FAISS needs it; a contiguous FP32 memory map passes uncopied."""
    if rows.dtype != np.float32 or rows.ndim != 2 or rows.shape[1] != dims:
        raise ValueError(
            f"expected float32 of shape (n, {dims}), got {rows.dtype} {rows.shape}"
        )
    return np.ascontiguousarray(rows)


def _query(query: npt.NDArray[np.float32], dims: int) -> npt.NDArray[np.float32]:
    if query.dtype != np.float32 or query.shape != (dims,):
        raise ValueError(
            f"expected one float32 query of shape ({dims},), "
            f"got {query.dtype} {query.shape}"
        )
    return np.ascontiguousarray(query.reshape(1, dims))


def _search_one(
    index: faiss.Index,
    counters: _Counters | None,
    query: npt.NDArray[np.float32],
    k: int,
    coarse_ndis: int,
) -> Hit:
    """One query; the counter, when there is one, is reset before and read after."""
    if not 1 <= k <= index.ntotal:
        raise ValueError(f"k = {k} is outside 1..{index.ntotal}")
    if counters is not None:
        counters.reset()
    scores: npt.NDArray[np.float32]
    ids: npt.NDArray[np.int64]
    scores, ids = index.search(query, k)
    ndis = index.ntotal if counters is None else counters.ndis
    if not isinstance(ndis, int):
        raise TypeError(f"the distance counter is {type(ndis).__name__}, not int")
    if ids.shape != (1, k) or scores.shape != (1, k):
        raise ValueError(f"search returned shapes {ids.shape} and {scores.shape}")
    if ids.dtype != np.int64 or scores.dtype != np.float32:
        raise TypeError(f"search returned {ids.dtype} ids and {scores.dtype} scores")
    return Hit(ids[0].copy(), scores[0].copy(), ndis, coarse_ndis)


class HnswIndex:
    """IndexHNSWFlat by inner product. Ids are positions in insertion order."""

    def __init__(self, dims: int, m: int, ef_construction: int) -> None:
        index = faiss.IndexHNSWFlat(dims, m, faiss.METRIC_INNER_PRODUCT)
        # The library's own default is 40; the value must be set before any add.
        index.hnsw.efConstruction = ef_construction
        self._dims = dims
        self._index = index
        # The vectors the graph searches. The index owns them.
        self._storage = faiss.downcast_index(index.storage)
        self._counters = _counters(HNSW_COUNTERS)

    @property
    def rows(self) -> int:
        return self._index.ntotal

    def add(self, rows: npt.NDArray[np.float32]) -> None:
        self._index.add(_rows(rows, self._dims))

    def search(self, query: npt.NDArray[np.float32], k: int, ef_search: int) -> Hit:
        if ef_search < k:
            raise ValueError(f"efSearch = {ef_search} is below k = {k}")
        self._index.hnsw.efSearch = ef_search
        return _search_one(self._index, self._counters, _query(query, self._dims), k, 0)

    def exhaustive(self, query: npt.NDArray[np.float32], k: int) -> Hit:
        """Every stored vector scored: the instrument check. Reads all of them."""
        return _search_one(self._storage, None, _query(query, self._dims), k, 0)

    def set_effort(self, ef_search: int) -> None:
        """efSearch for the raw searches that follow."""
        if ef_search < 1:
            raise ValueError(f"efSearch = {ef_search} is below 1")
        self._index.hnsw.efSearch = ef_search

    def search_raw(self, query: npt.NDArray[np.float32], k: int) -> None:
        """One search and nothing else: what job C3 clocks.

        The caller passes a contiguous float32 array of shape (1, dims) and
        has checked k against efSearch; nothing is checked or counted here.
        """
        self._index.search(query, k)

    def graph_sha256(self) -> str:
        """A hash of the links, the level of every node and the entry point."""
        graph = self._index.hnsw
        digest = hashlib.sha256()
        for name in GRAPH_VECTORS:
            array: npt.NDArray[np.generic] = faiss.vector_to_array(getattr(graph, name))
            digest.update(np.ascontiguousarray(array).data)
        digest.update(f"{graph.entry_point},{graph.max_level}".encode())
        return digest.hexdigest()


class IvfIndex:
    """IndexIVFFlat by inner product over a flat list of centroids."""

    def __init__(self, dims: int, nlist: int) -> None:
        quantizer = faiss.IndexFlatIP(dims)
        self._dims = dims
        self._quantizer = quantizer  # the index holds a bare pointer to it
        self._index = faiss.IndexIVFFlat(
            quantizer, dims, nlist, faiss.METRIC_INNER_PRODUCT
        )
        self._counters = _counters(IVF_COUNTERS)

    @property
    def rows(self) -> int:
        return self._index.ntotal

    @property
    def nlist(self) -> int:
        return self._index.nlist

    def training(self) -> Training:
        cp = self._index.cp
        return Training(
            iterations=cp.niter,
            seed=cp.seed,
            min_points_per_centroid=cp.min_points_per_centroid,
            max_points_per_centroid=cp.max_points_per_centroid,
            spherical=cp.spherical,
        )

    def train(self, sample: npt.NDArray[np.float32]) -> None:
        """k-means on the caller's sample, which the library must not thin.

        Above max_points_per_centroid rows per list the library draws its own
        subsample; the caller draws the sample instead, so that it is recorded.
        """
        cp = self._index.cp
        lowest = cp.min_points_per_centroid * self._index.nlist
        highest = cp.max_points_per_centroid * self._index.nlist
        if not lowest <= sample.shape[0] <= highest:
            raise ValueError(
                f"training sample of {sample.shape[0]} rows is outside "
                f"{lowest}..{highest} for {self._index.nlist} lists"
            )
        self._index.train(_rows(sample, self._dims))
        if not self._index.is_trained:
            raise RuntimeError("the IVF index reports that it is not trained")

    def add(self, rows: npt.NDArray[np.float32]) -> None:
        if not self._index.is_trained:
            raise RuntimeError("train the IVF index before adding rows")
        self._index.add(_rows(rows, self._dims))

    def search(self, query: npt.NDArray[np.float32], k: int, nprobe: int) -> Hit:
        if not 1 <= nprobe <= self._index.nlist:
            raise ValueError(f"nprobe = {nprobe} is outside 1..{self._index.nlist}")
        self._index.nprobe = nprobe
        return _search_one(
            self._index,
            self._counters,
            _query(query, self._dims),
            k,
            self._index.nlist,
        )

    def set_effort(self, nprobe: int) -> None:
        """nprobe for the raw searches that follow."""
        if not 1 <= nprobe <= self._index.nlist:
            raise ValueError(f"nprobe = {nprobe} is outside 1..{self._index.nlist}")
        self._index.nprobe = nprobe

    def search_raw(self, query: npt.NDArray[np.float32], k: int) -> None:
        """One search and nothing else: what job C3 clocks (see HnswIndex)."""
        self._index.search(query, k)

    def content_sha256(self) -> str:
        """A hash of the centroids and of every list's size: this build's identity."""
        nlist = self._index.nlist
        lists = self._index.invlists
        if lists is None:
            raise RuntimeError("the IVF index has no inverted lists")
        centroids: npt.NDArray[np.float32] = self._quantizer.reconstruct_n(0, nlist)
        sizes = np.array([lists.list_size(i) for i in range(nlist)], dtype=np.int64)
        digest = hashlib.sha256()
        digest.update(np.ascontiguousarray(centroids).data)
        digest.update(sizes.data)
        return digest.hexdigest()


class NullIndex:
    """One stored vector: a search call with almost no work in it.

    Job C3 clocks it the way it clocks the indexes, to measure what the call
    itself costs (the Python binding and its two output arrays).
    """

    def __init__(self, dims: int) -> None:
        index = faiss.IndexFlatIP(dims)
        index.add(np.zeros((1, dims), dtype=np.float32))
        self._index = index

    def search_raw(self, query: npt.NDArray[np.float32], k: int) -> None:
        self._index.search(query, k)


# --- Self-check ------------------------------------------------------------------
SELF_CHECK_ROWS = 20_000
SELF_CHECK_QUERIES = 50
SELF_CHECK_NLIST = 64
SELF_CHECK_SEED = 810


def _unit(rng: np.random.Generator, count: int, dims: int) -> npt.NDArray[np.float32]:
    block = rng.standard_normal((count, dims))
    block /= np.linalg.norm(block, axis=1, keepdims=True)
    return block.astype(np.float32)


def _exact_ids(
    queries: npt.NDArray[np.float32], rows: npt.NDArray[np.float32], k: int
) -> list[set[int]]:
    scores = queries.astype(np.float64) @ rows.astype(np.float64).T
    order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    return [set(row.tolist()) for row in order]


def _build(
    halves: tuple[npt.NDArray[np.float32], ...], dims: int, threads: int
) -> HnswIndex:
    set_threads(threads)
    index = HnswIndex(dims, config.ANN_HNSW_M, config.ANN_HNSW_EF_CONSTRUCTION)
    for half in halves:
        index.add(half)
    return index


def self_check() -> list[str]:
    """Failures of the wrapper on random vectors; empty when everything holds."""
    dims, k = config.DIMS, config.TOP_K
    rng = np.random.default_rng(SELF_CHECK_SEED)
    rows = _unit(rng, SELF_CHECK_ROWS, dims)
    queries = _unit(rng, SELF_CHECK_QUERIES, dims)
    exact = _exact_ids(queries, rows, k)
    limit = library().max_threads
    failures: list[str] = []

    with tempfile.TemporaryDirectory() as scratch:
        # The corpus arrives as slices of memory-mapped .npy files; so do these.
        path = Path(scratch) / "rows.npy"
        np.save(path, rows)
        mapped: npt.NDArray[np.float32] = np.load(path, mmap_mode="r")
        half = SELF_CHECK_ROWS // 2
        halves = (mapped[:half], mapped[half:])

        serial = _build(halves, dims, 1)
        parallel = _build(halves, dims, limit)
        again = _build(halves, dims, limit)
        hashes = (serial.graph_sha256(), parallel.graph_sha256(), again.graph_sha256())
        print(f"graph hash, 1 thread:           {hashes[0][:16]}")
        print(f"graph hash, {limit} threads:          {hashes[1][:16]}")
        print(f"graph hash, {limit} threads, again:   {hashes[2][:16]}")
        if len(set(hashes)) != 1:
            failures.append("the HNSW build depends on the thread count or the run")

        if parallel.rows != SELF_CHECK_ROWS:
            failures.append(f"HNSW holds {parallel.rows} rows")
        flat = [parallel.exhaustive(q, k) for q in queries]
        if any(
            set(hit.ids.tolist()) != want for hit, want in zip(flat, exact, strict=True)
        ):
            failures.append("the exhaustive search differs from NumPy's exact top k")
        if any(hit.ndis != SELF_CHECK_ROWS for hit in flat):
            failures.append("the exhaustive search does not report every row as read")

        effort = config.ANN_HNSW_DEFAULT_EF_SEARCH
        graph = [parallel.search(q, k, effort) for q in queries]
        counts = sorted(hit.ndis for hit in graph)
        print(
            f"HNSW at efSearch {effort}: the library counted {counts[0]} to "
            f"{counts[-1]} vectors read per query (random vectors, no meaning for H8)"
        )
        if counts[0] <= 0 or counts[-1] >= SELF_CHECK_ROWS:
            failures.append(f"HNSW counter out of range: {counts[0]}..{counts[-1]}")

        ivf = IvfIndex(dims, SELF_CHECK_NLIST)
        training = ivf.training()
        sample_rows = min(
            SELF_CHECK_ROWS, training.max_points_per_centroid * SELF_CHECK_NLIST
        )
        picked = np.sort(rng.choice(SELF_CHECK_ROWS, sample_rows, replace=False))
        ivf.train(rows[picked])
        for part in halves:
            ivf.add(part)
        every = [ivf.search(q, k, SELF_CHECK_NLIST) for q in queries]
        if any(hit.ndis != SELF_CHECK_ROWS for hit in every):
            seen = sorted({hit.ndis for hit in every})
            failures.append(f"IVF over every list counted {seen}, not every row")
        if any(
            set(hit.ids.tolist()) != want
            for hit, want in zip(every, exact, strict=True)
        ):
            failures.append("IVF over every list differs from NumPy's exact top k")
        one = [ivf.search(q, k, 1) for q in queries]
        if any(hit.ndis >= SELF_CHECK_ROWS or hit.ndis <= 0 for hit in one):
            failures.append("IVF over one list does not count a part of the rows")
        print(
            f"IVF, {SELF_CHECK_NLIST} lists: every list reads "
            f"{every[0].ndis} rows, one list a median of "
            f"{sorted(hit.ndis for hit in one)[len(one) // 2]}; "
            f"training {training}"
        )
    set_threads(limit)
    return failures


def main() -> int:
    info = library()
    print(f"faiss {info.version} ({info.compile_options}), {info.max_threads} threads")
    failures = self_check()
    for failure in failures:
        print(f"FAILED: {failure}")
    print("SELF-CHECK=" + ("FAIL" if failures else "PASS"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
