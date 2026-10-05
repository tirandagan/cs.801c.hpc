"""Real 1,536-d embeddings: download, FP32 cast, shards, held-out queries.

Pipeline (Task 004, section 8)::

    Hugging Face parquet (float64)  ->  data/hf/
        ->  FP32 .npy shards + queries + manifest.json  in  data/shards/

Layout decisions that later phases rely on:

* Shard ``s`` holds the corpus rows of dataset rows
  ``[s * SHARD_ROWS, (s + 1) * SHARD_ROWS)``: that block with the held-out query
  rows removed, in dataset order. A query row is never stored in a corpus
  shard, so no query can be scored against itself.
* Every query comes from the first ``QUERY_POOL_ROWS`` dataset rows, so the
  corpus of nominal size N (the first N dataset rows minus the queries) is a
  prefix of the concatenated shards. Corpus row ``i`` is the same vector at
  every corpus size.
* The query sample is recorded in ``results/offline/query_sample.json`` (tracked)
  and is never redrawn silently.
* An existing shard is never rewritten. A rerun recomputes its content hash from
  the source and fails if the two differ.

Usage, from the repository root::

    uv run --project analysis python -m analysis.data_real --rows 100000
"""

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.hf_api import RepoFile

from . import config

type JsonValue = (
    str | int | float | bool | list[JsonValue] | dict[str, JsonValue] | None
)

MANIFEST_SCHEMA_VERSION: Final = 1
DEFAULT_BATCH_ROWS: Final = 4_096
HASH_CHUNK_ROWS: Final = 8_192
MAX_DUPLICATE_EXAMPLES: Final = 20
QUERY_ROWS_FILE: Final = "query_rows.npy"
QUERY_VECTORS_FILE: Final = "queries.npy"
RUN_HINT: Final = (
    "uv run --project analysis python -m analysis.data_real "
    f"--rows {config.QUERY_POOL_ROWS}"
)


class DataError(Exception):
    """The source data or the on-disk shards are not what the study expects."""


# --- JSON with fail-fast, typed field access ---------------------------------


def read_json_object(path: Path) -> dict[str, JsonValue]:
    """Read a JSON file whose top level is an object."""
    try:
        loaded: JsonValue = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        found = sorted(p.name for p in path.parent.glob("*"))
        raise DataError(
            f"expected {path}, found {found} in {path.parent}; create it with: "
            f"{RUN_HINT}"
        ) from e
    except json.JSONDecodeError as e:
        raise DataError(f"{path} is not valid JSON") from e
    if not isinstance(loaded, dict):
        raise DataError(f"{path}: expected a JSON object at the top level")
    return loaded


def write_json_atomic(path: Path, payload: Mapping[str, JsonValue]) -> None:
    """Write JSON through a temporary file so a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


@dataclass(frozen=True, slots=True)
class _Obj:
    """A JSON object whose fields are read with a type and a location."""

    data: Mapping[str, JsonValue]
    where: str

    def value(self, key: str) -> JsonValue:
        if key not in self.data:
            raise KeyError(
                f"{self.where}: expected key {key!r}, found {sorted(self.data)}"
            )
        return self.data[key]

    def integer(self, key: str) -> int:
        value = self.value(key)
        if isinstance(value, bool) or not isinstance(value, int):
            raise DataError(f"{self.where}: {key!r} is not an integer: {value!r}")
        return value

    def number(self, key: str) -> float:
        value = self.value(key)
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise DataError(f"{self.where}: {key!r} is not a number: {value!r}")
        return float(value)

    def text(self, key: str) -> str:
        value = self.value(key)
        if not isinstance(value, str):
            raise DataError(f"{self.where}: {key!r} is not a string: {value!r}")
        return value

    def obj(self, key: str) -> "_Obj":
        value = self.value(key)
        if not isinstance(value, dict):
            raise DataError(f"{self.where}: {key!r} is not an object")
        return _Obj(value, f"{self.where}: {key}")

    def objects(self, key: str) -> list["_Obj"]:
        value = self.value(key)
        if not isinstance(value, list):
            raise DataError(f"{self.where}: {key!r} is not a list")
        out: list[_Obj] = []
        for i, item in enumerate(value):
            if not isinstance(item, dict):
                raise DataError(f"{self.where}: {key}[{i}] is not an object")
            out.append(_Obj(item, f"{self.where}: {key}[{i}]"))
        return out

    def integers(self, key: str) -> list[int]:
        value = self.value(key)
        if not isinstance(value, list):
            raise DataError(f"{self.where}: {key!r} is not a list")
        out: list[int] = []
        for i, item in enumerate(value):
            if isinstance(item, bool) or not isinstance(item, int):
                raise DataError(f"{self.where}: {key}[{i}] is not an integer")
            out.append(item)
        return out


# --- Norm statistics ----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NormStats:
    """Minimum, maximum and mean of Euclidean row norms."""

    count: int
    min: float
    max: float
    mean: float

    @property
    def max_deviation_from_unit(self) -> float:
        return max(abs(self.min - 1.0), abs(self.max - 1.0))

    def to_json(self) -> dict[str, JsonValue]:
        return {
            "count": self.count,
            "min": self.min,
            "max": self.max,
            "mean": self.mean,
        }

    @staticmethod
    def from_json(obj: _Obj) -> "NormStats":
        return NormStats(
            count=obj.integer("count"),
            min=obj.number("min"),
            max=obj.number("max"),
            mean=obj.number("mean"),
        )


class _NormAccumulator:
    def __init__(self) -> None:
        self._count = 0
        self._sum = 0.0
        self._min = math.inf
        self._max = -math.inf

    def add(self, norms: npt.NDArray[np.float64]) -> None:
        if norms.size == 0:
            return
        self._count += int(norms.size)
        self._sum += float(norms.sum())
        self._min = min(self._min, float(norms.min()))
        self._max = max(self._max, float(norms.max()))

    def stats(self) -> NormStats:
        if self._count == 0:
            raise DataError("no rows were seen, so there are no norms to report")
        return NormStats(self._count, self._min, self._max, self._sum / self._count)


def _row_norms(rows: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    squared: npt.NDArray[np.float64] = np.einsum("ij,ij->i", rows, rows)
    return np.sqrt(squared)


# --- Manifest -----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ShardRecord:
    """One corpus shard: a block of dataset rows with the query rows removed."""

    file: str
    dataset_row_start: int
    dataset_row_stop: int
    rows: int
    query_rows_removed: int
    data_sha256: str
    norms: NormStats

    def to_json(self) -> dict[str, JsonValue]:
        return {
            "file": self.file,
            "dataset_row_start": self.dataset_row_start,
            "dataset_row_stop": self.dataset_row_stop,
            "rows": self.rows,
            "query_rows_removed": self.query_rows_removed,
            "data_sha256": self.data_sha256,
            "norms_stored": self.norms.to_json(),
        }

    @staticmethod
    def from_json(obj: _Obj) -> "ShardRecord":
        return ShardRecord(
            file=obj.text("file"),
            dataset_row_start=obj.integer("dataset_row_start"),
            dataset_row_stop=obj.integer("dataset_row_stop"),
            rows=obj.integer("rows"),
            query_rows_removed=obj.integer("query_rows_removed"),
            data_sha256=obj.text("data_sha256"),
            norms=NormStats.from_json(obj.obj("norms_stored")),
        )


@dataclass(frozen=True, slots=True)
class Manifest:
    """The parts of ``data/shards/manifest.json`` that code depends on."""

    dataset_repo_id: str
    dataset_revision: str
    embedding_source_dtype: str
    rows: int
    dims: int
    corpus_rows: int
    n_queries: int
    query_rows_sha256: str
    query_vectors_sha256: str
    shards: tuple[ShardRecord, ...]
    norms_source_all: NormStats
    norms_stored_all: NormStats
    norms_stored_queries: NormStats
    norms_stored_corpus: NormStats


def load_manifest() -> Manifest:
    """Read and validate the manifest written by this module's CLI."""
    path = config.MANIFEST_PATH
    root = _Obj(read_json_object(path), str(path))
    version = root.integer("schema_version")
    if version != MANIFEST_SCHEMA_VERSION:
        raise DataError(
            f"{path}: schema_version is {version}, this code reads "
            f"{MANIFEST_SCHEMA_VERSION}"
        )
    dataset = root.obj("dataset")
    queries = root.obj("queries")
    norms = root.obj("norms")
    manifest = Manifest(
        dataset_repo_id=dataset.text("repo_id"),
        dataset_revision=dataset.text("revision"),
        embedding_source_dtype=dataset.text("embedding_source_dtype"),
        rows=root.integer("rows"),
        dims=root.integer("dims"),
        corpus_rows=root.integer("corpus_rows"),
        n_queries=queries.integer("count"),
        query_rows_sha256=queries.text("rows_sha256"),
        query_vectors_sha256=queries.text("vectors_sha256"),
        shards=tuple(ShardRecord.from_json(o) for o in root.objects("shards")),
        norms_source_all=NormStats.from_json(norms.obj("source_all_rows")),
        norms_stored_all=NormStats.from_json(norms.obj("stored_all_rows")),
        norms_stored_queries=NormStats.from_json(norms.obj("stored_queries")),
        norms_stored_corpus=NormStats.from_json(norms.obj("stored_corpus")),
    )
    expected: dict[str, str | int] = {
        "dataset repo": config.DATASET_REPO_ID,
        "dataset revision": config.DATASET_REVISION,
        "dims": config.DIMS,
        "queries": config.N_QUERIES,
    }
    found: dict[str, str | int] = {
        "dataset repo": manifest.dataset_repo_id,
        "dataset revision": manifest.dataset_revision,
        "dims": manifest.dims,
        "queries": manifest.n_queries,
    }
    if found != expected:
        raise DataError(f"{path}: expected {expected}, found {found}")
    return manifest


# --- Held-out query sample ----------------------------------------------------


def draw_query_rows() -> npt.NDArray[np.int64]:
    """Seeded sample of query rows from the first QUERY_POOL_ROWS dataset rows."""
    rng = np.random.default_rng(config.QUERY_SEED)
    rows = rng.choice(config.QUERY_POOL_ROWS, size=config.N_QUERIES, replace=False)
    return np.sort(rows).astype(np.int64)


def _sample_identity() -> dict[str, str | int]:
    return {
        "dataset_repo_id": config.DATASET_REPO_ID,
        "dataset_revision": config.DATASET_REVISION,
        "seed": config.QUERY_SEED,
        "pool_rows": config.QUERY_POOL_ROWS,
        "n_queries": config.N_QUERIES,
    }


def read_query_sample() -> npt.NDArray[np.int64]:
    """Read the recorded query rows; fail if they were drawn for another setup."""
    path = config.QUERY_SAMPLE_PATH
    obj = _Obj(read_json_object(path), str(path))
    expected = _sample_identity()
    found = {key: obj.value(key) for key in expected}
    if found != expected:
        raise DataError(
            f"{path}: recorded for {found}, but the configuration says {expected}. "
            "The query sample is never redrawn silently; delete the file "
            "deliberately to draw a new one."
        )
    rows = np.asarray(obj.integers("dataset_rows"), dtype=np.int64)
    in_range = rows.size > 0 and rows[0] >= 0 and rows[-1] < config.QUERY_POOL_ROWS
    increasing = bool(np.all(np.diff(rows) > 0))
    if rows.size != config.N_QUERIES or not in_range or not increasing:
        raise DataError(
            f"{path}: expected {config.N_QUERIES} strictly increasing rows in "
            f"[0, {config.QUERY_POOL_ROWS}), found {rows.size} rows"
        )
    return rows


def ensure_query_sample() -> npt.NDArray[np.int64]:
    """Return the recorded query rows, drawing and recording them on first use."""
    drawn = draw_query_rows()
    path = config.QUERY_SAMPLE_PATH
    if not path.exists():
        payload: dict[str, JsonValue] = {
            "description": (
                "Held-out queries: dataset rows removed from every corpus and "
                "used as queries by the offline study (Task 004, section 6)."
            ),
            **_sample_identity(),
            "generator": (
                "numpy.random.default_rng(seed).choice(pool_rows, n_queries, "
                "replace=False), sorted ascending"
            ),
            "numpy_version": np.__version__,
            "dataset_rows": [int(r) for r in drawn],
        }
        write_json_atomic(path, payload)
        print(f"query sample: drew {drawn.size:,} rows, recorded in {path}")
        return drawn
    recorded = read_query_sample()
    if not np.array_equal(recorded, drawn):
        print(
            f"note: numpy {np.__version__} no longer reproduces the sample in "
            f"{path} from its seed; the recorded rows are used.",
            file=sys.stderr,
        )
    return recorded


# --- Source files -------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SourceFile:
    """A parquet file of the dataset, as downloaded."""

    repo_path: str
    local_path: Path
    size_bytes: int
    sha256: str
    rows: int
    rows_used: int
    first_dataset_row: int

    def to_json(self) -> dict[str, JsonValue]:
        return {
            "path": self.repo_path,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "rows": self.rows,
            "rows_used": self.rows_used,
            "first_dataset_row": self.first_dataset_row,
        }


@dataclass(frozen=True, slots=True)
class SourceSchema:
    """Column names and types as found in the parquet files."""

    columns: tuple[tuple[str, str], ...]
    embedding_type: str
    embedding_value_type: str


def _file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def list_remote_parquet() -> list[RepoFile]:
    """Parquet files of the dataset at the pinned revision, in name order."""
    api = HfApi()
    try:
        entries = list(
            api.list_repo_tree(
                config.DATASET_REPO_ID,
                recursive=True,
                revision=config.DATASET_REVISION,
                repo_type="dataset",
            )
        )
    except OSError as e:  # HfHubHTTPError (bad revision, 4xx/5xx) is an OSError
        raise DataError(
            f"cannot list {config.DATASET_REPO_ID} at {config.DATASET_REVISION}: {e}"
        ) from e
    files = [entry for entry in entries if isinstance(entry, RepoFile)]
    parquet = sorted(
        (entry for entry in files if entry.path.endswith(".parquet")),
        key=lambda entry: entry.path,
    )
    if not parquet:
        raise DataError(
            f"{config.DATASET_REPO_ID}: expected *.parquet files, found "
            f"{sorted(f.path for f in files)}"
        )
    return parquet


def _download(entry: RepoFile) -> tuple[Path, str]:
    """Download one file (a no-op when present) and verify size and checksum."""
    try:
        result = hf_hub_download(
            config.DATASET_REPO_ID,
            entry.path,
            repo_type="dataset",
            revision=config.DATASET_REVISION,
            local_dir=config.HF_DIR,
        )
    except OSError as e:  # HTTP errors and "not on the Hub, not on disk"
        raise DataError(f"cannot download {entry.path}: {e}") from e
    if not isinstance(result, str):
        raise DataError(f"download of {entry.path} returned no local path")
    local = Path(result)
    size = local.stat().st_size
    if size != entry.size:
        raise DataError(
            f"{local}: expected {entry.size:,} bytes (repository), found {size:,}"
        )
    digest = _file_sha256(local)
    if entry.lfs is not None and digest != entry.lfs.sha256:
        raise DataError(
            f"{local}: expected sha256 {entry.lfs.sha256} (repository), found {digest}"
        )
    return local, digest


def _read_schema(path: Path) -> tuple[SourceSchema, int]:
    """Schema and row count of one parquet file; fails on a missing column."""
    parquet = pq.ParquetFile(path)
    schema = parquet.schema_arrow
    expected = (config.ID_COLUMN, config.EMBEDDING_COLUMN)
    missing = [name for name in expected if name not in schema.names]
    if missing:
        raise KeyError(
            f"{path}: missing columns {missing}; expected {list(expected)}, "
            f"found {schema.names}"
        )
    embedding = schema.field(config.EMBEDDING_COLUMN).type
    if not (pa.types.is_list(embedding) or pa.types.is_large_list(embedding)):
        raise DataError(
            f"{path}: column {config.EMBEDDING_COLUMN!r} should be a list of "
            f"floats, found {embedding}"
        )
    value_type = embedding.value_type
    if not pa.types.is_floating(value_type):
        raise DataError(
            f"{path}: column {config.EMBEDDING_COLUMN!r} should hold floats, "
            f"found {value_type}"
        )
    columns = tuple((name, str(schema.field(name).type)) for name in schema.names)
    found = SourceSchema(columns, str(embedding), str(value_type))
    return found, int(parquet.metadata.num_rows)


def fetch_sources(rows: int) -> tuple[list[SourceFile], SourceSchema, int]:
    """Download, in order, only the parquet files that cover the first ``rows``.

    Returns the files used, their common schema, and how many parquet files the
    repository holds in total.
    """
    remote = list_remote_parquet()
    sources: list[SourceFile] = []
    schema: SourceSchema | None = None
    covered = 0
    for entry in remote:
        if covered >= rows:
            break
        local, digest = _download(entry)
        file_schema, file_rows = _read_schema(local)
        if schema is None:
            schema = file_schema
        elif file_schema != schema:
            raise DataError(
                f"{local}: schema {file_schema} differs from the first file's {schema}"
            )
        used = min(file_rows, rows - covered)
        sources.append(
            SourceFile(
                repo_path=entry.path,
                local_path=local,
                size_bytes=entry.size,
                sha256=digest,
                rows=file_rows,
                rows_used=used,
                first_dataset_row=covered,
            )
        )
        covered += used
    if schema is None or covered < rows:
        raise DataError(
            f"{config.DATASET_REPO_ID}: {len(remote)} parquet files hold "
            f"{covered:,} rows, {rows:,} were requested"
        )
    return sources, schema, len(remote)


def _embedding_matrix(batch: pa.RecordBatch, first_row: int) -> npt.NDArray[np.float64]:
    """The embedding column of one batch as an (n, DIMS) float64 array."""
    column = batch.column(config.EMBEDDING_COLUMN)
    if not isinstance(column, pa.ListArray | pa.LargeListArray):
        raise DataError(
            f"column {config.EMBEDDING_COLUMN!r} should be a list array, found "
            f"{type(column).__name__}"
        )
    if column.null_count != 0:
        raise DataError(
            f"{column.null_count} null embeddings in the batch starting at "
            f"dataset row {first_row}"
        )
    lengths = np.asarray(column.value_lengths())
    wrong = np.flatnonzero(lengths != config.DIMS)
    if wrong.size != 0:
        row = int(wrong[0])
        raise DataError(
            f"dataset row {first_row + row}: expected {config.DIMS} values, "
            f"found {int(lengths[row])}"
        )
    flat = column.flatten()
    if flat.null_count != 0:
        raise DataError(
            f"{flat.null_count} null values inside embeddings in the batch "
            f"starting at dataset row {first_row}"
        )
    values = np.asarray(flat, dtype=np.float64)
    return values.reshape(len(column), config.DIMS)


def _iter_batches(
    sources: Sequence[SourceFile], batch_rows: int
) -> Iterator[tuple[int, list[str | None], npt.NDArray[np.float64]]]:
    """Yield (first dataset row, ids, float64 vectors) in dataset order."""
    for source in sources:
        parquet = pq.ParquetFile(source.local_path)
        first_row = source.first_dataset_row
        left = source.rows_used
        columns = [config.ID_COLUMN, config.EMBEDDING_COLUMN]
        for batch in parquet.iter_batches(batch_size=batch_rows, columns=columns):
            if left == 0:
                break
            piece = batch.slice(0, min(left, batch.num_rows))
            ids: list[str | None] = [
                None if value is None else str(value)
                for value in piece.column(config.ID_COLUMN).to_pylist()
            ]
            vectors = _embedding_matrix(piece, first_row)
            yield first_row, ids, vectors
            first_row += piece.num_rows
            left -= piece.num_rows
        if left != 0:
            raise DataError(
                f"{source.local_path}: {left:,} rows short of the "
                f"{source.rows_used:,} its footer promised"
            )


# --- Duplicate detection ------------------------------------------------------


class _DuplicateTracker:
    """Finds rows whose stored FP32 vector, or whose id, repeats an earlier row."""

    def __init__(self) -> None:
        self._first_row: dict[bytes, int] = {}
        self._groups: dict[int, list[int]] = {}
        self._ids: set[str] = set()
        self.duplicate_ids = 0
        self.null_ids = 0

    def add(
        self,
        first_row: int,
        ids: Sequence[str | None],
        stored: npt.NDArray[np.float32],
    ) -> None:
        for offset in range(stored.shape[0]):
            digest = hashlib.blake2b(stored[offset].tobytes(), digest_size=16).digest()
            row = first_row + offset
            earlier = self._first_row.setdefault(digest, row)
            if earlier != row:
                self._groups.setdefault(earlier, []).append(row)
        for identifier in ids:
            if identifier is None:
                self.null_ids += 1
            elif identifier in self._ids:
                self.duplicate_ids += 1
            else:
                self._ids.add(identifier)

    def summary(self, is_query: npt.NDArray[np.bool_]) -> dict[str, JsonValue]:
        duplicate_rows = sum(len(later) for later in self._groups.values())
        queries_hit = 0
        for first, later in self._groups.items():
            members = [first, *later]
            in_queries = [row for row in members if is_query[row]]
            if len(in_queries) < len(members):
                queries_hit += len(in_queries)
        examples: list[JsonValue] = [
            [first, *later]
            for first, later in sorted(self._groups.items())[:MAX_DUPLICATE_EXAMPLES]
        ]
        return {
            "duplicate_vector_rows": duplicate_rows,
            "duplicate_vector_groups": len(self._groups),
            "queries_with_duplicate_in_corpus": queries_hit,
            "duplicate_vector_examples": examples,
            "duplicate_ids": self.duplicate_ids,
            "null_ids": self.null_ids,
        }


# --- Shards -------------------------------------------------------------------


def shard_path(dataset_row_start: int) -> Path:
    return config.SHARDS_DIR / f"corpus_{dataset_row_start:07d}.npy"


def _open_shard(path: Path, rows: int) -> npt.NDArray[np.float32]:
    """Memory-map one shard read-only and check its dtype and shape."""
    if not path.exists():
        found = sorted(p.name for p in path.parent.glob("*.npy"))
        raise DataError(
            f"expected shard {path}, found {found}; create it with: {RUN_HINT}"
        )
    shard = np.lib.format.open_memmap(path, mode="r")
    expected_shape = (rows, config.DIMS)
    if shard.dtype != np.float32 or shard.shape != expected_shape:
        raise DataError(
            f"{path}: expected float32 {expected_shape}, found {shard.dtype} "
            f"{shard.shape}"
        )
    return shard


def data_sha256(array: npt.NDArray[np.float32] | npt.NDArray[np.int64]) -> str:
    """sha256 of the array's data bytes in C order (no .npy header)."""
    digest = hashlib.sha256()
    for start in range(0, array.shape[0], HASH_CHUNK_ROWS):
        chunk = np.ascontiguousarray(array[start : start + HASH_CHUNK_ROWS])
        digest.update(chunk.tobytes())
    return digest.hexdigest()


class _ShardSink:
    """Receives the corpus rows of one dataset block, in order.

    Writes a new shard through a temporary file, or, when the shard already
    exists, only hashes the incoming rows so the existing file can be verified
    against the source without being touched.
    """

    def __init__(self, block_start: int, block_stop: int, rows: int) -> None:
        self.block_start = block_start
        self.block_stop = block_stop
        self._rows = rows
        self._path = shard_path(block_start)
        self._tmp = self._path.with_name(self._path.name + ".tmp")
        self._hash = hashlib.sha256()
        self._norms = _NormAccumulator()
        self._cursor = 0
        self._out: np.memmap[tuple[int, int], np.dtype[np.float32]] | None = None
        if not self._path.exists():
            self._out = np.lib.format.open_memmap(
                self._tmp, mode="w+", dtype=np.float32, shape=(rows, config.DIMS)
            )

    def append(
        self, rows: npt.NDArray[np.float32], norms: npt.NDArray[np.float64]
    ) -> None:
        stop = self._cursor + rows.shape[0]
        if stop > self._rows:
            raise DataError(f"{self._path}: more rows arrived than the shard holds")
        if self._out is not None:
            self._out[self._cursor : stop] = rows
        self._hash.update(np.ascontiguousarray(rows).tobytes())
        self._norms.add(norms)
        self._cursor = stop

    def close(self) -> tuple[ShardRecord, str]:
        """Commit or verify the shard; returns its record and what was done."""
        if self._cursor != self._rows:
            raise DataError(
                f"{self._path}: expected {self._rows:,} rows, received {self._cursor:,}"
            )
        digest = self._hash.hexdigest()
        if self._out is None:
            existing = data_sha256(_open_shard(self._path, self._rows))
            if existing != digest:
                raise DataError(
                    f"{self._path}: the existing shard (sha256 {existing}) differs "
                    f"from the source (sha256 {digest}). Shards are never "
                    "overwritten; move the file away deliberately to rebuild it."
                )
            action = "verified"
        else:
            self._out.flush()
            self._out = None
            self._tmp.replace(self._path)
            action = "written"
        record = ShardRecord(
            file=self._path.name,
            dataset_row_start=self.block_start,
            dataset_row_stop=self.block_stop,
            rows=self._rows,
            query_rows_removed=(self.block_stop - self.block_start) - self._rows,
            data_sha256=digest,
            norms=self._norms.stats(),
        )
        return record, action


def _commit_array(
    path: Path, array: npt.NDArray[np.float32] | npt.NDArray[np.int64]
) -> str:
    """Save a small array once; on a rerun, require the same content."""
    digest = data_sha256(array)
    if path.exists():
        existing = np.load(path)
        same = (
            existing.dtype == array.dtype
            and existing.shape == array.shape
            and np.array_equal(existing, array)
        )
        if not same:
            raise DataError(
                f"{path}: the existing file differs from what the source and the "
                "query sample produce. It is never overwritten; move it away "
                "deliberately to rebuild it."
            )
        return digest
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as handle:
        np.save(handle, array)
    tmp.replace(path)
    return digest


# --- Materialise --------------------------------------------------------------


def _validate_rows(rows: int) -> None:
    ok = (
        config.QUERY_POOL_ROWS <= rows <= config.DATASET_ROWS
        and rows % config.SHARD_ROWS == 0
    )
    if not ok:
        raise DataError(
            f"--rows must be a multiple of {config.SHARD_ROWS:,} between "
            f"{config.QUERY_POOL_ROWS:,} (the rows the queries are drawn from) "
            f"and {config.DATASET_ROWS:,}; found {rows:,}. Smaller corpora are "
            "prefixes of the first shard and need no separate download."
        )


def corpus_row_count(nominal_rows: int, query_rows: npt.NDArray[np.int64]) -> int:
    """Rows in the corpus of nominal size N: the first N rows minus the queries."""
    return nominal_rows - int(np.searchsorted(query_rows, nominal_rows))


def materialise(rows: int, *, batch_rows: int = DEFAULT_BATCH_ROWS) -> Manifest:
    """Download what covers the first ``rows`` rows and write shards + manifest."""
    _validate_rows(rows)
    started = time.perf_counter()
    if config.MANIFEST_PATH.exists():
        existing = load_manifest()
        if existing.rows > rows:
            for record in existing.shards:
                _open_shard(config.SHARDS_DIR / record.file, record.rows)
            print(
                f"{config.SHARDS_DIR} already holds {existing.rows:,} rows, more "
                f"than the {rows:,} requested; nothing to do."
            )
            return existing

    query_rows = ensure_query_sample()
    is_query = np.zeros(rows, dtype=np.bool_)
    is_query[query_rows] = True

    sources, schema, files_in_repo = fetch_sources(rows)
    if schema.embedding_value_type != "double":
        print(
            f"note: the source stores {schema.embedding_value_type}, not the "
            "float64 the task document assumed; it is cast to float32 as found.",
            file=sys.stderr,
        )
    config.SHARDS_DIR.mkdir(parents=True, exist_ok=True)

    queries = np.empty((config.N_QUERIES, config.DIMS), dtype=np.float32)
    queries_filled = 0
    cast_changed = 0  # values the float64 -> float32 cast does not keep exactly
    norms_source = _NormAccumulator()
    norms_stored = _NormAccumulator()
    norms_queries = _NormAccumulator()
    norms_corpus = _NormAccumulator()
    duplicates = _DuplicateTracker()
    shards: list[ShardRecord] = []
    sink: _ShardSink | None = None

    for first_row, ids, values in _iter_batches(sources, batch_rows):
        n = values.shape[0]
        stored = values.astype(np.float32)
        if not (np.isfinite(values).all() and np.isfinite(stored).all()):
            bad = np.flatnonzero(~np.isfinite(stored).all(axis=1))
            raise DataError(
                f"dataset row {first_row + int(bad[0])}: non-finite value in the "
                "embedding (in the source, or after the float32 cast)"
            )
        cast_changed += int(np.count_nonzero(stored != values))
        stored_norms = _row_norms(stored.astype(np.float64))
        norms_source.add(_row_norms(values))
        norms_stored.add(stored_norms)
        duplicates.add(first_row, ids, stored)

        batch_is_query = is_query[first_row : first_row + n]
        if batch_is_query.any():
            slots = np.searchsorted(
                query_rows, first_row + np.flatnonzero(batch_is_query)
            )
            queries[slots] = stored[batch_is_query]
            queries_filled += int(slots.size)
            norms_queries.add(stored_norms[batch_is_query])

        position = 0
        while position < n:
            row = first_row + position
            if sink is None:
                block_start = (row // config.SHARD_ROWS) * config.SHARD_ROWS
                block_stop = block_start + config.SHARD_ROWS
                in_block = int(is_query[block_start:block_stop].sum())
                sink = _ShardSink(block_start, block_stop, config.SHARD_ROWS - in_block)
            take = min(n - position, sink.block_stop - row)
            keep = ~batch_is_query[position : position + take]
            sink.append(
                stored[position : position + take][keep],
                stored_norms[position : position + take][keep],
            )
            norms_corpus.add(stored_norms[position : position + take][keep])
            position += take
            if row + take == sink.block_stop:
                record, action = sink.close()
                shards.append(record)
                print(
                    f"shard {record.file}: dataset rows "
                    f"[{record.dataset_row_start:,}, {record.dataset_row_stop:,}), "
                    f"{record.rows:,} corpus rows, {action}"
                )
                sink = None

    if sink is not None or queries_filled != config.N_QUERIES:
        raise DataError(
            f"the source ended early: {queries_filled} of {config.N_QUERIES} "
            "queries found, or the last shard is incomplete"
        )

    rows_sha = _commit_array(config.SHARDS_DIR / QUERY_ROWS_FILE, query_rows)
    vectors_sha = _commit_array(config.SHARDS_DIR / QUERY_VECTORS_FILE, queries)

    corpus_rows = sum(record.rows for record in shards)
    corpora: list[JsonValue] = [
        {
            "nominal_rows": nominal,
            "rows": corpus_row_count(nominal, query_rows),
            "query_rows_removed": nominal - corpus_row_count(nominal, query_rows),
        }
        for nominal in config.OFFLINE_CORPUS_ROWS
        if nominal <= rows
    ]
    payload: dict[str, JsonValue] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset": {
            "repo_id": config.DATASET_REPO_ID,
            "revision": config.DATASET_REVISION,
            "parquet_files_in_repo": files_in_repo,
            "columns": dict(schema.columns),
            "embedding_column": config.EMBEDDING_COLUMN,
            "embedding_source_type": schema.embedding_type,
            "embedding_source_dtype": schema.embedding_value_type,
            "source_files": [source_file.to_json() for source_file in sources],
        },
        "rows": rows,
        "dims": config.DIMS,
        "stored_dtype": "float32",
        "shard_rows": config.SHARD_ROWS,
        "queries": {
            "count": config.N_QUERIES,
            "seed": config.QUERY_SEED,
            "pool_rows": config.QUERY_POOL_ROWS,
            "sample_record": str(
                config.QUERY_SAMPLE_PATH.relative_to(config.REPO_ROOT)
            ),
            "rows_file": QUERY_ROWS_FILE,
            "rows_sha256": rows_sha,
            "vectors_file": QUERY_VECTORS_FILE,
            "vectors_sha256": vectors_sha,
        },
        "corpus_rows": corpus_rows,
        "corpora": corpora,
        "shards": [record.to_json() for record in shards],
        "data_sha256_definition": (
            "sha256 of the array data in C order, little-endian, without the "
            ".npy header"
        ),
        "norms": {
            "definition": "Euclidean norm of each row, accumulated in float64",
            "source_all_rows": norms_source.stats().to_json(),
            "stored_all_rows": norms_stored.stats().to_json(),
            "stored_queries": norms_queries.stats().to_json(),
            "stored_corpus": norms_corpus.stats().to_json(),
        },
        "checks": {
            "non_finite_values": 0,
            "values_changed_by_float32_cast": cast_changed,
            **duplicates.summary(is_query),
        },
        "environment": {
            "python": platform.python_version(),
            "machine": platform.machine(),
            "numpy": np.__version__,
            "pyarrow": pa.__version__,
        },
        "wall_seconds_context_only": round(time.perf_counter() - started, 3),
    }
    write_json_atomic(config.MANIFEST_PATH, payload)
    return load_manifest()


# --- Readers used by later phases ---------------------------------------------


@dataclass(frozen=True, slots=True)
class Queries:
    """The held-out queries: their dataset rows and their FP32 vectors."""

    dataset_rows: npt.NDArray[np.int64]
    vectors: npt.NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class Corpus:
    """The corpus of one nominal size, as read-only memory-mapped shards.

    ``shards`` concatenated in order are the corpus; ``dataset_rows[i]`` is the
    dataset row of corpus row ``i``.
    """

    nominal_rows: int
    shards: tuple[npt.NDArray[np.float32], ...]
    dataset_rows: npt.NDArray[np.int64]

    @property
    def n_rows(self) -> int:
        return int(self.dataset_rows.size)


def load_queries(manifest: Manifest) -> Queries:
    """Load the query vectors and check them against the recorded sample."""
    rows_path = config.SHARDS_DIR / QUERY_ROWS_FILE
    vectors_path = config.SHARDS_DIR / QUERY_VECTORS_FILE
    for path in (rows_path, vectors_path):
        if not path.exists():
            found = sorted(p.name for p in config.SHARDS_DIR.glob("*.npy"))
            raise DataError(
                f"expected {path}, found {found}; create it with: {RUN_HINT}"
            )
    rows: npt.NDArray[np.int64] = np.load(rows_path)
    vectors: npt.NDArray[np.float32] = np.load(vectors_path)
    expected_shape = (config.N_QUERIES, config.DIMS)
    if vectors.dtype != np.float32 or vectors.shape != expected_shape:
        raise DataError(
            f"{vectors_path}: expected float32 {expected_shape}, found "
            f"{vectors.dtype} {vectors.shape}"
        )
    recorded = read_query_sample()
    if rows.dtype != np.int64 or not np.array_equal(rows, recorded):
        raise DataError(
            f"{rows_path} does not match the recorded sample "
            f"{config.QUERY_SAMPLE_PATH}; the shards were built for other queries"
        )
    if data_sha256(vectors) != manifest.query_vectors_sha256:
        raise DataError(f"{vectors_path} does not match the manifest's checksum")
    return Queries(dataset_rows=rows, vectors=vectors)


def load_corpus(nominal_rows: int, manifest: Manifest) -> Corpus:
    """Memory-map the corpus of nominal size N: the first N rows minus queries."""
    if not 1 <= nominal_rows <= manifest.rows:
        raise DataError(
            f"corpus of nominal size {nominal_rows:,} requested, but "
            f"{config.SHARDS_DIR} holds the first {manifest.rows:,} rows; run "
            f"analysis.data_real with a larger --rows"
        )
    query_rows = read_query_sample()
    shards: list[npt.NDArray[np.float32]] = []
    for record in manifest.shards:
        if record.dataset_row_start >= nominal_rows:
            break
        shard = _open_shard(config.SHARDS_DIR / record.file, record.rows)
        stop = min(record.dataset_row_stop, nominal_rows)
        used = corpus_row_count(stop, query_rows) - corpus_row_count(
            record.dataset_row_start, query_rows
        )
        shards.append(shard[:used])
    is_corpus = np.ones(nominal_rows, dtype=np.bool_)
    is_corpus[query_rows[query_rows < nominal_rows]] = False
    dataset_rows = np.flatnonzero(is_corpus).astype(np.int64)
    if sum(shard.shape[0] for shard in shards) != dataset_rows.size:
        raise DataError(
            f"{config.MANIFEST_PATH}: the shards do not add up to the "
            f"{dataset_rows.size:,} corpus rows of nominal size {nominal_rows:,}"
        )
    return Corpus(nominal_rows, tuple(shards), dataset_rows)


# --- CLI ----------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m analysis.data_real",
        description=(
            "Download the first ROWS rows of the real embedding dataset, cast "
            "them to float32 and write memory-mappable shards, the held-out "
            "queries and a manifest under data/shards/."
        ),
    )
    parser.add_argument(
        "--rows",
        type=int,
        required=True,
        help=(
            f"dataset rows to materialise: a multiple of {config.SHARD_ROWS} "
            f"between {config.QUERY_POOL_ROWS} and {config.DATASET_ROWS}"
        ),
    )
    return parser


def _print_summary(manifest: Manifest) -> None:
    payload = _Obj(read_json_object(config.MANIFEST_PATH), str(config.MANIFEST_PATH))
    dataset = payload.obj("dataset")
    checks = payload.obj("checks")
    files = dataset.objects("source_files")
    total_bytes = sum(f.integer("size_bytes") for f in files)
    print(f"dataset revision : {manifest.dataset_revision}")
    print(
        f"source files     : {len(files)} of "
        f"{dataset.integer('parquet_files_in_repo')} ({total_bytes:,} bytes)"
    )
    for f in files:
        print(
            f"  {f.text('path')}: {f.integer('rows'):,} rows, "
            f"{f.integer('rows_used'):,} used"
        )
    print(f"source columns   : {dataset.value('columns')}")
    print(f"source dtype     : {dataset.text('embedding_source_type')}")
    print(f"rows on disk     : {manifest.rows:,} as float32 x {manifest.dims}")
    print(
        f"  queries {manifest.n_queries:,} + corpus {manifest.corpus_rows:,} in "
        f"{len(manifest.shards)} shard(s)"
    )
    for corpus in payload.objects("corpora"):
        print(
            f"  nominal {corpus.integer('nominal_rows'):>9,}: "
            f"{corpus.integer('rows'):,} corpus rows "
            f"({corpus.integer('query_rows_removed')} query rows removed)"
        )
    for label, stats in (
        ("source, all rows", manifest.norms_source_all),
        ("stored, all rows", manifest.norms_stored_all),
        ("stored, queries ", manifest.norms_stored_queries),
        ("stored, corpus  ", manifest.norms_stored_corpus),
    ):
        print(
            f"norms {label}: min {stats.min:.12f}  max {stats.max:.12f}  "
            f"mean {stats.mean:.12f}"
        )
    print(f"non-finite values: {checks.integer('non_finite_values')}")
    changed = checks.integer("values_changed_by_float32_cast")
    print(
        f"float32 cast     : {changed:,} of {manifest.rows * manifest.dims:,} values "
        f"changed ({'lossless' if changed == 0 else 'LOSSY'})"
    )
    print(
        f"duplicate vectors: {checks.integer('duplicate_vector_rows')} rows in "
        f"{checks.integer('duplicate_vector_groups')} groups; "
        f"{checks.integer('queries_with_duplicate_in_corpus')} queries have an "
        "identical vector in the corpus"
    )
    print(
        f"duplicate ids    : {checks.integer('duplicate_ids')} "
        f"(null ids: {checks.integer('null_ids')})"
    )
    print(f"manifest         : {config.MANIFEST_PATH}")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rows: int = args.rows
    started = time.perf_counter()
    try:
        manifest = materialise(rows)
        _print_summary(manifest)
    except KeyError as e:
        print(f"error: {e.args[0]}", file=sys.stderr)
        return 1
    except DataError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    elapsed = time.perf_counter() - started
    print(f"wall time        : {elapsed:.1f} s (context only, not a benchmark)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
