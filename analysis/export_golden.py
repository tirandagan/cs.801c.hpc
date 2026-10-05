"""Export a golden code sample as the flat binary the C++ encoder check reads.

The reference encoder (``quantize.py``) writes its golden samples as ``.npz``
archives. The C++ side (``include/quantize.h``, ``bin/vecsim --golden``) parses
no ``.npz``, so this module rewrites one sample as a little-endian binary with
a 40-byte header:

    char[8]  magic "SZ8GOLD1"       uint32  version (1)      uint32  rows
    uint32   dims                   uint32  side_count       float64 eps
    float32  delta                  uint32  reserved (0)
    float32  centre[dims]           float32 vectors[rows * dims]
    int8     codes[rows * dims]     uint32  side_rows[side_count]
    uint32   side_dims[side_count]  float32 side_residual[side_count]

The sample carries its own centre: it was computed from the whole corpus the
sample was cut from, so it cannot be recomputed from the sample's rows.

Before writing, the sample is re-encoded with the reference encoder and must
reproduce its stored codes and side list; a stale or damaged archive is
refused instead of exported.

Run from the repository root:

    uv run --project analysis python -m analysis.export_golden
"""

import argparse
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from . import config, quantize

MAGIC = b"SZ8GOLD1"
VERSION = 1
HEADER = struct.Struct("<8sIIIIdfI")  # 40 bytes, no padding
DEFAULT_INPUT = config.OFFLINE_RESULTS_DIR / "golden_codes_cliprange.npz"

EXPECTED_ARRAYS = (
    "vectors", "codes", "centre", "eps", "delta",
    "side_rows", "side_dims", "side_residual",
)  # fmt: skip


@dataclass(frozen=True, slots=True)
class GoldenSample:
    vectors: npt.NDArray[np.float32]  # (rows, DIMS)
    codes: npt.NDArray[np.int8]  # (rows, DIMS)
    centre: npt.NDArray[np.float32]  # (DIMS,)
    eps: float
    delta: np.float32
    side_rows: npt.NDArray[np.int64]
    side_dims: npt.NDArray[np.int64]
    side_residual: npt.NDArray[np.float32]


def load_sample(path: Path) -> GoldenSample:
    """Read a golden archive, failing on a missing array or a wrong shape."""
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist; Task 004 writes it")
    with np.load(path) as archive:
        found = tuple(sorted(archive.files))
        missing = [name for name in EXPECTED_ARRAYS if name not in found]
        if missing:
            raise KeyError(
                f"{path}: expected arrays {sorted(EXPECTED_ARRAYS)}, "
                f"found {list(found)}"
            )
        raw_codes = np.asarray(archive["codes"])
        if raw_codes.dtype != np.int8:
            raise ValueError(f"{path}: codes are {raw_codes.dtype}, expected int8")
        sample = GoldenSample(
            vectors=np.ascontiguousarray(archive["vectors"], dtype=np.float32),
            codes=np.ascontiguousarray(raw_codes, dtype=np.int8),
            centre=np.ascontiguousarray(archive["centre"], dtype=np.float32),
            eps=float(archive["eps"]),
            delta=np.float32(archive["delta"]),
            side_rows=np.ascontiguousarray(archive["side_rows"], dtype=np.int64),
            side_dims=np.ascontiguousarray(archive["side_dims"], dtype=np.int64),
            side_residual=np.ascontiguousarray(
                archive["side_residual"], dtype=np.float32
            ),
        )
    rows = sample.vectors.shape[0]
    if rows == 0 or sample.vectors.shape != (rows, config.DIMS):
        raise ValueError(f"{path}: vectors have shape {sample.vectors.shape}")
    if sample.codes.shape != (rows, config.DIMS):
        raise ValueError(f"{path}: codes have shape {sample.codes.shape}")
    if sample.centre.shape != (config.DIMS,):
        raise ValueError(f"{path}: centre has shape {sample.centre.shape}")
    side = sample.side_rows.shape
    if sample.side_dims.shape != side or sample.side_residual.shape != side:
        raise ValueError(f"{path}: the three side-list arrays differ in length")
    return sample


def check_against_reference(sample: GoldenSample, path: Path) -> None:
    """Re-encode the vectors; the archive must agree with the encoder."""
    code = quantize.encode([sample.vectors], sample.centre, sample.eps)
    if np.float32(code.delta) != sample.delta:
        raise ValueError(f"{path}: stored delta {sample.delta} is not float32(2 * eps)")
    if not np.array_equal(code.codes, sample.codes):
        raise ValueError(f"{path}: stored codes differ from the reference encoder")
    if not (
        np.array_equal(code.side_rows, sample.side_rows)
        and np.array_equal(code.side_dims, sample.side_dims)
        and np.array_equal(code.side_residual, sample.side_residual)
    ):
        raise ValueError(f"{path}: stored side list differs from the reference encoder")


def to_bytes(sample: GoldenSample) -> bytes:
    """Serialize a sample in the layout of the module docstring."""
    rows = int(sample.vectors.shape[0])
    side_count = int(sample.side_rows.size)
    limit = np.iinfo(np.uint32).max
    if side_count and (
        int(sample.side_rows.max()) > limit or int(sample.side_dims.max()) > limit
    ):
        raise ValueError("a side-list index does not fit in 32 bits")
    header = HEADER.pack(
        MAGIC,
        VERSION,
        rows,
        config.DIMS,
        side_count,
        sample.eps,
        float(sample.delta),
        0,
    )
    parts = (
        header,
        sample.centre.astype("<f4").tobytes(),
        sample.vectors.astype("<f4").tobytes(),
        sample.codes.astype("i1").tobytes(),
        sample.side_rows.astype("<u4").tobytes(),
        sample.side_dims.astype("<u4").tobytes(),
        sample.side_residual.astype("<f4").tobytes(),
    )
    return b"".join(parts)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--input", type=Path, default=DEFAULT_INPUT, help="golden .npz archive"
    )
    parser.add_argument(
        "--output", type=Path, help="binary to write (default: the input with .bin)"
    )
    args = parser.parse_args(argv)
    source: Path = args.input
    given: Path | None = args.output
    target = source.with_suffix(".bin") if given is None else given
    if target.exists():
        raise FileExistsError(
            f"{target} exists; results are not overwritten. Move it aside to rerun."
        )
    sample = load_sample(source)
    check_against_reference(sample, source)
    payload = to_bytes(sample)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    print(
        f"wrote {target}: {sample.vectors.shape[0]} rows, eps={sample.eps!r}, "
        f"delta={float(sample.delta)!r}, {sample.side_rows.size} exceptions, "
        f"{len(payload)} bytes"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
