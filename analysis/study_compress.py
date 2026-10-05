"""H5: what does the rest of the SZ pipeline add beyond fixed-rate 8-bit codes?

The 8-bit code is the quantization stage of the SZ pipeline with the
per-dimension centre as its predictor. This study measures what prediction and
entropy coding could still remove, on the codes at the chosen eps:

  * Shannon entropy of the codes under three predictors (predictions file, H5):
    none beyond the centre, the previous dimension, the previous row; and, as
    an unregistered extra, with one code table per dimension;
  * bitshuffle + zstd on the codes, the lossless stage FZ-GPU-style pipelines
    use, on the codes as stored and with the sign folded into the low bit, both
    in 8,192-element blocks (what the bitshuffle library does) and as one
    transposition of the whole sample;
  * zstd on the raw FP32 values, with and without a byte shuffle, as the
    lossless control;
  * lag-1 autocorrelation of the centred values along dimensions and along
    rows, the mechanism that decides whether a previous-value predictor helps.

Output: results/offline/compress_rows<N>[_<tag>].csv, one row per measured
quantity. The files without a tag were written before the block-wise shuffle
existed; their whole-sample rows put the eight bit planes megabytes apart,
beyond the reach of zstd level 3, so their level-3 ratio near 1.0 says nothing
about the data. The "_r2" files supersede them and repeat every earlier row.
Compression timings are not recorded: a laptop's throughput is not a result.
"""

import argparse
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
import pandas as pd
import zstandard

from . import config, quantize
from .data_real import load_corpus, load_manifest

ZSTD_LEVELS = (3, 19)
# Rows used for the zstd measurements (entropy and autocorrelation use every row).
ZSTD_ROWS = 20_000
CHUNK_ROWS = 8192
# A difference of two codes lies in [-2 * CODE_LIMIT, 2 * CODE_LIMIT].
SYMBOL_OFFSET = 2 * quantize.CODE_LIMIT
SYMBOL_BINS = 2 * SYMBOL_OFFSET + 1
REGISTERED_PREDICTORS = ("centre_only", "previous_dimension", "previous_row")


def entropy_bits(counts: npt.NDArray[np.int64]) -> float:
    """Entropy in bits per symbol of a histogram."""
    used = counts[counts > 0].astype(np.float64)
    p = used / used.sum()
    return float(-(p * np.log2(p)).sum())


def _histogram(symbols: npt.NDArray[np.int16]) -> npt.NDArray[np.int64]:
    counts = np.bincount(symbols.ravel() + SYMBOL_OFFSET, minlength=SYMBOL_BINS)
    return counts.astype(np.int64)


def predictor_entropies(codes: npt.NDArray[np.int8]) -> dict[str, float]:
    """Bits per element under each predictor, from histograms over every row.

    The three registered predictors use one pooled code table. The fourth
    entry, ``per_dimension_tables``, is the mean entropy with a separate table
    for each dimension: what a coder conditioned on the dimension could reach.
    """
    pooled = {name: np.zeros(SYMBOL_BINS, np.int64) for name in REGISTERED_PREDICTORS}
    per_dim = np.zeros(config.DIMS * SYMBOL_BINS, dtype=np.int64)
    dim_base = np.arange(config.DIMS, dtype=np.int64) * SYMBOL_BINS + SYMBOL_OFFSET
    last_row: npt.NDArray[np.int16] | None = None
    for start in range(0, codes.shape[0], CHUNK_ROWS):
        wide = codes[start : start + CHUNK_ROWS].astype(np.int16)
        pooled["centre_only"] += _histogram(wide)
        by_dim = wide.copy()
        by_dim[:, 1:] -= wide[:, :-1]
        pooled["previous_dimension"] += _histogram(by_dim)
        by_row = wide.copy()
        by_row[1:] -= wide[:-1]
        if last_row is not None:
            by_row[0] -= last_row
        pooled["previous_row"] += _histogram(by_row)
        per_dim += np.bincount((wide + dim_base).ravel(), minlength=per_dim.size)
        last_row = wide[-1].copy()
    entropies = {name: entropy_bits(counts) for name, counts in pooled.items()}
    tables = per_dim.reshape(config.DIMS, SYMBOL_BINS)
    entropies["per_dimension_tables"] = float(
        np.mean([entropy_bits(table) for table in tables])
    )
    return entropies


def zigzag(codes: npt.NDArray[np.int8]) -> npt.NDArray[np.uint8]:
    """Fold the sign into the low bit, so a small magnitude has zero high bits."""
    wide = codes.astype(np.int16)
    return ((wide << 1) ^ (wide >> 15)).astype(np.uint8)


BITSHUFFLE_BLOCK: Final = 8192  # elements per block, the bitshuffle library's default


def bitshuffle_blocks(codes: npt.NDArray[np.int8] | npt.NDArray[np.uint8]) -> bytes:
    """Bit-transpose each block of BITSHUFFLE_BLOCK elements on its own.

    Within a block, bit b of every element is stored together. A trailing
    partial block is left as it is, as the library does for leftover bytes.
    """
    flat = np.ascontiguousarray(codes).view(np.uint8).ravel()
    whole = flat.size - flat.size % BITSHUFFLE_BLOCK
    bits = np.unpackbits(flat[:whole]).reshape(-1, BITSHUFFLE_BLOCK, 8)
    planes = np.packbits(bits.transpose(0, 2, 1).copy())
    return planes.tobytes() + flat[whole:].tobytes()


def bitshuffle(codes: npt.NDArray[np.int8] | npt.NDArray[np.uint8]) -> bytes:
    """Group bit b of every element of the whole sample together."""
    flat = np.ascontiguousarray(codes).view(np.uint8).ravel()
    bits = np.unpackbits(flat).reshape(-1, 8)
    return np.packbits(bits.T.copy()).tobytes()


def byteshuffle(values: npt.NDArray[np.float32]) -> bytes:
    """Group byte b of every FP32 value together."""
    raw = np.ascontiguousarray(values).view(np.uint8).reshape(-1, 4)
    return raw.T.copy().tobytes()


def zstd_ratio(data: bytes, level: int) -> float:
    return len(data) / len(zstandard.ZstdCompressor(level=level).compress(data))


def lag1(
    shards: Sequence[npt.NDArray[np.float32]], centre: npt.NDArray[np.float32]
) -> tuple[float, float]:
    """Lag-1 autocorrelation of x - centre along dimensions and along rows."""
    sums = np.zeros(5, dtype=np.float64)  # sum_ab dims, sum_ab rows, sum_sq, n_d, n_r
    previous: npt.NDArray[np.float64] | None = None
    wide_centre = centre.astype(np.float64)
    for shard in shards:
        for start in range(0, shard.shape[0], CHUNK_ROWS):
            chunk = (
                np.asarray(shard[start : start + CHUNK_ROWS], dtype=np.float64)
                - wide_centre
            )
            sums[0] += float((chunk[:, 1:] * chunk[:, :-1]).sum())
            sums[3] += chunk.shape[0] * (chunk.shape[1] - 1)
            rows = chunk if previous is None else np.vstack([previous, chunk])
            sums[1] += float((rows[1:] * rows[:-1]).sum())
            sums[4] += (rows.shape[0] - 1) * rows.shape[1]
            sums[2] += float(np.square(chunk).sum())
            previous = chunk[-1:]
    n = sum(int(s.shape[0]) for s in shards) * config.DIMS
    variance = sums[2] / n
    return sums[0] / sums[3] / variance, sums[1] / sums[4] / variance


def run(nominal_rows: int, eps: float, label: str) -> pd.DataFrame:
    corpus = load_corpus(nominal_rows, load_manifest())
    stats = quantize.corpus_stats(corpus.shards)
    code = quantize.encode(corpus.shards, stats.centre, eps)
    if code.codes.dtype != np.int8:
        raise TypeError(f"expected int8 codes, found {code.codes.dtype}")
    codes: npt.NDArray[np.int8] = code.codes.astype(np.int8, copy=False)
    rows: list[dict[str, float | int | str]] = []

    def add(quantity: str, value: float, unit: str, note: str) -> None:
        rows.append(
            {
                "nominal_rows": nominal_rows,
                "corpus_rows": corpus.n_rows,
                "label": label,
                "eps": eps,
                "quantity": quantity,
                "value": value,
                "unit": unit,
                "note": note,
            }
        )

    entropies = predictor_entropies(codes)
    for name in REGISTERED_PREDICTORS:
        add(
            f"entropy_{name}",
            entropies[name],
            "bits per element",
            "pooled histogram, all rows",
        )
    best = min(entropies[name] for name in REGISTERED_PREDICTORS)
    add("entropy_best", best, "bits per element", "smallest of the three predictors")
    add("entropy_gain_over_8bit", 8.0 / best, "ratio", "H5 refuted at 1.3 or more")
    per_dim_bits = entropies["per_dimension_tables"]
    add(
        "entropy_per_dimension_tables",
        per_dim_bits,
        "bits per element",
        "one table per dimension, all rows; not a registered predictor",
    )
    add(
        "entropy_gain_per_dimension_tables",
        8.0 / per_dim_bits,
        "ratio",
        "reported, no threshold",
    )
    add("ratio_vs_fp32_at_entropy", 32.0 / best, "ratio", "bound for ideal coding")
    add("ratio_vs_fp32_fixed_rate", 4.0, "ratio", "the 8-bit code as stored")
    add(
        "exception_element_rate",
        code.exception_elements / (corpus.n_rows * config.DIMS),
        "fraction",
        "elements kept in the side list",
    )

    sample_codes = codes[:ZSTD_ROWS]
    sample_folded = zigzag(sample_codes)
    sample_fp32 = np.asarray(corpus.shards[0][:ZSTD_ROWS], dtype=np.float32)
    note = f"first {sample_codes.shape[0]:,} rows"
    for level in ZSTD_LEVELS:
        add(
            f"zstd{level}_codes",
            zstd_ratio(sample_codes.tobytes(), level),
            "ratio over 8-bit codes",
            note,
        )
        add(
            f"bitshuffle_zstd{level}_codes",
            zstd_ratio(bitshuffle(sample_codes), level),
            "ratio over 8-bit codes",
            note + "; whole-sample transposition; H5 refuted at 1.3 or more",
        )
        add(
            f"zigzag_bitshuffle_zstd{level}_codes",
            zstd_ratio(bitshuffle(sample_folded), level),
            "ratio over 8-bit codes",
            note + "; sign folded into the low bit; H5 refuted at 1.3 or more",
        )
        blocks = f"; {BITSHUFFLE_BLOCK:,}-element blocks; H5 refuted at 1.3 or more"
        add(
            f"bitshuffle_block_zstd{level}_codes",
            zstd_ratio(bitshuffle_blocks(sample_codes), level),
            "ratio over 8-bit codes",
            note + blocks,
        )
        add(
            f"zigzag_bitshuffle_block_zstd{level}_codes",
            zstd_ratio(bitshuffle_blocks(sample_folded), level),
            "ratio over 8-bit codes",
            note + "; sign folded into the low bit" + blocks,
        )
        add(
            f"zstd{level}_fp32",
            zstd_ratio(sample_fp32.tobytes(), level),
            "ratio over FP32",
            note + "; lossless control",
        )
        add(
            f"byteshuffle_zstd{level}_fp32",
            zstd_ratio(byteshuffle(sample_fp32), level),
            "ratio over FP32",
            note + "; lossless control",
        )

    along_dims, along_rows = lag1(corpus.shards, stats.centre)
    add("lag1_autocorr_dimensions", along_dims, "correlation", "x - centre, all rows")
    add("lag1_autocorr_rows", along_rows, "correlation", "x - centre, all rows")
    add(
        "previous_value_residual_variance_ratio",
        2.0 * (1.0 - along_dims),
        "ratio",
        "var(x_d - x_(d-1)) / var(x), from the dimension autocorrelation",
    )
    if not math.isfinite(best):
        raise ValueError("non-finite entropy")
    return pd.DataFrame(rows)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, required=True, help="nominal corpus rows")
    parser.add_argument("--eps", type=float, required=True, help="the chosen eps")
    parser.add_argument("--label", default="chosen")
    parser.add_argument("--tag", default="", help="suffix of the output file name")
    args = parser.parse_args(argv)
    rows: int = args.rows
    eps: float = args.eps
    label: str = args.label
    tag: str = args.tag
    suffix = f"_{tag}" if tag else ""
    config.OFFLINE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = Path(config.OFFLINE_RESULTS_DIR / f"compress_rows{rows:07d}{suffix}.csv")
    if out.exists():
        raise FileExistsError(
            f"{out} exists; results are not overwritten. Move it aside to rerun."
        )
    table = run(rows, eps, label)
    table.to_csv(out, index=False)
    print(table[["quantity", "value", "unit", "note"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
