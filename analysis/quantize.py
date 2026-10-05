"""Reference implementation of the 8-bit error-bounded code (spec v2, section 22).

For dimension d with centre mu_d and absolute error bound eps: bin width
delta = 2 * eps, code k = round_half_even((x - mu) / delta) saturated to
[-127, 127]. A saturated element is an exception: its row, dimension and
residual x - (mu + k * delta) go to a side list, and adding q_d * residual to
the row's coarse score removes that element's error exactly.

The C++ encoder (include/quantize.h, Task 005) must reproduce these codes bit
for bit; ``write_golden`` writes the sample it is checked against.

Two options exist for the offline study only and are not what the GPU runs:
``code_limit`` (other code widths, for the bit ladder) and ``dim_scale`` (a
per-dimension bin width, the variant the predictions file says is reported).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from . import config

CODE_LIMIT = 127
CHUNK_ROWS = 8192
SIDE_ROWS_PER_GROUP = 4096
GOLDEN_ROWS = 64


@dataclass(frozen=True, slots=True)
class CorpusStats:
    """Per-dimension centre and the scales the eps grid is built from."""

    centre: npt.NDArray[np.float32]  # per-dimension mean, accumulated in float64
    sigma: npt.NDArray[np.float32]  # per-dimension standard deviation
    pooled_sigma: float  # sqrt of the mean per-dimension variance
    max_abs_residual: float  # largest |x - centre| over the corpus
    max_abs_scaled_residual: float  # largest |x - centre| / sigma_d


@dataclass(frozen=True, slots=True)
class Sz8Code:
    codes: npt.NDArray[np.int8] | npt.NDArray[np.int16]  # (N, DIMS), candidate-major
    centre: npt.NDArray[np.float32]
    eps: float
    delta: float  # float32 value of 2 * eps, as used by the encoder
    side_rows: npt.NDArray[np.int64]  # saturated elements, row-major order
    side_dims: npt.NDArray[np.int64]
    side_residual: npt.NDArray[np.float32]
    # Per-dimension multiplier of the bin width; None for the primary code,
    # whose bin width is the single value ``delta``.
    dim_scale: npt.NDArray[np.float32] | None = None

    @property
    def exception_elements(self) -> int:
        return int(self.side_rows.size)

    @property
    def exception_rows(self) -> int:
        return int(np.unique(self.side_rows).size)


def corpus_stats(shards: Sequence[npt.NDArray[np.float32]]) -> CorpusStats:
    """Centre, standard deviations and largest residuals of a corpus."""
    n = sum(int(s.shape[0]) for s in shards)
    if n == 0:
        raise ValueError("empty corpus")
    total = np.zeros(config.DIMS, dtype=np.float64)
    total_sq = np.zeros(config.DIMS, dtype=np.float64)
    for shard in shards:
        for start in range(0, shard.shape[0], CHUNK_ROWS):
            wide = np.asarray(shard[start : start + CHUNK_ROWS], dtype=np.float64)
            total += wide.sum(axis=0)
            total_sq += np.square(wide).sum(axis=0)
    mean = total / n
    variance = np.maximum(total_sq / n - np.square(mean), 0.0)
    centre = mean.astype(np.float32)
    sigma = np.sqrt(variance).astype(np.float32)
    if not (sigma > 0).all():
        raise ValueError("a dimension has zero variance; it cannot be scaled")
    max_abs = 0.0
    max_scaled = 0.0
    for shard in shards:
        for start in range(0, shard.shape[0], CHUNK_ROWS):
            chunk = np.asarray(shard[start : start + CHUNK_ROWS], dtype=np.float32)
            residual = np.abs(chunk - centre)
            max_abs = max(max_abs, float(residual.max()))
            max_scaled = max(max_scaled, float((residual / sigma).max()))
    return CorpusStats(
        centre, sigma, float(np.sqrt(variance.mean())), max_abs, max_scaled
    )


def eps_for_clip(
    clip_multiple: float, stats: CorpusStats, limit: int = CODE_LIMIT
) -> float:
    """eps whose code range of +-limit bins reaches clip_multiple * sigma."""
    return clip_multiple * stats.pooled_sigma / (2.0 * limit)


def eps_range_fitted(stats: CorpusStats) -> float:
    """Smallest eps of this form with no saturated element."""
    return stats.max_abs_residual / (2.0 * CODE_LIMIT)


def encode(
    shards: Sequence[npt.NDArray[np.float32]],
    centre: npt.NDArray[np.float32],
    eps: float,
    code_limit: int = CODE_LIMIT,
    dim_scale: npt.NDArray[np.float32] | None = None,
) -> Sz8Code:
    """Encode a corpus. All arithmetic is float32, as in the C++ encoder.

    ``code_limit`` is 127 for the 8-bit code; other values (7 for 4 bits,
    32767 for 16 bits) exist for the offline bit ladder only. With
    ``dim_scale`` the bin width of dimension d is 2 * eps * dim_scale[d].
    """
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, found {eps}")
    delta = np.float32(2.0 * eps)
    width: np.float32 | npt.NDArray[np.float32] = (
        delta if dim_scale is None else (delta * dim_scale).astype(np.float32)
    )
    n = sum(int(s.shape[0]) for s in shards)
    code_dtype = np.int8 if code_limit <= CODE_LIMIT else np.int16
    codes = np.empty((n, config.DIMS), dtype=code_dtype)
    rows: list[npt.NDArray[np.int64]] = []
    dims: list[npt.NDArray[np.int64]] = []
    residuals: list[npt.NDArray[np.float32]] = []
    offset = 0
    limit = np.float32(code_limit)
    for shard in shards:
        for start in range(0, shard.shape[0], CHUNK_ROWS):
            chunk = np.asarray(shard[start : start + CHUNK_ROWS], dtype=np.float32)
            k = np.rint((chunk - centre) / width)  # round half to even
            clipped = np.clip(k, -limit, limit)
            r, d = np.nonzero(k != clipped)
            if r.size:
                width_d = width[d] if isinstance(width, np.ndarray) else width
                rebuilt = centre[d] + clipped[r, d] * width_d
                rows.append(r.astype(np.int64) + offset)
                dims.append(d.astype(np.int64))
                residuals.append((chunk[r, d] - rebuilt).astype(np.float32))
            codes[offset : offset + chunk.shape[0]] = clipped.astype(code_dtype)
            offset += chunk.shape[0]
    empty_i = np.empty(0, dtype=np.int64)
    return Sz8Code(
        codes=codes,
        centre=centre,
        eps=float(eps),
        delta=float(delta),
        side_rows=np.concatenate(rows) if rows else empty_i,
        side_dims=np.concatenate(dims) if dims else empty_i,
        side_residual=(
            np.concatenate(residuals) if residuals else np.empty(0, dtype=np.float32)
        ),
        dim_scale=dim_scale,
    )


def score_bound(
    code: Sz8Code, queries: npt.NDArray[np.float32]
) -> npt.NDArray[np.float64]:
    """Per-query bound on |coarse - exact|: eps * sum_d |q_d| * scale_d."""
    weights = np.abs(queries.astype(np.float64))
    if code.dim_scale is not None:
        weights = weights * code.dim_scale.astype(np.float64)
    bound: npt.NDArray[np.float64] = code.eps * weights.sum(axis=1)
    return bound


def coarse_scores(
    code: Sz8Code, queries: npt.NDArray[np.float32]
) -> npt.NDArray[np.float64]:
    """Coarse (n_queries, N) scores, evaluated in float64.

    This is the mathematical value of c0 + sum_d (delta * q_d) * k_d plus the
    side-list corrections. The device computes the same expression in float32;
    its rounding is covered by the validation tolerance, not by eps.
    """
    q = np.ascontiguousarray(queries, dtype=np.float64)
    c0 = q @ code.centre.astype(np.float64)
    n = code.codes.shape[0]
    scores = np.empty((q.shape[0], n), dtype=np.float64)
    if code.dim_scale is None:
        for start in range(0, n, CHUNK_ROWS):
            wide = code.codes[start : start + CHUNK_ROWS].astype(np.float64)
            scores[:, start : start + CHUNK_ROWS] = code.delta * (q @ wide.T)
    else:
        prescaled = q * (code.delta * code.dim_scale.astype(np.float64))
        for start in range(0, n, CHUNK_ROWS):
            wide = code.codes[start : start + CHUNK_ROWS].astype(np.float64)
            scores[:, start : start + CHUNK_ROWS] = prescaled @ wide.T
    scores += c0[:, None]
    if code.side_rows.size:
        # side_rows is ascending, so each row's entries are one contiguous run.
        rows, first = np.unique(code.side_rows, return_index=True)
        ends = np.append(first[1:], code.side_rows.size)
        for a in range(0, rows.size, SIDE_ROWS_PER_GROUP):
            b = min(a + SIDE_ROWS_PER_GROUP, rows.size)
            lo, hi = int(first[a]), int(ends[b - 1])
            correction = q[:, code.side_dims[lo:hi]] * code.side_residual[lo:hi].astype(
                np.float64
            )
            scores[:, rows[a:b]] += np.add.reduceat(correction, first[a:b] - lo, axis=1)
    return scores


def sign_code(
    shards: Sequence[npt.NDArray[np.float32]], centre: npt.NDArray[np.float32]
) -> Sz8Code:
    """One bit per dimension: the sign of x - centre, scaled by the mean |x - centre|.

    It has no error bound; ``eps`` is set to infinity so no certificate is
    ever claimed for it.
    """
    n = sum(int(s.shape[0]) for s in shards)
    codes = np.empty((n, config.DIMS), dtype=np.int8)
    total_abs = 0.0
    offset = 0
    for shard in shards:
        for start in range(0, shard.shape[0], CHUNK_ROWS):
            chunk = np.asarray(shard[start : start + CHUNK_ROWS], dtype=np.float32)
            residual = chunk - centre
            total_abs += float(np.abs(residual, dtype=np.float64).sum())
            codes[offset : offset + chunk.shape[0]] = np.where(residual >= 0, 1, -1)
            offset += chunk.shape[0]
    empty_i = np.empty(0, dtype=np.int64)
    return Sz8Code(
        codes=codes,
        centre=centre,
        eps=float("inf"),
        delta=total_abs / (n * config.DIMS),
        side_rows=empty_i,
        side_dims=empty_i,
        side_residual=np.empty(0, dtype=np.float32),
    )


def check_golden(
    path: Path, shards: Sequence[npt.NDArray[np.float32]], code: Sz8Code
) -> None:
    """Raise if an existing golden sample is not what this encoding produces."""
    first = np.asarray(shards[0][:GOLDEN_ROWS], dtype=np.float32)
    with np.load(path) as saved:
        same = (
            np.array_equal(saved["vectors"], first)
            and np.array_equal(saved["codes"], code.codes[:GOLDEN_ROWS])
            and np.array_equal(saved["centre"], code.centre)
            and float(saved["eps"]) == code.eps
        )
    if not same:
        raise ValueError(
            f"{path} does not match the codes this run produces. The file is the "
            "reference the C++ encoder is checked against; it is not overwritten. "
            "Find out which of the two is stale before going on."
        )


def write_golden(
    path: Path, shards: Sequence[npt.NDArray[np.float32]], code: Sz8Code
) -> None:
    """Write the first rows, their codes and the code's parameters for Task 005."""
    first = np.asarray(shards[0][:GOLDEN_ROWS], dtype=np.float32)
    in_sample = code.side_rows < GOLDEN_ROWS
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        vectors=first,
        codes=code.codes[:GOLDEN_ROWS],
        centre=code.centre,
        eps=np.float64(code.eps),
        delta=np.float32(code.delta),
        side_rows=code.side_rows[in_sample],
        side_dims=code.side_dims[in_sample],
        side_residual=code.side_residual[in_sample],
    )
