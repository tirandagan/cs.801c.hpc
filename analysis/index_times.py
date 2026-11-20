"""H8 (c): what job C3 or C3b measured, summarised per index and search effort.

The summaries are those the predictions file registers (section 9, 2026-10-27):
the median over all timed searches of an effort, its 95% interval from
resampling whole queries, the 99th percentile over queries of each query's own
median, and the minimum. Beside them, from the same job's untimed pass, the
queries whose top K misses a neighbour under H8's tie rule.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np

from . import config
from .analyze import median_interval_over_clusters
from .load_results import IndexTiming

NS_PER_MS: Final = 1e6
FAMILY_LABELS: Final = {"hnsw": "efSearch", "ivf": "nprobe"}


@dataclass(frozen=True, slots=True)
class EffortTime:
    family: str  # "hnsw" or "ivf"
    effort: int  # efSearch or nprobe
    passes: int
    searches: int
    median_ms: float
    lower_ms: float
    upper_ms: float
    min_ms: float
    p99_query_ms: float  # over queries, of each query's median across its passes
    miss_queries: int
    queries: int
    recall: float  # mean over queries of hits / K, under H8's tie rule
    vectors_read: float  # median over queries of the vectors scored, centroids included

    @property
    def miss_share(self) -> float:
        return self.miss_queries / self.queries


def effort_times(run: IndexTiming) -> list[EffortTime]:
    """Every (family, effort) of the run, in family then effort order."""
    times = run.times
    accuracy = run.accuracy
    found: list[EffortTime] = []
    for family in ("hnsw", "ivf"):
        timed = times[times["family"] == family]
        for effort in sorted(int(e) for e in timed["effort"].unique()):
            rows = timed[timed["effort"] == effort]
            ms = rows["search_ns"].to_numpy(dtype=np.float64) / NS_PER_MS
            query = rows["query"].to_numpy(dtype=np.int64)
            lower, upper = median_interval_over_clusters(ms, query)
            per_query = (
                rows.groupby("query")["search_ns"].median().to_numpy(dtype=np.float64)
            )
            scored = accuracy[
                (accuracy["family"] == family) & (accuracy["effort"] == effort)
            ]
            hits = scored["tol_hits"].to_numpy(dtype=np.int64)
            read = scored["ndis"].to_numpy(dtype=np.float64) + scored[
                "coarse_ndis"
            ].to_numpy(dtype=np.float64)
            found.append(
                EffortTime(
                    family=family,
                    effort=effort,
                    passes=int(rows["rep"].nunique()),
                    searches=int(ms.size),
                    median_ms=float(np.median(ms)),
                    lower_ms=lower,
                    upper_ms=upper,
                    min_ms=float(ms.min()),
                    p99_query_ms=float(np.percentile(per_query, 99)) / NS_PER_MS,
                    miss_queries=int((hits < config.TOP_K).sum()),
                    queries=int(hits.size),
                    recall=float(hits.mean()) / config.TOP_K,
                    vectors_read=float(np.median(read)),
                )
            )
    return found


def matched_effort(
    efforts: Sequence[EffortTime], family: str, reference_ms: float
) -> EffortTime | None:
    """The largest effort of a family whose median time does not exceed the
    reference (H8 (c)); None when even the smallest is slower."""
    within = [e for e in efforts if e.family == family and e.median_ms <= reference_ms]
    return max(within, key=lambda e: e.effort) if within else None


def null_call_us(run: IndexTiming) -> float:
    """Median of the null calls: what the call itself costs, in microseconds."""
    return float(np.median(run.null_calls["null_ns"].to_numpy(dtype=np.float64))) / 1e3
