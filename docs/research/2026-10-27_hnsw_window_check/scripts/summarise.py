"""Tables for the charts and numbers.tex for the text, from recorded files only.

Inputs:
  ../data/{effort,window,misses}_rows1000000.csv, ../data/meta_rows1000000.json
      written by measure.py (the HNSW follow-up)
  ../data/{time,effort_ext}_rows1000000.csv, ../data/time_meta_rows1000000.json
      written by time_hnsw.py (laptop search times, one thread)
  results/offline/window_rows1000000_chosen_summary.csv
      the offline study's certified window (8-bit code, global range, K = 10)
  results/2026-10-15_211139_c1a_h100.csv
      job C1 on one H100 (gpu_warp, two_stage, cpu_simd_omp at N = 10^6)

Outputs (overwritten, they are derived): ../data/summary_*.csv and ../data/numbers.tex

From the repository root:
    PYTHONPATH=. uv run --project analysis python \
        docs/research/2026-10-27_hnsw_window_check/scripts/summarise.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.analyze import summarize

ROOT = Path(__file__).resolve().parents[4]
DATA = Path(__file__).resolve().parent.parent / "data"
ROWS = 1_000_000
TAG = f"rows{ROWS:07d}"
K = 10
DEFAULT_EF = 40
CERT = ROOT / "results/offline/window_rows1000000_chosen_summary.csv"
C1 = ROOT / "results/2026-10-15_211139_c1a_h100.csv"
VEC_BYTES_FP32 = 1536 * 4
VEC_BYTES_INT8 = 1536


def grp(n: float) -> str:
    """An integer with LaTeX thousands separators."""
    return f"{int(round(n)):,}".replace(",", "{,}")


def main() -> None:
    meta = json.loads((DATA / f"meta_{TAG}.json").read_text())
    nq = int(meta["queries"])
    n_corpus = int(meta["corpus_rows"])
    effort = pd.read_csv(DATA / f"effort_{TAG}.csv")
    window = pd.read_csv(DATA / f"window_{TAG}.csv")
    misses = pd.read_csv(DATA / f"misses_{TAG}.csv")

    # Effort sweep: HNSW's own top 10.
    e = effort.groupby("ef_search").agg(
        miss_queries=("tol_hits", lambda h: int((h < K).sum())),
        recall=("tol_hits", lambda h: float(h.mean()) / K),
        reads_median=("ndis", "median"),
    ).reset_index()
    e["miss_pct"] = 100.0 * e.miss_queries / nq
    e["reads_pct"] = 100.0 * e.reads_median / n_corpus
    e.to_csv(DATA / "summary_effort.csv", index=False)

    # Window test.
    w = window.groupby(["ef_search", "window"]).agg(
        ef_effective=("ef_effective", "first"),
        miss_queries=("tol_hits", lambda h: int((h < K).sum())),
        recall=("tol_hits", lambda h: float(h.mean()) / K),
        same_as_own=("same_as_own_top10", "sum"),
        reads_median=("ndis", "median"),
    ).reset_index()
    w["miss_pct"] = 100.0 * w.miss_queries / nq
    w.to_csv(DATA / "summary_window.csv", index=False)

    # Missed rows: how far the search must go, and their exact ranks.
    total = len(misses)
    found = misses[misses.ef_found > 0]
    ladder = sorted(found.ef_found.unique())
    cdf = pd.DataFrame(
        {
            "ef_search": [DEFAULT_EF, *ladder],
            "found_pct": [0.0, *[100.0 * (found.ef_found <= x).sum() / total for x in ladder]],
        }
    )
    cdf.to_csv(DATA / "summary_found.csv", index=False)
    rank = misses.groupby("rank").size().reindex(range(1, K + 1), fill_value=0)
    rank.rename("count").reset_index().to_csv(DATA / "summary_rank.csv", index=False)

    def found_by(pct: float) -> int:
        need = int(np.ceil(pct / 100.0 * total))
        return int(np.sort(found.ef_found.to_numpy())[need - 1])

    hardest = found.sort_values("ef_found").iloc[-1] if len(found) else None

    # Certified window of the 8-bit code (offline study).
    c = pd.read_csv(CERT)
    c = c[(c.family == "global") & (c.bits == 8) & (c.k == K)].iloc[0]

    # GPU and CPU times at N = 10^6, job C1.
    t = pd.read_csv(C1)
    t = t[t.n == 1_000_000].copy()
    t["resident"] = t.kernel1_ms + t.kernel2_ms + t.d2h_ms
    t["device"] = t.kernel1_ms + t.kernel2_ms + t.d2h_ms + t.h2d2_ms + t.rescore_ms + t.d2h2_ms

    def med(impl: str, fmt: str, col: str, **eq: int) -> float:
        sel = t[(t.impl == impl) & (t.format == fmt)]
        for key, val in eq.items():
            sel = sel[sel[key] == val]
        if len(sel) != 30:
            raise ValueError(f"{impl} {fmt} {eq}: {len(sel)} reps, expected 30")
        return float(sel[col].median())

    cpu_fp = med("cpu_simd_omp", "fp32", "total_ms", threads=16)
    cpu_i8 = med("cpu_simd_omp", "int8", "total_ms", threads=16)
    gpu_fp = med("gpu_warp", "fp32", "resident")
    gpu_i8 = med("gpu_warp", "int8", "resident")
    gpu_fp_stream = med("gpu_warp", "fp32", "total_ms")
    ts_total = med("two_stage", "int8", "total_ms", window_w=101)
    ts_device = med("two_stage", "int8", "device", window_w=101)
    ts_select = med("two_stage", "int8", "select_ms", window_w=101)
    bars = pd.DataFrame(
        {
            "label": ["CPU FP32 scan", "CPU 8-bit scan", "GPU FP32 scan",
                      "GPU 8-bit scan", "GPU 8-bit + window"],
            "ms": [cpu_fp, cpu_i8, gpu_fp, gpu_i8, ts_total],
        }
    )

    # Laptop search times: the median over repetitions for each query, then
    # the median over queries with its order-statistic interval, and the p99.
    tmeta = json.loads((DATA / f"time_meta_{TAG}.json").read_text())
    if tmeta["graph_sha256"] != meta["graph_sha256"]:
        raise ValueError("the timed index is not the index measure.py measured")
    ext = pd.read_csv(DATA / f"effort_ext_{TAG}.csv")
    same = ext.merge(effort, on=["ef_search", "query"], suffixes=("", "_m"))
    if len(same) != len(effort) or (same.tol_hits != same.tol_hits_m).any():
        raise ValueError("the timed index's accuracy differs from measure.py's")
    times = pd.read_csv(DATA / f"time_{TAG}.csv")
    per_query = times.groupby(["ef_search", "query"]).search_ns.median().reset_index()
    trows = []
    for ef, block in per_query.groupby("ef_search"):
        ms = block.search_ns.to_numpy(dtype=np.float64) / 1e6
        s = summarize(ms)
        acc = ext[ext.ef_search == ef]
        trows.append(
            {
                "ef_search": int(ef),
                "ms_median": s.median,
                "ms_lo": s.lower,
                "ms_hi": s.upper,
                "ms_p99": float(np.sort(ms)[int(np.ceil(0.99 * ms.size)) - 1]),
                "ms_min": s.minimum,
                "reps": int(tmeta["reps"][str(int(ef))]),
                "miss_queries": int((acc.tol_hits < K).sum()),
                "miss_pct": 100.0 * float((acc.tol_hits < K).sum()) / nq,
                "reads_median": float(acc.ndis.median()),
            }
        )
    tsum = pd.DataFrame(trows)
    tsum.to_csv(DATA / "summary_time.csv", index=False)
    # Rows 0-1 CPU, 2-4 GPU, 5-6 HNSW on the laptop: the chart colours by row.
    hnsw_bars = [
        {"label": f"HNSW at efSearch {ef}", "ms": float(tsum[tsum.ef_search == ef].ms_median.iloc[0])}
        for ef in (DEFAULT_EF, 640)
    ]
    pd.concat([bars, pd.DataFrame(hnsw_bars)]).to_csv(DATA / "summary_gpu.csv", index=False)

    def largest_within(limit_ms: float) -> pd.Series:
        ok = tsum[tsum.ms_median <= limit_ms]
        return ok.sort_values("ef_search").iloc[-1]

    def at(frame: pd.DataFrame, **eq: int) -> pd.Series:
        sel = frame
        for key, val in eq.items():
            sel = sel[sel[key] == val]
        return sel.iloc[0]

    d = at(e, ef_search=DEFAULT_EF)
    top = at(e, ef_search=int(e.ef_search.max()))
    w31 = at(w, ef_search=DEFAULT_EF, window=31)
    w101 = at(w, ef_search=DEFAULT_EF, window=101)
    w31b = at(w, ef_search=160, window=31)
    w101b = at(w, ef_search=160, window=101)
    hnsw_mb = d.reads_median * VEC_BYTES_FP32 / 1e6
    scan_gb = 1_000_000 * VEC_BYTES_INT8 / 1e9
    fp_gb = 1_000_000 * VEC_BYTES_FP32 / 1e9

    macros = {
        "Ncorpus": grp(n_corpus),
        "Nq": grp(nq),
        "missDefault": grp(d.miss_queries),
        "missDefaultPct": f"{d.miss_pct:.1f}",
        "recallDefault": f"{d.recall:.3f}",
        "readsDefault": grp(d.reads_median),
        "readsDefaultPct": f"{d.reads_pct:.2f}",
        "efMax": grp(top.ef_search),
        "missMax": grp(top.miss_queries),
        "missMaxPct": f"{top.miss_pct:.1f}",
        "recallMax": f"{top.recall:.4f}",
        "readsMax": grp(top.reads_median),
        "winSameThirtyOne": grp(w31.same_as_own),
        "missWinThirtyOne": grp(w31.miss_queries),
        "missWinHundredOne": grp(w101.miss_queries),
        "missWinHundredOnePct": f"{w101.miss_pct:.1f}",
        "winSameHundredOne": grp(w101.same_as_own),
        "missWinThirtyOneHi": grp(w31b.miss_queries),
        "missWinHundredOneHi": grp(w101b.miss_queries),
        "winSameHundredOneHi": grp(w101b.same_as_own),
        "missEfHi": grp(at(e, ef_search=160).miss_queries),
        "missedRows": grp(total),
        "missedQueries": grp(misses["query"].nunique()),
        "missedRankOne": grp(rank.loc[1]),
        "missedRankTen": grp(rank.loc[K]),
        "marginMedian": f"{misses.margin_above_s10.median():.4f}",
        "marginMax": f"{misses.margin_above_s10.max():.3f}",
        "inDegMissed": grp(misses.in_degree.median()),
        "inDegAll": grp(meta["in_degree_median"]),
        "unreachMissed": grp(int((misses.reachable == 0).sum())),
        "unreachAll": grp(meta["unreachable_from_entry"]),
        "neverFound": grp(int((misses.ef_found < 0).sum())),
        "efHalf": grp(found_by(50)),
        "efNinetyFive": grp(found_by(95)),
        "efAll": grp(hardest.ef_found if hardest is not None else 0),
        "readsAll": grp(hardest.ndis_at_found if hardest is not None else 0),
        "readsAllPct": f"{100.0 * hardest.ndis_at_found / n_corpus:.0f}" if hardest is not None else "0",
        "wcertMedian": grp(c.w_cert_median),
        "wcertMax": grp(c.w_cert_max),
        "wneededMax": grp(c.w_needed_max),
        "certOk": grp(round(c.cert_ok_rate * nq)),
        "coarseRecall": f"{c.recall_r1:.3f}",
        "tCpuFp": f"{cpu_fp:.1f}",
        "tCpuInt": f"{cpu_i8:.1f}",
        "tGpuFp": f"{gpu_fp:.2f}",
        "tGpuInt": f"{gpu_i8:.2f}",
        "tGpuFpStream": f"{gpu_fp_stream:.0f}",
        "tTwoStage": f"{ts_total:.1f}",
        "tTwoStageDevice": f"{ts_device:.2f}",
        "tSelect": f"{ts_select:.1f}",
        "speedupFp": f"{cpu_fp / gpu_fp:.1f}",
        "speedupInt": f"{cpu_i8 / gpu_i8:.1f}",
        "hnswMB": f"{hnsw_mb:.1f}",
        "scanGB": f"{scan_gb:.2f}",
        "fpGB": f"{fp_gb:.2f}",
        "readRatio": grp(1_000_000 / d.reads_median),
        "buildSeconds": grp(meta["build_seconds_context_only"]),
    }
    t40 = at(tsum, ef_search=DEFAULT_EF)
    t640 = at(tsum, ef_search=640)
    ttop = tsum.sort_values("ef_search").iloc[-1]
    match = largest_within(gpu_fp)
    match_ts = largest_within(ts_total)
    macros.update(
        {
            "laptopCpu": str(tmeta["cpu"]),
            "tHnswDefault": f"{t40.ms_median:.3f}",
            "tHnswDefaultLo": f"{t40.ms_lo:.3f}",
            "tHnswDefaultHi": f"{t40.ms_hi:.3f}",
            "tHnswDefaultPnn": f"{t40.ms_p99:.3f}",
            "tHnswSixForty": f"{t640.ms_median:.2f}",
            "efTop": grp(ttop.ef_search),
            "tHnswTop": f"{ttop.ms_median:.1f}",
            "topOverGpu": f"{ttop.ms_median / gpu_fp:.0f}",
            "hnswMBSixForty": f"{t640.reads_median * VEC_BYTES_FP32 / 1e6:.0f}",
            "hnswMBTop": f"{ttop.reads_median * VEC_BYTES_FP32 / 1e6:.0f}",
            "missTop": grp(ttop.miss_queries),
            "missTopPct": f"{ttop.miss_pct:.1f}",
            "readsTop": grp(ttop.reads_median),
            "gpuOverHnsw": f"{gpu_fp / t40.ms_median:.0f}",
            "efMatch": grp(match.ef_search),
            "tMatch": f"{match.ms_median:.2f}",
            "missMatch": grp(match.miss_queries),
            "missMatchPct": f"{match.miss_pct:.1f}",
            "efMatchTs": grp(match_ts.ef_search),
            "tMatchTs": f"{match_ts.ms_median:.1f}",
            "missMatchTsPct": f"{match_ts.miss_pct:.1f}",
            "ciPct": f"{np.ceil(100.0 * float(((tsum.ms_hi - tsum.ms_lo) / 2 / tsum.ms_median).max())):.0f}",
            "timeReps": grp(tmeta["reps"][str(DEFAULT_EF)]),
            "timeRepsTop": grp(tmeta["reps"][str(int(ttop.ef_search))]),
            "loadBefore": f"{tmeta['load_average_before'][0]:.1f}",
            "loadAfter": f"{tmeta['load_average_after'][0]:.1f}",
        }
    )
    lines = ["% Generated by scripts/summarise.py from recorded files. Do not edit."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    (DATA / "numbers.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
