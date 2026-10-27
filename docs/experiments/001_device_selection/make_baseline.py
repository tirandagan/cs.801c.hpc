"""Experiment 001's baseline, extracted from job C1's two results files.

Writes, beside this script (refuses to overwrite):
  baseline.csv          every timed row of the arms C4 re-measures, as C1 wrote them,
                        plus the file each row came from
  baseline_summary.csv  per run (c1a, c1b) and point: median, 95% order-statistic
                        interval, minimum, repetitions; and the "within noise" band

Run from the repository root:
  PYTHONPATH=. uv run --project analysis python docs/experiments/001_device_selection/make_baseline.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from analysis.analyze import summarize

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[2] / "results"
C1_FILES = ("2026-10-15_211139_c1a_h100.csv", "2026-10-15_211139_c1b_h100.csv")
ARMS = ("gpu_warp", "two_stage", "cpu_simd_omp")
KEYS = ["impl", "format", "threads", "n", "window_w"]
NOISE = 0.05  # rollback.md: within 5% of the C1 run medians, per point

# The quantity each arm is judged on after the change.
CRITERION = {"gpu_warp": "kernel1_ms", "two_stage": "total_ms", "cpu_simd_omp": "total_ms"}


def main() -> None:
    out_rows = HERE / "baseline.csv"
    out_summary = HERE / "baseline_summary.csv"
    for path in (out_rows, out_summary):
        if path.exists():
            raise FileExistsError(f"{path} exists; the baseline is written once")

    frames = []
    for name in C1_FILES:
        frame = pd.read_csv(RESULTS / name)
        frame = frame[frame["impl"].isin(ARMS)].copy()
        frame["source_file"] = name
        frames.append(frame)
    rows = pd.concat(frames, ignore_index=True)
    commits = sorted(rows["git_commit"].unique())
    if commits != ["f574f18"]:
        raise ValueError(f"expected C1's commit f574f18, found {commits}")
    rows.to_csv(out_rows, index=False)

    records = []
    for key, block in rows.groupby(KEYS + ["source_file"], sort=True):
        impl = str(key[0])
        quantity = CRITERION[impl]
        values = block[quantity].to_numpy(dtype=np.float64)
        s = summarize(values)
        records.append(
            {
                **dict(zip(KEYS + ["source_file"], key, strict=True)),
                "quantity": quantity,
                "reps": s.count,
                "median_ms": s.median,
                "lo_ms": s.lower,
                "hi_ms": s.upper,
                "min_ms": s.minimum,
            }
        )
    summary = pd.DataFrame.from_records(records)
    bands = summary.groupby(KEYS)["median_ms"].agg(["min", "max"]).reset_index()
    bands["band_lo_ms"] = bands["min"] * (1.0 - NOISE)
    bands["band_hi_ms"] = bands["max"] * (1.0 + NOISE)
    summary = summary.merge(bands[KEYS + ["band_lo_ms", "band_hi_ms"]], on=KEYS)
    summary.to_csv(out_summary, index=False, float_format="%.6f")
    print(f"{len(rows)} rows, {summary.groupby(KEYS).ngroups} points -> {HERE.name}/")


if __name__ == "__main__":
    main()
