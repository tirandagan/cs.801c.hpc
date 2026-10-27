---
experiment: 001_device_selection
status: planned            # planned → applied → rolled-back
created: 2026-10-27
baseline_commit: f574f18
applied: pending           # date, filled in when the change is applied
applied_commits: pending   # hash(es) of the experiment commits, filled in at apply time
---

# Rollback Plan: selection on the GPU (Task 011, WP-B)

<!--
This file reverses the change Task 011's work package B makes. It exists before any code changes.
WARNINGS:
- Results files are never touched: the C1 files are the baseline and stay as they are.
- main.cpp, kernels.h, gpu_warp.cu (one accessor) and the Makefile revert together.
- The change is additive (new arms in a new file), so the revert also removes the arms' rows from
  any later job's order files; it never edits a results file that already has them.
-->

## Hypothesis

Adding three arms that select on the GPU (`two_stage_gpu`, `two_stage_gpu_res`, `gpu_warp_topk`, in
a new `src/two_stage_gpu.cu`) leaves every arm C1 measured unchanged: re-measured in job C4, each
C1 point stays inside the band of `baseline_summary.csv`. The new arms' own hypothesis is H11 of
Task 011 and is judged separately.

## Change Inventory

| File | What changes | Operation type |
|---|---|---|
| `src/two_stage_gpu.cu` | new: correction, radix-select, compaction and rescore kernels; `DeviceSelector`; `run_two_stage_gpu()`, `run_gpu_warp_topk()` | kernel code (new arms only) |
| `include/kernels.h` | new job structs, telemetry sink, two declarations; `WarpScanner::device_scores()` | interface |
| `src/gpu_warp.cu` | one accessor, `WarpScanner::device_scores()`; no kernel change | interface |
| `src/main.cpp` | three `Impl` values, flags, dispatch, validate cases, the telemetry file | harness |
| `Makefile` | `src/two_stage_gpu.cu` added to `SRC_CU` under the shared `$(NVCCFLAGS)` | build |
| `jobs/c4_select_sweep.sbatch`, `jobs/c4_order_{a,b}.txt` | new | job |
| `analysis/config.py`, `load_results.py`, `gpu_keys.py`, `make_results_tex.py` | the three names, the telemetry reader, keys | analysis |

Untouched: `src/two_stage.cpp`, both `gpu_warp` kernels, every other arm, the results schema.

## Baseline Snapshot

- Commit `f574f18`, job 1203713, node g011 (`gpu-h100sxm`), two runs in shuffled orders
  (`results/2026-10-15_211139_c1a_h100.csv`, `…_c1b_h100.csv`), 30 timed repetitions per point per
  run after one warmup, seed 42, flags of the Makefile at that commit (`-O3 -std=c++17 -arch=sm_90
  -lineinfo -Xcompiler -Wall,-Wextra,-march=sapphirerapids,-fopenmp`), CUDA 12.8.
- Points: `gpu_warp` fp32 and int8 at N ∈ {10^2, 10^3, 10^4, 10^5, 3×10^5, 10^6, 3×10^6};
  `cpu_simd_omp` fp32 and int8 at 1 and 16 threads at the same N; `two_stage` at 10^6 with W ∈ {12,
  38, 101, 1,000, 10,000, 100,000} and at 3×10^6 with W ∈ {12, 38, 101}.
- Every timed row of these arms: `baseline.csv` (3,060 rows). Per run and point, the median, the
  95% order-statistic interval, the minimum and the band: `baseline_summary.csv`. Both are written
  by `make_baseline.py` from the C1 files and nothing else.
- Quantity judged: `kernel1_ms` for `gpu_warp`, `total_ms` for `two_stage` and `cpu_simd_omp`.

## Revert Procedure

1. Preconditions: `git cat-file -e f574f18^{commit}`; `git status --short -- src include Makefile
   jobs analysis` shows no uncommitted change of anyone's.
2. If the change is a set of commits on top of the baseline: `git revert --no-edit <applied_commits>`,
   newest first. These files revert together: `main.cpp`, `kernels.h`, `gpu_warp.cu`, `Makefile`.
3. If a single file must be restored: `git restore --source=f574f18 -- <file>`, for the files of the
   inventory only, then remove `src/two_stage_gpu.cu` and the C4 job files with `git rm`.
4. Never `git checkout .`, `git reset --hard`, or anything under `results/`.

## Re-Validation Procedure

1. `make clean && make ARCH=sm_90` on the login node: zero warnings.
2. 👤 The validate job: `--validate` passes for every arm, `compute-sanitizer` clean.
3. 👤 Job C4 re-measures the C1 points it lists (`gpu_warp` and `two_stage` at N ≥ 10^4).
   **Within noise**, per point and per run: the C4 median lies in
   [0.95 × min(C1a, C1b median), 1.05 × max(C1a, C1b median)], the `band_lo_ms` and `band_hi_ms`
   columns of `baseline_summary.csv`. A point outside its band is explained (node, clocks, host
   state) before any new number is read. For `two_stage` at 10^6 with W = 38 and W = 100,000 the band
   is wide, because C1's two runs disagree there (see `notes.md`).

## Warnings

- The band is generous where C1's runs disagree; at those two points the comparison says little.
- `cpu_simd_omp` is not in C4, so its rows are baseline context, not re-validated.
- A C4 on another node than g011 can move every band; the node is recorded and named.
