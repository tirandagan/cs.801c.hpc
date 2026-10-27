# HNSW window check (2026-10-27)

The question: was the midterm's HNSW comparison (H8) unfair because the scan rescored a window of
31 candidates while HNSW was judged on its own top 10? Answer: no. FAISS's `IndexHNSWFlat` already
scores every vector it visits exactly, so rescoring its top 31 returned the same top 10 for all
1,000 queries at 10⁶ rows. The neighbours it misses were never visited, and a wider window only
helps by widening the search itself (it is the same setting as `efSearch`).

- `hnsw_window_check.tex` / `.pdf`: the write-up, for a reader new to the project. Every number
  is a macro from `data/numbers.tex`; every chart reads `data/summary_*.csv`.
- `scripts/measure.py`: one HNSW build over the 10⁶ corpus (build A of `analysis/study_ann.py`, same
  parameters and tie rule) and three measurements: the effort sweep, the window test, and the
  rank, margin, in-degree, reachability and efSearch needed for every missed neighbour. Writes
  `data/{effort,window,misses}_rows1000000.csv` and `data/meta_rows1000000.json`, never overwriting.
- `scripts/time_hnsw.py`: the same build (graph hash checked), then per-query search time on one
  laptop thread at efSearch 10 to 5,120: an untimed pass that also records accuracy, then 30 timed
  passes up to 640 and 10 above, one row per timed search. Writes `data/time_rows1000000.csv`,
  `data/effort_ext_rows1000000.csv` and `data/time_meta_rows1000000.json`.
- `scripts/summarise.py`: the chart tables and `numbers.tex`, from those files, the offline study's
  certified-window summary and the C1 H100 file `results/2026-10-15_211139_c1a_h100.csv`. Run
  with `PYTHONPATH=.` from the repository root.

This is not the registered H8 run (Task 008 Phase 3), and nothing here is a `\result` key in the
paper. The HNSW build is deterministic, so Phase 3's build A should reproduce the effort numbers.

HNSW times are from one core of the author's Apple M5 Pro laptop and the scan times from the
JARVIS H100 node, so the comparison spans two machines. Median per-query time on one core: 0.170 ms
at efSearch 40 (41.1% of queries wrong), 1.90 ms at 640 (10.5% wrong, about the 2.02 ms of the GPU
FP32 scan), 23.8 ms at 5,120 (1.8% wrong). These are not paper numbers: Task 009 times HNSW on the
JARVIS node for the paper.

What it found that the paper and talk still say otherwise: the missed neighbours are not near-ties.
They are spread evenly over ranks 1 to 10 (103 of 974 were the true best match) and sit a median of
0.021 above the tenth score. The "near-tie" wording in `04_results.tex`, `talking_track.tex` and
`2026-10-15_index_recall_motivation/README.md` comes from the shortfall column, which measures the
row HNSW returned in place of the missed one, not the missed row.
