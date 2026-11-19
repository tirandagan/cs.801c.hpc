"""Single source of truth for paths, sizes, seeds and dataset identity.

Every module in this package reads these constants; none of them hard-codes a
path or a size. Values that the spec or the pre-registration fix are cited by
section so a mismatch can be traced.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Final

# --- Repository layout -------------------------------------------------------
ANALYSIS_DIR: Final[Path] = Path(__file__).resolve().parent
REPO_ROOT: Final[Path] = ANALYSIS_DIR.parent

DATA_DIR: Final[Path] = REPO_ROOT / "data"  # gitignored, re-creatable
HF_DIR: Final[Path] = DATA_DIR / "hf"  # source parquet, as downloaded
SHARDS_DIR: Final[Path] = DATA_DIR / "shards"  # FP32 .npy shards + manifest
MANIFEST_PATH: Final[Path] = SHARDS_DIR / "manifest.json"

RESULTS_DIR: Final[Path] = REPO_ROOT / "results"
# The follow-up check of H8 (2026-10-27): HNSW's own candidates rescored at full
# precision, one FAISS build on the laptop, accuracy only. It wrote to its research
# folder, not results/, and its files are committed there (d2bf008).
WINDOW_CHECK_DIR: Final[Path] = (
    REPO_ROOT / "docs" / "research" / "2026-10-27_hnsw_window_check" / "data"
)
WINDOW_CHECK_SUMMARY: Final[Path] = WINDOW_CHECK_DIR / "summary_window.csv"
WINDOW_CHECK_META: Final[Path] = WINDOW_CHECK_DIR / "meta_rows1000000.json"
WINDOW_CHECK_COLUMNS: Final[tuple[str, ...]] = (
    "ef_search", "window", "ef_effective", "miss_queries", "same_as_own",
)  # fmt: skip
WINDOW_CHECK_EF: Final = 40  # pgvector's default efSearch
WINDOW_CHECK_W: Final = 31  # rescored rows, about our median certified window
WINDOW_CHECK_WIDE: Final = 101  # our capacity; FAISS raises efSearch to match
OFFLINE_RESULTS_DIR: Final[Path] = RESULTS_DIR / "offline"
QUERY_SAMPLE_PATH: Final[Path] = OFFLINE_RESULTS_DIR / "query_sample.json"

# The midterm paper (Task 006). Data figures are vector PDF, drawn at final size.
PAPER_DIR: Final[Path] = REPO_ROOT / "docs" / "paper" / "midterm"
FIGURES_DIR: Final[Path] = PAPER_DIR / "figures"
RESULTS_TEX_PATH: Final[Path] = PAPER_DIR / "generated" / "results.tex"
STYLE_PATH: Final[Path] = ANALYSIS_DIR / "benchmark.mplstyle"
FIGURE_DPI: Final = 300
COLUMN_WIDTH_IN: Final = 3.5  # one IEEEtran column, 252 pt

# --- Benchmark contract (spec v2, section 2) ---------------------------------
DIMS: Final = 1536
TOP_K: Final = 10

# --- Dataset (spec v2, sections 2 and 25) ------------------------------------
DATASET_REPO_ID: Final = (
    "Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M"
)
# Commit of the dataset repository that was actually downloaded. Every download
# is pinned to it, so the bytes cannot change underneath the study.
DATASET_REVISION: Final = "4a9731217921bc476a0f03544f11f22ae4903fa5"
DATASET_ROWS: Final = 1_000_000
# Column names as found in the repository's parquet schema at that revision.
EMBEDDING_COLUMN: Final = "text-embedding-3-large-1536-embedding"
ID_COLUMN: Final = "_id"

# --- On-disk shards ----------------------------------------------------------
# One shard holds the corpus rows of one block of SHARD_ROWS dataset rows.
SHARD_ROWS: Final = 100_000

# --- Held-out queries (Task 004, section 6) ----------------------------------
N_QUERIES: Final = 1_000
QUERY_POOL_ROWS: Final = 100_000  # queries are drawn from the first 100,000 rows
QUERY_SEED: Final = 810

# --- Exact reference ranking -------------------------------------------------
# Depth saved by the oracle; covers TOP_K = 10 and K = 100.
ORACLE_TOP_K: Final = 100
# Corpus sizes (nominal: rows of the dataset before the queries are removed).
OFFLINE_CORPUS_ROWS: Final[tuple[int, ...]] = (10_000, 100_000, 1_000_000)

# --- Pre-registered constants (docs/spec/midterm_predictions.md) ----------
# Section 1, rule 3: seed of the percentile bootstrap.
BOOTSTRAP_SEED: Final = 810
# Section 6: clip multiples c of the pooled per-dimension standard deviation;
# eps = c * sigma / 254. The grid ends with one further, data-dependent point
# (the range-fitted eps with zero exceptions), which is not a constant.
CLIP_MULTIPLES: Final[tuple[float, ...]] = (3.0, 4.0, 5.0, 6.0, 7.0, 8.0)
# H8 (section 4; spec v3, section 25). The HNSW values are the ones pgvector
# documents as its defaults; the index measured is FAISS's implementation.
ANN_HNSW_M: Final = 16
ANN_HNSW_EF_CONSTRUCTION: Final = 64
ANN_HNSW_EF_SEARCH: Final[tuple[int, ...]] = (10, 20, 40, 80, 160, 320, 640)
ANN_HNSW_DEFAULT_EF_SEARCH: Final = 40
ANN_IVF_NLIST: Final = 1_000
ANN_IVF_NPROBE: Final[tuple[int, ...]] = (1, 2, 4, 8, 16, 32, 64, 128)
ANN_IVF_DEFAULT_NPROBE: Final = 1  # pgvector's default number of probes
ANN_IVF_TRAIN_ROWS: Final = 256_000  # 256 per list: the library does not thin it
ANN_SEED: Final = 810  # build B's insertion order and the IVF training sample
# Tie rule: the lossless tolerance of section 7 at its largest for unit-norm
# vectors, 1e-6 + DIMS * 2^-24.
ANN_TIE_TOLERANCE: Final = 1e-6 + DIMS * 2.0**-24
ANN_MISS_SHARE_THRESHOLD: Final = 0.10  # H8 (a): share of queries with a miss
ANN_INSTRUMENT_RECALL_FLOOR: Final = 0.90  # below it the build is re-examined

# Job C3: H8's indexes timed on one core (spec v4 C14; predictions file, H8 (c)).
# H8's grid, ANN-Benchmarks' grid and the efforts the window check needed.
ANN_TIME_EF_SEARCH: Final[tuple[int, ...]] = (
    10,
    20,
    40,
    80,
    120,
    160,
    200,
    320,
    400,
    600,
    640,
    800,
    1_280,
    2_560,
    5_120,
)
ANN_TIME_NPROBE: Final[tuple[int, ...]] = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1_000)
# Timed passes per effort, set by the effort's median in the untimed pass.
ANN_TIME_CHEAP_MS: Final = 2.5
ANN_TIME_COSTLY_MS: Final = 25.0
ANN_TIME_REPS_CHEAP: Final = 30  # median at most ANN_TIME_CHEAP_MS
ANN_TIME_REPS_COSTLY: Final = 10  # at most ANN_TIME_COSTLY_MS
ANN_TIME_REPS_COSTLIEST: Final = 3  # above it; stated in the sidecar
ANN_TIME_NULL_CALLS: Final = 1_000  # null calls per pass of the calibration
ANN_TIME_RAW_WARMUP: Final = 10  # untimed calls of the timed path, per effort
# The reference times of H8 (c), registered before job C3 (predictions file, H8 (c)):
# the median executed total of two_stage at N = 10^6, W = 101, and the median
# resident time of gpu_warp fp32 at N = 10^6, both from job C1. Constants, not
# recomputed: a reference fixed before the data is not fitted to it.
ANN_TIME_T_PIPE_MS: Final = 11.22
ANN_TIME_T_SCAN_MS: Final = 2.016
ANN_TIME_MISS_PIPE: Final = 0.01  # H8 (c1): share of queries with a miss, at least
ANN_TIME_MISS_SCAN: Final = 0.05  # H8 (c2)
# Which run judges H8 (c) (predictions file, section 9, 2026-10-27 22:50): C3 if it
# completes by 2026-10-29 18:00 EDT, otherwise the fallback C3b.
ANN_TIME_CUTOFF_UTC: Final = "2026-10-29T22:00:00+00:00"

# --- Job C3 and its fallback C3b: files (jobs/c3*_hnsw_time*.sbatch) ----------
# results/<stamp>_<kind>{hnsw,acc,cal}_h100.csv and <stamp>_<kind>hnsw_h100.json,
# kind "c3" or "c3b" (spec v4 section 17). The suffix names the node type although
# the times are of one CPU core.
ANN_TIME_KINDS: Final = ("c3", "c3b")
C3_TIME_COLUMNS: Final[Mapping[str, str]] = {
    "family": "string",
    "effort": "int64",
    "rep": "int64",
    "query": "int64",
    "search_ns": "int64",
}
C3_ACC_COLUMNS: Final[Mapping[str, str]] = {
    "family": "string",
    "effort": "int64",
    "query": "int64",
    "tol_hits": "int64",
    "strict_hits": "int64",
    "ndis": "int64",
    "coarse_ndis": "int64",
}
C3_CAL_COLUMNS: Final[Mapping[str, str]] = {
    "rep": "int64",
    "call": "int64",
    "null_ns": "int64",
}

# --- GPU measurements: files (jobs/*.sbatch) ---------------------------------
# Every job writes results/<stamp>_<kind>_h100.csv with one stamp for all of its
# files, and its SLURM log to results/slurm-<job id>.out. The C0 pilot
# (<stamp>_c0pilot_h100.csv) is a plumbing check and is never read for the paper.
RESULT_FILE_TAIL: Final = "_h100.csv"
KIND_C0_CALIBRATION: Final = "c0cal"
KIND_C1_CALIBRATION: Final = "c1cal"
KIND_C1_RUN_A: Final = "c1a"  # the sweep in the order of jobs/c1_order_a.txt
KIND_C1_RUN_B: Final = "c1b"  # the same configurations, second shuffled order
KIND_C2_CALIBRATION: Final = "c2cal"
KIND_C2_SWEEP: Final = "c2"
SLURM_LOG_NAME: Final = "slurm-{job_id}.out"

# --- GPU measurements: schema (spec v2 section 17; src/main.cpp) -------------
# Column -> dtype, in the order of kResultsHeader. A public interface: a column
# is never renamed, and a reader that finds one missing stops.
PHASE_COLUMNS: Final[tuple[str, ...]] = (
    "h2d_ms", "kernel1_ms", "kernel2_ms", "d2h_ms", "select_ms",
    "gather_ms", "h2d2_ms", "rescore_ms", "d2h2_ms", "total_ms",
)  # fmt: skip
RESULTS_COLUMNS: Final[Mapping[str, str]] = {
    "timestamp": "string",
    "git_commit": "string",
    "job_id": "string",
    "hostname": "string",
    "gpu_name": "string",
    "cuda_version": "string",  # "12.8"; as a number "12.10" would become 12.1
    "seed": "int64",
    "cpus_allowed": "string",
    "impl": "string",
    "format": "string",
    "n": "int64",
    "dims": "int64",
    "k": "int64",
    "window_w": "int64",
    "threads": "int64",
    "gpus": "int64",
    "batch_m": "int64",
    "rep": "int64",
    **dict.fromkeys(PHASE_COLUMNS, "float64"),
    "checksum": "float64",
    "max_abs_err": "float64",
    "bound_violations": "int64",
}
# Columns that describe the job, not the configuration: one value per file.
JOB_COLUMNS: Final[tuple[str, ...]] = (
    "git_commit", "job_id", "hostname", "gpu_name", "cuda_version", "seed",
    "cpus_allowed", "dims", "k",
)  # fmt: skip
IMPLS: Final[tuple[str, ...]] = (
    "cpu_oracle", "cpu_simd_omp", "gpu_warp", "two_stage", "gpu_shard", "gpu_tree",
    # Task 011, WP-B: the device pipeline (job C4 onwards).
    "two_stage_gpu", "two_stage_gpu_res", "gpu_warp_topk",
)  # fmt: skip
FORMATS: Final[tuple[str, ...]] = ("fp32", "int8")
SCOPES: Final[tuple[str, ...]] = ("kernel", "resident", "streamed")

# --- Job C4: files (Task 011, sections 0.5 and 9; spec C17) ------------------------
# Two submissions, each with its own kind, as C3 and C3b: "c4" on a whole node,
# "c4b" on one GPU. A run of kind <kind> writes, with one stamp:
#   <stamp>_<kind>real_h100.csv  real queries, one row per (impl, query, rep), each
#                                query clocked from its prescale to K rows on the host
#   <stamp>_<kind>ans_h100.csv   the K rows returned, one row per (impl, query,
#                                rank), repetition 0
#   <stamp>_<kind>cal_h100.csv   calibration (config.CALIBRATION_COLUMNS)
#   <stamp>_<kind>_h100.csv      the synthetic part, ordinary results rows
# The suffix keeps "_h100" for either partition; gpu_name says which H100 (SXM or
# NVL) ran it.
C4_KINDS: Final = ("c4", "c4b")
C4_REAL_SUFFIX: Final = "real"
C4_ANSWERS_SUFFIX: Final = "ans"
C4_CALIBRATION_SUFFIX: Final = "cal"
# The corpus: the first 10^6 dataset rows minus the held-out queries (999,000
# rows), the corpus of the saved exact ranking the answers are checked against.
C4_NOMINAL_ROWS: Final = 1_000_000
C4_REAL_IMPLS: Final[tuple[str, ...]] = (
    "gpu_warp_topk", "two_stage_gpu_res", "two_stage_gpu", "two_stage",
)  # fmt: skip
# The arms with a rescore grid of `capacity` slots and a host fallback pass;
# every other arm writes capacity 0 and fallback 0.
C4_CAPACITY_IMPLS: Final[tuple[str, ...]] = ("two_stage_gpu_res", "two_stage_gpu")
# answer_hash: FNV-1a 64-bit over the little-endian bytes of the K uint32 corpus
# rows in rank order, as 16 lowercase hex digits.
C4_HASH_PATTERN: Final = r"[0-9a-f]{16}"
C4_REAL_COLUMNS: Final[Mapping[str, str]] = {
    "timestamp": "string",
    "git_commit": "string",
    "job_id": "string",
    "hostname": "string",
    "gpu_name": "string",
    "corpus": "string",
    "impl": "string",
    "n": "int64",
    "k": "int64",
    "capacity": "int64",
    "query": "int64",
    "rep": "int64",
    "window_w": "int64",
    "fallback": "int64",
    "kth_coarse": "float64",
    "threshold": "float64",
    **dict.fromkeys(PHASE_COLUMNS, "float64"),
    "answer_hash": "string",
    # The binary's own check of the repetition: returned rows outside the
    # lossless predicate against FP64, plus 1 if the answer changed. Nonzero
    # anywhere fails the run.
    "violations": "int64",
}
C4_ANS_COLUMNS: Final[Mapping[str, str]] = {
    "timestamp": "string",
    "git_commit": "string",
    "job_id": "string",
    "hostname": "string",
    "corpus": "string",
    "impl": "string",
    "query": "int64",
    "rank": "int64",
    "row": "int64",
    "score": "float64",
}
# Job-level columns: one value per file, and the same in both files of a run.
C4_JOB_COLUMNS: Final[tuple[str, ...]] = ("git_commit", "job_id", "hostname", "corpus")

# --- Job C4 verdicts (predictions file, H11, H12, H14 and section 9, 2026-10-28) ---
# Part 1 is the synthetic sweep of jobs/c4_order_a.txt (order b holds the same set);
# a run is complete when its part-1 file holds all of it and its real-data file
# holds all four arms for every held-out query and the same repetitions each.
C4_ORDER_FILE: Final[Path] = REPO_ROOT / "jobs" / "c4_order_a.txt"
C4_PART1_NS: Final[tuple[int, ...]] = (100_000, 1_000_000, 3_000_000)
C4_WINDOW: Final = 101  # part 1's fixed width, and part 2's capacity
# The arms H12 judges; the frozen two_stage is reported beside them.
C4_H12_IMPLS: Final[tuple[str, ...]] = (
    "gpu_warp_topk", "two_stage_gpu_res", "two_stage_gpu",
)  # fmt: skip
# The timing clauses are judged on the whole-node run (c4) if it completed by
# 2026-10-30 12:00 EDT, otherwise on the 1-GPU run (c4b). The binary's timestamps
# are the node's local time without a zone; JARVIS keeps America/New_York.
C4_CUTOFF_UTC: Final = "2026-10-30T16:00:00+00:00"
C4_CLOCK_ZONE: Final = "America/New_York"
# Registered thresholds, set by the author on 2026-10-28, 07:55.
C4_H11_N: Final = 1_000_000
C4_H11_SELECT_MS: Final = 0.1  # (a): two_stage_gpu_res kernel2_ms median at most
C4_H11_SCAN_FACTOR: Final = 1.2  # (b): its total_ms over gpu_warp int8 kernel1_ms
C4_H11_SPEEDUP: Final = 8.0  # (c): two_stage total_ms over two_stage_gpu_res's
C4_H14_MISS_SHARE: Final = 0.10  # (a): HNSW's share of wrong answers at T_gpu
C4_H14_FACTOR: Final = 10.0  # (b): HNSW at its most accurate effort over T_gpu
C4_H14_EF_SEARCH: Final = 5_120  # the most accurate efSearch on C3's grid

CALIBRATION_COLUMNS: Final[Mapping[str, str]] = {
    "constant": "string",
    "value": "float64",
    "unit": "string",
    "gpu_index": "int64",
    "rep": "int64",
}
# Constant -> unit, as src/calibrate.cu writes them. Rates are bytes moved
# divided by the measured span, with nothing subtracted.
CALIBRATION_UNITS: Final[Mapping[str, str]] = {
    "t0": "ms",  # GPU span of one empty kernel between two events
    "t0_host": "ms",  # the same launch seen by the host clock
    "t0_batched": "ms",  # per launch, 100 empty launches inside one event pair
    "event_floor": "ms",  # two events with nothing between them
    "B_h2d_256MiB": "bytes_per_s",
    "B_h2d_1GiB": "bytes_per_s",
    "B_d2h_256MiB": "bytes_per_s",
    "B_d2h_1GiB": "bytes_per_s",
    "B_read_fp32": "bytes_per_s",  # read-only kernel, the fp32 scan's pattern
    "B_read_int8": "bytes_per_s",  # the same kernel, the int8 scan's pattern
}

# --- The bytes model (spec v2 section 23; predictions file, sections 2, 3) ---
BYTES_PER_ELEMENT: Final[Mapping[str, int]] = {"fp32": 4, "int8": 1}
SCORE_BYTES: Final = 4  # one FP32 score per candidate returns to the host
# The calibration rows the model reads, as registered in the predictions file,
# section 9, entries of 2026-10-05: the fp32 read rate for both formats, and
# the 1 GiB copy rows of the two the calibration measures (256 MiB and 1 GiB).
# The choice closes when job C0 is submitted; do not change a name after that.
SINGLE_GPU_DEVICE: Final = 0  # gpu_index of the one device of jobs C0 and C1
MODEL_T0: Final = "t0"
MODEL_B_READ: Final = "B_read_fp32"
MODEL_B_H2D: Final = "B_h2d_1GiB"
MODEL_B_D2H: Final = "B_d2h_1GiB"

# --- The sweep (spec v2 sections 15 and 24; jobs/c1_order_*.txt, c2_order.txt) -
RERANK_NS: Final[tuple[int, ...]] = (100, 1_000, 10_000)  # "re-rank depth"
SHARD_NS: Final[tuple[int, ...]] = (100_000, 300_000, 1_000_000, 3_000_000)
SWEEP_NS: Final[tuple[int, ...]] = (*RERANK_NS, *SHARD_NS)
CPU_BASELINE_THREADS: Final = 16  # cpu_simd_omp as the speedup denominator (H2)
TREE_N: Final = 100_000  # gpu_tree runs at this N only
TWO_STAGE_NS: Final[tuple[int, ...]] = (1_000_000, 3_000_000)
# Window widths from the offline run at 10^6 (predictions file, section 8); the
# last is the default, the width that certified every query of the sample.
TWO_STAGE_WINDOWS: Final[tuple[int, ...]] = (12, 38, 101)
# Further widths at N = 10^6 for H6's break-even report, which has no threshold.
TWO_STAGE_LADDER: Final[tuple[int, ...]] = (1_000, 10_000, 100_000)
SHARD_TOTAL_N: Final = 4_000_000  # strong scaling: the total on 1, 2 and 4 GPUs
SHARD_PER_DEVICE_N: Final = 1_000_000  # weak scaling: per device
SHARD_GPUS: Final[tuple[int, ...]] = (1, 2, 4)

# --- Statistics (predictions file, section 1, rules 2 and 3) -----------------
INTERVAL_COVERAGE: Final = 0.95
BOOTSTRAP_RESAMPLES: Final = 10_000

# --- WP-A window rule (Task 011; predictions file, H10; spec v4 C15) ---------
# The eps the GPU runs: section 8's range-fitted value
# (window_rows*_chosen_summary.csv).
WINDOW_RULE_EPS: Final = 0.0006991303342533862
WINDOW_RULE_KS: Final[tuple[int, ...]] = (1, 2, 5, 10, 20, 50, 100)
WINDOW_RULE_FAMILIES: Final[tuple[str, ...]] = ("global", "per_dim")
# A fixed rescore buffer holds a multiple of one warp per row.
WINDOW_RULE_QUANTUM: Final = 32
WINDOW_RULE_FALLBACK_RATES: Final[tuple[float, ...]] = (0.01, 0.001, 0.0)
# H10: (a) the median W_cert/K at these K within this fraction of its value at
# K = 10, at 10^6; (b) W_model within this factor of W_cert for at least this
# share of the queries at 10^6 and K = 10.
WINDOW_RULE_H10_KS: Final[tuple[int, ...]] = (5, 20, 50)
WINDOW_RULE_H10_SPREAD: Final = 0.25
WINDOW_RULE_H10_FACTOR: Final = 2.0
WINDOW_RULE_H10_SHARE: Final = 0.90
# Fixed fetch sizes set beside the certified window (Task 013), in tenths of K:
# 10 is K itself (the 8-bit ranking with no rescore margin), 11 is 1.1 K and 12
# is 1.2 K, each rounded up to whole rows, so that an over-fetch always adds at
# least one row (1.2 K is 2 rows at K = 1, where rounding to the nearest row
# would add none). Derived from the recorded per-query file; no prediction is
# registered on them.
FIXED_FETCH_TENTHS: Final[tuple[int, ...]] = (10, 11, 12)
