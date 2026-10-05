"""Single source of truth for paths, sizes, seeds and dataset identity.

Every module in this package reads these constants; none of them hard-codes a
path or a size. Values that the spec or the pre-registration fix are cited by
section so a mismatch can be traced.
"""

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
OFFLINE_RESULTS_DIR: Final[Path] = RESULTS_DIR / "offline"
QUERY_SAMPLE_PATH: Final[Path] = OFFLINE_RESULTS_DIR / "query_sample.json"

# The midterm paper (Task 006). Data figures are vector PDF, drawn at final size.
PAPER_DIR: Final[Path] = REPO_ROOT / "report" / "midterm"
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

# --- Pre-registered constants (ai_docs/prep/midterm_predictions.md) ----------
# Section 1, rule 3: seed of the percentile bootstrap.
BOOTSTRAP_SEED: Final = 810
# Section 6: clip multiples c of the pooled per-dimension standard deviation;
# eps = c * sigma / 254. The grid ends with one further, data-dependent point
# (the range-fitted eps with zero exceptions), which is not a constant.
CLIP_MULTIPLES: Final[tuple[float, ...]] = (3.0, 4.0, 5.0, 6.0, 7.0, 8.0)
