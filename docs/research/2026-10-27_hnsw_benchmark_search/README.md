# Published HNSW and efSearch benchmarks we could anchor to (2026-10-27)

**Why.** Task 009 will time FAISS HNSW on a JARVIS core at each efSearch and set it beside the
H100 scan. The author asked for an established HNSW / efSearch benchmark to use in that
benchmarking, so the index side follows a recognised protocol and can be checked against outside
numbers instead of resting on a home-made script alone. This record lists what exists, what fits
our volumetrics (one query, top 10, 1,536-d text embeddings, about 10⁶ rows), and what each one
could be used for. Nothing here changes a task, the spec or the paper.

**Read depth.** Every page below was opened at source on 2026-10-27 through a fetch that returns a
summary of the page, so the read depth is "page summary". Re-open a page and quote it directly
before any sentence of the paper relies on it, and enter it in `docs/literature/related_work.md`
first. The dataset-identity check in §2 was run, not read.

## 1. Summary

| Benchmark | What it is | Fits our shape? | Published numbers for a 1,536-d text set? | Use for us |
|---|---|---|---|---|
| **ANN-Benchmarks** (Aumüller, Bernhardsson, Faithfull, Inf. Syst. 2020) | The standard CPU ANN harness: one CPU, one query at a time, recall against QPS | Yes. Defines `dbpedia-openai-{100k…1000k}-angular`: 1,536-d, 990,000 corpus + 10,000 queries at 1000k, angular, 100 true neighbours stored | **No.** The site shows 10 datasets, none of them DBpedia; the repo hosts no HDF5 for it; "no longer actively maintained"; last results April 2025 | **Recommended anchor:** its protocol and efSearch grid, and its dataset as a second embedding of our own corpus (§2) |
| **Katz, pgvector posts** (2024-03-18, 2024-04-30; both VERIFIED earlier) | pgvector HNSW on ANN-Benchmarks' `dbpedia-openai-1000k-angular`, queries serial | Yes, same dataset | **Yes.** Recall 0.852, 0.927, 0.968, 0.987, 0.992, 0.996, 0.998, 0.999 at ef_search 10 to 800 (m 16, efC 256); ~0.99 recall at p99 5.2 to 5.7 ms on 64-vCPU AWS hosts | The only outside numbers on this dataset: a harness check for our recall (§3) |
| **cuVS Bench** (NVIDIA RAPIDS) | One harness for CPU and GPU indexes: `hnswlib`, `faiss_cpu_hnsw_flat`, `cuvs_cagra`, `cuvs_brute_force`, `faiss_gpu_flat`, `cuvs_cagra_hnswlib` | Takes any custom set (`.fbin` + ground truth + YAML); latency is "batch latency from wall-clock time", so batch size 1 gives single-query latency | NVIDIA's 2025-11-06 blog: H100 + Xeon 8480CL, single-query online search, includes "OpenAI text embeddings, 5M vectors (1,536 dimensions) from text-embedding-ada-002"; the per-index numbers are only in charts | A library ceiling for `gpu_warp`, a C++ cross-check of CPU HNSW, and CAGRA at one query; deferred to the final (§5) |
| **VIBE** (Jääsaari, Hyvönen, Ceccarello, Roos, Aumüller; arXiv:2505.17810 v3, JDMLR 2026) | ANN-Benchmarks' successor for modern embedding sets, with out-of-distribution queries and hard-query analysis | Methodology yes: "single worker thread on one physical CPU core", SMT off, `numactl` to one socket; Slurm and Apptainer support; k = 100 | No 1,536-d or OpenAI set; 11 in-distribution and 8 OOD sets, largest text set 768-d to 1,024-d | Method reference for the binding, and its hardest-100-queries recall for the H8/H9 framing (§4) |
| VectorDBBench (Zilliz) | Database products under concurrent load | No: max QPS over concurrency levels, servers at default settings, OpenAI 500K set from C4 | Vendor-run only | Not usable: spec v3 §20 excludes product comparisons |
| FAISS wiki, `benchs/bench_hnsw.py` | FAISS's own efSearch sweep | No: SIFT1M (128-d), 20 threads, R@1 | No | Not usable beyond showing the efSearch knob |

## 2. ANN-Benchmarks' DBpedia set is a second embedding of our corpus

`ann_benchmarks/datasets.py` builds `dbpedia-openai-1000k-angular` from the Hugging Face dataset
`KShivendu/dbpedia-entities-openai-1M` (column `openai`, reshaped to 1,536), splits it with
`train_test_split(..., test_size=10_000, random_state=42)`, and writes angular ground truth with 100
neighbours. That dataset's card says it was made with `text-embedding-ada-002` from "the first 1M
entries" of BEIR's dbpedia-entity corpus, title plus text. Our corpus,
`Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M` (`analysis/config.py`), says the
same about its source, credits KShivendu for the extraction, and embeds with `text-embedding-3-large`
at 1,536.

**Checked, not assumed (2026-10-27).** The `_id` column of all 26 parquet files of our local copy
(`data/hf/data/`, revision in `analysis/config.py`) against the `_id` column of all 26 parquet files of
`KShivendu/dbpedia-entities-openai-1M`, read remotely column-only: 1,000,000 unique IDs on each side,
1,000,000 in common, none on one side only. The row order differs (row 0 is
`<dbpedia:Parabolic_reflector>` in ours, `<dbpedia:Animalia_(book)>` in theirs), so rows must be
joined by `_id`, never by position. The script was a one-off in the session scratchpad and is not
kept; to repeat it, read `_id` from both datasets with `pyarrow` and compare the sets.

So the two sets are the same documents under two embedding models. Running FAISS HNSW on both, with
one harness, separates what belongs to HNSW from what belongs to the model, and puts our numbers on
the dataset the published pgvector curves use.

ANN-Benchmarks' protocol, from its README and algorithm configs: "Single queries are used by
default"; "only one CPU is saturated during experimentation, i.e., no multi-threading"; published
runs on an AWS r6i.16xlarge "with `--parallelism 31` and hyperthreading disabled". Both
`hnswlib` and `hnsw(faiss)` sweep `query_args: [[10, 20, 40, 80, 120, 200, 400, 600, 800]]` over
M ∈ {4, 8, 12, 16, 24, 36, 48, 64, 96} at efConstruction 500. Its query set differs from ours: 10,000
rows held out at random from the corpus, where ours is 1,000 rows removed from it.

## 3. A harness check against Katz's curve

Katz's 2024-03-18 post (entry in `related_work.md`) gives pgvector's recall on
`dbpedia-openai-1000k-angular` at m 16, efC 256: 0.852, 0.927, 0.968, 0.987, 0.992, 0.996, 0.998,
0.999 at ef_search 10, 20, 40, 80, 120, 200, 400, 800. The page states neither K nor the model
(ANN-Benchmarks' default is k = 10, and the dataset card names ada-002).

Our window-check build (FAISS, m 16, efC 64, `text-embedding-3-large`, 1,000 queries) has mean
recall at 10 of 0.721, 0.838, 0.903, 0.943 at efSearch 10, 20, 40, 80
(`../2026-10-27_hnsw_window_check/data/summary_effort.csv`). It differs from Katz's run in efC, the model,
the implementation and the query set, so the gap cannot be attributed yet. One FAISS build at
m 16, efC 256 on the ada-002 set, scored the ANN-Benchmarks way, would say whether our harness
reproduces the published curve (then the gap is build and model) or not (then look at the harness).

## 4. VIBE's hard-query result

VIBE reports average recall over queries and, separately, recall on the 100 hardest queries ranked
by relative contrast (§2.1, §5.2, Fig. 5). Our read of §5.2: at 90% or more average recall, Glass
(an HNSW implementation with scalar quantization) averages 81% recall on the 100 hardest queries of
arxiv-nomic and 83% on landmark-nomic, against nearly 100% on the easiest. On the attention sets
"the graph methods Glass and hnswlib do not reach 50% average recall under any evaluated
configuration" (§5.3). This is the same point H8 makes with its "queries with a miss" column, from an
outside group on other data. Re-read §5.2 at source before quoting a number.

## 5. cuVS Bench, read closer (added the same day, on the author's question)

The author asked whether cuVS Bench deserves more than a row, since it is the GPU benchmark. It is
the only harness found that runs an exact GPU scan, CPU HNSW and a GPU index on one dataset, one
node and one timer. What its source says (`rapidsai/cuvs`, `main`, read 2026-10-27):

- **Algorithms that matter to us.** `cuvs_brute_force` and `faiss_gpu_flat` (exact GPU scans, the
  library counterparts of `gpu_warp`), `hnswlib` and `faiss_cpu_hnsw_flat` (CPU HNSW), `cuvs_cagra`
  (GPU graph index). Configs in `python/cuvs_bench/cuvs_bench/config/algos/`. The hnswlib grid is
  M ∈ {12, 16, 24, 36}, efConstruction ∈ {64, 128, 256, 512}, ef ∈ {10, 20, 40, 60, 80, 120, 200,
  400, 600, 800}; the FAISS HNSW grid is efSearch ∈ {8, 16, …, 1024}.
- **Brute force** (`cpp/bench/ann/src/cuvs/cuvs_wrapper.h`, class `cuvs_gpu<T>`): calls
  `cuvs::neighbors::brute_force::search`; dataset and queries must already be in device memory and
  the outputs stay there; metrics inner product and L2 only, no cosine (our rows are unit norm, so
  inner product is cosine); `static_assert` allows `float` and `double` only, so **no int8**.
- **CPU HNSW** (`hnswlib_wrapper.h`): `num_threads = 1` by default, and a batch of one query runs on
  the calling thread with no pool, so batch size 1 is the one-core, one-query setting of Task 009.
- **What is timed** (`cpp/bench/ann/src/common/benchmark.hpp`): wall time with
  `std::chrono::high_resolution_clock` around the loop of `search()` calls, a CUDA event sync per
  iteration by default; `Latency` is that duration averaged over iterations (`kAvgIterations`);
  "latency" mode forces one thread; each iteration is one batch of `n_queries`; the file has no
  explicit untimed warmup (whether Google Benchmark's iteration-count trial runs act as one is not
  checked); results are copied to the host only after the clock stops, for recall.
- **Install.** No pip package for the bench; conda `cuvs-bench` from `rapidsai` and `conda-forge`
  (Miniforge recommended), or the `rapidsai/cuvs-bench` Docker images. JARVIS has no Docker and no
  conda module, but allows user-space installs in `$HOME` and has an `apptainer/1.1.9` module; its
  driver 580.82.07 supports CUDA up to 13.0, so pin a CUDA 12.x or 13.0 build.
- **Data.** Custom sets are `.fbin` files (8-byte header of two `uint32`, then row-major float32) plus
  `groundtruth.neighbors.ibin` and a YAML descriptor; our shards and oracle convert directly.

**What it could add.** (1) A library ceiling for `gpu_warp`: `cuvs_brute_force` and `faiss_gpu_flat`
at batch 1 on our 10⁶ FP32 corpus, on the same H100 type. The bytes model predicts every exact scan at
one query lands near 6.1 GB over the read bandwidth, about 2 ms, so a library scan close to `gpu_warp`
supports the thesis and one far below it would show our kernel leaves time on the table. (2) A C++
cross-check of Task 009's CPU HNSW times without Python in the loop. (3) CAGRA at batch 1: what a
GPU index costs and misses at one query, the reviewer's obvious "why not a GPU index?".

**What it does not give.** Its numbers are not our instrument: `high_resolution_clock` (banned for
our harness), a mean instead of a median with an interval, no warmup, no row per repetition, and its
scan keeps the top 10 on the device, so it compares with our `kernel` scope plus device-side
selection, not with `resident`. No int8 scan, so nothing for the 8-bit arm. Quoted, it is "cuVS
Bench's own measurement" in a labelled table, never a `results/` row in our schema.

**Where it sits in the plan.** `CLAUDE.md` defers "a library ceiling such as cuBLAS beyond a link
probe", "device-side selection" and index comparators to the final; CAGRA is a GPU index, which no
spec version covers. Using it needs a spec change, a pre-registered prediction and a job the author
submits, so the natural home is the final paper.

**Recommendation (same day, after the author asked "cuVS Bench or ANN-Benchmarks?").** cuVS Bench
as the harness, ANN-Benchmarks as a dataset source. cuVS Bench measures both sides of our comparison
(CPU HNSW and GPU exact scans, optionally CAGRA) at batch 1 on one node with one timer, is maintained,
installs without Docker, and takes our corpus as is. ANN-Benchmarks covers only the CPU side, is
unmaintained, and builds through Docker. Its contribution is `dbpedia-openai-1000k-angular`, which can
be fed into cuVS Bench as a second embedding of our corpus and checked against Katz's curve.

How to use it: our arms stay measured by `bin/vecsim` (the C1 file), and cuVS Bench measures the
comparators on the same corpus, queries, oracle ground truth and node type. Its output goes in its own
file with its own reader and is never written in our CSV schema. Our points are derived from the C1
CSV in `analysis/` and placed on its recall-against-latency axes; nothing in the binary changes. What
must match between the two is scope (what work sits inside the clock), not the telemetry format:
`cuvs_brute_force` at batch 1 includes device top-10 selection and leaves results on the device. That
puts it between our `kernel` and `resident` scopes until Task 011's device selection gives the exact
counterpart. Per-query accuracy ("queries with a miss", tie-tolerant) comes from our own untimed FAISS
pass at the same parameters, because cuVS Bench reports only mean recall by row identity. This would
replace Task 009's home-made timing module.

## 6. An identical-axis panel, and what the GPU run lacks for it (same day)

**ANN-Benchmarks' axes, as its code computes them** (`ann_benchmarks/plotting/metrics.py`,
`ann_benchmarks/runner.py`, `main`). x is `k-nn`, "Recall": per query, a returned row counts if its
distance, recomputed afterwards on the corpus vectors with the dataset's metric (1 − cosine for
angular), is at most the true k-th distance plus 1e-3; the per-query counts are averaged. That
tolerance is about ten times H8's τ = 9.26e-5, so its recall is at least H8's, and both come from
the same returned IDs. y is `qps`, "Queries per second (1/s)": each run queries every test vector
once in order, the clock (`time.time`) wraps only `algo.query(v, count)`, query in to k IDs out,
a run's time is the mean per query, and the reported value is the minimum of those means over the
runs. No warmup. Batch mode divides the batch time evenly over the queries. An identical-axis panel
therefore needs, per arm: per-query returned IDs on the benchmark's queries, and a per-query clock
that covers the whole query. Its summary (min of means) differs from ours (median with interval);
both derive from per-query rows.

**What C1's GPU rows hold, against that** (`src/main.cpp`):

- Synthetic inputs: one query and the rows come from the seeded generator (`generate_inputs`,
  lines 786 to 789), so no GPU arm has returned IDs for any benchmark query. Its recall on the chart
  would be asserted, not measured.
- `gpu_warp` stops the clock at the scores: kernel, then the copy of all N scores. Its top 10 is
  computed for validation outside the clock (`select_ms` is filled for `two_stage` only), so its
  `resident` time is not a whole query in ANN-Benchmarks' sense. The host selection over 10⁶ scores
  was never timed.
- The query is resident before the clock starts; ANN-Benchmarks' call includes sending it.
- Repetitions of one query, not one pass over the benchmark's queries. For an exact scan the work
  does not depend on the query, so the distributions should agree, but that is an argument.
- N = 10⁶ in the sweep; `dbpedia-openai-1000k-angular` has 990,000 rows (N is a runtime flag).

None of this makes C1 wrong: its scopes are the ones the spec defines, and the scan's time does not
depend on the data. It means the GPU arms need a query mode before they can sit on the benchmark
chart: load corpus and queries from a file once in `main.cpp`, clock each query from upload to the
ten IDs on the host, write the IDs to a side file, and record a query index (a column appended at
the end, or a separate file kind). That changes the timing harness, not the kernel, so it needs the
rollback protocol, a spec change and a job the author submits. Task 011's device-side selection is
the step it depends on; with host selection it times a slower path than Task 011 would.

## 7. What this would change in Task 009, if the author wants it

These are proposals, not edits; Task 009 is still awaiting its A/B/C.

1. Use ANN-Benchmarks' efSearch grid {10, 20, 40, 80, 120, 200, 400, 600, 800} in the timed sweep,
   plus the larger efforts the window check needed, and report mean recall at 10 beside "queries with
   a miss", so a reader can lay our curve on published ones.
2. Add a harness-check run: the ada-002 set (§2), FAISS HNSW at m 16, efC 256, recall per efSearch
   against Katz's curve. Untimed, laptop-safe, offline study rules. It enlarges H8's scope, so it needs
   a line in spec change C14 and a pre-registered tolerance before it runs.
3. Optional, same job: the ada-002 set at pgvector's defaults (m 16, efC 64) beside our set, to show
   whether the miss rate is a property of the model.
4. Keep the timing in our own module, not the ANN-Benchmarks harness: it builds through Docker,
   which JARVIS does not offer, and is unmaintained. Cite its protocol for the one-core, one-query
   rule. VIBE (Apptainer, Slurm) and cuVS Bench (CPU HNSW and GPU brute force in one harness) are the
   candidates to run as-is in the final.

## 8. Sources (opened 2026-10-27)

- ANN-Benchmarks repository and README: https://github.com/erikbern/ann-benchmarks
- `datasets.py`: https://github.com/erikbern/ann-benchmarks/blob/main/ann_benchmarks/datasets.py
- `hnswlib/config.yml` and `faiss_hnsw/config.yml` in `ann_benchmarks/algorithms/`;
  `ann_benchmarks/plotting/metrics.py` and `ann_benchmarks/runner.py` (how recall and QPS are computed)
- Results site: https://ann-benchmarks.com/
- KShivendu dataset card: https://huggingface.co/datasets/KShivendu/dbpedia-entities-openai-1M
- Qdrant dataset card: https://huggingface.co/datasets/Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M
- VIBE: https://arxiv.org/abs/2505.17810 (HTML v3) and https://github.com/vector-index-bench/vibe
- cuVS Bench usage and datasets: https://docs.nvidia.com/cuvs/user-guide/benchmarking-guide/cu-vs-bench-tool/usage ,
  https://docs.nvidia.com/cuvs/user-guide/benchmarking-guide/cu-vs-bench-tool/datasets
- cuVS source, `main`: `cpp/bench/ann/src/common/benchmark.hpp`, `cpp/bench/ann/src/cuvs/cuvs_wrapper.h`,
  `cpp/bench/ann/src/hnswlib/hnswlib_wrapper.h`, `python/cuvs_bench/cuvs_bench/config/algos/` at
  https://github.com/rapidsai/cuvs ; install page https://docs.nvidia.com/cuvs/user-guide/benchmarking-guide/cu-vs-bench-tool/installation
- NVIDIA blog, "Enhancing GPU-Accelerated Vector Search in Faiss with NVIDIA cuVS", T. Jain and
  C. Nolet, 2025-11-06: https://developer.nvidia.com/blog/?p=108043
- VectorDBBench README: https://github.com/zilliztech/VectorDBBench
- FAISS wiki, "Indexing 1M vectors": https://github.com/facebookresearch/faiss/wiki/Indexing-1M-vectors
- Not opened beyond the abstract: Steiner-hardness (Wang et al., PVLDB 17, doi:10.14778/3704965.3704974,
  code at github.com/DSM-fudan/Steiner-hardness), a graph-native query hardness measure; a candidate
  for H9 in the final.
