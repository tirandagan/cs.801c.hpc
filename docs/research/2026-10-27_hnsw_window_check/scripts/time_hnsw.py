"""Per-query HNSW search time across efSearch, on this machine, one thread.

The same build as measure.py (FAISS IndexHNSWFlat by inner product, M = 16,
efConstruction = 64, the 10^6-nominal corpus added in stored order), checked
by its graph hash. The build uses every core. Searching uses one FAISS thread
and one query per call, the way pgvector answers a query in one backend.

Timing. time.perf_counter_ns, a monotonic clock, around the FAISS search call
alone; the time includes the Python binding's call and its two small output
arrays. First an untimed pass searches every query at every efSearch, which
warms the caches and records the accuracy of the extended grid. Then timed
passes, with the efSearch values interleaved inside each pass so that drift in
the machine's state spreads over all of them: REPS_CHEAP passes up to efSearch
640, REPS_COSTLY above it. One row per timed search, never aggregated.

macOS cannot pin a thread to a core, and the laptop mixes performance and
efficiency cores. The load average before and after is recorded. These are
laptop times for the research note; they are not the paper's numbers.

Outputs in ../data/, never overwritten:
  time_rows1000000.csv         ef_search, rep, query, search_ns
  effort_ext_rows1000000.csv   ef_search, query, tol_hits, ndis (untimed pass)
  time_meta_rows1000000.json   machine, library, graph hash, repetition counts

From the repository root:
    PYTHONPATH=. uv run --project analysis python \
        docs/research/2026-10-27_hnsw_window_check/scripts/time_hnsw.py --rows 1000000
"""

import argparse
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from analysis import ann_faiss, config
from analysis.data_real import load_corpus, load_manifest, load_queries
from analysis.study_ann import load_truth

K = config.TOP_K
EFFORTS = (10, 20, 40, 80, 160, 320, 640, 1280, 2560, 5120)
CHEAP_LIMIT = 640
REPS_CHEAP = 30
REPS_COSTLY = 10
DATA = Path(__file__).resolve().parent.parent / "data"


def sysctl(name: str) -> str:
    try:
        return subprocess.run(
            ["sysctl", "-n", name], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def reps_for(ef: int) -> int:
    return REPS_CHEAP if ef <= CHEAP_LIMIT else REPS_COSTLY


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, required=True, choices=config.OFFLINE_CORPUS_ROWS)
    rows = parser.parse_args().rows
    tag = f"rows{rows:07d}"
    paths = {
        "time": DATA / f"time_{tag}.csv",
        "ext": DATA / f"effort_ext_{tag}.csv",
        "meta": DATA / f"time_meta_{tag}.json",
    }
    for path in paths.values():
        if path.exists():
            raise FileExistsError(f"{path} exists; outputs are not overwritten")
    built_hash = json.loads((DATA / f"meta_{tag}.json").read_text())["graph_sha256"]

    manifest = load_manifest()
    loaded = load_queries(manifest)
    queries = [np.ascontiguousarray(loaded.vectors[q : q + 1]) for q in range(loaded.vectors.shape[0])]
    corpus = load_corpus(rows, manifest)
    truth = load_truth(rows, loaded.dataset_rows, K)
    nq = len(queries)

    info = ann_faiss.library()
    ann_faiss.set_threads(info.max_threads)
    wrapper = ann_faiss.HnswIndex(config.DIMS, config.ANN_HNSW_M, config.ANN_HNSW_EF_CONSTRUCTION)
    for shard in corpus.shards:
        wrapper.add(shard)
    graph_hash = wrapper.graph_sha256()
    if graph_hash != built_hash:
        raise RuntimeError(f"graph hash {graph_hash[:16]} differs from measure.py's {built_hash[:16]}")
    index = wrapper._index
    counters = faiss.cvar.hnsw_stats
    ann_faiss.set_threads(1)
    print(f"built and matched graph {graph_hash[:16]}; searching on 1 thread", flush=True)

    # Untimed pass: warmup, and accuracy of the extended grid.
    ext = []
    for ef in EFFORTS:
        index.hnsw.efSearch = ef
        for q in range(nq):
            counters.reset()
            _, ids = index.search(queries[q], K)
            got = frozenset(int(r) for r in ids[0] if r >= 0)
            ext.append(
                {"ef_search": ef, "query": q, "tol_hits": len(truth.accepted[q] & got), "ndis": counters.ndis}
            )
    pd.DataFrame(ext).to_csv(paths["ext"], index=False)
    print("warmup and accuracy pass done", flush=True)

    load_before = os.getloadavg()
    started = time.perf_counter()
    ef_col: list[int] = []
    rep_col: list[int] = []
    q_col: list[int] = []
    ns_col: list[int] = []
    clock = time.perf_counter_ns
    for rep in range(REPS_CHEAP):
        for ef in EFFORTS:
            if rep >= reps_for(ef):
                continue
            index.hnsw.efSearch = ef
            for q in range(nq):
                x = queries[q]
                t0 = clock()
                index.search(x, K)
                t1 = clock()
                ef_col.append(ef)
                rep_col.append(rep)
                q_col.append(q)
                ns_col.append(t1 - t0)
        print(f"  pass {rep + 1}/{REPS_CHEAP}", flush=True)
    seconds = time.perf_counter() - started
    load_after = os.getloadavg()

    pd.DataFrame({"ef_search": ef_col, "rep": rep_col, "query": q_col, "search_ns": ns_col}).to_csv(
        paths["time"], index=False
    )
    meta = {
        "what": "laptop per-query HNSW search time for the research note; not a paper timing",
        "nominal_rows": rows,
        "corpus_rows": corpus.n_rows,
        "queries": nq,
        "k": K,
        "index": "faiss IndexHNSWFlat, inner product, corpus added in stored order",
        "graph_sha256": graph_hash,
        "search_threads": 1,
        "queries_per_call": 1,
        "clock": "time.perf_counter_ns around index.search, Python binding included",
        "warmup": "one untimed pass of every query at every efSearch",
        "reps": {str(ef): reps_for(ef) for ef in EFFORTS},
        "order": "passes outermost, efSearch interleaved inside each pass, queries in stored order",
        "faiss": info.version,
        "faiss_compile_options": info.compile_options,
        "cpu": sysctl("machdep.cpu.brand_string"),
        "performance_cores": sysctl("hw.perflevel0.physicalcpu"),
        "efficiency_cores": sysctl("hw.perflevel1.physicalcpu"),
        "memory_bytes": sysctl("hw.memsize"),
        "os": platform.platform(),
        "python": platform.python_version(),
        "load_average_before": [round(v, 2) for v in load_before],
        "load_average_after": [round(v, 2) for v in load_after],
        "timed_seconds": round(seconds, 1),
    }
    paths["meta"].write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
