"""Follow-up to H8: does rescoring a wider HNSW window recover the missed neighbours?

One HNSW build over the offline study's corpus, with the index and scoring rule
of analysis/study_ann.py (FAISS IndexHNSWFlat by inner product, M = 16,
efConstruction = 64, corpus added in stored order, which is build A there), and
the 1,000 held-out queries. Three measurements on that one build:

  effort   HNSW's own top 10 at each efSearch of the H8 grid
  window   HNSW asked for W rows, all W rescored exactly in FP64, top 10 kept
  misses   every true top-10 row HNSW missed at efSearch 40: its exact rank,
           its margin above the tenth score, its in-degree in the layer-0
           graph, whether the entry point can reach it, and the smallest
           efSearch on a doubling ladder at which the search returns it

A row whose distance the search computes is always returned when it belongs to
the true top 10, since it beats every row outside the top 10. Searching with
k = 10 at a larger efSearch is therefore enough to tell when a row is reached.

This is not the registered H8 run of Task 008 and writes nothing under results/.
Outputs go to ../data/ and are never overwritten.

From the repository root:
    PYTHONPATH=. uv run --project analysis python \
        docs/research/2026-10-27_hnsw_window_check/scripts/measure.py --rows 1000000
"""

import argparse
import json
import platform
import time
from pathlib import Path

import faiss
import numpy as np
import numpy.typing as npt
import pandas as pd

from analysis import ann_faiss, config
from analysis.data_real import load_corpus, load_manifest, load_queries
from analysis.oracle import load_top_k, top_k_path
from analysis.study_ann import CorpusRows, fp64_scores, load_truth

K = config.TOP_K
EFFORTS = config.ANN_HNSW_EF_SEARCH  # 10 .. 640, the H8 grid
DEFAULT_EF = config.ANN_HNSW_DEFAULT_EF_SEARCH  # 40
WINDOW_EFFORTS = (DEFAULT_EF, 160)
WINDOWS = (10, 31, 101)  # 31 and 101: the median and widest certified window at 10^6
LADDER = tuple(80 * 2**i for i in range(12))  # 80 .. 163,840
DATA = Path(__file__).resolve().parent.parent / "data"


def out(name: str, rows: int) -> Path:
    path = DATA / f"{name}_rows{rows:07d}.csv"
    if path.exists():
        raise FileExistsError(f"{path} exists; outputs are not overwritten")
    return path


def layer0_graph(index: ann_faiss.HnswIndex) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_], int]:
    """In-degree of every node in layer 0, reachability from the entry point, the link cap."""
    hnsw = index._index.hnsw
    nbrs = faiss.vector_to_array(hnsw.neighbors)
    offs = faiss.vector_to_array(hnsw.offsets).astype(np.int64)
    cap = int(hnsw.cum_nb_neighbors(1) - hnsw.cum_nb_neighbors(0))
    n = index.rows
    lists = nbrs[offs[:n, None] + np.arange(cap)[None, :]].astype(np.int64)
    in_deg = np.bincount(lists[lists >= 0], minlength=n)
    seen = np.zeros(n, dtype=bool)
    frontier = np.array([hnsw.entry_point], dtype=np.int64)
    seen[frontier] = True
    while frontier.size:
        nxt = lists[frontier].ravel()
        nxt = np.unique(nxt[nxt >= 0])
        nxt = nxt[~seen[nxt]]
        seen[nxt] = True
        frontier = nxt
    return in_deg, seen, cap


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, required=True, choices=config.OFFLINE_CORPUS_ROWS)
    rows = parser.parse_args().rows
    paths = {name: out(name, rows) for name in ("effort", "window", "misses")}
    meta_path = DATA / f"meta_rows{rows:07d}.json"
    if meta_path.exists():
        raise FileExistsError(f"{meta_path} exists; outputs are not overwritten")
    DATA.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest()
    loaded = load_queries(manifest)
    queries = loaded.vectors
    corpus = load_corpus(rows, manifest)
    vectors = CorpusRows(corpus)
    truth = load_truth(rows, loaded.dataset_rows, K)
    saved = load_top_k(top_k_path(rows, config.ORACLE_TOP_K))
    nq = queries.shape[0]

    info = ann_faiss.library()
    ann_faiss.set_threads(info.max_threads)
    started = time.perf_counter()
    index = ann_faiss.HnswIndex(config.DIMS, config.ANN_HNSW_M, config.ANN_HNSW_EF_CONSTRUCTION)
    for shard in corpus.shards:
        index.add(shard)
    build_seconds = time.perf_counter() - started
    print(f"built {index.rows:,} rows in {build_seconds:.0f} s", flush=True)

    # 1. HNSW's own top 10 across the effort grid.
    effort_rows = []
    own: dict[tuple[int, int], frozenset[int]] = {}
    for ef in EFFORTS:
        for q in range(nq):
            hit = index.search(queries[q], K, ef)
            got = frozenset(int(r) for r in hit.ids if r >= 0)
            own[(ef, q)] = got
            effort_rows.append(
                {"ef_search": ef, "query": q, "tol_hits": len(truth.accepted[q] & got), "ndis": hit.ndis}
            )
    pd.DataFrame(effort_rows).to_csv(paths["effort"], index=False)
    print("effort sweep done", flush=True)

    # 2. Ask for W rows, rescore all W exactly, keep the best 10.
    window_rows = []
    for ef in WINDOW_EFFORTS:
        for w in WINDOWS:
            for q in range(nq):
                hit = index.search(queries[q], w, max(ef, w))
                ids = [int(r) for r in hit.ids if r >= 0]
                exact = fp64_scores(queries[q], ids, truth.scores[q], vectors)
                top = frozenset(r for _, r in sorted(zip(exact, ids), reverse=True)[:K])
                if ef not in EFFORTS:
                    raise ValueError(f"efSearch {ef} is not on the effort grid")
                window_rows.append(
                    {
                        "ef_search": ef,
                        "window": w,
                        "ef_effective": max(ef, w),
                        "query": q,
                        "tol_hits": len(truth.accepted[q] & top),
                        "same_as_own_top10": int(top == own[(ef, q)]),
                        "ndis": hit.ndis,
                    }
                )
    pd.DataFrame(window_rows).to_csv(paths["window"], index=False)
    print("window test done", flush=True)

    # 3. Anatomy of every row missed at the default effort.
    in_deg, reachable, cap = layer0_graph(index)
    miss_rows = []
    for q in range(nq):
        got = own[(DEFAULT_EF, q)]
        if len(truth.accepted[q] & got) == K:
            continue
        tenth = float(truth.tenth[q])
        missed = [
            (rank, row)
            for rank, row in enumerate(saved.indices[q][:K].tolist(), start=1)
            if row not in got
        ]
        found: dict[int, tuple[int, int]] = {}
        for ef in LADDER:
            hit = index.search(queries[q], K, ef)
            ids = set(int(r) for r in hit.ids)
            for _, row in missed:
                if row not in found and row in ids:
                    found[row] = (ef, hit.ndis)
            if len(found) == len(missed):
                break
        for rank, row in missed:
            ef_found, reads = found.get(row, (-1, -1))
            miss_rows.append(
                {
                    "query": q,
                    "rank": rank,
                    "margin_above_s10": float(saved.scores[q][rank - 1]) - tenth,
                    "in_degree": int(in_deg[row]),
                    "reachable": int(reachable[row]),
                    "ef_found": ef_found,
                    "ndis_at_found": reads,
                }
            )
    pd.DataFrame(miss_rows).to_csv(paths["misses"], index=False)
    print(f"misses done: {len(miss_rows)} rows", flush=True)

    meta = {
        "what": "follow-up to H8; not the registered Task 008 run",
        "nominal_rows": rows,
        "corpus_rows": corpus.n_rows,
        "queries": nq,
        "k": K,
        "index": "faiss IndexHNSWFlat, inner product, corpus added in stored order",
        "m": config.ANN_HNSW_M,
        "ef_construction": config.ANN_HNSW_EF_CONSTRUCTION,
        "graph_sha256": index.graph_sha256(),
        "layer0_link_cap": cap,
        "in_degree_median": float(np.median(in_deg)),
        "in_degree_zero": int((in_deg == 0).sum()),
        "unreachable_from_entry": int((~reachable).sum()),
        "tie_tolerance": config.ANN_TIE_TOLERANCE,
        "faiss": info.version,
        "threads": info.max_threads,
        "machine": platform.machine(),
        "build_seconds_context_only": round(build_seconds, 1),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
