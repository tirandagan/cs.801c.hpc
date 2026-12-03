"""Hand-written questions through exact search, the certified 8-bit window and HNSW.

For the talk's "what top K looks like in RAG" slide. Each question is embedded
with the dataset's own model (OpenAI text-embedding-3-large shortened to 1,536
dimensions, then normalised), and scored against the 10^6 corpus (999,000 rows)
three ways:

- exact: FP64 dot products with every stored FP32 vector (the oracle);
- certified: the 8-bit code at the study's eps, the window of every row whose
  coarse score is within 2 * bound of the 10th, rescored exactly;
- HNSW: FAISS IndexHNSWFlat at pgvector's defaults (M = 16, efConstruction = 64,
  efSearch = 40), built over the corpus in corpus order, as in Task 008.

The output is an illustration for a slide, not a measurement for the paper: the
questions come from outside the corpus, which the paper defers (spec v3 §20).

Needs OPENAI_API_KEY in the environment, the HF parquet in data/hf and the
shards in data/shards (analysis.data_real). Writes
results/offline/rag_example_<UTC stamp>.json, a new file on every run.

    uv run --project analysis python -m analysis.rag_example
    uv run --project analysis python -m analysis.rag_example --question "..." --question "..."
"""

import argparse
import json
import os
import time
import urllib.request
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
import pyarrow.parquet as pq

from . import ann_faiss, config, data_real, quantize

NOMINAL_ROWS: Final = 1_000_000
K: Final = 10
DEPTH: Final = 30  # rows of the exact ranking recorded per question
EPS: Final = 0.0006991303342533862  # src/main.cpp kDefaultEps
MODEL: Final = "text-embedding-3-large"
ROUTE: Final = "requesty"
ROUTE_BASE_URL: Final = "https://router.requesty.ai/v1"
ROUTE_MODEL: Final = "openai/text-embedding-3-large"
TEXT_CHARS: Final = 400
DEFAULT_QUESTIONS: Final[tuple[str, ...]] = (
    "What are the five Great Lakes of North America?",
    "Which national parks are in Utah?",
    "Who were the astronauts on the Apollo 11 mission?",
    "Which presidents are carved into Mount Rushmore?",
    "What are the five boroughs of New York City?",
    "Which universities are in the Ivy League?",
    "Which teams play in the AFC East division of the NFL?",
    "Who were the members of the Beatles?",
)


def embed(questions: Sequence[str]) -> npt.NDArray[np.float32]:
    key = os.environ.get("REQUESTY_API_KEY")
    if not key:
        raise SystemExit("REQUESTY_API_KEY is not set")
    body = json.dumps({"model": ROUTE_MODEL, "input": list(questions), "dimensions": config.DIMS})
    req = urllib.request.Request(
        f"{ROUTE_BASE_URL}/embeddings",
        data=body.encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        payload = json.loads(resp.read())
    rows = sorted(payload["data"], key=lambda d: int(d["index"]))
    vecs = np.array([r["embedding"] for r in rows], dtype=np.float64)
    width = vecs.shape[1]
    if width == 3072:  # dimensions ignored: shorten as OpenAI's dimensions parameter does
        vecs = vecs[:, : config.DIMS]
    elif width != config.DIMS:
        raise SystemExit(f"embeddings are {width}-d, expected {config.DIMS} or 3072")
    print(f"embedding width returned: {width}", flush=True)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs.astype(np.float32)


def passages(dataset_rows: Sequence[int]) -> dict[int, tuple[str, str]]:
    """(title, text) of the given dataset rows, from the source parquet."""
    manifest = json.loads(config.MANIFEST_PATH.read_text())
    wanted = sorted(set(dataset_rows))
    found: dict[int, tuple[str, str]] = {}
    for source in manifest["dataset"]["source_files"]:
        first = int(source["first_dataset_row"])
        stop = first + int(source["rows_used"])
        inside = [r for r in wanted if first <= r < stop]
        if not inside:
            continue
        table = pq.read_table(config.HF_DIR / source["path"], columns=["title", "text"])
        titles = table.column("title").to_pylist()
        texts = table.column("text").to_pylist()
        for r in inside:
            found[r] = (str(titles[r - first]), str(texts[r - first]))
    missing = [r for r in wanted if r not in found]
    if missing:
        raise SystemExit(f"no source file holds dataset rows {missing}")
    return found


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--question", action="append", help="repeatable; default: built-in list")
    parser.add_argument("--threads", type=int, default=0, help="FAISS threads; 0 = library default")
    args = parser.parse_args(argv)
    questions: list[str] = args.question or list(DEFAULT_QUESTIONS)

    t0 = time.time()
    q = embed(questions)
    print(f"embedded {len(questions)} questions", flush=True)

    manifest = data_real.load_manifest()
    corpus = data_real.load_corpus(NOMINAL_ROWS, manifest)
    n = corpus.n_rows
    stats = quantize.corpus_stats(corpus.shards)
    code = quantize.encode(corpus.shards, stats.centre, EPS)
    coarse = quantize.coarse_scores(code, q)
    bound = quantize.score_bound(code, q)
    print(f"encoded {n} rows; {time.time() - t0:.0f} s", flush=True)

    exact = np.empty((len(questions), n), dtype=np.float64)
    q64 = q.astype(np.float64)
    start = 0
    for shard in corpus.shards:
        rows = shard.shape[0]
        for a in range(0, rows, 65_536):
            block = np.asarray(shard[a : a + 65_536], dtype=np.float64)
            exact[:, start + a : start + a + block.shape[0]] = q64 @ block.T
        start += rows

    if args.threads:
        ann_faiss.set_threads(args.threads)
    index = ann_faiss.HnswIndex(config.DIMS, config.ANN_HNSW_M, config.ANN_HNSW_EF_CONSTRUCTION)
    for shard in corpus.shards:
        index.add(np.asarray(shard, dtype=np.float32))
    print(f"HNSW built; {time.time() - t0:.0f} s", flush=True)

    records = []
    all_rows: set[int] = set()
    for i, question in enumerate(questions):
        order = np.argsort(-exact[i], kind="stable")
        corder = np.argsort(-coarse[i], kind="stable")
        crank = np.empty(n, dtype=np.int64)
        crank[corder] = np.arange(1, n + 1)
        kth = float(coarse[i, corder[K - 1]])
        threshold = kth - 2.0 * float(bound[i])
        window = np.flatnonzero(coarse[i] >= threshold)
        certified = window[np.argsort(-exact[i, window], kind="stable")[:K]]
        hit = index.search(q[i], K, config.ANN_HNSW_DEFAULT_EF_SEARCH)
        hnsw = [int(r) for r in hit.ids if r >= 0]
        top = [int(r) for r in order[:DEPTH]]
        shown = sorted(set(top) | set(hnsw))
        all_rows.update(int(corpus.dataset_rows[r]) for r in shown)
        records.append(
            {
                "question": question,
                "bound": float(bound[i]),
                "kth_coarse": kth,
                "threshold": threshold,
                "window": int(window.size),
                "certified_equals_exact": set(certified.tolist()) == set(top[:K]),
                "plain_8bit_top10_exact": set(corder[:K].tolist()) == set(top[:K]),
                "hnsw_ef_search": config.ANN_HNSW_DEFAULT_EF_SEARCH,
                "hnsw_ids": hnsw,
                "hnsw_found_of_10": len(set(hnsw) & set(top[:K])),
                "rows": [
                    {
                        "corpus_row": r,
                        "dataset_row": int(corpus.dataset_rows[r]),
                        "exact_rank": int(np.flatnonzero(order == r)[0]) + 1 if r in top else None,
                        "exact": float(exact[i, r]),
                        "coarse": float(coarse[i, r]),
                        "coarse_rank": int(crank[r]),
                        "in_window": bool(coarse[i, r] >= threshold),
                        "hnsw_rank": hnsw.index(r) + 1 if r in hnsw else None,
                    }
                    for r in shown
                ],
            }
        )

    text = passages(sorted(all_rows))
    for rec in records:
        for row in rec["rows"]:
            title, body = text[row["dataset_row"]]
            row["title"] = title
            row["text"] = body[:TEXT_CHARS]
        rec["rows"].sort(key=lambda r: -r["exact"])

    stamp = datetime.now(UTC).strftime("%Y-%m-%d_%H%M%S")
    out = config.OFFLINE_RESULTS_DIR / f"rag_example_{stamp}.json"
    payload = {
        "description": "Hand-written questions vs the 10^6 corpus: exact, certified 8-bit window, HNSW at pgvector defaults. Slide illustration, not a paper measurement.",
        "model": ROUTE_MODEL,
        "route": {"name": ROUTE, "base_url": ROUTE_BASE_URL},
        "dims": config.DIMS,
        "corpus_rows": n,
        "eps": EPS,
        "k": K,
        "hnsw": {"m": config.ANN_HNSW_M, "ef_construction": config.ANN_HNSW_EF_CONSTRUCTION, "ef_search": config.ANN_HNSW_DEFAULT_EF_SEARCH},
        "created_utc": stamp,
        "questions": records,
    }
    Path(out).write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for rec in records:
        print(f"\n{rec['question']}  window={rec['window']}  HNSW {rec['hnsw_found_of_10']}/10  plain8bit_exact={rec['plain_8bit_top10_exact']}")
        for row in rec["rows"][:12]:
            print(f"  {row['exact_rank'] or '-':>3} {row['exact']:.4f} c{row['coarse_rank']:<4} h{row['hnsw_rank'] or '-':<3} {row['title'][:60]}")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
