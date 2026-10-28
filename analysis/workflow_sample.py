"""One real query through the 8-bit pipeline, for the workflow figure.

The figure in docs/paper/ieee/figures/workflow.tex shows the GPU query step by
step with real samples: three stored passages and their FP32 values, the same
values as 8-bit codes, the query's certified window and its exact top ten.
This module computes those samples on the laptop, in the offline study's
arithmetic, and checks them against what the study recorded:

- the query is the first held-out query whose certified window at K = 10 has
  the median width of the 10^6 corpus (results/offline/window_rows1000000_chosen.csv);
- its window width must equal the recorded one;
- the top ten from rescoring the window must equal the FP64 oracle's
  (results/offline/oracle_rows1000000_top100.npz).

Outputs: results/offline/workflow_sample_rows1000000.json (a lab record, never
overwritten) and docs/paper/ieee/figures/workflow_sample.tex (macros the figure
reads, regenerated from the JSON on every run).

    uv run --project analysis python -m analysis.workflow_sample
"""

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
import pandas as pd
import pyarrow.parquet as pq

from . import config, data_real, quantize

NOMINAL_ROWS: Final = 1_000_000
WINDOW_CSV: Final = config.OFFLINE_RESULTS_DIR / "window_rows1000000_chosen.csv"
ORACLE_NPZ: Final = config.OFFLINE_RESULTS_DIR / "oracle_rows1000000_top100.npz"
SAMPLE_JSON: Final = config.OFFLINE_RESULTS_DIR / "workflow_sample_rows1000000.json"
FIGURE_DIR: Final = config.REPO_ROOT / "docs" / "paper" / "ieee" / "figures"
SAMPLE_TEX: Final = FIGURE_DIR / "workflow_sample.tex"
SHOWN_DIMS: Final = 4  # leading dimensions printed for each sample vector
SHOWN_CORPUS_ROWS: Final = 3  # stored passages printed in the first box
TITLE_CHARS: Final = 40  # titles of the top ten are cut to this length
ROW_TITLE_CHARS: Final = 24  # titles of the stored passages in the first box
QUERY_TITLE_CHARS: Final = 60
CELLS: Final = 3  # leading values shown per sample vector in the figure
TEX_SPECIALS: Final = str.maketrans(
    {
        "#": r"\#",
        "%": r"\%",
        "&": r"\&",
        "_": r"\_",
        "$": r"\$",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
        "\\": r"\textbackslash{}",
    }
)


class SampleError(Exception):
    """The sample disagrees with the offline study's records."""


@dataclass(frozen=True, slots=True)
class Passage:
    corpus_row: int
    dataset_row: int
    title: str
    fp32: list[float]  # the first SHOWN_DIMS stored values
    codes: list[int]  # their 8-bit codes


@dataclass(frozen=True, slots=True)
class Match:
    rank: int
    corpus_row: int
    dataset_row: int
    title: str
    exact: float  # FP64 score
    coarse: float  # score from the 8-bit codes
    coarse_rank: int  # 1-based rank among all coarse scores


@dataclass(frozen=True, slots=True)
class Sample:
    nominal_rows: int
    corpus_rows: int
    dims: int
    k: int
    eps: float
    query_index: int
    query_dataset_row: int
    query_title: str
    bound: float  # delta_q = eps * ||q||_1
    kth_coarse: float
    threshold: float  # kth_coarse - 2 * bound
    window: int
    window_recorded: int
    exception_rows: int
    centre: list[float]  # the first SHOWN_DIMS per-dimension means
    passages: list[Passage]
    top: list[Match]


def _refuse_overwrite(path: Path) -> None:
    if path.exists():
        raise FileExistsError(
            f"{path} exists; results files are lab records. Move it aside to rerun."
        )


def chosen_query(window: pd.DataFrame, k: int) -> tuple[int, float, int]:
    """First query whose certified window has the median width at K = k."""
    # The code the GPU runs: one global bin width, 8 bits. The file also holds the
    # per-dimension variant and the other widths of the bit ladder.
    rows = window[
        (window["family"] == "global")
        & (window["bits"] == 8)
        & (window["k"] == k)
        & (window["cert_ok"] == 1)
    ]
    if rows.empty:
        raise SampleError(f"{WINDOW_CSV}: no certified row at k = {k}")
    median = float(rows["w_cert"].median())
    at_median = rows[rows["w_cert"] == round(median)].sort_values("query")
    if at_median.empty:
        raise SampleError(f"{WINDOW_CSV}: no query has the median window {median}")
    first = at_median.iloc[0]
    return int(first["query"]), float(first["eps"]), int(first["w_cert"])


def corpus_row(corpus: data_real.Corpus, row: int) -> npt.NDArray[np.float64]:
    """One corpus row in float64, read from its memory-mapped shard."""
    for shard in corpus.shards:
        if row < shard.shape[0]:
            return np.asarray(shard[row], dtype=np.float64)
        row -= shard.shape[0]
    raise SampleError(f"corpus row out of range: {row}")


def titles(dataset_rows: Sequence[int], manifest_path: Path) -> dict[int, str]:
    """Titles of the given dataset rows, read from the source parquet files."""
    manifest = json.loads(manifest_path.read_text())
    sources = manifest["dataset"]["source_files"]
    wanted = sorted(set(dataset_rows))
    found: dict[int, str] = {}
    for source in sources:
        first = int(source["first_dataset_row"])
        stop = first + int(source["rows_used"])
        inside = [row for row in wanted if first <= row < stop]
        if not inside:
            continue
        table = pq.read_table(config.HF_DIR / source["path"], columns=["title"])
        column = table.column("title").to_pylist()
        for row in inside:
            found[row] = str(column[row - first])
    missing = [row for row in wanted if row not in found]
    if missing:
        raise SampleError(f"no source file holds dataset rows {missing}")
    return found


def compute(k: int) -> Sample:
    window = pd.read_csv(WINDOW_CSV)
    query_index, eps, window_recorded = chosen_query(window, k)

    manifest = data_real.load_manifest()
    queries = data_real.load_queries(manifest)
    corpus = data_real.load_corpus(NOMINAL_ROWS, manifest)
    stats = quantize.corpus_stats(corpus.shards)
    code = quantize.encode(corpus.shards, stats.centre, eps)

    query: npt.NDArray[np.float32] = queries.vectors[query_index : query_index + 1]
    coarse = quantize.coarse_scores(code, query)[0]
    bound = float(quantize.score_bound(code, query)[0])
    order = np.argsort(-coarse, kind="stable")
    kth = float(coarse[order[k - 1]])
    threshold = kth - 2.0 * bound
    members = np.flatnonzero(coarse >= threshold)
    if members.size != window_recorded:
        raise SampleError(
            f"query {query_index}: window of {members.size} rows, but "
            f"{WINDOW_CSV.name} recorded {window_recorded}"
        )

    q64 = query[0].astype(np.float64)
    exact = np.array([corpus_row(corpus, int(r)) @ q64 for r in members])
    best = members[np.argsort(-exact, kind="stable")[:k]]

    oracle = np.load(ORACLE_NPZ)
    oracle_rows = oracle["indices"][query_index, :k]
    if set(best.tolist()) != set(oracle_rows.tolist()):
        raise SampleError(
            f"query {query_index}: rescored top {k} {sorted(best.tolist())} "
            f"differs from the oracle's {sorted(oracle_rows.tolist())}"
        )

    coarse_rank = np.empty(coarse.size, dtype=np.int64)
    coarse_rank[order] = np.arange(1, coarse.size + 1)
    shown = list(range(SHOWN_CORPUS_ROWS))
    query_row = int(queries.dataset_rows[query_index])
    names = titles(
        [query_row]
        + [int(corpus.dataset_rows[r]) for r in shown]
        + [int(corpus.dataset_rows[r]) for r in best],
        config.MANIFEST_PATH,
    )
    passages = [
        Passage(
            corpus_row=r,
            dataset_row=int(corpus.dataset_rows[r]),
            title=names[int(corpus.dataset_rows[r])],
            fp32=[float(v) for v in corpus_row(corpus, r)[:SHOWN_DIMS]],
            codes=[int(c) for c in code.codes[r, :SHOWN_DIMS]],
        )
        for r in shown
    ]
    top = [
        Match(
            rank=i + 1,
            corpus_row=int(r),
            dataset_row=int(corpus.dataset_rows[r]),
            title=names[int(corpus.dataset_rows[r])],
            exact=float(corpus_row(corpus, int(r)) @ q64),
            coarse=float(coarse[r]),
            coarse_rank=int(coarse_rank[r]),
        )
        for i, r in enumerate(best)
    ]
    return Sample(
        nominal_rows=NOMINAL_ROWS,
        corpus_rows=corpus.n_rows,
        dims=config.DIMS,
        k=k,
        eps=eps,
        query_index=query_index,
        query_dataset_row=query_row,
        query_title=names[query_row],
        bound=bound,
        kth_coarse=kth,
        threshold=threshold,
        window=int(members.size),
        window_recorded=window_recorded,
        exception_rows=code.exception_rows,
        centre=[float(v) for v in stats.centre[:SHOWN_DIMS]],
        passages=passages,
        top=top,
    )


def tex_title(title: str, limit: int = TITLE_CHARS) -> str:
    """A title cut to ``limit`` characters and escaped for LaTeX."""
    if len(title) <= limit:
        return title.translate(TEX_SPECIALS)
    return title[: limit - 1].rstrip().translate(TEX_SPECIALS) + r"\ldots{}"


def tex_number(value: float, decimals: int) -> str:
    text = f"{value:.{decimals}f}"
    return text.replace("-", "$-$") if text.startswith("-") else text


def tex_cells(values: Sequence[str]) -> str:
    """Values as the cells of one tabular row."""
    return " & ".join(values)


def macros(sample: Sample) -> Mapping[str, str]:
    """The figure's macros: \\wf<name>{} -> text, every value from the sample."""
    out: dict[str, str] = {
        "QueryTitle": tex_title(sample.query_title, QUERY_TITLE_CHARS),
        "Window": f"{sample.window:,}".replace(",", "{,}"),
        "Bound": tex_number(sample.bound, 4),
        "TwoBound": tex_number(2.0 * sample.bound, 4),
        "Kth": tex_number(sample.kth_coarse, 4),
        "Threshold": tex_number(sample.threshold, 4),
    }
    for i, passage in enumerate(sample.passages, start=1):
        letter = "ABC"[i - 1]
        out[f"Row{letter}"] = f"{passage.corpus_row:,}".replace(",", "{,}")
        out[f"Row{letter}Title"] = tex_title(passage.title, ROW_TITLE_CHARS)
        out[f"Row{letter}FpCells"] = tex_cells(
            [tex_number(v, 4) for v in passage.fp32[:CELLS]]
        )
        out[f"Row{letter}CodeCells"] = tex_cells(
            [str(c).replace("-", "$-$") for c in passage.codes[:CELLS]]
        )
    for match in sample.top:
        tag = "Top" + "ABCDEFGHIJ"[match.rank - 1]
        out[f"{tag}Title"] = tex_title(match.title)
        out[f"{tag}Exact"] = tex_number(match.exact, 4)
        out[f"{tag}Coarse"] = tex_number(match.coarse, 4)
        out[f"{tag}CoarseRank"] = str(match.coarse_rank)
    return out


def write_tex(sample: Sample, path: Path) -> None:
    lines = [
        "% workflow_sample.tex -- GENERATED by analysis/workflow_sample.py from",
        f"% {SAMPLE_JSON.relative_to(config.REPO_ROOT)}. Do not edit by hand.",
        f"% Query {sample.query_index} (dataset row {sample.query_dataset_row}), "
        f"K = {sample.k}, eps = {sample.eps!r}.",
    ]
    for name, value in macros(sample).items():
        lines.append(f"\\newcommand{{\\wf{name}}}{{{value}}}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_sample(path: Path) -> Sample:
    raw = json.loads(path.read_text())
    raw["passages"] = [Passage(**p) for p in raw["passages"]]
    raw["top"] = [Match(**m) for m in raw["top"]]
    return Sample(**raw)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--tex-only",
        action="store_true",
        help="rewrite the figure's macros from the recorded JSON without recomputing",
    )
    args = parser.parse_args(argv)
    if args.tex_only:
        sample = load_sample(SAMPLE_JSON)
    else:
        _refuse_overwrite(SAMPLE_JSON)
        sample = compute(config.TOP_K)
        SAMPLE_JSON.write_text(json.dumps(asdict(sample), indent=2) + "\n")
        print(f"wrote {SAMPLE_JSON}")
    write_tex(sample, SAMPLE_TEX)
    print(f"wrote {SAMPLE_TEX}")
    print(
        f"query {sample.query_index}: {sample.query_title!r}, window "
        f"{sample.window} rows, bound {sample.bound:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
