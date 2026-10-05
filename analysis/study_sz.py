"""H5, SZ-family clause: what do SZ3 and SZx reach on the FP32 matrix at the same eps?

Each compressor is run as its own command-line tool, built from source outside
the repository (data/third_party/, see Task 004), at the absolute error bound
the 8-bit code uses. Every corpus shard is written as raw FP32, compressed,
decompressed and compared with the original, so a ratio is only reported
together with the largest error the compressor actually made.

Outputs, under results/offline/:
  compress_sz_rows<N>.csv          one row per (compressor, configuration, shard)
  compress_sz_rows<N>_summary.csv  one row per (compressor, configuration)

Compression timings are not recorded: a laptop's throughput is not a result.
"""

import argparse
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from . import config
from .data_real import load_corpus, load_manifest

THIRD_PARTY_DIR = config.DATA_DIR / "third_party"
DEFAULT_SZ3 = THIRD_PARTY_DIR / "SZ3" / "build_native" / "tools" / "sz3" / "sz3"
DEFAULT_SZX = THIRD_PARTY_DIR / "SZx" / "build_arm64" / "example" / "szx"
SZ3_ALGORITHMS = (
    "ALGO_INTERP_LORENZO",
    "ALGO_LORENZO_REG",
    "ALGO_INTERP",
    "ALGO_NOPRED",
)
SZX_MODES = (1, 2)  # nonblock + serial, blocked + serial
# The compressors work in FP32; the comparison allows one rounding of eps.
BOUND_SLACK = 1e-9


@dataclass(frozen=True, slots=True)
class Run:
    compressor: str
    configuration: str
    layout: str  # how the matrix is presented: "1d" or "2d"


def _source_commit(binary: Path, repo: Path) -> str:
    """Commit of the checkout a binary was built in, when it lies inside it."""
    if repo.resolve() not in binary.resolve().parents:
        return "unknown (binary outside data/third_party)"
    done = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return done.stdout.strip()


def _dims(layout: str, rows: int) -> list[str]:
    """Dimension flags; the first size is the fastest-varying index."""
    if layout == "1d":
        return ["-1", str(rows * config.DIMS)]
    return ["-2", str(config.DIMS), str(rows)]


def _call(command: Sequence[str]) -> None:
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(
            f"{' '.join(command)} exited with {done.returncode}: "
            f"{done.stdout[-400:]} {done.stderr[-400:]}"
        )


def _sz3(
    binary: Path, run: Run, raw: Path, rows: int, eps: float, work: Path
) -> tuple[Path, Path]:
    settings = work / "sz3.config"
    settings.write_text(
        "[GlobalSettings]\n"
        f"CmprAlgo = {run.configuration}\n"
        "ErrorBoundMode = ABS\n"
        f"AbsErrorBound = {eps!r}\n"
    )
    packed, restored = work / "sz3.bin", work / "sz3.out"
    dims = _dims(run.layout, rows)
    command = [str(binary), "-f", "-i", str(raw), "-z", str(packed), *dims]
    _call([*command, "-c", str(settings), "-M", "ABS", repr(eps)])
    _call([str(binary), "-f", "-z", str(packed), "-o", str(restored), *dims])
    return packed, restored


def _szx(
    binary: Path, run: Run, raw: Path, rows: int, eps: float, work: Path
) -> tuple[Path, Path]:
    packed, restored = work / "szx.bin", work / "szx.out"
    dims = _dims(run.layout, rows)
    mode = run.configuration.removeprefix("mode")
    command = [str(binary), "-z", str(packed), "-f", "-m", mode, "-i", str(raw)]
    _call([*command, "-M", "ABS", "-A", repr(eps), *dims])
    _call(
        [str(binary), "-x", str(restored), "-f", "-m", mode, "-s", str(packed), *dims]
    )
    return packed, restored


def _max_abs_error(original: npt.NDArray[np.float32], restored: Path) -> float:
    back = np.fromfile(restored, dtype=np.float32)
    if back.size != original.size:
        raise ValueError(
            f"{restored}: {back.size:,} values restored, {original.size:,} expected"
        )
    wide = original.ravel().astype(np.float64)
    return float(np.abs(wide - back.astype(np.float64)).max())


def run(
    nominal_rows: int, eps: float, sz3: Path | None, szx: Path | None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    corpus = load_corpus(nominal_rows, load_manifest())
    plans: list[tuple[Run, Path, str]] = []
    if sz3 is not None:
        commit = _source_commit(sz3, THIRD_PARTY_DIR / "SZ3")
        for algorithm in SZ3_ALGORITHMS:
            for layout in ("1d", "2d"):
                plans.append((Run("SZ3", algorithm, layout), sz3, commit))
    if szx is not None:
        commit = _source_commit(szx, THIRD_PARTY_DIR / "SZx")
        for mode in SZX_MODES:
            plans.append((Run("SZx", f"mode{mode}", "1d"), szx, commit))
    if not plans:
        raise ValueError("no compressor binary was given")

    rows: list[dict[str, float | int | str | bool]] = []
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=config.DATA_DIR) as scratch:
        work = Path(scratch)
        raw = work / "shard.f32"
        for index, shard in enumerate(corpus.shards):
            block = np.ascontiguousarray(shard, dtype=np.float32)
            block.tofile(raw)
            for plan, binary, commit in plans:
                compress = _sz3 if plan.compressor == "SZ3" else _szx
                packed, restored = compress(
                    binary, plan, raw, block.shape[0], eps, work
                )
                error = _max_abs_error(block, restored)
                if error > eps + BOUND_SLACK:
                    raise ValueError(
                        f"{plan.compressor} {plan.configuration} ({plan.layout}) made "
                        f"an error of {error!r}, above the bound {eps!r}: its ratio "
                        "is not at the stated error and is not recorded"
                    )
                rows.append(
                    {
                        "nominal_rows": nominal_rows,
                        "corpus_rows": corpus.n_rows,
                        "eps": eps,
                        "compressor": plan.compressor,
                        "source_commit": commit,
                        "configuration": plan.configuration,
                        "layout": plan.layout,
                        "shard": index,
                        "shard_rows": int(block.shape[0]),
                        "raw_bytes": int(block.nbytes),
                        "compressed_bytes": packed.stat().st_size,
                        "max_abs_err": error,
                        "bound_ok": error <= eps + BOUND_SLACK,
                    }
                )
                packed.unlink()
                restored.unlink()
    per_shard = pd.DataFrame(rows)
    keys = ["nominal_rows", "corpus_rows", "eps", "compressor", "source_commit"]
    keys += ["configuration", "layout"]
    summary = per_shard.groupby(keys, sort=False, as_index=False).agg(
        shards=("shard", "count"),
        raw_bytes=("raw_bytes", "sum"),
        compressed_bytes=("compressed_bytes", "sum"),
        max_abs_err=("max_abs_err", "max"),
        bound_ok=("bound_ok", "all"),
    )
    summary["ratio_vs_fp32"] = summary["raw_bytes"] / summary["compressed_bytes"]
    summary["bits_per_element"] = 32.0 / summary["ratio_vs_fp32"]
    return per_shard, summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, required=True, help="nominal corpus rows")
    parser.add_argument("--eps", type=float, required=True, help="the chosen eps")
    parser.add_argument("--sz3", type=Path, default=DEFAULT_SZ3, help="sz3 binary")
    parser.add_argument("--szx", type=Path, default=DEFAULT_SZX, help="szx binary")
    args = parser.parse_args(argv)
    rows: int = args.rows
    eps: float = args.eps
    binaries: list[Path | None] = []
    for path in (args.sz3, args.szx):
        if not Path(path).is_file():
            raise FileNotFoundError(
                f"{path} not found. Both compressors are part of one results file; "
                "build them as Task 004, section 12.3 describes, or give the path."
            )
        binaries.append(Path(path))
    config.OFFLINE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stem = config.OFFLINE_RESULTS_DIR / f"compress_sz_rows{rows:07d}"
    outputs = (Path(f"{stem}.csv"), Path(f"{stem}_summary.csv"))
    for path in outputs:
        if path.exists():
            raise FileExistsError(
                f"{path} exists; results are not overwritten. Move it aside to rerun."
            )
    per_shard, summary = run(rows, eps, binaries[0], binaries[1])
    per_shard.to_csv(outputs[0], index=False)
    summary.to_csv(outputs[1], index=False)
    shown = ["compressor", "configuration", "layout", "ratio_vs_fp32"]
    shown += ["bits_per_element", "max_abs_err", "bound_ok"]
    print(summary[shown].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
