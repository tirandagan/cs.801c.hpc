"""Print the paper's four concept figures to PDF (Task 006, Phase 2).

The figures are drawn on a design canvas as absolutely positioned HTML, at
twice print size. A snapshot of each artboard is kept beside the paper in
docs/paper/midterm/figures/src/. This module wraps each snapshot in a page of the
artboard's exact size, prints it with headless Chrome, and converts the text
to outlines with Ghostscript, so the PDF carries no Type 3 font into the paper.

Output: docs/paper/midterm/figures/concept-<n>-<slug>.pdf, one page each.

Needs Google Chrome (or Chromium), Ghostscript, and a network connection for
the web fonts the artboards name. When ``pdffonts`` is installed the fonts
Chrome actually used are checked, and a silent fallback is an error.

Usage, from the repository root:
    uv run --project analysis python -m analysis.export_concept_figures
"""

import argparse
import re
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from . import config

SOURCE_DIR: Final = config.FIGURES_DIR / "src"
# Artboard file -> name of the PDF the paper includes.
BOARDS: Final[dict[str, str]] = {
    "Main.dc.html": "concept-1-pipeline",
    "Fig2-Quantizer.dc.html": "concept-2-quantizer",
    "Fig3-Window.dc.html": "concept-3-window",
    "Fig4-Kernels.dc.html": "concept-4-kernels",
}
CHROME_CANDIDATES: Final = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "google-chrome",
    "chromium",
    "chromium-browser",
)
# Families every artboard is set in; a print without them used a fallback face.
REQUIRED_FONTS: Final = ("Saira", "IBMPlexSans")
FONT_WAIT_MS: Final = 15_000


def _find(candidates: Sequence[str], what: str) -> str:
    for candidate in candidates:
        found = candidate if Path(candidate).is_file() else shutil.which(candidate)
        if found:
            return found
    raise FileNotFoundError(f"{what} not found; looked for {', '.join(candidates)}")


def standalone_page(board: Path) -> str:
    """The artboard's content as a page of exactly the artboard's size."""
    text = board.read_text(encoding="utf-8")
    helmet = re.search(r"<helmet>(.*?)</helmet>", text, re.DOTALL)
    body = re.search(r"</helmet>(.*?)</x-dc>", text, re.DOTALL)
    if helmet is None or body is None:
        raise ValueError(f"{board}: no <helmet> ... </x-dc> content found")
    size = re.search(r"width: (\d+)px; height: (\d+)px", body.group(1))
    if size is None:
        raise ValueError(f"{board}: the root element states no pixel size")
    width, height = size.groups()
    style = (
        f"@page {{ size: {width}px {height}px; margin: 0 }} "
        "html, body { margin: 0; padding: 0 } "
        "* { -webkit-print-color-adjust: exact; print-color-adjust: exact }"
    )
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f"{helmet.group(1)}<style>{style}</style></head>"
        f"<body>{body.group(1)}</body></html>"
    )


def _run(command: Sequence[str]) -> str:
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(
            f"{command[0]} exited with {done.returncode}: {done.stderr[-400:]}"
        )
    return done.stdout


def export(board: Path, out: Path, chrome: str, ghostscript: str, work: Path) -> None:
    page = work / f"{out.stem}.html"
    printed = work / f"{out.stem}.chrome.pdf"
    page.write_text(standalone_page(board), encoding="utf-8")
    flags = ["--headless=new", "--disable-gpu", "--no-pdf-header-footer"]
    wait = f"--virtual-time-budget={FONT_WAIT_MS}"
    _run([chrome, *flags, wait, f"--print-to-pdf={printed}", page.as_uri()])
    if not printed.is_file():
        raise RuntimeError(f"{chrome} wrote no PDF for {board.name}")
    pdffonts = shutil.which("pdffonts")
    if pdffonts is not None:
        fonts = _run([pdffonts, str(printed)])
        missing = [family for family in REQUIRED_FONTS if family not in fonts]
        if missing:
            raise RuntimeError(
                f"{board.name}: printed without {', '.join(missing)}; the web "
                "fonts did not load (no network?), so a fallback face was used"
            )
    out.parent.mkdir(parents=True, exist_ok=True)
    outline = ["-sDEVICE=pdfwrite", "-dNoOutputFonts"]
    _run([ghostscript, "-q", "-o", str(out), *outline, str(printed)])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.parse_args(argv)
    chrome = _find(CHROME_CANDIDATES, "Google Chrome or Chromium")
    ghostscript = _find(("gs",), "Ghostscript")
    with tempfile.TemporaryDirectory() as scratch:
        for name, stem in BOARDS.items():
            board = SOURCE_DIR / name
            if not board.is_file():
                raise FileNotFoundError(f"{board} is missing")
            out = config.FIGURES_DIR / f"{stem}.pdf"
            export(board, out, chrome, ghostscript, Path(scratch))
            print(f"wrote {out.relative_to(config.REPO_ROOT).as_posix()}")
    if shutil.which("pdffonts") is None:
        print("note: pdffonts is not installed, so the fonts used were not checked")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
