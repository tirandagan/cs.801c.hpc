# Plan: midterm paper draft and experiment redesign (CS 810-C)

## Context

The midterm is a CUDA implementation run on JARVIS **with data reduction applied to improve
performance**, written up as an IEEE conference-style paper (at least 5 double-column pages,
references at most 1 column) and presented as "code explanation + results demonstration".

You asked for a draft that is grounded in published work, tests scientific hypotheses, has a novel
angle, and uses as many course-taught techniques as possible. A five-researcher team (IEEE paper
craft, two literature scouts, course alignment, feasibility) wrote position papers and then debated
over four rounds; a moderator tallied nine motions by consensus and one by 3-to-1 majority.

Constraints that shaped the result:

- **Dates.** Talk Tue 2026-10-20; report due about Sat **2026-10-17** (13 days). Confirm on Canvas.
- **Budget.** About **20 hours of your time, talk preparation included**. No contingency; the five
  grace days are the only slack.
- **Starting point.** No benchmark code, no results. Spec v1 has no data-reduction arm.
- **Instructor's proposal feedback.** Risk of being "too simple"; test at "appropriate scale (for
  instance, multiple GPUs)"; show "an improvement to the approach or innovation in how to take
  advantage of CUDA capabilities". His own research is error-bounded lossy compression on GPUs
  (SZx, FZ-GPU, gZCCL), which is what Week 5 taught.
- **Your decisions.** LaTeX IEEEtran; full AI-written draft with explicit disclosure, revised into
  your voice; AI-assisted code is fine; four-GPU run is core; new task documents.

## What the team concluded

**Spec v1 as written would not survive review.** "GPU beats CPU for brute-force similarity" was
published in 2008; the `<<<1,1>>>` control cannot be falsified; a scalar CPU baseline is a strawman
(build flags have no `-march`, no OpenMP); at Q=1 and N ≤ 10^4 the kernel is launch-bound, so the
v1 sweep has one informative point out of four.

**Thesis.** On an H100 at Q = 1, exact top-K cosine scoring costs *bytes moved per link* (HBM,
PCIe) plus a launch constant. An error-bounded reduced-precision code turns the FP32 scan into a
reduced scan plus exact FP32 rescoring of a window whose width follows from the error bound and the
embeddings' score gaps.

**Your wide-window idea: adopted, reshaped.** As a quality claim it is weaker than it sounds (with
one embedding scoring both stages, widening converges on brute-force top-K, and relevance needs
judged queries). It becomes the experiment's independent variable: window width W against bytes per
vector, certified against empirical width, and the widest window inside a latency budget.

**Hypotheses** (predictions and tolerances committed to git before the sweep; no fitted constants):

| | Prediction | Refuted if |
|---|---|---|
| H1 | Calibrated bytes model predicts scan time at N ≥ 10^5; int8/FP32 kernel ratio approaches 4 | time off by > 20%, or ratio interval upper end < 3.0 |
| H2 | Streamed GPU never beats NUMA-local SIMD+OpenMP at Q=1 (replicates Wilkinson et al.) | a crossover appears |
| H3 | Zero violations of \|coarse − exact\| ≤ ε‖q‖₁; error RMS within 10% of ε/√3 | any violation |
| H4 | Median certified window for int8 ≤ 100·K at N = 10^6; W_99 ≤ 8K | wider |
| H5 | Prediction + entropy coding gain < 1.3× over fixed-rate int8; SZ3/SZx < 6× | larger |
| H6 | Executed scan + select + rescore time equals the sum of its parts | off by > 20% |
| H7 | Shard scan over g ∈ {1,2,4} GPUs follows the single-GPU model (new, from your decision) | efficiency < 0.8 |

The team left three thresholds unreconciled (H1 ratio 2.5/3.0/3.4; tolerance 15%/20%); the values
above are my picks and are yours to change when you review the predictions file.

**Honest positioning.** No new algorithm is claimed. Bound-based filter-and-refine is the VA-file
(VLDB'98) and FEXIPRO (SIGMOD'17); bound-driven re-ranking is RaBitQ; coarse-then-exact on GPU is
in production (Das et al., 2026); the offload threshold is Wilkinson et al. (PMBS'24). What the
paper can say "to our knowledge": (1) a per-link bytes model, calibrated in the binary, on
embedding-shaped scoring including reduced formats; (2) certified versus empirical window width on
real 1,536-d embeddings as a function of the error bound; (3) why SZ-family compressors gain
little on embeddings, with the mechanism. **The team's unanimous view: this is a strong course
paper now; a workshop submission (HPEC / PMBS class) is realistic only with the final's multi-node
results.** The midterm is written to IEEE form and rigor so the final extends it.

## Experiment design (midterm)

**Data reduction (Week 5, used not decorated).** SZ quantizer at fixed rate: per-dimension centre
as predictor, bin width Δ = 2ε, 8-bit codes, exceptions saturated in place with a sparse host side
list, scored in the compressed domain (centre and Δ fold into a prescaled FP32 query), then exact
FP32 rescoring of the window. ε is user-set and swept offline.

**Arms.**

| Arm | Formats | Role |
|---|---|---|
| FP64 CPU oracle | - | validation only |
| `cpu_simd_omp` | FP32, int8; 1 and 16 threads | the only speedup denominator (Week 4) |
| `gpu_warp` (one warp per candidate, shuffle reduction) | FP32, int8 | competent kernel (Week 3) |
| Two-stage: int8 scan → host select → FP32 rescore of W | - | H6; no new kernel |
| Four-GPU shard scan, one node, one OpenMP thread per GPU | FP32, int8 | H7; scale (Week 1) |
| Spec's 6×256 two-kernel design | FP32, one N | ablation row + talk's code walk (Week 2) |

Cut from the midterm: Q sweep, tiled arm, pgvector, cuBLAS beyond a link probe, FP16 on the GPU,
CPU thread sweep, BEIR/nDCG, N = 10^7 on one GPU.

**Sweep.** Synthetic data; N ∈ {10^2, 10^3, 10^4} labelled "re-rank depth" and
{10^5, 3×10^5, 10^6, 3×10^6} labelled "exact search over a shard". Three scopes (kernel-only,
device-resident as headline, streamed-pinned) come from per-phase timings of the same CSV rows.

**Offline study on your laptop (no GPU, runs first).** Real embeddings
(`Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M`, 9.55 GB), 100k slice then 1M,
held-out rows as queries, FP64 oracle. Measures H3, H4, H5: score error against the bound, W_cert
and W_99 at three corpus sizes, recall for 16/8/4/1-bit codes, autocorrelation, code entropy,
bitshuffle+zstd, SZ3/SZx at matched ε if they build within an hour (else cite Xiao). Needs a `uv`
environment with numpy, pyarrow, zstandard.

**Measurement.** Warmup, then ≥ 30 timed reps; median with order-statistic 95% interval and min;
launch batching at small N; t0, B_pcie, B_read calibrated inside every binary; core placement
logged. Jobs you submit: **C0** calibration + probes, **C1** single-GPU sweep run twice in
randomized order, **C2** four-GPU (`--gres=gpu:4`).

## The paper

`report/midterm/` in LaTeX IEEEtran, 6 pages target (7 maximum), course section order:
Introduction, Background, Design and Methods, Experiment Results, Related Work, Acknowledgment.
Numbered contributions worded "we measure". The spine is a hypothesis / prediction / verdict table.

**Illustrations, in the style of your Week 4 and Week 5 decks.** Flat, light, vector; Saira for
labels, IBM Plex Sans/Mono for text and values; Stevens red `#A32638` as the single accent, light
blue `#7FBCF5` for FP32 data, orange `#F79646` for reduced data, ink `#1F1F1F`; arrays drawn as
strips of cells, pipeline boxes with arrows. Redrawn for print: 3.5 in column width (one figure
spans both columns), text ≥ 7 pt at final size, no glow or gradients, every colour distinction
also carried by a label or position so it survives grayscale. Pitch v2's inline SVGs (pipeline,
6-block mapping) are the starting material; pitch v1's dark neon images stay slide-only.

| Figure | Content | Source |
|---|---|---|
| 1 (two-column) | Pipeline and where bytes move: host FP32 ↔ PCIe ↔ device int8 → scan → window → rescore; three scopes | adapt pitch v2 slide 5 |
| 2 | SZ quantizer on one vector: ε, Δ = 2ε bins, code, exception; 4 B → 1 B cells | Week 5 deck style |
| 3 | Certified window on the score axis: K-th coarse score, band 2δ, W candidates | new |
| 4 | One warp per candidate vs the 6×256 tree | adapt pitch v2 slide 6 |
| 5 | Time vs N per format, model lines, intervals | matplotlib from CSV |
| 6 | W_cert and W_99 vs bits at three corpus sizes, production oversampling marked | matplotlib |
| 7 | Multi-GPU scan time vs GPUs with model line | matplotlib |

Conceptual figures are hand-authored SVG at final size, converted with `rsvg-convert` to PDF;
data figures come only from CSVs through one `benchmark.mplstyle` with the same tokens.

**Code in the paper.** Three listings of at most 12 lines, representative not complete: the
warp-shuffle reduction, compressed-domain scoring, one-thread-per-GPU shard driver.

**Results before they exist.** Values enter only through `\result{key}` macros generated from the
CSVs; undefined keys print a visible PENDING. Model lines appear only once C0 has calibrated them.

**References.** About 16, chosen from the team's verified pool to fit one column; every entry's
DOI or URL is re-checked at source before it enters `refs.bib`.

**AI disclosure.** Acknowledgment names the system, the sections and the level of use (text, code,
experimental design, literature search), and the system is a numbered reference. You confirm the
model string and that each sentence of the statement is true.

## Steps after approval

1. **Record.** Export the five position papers, four debate rounds and verdict from the session
   journal to `ai_docs/research/2026-10-04_midterm_debate/`. Update memory with the approved scope.
2. **Task documents** via `task-creator`, presented together for one approval pass:
   - `003` spec v2 for the midterm scope through `update_spec_workflow` (side-by-side spec,
     changelog, predictions file, CLAUDE.md and course knowledge base sync: course number 810-C,
     syllabus dates, multi-GPU in scope, shared flags gain `-march=sapphirerapids` and `-fopenmp`,
     LaTeX report, PDF figures).
   - `004` offline fidelity and compression study (`analysis/`, Python template).
   - `005` midterm benchmark build (`src/`, `include/`, `Makefile`, sbatch scripts; C++/CUDA
     template).
   - `006` paper draft, figures and results pipeline (`report/midterm/`).
3. **Related-work dossier** `ai_docs/docs/literature/related_work.md`: annotated bibliography,
   comparison table against the six closest works, claim and drop lists, verification status.
4. **Paper skeleton**, Sections I, II, V and the Methods text, conceptual Figures 1 to 4.
5. **Offline study**, then the certified-format verdict.
6. **Benchmark build** in the order `gpu_warp`, harness and CPU arms, two-stage, multi-GPU, 6×256.
7. **You submit C0, C1, C2**; I analyse, generate data figures and `\result` values, fill
   Section IV and the verdict table.
8. **You revise** the prose and walk the code; talk slides reuse the paper's figures.

This replaces running the 01 to 09 planning pipeline for the midterm; spec v2 plus this plan stand
in for the charter and roadmap.

## Timeline and your hours

| When | What | Your hours |
|---|---|---|
| 10-04 to 10-05 | Approve plan, task docs, spec v2, predictions | 1.5 |
| 10-06 | Ask Prof. Yu (below) | 0.25 |
| 10-05 to 10-08 | Offline study runs; you review the verdict | 1.5 |
| 10-08, 10-11, 10-12 | Submit C0, C1, C2 and one retry | 2.25 |
| 10-12 | Code freeze; review results and figures | 1.0 |
| 10-09 to 10-15 | Code walkthrough | 5.0 |
| 10-13 to 10-16 | Revise the draft; text freeze 10-16; submit 10-17 | 5.5 |
| 10-18 to 10-19 | Talk preparation | 3.0 |
| | **Total** | **20.0** |

**For Prof. Yu on 10-06:** (1) does a four-GPU single-node result plus a multi-node design for the
final meet "appropriate scale"; (2) does a fixed-rate SZ-style error-bounded quantizer scored in
the compressed domain, with lossless and SZ3/SZx comparators measured offline, count as the
required data reduction; (3) optionally, confirmation of the AI-disclosure wording.

**Cut order if late:** cuBLAS probe; 6×256 measurement (talk only); executed two-stage becomes
composed timing; SZ3/SZx builds (cite Xiao); 1M offline falls back to 100k; C2 strong-scaling
points. **Minimum viable paper:** offline study, C0 calibration, model lines.

**Risks:** H4 is unknown at N = 10^6 (the only evidence is a 4,000-row pilot); if it fails, FP16
takes the certified role and the story narrows to "int8 is about 4× fewer bytes". Queue waits with
no contingency. `numactl` binding and a 4-GPU allocation are unverified on JARVIS until C0.

## Verification

- `latexmk -pdf` builds clean: ≥ 5 pages, references within one column, no undefined citations,
  fonts embedded (`pdffonts`); each page rendered to PNG and inspected for figure legibility.
- No hand-typed result: every number in Section IV traces to a `\result` key and a CSV row.
- Every `refs.bib` entry resolves and its title matches; nothing marked UNVERIFIED is cited.
- Offline study passes `uv run ruff check` and `uv run mypy`; zero certificate violations; recall
  1.000 wherever a result is called certified.
- Benchmark: `make` on the JARVIS login node, `--validate` against the FP64 oracle,
  `compute-sanitizer` on the validate path, C0 pilot before C1.
- `git log` shows the predictions file committed before C1's results.
- Acknowledgment carries the AI-use statement and the reference exists.
