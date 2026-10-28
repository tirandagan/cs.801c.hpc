# Task 010 – Build the IWBDR-6 IEEE workshop paper

**Complexity:** 🟡 STANDARD, documents only (sections 1, 2, 4, 6, 11 of `task_template.md`). The code, kernel, memory, CLI and CSV sections do not apply: nothing under `src/`, `include/`, `analysis/` or `results/` changes.
**Created:** 2026-10-27
**Status:** On hold, 2026-10-27. After the preview the author said: "we need to run the new analyses and benchmarks before we can write the new ieee draft". Offered the choice of drafting now with PENDING slots, the author chose to wait. Drafting starts when Task 009's job C3 has results. Task 008 Phase 3 is done, and the H8 departure is committed (`d085624`). C3 (1216040) is queued: Slurm estimates the start at 28 Oct 18:09 EDT and the run takes about 2 hours. Its fallback C3b (1216060) is queued too (see §2 "Coordination"). Task 011's device selection is not part of this paper (see §2 "Coordination"). The framing is the author's (see "Author's direction" at the top of §2). §2's options 1 and 2 are superseded, and the rest of this file is revised when drafting starts.
**Spec baseline:** `docs/spec/spec_v2.md` with `docs/spec/spec_v3_delta.md` (both at commit `6f9dcfd`). The paper describes spec v2 as built and measured.
**Roadmap phase:** roadmap not yet generated; follows Task 006
**Venue:** [IWBDR-6](https://mercury-hpg.github.io/IWBDR-6/), the 6th International Workshop on Big Data Reduction at IEEE BigData 2026. **Due 30 Oct 2026, Anywhere on Earth.** Chosen by the author on 2026-10-27, from the novelty search's venue list ([README §6](../research/2026-10-06_novelty_search/README.md)).
**Depends on:** Task 006 (the source paper, its `generated/results.tex` and figures). Task 005's jobs C0 to C2 (done: `results/2026-10-11_*` and `results/2026-10-15_*`). Task 008 Phase 3 for the H8 numbers (see §2, decision 2).
**Format sources:** IEEE's template, unmodified, in [`docs/paper/ieee/template/`](../paper/ieee/template/), including `IEEEtran_HOWTO.pdf`, the class manual. The rules used here are restated in §6 so that this file stands alone.

---

## 1. Task Overview

### Task Title

Build the IWBDR-6 IEEE workshop paper from the midterm paper on IEEE's conference template.

### Goal Statement

After this task, `docs/paper/ieee/` holds a full IWBDR-6 paper: 10 pages including references, built
from IEEE's conference template in plain conference mode. It meets the workshop's limits and IEEE
Xplore's PDF checklist. The text is ported from the midterm paper (`docs/paper/midterm/`) and
reframed for reviewers from the error-bounded compression community. The author revises it and
submits it through BigData's CyberChair before the deadline. The midterm paper itself is not
changed.

---

## 2. Strategic Analysis

### Author's direction (2026-10-27, supersedes decisions 1 and 2 below)

On framing, the author's words: "lead with the massive quality improvement over existing hnsw
standard methodologies and, assuming we get the performance gain we discussed - the tremendous
benefits of a gpu-first approach over traditional cpu approaches. leave room for benchmarking
using one of the benchmarks the agent 'EF search HNSW benchmark' identified". On the H8 numbers:
"we are writing a new paper for ieee ... reuse valid findings from the original paper and
incorporate new findings since."

How this is read here:
- **It is a new paper**, not a trimmed port. It reuses the midterm's findings that still hold and
  adds what has been found since: [`2026-10-27_hnsw_window_check/`](../research/2026-10-27_hnsw_window_check/)
  and [`2026-10-27_hnsw_benchmark_search/`](../research/2026-10-27_hnsw_benchmark_search/README.md).
- **Lead:** what HNSW at standard settings misses on our corpus (H8 and the window check), then
  the exact GPU scan against CPU approaches. That is C1's exact CPU scan, plus HNSW on the node's
  CPU at equal time per query, which comes from Task 009's job C3 ("the performance gain we
  discussed").
- **Slot:** an efSearch sweep under ANN-Benchmarks' protocol (one core, one query), on the
  `dbpedia-openai-1000k-angular` row set, which is our corpus. This is Task 009's output.
- **Data reduction stays as the mechanism.** The error-bounded code and the certified window are
  how the exact scan reads fewer bytes, and they make the paper fit IWBDR-6's topics.
- **Wording:** "massive" and "tremendous" are the author's intent, not paper wording. The paper
  states measured numbers and does not claim exactness as new (CLAUDE.md "Say what the sources
  say").

### Coordination with the session that drives Tasks 008, 009 and 011 (2026-10-27)

That session ("HNSW vs. 8bit") owns Tasks 008 Phase 3, 009 and 011. The author approves them
there, and a relay from this session does not count. This task does not
touch those task files, `docs/spec/`, `results/`, `jobs/`, `src/`, `include/` or the `analysis/`
modules they change. That session messages this one as each key or figure lands.

The author's decisions there, relayed on 27 Oct: Task 008 Phase 3 proceeds. Task 009 takes option A
(one `gpu-h100sxm` core), with the wider efSearch grid and IVF timing. Its prediction was committed
in `d085624`, and job C3 was submitted on 27 Oct at 22:46 as 1216040. Before 30 Oct, Task 011 does only WP-0
(baseline freeze) and WP-A (window rule). Everything after WP-A goes to the final.

Its timeline:

| Item | What it gives the paper | Expected | Risk |
|---|---|---|---|
| Task 008 Phase 3 (laptop) | Registered H8 accuracy at 10^6: the `ann.*` keys | **Done 27 Oct** | n/a |
| Task 009 job C3 (1216040) | HNSW time per query on one `gpu-h100sxm` core: `ann.time.*` keys and `results-4-index-time.pdf` | Queued; estimated start 28 Oct 18:09 EDT, files 20:00 to 22:00, keys after Task 009 Phase 5 is approved | Medium (queue) |
| Task 009 job C3b (1216060) | The same timing on 16 cores of a shared node, no GPU (files of kind `c3b`); exits without measuring if C3 has started | Estimated start 30 Oct 20:22 EDT, about 11 h before the deadline | Fallback only |
| Task 011 WP-A (laptop) | Window-width rule over K and N, with its figure | 28 to 29 Oct | Feasible |
| Task 011 WP-B, C4, C5, WP-D | Device selection, real-corpus GPU runs, the GPU points beside HNSW | **Not by 29 Oct**; final paper | n/a |

**H8 at 10^6 (Task 008 Phase 3, 2026-10-27, [`results/offline/VERDICT_H8.md`](../../results/offline/VERDICT_H8.md)):**
H8 (a) is **invalid**. Both builds miss on about 41% of queries at efSearch 40, but build B's mean
recall is 0.8974, below the registered 0.90 floor. H8 (b) **holds**: no efSearch on the grid is
exact, and 103 to 105 queries still miss at efSearch 640. The registered consequence of an invalid
(a) is "one sentence in its threats and no result paragraph". Any departure must be logged in
`midterm_predictions.md` §9 (owned by the other session) before text is written.

**The author's choice (2026-10-27): option 2, lead with what held.** The disclosed departure is in
predictions §9, and an "H8 observed at 10^6" block follows H8 in §4. Both were written by the
other session (Task 008 Phase 4) and committed by the author in `d085624` (2026-10-27 22:39), so
H8 text may now be written. Any H8 paragraph in this paper must meet these five conditions:
1. Say H8 (a) was registered and voided by its own registered recall floor, giving build B's
   recall `\result{ann.hnsw.replicate.recall}` (0.897) against `\result{ann.floor}` (0.90).
2. Report the re-examination: metric, parameters and row map as registered, no fault found.
3. Show both builds' miss shares as observed numbers, labelled as not a registered verdict.
4. State H8 (b) as registered: `\result{ann.h8b.verdict}` (Holds).
5. Never say (a) holds (`\result{ann.h8a.verdict}` is "Invalid").

Keys now in `docs/paper/midterm/generated/results.tex` (30 in all), among them:
`ann.hnsw.default.{recall, missq, missshare, missshare.lo, missshare.hi, worst, ndis, ndisfrac}`,
`ann.hnsw.replicate.{recall, missq, missshare, lo, hi}`, `ann.hnsw.max.{ef, recall, missq, ndis}`,
`ann.hnsw.r999.ef`, `ann.ivf.p1.{recall, missq, missshare, ndis}`, `ann.ivf.p32.{recall, ndis}`,
`ann.scan8.missq` (the 8-bit scan alone, before rescoring), `ann.floor`, and
`ann.h8a.verdict(.s)` / `ann.h8b.verdict(.s)`. The lead sentence is (b): at 16 times the default
effort (`\result{ann.hnsw.max.ef}`), `\result{ann.hnsw.max.missq}` of 1,000 queries still miss.

Rules for quoting, agreed with that session:
- H8's registered numbers come only from Task 008 Phase 3. The window-check note is a one-build
  follow-up, and its laptop HNSW times are never paper numbers.
- GPU selection: quote only measured facts. At 10^6 the 8-bit pipeline takes 11.2 ms, of which host
  selection is 10.2 ms and the 8-bit scan kernel 0.82 ms. The FP32 scan takes 2.02 ms in the
  resident scope. Device-side selection is named as the next step, with no projected time.
- C1's GPU rows use synthetic data, and the top-10 pick is untimed. Any caption that puts them
  beside HNSW times says so. The GPU's exactness on real queries rests on validation, not on a
  timed real-query run.
- H8's tie tolerance (9.26e-5) and ANN-Benchmarks' recall (1e-3 in distance) are different
  definitions and are never mixed.
- The near-tie sentence is not ported. Misses spread evenly over ranks 1 to 10, and 103 of 974
  were the true #1.
- H8 (c) is judged on C3 if C3 completes by 29 Oct 18:00 EDT, otherwise on C3b (predictions §9,
  2026-10-27 22:50). Every C3b number says "16 cores of a shared `gpu-h100sxm` node, no GPU
  allocated", with a threats sentence on the neighbours' load. If neither lands, the paper says
  the index was not timed, as the midterm does.

### Decision 1: what the paper leads with

The midterm paper leads with a cost model (time follows bytes moved per link) and treats the 8-bit
code as one way to move fewer bytes. IWBDR-6's topics are "accuracy-guarantee data reduction" and
"mathematical methods with provable error bounds". Its steering committee (Sheng Di, Xin Liang)
and chairs come from the SZ line of work that our quantizer follows.

- **A. Lead with data reduction (recommended).** Title, abstract and introduction lead with the
  error-bounded 8-bit code and the guaranteed rescoring window: the bound held with zero
  violations on 10^6 real embeddings (H3), the window's width against code width (H4), and the
  gain from prediction and entropy coding (H5). The GPU sections become what the code buys on an
  H100: the int8 scan against FP32 (H1), two-stage composition (H6), and shards on four GPUs (H7).
  The streamed-scope result (H2) and calibration shrink to the space they need. This matches the
  venue's reviewers, and every number already exists.
- **B. Keep the midterm's framing.** Less rewriting, but the cost-model story is HPEC's or
  CCGrid's ground ([novelty README §6](../research/2026-10-06_novelty_search/README.md)), and a
  data-reduction workshop would read the compression as a side lever.

### Decision 2: the index-recall numbers (H8)

The midterm abstract and introduction quote H8: an HNSW index at common default settings returned
a wrong top ten for a large share of queries. Those keys are PENDING because Task 008 Phase 3, the
registered 10^6 run, has not run. Task 008 estimates it at under 30 minutes on the laptop.

- **A. Run Task 008 Phase 3 first, then keep one motivating paragraph and the abstract's sentence
  (recommended).** The run is pre-registered and laptop-only (Claude may run it), and the
  introduction's motivation rests on it. It needs the author's "proceed" in Task 008, a separate
  approval from this task's B. Fallback: if it has not finished by the end of 29 Oct, apply B.
- **B. Drop the paper's own H8 numbers** and motivate from the four VERIFIED papers on HNSW
  omissions ([`related_work.md` §11](../literature/related_work.md)). This is safe and costs no
  run, but the paper loses its own evidence.

### Decided here (no author decision needed)

- **Pipeline outputs are shared and text is copied.** `main.tex` reads `\input{../midterm/generated/results}`,
  and `\graphicspath` points at `../midterm/figures/`. One CSV gives one `results.tex`, which feeds
  both papers, as CLAUDE.md requires. The text, `macros.tex`, `refs.bib` and `bstctl.bib` are copied
  into `docs/paper/ieee/` because this paper's text diverges by design. If a data figure needs a
  different size for this paper, that is a change to `analysis/plot_paper.py` outside this task:
  raise it, do not hand-edit a figure.
- **Plain `\documentclass[conference]{IEEEtran}`, letter paper, not `compsoc`.** BigData's call
  says "IEEE Computer Society Proceedings Manuscript Formatting Guidelines", but its only link is
  IEEE's standard conference-template page. The HOWTO (§II-D2) says many Computer Society
  conferences use the traditional format. If the chairs say otherwise, it is a one-option switch.
- **The class's dash after "Abstract" and "Index Terms" is restored.** The author chose this on
  2026-10-27. The midterm's `macros.tex` §8 patch is not ported. The author's prose still has no
  dashes.
- **Code listings become figures.** The midterm floats `lstlisting` with `float=tb`. IEEE floats only
  figures and tables (HOWTO §X-B), so each listing goes inside `figure` with a `\caption`.
- **`plex-mono` and `\usepackage[T1]{fontenc}` are dropped.** IEEEtran manages the fonts (HOWTO
  App. D). Listings use the class's typewriter font. Check that underscores in listings still print.
- **The "missed neighbours were near-ties" sentence is not ported** (midterm `04_results.tex`
  l. 193). It misreads the shortfall column, which measures the substitute row
  ([`2026-10-27_hnsw_window_check/`](../research/2026-10-27_hnsw_window_check/)). The IEEE paper
  says only what that check supports.
- **Task 009 (HNSW timing on a JARVIS node) is not in this paper.** It needs spec change C14, a
  pre-registered prediction and a job, none of which fit the deadline. Laptop HNSW times never
  enter a paper.

---

## 4. Context & Problem Definition

### Problem Statement

The midterm paper is a course paper. It follows course rules that IEEE does not share (a
one-column reference list, which forces "et al." above three authors) and carries things IEEE
forbids or advises against: a patched class, a footnote in the abstract, seven index terms,
floating code listings, a `plex-mono` font swap, and PENDING keys. It also argues for a course
audience. IWBDR-6 needs the same evidence in IEEE form, inside 10 pages including references,
argued for data-reduction reviewers, in three days.

### Success Criteria

Each item is checked in Phase 3 with the command shown.

- [ ] `make pdf` in `docs/paper/ieee/` builds from clean. `pdfinfo main.pdf` shows **10 pages or
      fewer** and page size **612 x 792 pts**. There is no appendix.
- [ ] The class is unmodified: no `\patchcmd` of an IEEEtran command, and no `geometry`, font,
      `hyperref` or spacing package (`grep -E 'patchcmd|geometry|hyperref|fontenc|plex' *.tex`
      returns nothing). `grep -c hyperref main.fls` is 0, so the PDF has no links or bookmarks.
- [ ] `grep -c 'PENDING result key' main.log` is 0, and no red text remains.
- [ ] The abstract is one paragraph of 250 words or fewer, with no footnote, citation, math or
      abbreviation. There are 3 to 5 index terms.
- [ ] References use `IEEEtran.bst`, with every author named below six (`bstctl.bib`
      `CTLmax_names_forced_etal = "5"`).
- [ ] Every float is a `figure` or `table` with its `\label` after its `\caption`, placed `[t]`.
      Text refers to "Fig.~\ref{}", and equations as "(n)" via `\eqref`.
- [ ] `pdffonts main.pdf` lists only Type 1 fonts, each embedded and subset.
- [ ] No template guidance text remains (`diff` against `template/`'s sample shows no shared
      prose).
- [ ] The Acknowledgment discloses AI use as IEEE requires: it names each AI system, says which
      sections it touched, and at what level. Every sentence is true at submission (§6).
- [ ] Claims are scoped per CLAUDE.md "Say what the sources say" and the novelty record's
      [wording fixes, §4](../research/2026-10-06_novelty_search/README.md). The voice matches the
      midterm's: first person, no dashes in prose, no notes to the author.
- [ ] Only VERIFIED references are cited, for what their read depth supports.

---

## 6. Requirements

### Venue and format rules

| Rule | Source |
|---|---|
| Full paper: at most 10 pages **including references**; no appendix | workshop page; BigData 2026 paper call |
| "single-spaced, 2-column pages in IEEE Xplore format", PDF | workshop page |
| Single-blind: names and affiliation stay on the paper | workshop page, BigData call |
| Submit through BigData's CyberChair, workshop entry "The 6th International Workshop on BigData Reduction" ([submission link](https://wi-lab.com/cyberchair/2026/bigdata26/scripts/submit.php?subarea=S58&undisplay_detail=1&wh=/cyberchair/2026/bigdata26/scripts/ws_submit.php)) | workshop page |
| Notification 13 Nov; camera-ready 20 Nov; one author registers and presents (virtual allowed) | workshop page (dates marked tentative) |
| Conference mode, 10 pt, letter; do not alter margins, fonts, spacing or the class | IEEE template page, sample `.tex`, HOWTO §II and App. D |
| Remove all template guidance text | IEEE template page |
| Title: no symbols, math, footnotes or subtitle; title case; avoid "new" and "novel" | sample `.tex`, HOWTO §IV-A, IEEE Author Center |
| Abstract: one paragraph, up to 250 words, self-contained (no abbreviations, footnotes, references or equations); 3 to 5 keywords | IEEE Author Center "Structure Your Paper", sample `.tex` |
| Author list: `\IEEEauthorblockN` / `\IEEEauthorblockA` (dept., organization, city, country, e-mail) | sample `.tex` |
| Figures: caption below, `[t]`, vector PDF, figure text at 8 pt, axis labels as words with units in parentheses. Tables: caption above, title case. Floats are figures or tables only | sample `.tex`, HOWTO §X |
| Citations `\cite{a,b}` with `cite.sty`; "[3]", not "Ref. [3]"; all authors below six | sample `.tex`, HOWTO §VII |
| Final PDF: fonts embedded, no links or bookmarks, no security, no timestamps or draft marks | IEEE Author Center "Meet IEEE Xplore Requirements" |
| AI content disclosed in the Acknowledgment, naming the system, the sections and the level | IEEE Author Center "Submission Policies" |

The full guides, with the measured column width (252 pt = 3.49 in), the IEEEeqnarray syntax and
the post-acceptance steps (eCF, copyright notice, PDF eXpress), are in the author's Claude memory
as `ieee-conference-latex-guide`, `ieee-conference-submission-requirements` and
`iwbdr6-submission-2026-10`.

### Page budget (20 columns including references)

These are targets. Phase 1 measures what the midterm text takes in the new setup, and Phase 2
cuts to fit.

| Part | Columns | Notes |
|---|---|---|
| Title, authors, abstract, index terms | 1 | |
| I. Introduction | 2 | Leads with the error-bounded code (decision 1) and states the contributions |
| II. Background | 1.5 | Exact scoring after an index; SZ quantization; links and bytes |
| III. Design and Methods | 4 | Code and certified window first, then kernels, shards and the measurement protocol |
| IV. Results | 7.5 | H3 to H5 first, then H1, H6, H7 and H2; threats to validity |
| V. Related Work | 1 | Prior art credited as in the midterm (VA-file, EAHR and others) |
| VI. Conclusion and Acknowledgment | 0.5 | |
| References | 2.5 | 24 entries with full author lists below six |

### Files

New, under `docs/paper/ieee/`: `main.tex`, `macros.tex` (ported without the §8 patch, `plex-mono`
or T1), `sections/0N_*.tex`, `refs.bib` and `bstctl.bib` (copies; maximum set to 5), `Makefile`,
`latexmkrc` and `.gitignore` (same build as the midterm's), and `draft_YYYY-MM-DD.pdf` snapshots.
Outside it: the row for this task in Task 006 §0.1, and the rows in `docs/README.md`. Nothing
under `docs/paper/midterm/`, `analysis/`, `src/`, `include/` or `results/` changes.

### AI-use statement (must be true at submission)

The midterm's statement says Claude Fable 5.1 produced the first draft of Sections I to VI, the
code and the scripts. This paper's port and rewrite is done by Claude Opus 5.5 (2026-10-27). The
new statement names both systems, each with a `refs.bib` entry. It says which sections each one
drafted or rewrote and at what level, and keeps the author's role sentence. Phase 2 drafts it, and
the author approves it in Phase 5.

---

## 11. Implementation Plan

Timeline: Phases 1 to 4 by the end of 28 Oct, the author's revision on 29 Oct, submission on
30 Oct (AoE, so the evening of 30 Oct in New Jersey is still in time).

### Phase 1: Skeleton that builds (AI)

- [ ] Create the files listed in §6 and copy the midterm sections in unchanged
- [ ] Wire in `../midterm/generated/results` and `\graphicspath{{../midterm/figures/}}`
- [ ] Build. Record the page count and the columns each section takes as ported, against §6's
      budget
- [ ] Add this folder's files to `docs/README.md` (`### paper/ieee/`)

### Phase 2: Port and reframe the text (AI)

- [ ] H8 per decision 2: either the Task 008 Phase 3 keys are in `results.tex`, or the H8
      sentences are replaced by the published evidence
- [ ] Title and abstract (decision 1; the §4 rules), and 3 to 5 index terms
- [ ] Introduction rewritten to lead with the error-bounded code, with contributions scoped per
      the novelty record
- [ ] Background, Methods, Results, Related Work and Conclusion cut to the budget, with no
      appendix
- [ ] Listings moved into figures; the near-tie sentence not carried over
- [ ] `bstctl.bib` maximum set to 5; reference list rebuilt
- [ ] AI-use statement drafted per §6

### Phase 3: Fit and compliance (AI)

- [ ] 10 pages or fewer, last-page columns balanced with `\IEEEtriggeratref{N}` (no `balance` or
      `flushend`)
- [ ] Every §4 success criterion checked with its command, results noted here
- [ ] Snapshot `draft_2026-10-DD.pdf`

### Phase 4: Review (AI)

- [ ] A fresh-context read of the built PDF against §4 and §6 by a subagent given the PDF, the
      guide rules and the IWBDR-6 topics, not this session's reasoning. Findings fixed or listed
      for the author.

### Phase 5: 👤 Revision and submission (author)

- [ ] 👤 Revise the text into your voice, and approve the title and the AI-use statement
- [ ] 👤 Submit the PDF on CyberChair under "The 6th International Workshop on BigData Reduction"
      before 30 Oct AoE. Claude never submits.
- [ ] 👤 After acceptance (13 Nov): sign the eCF; add the first-page copyright notice only if the
      camera-ready instructions ask for it; run PDF eXpress if invited; camera-ready by 20 Nov
