# Task 013 – Build the IWBDR-6 camera-ready paper

**Complexity:** 🟡 STANDARD, a paper task with one small `analysis/` phase (sections 1, 2, 4, 6, 10, 11
of `task_template.md`). The kernel, memory, CLI and CSV sections do not apply: nothing under `src/`,
`include/`, `jobs/` or `results/` changes, and no job runs on JARVIS.
**Created:** 2026-11-19
**Revised:** 2026-11-19, the same day. The author added two things to send to the reviewers and a
co-author review before anything is sent (§1, Phases 8 to 10). A second look at the first version
added the baseline commit, the findings of the overview draft (§2, §6), named dates for the
approvals the schedule depends on, and a cut order (§11). Later that day the author chose how the
motivation explains FAISS and states what the work changes for retrieval-augmented generation (§2,
§6 "Motivation"), and asked for a letter to the chairs about the title (author-only list).
**Status:** In progress. Approved by the author on 2026-11-19 ("approve the task and start"). The file
name and Phases 1 to 6 are complete (Phases 1 to 5 on 2026-11-19, Phase 6 on 2026-11-20; the
author asked for the figures before Phase 4, and approved the overview draft on 2026-11-19: "I
approve the overview draft. Proceed with Phase 4"). The paper's text is complete, it passes the
checks of IEEE Xplore's list that can be run here, and its source archive compiles on its own to
the same PDF. It is ten pages with about 0.29 in free on the last one, so anything added from
here is paid for by a cut. Phase 7 waits for "proceed".
**Baseline for every comparison:** commit `3ddff74`. Its paper sources match the submitted PDF
(checked against `draft_2026-10-30.pdf` on 2026-11-19) and nothing under `docs/paper/ieee/sections/`
has changed since.
**Spec baseline:** `docs/spec/spec_v2.md` with the v3 and v4 deltas (latest spec commit `6f9dcfd`).
The task changes no spec.
**Roadmap phase:** roadmap not yet generated; follows [Task 010](010_build_iwbdr6_ieee_paper.md) and
[Task 012](012_create_iwbdr_reviewer_objection_register.md)
**Clock:** camera-ready PDF and source due **23 Nov 2026** (author, 2026-11-19). The conference's notice
gives **26 Nov 2026** as the last day for the four files (PDF, source, copyright receipt,
registration receipt) and the in-person choice.
**Paper under revision:** `docs/paper/ieee/certified_rescore_windows_8bit_gpu_camera_ready-2026-11-19.tex` and
`sections/`. The main file was `exact_embedding_search_8bit_gpu.tex` as submitted on 2026-10-30
(`draft_2026-10-30.pdf`); the author asked on 2026-11-19 that its name carry the new title, the
version and that date, so that it is not confused with older versions.

**Read these first. This task links to them and does not repeat them.**

| What | Where |
| --- | --- |
| Every proposed change, marked in the submitted text, with proposed wording and the reviewer who raised it; the register of all 55 reviewer comments; the author's decisions of 2026-11-19 | [`docs/paper/ieee/revision_map_2026-11-19.html`](../paper/ieee/revision_map_2026-11-19.html) (open in a browser; published copy linked from the memory note `iwbdr6-camera-ready-revision-2026-11`) |
| The three referee reports | [`critique-reviewer-notes-11-18-2026.md`](../paper/ieee/critique-reviewer-notes-11-18-2026.md) |
| The AI referee report | [`draft_2026-10-30-review.md`](../paper/ieee/draft_2026-10-30-review.md) |
| Rules that bind every sentence of this paper | Task 010 §2, and `CLAUDE.md` "Say what the sources say" |
| References that may be cited, and for what | [`docs/literature/related_work.md`](../literature/related_work.md) |

---

## 1. Task Overview

### Task Title

Build the camera-ready version of the IWBDR-6 paper from the reviews of 2026-11-18.

### Goal Statement

After this task, `docs/paper/ieee/` holds a ten-page camera-ready paper that answers every reviewer
comment in the map's register, either in the text, with a number already recorded, or as a stated
limitation. It also holds a source archive that compiles on its own, which the submitted sources
do not, because they read numbers and figures from `docs/paper/midterm/`.

The paper changes its lead result. The submitted paper leads with the pipeline that keeps a
full-precision copy on the GPU (`two_stage_gpu_res`, 7.67 GB). The camera-ready leads with the
pipeline that keeps only the codes there (`two_stage_gpu`, 1.53 GB), beside the full-precision scan
on the same GPU (`gpu_warp_topk`, 6.14 GB). All three were measured in job C4; no new run is needed.

Two more things exist after the paper is final, both for the author to send to the reviewers:

1. **A visual record of the changes made**, built from the difference between the submitted and the
   final sources, so that it shows what was done and nothing that was only planned.
2. **A short summary e-mail** that names the most important changes: the new title, the rewritten
   abstract and introduction, tables and figures added, cut or rebuilt, and the rewordings made in
   answer to each of Reviewers 1, 2 and 3.

William Eiers and Xiaodong Yu review both before the author sends them. (The author's note of
2026-11-19 says "Will and Jidong"; this task reads the second name as Xiaodong Yu, the third author.)

## 2. Strategic Analysis

Skipped. The author chose the approach on 2026-11-19, and the choices are recorded in the map's
"Decisions" section: title option A, the lead pipeline, Table III kept with eight rows, Fig. 5
dropped, the IVF-Flat rows kept, no cluster job, no mention of CertEx or Lychee. Three points stay
open and are settled inside the task:

| Open point | Rule |
| --- | --- |
| The overview (title, abstract, Section I) | Drafted on 2026-11-19 to the author's brief: [`overview_draft_2026-11-19.md`](../paper/ieee/overview_draft_2026-11-19.md), with a claims ledger. It enters the paper only after the author approves it, **by Fri 20 Nov** if Phase 4 is to hold. Importance is argued from our measurements and cited sources; no measured benefit to answers is claimed (Reviewers 2 and 3). Two findings of the draft bind the rest of the paper, see §6. The author's notes of 2026-11-19 revised its abstract twice (top K wording, the two passes named); the abstract in that file is the current one, and the revision map shows the same text. A third revision that day rewrote the motivation on four choices the author made (§6 "Motivation"): Section I-B gained a paragraph on FAISS, and Section I-C became "What an Exact Retrieval Step Changes". Section I is now about 1,400 words against 1,241 submitted. |
| The three new sources the draft cites (`leto2024optimal`, `zhang2018highrecall`, `barnett2024seven`) | **Settled 2026-11-19: all three are VERIFIED (`related_work.md` §15) and cited.** The rule as written: None is VERIFIED. Each is read at source and entered in `related_work.md` before it is cited. Any that is not VERIFIED by Sat 21 Nov, 12:00 EST, is dropped, and the sentence that leans on it is cut or kept as plain reasoning with no citation. After the third revision each carries one clause of Section I-C: the limit sentence (`leto2024optimal`), the find-every-record uses (`zhang2018highrecall`) and assistants over an organization's documents (`barnett2024seven`). If `leto2024optimal` is dropped, the limit sentence keeps its first half ("We measured retrieval and not answers") and cites the already VERIFIED Dimitropoulos and Mamoulis (arXiv:2606.04522) for the counter-position, or nothing. |
| Sources for the paragraph on FAISS | Settled on 2026-11-19 and recorded in `related_work.md` §14: the FAISS README (read for the sentences quoted), `douze2026faiss` (abstract) and `lewis2020rag`, raised to full-text depth for the opening paragraph of its Section 3, which says the system that introduced RAG retrieved from a FAISS index with an HNSW approximation over 21 million passages. `douze2026faiss` is in `verified_refs.bib` and must be added to `refs.bib` in Phase 4. |
| Form of the record of changes for the reviewers | Proposed: one page to look at, with the reviewer-facing content only, and a `latexdiff` PDF of the whole paper as the complete record. The author chooses the form and the channel. Reviewers are anonymous, so it reaches them through the chairs. |
| The window model across error bounds (exploratory) | **Settled 2026-11-19: left out, no room (Phase 4).** The rule as written: In the paper only if its keys and text are finished by Sat 21 Nov, 18:00 EST, and only labelled as exploratory, with the departure logged in `docs/spec/midterm_predictions.md` before its paragraph is written. Otherwise it is left out. |
| Second corpus, profiler run | Not in this task. The second corpus is stated as a limitation. The unprofiled kernel gets the sentence recorded data support (read rate against calibrated bandwidth). A search on 2026-11-19 found a usable second corpus for later work: `CohereLabs/beir-embed-english-v3`, configs `nq-corpus` and `nq-queries` (1,024 dimensions, 3,452 real search queries, one 2.2 GB file holding exactly one million passages; no licence stated on its card). Adapting the offline study is a medium change, about seven files in `analysis/`, plus a spec delta and a predictions entry before the run. |

## 4. Context & Problem Definition

### Problem Statement

Three reviewers scored the paper Reject, Weak Accept and Weak Reject. The map reduces their comments
and the AI review's to six problems; the two that are contradictions in the paper are the lead
pipeline's memory and the credit given to the code for speed the GPU supplies. The rest are
presentation: vocabulary, volume, and results that cannot be found.

### Success Criteria

- [ ] Every row of the map's register is closed in the text, or appears in the Limitations list.
- [x] The paper builds at ten pages or fewer, references included, with `make -C docs/paper/ieee check`
      reporting no PENDING key, no `hyperref`, and every font embedded. ✓ 2026-11-20 (Phase 6)
- [ ] No number is typed: every measured value in changed text is a `\result{key}`.
- [ ] Every citation added is VERIFIED in `related_work.md` for what it is cited for.
- [x] The midterm paper still builds from the shared `generated/results.tex`. ✓ 2026-11-20 (Phase 6)
- [x] A source archive unpacks into one folder and compiles to the same PDF with no path outside it. ✓ 2026-11-20 (Phase 6; flat since the upload package of the same day: 21 files and no folder inside the archive)
- [x] The words "CertEx" and "Lychee" appear nowhere in the paper. ✓ 2026-11-20 (checked in the PDF and in the archive)
- [ ] The record of changes shows only changes present in the built PDF, and names what was asked
      for and not done (a second dataset, a library baseline on the same GPU, an evaluation of
      answers) as plainly as what was done.
- [ ] The summary e-mail fits on one screen and every change it names can be found in the record.
- [ ] Both carry the co-authors' approval, recorded in this file with the date, before the author
      sends them.

## 6. Requirements

- **Honesty of the record.** The refuted bytes prediction (H1) stays in the text and in Table III.
  The eleven predictions that leave Table III are named as leaving, with a sentence that says one is
  unresolved and one invalid and that all are in the repository.
- **Time against the full-precision scan** is given as two measured medians. No ratio is formed,
  because the pipelines ran in a fixed order and no shuffled rerun exists on the real corpus.
- **The index** is named with its build and hardware (FAISS, M = 16, efConstruction = 64, one CPU
  core) wherever one of its numbers appears. No sentence says the GPU query is faster than the index.
- **The code** is called an 8-bit quantization code. The SZ link is one clause and Table I.
- **Voice:** memory note `paper-voice-own-work-no-ai-tells`. IEEEtran's own dash after "Abstract"
  stays.
- **Venue format:** ten pages with references, no appendix, plain `IEEEtran` conference mode, letter
  paper, no links or bookmarks (memory note `ieee-conference-submission-requirements`).
- **Results files are immutable.** Nothing in `results/` is edited. New numbers are derived in
  `analysis/` from recorded files.
- **Novelty wording (from the overview draft).** Choosing the rows to re-rank from an error bound,
  in place of a tuned parameter, is published with a probabilistic bound (`gao2024rabitq`, which
  calls the idea "not new"). The paper may describe its design that way and claims only its
  measurements. The sentence "What we add is the use of the quantizer's error bound …" proposed in
  the revision map is withdrawn. "To our knowledge" keeps the words "1,536-dimensional text
  embeddings".
- **Importance wording (from the overview draft).** The one study found that varies index recall
  inside a RAG pipeline reports only minor changes in answer quality (`leto2024optimal`, not yet
  VERIFIED). The paper therefore says that it did not measure answers and does not claim better
  ones. Its claim is that an exact top K removes the index as a source of error.
- **Motivation: FAISS and what changes for RAG (author, 2026-11-19; Reviewers 1, 2 and 3).** The text
  is Sections I-B and I-C of the overview draft, with its ledger rows I25 to I32. Four choices bind it.
  (1) FAISS gets three sentences: what it is and who develops it, that the paper which introduced RAG
  retrieved from a FAISS graph index, and that we use it for every index measurement. No sentence says
  how widely FAISS or graph indexes are used. (2) The contribution is stated for the retrieval step
  alone, as three properties: complete, no tuning, repeatable. (3) Potential impact names three uses,
  each worded as potential: assistants over an organization's own documents, tasks that must find
  every matching record, and question and answer pairs for training built from a store of verified
  facts. The third stays one clause with no claim that it was built, because Reviewers 2 and 3
  objected to it in the submitted paper. One GPU's capacity (`cap.int8`, `cap.fp32`) is given as
  arithmetic, with the sentence on what was timed beside it. (4) The limit is one sentence in the
  motivation: retrieval was measured and answers were not, with the one study on the question cited.
- **Top K, not top ten (author, 2026-11-19; Reviewer 2).** Wherever the guarantee or the window is
  described, the paper says top K and gives the range tested, K from 1 to 100 (seven values, offline).
  "Top ten" is used only for what was run at K = 10: the GPU timing and the index comparison.
- **Two passes, credited accurately (author, 2026-11-19).** The query is described as two passes: a
  scan of every vector in its one-byte form, then a full-precision rescore of the rows the bound
  cannot rule out, with the size and time of the second pass (a median of 33 rows and 0.016 ms on
  the real corpus). The one-byte form is credited with what it measurably gives: a quarter of the GPU
  memory, and a scan that was faster than the 32-bit scan in every run. It is not credited with
  making exact search fast, because the 32-bit scan on the same GPU is also about a millisecond
  (Reviewer 3, AI review W2).
- **Plain words.** Each term of the field is explained at first use, in the abstract as well as in
  Section I (Reviewer 1; author, 2026-11-19).
- **What goes to the reviewers.** Built from the difference between commit `3ddff74` and the final
  sources. Changes are attributed to Reviewers 1, 2 and 3 by their own words. Changes that came from
  the authors' own reading or from the AI review are listed as the authors' own, since the
  reviewers never saw that review. No internal note, schedule or candid aside from the revision map
  is copied into it.

## 10. Code Changes Overview

### Paper sources

| File | Change | Map section |
| --- | --- | --- |
| `certified_rescore_windows_8bit_gpu_camera_ready-2026-11-19.tex` (renamed from `exact_embedding_search_8bit_gpu.tex`) | Title, abstract; header comment rules updated | Title, Abstract |
| `sections/01_introduction.tex` | Rewritten from the approved overview draft: plain-language opening, a paragraph on FAISS and its link to RAG, what an exact retrieval step changes and its potential impact, the real query of Fig. 1 as the example, novelty first, four contributions reordered. The capacity sentence uses `\result{cap.int8}` and the timings their existing keys | I |
| `sections/02_background.tex` | One clause on what a proximity graph is; the quantization step named as scalar quantization; paragraph on existing 8-bit practice; Das et al. sentence corrected | II |
| `sections/03_method.tex` | Side-list size; fixed rate stated once; prescale explained; rounding factor with its argument; the three terms of δ′; pipelines as a named list with what each holds on the GPU; "no barrier" corrected | III |
| `sections/04_setup.tex` | τ explained; index and protocol paragraphs shortened; Table II rebuilt; "what ran where" table replaces the GPU-runs paragraph; Table III cut to eight rows | IV |
| `sections/05_results.tex` | Rebuilt as: the certified window; why eight bits; what the code buys on one GPU; what an index returns; limitations. Fig. 5 and five experiments leave. Hypothesis numbers leave the running text | V |
| `sections/06_conclusion.tex` | Mirrors the abstract | VI |
| `sections/07_data_availability.tex` | File table follows what stays in the paper | end |
| `figures/workflow_compact.tex` | Step 5 shows the lead pipeline with real-corpus medians and what stays on the GPU | Fig. 1 |
| `Makefile`, `make_source_archive.sh` (new) | New targets: the self-contained source archive (`make archive`, Phase 6, done), and a `latexdiff` PDF of the final sources against commit `3ddff74` (Phase 8) | none |
| `changes_for_reviewers_2026-11-2x.html` (new) | The visual record of changes, reviewer-facing | none |
| `summary_email_2026-11-2x.md` (new) | The summary e-mail, as text for the author to send | none |

Representative before and after, from the main file:

```latex
% before
million real text embeddings, with the codes in GPU memory, the query returned the
exact top ten for \result{real.res.exactq} of \result{real.queries} queries in a median of
\result{cmp.tgpu.ms}~ms, \result{rows.cpu.over.query.n1e6} times faster than an exact 8-bit scan
on 16 CPU threads.
% after (every key exists today except the second-pass time, which Phase 1 adds)
... a top-ten query took a median of \result{real.pcie.ms}~ms, of which the second pass took
\result{real.pcie.rescore.ms}~ms, and was exact for all \result{real.pcie.exactq} queries. A 32-bit
scan on the same GPU took \result{real.topk.ms}~ms.
```

### `analysis/` (Phase 1)

Most numbers the revision needs are already keys: `real.topk.*`, `real.pcie.*`, `real.res.*`, and
`rule.n1e6.k{K}.ratio|wmed|wmax` for every K on the grid (`add_part_two_keys`, `add_rule_keys` in
`analysis/make_results_tex.py`). New keys, all derived from recorded files and all appended:

| Keys | Source | Used for |
| --- | --- | --- |
| `real.<arm>.rescore.ms`, `.scan.ms`, `.gpu.gb` (arms `topk`, `pcie`, `res`, `host`; no rescore key for `topk`) | `results/2026-10-28_123615_c4real_h100.csv`, columns `rescore_ms` and `kernel1_ms`; the bytes held on the GPU are rows times bytes per row | Cost of the certificate; the same scan kernel's three medians; the same-GPU table |
| `fetch.n1e6.k{K}.f10`, `.f11`, `.f12` (queries exact), each with `.rows` (the fetch size), `.needed`, `.certok` | `results/offline/window_rule_rows1000000.csv`, columns `w_needed` and `cert_ok` | Fixed fetch sizes beside the certificate |
| `rule.n1e6.ratio.min`, `.max`, `rule.k.min`, `rule.k.max` | `results/offline/window_rule_rows1000000_summary.csv` | "2.0 to 3.3 rows per requested passage, for K from 1 to 100" |
| `ann.grid.ef{E}.recall`, `.missq`, `.read` | `results/offline/ann_rows1000000_summary.csv`, build A | Index accuracy table |
| `scan8.readrate.gbs`, `.share` | part 1 of job C4: the 8-bit scan's median at 10^6 rows, and the read bandwidth the same job calibrated | The sentence on the unprofiled kernel |
| `real.<arm>.wrongq`; `cmp.<arm>.ef.ms`, `.ef.missq`, `.np`, `.np.ms`, `.np.missq` (arms `pcie`, `topk`) (added in Phase 2) | The answer check of job C4; the timed index grid of job C3 | The comparison table: wrong answers for the GPU rows, and each index at the largest setting no slower than the lead pipeline |
| `model.eps{i}.*`, `model.b{bits}.*` (only if the exploratory check goes in) | `window_rows0100000_grid.csv`, `window_rows1000000_chosen.csv`, `window_rule_rows*.csv` | Window model across error bounds |

The pattern is the existing one, for example in `add_rule_keys`:

```python
out.add(f"{prefix}.ratio", tex_fixed(got["ratio_median"], 2))
out.add(f"{prefix}.wmed", tex_median(got["w_cert_median"]))
```

No existing key changes value or name, because the midterm paper reads the same file.

**Added in Phase 4 (2026-11-19): 1 key, 1,177 in all; no line changed or left.**
`ann.hnsw.max.missshare`, the queries that still miss at the largest registered search effort as a
share of the queries (10.5%), for the abstract.

**Added in Phase 3 (2026-11-19): 66 keys, 1,176 in all; again no line changed or left.**
`ann.time.ef{E}.recall`, `.read` and `ann.time.np{P}.recall`, `.read` (the index's accuracy from the
job that timed it); `ann.time.agree.s`, `.settings`, `.differing` (that job against the laptop study);
`real.<arm>.select.ms` (the selection: `select_ms` for `two_stage`, `kernel2_ms` for the others);
`red.b{bits}.wneeded` (the largest fetch any query needed at each code width);
`rows.pcie.scanshare.n1e5|n1e6|n3e6` (the scan's share of the lead pipeline's query).

**Added in Phase 2 (2026-11-19): 14 keys, 1,110 in all; again no line changed or left.**

**Added in Phase 1 (2026-11-19): 94 keys, 1,096 in all; no line of the file changed or left.** Values
worth knowing before the text is written: the second pass takes 0.016 ms of the 1.12 ms query; the
same 8-bit scan kernel has medians of 0.929, 1.00 and 1.35 ms in the three pipelines that use it; the
8-bit scan read its codes at about 1,660 GB/s, 45% of the calibrated bandwidth.

**The fixed fetch is defined as rounded up to whole rows** (`config.FIXED_FETCH_TENTHS`), so that an
over-fetch always adds at least one row. With that definition a fetch of 1.2 K was exact for all 1,000
queries at every K from 1 to 100, and a fetch of 1.1 K missed 6 queries at K = 10 and 2 at K = 50.
Rounded to the nearest row, 1.2 K adds no row at K = 1 and 2 and misses 7 and 11 queries there. The
rule was fixed after that was seen, no prediction is registered on these counts, and the paper must
state the rounding wherever it gives one of them.

## 11. Implementation Plan

Each phase ends with a recap and waits for "proceed". Dates are the target, not a promise.

### Before Phase 1: the file name (author, 2026-11-19)
- [x] Main file renamed to `docs/paper/ieee/certified_rescore_windows_8bit_gpu_camera_ready-2026-11-19.tex`; `Makefile`
      (`DOC`), `latexmkrc`, `.gitignore`, `README.md` and `docs/README.md` follow. ✓ 2026-11-19
- [x] The renamed paper builds unchanged: 10 pages, letter, no PENDING key, no `hyperref`, every
      font embedded (`make -C docs/paper/ieee check`). ✓ 2026-11-19
- Older task documents (010, 012) and `docs/paper/ieee/backup/` keep the old name; they are records.
  The old build products (`exact_embedding_search_8bit_gpu.pdf`, `.aux`, `.log` and so on) are still
  on disk, untracked, and were not deleted.

### Phase 1: Numbers (Thu 19 – Fri 20 Nov)
- [x] New keys added with typed readers that fail fast on a missing column:
      `analysis/make_results_tex.py` (`add_fetch_keys`, `add_read_rate_keys`, additions to
      `add_part_two_keys`, `add_ann_keys`, `add_rule_keys`), `analysis/study_window_rule.py`
      (`read_per_query`, `fixed_fetch`), `analysis/c4_results.py` (`arm_phase_median`),
      `analysis/config.py` (`FIXED_FETCH_TENTHS`). ✓ 2026-11-19
- [x] `ruff check`, `ruff format --check` and `mypy` clean on `analysis/` (26 files). ✓ 2026-11-19
- [x] `docs/paper/midterm/generated/results.tex` regenerated: 94 lines added, none changed or
      removed; `make_results_tex --check` reports that the file matches the recorded tables. ✓ 2026-11-19
- [x] The midterm paper still builds (`make -C docs/paper/midterm pdf`), and so does the IEEE
      paper. ✓ 2026-11-19

### Phase 2: Method and setup (Thu 19 – Fri 20 Nov)
- [x] `sections/03_method.tex` per the map's notes on Section III: the code's size stated once
      (`m-bytes`, `m-ratio`, `m-gb`), the bytes prediction beside the measured ratio (`m-fewer`), Table I
      retitled (`t1`), the prescale explained (`m-prescale`), the rounding factor with its argument
      (`m-round`), the margin as a displayed equation with its three terms named (`m-deltap`), "exact"
      defined as equal to a full `fp32` scan (`m-fp32exact`), the model as a description of the typical
      query (`m-model`), the range of K in its own paragraph (`m-k`), "no block-level barrier"
      (`m-barrier`), the four pipelines as a named list (`m-pipes`), the host timer reworded
      (`m-favors`). ✓ 2026-11-19
- [x] `sections/04_setup.tex` per the notes on Section IV: τ derived (`s-tau`), index and protocol
      paragraphs shortened to one (`s-index`, `s-protocol`), the table of what ran where (`s-where`),
      the comparison table rebuilt with one row per method and setting (`t2`), the table of predictions
      cut to eight rows with the sentence on the other eleven (`s-prereg`, `t3`). ✓ 2026-11-19
- [x] Fourteen keys appended in `analysis/make_results_tex.py` so that the comparison table types no
      number: `real.<arm>.wrongq` (queries minus exact), and `cmp.<arm>.ef.ms`, `.ef.missq`, `.np`,
      `.np.ms`, `.np.missq` for the arms `pcie` and `topk` (the largest index setting no slower than
      that arm, with its own time and count). `ruff`, `ruff format --check` and `mypy` clean; no
      existing line of `results.tex` changed. ✓ 2026-11-19
- [x] `make -C docs/paper/ieee check`: no PENDING key, no `hyperref`, fonts embedded, letter size, no
      overfull box. 11 pages, expected until Phase 3 cuts Section V. ✓ 2026-11-19

**Decisions taken while writing Phase 2 (each can be reversed in one edit):**

- **Pipeline names in the paper:** *full-precision scan* (`gpu_warp_topk`), *8-bit, vectors on the
  host* (`two_stage_gpu`, the lead), *8-bit, vectors on the GPU* (`two_stage_gpu_res`), *8-bit, host
  selection* (`two_stage`). "Host" is defined once, in Section III-C, as the computer's processors
  and main memory. New text says "GPU" where the submitted text said "device".
- **Table numbers.** The table of what ran where comes first in Section IV and is Table II. The
  comparison is Table III and the predictions Table IV (II and III in the submission). The map and
  the sections above keep the submission's numbers; the record of changes (Phase 8) must give both.
- **The table of predictions keeps the labels** (H1, H3, H4, H5, H8b, H10a, H10b, H12), so that a
  reader can find each in `docs/spec/midterm_predictions.md`. The running text will not use them.
- **Labels for Section V.** Sections III and IV point at `sec:res-window`, `sec:res-reduction`,
  `sec:res-scan` and `sec:res-index`. Phase 3 keeps those four labels on the new subsections A to D
  (`sec:res-scan` becomes "What the Code Buys on One GPU") and drops `sec:res-device` and
  `sec:res-equal`.
- **The host baseline `cpu_simd_omp` is no longer described in Section IV**, because the experiments
  that used it leave the paper. If Fig. 6 keeps its host lines (Phase 5, no redraw), its caption must
  say what they are.

**Found while writing Phase 2:**

- **The submitted Table II named the wrong node type for the index timing.** It said "one core of an
  H100 SXM node". Job C3 (1216040) ran on host g003, partition `gpu-h100`, the H100 NVL partition
  (`results/slurm-1216040.out`, line 3), the same node type as job C4 and the same processor model
  (Intel Xeon Platinum 8462Y+). The revised tables name the processor and do not say SXM. The key
  `ann.time.place.s` never said SXM and is unchanged.
- **The cluster's index run reproduced the laptop's counts.** For build A at the seven settings the
  two share (efSearch 10 to 640), `results/2026-10-29_044034_c3acc_h100.csv` and
  `results/offline/ann_rows1000000_summary.csv` give the same queries missing, mean recall and median
  vectors read. Phase 3 can therefore take the index table from the cluster file alone, which also
  holds efSearch 1,280 to 5,120, and should add a key that checks the agreement before the text
  states it.
- **The synthetic part of job C4 rescored a fixed window of 101 rows** (`jobs/c4_order_a.txt`),
  because random vectors have no meaningful window. Section IV now says so, and Phase 3 must repeat
  it wherever a synthetic time is quoted.
- **With the lead at 1.12 ms, the index rows "within our time" are efSearch 200 (unchanged) and
  nprobe 2** (the submitted table showed nprobe 4, which is within 1.47 ms and not within 1.12 ms).

### Phase 3: Results (Fri 20 Nov)
- [x] `sections/05_results.tex` rebuilt in the five parts (A the certified window, B why eight bits,
      C what the code buys on one GPU, D what an index returns, E limitations). Fig. 5 of the
      submission removed with its paragraph; its finding is one sentence in C. The streamed scan,
      the four-GPU scan, the phase sums, the cold-start arithmetic and the ratios across two GPU
      models are out. No hypothesis label is left in the running text. ✓ 2026-11-19
- [x] Tables added: the window for each K with the fixed fetch sizes beside it (one table, map notes
      `r-ktable` and `r-fixed`), the same GPU with and without the code (`r-samegpu`), the index at
      ten settings (`r-idx-table`). The table of code widths gained the column of the largest fetch
      any query needed (`t4`, `r-4bit`). ✓ 2026-11-19
- [x] 66 keys appended (`analysis/make_results_tex.py`, `analysis/index_times.py`); `ruff`,
      `ruff format` and `mypy` clean; no existing line of `results.tex` changed; the midterm paper
      still builds. ✓ 2026-11-19
- [x] `sections/01_introduction.tex`: three label references repointed (`fig:time`,
      `sec:res-device`, `sec:res-equal` no longer exist). Nothing else in Section I changed; Phase 4
      replaces it. `sections/04_setup.tex`: one sentence added with `ann.time.agree.s`. ✓ 2026-11-19
- [x] `make -C docs/paper/ieee check`: no PENDING key, no `hyperref`, fonts embedded, no overfull
      box, no undefined reference. 11 pages: ten, plus references [27] to [31]. ✓ 2026-11-19
- [x] Exploratory model check: **out for now.** Its keys and text are not written, and the paper has
      no room for its table at this point. The rule of §2 still applies: it may go in if finished by
      Sat 21 Nov, 18:00 EST, labelled exploratory, with the departure logged first, and only if
      Phase 5 frees the space. ✓ 2026-11-19

**Decisions taken while writing Phase 3 (each can be reversed):**

- **The window by K and the fixed fetch are one table**, not two as the map drew them. It also
  carries the share of queries for which the model is within 2x of the window, at every K, so the
  weaker fit at K = 1 and 2 (71.8% and 81.0%) is shown and not only the registered K = 10.
- **The same-GPU table has the three pipelines that select on the GPU.** The host-selection pipeline
  is one sentence beside it and a row of the comparison table. The table gives memory, scan,
  selection, second pass and whole query, in the order the pipelines ran. The synthetic,
  shuffled-order medians are in the text.
- **The index table is taken from the cluster job alone**, ten settings from 10 to 5,120, with the
  time per query on one CPU core in its last column.
- **Limitations is a list of seven items.**
- **Table and figure numbers after Phase 3.** Tables: I the code beside SZ, II what ran where, III
  the comparison, IV the predictions, V the window for each K, VI code widths, VII the same GPU,
  VIII the index. Figures 6 and 7 of the submission are Figs. 5 and 6.

**Found while writing Phase 3:**

- **The map's note on the selection had the wrong number.** It said the selection took 0.0035 ms on
  the GPU. In the real-corpus file the `select_ms` column of the device pipelines holds the host's
  prescale and final pick; the selection on the GPU is `kernel2_ms`, a median of 0.0478 ms for the
  lead pipeline, against 8.26 ms for one host thread in `two_stage`. The paper uses 0.0478 and 8.26
  (`real.pcie.select.ms`, `real.host.select.ms`), and the map is corrected.
- **The fixed order within each query** was `gpu_warp_topk`, `two_stage_gpu_res`, `two_stage_gpu`,
  `two_stage` (`results/2026-10-28_123615_c4real_h100.csv`). The 8-bit scan kernel's medians fall
  along that order: 1.35, 1.00 and 0.929 ms. The paper states this and says the cause was not
  established. The submitted text named a power cap. The job log's two snapshots of the GPU's
  clock-event flags (`results/slurm-1216260.out`, before: idle; after: none) do not show one, and
  no measurement isolates the cause, so the phrase is gone. If the author has other evidence for
  it, the sentence in Section V-C is the place to restore it.
- **Phase 5 has more to do than captions.** Fig. 6 (wrong answers against time) still draws the
  submitted headline at 1.47 ms, a top axis in multiples of "ours", a cold-start point and its own
  table, which repeats the comparison table and gives cross-hardware ratios. Fig. 5 (time against
  rows) still mixes two GPU models, a 16-thread host scan and HNSW markers. Its caption now says so
  plainly. Recommendation: regenerate Fig. 6 without its table, top axis and cold point and with the
  lead pipeline marked (frees about two inches), and replace Fig. 5 by a table of three sizes on one
  GPU or redraw it for one GPU.

### Phase 4: Overview and conclusion (done 2026-11-19, the day the author approved the overview draft)
- [x] The three candidate sources read at source and entered as VERIFIED in
      `docs/literature/related_work.md` §15, with what each may be cited for: `leto2024optimal`
      ([F] §3.1, §3.2, §4, §4.1 and Table 3 of the arXiv text), `barnett2024seven` ([F] abstract and
      §5; version of record CAIN 2024, doi:10.1145/3644815.3644945) and `zhang2018highrecall` ([F]
      abstract and introduction; version of record *Information Retrieval Journal* 23(1), 2020,
      doi:10.1007/s10791-019-09361-0). `douze2026faiss` raised to [F] for its §3.5 and the scalar
      quantizer paragraph of §4.1. BibTeX in `docs/literature/verified_refs.bib` (three new entries)
      and `docs/paper/ieee/refs.bib` (four, with `douze2026faiss`). ✓ 2026-11-19
- [x] Title and abstract in `docs/paper/ieee/certified_rescore_windows_8bit_gpu_camera_ready-2026-11-19.tex`,
      as approved; the header's rules rewritten for the camera-ready version. One key added for the
      abstract, `ann.hnsw.max.missshare` (`analysis/make_results_tex.py`, `add_ann_keys`): 1,177
      keys, no other line of `generated/results.tex` changed. ✓ 2026-11-19
- [x] `docs/paper/ieee/sections/01_introduction.tex` rewritten from the approved draft: five
      subsections (Retrieval for Language Models; What an Index Leaves Out; What an Exact Retrieval
      Step Changes; Approach and What Is New; Contributions). The invented example is gone and the
      query of Fig. 1 is the example. Fig. 1 keeps the caption of Phase 5 and gains the colour key.
      ✓ 2026-11-19
- [x] `docs/paper/ieee/sections/02_background.tex`: one clause on the graph and `efSearch` tied to
      "search effort"; Section II-A no longer repeats what Section I-B says about FAISS and
      pgvector (it keeps pgvector's default values and the sentence that FAISS is a different code
      base); the quantization stage named as uniform scalar quantization, older than SZ, with what
      the paper takes from the SZ line of work; a paragraph on existing 8-bit practice; the sentence
      on Das et al. no longer says what their stage "does not preserve". ✓ 2026-11-19
- [x] `docs/paper/ieee/sections/06_conclusion.tex`: one paragraph that mirrors the abstract, limits
      in its last two sentences, no comparison of time with the index. ✓ 2026-11-19
- [x] Space recovered to stay at ten pages (see below), including the data-availability table of
      Phase 6 (`sections/07_data_availability.tex`), which now lists only what the paper reports.
      ✓ 2026-11-19
- [x] `make -C docs/paper/ieee check`: **10 pages**, no PENDING key, no `hyperref`, fonts embedded,
      no overfull box, no undefined reference or citation. `ruff`, `ruff format` and `mypy` clean.
      The midterm paper still builds. "CertEx" and "Lychee" appear nowhere in the PDF. ✓ 2026-11-19

**Departures from the approved wording (five, each to match a source or a record):**

- "RAG has become a common way to build assistants…" reads "RAG is increasingly used to build
  assistants…". Barnett et al. say "increasingly", and nothing read supports "common".
- "Our store holds one million short encyclopedia entries" reads "Our data are one million short
  encyclopedia entries, of which we hold out 1,000 to use as queries", and the example is "the
  held-out entry". This is the clause the draft's own note 1 ("Where a newcomer may still stumble")
  asked for.
- "We timed queries on up to three million" gains "synthetic rows" (ledger row I31).
- "32-bit vectors" in the first sentence of Section I-D reads "vectors in 32-bit floating point
  (`fp32`)", because Section III uses the short name and the submitted introduction defined it.
- Contribution 1 gives its model figure "at K = 10", and contribution 3 gives the 16-bit window
  through its key ("a window of 10 rows, the top ten alone"). "Thirty-one of the 999,000 rows"
  reads "Only 31 of the 999,000 rows", so that the count is the sample query's macro and not a
  typed word.

**What was cut to stay at ten pages.** The new text put the paper 0.7 of a column over. The
approved abstract and Section I were not shortened. In order of size:

- **Reference list.** In `refs.bib` (the paper's copy only; `verified_refs.bib` keeps the full
  forms) the venue names of the cited entries are abbreviated as the IEEE Reference Guide
  prescribes, the `url` field left four entries that already carry an arXiv number or full
  proceedings details (`lewis2020rag`, `das2026gpuretrieval`, `xiao2026spherical`,
  `weber1998vafile`), and the workshop note left `xiao2026spherical`. The file's header records it.
- **Three citations left with their experiments:** `lee2010debunking` and `wilkinson2024offload`
  (the host baseline) and `gregg2011where` (the streamed scan). Section III-C already says what one
  timed repetition covers.
- **Eq. (4) of the submission, the query's time split into terms (Section III-C),** became one
  sentence. No other part of the paper referred to it, and Section V-C gives each term as
  measured. Section V-C now defines `b` where it uses it. **This is the one cut of content the
  author may want back; restoring it costs about 2 in, to be paid for elsewhere.**
- **Conclusion** written as one paragraph. **Section IV:** "Availability" folded into the last
  sentence of the paragraph before it, and the paragraph beside the table of what ran where keeps
  only what the table does not say. **Section III-A:** the two sentences on the scan-time ratio
  became one clause, since Sections I and V-C give the numbers. **Section II-B:** the SZ stages
  named once, since Table I lists them. **Section V:** two sentences that restated their
  neighbours, and a shorter last limitation.

**Decisions taken in Phase 4:**

- **The exploratory window-model check is out.** There is no room for it, and the deadline rule of
  §2 no longer applies.
- **Existing 8-bit practice (Reviewer 3) is stated from two sources only:** FAISS's 8-bit uniform
  scalar quantizers and its refinement step over a shortlist (`douze2026faiss`), and the one
  production system (`das2026gpuretrieval`). The map's proposed sentence that "several vector
  databases store 8-bit vectors" is not in the paper, because no source read supports it.
- **The key `zhang2018highrecall` keeps the year of its arXiv record;** the entry itself is the
  journal article of 2020.
- **Keywords unchanged.**

**For the phases that follow:**

- The Acknowledgment still names "Claude Fable 5.1 and Claude Opus 5.5". This revision was drafted
  with Claude Fable 5.2. The sentence and `anthropic2026claude` need the author's decision before
  the upload (Phase 6 or 7). **Decided 2026-11-20: the author keeps the Acknowledgment as
  submitted.**
- The repository's `README.md` still carries the submitted title and the sentence "faster than the
  index can approach that accuracy". It points at `draft_2026-10-30.pdf`, so it is correct for that
  file; it changes with the camera-ready snapshot in Phase 6.
- Two underfull lines remain in the Data Availability paragraph (long file paths), as in the
  submission.
- On page 1 the right column is stretched above the heading of Section I-B, because the heading
  of Section I-C cannot end the column. It is within IEEEtran's normal behaviour; a layout pass in
  Phase 6 can close it if a line of text moves.
- The abstract is 249 words in the built PDF, one under IEEE's limit.

### Phase 5: Figures (done 2026-11-19, ahead of Phase 4 at the author's request)
- [x] `figures/workflow_compact.tex` (Fig. 1) redrawn for the lead pipeline, all five steps with
      real-corpus medians and no asterisk: the 32-bit vectors "kept in host memory", "1.53 GB on the
      GPU", the scan (`real.pcie.scan.ms`), the selection (`real.pcie.select.ms`), the second pass
      (`real.pcie.rescore.ms`) and the whole query (`real.pcie.ms`). Step 2 is "8-bit code", and
      `fp32` has one spelling. `figures/workflow.tex` (the README's full-width version) and its
      `.png` follow, with the README's caption. Fig. 1's caption in `sections/01_introduction.tex`
      updated (`make -C docs/paper/ieee workflow`). ✓ 2026-11-19
- [x] The chart of wrong answers against time redrawn as a new file,
      `docs/paper/midterm/figures/results-9-wrong-vs-time.pdf` (`plot_wrong_vs_time` in
      `analysis/plot_paper.py`, drawn with `results-5` by `draw_c4_figures`). Every label names its
      hardware, the lead pipeline is the filled mark, and the top axis in multiples of "ours", the
      two shaded bands, the cold-start point and the table under the chart are gone. The labeled
      index settings are the rows of the comparison table (efSearch 40, 200, 800, 5,120; nprobe
      1,000). It is 2.6 in tall where `results-5` was 4.65. `results-5-gpu-vs-index.pdf` is untouched
      (the map and the record of changes show it as submitted). `ruff`, `ruff format` and `mypy`
      clean. ✓ 2026-11-19
- [x] The figure of time against rows (`results-8-time-vs-rows.pdf`, Fig. 6 of the submission) is
      replaced in the paper by a table of three sizes on one H100 NVL (`tab:rows`: the two scans
      alone, the two whole queries and the selection, every value an existing `sel.*` key). The
      figure file stays in the repository. ✓ 2026-11-19
- [x] `make -C docs/paper/ieee check`: **10 pages**, no PENDING key, no `hyperref`, fonts embedded,
      no overfull box, no undefined reference. ✓ 2026-11-19

**Decisions taken in Phase 5 (each can be reversed):**

- **A table in place of the time-against-rows figure.** On one GPU model there are three corpus
  sizes, and three points per line are better read as numbers. The alternative the map named, a
  redraw for one GPU, would take the same 2.9 in as the old figure; the table takes about 1.2 in.
  To reverse: restore the `figure` block from commit `70517d0` or draw a new one.
- **The new chart is a new file**, so that the midterm paper, the README of 30 October and the
  record of changes keep the submitted drawing.
- **Table and figure numbers after Phase 5.** Tables: I the code beside SZ, II what ran where, III
  the comparison, IV the predictions, V the window for each K, VI code widths, VII the same GPU,
  VIII time against corpus size, IX the index. Figures: 1 the query, 2 the window (concept), 3 the
  window per answer, 4 code widths, 5 wrong answers against time.

**For Phase 4 to know:** Section I still holds the submitted text except for three label
references (Phase 3), one sentence and the caption of Fig. 1 (Phase 5). The new Fig. 1 caption
belongs to the redrawn figure and must survive the rewrite of Section I. About 0.45 of a column is
free on page 10; the overview draft adds about 280 words and up to four references.

### Phase 6: Build, compliance and source archive (done 2026-11-20)
- [x] `make -C docs/paper/ieee check`, extended to the rest of IEEE Xplore's checklist
      (`docs/paper/ieee/Makefile`): **10 pages**, letter size, PDF 1.7, not encrypted, no PENDING
      key, no `hyperref`, every font embedded and subset, no Type 3 font, no link, no bookmark or
      annotation, no attachment. No overfull box and no undefined reference in the log. ✓ 2026-11-20
- [x] `sections/07_data_availability.tex` updated (done in Phase 4, to recover space). ✓ 2026-11-19
- [x] `make -C docs/paper/ieee archive` (`docs/paper/ieee/make_source_archive.sh`) writes
      `certified_rescore_windows_8bit_gpu_camera_ready-2026-11-19_source.zip` (324 kB, 21 files in
      one folder): the main file, `macros.tex`, `sections/`, `generated/results.tex`, the five
      figure PDFs with `figures/workflow_sample.tex`, `refs.bib` cut to the 32 cited entries,
      `bstctl.bib`, the built `.bbl` and a `README.txt`. The script compiles a copy on its own and
      stops unless the bibliography, the text and the rendering of every page equal the paper's.
      ✓ 2026-11-20
- [x] The zip unpacked in a scratch folder outside the repository and compiled by hand (`pdflatex`,
      `bibtex`, `pdflatex` twice, no `latexmk`): 10 pages, the same text and the same rendering as
      the paper, no path that leaves the folder. ✓ 2026-11-20
- [x] Snapshot `docs/paper/ieee/draft_2026-11-20.pdf` (the PDF built 2026-11-19 21:38 EST); rows in
      `docs/README.md`; the repository's `README.md` now carries the camera-ready title, what the
      paper claims, the new snapshot and a findings table without the withdrawn comparisons.
      ✓ 2026-11-20

**Decisions taken in Phase 6 (each can be reversed):**

- **The archived sources carry no full-line comments.** The comments in the repository's sources
  are working notes (reviewer names, task numbers, the author's instructions), which a publisher's
  staff should not have to read. Trailing comments on code lines stay. To archive the sources as
  they are, remove the `strip` step in `make_source_archive.sh`.
- **The archive holds the whole `generated/results.tex`** (1,177 keys), not only the keys the paper
  uses. Several tables build their key names from a macro argument, so a filter by text search
  would miss some.
- **The archive's `refs.bib` holds only the cited entries.** The built `.bbl` is included, so the
  bibliography also builds without `bibtex`.
- **Not in the archive:** `IEEEtran.cls` and `IEEEtran.bst` (IEEE's own, in every TeX
  distribution), the TikZ source of Fig. 1 (its PDF is there), and the built PDF, which is
  uploaded separately.
- **The script deletes nothing.** It stages and compiles in a new folder under `$TMPDIR` and moves
  the finished zip over an older one. A first version cleared a `build/` folder with recursive
  deletes; a safety check of the assistant's tooling refused to write it, and the design without
  deletes is the better one.
- **The snapshot is dated 20 November and precedes the co-authors' read.** If Phase 7 changes the
  paper, a later snapshot replaces it as the copy the README links.
- **The README's findings table** keeps the comparison with a 16-thread CPU scan, marked as in the
  repository and the submitted paper only, and drops the ratio that set a query on one GPU model
  against a host scan on another.

**Three instructions from the author after Phase 6 (2026-11-20):**

- [x] **The Acknowledgment stays as submitted.** The author quoted the submitted paragraph and
      asked for it to be kept. `sections/08_acknowledgment.tex` has not changed since commit
      `3ddff74`, so nothing was edited, and the question raised in Phase 4 is closed by the
      author's decision. ✓ 2026-11-20
- [x] **The chairs approved the title change** (reported by the author). Recorded in the main
      file's comment at the title, `README.md`, `docs/README.md` and the head of
      `title_change_request_2026-11-19.md`. ✓ 2026-11-20
- [x] **No internal credit to Claude Code or its models in the notes and comments of the paper's
      LaTeX files, the Acknowledgment aside.** Removed from `docs/paper/ieee/refs.bib`: the
      header's notes on the entries for the AI system, the note on confirming the model's name,
      and the uncited entry `anthropic2026opus`. Removed from the main file: the reference to
      `CLAUDE.md` in the header. Removed from `sections/05_results.tex`: two comments that named
      "the AI review" as the source of a change. What remains, by the author's rule: the
      Acknowledgment and its own comment, and the reference it cites (`anthropic2026claude`). The
      Limitations list still says in the paper's text that "the code was written with an AI system
      (see the Acknowledgment)"; it is text, not a note, and it was in the submitted paper. The
      built PDF and bibliography are unchanged (same text and rendering as `draft_2026-11-20.pdf`),
      and the archive was rebuilt. Not touched: the midterm paper's sources and the frozen copies
      under `docs/paper/ieee/backup/`, which name the models in the same way. ✓ 2026-11-20

**The upload package (author, 2026-11-20: "prepare a zip package for me to upload to the IEEE
site", with the conference's camera-ready instructions).** The instructions were read on 2026-11-20
at `wi-lab.com/cyberchair/2026/bigdata26/scripts/BigData_2026_Camera_ready_instruction.php?subarea=S58`,
with the final-submission page they link and IEEE's "Using IEEE PDF eXpress" page. What they ask,
and where the paper stands:

| The instructions | The paper |
| --- | --- |
| Workshop papers: 10 pages with figures, tables and references (two more can be bought at US$100 each) | 10 pages |
| IEEE conference template, page 612 x 792 points | IEEEtran conference, letter |
| A self-made PDF: Acrobat 5.0 compatibility, every font embedded and subset, graphics at 300 dpi or more | PDF 1.4 since 2026-11-20 (`\pdfminorversion=4` at the top of the main file and of `figures/workflow_compact.tex`); every font embedded and subset; no raster image, every figure is vector. The pages render the same as the PDF 1.7 build (compared at 110 dpi) |
| The PDF is checked, or the source converted, with IEEE PDF eXpress, Conference ID **70701X**. PDF eXpress takes LaTeX only as a zip of the source and image files | The PDF is ready for the check. The source zip is flat, with one `\documentclass` file and the built `.bbl` |
| Final submission: two files, the PDF and "the compressed file with all the electronic files, most importantly the source files" ("Tar, gzip, or uuencode them") | `docs/paper/ieee/camera-ready-upload/` (first written as `upload/`; the author renamed the folder on 2026-11-20, and the Makefile and `.gitignore` follow): the PDF, the source as `.zip` and the same files as `.tar.gz` |
| AI-generated content disclosed in the Acknowledgment: the system, the sections, the nature of use | The Acknowledgment, as submitted (author's decision) |
| Author names and their order unchanged from the submission | Unchanged (author block compared with commit `3ddff74`) |
| The copyright form before the camera-ready upload; a registration receipt; the in-person choice | The author's steps |
| Deadline: 23 Nov 2026, 11.59 pm Anywhere on Earth, "a firm, fixed deadline" | |

- [x] `make -C docs/paper/ieee upload` (`Makefile`, `make_source_archive.sh`) writes the three
      files. The archive is now **flat**: 21 files at its top and no folder, so that PDF eXpress
      and the conference's site can both take it. It replaces the one-folder layout of earlier
      the same day. ✓ 2026-11-20
- [x] Both archives unpacked in scratch folders and compiled by hand, once with the included
      `.bbl` alone and once with `bibtex`: 10 pages, the same text and the same rendering as the
      upload PDF. ✓ 2026-11-20
- [x] `draft_2026-11-20.pdf` replaced by the upload PDF, so the dated copy is the file prepared
      for upload. ✓ 2026-11-20

Advice recorded for the upload: send the **PDF** to PDF eXpress for checking, not the source for
conversion. A conversion compiles the source on IEEE's own TeX system, where different font or
package versions could move a line and push the paper past ten pages; the paper has 0.29 in to
spare. One of the included figure files (`concept-3-window.pdf`, exported from the design
canvas) is itself PDF 1.7, and pdfTeX notes it while building; the page content it contributes
uses nothing beyond PDF 1.4. If PDF eXpress objects to it, that figure is the first place to look.

**Done by the author on 2026-11-20:** the copyright form (its receipt is in
`camera-ready-upload/`, kept out of git) and the PDF eXpress check. The certified PDF,
`… [IEEE Processed].pdf` in the same folder, has the same text and the same rendering of every
page as the package's PDF (10 pages, PDF 1.4). The folder is tracked in git from that day,
receipts excepted, so that the files reach the author's other computer.

**Still for the author before the upload:** the final submission of the certified PDF and the
source zip, the registration receipt and the in-person choice. The
instructions name no first-page copyright line.

The paper as packaged has not been through Phase 7 (the review against the revision map and the
co-authors' read). If that changes the paper, `make -C docs/paper/ieee upload` rebuilds the
package.

### Phase 7: Review (Sun 22 Nov)
- [ ] Walk the map's register row by row against the built PDF.
- [ ] Audit: every number in changed text is a key; every new citation is VERIFIED.
- [ ] Co-authors' read of the paper (William Eiers, Xiaodong Yu) and fixes.

### Phase 8: Record of changes for the reviewers (Sun 22 – Mon 23 Nov, after the PDF is frozen)
- [ ] `latexdiff` PDF of the final sources against commit `3ddff74`.
- [ ] The one-page visual record: what changed, grouped by reviewer, with before and after for the
      title, the abstract, the lead result and each table or figure added, cut or rebuilt; then the
      requests not met and why.
- [ ] Every entry checked against the built PDF, not against the plan.

### Phase 9: Summary e-mail (Mon 23 Nov)
- [ ] One screen of text: the new title; the rewritten abstract and introduction; the change of
      lead result; tables and figures added, cut or rebuilt; the main rewordings by reviewer number;
      what was not done.

### Phase 10: Co-author review of both (before anything is sent)
- [ ] William Eiers and Xiaodong Yu read the record and the e-mail; fixes applied; their approval
      and its date recorded here.

### If time runs short, cut in this order
1. The redraw of Fig. 6 (captions and legends stay).
2. The window model across error bounds (already under a cut rule, §2).
3. Any sentence that needs a source not yet VERIFIED.
4. The redraw of Fig. 1, replaced by a caption that names the lead pipeline.

The paper's text, Tables II and III, the page limit and the source archive are never cut. Phases 8
to 10 are not bound to the 23 November upload unless the chairs ask for them with it.

### 👤 Author only
- [x] ✓ 2026-11-20 (reported by the author: sent, and the chairs approved). Confirm with the chairs
      that the title may change, **before** signing the copyright form. The letter is drafted: [`title_change_request_2026-11-19.md`](../paper/ieee/title_change_request_2026-11-19.md).
      It needs the paper number, and it goes to the chairs, who decide; the reviewers are anonymous.
- [ ] Sign the IEEE electronic copyright form with the final title; keep the receipt.
- [ ] Register at least one author; keep the receipt.
- [ ] Choose Yes or No for in-person presentation.
- [ ] Send the exact text of any first-page copyright line and any PDF eXpress conference ID from the author kit.
- [x] Approve the overview draft by Fri 20 Nov. ✓ 2026-11-19
- [ ] Upload the PDF and source by 23 Nov, and the two receipts by 26 Nov.
- [ ] Send the record of changes and the summary e-mail, after the co-authors' approval. Choose the
      channel: reviewers are anonymous, so it goes through the chairs.
- [ ] Commit and push when satisfied.
