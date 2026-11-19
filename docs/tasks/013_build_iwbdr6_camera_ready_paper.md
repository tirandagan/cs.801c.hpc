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
name and Phase 1 are complete (2026-11-19); Phase 2 waits for the author's "proceed".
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
| The three new sources the draft cites (`leto2024optimal`, `zhang2018highrecall`, `barnett2024seven`) | None is VERIFIED. Each is read at source and entered in `related_work.md` before it is cited. Any that is not VERIFIED by Sat 21 Nov, 12:00 EST, is dropped, and the sentence that leans on it is cut or kept as plain reasoning with no citation. After the third revision each carries one clause of Section I-C: the limit sentence (`leto2024optimal`), the find-every-record uses (`zhang2018highrecall`) and assistants over an organization's documents (`barnett2024seven`). If `leto2024optimal` is dropped, the limit sentence keeps its first half ("We measured retrieval and not answers") and cites the already VERIFIED Dimitropoulos and Mamoulis (arXiv:2606.04522) for the counter-position, or nothing. |
| Sources for the paragraph on FAISS | Settled on 2026-11-19 and recorded in `related_work.md` §14: the FAISS README (read for the sentences quoted), `douze2026faiss` (abstract) and `lewis2020rag`, raised to full-text depth for the opening paragraph of its Section 3, which says the system that introduced RAG retrieved from a FAISS index with an HNSW approximation over 21 million passages. `douze2026faiss` is in `verified_refs.bib` and must be added to `refs.bib` in Phase 4. |
| Form of the record of changes for the reviewers | Proposed: one page to look at, with the reviewer-facing content only, and a `latexdiff` PDF of the whole paper as the complete record. The author chooses the form and the channel. Reviewers are anonymous, so it reaches them through the chairs. |
| The window model across error bounds (exploratory) | In the paper only if its keys and text are finished by Sat 21 Nov, 18:00 EST, and only labelled as exploratory, with the departure logged in `docs/spec/midterm_predictions.md` before its paragraph is written. Otherwise it is left out. |
| Second corpus, profiler run | Not in this task. The second corpus is stated as a limitation. The unprofiled kernel gets the sentence recorded data support (read rate against calibrated bandwidth). A search on 2026-11-19 found a usable second corpus for later work: `CohereLabs/beir-embed-english-v3`, configs `nq-corpus` and `nq-queries` (1,024 dimensions, 3,452 real search queries, one 2.2 GB file holding exactly one million passages; no licence stated on its card). Adapting the offline study is a medium change, about seven files in `analysis/`, plus a spec delta and a predictions entry before the run. |

## 4. Context & Problem Definition

### Problem Statement

Three reviewers scored the paper Reject, Weak Accept and Weak Reject. The map reduces their comments
and the AI review's to six problems; the two that are contradictions in the paper are the lead
pipeline's memory and the credit given to the code for speed the GPU supplies. The rest are
presentation: vocabulary, volume, and results that cannot be found.

### Success Criteria

- [ ] Every row of the map's register is closed in the text, or appears in the Limitations list.
- [ ] The paper builds at ten pages or fewer, references included, with `make -C docs/paper/ieee check`
      reporting no PENDING key, no `hyperref`, and every font embedded.
- [ ] No number is typed: every measured value in changed text is a `\result{key}`.
- [ ] Every citation added is VERIFIED in `related_work.md` for what it is cited for.
- [ ] The midterm paper still builds from the shared `generated/results.tex`.
- [ ] A source archive unpacks into one folder and compiles to the same PDF with no path outside it.
- [ ] The words "CertEx" and "Lychee" appear nowhere in the paper.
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
| `Makefile` | New targets: the self-contained source archive, and a `latexdiff` PDF of the final sources against commit `3ddff74` | none |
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
| `model.eps{i}.*`, `model.b{bits}.*` (only if the exploratory check goes in) | `window_rows0100000_grid.csv`, `window_rows1000000_chosen.csv`, `window_rule_rows*.csv` | Window model across error bounds |

The pattern is the existing one, for example in `add_rule_keys`:

```python
out.add(f"{prefix}.ratio", tex_fixed(got["ratio_median"], 2))
out.add(f"{prefix}.wmed", tex_median(got["w_cert_median"]))
```

No existing key changes value or name, because the midterm paper reads the same file.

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
- [ ] `sections/03_method.tex` per the map's notes on Section III.
- [ ] `sections/04_setup.tex` per the notes on Section IV, with Tables II and III and the "what ran where" table.

### Phase 3: Results (Fri 20 Nov)
- [ ] `sections/05_results.tex` rebuilt in the five parts; Fig. 5 removed; window-by-K, fixed-fetch, same-GPU and index tables added.
- [ ] Exploratory model check in or out by the rule of §2.

### Phase 4: Overview and conclusion (Sat 21 Nov, after the author approves the overview draft)
- [ ] Title, abstract, `sections/01_introduction.tex`, `sections/02_background.tex`, `sections/06_conclusion.tex`.
- [ ] Any new reference VERIFIED in `related_work.md` first, then added to `refs.bib`
      (`douze2026faiss` is ready; the three candidates are under the rule of §2).
- [ ] Section II-A no longer repeats what Section I-B now says about FAISS and pgvector.

### Phase 5: Figures (Sat 21 Nov)
- [ ] `figures/workflow_compact.tex` step 5 redrawn (`make workflow`).
- [ ] Captions and legends of Figs. 6 and 7 name the hardware. A redraw of Fig. 6 only if time is left.

### Phase 6: Build, compliance and source archive (Sat 21 – Sun 22 Nov)
- [ ] `make check`: ten pages or fewer, no PENDING, no `hyperref`, fonts embedded, letter size.
- [ ] `sections/07_data_availability.tex` updated.
- [ ] Makefile target for the self-contained source archive; unpack and compile it in a scratch folder.
- [ ] Snapshot `draft_2026-11-2x.pdf`; rows in `docs/README.md`.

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
- [ ] Confirm with the chairs that the title may change, **before** signing the copyright form. The
      letter is drafted: [`title_change_request_2026-11-19.md`](../paper/ieee/title_change_request_2026-11-19.md).
      It needs the paper number, and it goes to the chairs, who decide; the reviewers are anonymous.
- [ ] Sign the IEEE electronic copyright form with the final title; keep the receipt.
- [ ] Register at least one author; keep the receipt.
- [ ] Choose Yes or No for in-person presentation.
- [ ] Send the exact text of any first-page copyright line and any PDF eXpress conference ID from the author kit.
- [ ] Approve the overview draft by Fri 20 Nov.
- [ ] Upload the PDF and source by 23 Nov, and the two receipts by 26 Nov.
- [ ] Send the record of changes and the summary e-mail, after the co-authors' approval. Choose the
      channel: reviewers are anonymous, so it goes through the chairs.
- [ ] Commit and push when satisfied.
