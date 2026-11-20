# docs/: the map

Everything in this project that is meant to be read lives here: what the course asks for, what we
are building and what we predict, the paper, the literature and the research behind the design,
how to use the cluster, and the task documents that drive the work. Code, job scripts and measured
data live outside this folder (see the [root README](../README.md)).

Each document has one of four statuses:

- **Current**: the authority today. Edit it when the thing it describes changes.
- **Frozen record**: dated, written once, kept as evidence. Never rewritten. A later record or the
  current spec wins where they disagree.
- **Superseded**: replaced by a newer version kept beside it. Read it only for history.
- **Generated**: written by a script. Never edit by hand; rerun the script.

## Reading order for someone new

| # | Read | Why | Time |
| --- | --- | --- | --- |
| 1 | [`paper/midterm/draft_2026-10-08.pdf`](paper/midterm/draft_2026-10-08.pdf), or build `paper/midterm/main.pdf` | The whole project in nine pages | 30 min |
| 2 | [`spec/spec_v2.md`](spec/spec_v2.md), then [`spec/spec_v3_delta.md`](spec/spec_v3_delta.md) | What is built and measured, exactly | 30 min |
| 3 | [`spec/midterm_predictions.md`](spec/midterm_predictions.md) | Hypotheses H1 to H8 and the thresholds that would refute them | 20 min |
| 4 | [`research/2026-10-06_novelty_search/novelty_report.md`](research/2026-10-06_novelty_search/novelty_report.md) | What is new in the paper, what is not, and which IEEE venues fit | 20 min |
| 5 | Section 0 of [`tasks/006_create_midterm_paper_draft.md`](tasks/006_create_midterm_paper_draft.md) | The task map: what is done, what is next, every deviation from the proposal | 15 min |
| 6 | [`course/course_knowledge_base.md`](course/course_knowledge_base.md) §1 | What CS 810-C requires for the midterm and the final | 10 min |

## Folders

| Folder | What it holds | Status |
| --- | --- | --- |
| [`course/`](course/) | The course's requirements and taught principles | Current |
| [`spec/`](spec/) | The specification (three versions), its change log, and the pre-registered predictions | v2 + v3 current, v1 superseded |
| [`proposal/`](proposal/) | The September proposal deck and a readable extract of it | Frozen record |
| [`paper/`](paper/) | The midterm paper and talk (LaTeX), and the IEEE venue paper with IEEE's conference template; the final paper will go beside them | Current |
| [`literature/`](literature/) | Every reference we cite, each checked at its source | Current |
| [`research/`](research/) | Dated research records: the design debate and the prior-art search | Frozen records |
| [`jarvis/`](jarvis/) | How to use JARVIS, the Stevens GPU cluster | Current |
| [`tasks/`](tasks/) | Numbered task documents: the plan for each piece of work and its progress | Each has a status line |
| [`experiments/`](experiments/) | Performance experiments with rollback plans (none yet) | Empty |

### `course/`

| File | What it is | Status |
| --- | --- | --- |
| `course_knowledge_base.md` | Every lecture, the syllabus and the grading rules condensed into one file, each principle mapped onto this benchmark. Read this instead of the slides. | Current |
| `slides/` | The lecture decks as handed out: `00_course_logistics.pdf`, `week1_intro_to_hpc.pptx`, `week2_gpu_architecture_cuda.pptx`, `week3_gpu_performance.pptx`, `week4_openmp.pptx` and `week4_openmp_restyled.pptx` (same lecture, two versions), `week5_compression.pptx` | Source material |

### `spec/`

| File | What it is | Status |
| --- | --- | --- |
| `spec_v2.md` | The benchmark specification: six implementations, the sweep, the 8-bit quantizer, the CSV schema, the timing rules. The single source of truth. | Current |
| `spec_v3_delta.md` | A delta on v2 (sections 1, 16, 20, 25 only): adds an offline index-recall comparator and hypothesis H8. Touches nothing in the GPU benchmark. | Current |
| `spec_v4_delta.md` | A delta on v3 (sections 16, 17, 20, 25): times the index on a JARVIS core (C14, H8 clause c) and adds the window-width rule (C15, H10). Touches nothing in the GPU benchmark. | Current (approved 2026-10-27) |
| `spec_v1.md` | The original specification from the September proposal (was named `…_spec_final.md`, though it is the first version) | Superseded |
| `spec_changelog.md` | What changed from v1 to v2 to v3, change by change (C1 to C13), and why | Current |
| `midterm_predictions.md` | Hypotheses H1 to H8 with numeric refutation thresholds, committed to git before any timed run. Its commit history is part of the evidence: thresholds are never changed after the data they judge has been seen. | Current, append-only |

New spec versions are stored beside the old ones as `spec_vN.md` and never overwrite them.

### `proposal/`

| File | What it is | Status |
| --- | --- | --- |
| `proposal_deck_v2.html` | The proposal presentation of 2026-09-15. A packed HTML bundle that cannot be edited by hand. | Frozen record |
| `proposal_deck_v2_extract/` | The same deck as text: `slides.md` (every slide with speaker notes) and the figures as SVG | Frozen record |

Task 007 will add deck v3 here as `proposal_deck_v3.*`.

### `paper/midterm/`

Build with `make pdf` (paper) or `make talk` (talk script) in this folder; TeX Live is required.
`make figures` redraws the data figures from `results/`.

| File | What it is | Status |
| --- | --- | --- |
| `main.tex` | The paper: title, authors, abstract, and the list of sections | Current |
| `sections/01_introduction.tex` … `07_acknowledgment.tex` | One file per section | Current |
| `macros.tex` | Packages, colours, and the `\result{key}` macro that prints a measured number, or a red PENDING tag if the number is not measured yet | Current |
| `generated/results.tex` | Every number the paper quotes, as `\result` keys | Generated by `analysis/make_results_tex.py` |
| `figures/concept-*.pdf` | The four concept figures (pipeline, quantizer, window, kernels) | Exported from the design canvas; sources in `figures/src/` |
| `figures/results-*.pdf` | The data figures. `results-9-wrong-vs-time.pdf` (2026-11-19) is `results-5` redrawn for the IWBDR-6 camera-ready paper: the hardware in every label, the pipeline with only the codes on the GPU as the lead mark, and no axis, band or table that ranks the GPU against the CPU core. `results-5` and `results-8` stay as submitted; the camera-ready paper no longer uses them | Generated by `analysis/plot_paper.py` |
| `refs.bib` | The paper's bibliography: `docs/literature/verified_refs.bib` as of 2026-10-04, plus one entry for the AI system | Current |
| `bstctl.bib` | A control entry for the IEEE bibliography style; prints nothing | Current |
| `talking_track.tex` | The speaker's script for the 20-minute midterm talk, reading the same numbers as the paper | Current |
| `draft_2026-10-08.pdf` | The latest compiled snapshot of the paper (built 2026-10-06, filed as the 2026-10-08 draft) | Frozen record |
| `draft_2026-10-05.pdf` | An earlier compiled snapshot, from 2026-10-05 | Frozen record |
| `Makefile`, `latexmkrc`, `.gitignore` | Build setup. `main.pdf` itself is not in git; build it. | Current |

### `paper/ieee/`

The paper for submission to [IWBDR-6](https://mercury-hpg.github.io/IWBDR-6/), the 6th International
Workshop on Big Data Reduction at IEEE BigData 2026: due 30 October 2026 (Anywhere on Earth), 6 or
10 pages including references, no appendix, single-blind. Build it with `make pdf` and check it
against IEEE's rules with `make check`. It reads its numbers and data figures from the midterm's
`generated/results.tex` and `figures/`, which both papers share.

| File | What it is | Status |
| --- | --- | --- |
| `certified_rescore_windows_8bit_gpu_camera_ready-2026-11-19.tex` | The paper's main file. Renamed on 2026-11-19 for the camera-ready revision (Task 013): a shorthand of the camera-ready title, "Certified Rescore Windows From Error-Bounded 8-Bit Quantization for Exact Embedding Search on a GPU", the version, and the date the revision began. Until then it was `exact_embedding_search_8bit_gpu.tex`, the name older task documents, the `backup/` folder and commit `3ddff74` use, after its first title ("Exact Embedding Search With Error-Bounded 8-Bit Codes on Graphics Processors, Measured Against a Graph Index"; it was `main.tex` until 2026-10-28). Retitled on 2026-10-30, from Task 012's review criteria: "Error-Bounded 8-Bit Codes for Certified Top-10 Embedding Search on a GPU": title, three authors, abstract and index terms; inputs the sections, the shared `../midterm/generated/results.tex` and the bibliography | Under revision for the camera-ready (Task 013, due 2026-11-23). The submitted version is commit `3ddff74` and `draft_2026-10-30.pdf` |
| `sections/` | `01_introduction.tex` to `08_acknowledgment.tex`: Introduction, Background and Related Work, Method, Experimental Setup, Results, Conclusion, Data Availability (where in `results/` the data behind each result is), Acknowledgment | Draft, 2026-10-28 |
| `draft_2026-10-29.pdf` | Compiled snapshot of the paper, built 2026-10-29 15:53, first title (10 pages) | Frozen record |
| `draft_2026-11-20.pdf` | Compiled snapshot of the camera-ready paper, built 2026-11-20 (Task 013, Phase 6): the new title, "Certified Rescore Windows From Error-Bounded 8-Bit Quantization for Exact Embedding Search on a GPU", the lead pipeline with only the codes on the GPU, 10 pages, PDF 1.4 as the conference's instructions ask. The same file as the PDF in `camera-ready-upload/`, the one prepared for IEEE PDF eXpress and the conference's final submission. Taken before the co-authors' read, so a later snapshot may follow. The copy linked from the root README | Current snapshot |
| `draft_2026-10-30.pdf` | Compiled snapshot of the version prepared for submission, built 2026-10-30 16:01 EDT: retitled "Error-Bounded 8-Bit Codes for Certified Top-10 Embedding Search on a GPU", revised for fit under Task 012, the copy the root README linked until 2026-11-20, and the baseline of the camera-ready revision (10 pages) | Frozen record |
| `draft_2026-10-28.pdf` | Earlier snapshot, built 2026-10-28 14:18 | Frozen record |
| `critique-reviewer-notes-11-18-2026.md` | The three IWBDR-6 referee reports as received on 2026-11-18 (Reject, Weak Accept, Weak Reject) | Frozen record |
| `draft_2026-10-30-review.md`, `.scores.json` | AI-generated referee report on the submitted draft, with its dimension scores | Frozen record |
| `revision_map_2026-11-19.html` | The submitted text with every change proposed in answer to the four reviews, marked in place and tagged by reviewer: 105 numbered notes, a register of all 55 reviewer comments, the proposed headline (the pipeline that keeps only the codes on the GPU, beside the fp32 scan on the same GPU), experiment tiers and open decisions. One self-contained page, also published as a private artifact | For review with William Eiers; no paper source has been changed yet. The author's decisions of 2026-11-19 are applied to it |
| `overview_draft_2026-11-19.md` | Draft of the camera-ready title, abstract and Section I, written to explain retrieval-augmented generation and its retrieval step to a reader new to them, with a claims ledger and the statements the evidence does not support. Revised three times on 2026-11-19 and approved by the author the same day; its text is in the paper, with five small departures listed in Task 013, Phase 4. Its three cited candidate sources are VERIFIED in `literature/related_work.md` §15 | Record of the approved text; the paper's sources are current |
| `title_change_request_2026-11-19.md` | Draft of the letter to the IWBDR-6 workshop chairs asking to publish the camera-ready under the new title, with the three reviewer comments that make the change necessary | Record: the author sent the letter and the chairs approved the change (reported 2026-11-20) |
| `figures/workflow.tex`, `.pdf`, `.png` | The GPU query step by step (stored embeddings, 8-bit code, scan, certified window, exact rescore) with one real query's sample rows and top ten, full width. Shown in the root README's "How the code works". Build with `make workflow` | Current |
| `figures/workflow_compact.tex`, `.pdf` | The same five steps and query in one column: Fig. 1 of the paper, in place of the midterm's quantizer figure since 2026-10-28. Since 2026-11-19 both workflow figures show the pipeline the camera-ready paper leads with (codes on the GPU, full-precision vectors in host memory), with medians over the real queries | Current |
| `figures/figure_preamble.tex` | Packages, colours and the `\result` macro shared by both workflow figures | Current |
| `figures/workflow_sample.tex` | The figures' sample values as `\wf...` macros, also read by the paper's Fig. 1 caption | Generated by `analysis/workflow_sample.py` from `results/offline/workflow_sample_rows1000000.json` |
| `macros.tex` | Preamble: packages, `\result{key}` and `\paperfig`, without the midterm's font change or its patch of the abstract heading | Current |
| `refs.bib`, `bstctl.bib` | The midterm's bibliography plus Claude Opus 5.5, the two ANN-Benchmarks entries and, since 2026-11-19, the FAISS library paper and three sources for the introduction (`related_work.md` §14 and §15). In this copy the venue names of cited entries are abbreviated in IEEE's style and four redundant URLs are dropped, to fit ten pages; `literature/verified_refs.bib` keeps the full forms. The control entry names every author below six | Current |
| `Makefile`, `latexmkrc`, `.gitignore`, `make_source_archive.sh` | The build, as for the midterm, plus `make check` (pages, page size, PDF version, fonts, PENDING keys, links, bookmarks, attachments) and, since 2026-11-20, `make archive` and `make upload`. `make archive` writes `certified_rescore_windows_8bit_gpu_camera_ready-2026-11-19_source.zip` and `.tar.gz`: the paper's source as one flat set of 21 files (numbers and figures copied in, full-line comments removed, cited references only), after compiling a copy on its own and comparing it with the paper. `make upload` puts the PDF and both archives in `camera-ready-upload/` (the author's name for the folder), the two files the conference's final submission takes (BigData 2026 camera-ready instructions, read 2026-11-20). The built PDF and the archives beside it are not in git. `camera-ready-upload/` is, since 2026-11-20, so that the exact files reach the author's other computers; it also holds the PDF that IEEE PDF eXpress certified that day ("[IEEE Processed]", the same pages as the package's PDF). Receipts in that folder are ignored, because the repository is public. The dated snapshots are tracked as before. | Current |
| `backup/2026-10-30_pre-shortlist/` | Source copy of the paper before Task 012's shortlist edits (`current/`, with the built PDF and the pre-C4 `results.tex`), and the three files changed on 29–30 Oct as they were before that session (`session_start/`); its `README.md` says how to restore either | Frozen record |
| `template/` | IEEE's LaTeX conference template, unmodified: the sample `IEEE-conference-template-062824.tex` (template version of 2024-06-27) with its PDF and `fig1.png`, `IEEEtran.cls` V1.8b, and `IEEEtran_HOWTO.pdf`, the class manual. Downloaded 2026-10-27 from the "Template (ZIP)" link on [IEEE's template page](https://www.ieee.org/conferences/publishing/templates). The class file matches TeX Live 2026's copy apart from line endings. | Source material, never edited |

### `literature/`

| File | What it is | Status |
| --- | --- | --- |
| `related_work.md` | The related-work dossier: every reference checked at its source, with how deeply it was read (full text, abstract or metadata) and what it may be cited for. Section 15 (2026-11-19) holds the three sources of the camera-ready introduction and the FAISS library paper's passages on 8-bit quantizers and re-ranking | Current |
| `verified_refs.bib` | BibTeX for those references. Cite only entries marked VERIFIED, and only for what their read depth supports. | Current |

### `research/`

Each record is a dated folder with its own `README.md`. Records are not instructions: where one
disagrees with the current spec, the spec wins, and a later record wins over an earlier one.

| Folder | What it is |
| --- | --- |
| `2026-10-04_midterm_debate/` | Why spec v1 became spec v2. Five position papers (IEEE reviewer, GPU literature, retrieval literature, course fit, feasibility), three debate rounds, a tally, the verdict (`40_verdict.md`) and the approved plan (`50_approved_plan.md`). |
| `2026-10-06_novelty_search/` | The prior-art search: what in the paper is new, the closest published work, wording fixes, and candidate IEEE venues. Start with `novelty_report.md` (also as PDF); the six numbered files are the search agents' reports. |
| `2026-10-27_hnsw_window_check/` | Whether the H8 comparison was unfair because HNSW was judged on its top 10 while the scan rescored a window of 31: a LaTeX note (`hnsw_window_check.tex` and PDF) with a one-build FAISS HNSW follow-up at 10⁶ rows (rescoring HNSW's top 31 or 101, the rank, in-degree and efSearch needed for every missed neighbour) and laptop per-query HNSW times at efSearch 10 to 5,120, beside the C1 H100 times. Scripts and data inside. Not the registered H8 run of Task 008, and its HNSW times are laptop times, never paper numbers (Task 009 is the JARVIS timing). |
| `2026-10-27_hnsw_benchmark_search/` | Which published HNSW and efSearch benchmarks fit our shape (ANN-Benchmarks, Katz's pgvector curves, cuVS Bench, VIBE, VectorDBBench, FAISS's own sweep), opened at source at page-summary depth, with a check showing that ANN-Benchmarks' `dbpedia-openai-1000k-angular` holds the same 1,000,000 documents as our corpus (embedded with ada-002, rows in another order), and proposals for Task 009. Nothing in it changes a task or the paper. |
| `2026-10-29_iwbdr_reviewer_objections/` | Task 012: what IWBDR-6 reviewers are likely to object to. `venue_evidence.md` (the committee, chairs, past editions, fit precedents and evaluation norms, IWBDR sources only), `shortlist.md` (pre-submission fixes, items 1–7 applied on 2026-10-30), `note_2026-10-30_updates.md` (for the co-authors: the fit changes, the committee findings and questions for Xiaodong Yu). The full register and three fresh-context reviews follow. |
| `2026-10-20_pgvector_hardware/` | What hardware published pgvector HNSW numbers come from (Supabase add-ons, Katz's 64-vCPU AWS runs, AWS Aurora), opened at source, with the 20 October laptop pilot (FAISS HNSW and IVF against an exact scan at 10⁶ rows) placed against them. Context for slide 6 of the midterm deck; never a paper timing. |
| `2026-10-15_index_recall_motivation/` | Whether "HNSW drops records an exact scan keeps" should become a focus: what the H8 pilot already shows, why the needle-in-a-haystack benchmarks test the generator and not the retriever, the hard-query and OOD literature, and a recommendation (motivation for the midterm, a registered H9 for the final). |

### `jarvis/`

Notes on the Stevens JARVIS cluster: access, hardware, partitions, job submission, storage, and the
environment verified for this project. Start with [`jarvis/README.md`](jarvis/README.md); the
everyday SLURM commands are in `cheat_sheet.md`. Builds happen on the login node; anything timed runs as a
SLURM job.

### `tasks/`

One document per piece of work, numbered in the order they were created. Each opens with a status
line; section 0 of Task 006 is the task map that orders them.

| Task | Status (2026-10-06) |
| --- | --- |
| `001_batched_query_impact_analysis.md` | Superseded, never implemented. Do not implement. |
| `002_create_jarvis_hello_gpu_smoke_test.md` | Done (the `smoke/` folder) |
| `003_create_spec_v2_midterm_scope.md` | Done: spec v2, shared names, predictions |
| `004_build_offline_fidelity_study.md` | Done: H3, H4, H5 measured on real embeddings; verdicts in `results/offline/VERDICT.md` |
| `005_build_midterm_benchmark.md` | In progress: source builds and validates on an H100; jobs C0 to C2 not yet run |
| `006_create_midterm_paper_draft.md` | In progress: full draft builds; GPU results pending |
| `007_create_proposal_deck_v3.md` | Approved, not started |
| `008_add_index_recall_comparator.md` | In progress: H8, the offline FAISS recall comparator |
| `009_add_hnsw_query_timing_jarvis.md` | Awaiting approval: HNSW query time on a JARVIS core (job C3) |
| `010_build_iwbdr6_ieee_paper.md` | In progress, first draft built: the IWBDR-6 paper on IEEE's conference template, due 30 Oct 2026 |
| `011_build_gpu_selection_pipeline.md` | Awaiting approval: selection on the GPU, the window-width rule, the real corpus on the GPU, the index comparison and the records × questions map (final project) |
| `012_create_iwbdr_reviewer_objection_register.md` | Awaiting approval (revised 2026-10-30): a one-page pre-submission shortlist (fit and page 1, text-only fixes) by 14:00 EDT on 30 Oct, then a register of likely IWBDR-6 objections ordered by review criterion, from IWBDR-only venue evidence and reviews matched to the program committee |
| `013_build_iwbdr6_camera_ready_paper.md` | In progress, approved 2026-11-19 (file renamed, Phases 1 to 6 of 10 done: the numbers, every section of the text, the title and abstract, the figures, the compliance checks, the source archive and the snapshot `draft_2026-11-20.pdf`; ten pages; Phase 7, the review against the revision map and the co-authors' read, is next): the camera-ready version of the IWBDR-6 paper from the reviews of 2026-11-18, due 23 Nov 2026. Links to `paper/ieee/revision_map_2026-11-19.html` for every change; adds a few result keys and a self-contained source archive; runs no job |

### `experiments/`

Each experiment gets a folder `NNN_short_name/` with `rollback.md`, `baseline.csv` and optional
`notes.md`.

| Folder | What it is | Status |
| --- | --- | --- |
| `001_device_selection/` | Selection on the GPU (Task 011, WP-B). Job C1 frozen as its baseline: every timed row of the arms C4 re-measures, per-run medians and "within noise" bands, generated by `make_baseline.py`; `notes.md` holds the host-selection telemetry (92% of the 8-bit pipeline at 10^6, and a host-side disagreement between C1's two runs) | Planned; the change itself waits for the final |

## Conventions

- **Specs are never overwritten.** A new version is a new file beside the old one, and
  `spec/spec_changelog.md` records the change.
- **Records are dated and frozen.** Research records keep their date in the folder name. The
  2026-10-06 reorganization changed only the file paths inside them.
- **Numbers enter the paper only through `\result{key}`**, generated from the CSVs in `results/`.
  A number that has not been measured prints as PENDING, never as a placeholder value.
- **`results/` is outside `docs/` and is immutable.** Every job writes a new, dated file; none is
  edited or deleted.
- **Tasks are named `NNN_verb_object.md`**, with an implementation verb (Create, Build, Add, …).
- **Keep this file current.** When a document is added, moved or retired, update its row here in
  the same commit.

## Old paths (before 2026-10-06)

Until 2026-10-06 this folder was `ai_docs/` and the paper was `report/midterm/`. Git history, the
files in `results/` (which are never edited) and links shared before that date still use the old
paths. They map as follows (`git log --follow <new path>` shows a file's history across the move).

| Old path | New path |
| --- | --- |
| `ai_docs/` | `docs/` |
| `ai_docs/docs/course_slides/course_knowledge_base.md` | `docs/course/course_knowledge_base.md` |
| `ai_docs/docs/course_slides/Intro.pdf` | `docs/course/slides/00_course_logistics.pdf` |
| `ai_docs/docs/course_slides/Week1-intro2hpc.pptx` | `docs/course/slides/week1_intro_to_hpc.pptx` |
| `ai_docs/docs/course_slides/week2-gpu-arch-cuda.pptx` | `docs/course/slides/week2_gpu_architecture_cuda.pptx` |
| `ai_docs/docs/course_slides/week3-gpu-performance.pptx` | `docs/course/slides/week3_gpu_performance.pptx` |
| `ai_docs/docs/course_slides/week4-openmp.pptx` | `docs/course/slides/week4_openmp.pptx` |
| `ai_docs/docs/course_slides/Week4 - Introduction to OpenMP.pptx` | `docs/course/slides/week4_openmp_restyled.pptx` |
| `ai_docs/docs/course_slides/week5-compression.pptx` | `docs/course/slides/week5_compression.pptx` |
| `ai_docs/docs/tiran_project/cuda_vector_similarity_benchmark_spec_final.md` | `docs/spec/spec_v1.md` |
| `ai_docs/docs/tiran_project/cuda_vector_similarity_benchmark_spec_v2.md` | `docs/spec/spec_v2.md` |
| `ai_docs/docs/tiran_project/cuda_vector_similarity_benchmark_spec_v3.md` | `docs/spec/spec_v3_delta.md` |
| `ai_docs/docs/spec_changelog.md` | `docs/spec/spec_changelog.md` |
| `ai_docs/prep/midterm_predictions.md` | `docs/spec/midterm_predictions.md` |
| `ai_docs/prep/` (planned pipeline outputs, none exist) | `docs/spec/` |
| `ai_docs/docs/tiran_project/Project Proposal Presentation - Tiran Dagan v2.html` | `docs/proposal/proposal_deck_v2.html` |
| `ai_docs/docs/tiran_project/proposal_deck_v2_extract/` | `docs/proposal/proposal_deck_v2_extract/` |
| `ai_docs/docs/literature/` | `docs/literature/` |
| `ai_docs/docs/jarvis/` | `docs/jarvis/` |
| `ai_docs/research/` | `docs/research/` |
| `ai_docs/tasks/` | `docs/tasks/` |
| `ai_docs/experiments/` | `docs/experiments/` |
| `report/midterm/` | `docs/paper/midterm/` |
| `report/midterm/Draft IEEE article.pdf` | `docs/paper/midterm/draft_2026-10-05.pdf` |
