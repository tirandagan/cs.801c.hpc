# Task 006 – Create the midterm paper draft, figures and results pipeline

**Complexity:** 🟡 STANDARD, documents plus a Python phase (sections 1, 2, 4, 6, 9, 11 of `task_template.md`; kernel and memory sections do not apply)
**Created:** 2026-10-04
**Status:** In progress. Approved 2026-10-04. Phase 1 complete. **Phase 3: a full draft of every section exists and builds** (first draft 2026-10-04, revised 2026-10-05 into a plain first-person voice with no notes to the author). **Phase 2: the four concept figures are in the paper** as drafts exported from the canvas; the drawings are not yet reviewed. Offline results (H3 to H5) enter through generated keys; 48 GPU and platform keys print PENDING until jobs C0 to C2 have run, and Figs. 5 and 7 are still placeholder frames. Open: page count (9 with the GPU placeholders, target 6 to 7), the e-mail line of the author block (left out until an address is given), and the reference list form (author lists shortened to "et al.", current, or full lists with three references cut)
**Spec baseline:** `docs/spec/spec_v1.md` (commit `c38324a`); the paper describes spec v2 from Task 003
**Roadmap phase:** roadmap not yet generated; covers what would be phases 5 and 6
**Decision record:** `docs/research/2026-10-04_midterm_debate/50_approved_plan.md`, `40_verdict.md` (M2, M9), `01_position_ieee.md` (skeleton)
**Depends on:** Task 003 (hypotheses), Task 004 (offline results), Task 005 (benchmark CSVs), `docs/literature/related_work.md` (verified references)
**Role:** hub for the midterm work. Section 0 is the task map, the complete plan, the deviations from the original proposal and the literature gaps. Everything else is linked, not repeated.

---

## 0. Task map and complete plan (read this first)

### 0.1 Which task files to implement

| Task | State on 2026-10-04 | What to do | Order |
|---|---|---|---|
| [001](001_batched_query_impact_analysis.md) Batched-query impact analysis | Never implemented; **now incorrect** (A100 figures, Q sweep, tiled arm, three-arm premise) | **Do not implement.** Marked superseded. Still worth reading: §5 (analysis of deck v2) and §6 (course vocabulary, Week 2 only) | – |
| [002](002_create_jarvis_hello_gpu_smoke_test.md) JARVIS smoke test | Implemented and committed; still correct | Nothing. Task 005 lifts three pieces of its code | – |
| [003](003_create_spec_v2_midterm_scope.md) Spec v2, contracts, predictions | **Done** (`636869a`) | Nothing | 1 |
| [004](004_build_offline_fidelity_study.md) Offline fidelity and compression study | **Phases 1 to 5 done.** H3, H4 and H5 hold; verdicts in `results/offline/VERDICT.md`, findings in its [section 12](004_build_offline_fidelity_study.md#12-progress-and-findings-2026-10-04) | Your review of the verdict (the code review was done on 2026-10-05) | 2 |
| [005](005_build_midterm_benchmark.md) Midterm benchmark build | **In progress.** State on 2026-10-05: the source builds on JARVIS with zero warnings and validates on an H100 (job 1193398). No measurement job has run | Continue from its [section 19](005_build_midterm_benchmark.md#19-handover-state-on-2026-10-04-and-how-to-continue): what is still open, then the three jobs you submit | 2 |
| **006** (this file) Paper draft, figures, results pipeline | **In progress.** State on 2026-10-05: a full draft of every section builds, with the offline results in and the GPU keys pending; the status line above has the detail | Phases 4 and 5 once 005's jobs have run | 2, then 3 |
| [007](007_create_proposal_deck_v3.md) Proposal deck v3 | Approved, **not started** | Implement when you want the revised proposal presented; needs 003 only, no results | any time after 1 |
| [008](008_add_index_recall_comparator.md) Index recall comparator (H8) | **In progress.** Approved 2026-10-05. Spec v3 (change C13) and H8 are committed (`0fff431`). Phases 1 and 2 done: library, typed wrapper, study module, and a pilot on the 10^5 corpus with every instrument check passing | Say proceed for the 10^6 run on the laptop. It is context for H4, not a contribution, and first on the cut order | after 004; never ahead of job C0 |
| [009](009_add_hnsw_query_timing_jarvis.md) HNSW query timing on a JARVIS node | Created 2026-10-27, **awaiting A/B/C**. Needs spec change C14 and job C3 | Choose A, B, C or D | after 008 Phase 3 |
| [010](010_build_iwbdr6_ieee_paper.md) IWBDR-6 IEEE paper | **In progress** (created 2026-10-27; first draft 2026-10-28 in `docs/paper/ieee/`). A new paper on IEEE's conference template for IWBDR-6 at IEEE BigData 2026, due 30 Oct AoE: 10 pages including references. Reuses this paper's valid findings and leads with what HNSW misses at 10^6 (H8 (b)), then the exact GPU query with selection on the device against CPU approaches | The author's revision and submission (Task 010 Phase 5) | after C0 to C2 and 008 Phase 3 (done); jobs C3 and C4 (queued) fill the remaining keys |
| [011](011_build_gpu_selection_pipeline.md) GPU selection pipeline and use-case map (final) | Created 2026-10-27, **awaiting A/B/C**. Freezes C1 as experiment 001's baseline; needs spec changes C15 to C18 and jobs C4, C5 (and C6 in a follow-on task) | Decide D1, D5, D6 and the arm names; its window rule (WP-A) can start on the laptop at once | after C1; WP-D after 009 |
| [012](012_create_iwbdr_reviewer_objection_register.md) IWBDR-6 reviewer objection register | Created 2026-10-29, revised 2026-10-30, **awaiting A/B/C**. Documents only: a pre-submission shortlist on fit and page 1, then a register ordered by review criterion | Approve; pick shortlist items by 14:00 EDT 30 Oct, made under 010 | with 010, before submission |
| [013](013_build_iwbdr6_camera_ready_paper.md) IWBDR-6 camera-ready paper | Created and approved 2026-11-19, **in progress** (file renamed, Phases 1 to 6 done: the numbers, every section of the text with the new title and abstract, the figures, the compliance checks, the source archive and a dated snapshot; ten pages; each later phase waits for "proceed"). Revises the submitted paper from the reviews of 2026-11-18: new lead pipeline (codes only on the GPU), plain-language overview, results in four subsections, a few new result keys, a self-contained source archive. No job runs | Approve; approve the overview draft; confirm the title change with the chairs before signing the copyright form | camera-ready due 23 Nov 2026; receipts by 26 Nov |

```
003 ──┬──► 004 ───────────────┐
      ├──► 005 ──► C0, C1, C2 ─┼──► 006 phases 4–5 ──► you revise ──► submit ~10-17
      ├──► 006 phases 1–3 ─────┘
      └──► 007 (deck v3)

004 ──► 008 (H8, laptop only) ──► one paragraph in 006; the first thing cut if pages run short
```

### 0.2 The plan on one page

The authoritative statement is the [approved plan](../research/2026-10-04_midterm_debate/50_approved_plan.md). Pointers:

| Topic | Where it is defined |
|---|---|
| Thesis, hypotheses H1 to H7 and their refutation rules | approved plan, "What the team concluded"; [Task 003](003_create_spec_v2_midterm_scope.md) §2 and its predictions file |
| Arms, names, sweep, scopes, CSV schema, quantizer | [Task 003](003_create_spec_v2_midterm_scope.md) §4 "Contracts" |
| Data reduction design and why it is the SZ quantizer | [verdict M4](../research/2026-10-04_midterm_debate/40_verdict.md); [course position, section C](../research/2026-10-04_midterm_debate/04_position_course.md) |
| Kernels, memory, jobs, validation | [Task 005](005_build_midterm_benchmark.md) §7 to §10 |
| Offline study on real embeddings | [Task 004](004_build_offline_fidelity_study.md) |
| Hypothesis H8 (an index on the same queries), and why exactness is not a contribution | [Task 008](008_add_index_recall_comparator.md); spec v3 §25; [dossier section 8](../literature/related_work.md) |
| Measurement and statistics protocol | [verdict M7](../research/2026-10-04_midterm_debate/40_verdict.md) |
| Course techniques, week by week | [verdict M8](../research/2026-10-04_midterm_debate/40_verdict.md); [course position, section B](../research/2026-10-04_midterm_debate/04_position_course.md) |
| Dates, your hours, cut order, risks | approved plan, "Timeline and your hours" |
| Syllabus rules (deadline, grace days, AI policy) | `course_knowledge_base.md` after Task 003; until then the approved plan's Context |

### 0.3 Deviations from the original proposal

"Original proposal" means deck v2 as presented on 2026-09-15 ([extracted text and figures](../proposal/proposal_deck_v2_extract/slides.md)) and [spec v1](../spec/spec_v1.md). Spec-level detail for each row is the change inventory C1 to C12 in [Task 003](003_create_spec_v2_midterm_scope.md).

| # | Original proposal | Where | Now | Why |
|---|---|---|---|---|
| 1 | Hypothesis: moving to a GPU will not by itself make it faster; the gain comes from restructuring. Question: how much is hardware, how much is parallelization | slide 8; spec §16, §21 | Thesis: time is bytes moved per link plus a launch constant. Seven hypotheses, each with a numeric refutation rule | The v1 claim cannot be refuted, and one GPU thread does not isolate "hardware" ([verdict M1](../research/2026-10-04_midterm_debate/40_verdict.md); [feasibility B(2)](../research/2026-10-04_midterm_debate/05_position_feasibility.md)) |
| 2 | Three arms: CPU serial, GPU serial, GPU parallel | slide 8; spec §14 | FP64 oracle; SIMD + OpenMP CPU; warp-per-candidate GPU scan in FP32 and int8; two-stage rescoring; four-GPU shard scan; the v1 kernel as an ablation rung | A scalar CPU and a one-thread GPU are strawman comparators ([verdict M5](../research/2026-10-04_midterm_debate/40_verdict.md); [IEEE position B](../research/2026-10-04_midterm_debate/01_position_ieee.md)) |
| 3 | The CUDA design: 6 blocks × 256 threads, one dimension per thread, shared-memory tree, second kernel to combine | slide 6; spec §5–§12 | Kept, unchanged, as `gpu_tree`: one ablation row and the talk's code walk. The measured kernel is one warp per candidate with register accumulation and a shuffle reduction | The tree design is predicted to reach a fraction of the bandwidth bound, which would confound the bytes prediction ([feasibility B(4)](../research/2026-10-04_midterm_debate/05_position_feasibility.md); [course, Round 2, M3](../research/2026-10-04_midterm_debate/13_round2_course.md)) |
| 4 | Workload: the index returns "20–100" candidates and CUDA scores those | slide 5 and its notes | Two labelled regimes: N ≤ 10^4 "re-rank depth", N ≥ 10^5 "exact search over a shard". Bandwidth claims apply to the second only | At tens to thousands of candidates the work is smaller than the launch constant ([feasibility B(1)](../research/2026-10-04_midterm_debate/05_position_feasibility.md)); published re-rank depths run from tens to 20,000, with 8,000 the largest deployed ([retrieval literature, bucket 2](../research/2026-10-04_midterm_debate/03_position_literature_retrieval.md)) |
| 5 | No data reduction | whole deck; spec | Central: the Week 5 SZ quantizer at 8 bits, scored in the compressed domain, then exact FP32 rescoring of a window | It is a mandatory midterm clause and the instructor's research area ([verdict M4](../research/2026-10-04_midterm_debate/40_verdict.md)) |
| 6 | Scale: "the grid grows with the index"; N up to 100,000; one GPU; multi-GPU out of scope | slide 7; spec §15, §20 | N up to 3×10^6 on one GPU; a four-GPU shard scan as a core result; a capacity table by format | The instructor's feedback named scale and multiple GPUs ([debate README](../research/2026-10-04_midterm_debate/README.md)); author's decision after the verdict |
| 7 | Expected result: GPU serial slower, GPU parallel much faster, a crossover in N | slide 8; spec §15.3 | Predicted: at Q = 1 a GPU fed over PCIe never beats a fair CPU (H2); it wins when data is resident; the 8-bit scan gains about the byte ratio | A CPU reading the same format is memory-bound too, so the format cancels ([verdict M1, decisive evidence](../research/2026-10-04_midterm_debate/40_verdict.md)) |
| 8 | Your new idea: widen the exactly-scored window for better matches | 2026-10-04 | Adopted with window width as the independent variable: certified width against empirical width per bytes per vector | As a quality claim it converges on brute-force top-K and needs judged queries ([IEEE, Round 3, §3](../research/2026-10-04_midterm_debate/21_round3_ieee.md)) |
| 9 | Embeddings from `text-embedding-3-small`; synthetic vectors | slide 2; spec §2 | Real DBpedia embeddings (`text-embedding-3-large` shortened to 1,536) for every fidelity result, offline; synthetic for timing only | Score gaps and per-dimension statistics of real embeddings decide the window and the compression ratio ([verdict M6](../research/2026-10-04_midterm_debate/40_verdict.md)) |
| 10 | Timing: median of repeated runs | spec §17 | At least 30 repetitions, intervals, constants calibrated in the binary, predictions committed before the sweep | "Accuracy and reproducibility" is a syllabus outcome ([verdict M7](../research/2026-10-04_midterm_debate/40_verdict.md)) |
| 11 | Correctness against the CPU serial result within a tolerance | spec §18 | FP64 oracle with a derived tolerance; lossy arms checked against the error bound, with recall 1.000 required for any "certified" result | Sequential FP32 summation is the least accurate arm ([GPU literature, M7](../research/2026-10-04_midterm_debate/02_position_literature_gpu.md)) |
| 12 | Implied contribution: CUDA accelerates similarity scoring | whole deck | No new algorithm. Three measurements, worded "to our knowledge" | The speedup, the formulation and the filter-and-refine idea are all published ([verdict M2](../research/2026-10-04_midterm_debate/40_verdict.md)) |
| 13 | The 2026-09-29 expansion: Q sweep, tiled arm, cuBLAS arm, pgvector, BEIR/nDCG, N = 10^7 | [Task 001](001_batched_query_impact_analysis.md) | Deferred to the final or cut | 25 to 35 hours against a 20-hour budget; its ridge figure was computed for an A100 ([verdict M3](../research/2026-10-04_midterm_debate/40_verdict.md)) |
| 14 | Report as Markdown | `CLAUDE.md` | LaTeX IEEEtran with the AI use disclosed | Course format; author's decision |
| 15 | The index is out of scope: the project starts with the candidates in hand | spec v1 and v2, §20 | One library-built index (FAISS, at pgvector's default parameter values) is measured offline as a recall comparator, registered as H8. It is not implemented, tuned or timed, and pgvector itself is still not run | The author asked on 2026-10-05 whether exactness is a contribution. It is not ([dossier section 8](../literature/related_work.md)). The measurement gives the sentence that an index misses neighbours a number on the same queries ([Task 008](008_add_index_recall_comparator.md); change C13) |

**What stays:** 1,536-dimension FP32 embeddings and cosine similarity; exact scoring after an approximate first pass as the motivating stage; JARVIS H100; byte-identical inputs across arms; one flags variable; per-phase event timing; `CUDA_CHECK` on every call; the CSV as the single source of numbers; the two-kernel tree design as the course's shared-memory example.

Deck v2 also contradicted spec v1 on its own terms (slide 8's notes describe one block per candidate with about six dimensions per thread); see [Task 001 §5.1](001_batched_query_impact_analysis.md).

### 0.4 Gaps found in the literature

The cleaned list with verification status is the [related-work dossier](../literature/related_work.md); cite from there. The scouts' own gap analyses are at the end of [the GPU paper](../research/2026-10-04_midterm_debate/02_position_literature_gpu.md) and [the retrieval paper](../research/2026-10-04_midterm_debate/03_position_literature_retrieval.md); what survived the debate is [verdict M2](../research/2026-10-04_midterm_debate/40_verdict.md).

**Not found in the published literature (to our knowledge; bounded searches, the latest the prior-art search of 2026-10-06, [record](../research/2026-10-06_novelty_search/README.md)):**

| Gap | Closest published work | This project's measurement |
|---|---|---|
| How bytes per vector move the cost and the offload boundary of exact scoring, reported together with ranking fidelity | Libraries offer FP16 exact search; GPU ANN systems compress to avoid PCIe; neither measures the shift | H1, H2 on FP32 and int8 |
| How wide the rescoring window must be under a deterministic error bound on text embeddings of 768 dimensions or more, and the score-gap distribution that sets it | VA-file and FEXIPRO give the method; VA+-file (CIKM 2000) measured certified against visited candidates against bits on 60-d and 64-d image features; EAHR (arXiv 2608.07152) applies a deterministic int8 bound to 384-d text embeddings on a CPU, with no code-width sweep; one production paper reports recall and latency against over-fetch depth, with no bound | H4: certified against empirical width at three corpus sizes |
| Why SZ-family compressors gain little on retrieval embeddings | SZ3 near 1 at zero error (Xiao); cuSZp on 768-d text embeddings at a lossy bound (LAM, arXiv 2609.32256); the 1.30× entropy gain (Mackenzie and Moffat, SIGIR-AP 2023); the mechanism stated in words for recommender tables (Feng et al., SC24). SZ3 and SZx at a lossy bound on text embeddings: not found | H5: autocorrelation, entropy, predictor comparison |
| The offload threshold for an embedding-shaped problem (N × 1,536, N up to millions) on an x86 host with a discrete NVIDIA GPU | The offload-threshold study stops at dimension 4,096 and has no discrete NVIDIA GPU | Consistent with it and extending it; not a replication |
| A CPU baseline, transfer timing and a break-even for the production coarse-then-exact GPU pipeline | The production paper reports recall and throughput | H2, H6 |

**Already published, so credited and never claimed:** GPU brute-force similarity beating a CPU; exact scoring as a matrix product; transfer dominating small problems and the demand to state where data resides; the offload-threshold concept; fair-baseline methodology; tree and shuffle reductions; bound-based filter-and-refine; bound-driven re-ranking; coarse-then-exact scoring on GPUs; 8-bit and 1-bit quantization preserving recall with rescoring; recall against bits on this exact dataset for a CPU index; that an approximate index misses true neighbours, which is its definition; an exact answer from a full-precision scan or from a quantized scan with a bound. Added by the 2026-10-06 search: the certified window as the VA-file filter rule with one shared bound; an int8 deterministic bound with exact rescoring on text embeddings (EAHR, CPU); entropy coding of 8-bit uniform codes at 6.17 bits (Mackenzie and Moffat); arithmetic on SZ codes and fixed-rate codes fused into GPU dot products (SZOps, PackKV); exact search on an H100 over PCIe roughly tying a CPU for batched queries (Mageirakos et al., arXiv 2605.15957).

**Caveats to carry into any slide or sentence.** The reference check of 2026-10-04 verified 60 of 62 records at source and found that several statements in the plan and the debate files said more than their sources do; the wording in this file, spec v2 and Tasks 004 and 007 has been corrected, the debate record has not (its README lists the corrections). A prior-art search ran on 2026-10-06 and found no paper that does what this one does, but it made the old scope false: EAHR applies a deterministic quantization-error bound to text embeddings. Scope every "to our knowledge" to *the certified window against code width on 1,536-d text embeddings at 10^6 rows, beside the empirical window, on a GPU*, or to *SZ3 and SZx at a lossy bound on text embeddings*. The wording fixes are in [the record's §4](../research/2026-10-06_novelty_search/README.md); nine IEEE papers are still unread in full (its §7). The dossier's [findings section](../literature/related_work.md) is the current status, and each entry there carries a read depth that limits what it may be cited for.

### 0.5 Research file index

| If you need | Read |
|---|---|
| What was decided | [50_approved_plan.md](../research/2026-10-04_midterm_debate/50_approved_plan.md) |
| Why, motion by motion, with dissent and evidence | [40_verdict.md](../research/2026-10-04_midterm_debate/40_verdict.md) |
| How the record is organized and how to read its numbers | [README.md](../research/2026-10-04_midterm_debate/README.md) |
| What makes the paper publishable; skeleton; venues | [01_position_ieee.md](../research/2026-10-04_midterm_debate/01_position_ieee.md) |
| Prior work on GPU exact search, CPU-versus-GPU method, offload | [02_position_literature_gpu.md](../research/2026-10-04_midterm_debate/02_position_literature_gpu.md) |
| Prior work on retrieval, re-ranking, compression, datasets | [03_position_literature_retrieval.md](../research/2026-10-04_midterm_debate/03_position_literature_retrieval.md) |
| Submission checklist; every taught technique and its use | [04_position_course.md](../research/2026-10-04_midterm_debate/04_position_course.md) |
| Why spec v1 would not hold; back-of-envelope numbers; risks | [05_position_feasibility.md](../research/2026-10-04_midterm_debate/05_position_feasibility.md) |
| The attack on the certified-window idea and what survived | [21](../research/2026-10-04_midterm_debate/21_round3_ieee.md), [22](../research/2026-10-04_midterm_debate/22_round3_lit.md), [23](../research/2026-10-04_midterm_debate/23_round3_course.md), [24](../research/2026-10-04_midterm_debate/24_round3_feas.md) |
| The pilot on real embeddings | [32_round4_lit.md](../research/2026-10-04_midterm_debate/32_round4_lit.md) |
| What is novel, the closest published work, and why an IEEE venue might accept the paper (2026-10-06) | [novelty_report.md](../research/2026-10-06_novelty_search/novelty_report.md) (PDF beside it) |
| The prior-art search behind it: per-claim verdicts, wording fixes, venues, IEEE papers still to read | [README.md](../research/2026-10-06_novelty_search/README.md), six agent reports beside it |
| Verified references and BibTeX | [related_work.md](../literature/related_work.md), `verified_refs.bib` beside it |
| The original proposal, readable | [proposal_deck_v2_extract/slides.md](../proposal/proposal_deck_v2_extract/slides.md) |
| Cluster facts | [09_verified_environment.md](../jarvis/09_verified_environment.md) |

---

## 1. Task Overview

### Task Title

**Title:** Create the IEEE-format midterm paper draft with conceptual illustrations, representative listings and a CSV-driven results pipeline

### Goal Statement

**Goal:** After this task `docs/paper/midterm/main.pdf` builds from source as a complete IEEE
conference-style paper of six to seven pages. Its text is a full AI-written draft for you to revise
into your own voice, with the AI use disclosed. Its conceptual figures follow the visual language
of your Week 4 and Week 5 decks, redrawn for a 3.5-inch column. Every measured number enters
through a macro generated from a CSV, so the draft can be written now and filled as results land.

---

## 2. Strategic Analysis

Form and positioning were settled in the approved plan and in the debate (M2, M9). What follows is
the record of those choices so the draft cannot drift from them.

- **No new algorithm is claimed.** Contributions are worded "we measure" and "to our knowledge":
  (1) a per-link bytes model calibrated in the binary, on embedding-shaped scoring including a
  reduced format; (2) certified versus empirical rescoring-window width on real 1,536-d embeddings
  as a function of the error bound; (3) whether SZ-family compressors gain little on embeddings at a
  lossy bound, and why. In print this is known only at zero error, so it is a prediction (H5), not
  an established fact.
- **Credited, never claimed:** bound-based filter-and-refine (VA-file, FEXIPRO), bound-driven
  re-ranking (RaBitQ), coarse-then-exact scoring on GPUs in production (Das et al.), the offload
  threshold and data-location argument (Wilkinson et al.; Gregg and Hazelwood).
- **Consistent with prior work and extending it, not a replication:** FP32 timing and the absence
  of a streamed crossover at Q = 1. The offload-threshold paper has no discrete NVIDIA GPU and no
  shape near N × 1,536, and itself warns that finding no threshold does not mean the CPU wins at
  every size.
- **Workload wording:** N ≤ 10^4 is "re-rank depth", N ≥ 10^5 is "exact search over a shard";
  unqualified "re-ranking" does not appear in the title; no relevance claim is made.
- **Venue:** a course paper now, written so the final's multi-node results extend it.

---

## 4. Context & Problem Definition

### Problem Statement

The report is due about 2026-10-17 and most results will not exist until 2026-10-12. A draft
written after the results would leave no time for you to revise it. The paper therefore has to be
complete in structure, argument, figures and related work before the sweep, with results slots that
cannot be filled by hand.

### Success Criteria

- [ ] `latexmk -pdf` builds `docs/paper/midterm/main.pdf` with no undefined reference or citation
- [ ] At least 5 pages, target 6 to 7; references fit in one column; sections in the course's order
- [ ] Four conceptual figures and three data figures, each legible when the page is viewed at 100%, with text at least 7 pt at final size, and readable in grayscale
- [ ] Three listings of at most 12 lines each, consistent with the code Task 005 actually ships
- [ ] No hand-typed result: every number in Section IV comes from `\result{key}`; an undefined key renders a visible PENDING marker
- [ ] Every entry in `refs.bib` is marked VERIFIED in the related-work dossier
- [ ] The Acknowledgment carries the AI-use statement and the AI system is a numbered reference
- [ ] Fonts are embedded (`pdffonts` shows no unembedded font)

---

## 6. Requirements

### Paper outline and column budget (12 to 14 columns)

| Section | Columns | Content |
|---|---|---|
| Title, Abstract (150 to 250 words), Index Terms, I. Introduction | 1.4 | problem, gap, model, numbered contributions each pointing at a section |
| II. Background | 1.2 | exact scoring after approximate search; links and bytes; SZ quantization (Fig. 2) |
| III. Design and Methods | 4.2 | A model and hypotheses (Table IV's left half); B data reduction and the certified window (Fig. 3); C kernels (Fig. 4, Listings 1 and 2); D shard scan (Listing 3); E measurement protocol (Tables I, II) |
| Fig. 1, spanning both columns | 0.9 | pipeline and where bytes move |
| IV. Experiment Results | 3.4 | calibration (Table III); H1 (Fig. 5); H3 to H5 (Fig. 6, Table V); H6; H7 (Fig. 7); verdicts (Table IV); threats to validity |
| V. Related Work | 0.9 | placed late, as the course lists it |
| VI. Conclusion and the path to the final | 0.4 | capacity argument; shards across MPI ranks |
| Acknowledgment, References | 1.2 | references at most one column |

### Figures

| # | Width | Content | Source |
|---|---|---|---|
| 1 | 7.16 in | Host FP32 originals ↔ PCIe ↔ device int8 codes → scan → scores → window → exact rescoring → top-K; the three scopes bracketed | adapted from pitch v2, slide 5 |
| 2 | 3.5 in | One vector through the quantizer: centre, ε, bins of width 2ε, code, one exception; a strip of 4-byte cells becoming 1-byte cells | Week 5 deck style |
| 3 | 3.5 in | Score axis with coarse scores, the K-th best, the band of width 2δ, the W candidates inside it | new |
| 4 | 3.5 in | One warp per candidate with shuffle reduction, beside the 6×256 tree with its second kernel | adapted from pitch v2, slide 6 |
| 5 | 3.5 in | Time against N per format and scope, dashed model lines, medians with intervals | `results/*.csv` |
| 6 | 3.5 in | W_cert and W_99 against bits at three corpus sizes; the one verified production over-fetch factor (r = 8) marked, others only once verified | `results/offline/*.csv` |
| 7 | 3.5 in | Scan time against number of GPUs with the model line | `results/*.csv` |

### Visual style (one source for figures and plots)

| Token | Value | Use |
|---|---|---|
| Ink | `#1F1F1F` | text, strokes |
| Accent | `#A32638` (Stevens red) | the one thing each figure is about |
| Full precision | `#7FBCF5`, outline `#2F80D6` | FP32 data |
| Reduced | `#F79646` | int8 codes, anything compressed |
| Neutral | `#575757`, `#CFCFCF`, `#F3F3F3` | secondary text, rules, fills |
| Label face | Saira SemiBold | figure labels |
| Text face | IBM Plex Sans; IBM Plex Mono for values and code | everything else |

Rules: flat fills, 0.5 to 0.75 pt strokes, no shadow, gradient or glow; arrays drawn as strips of
cells; boxes with plain arrows; every colour distinction also carried by a label, position or
pattern; drawn at final physical size so nothing is scaled in LaTeX. Pitch v1's dark raster
infographics are not used in the paper.

### Listings

1. Warp-shuffle reduction (the core of `gpu_warp`).
2. Compressed-domain scoring of packed 8-bit codes.
3. One OpenMP thread per GPU for the shard scan.

Each is excerpted from the shipped source by line range, trimmed to at most 12 lines, in IBM Plex
Mono at a size that fits the column without wrapping.

### AI-use statement (Acknowledgment; every sentence must be true at submission)

> Generative AI was used in this work. Claude Fable 5.1 (Anthropic), via Claude Code [n], produced
> the first draft of Sections I to VI from my outline and results, and generated the benchmark
> source code and analysis scripts to my specification. The experimental design and literature
> search were developed with the same system, which also ran the offline study on my laptop under
> my direction. I approved the design, submitted the GPU jobs, checked every reported number
> against the raw data, revised the text, and am responsible for the content.

Reworded 2026-10-05 from the wording approved on 2026-10-04, for two reasons: the paper is written
in the first person and carries no note addressed to its author, and the earlier sentence "ran all
experiments" did not match how the offline study was run. The disclosure itself stays: the syllabus
requires it.

**Voice of the paper (2026-10-05).** The paper reads as its author's own work: no placeholder or
comment addressed to "the author", first-person plural in the body, American spelling, no
semicolon chains or slogan-like contrasts, and no dashes. The IEEE class prints an em-dash after
"Abstract" and "Index Terms"; at the author's request a patch at the end of `macros.tex` replaces
it with a colon, which departs from the template. Only page ranges in the references keep a dash.

A second review on 2026-10-05 removed structural habits that survived the first pass: run-in bold
labels on most paragraphs (kept only in the methods section), one templated verdict sentence per
hypothesis, assurances and disclaimers repeated across sections, and spec vocabulary the field
does not use. In the paper an implementation is an "implementation" or "baseline", never an "arm".
Left for the author to decide: the title's shape, the prediction and verdict framing, and the
abstract's length.

---

## 9. Results Pipeline

```
results/*.csv, results/offline/*.csv
      │  analysis/make_results_tex.py   (medians, intervals, ratios, verdicts)
      ▼
docs/paper/midterm/generated/results.tex    \defresult{h1.ratio.int8}{...}
      │  analysis/plot_paper.py          (Figs. 5 to 7, one mplstyle, PDF)
      ▼
docs/paper/midterm/figures/results-*.pdf
```

`\result{key}` expands to the value, or to a bold red `[PENDING: key]` when the key is undefined.
Model lines are drawn only from constants found in a C0 calibration file. Empty axes carry the
word PENDING; no synthetic curve is ever drawn.

### Code preview (requested at the A/B/C step, 2026-10-04)

**The results macro** (`docs/paper/midterm/macros.tex`); a number cannot be typed into Section IV:
```latex
\newcommand{\defresult}[2]{\expandafter\gdef\csname res:#1\endcsname{#2}}
\newcommand{\result}[1]{\ifcsname res:#1\endcsname\csname res:#1\endcsname
  \else\textcolor{red}{\textbf{[PENDING: #1]}}\fi}
% generated/results.tex, written by analysis/make_results_tex.py:
%   \defresult{h1.ratio.int8.n1e6}{<median ratio>}
%   \defresult{h1.ratio.int8.n1e6.ci}{<95% interval>}
% (key names shown for layout; no value exists until C1 has run)
```
In the text: `the 8-bit scan is \result{h1.ratio.int8.n1e6}$\times$ faster (95\% interval \result{h1.ratio.int8.n1e6.ci})`.

**The shared style block** every conceptual SVG carries (`docs/paper/midterm/figures/src/*.svg`),
drawn at final size so 1 SVG point is 1 printed point:
```xml
<svg xmlns="http://www.w3.org/2000/svg" width="252pt" height="130pt" viewBox="0 0 252 130">
  <style>
    .label { font: 600 7.5pt 'Saira'; fill: #1F1F1F; }
    .text  { font: 400 7pt 'IBM Plex Sans'; fill: #1F1F1F; }
    .mono  { font: 500 7pt 'IBM Plex Mono'; fill: #1F1F1F; }
    .note  { font: 400 7pt 'IBM Plex Sans'; fill: #575757; }
    .fp32  { fill: #7FBCF5; stroke: #2F80D6; stroke-width: .5; }
    .code  { fill: #F79646; stroke: #1F1F1F; stroke-width: .5; }
    .accent{ fill: #A32638; }  .accent-line { stroke: #A32638; stroke-width: .9; fill: none; }
    .rule  { stroke: #1F1F1F; stroke-width: .6; fill: none; }
  </style>
  <!-- 252pt = 3.5in column; the spanning figure uses width="516pt" (7.16in) -->
</svg>
```

**The matching plot style** (`analysis/benchmark.mplstyle`), so data figures and diagrams read as one set:
```
figure.figsize: 3.5, 2.3
font.family: IBM Plex Sans
font.size: 7.5
axes.prop_cycle: cycler('color', ['2F80D6', 'F79646', 'A32638', '575757'])
axes.spines.top: False
axes.spines.right: False
axes.linewidth: 0.6
lines.linewidth: 1.1
savefig.format: pdf
pdf.fonttype: 42
```
Series are also told apart by marker and line style, so the figures survive grayscale printing.

**A listing as it will appear in the paper** (excerpted by line range from the shipped file):
```latex
\begin{lstlisting}[caption={Warp-shuffle reduction: lane 0 ends up holding the warp's sum.},
                   label={lst:shuffle}, basicstyle=\ttfamily\scriptsize]
for (int off = WARP / 2; off > 0; off >>= 1)
    dot += __shfl_down_sync(0xffffffffu, dot, off);
if (lane == 0) scores[cand] = dot / (qnorm * sqrtf(nn));
\end{lstlisting}
```

---

## 11. Implementation Plan

### Phase 1: Skeleton that builds
**Goal:** a PDF with the right structure and visible PENDING markers

- [x] ✓ 2026-10-04 (builds clean from scratch: 5 pages of scaffold, 13 fonts embedded, no warnings; `docs/paper/midterm/`) **Task 1.1:** Create `docs/paper/midterm/main.tex`, `sections/*.tex`, `macros.tex`, `latexmkrc`, `Makefile` (`make figures`, `make pdf`)
- [x] ✓ 2026-10-04 (18 entries; fits one column only with author lists shortened to "et al." above three authors, via `bstctl.bib`) **Task 1.2:** Create `docs/paper/midterm/refs.bib` from `docs/literature/verified_refs.bib`
- [x] ✓ 2026-10-04 (`macros.tex`; undefined keys print red PENDING and are logged) **Task 1.3:** Add the `\result` mechanism and an empty `generated/results.tex`

### Phase 2: Figure system and conceptual figures
**Goal:** Figures 1 to 4 exist as vector PDFs in the house style

- [ ] **Task 2.1:** Write `docs/paper/midterm/figures/STYLE.md` and the shared SVG style block; confirm Saira and IBM Plex are installed for `rsvg-convert` (ask before installing anything)
- [x] **Task 2.2:** Extract pitch v2's inline SVGs as reference material ✓ 2026-10-04
  - Files: `docs/proposal/proposal_deck_v2_extract/` (`slides.md`, `slide-N-fig-M.svg`, `styles.css`, `template_decoded.html`); shared with Task 007
- [ ] **Task 2.3:** Author the four concept figures and export them as PDF into `docs/paper/midterm/figures/`
  - ✓ 2026-10-05 the four drafts are in the paper: `docs/paper/midterm/figures/concept-{1-pipeline,2-quantizer,3-window,4-kernels}.pdf`. A snapshot of each artboard is kept in `docs/paper/midterm/figures/src/` (canvas version `1791163369-2411`), and `uv run --project analysis python -m analysis.export_concept_figures` prints them with headless Chrome and converts the text to outlines with Ghostscript, so the paper carries no Type 3 font. One fix was made in the snapshot only: the two formulas on Fig. 2's last line ran together. Still open: review of the drawings, after which the box stays unchecked until they are final
  - First drafts exist (2026-10-04) on the design canvas https://claude.ai/artifact/T4RqHUGPj7zTs4WDhbGPgW, built on the author's "Stevens" design system (https://claude.ai/artifact/EiiGCbtc9KFcquYLyFSHvz) and drawn at twice print size (672 px = one 3.5 in column, 1,376 px = both columns). The canvas is now the source for these four figures, replacing hand-written SVG files; each artboard is exported as PDF and included at `\columnwidth` or `\textwidth`. Not yet reviewed by the author
- [ ] **Task 2.4:** Legibility pass: render each figure and each page to PNG at 300 dpi, inspect at final size, fix, repeat

### Phase 3: Draft text
**Goal:** every section except the results reads as a finished draft

- [x] ✓ 2026-10-04 (first draft, for the author to revise) **Task 3.1:** Write Sections I, II, III, V, VI, the threats-to-validity subsection, all captions and the Acknowledgment
  - Files: `docs/paper/midterm/main.tex` (abstract, index terms), `sections/01_introduction.tex`, `02_background.tex`, `03_design_methods.tex`, `05_related_work.tex`, `06_conclusion.tex`; threats to validity in `04_results.tex`. The Acknowledgment keeps its approved wording and its TODO for the author
  - Reference list: 18 entries, measured alone at 0.8 of one column. Against the Phase 1 shortlist, `liang2023sz3`, `gao2025extrabitq` and `xiang2019ipr` came in (SZ3 was run; recall-against-bits is labelled a replication; GPU pruning by bounds exists) and `quinn2025accelerating`, `jiao2022qoi` and `huang2024gzccl` went out. Every citation stays within its entry's read depth in the dossier
- [x] ✓ 2026-10-04 (from source that has not been built yet) **Task 3.2:** Add the three listings from the shipped source (after Task 005, Phase 2)
  - Excerpted and trimmed from `src/gpu_warp.cu` (lines 50-66 and 84-100) and `src/gpu_shard.cu` (lines 255-279) at commit `d02a081`; each at most 12 lines of at most 60 characters. **Re-check all three against the source after the first real build**, since Task 005's code has never been compiled
- [x] ✓ 2026-10-04 **Task 3.3:** Write Section IV's prose around `\result` keys, one subsection per hypothesis, and Table IV with prediction and refutation rule filled and verdict pending
  - `sections/04_results.tex`. H3 to H5 are written around offline keys (`eps.*`, `data.*`, `h3.*`, `h4.*`, `h5.*`, `red.*`); H1, H2, H6, H7, calibration and platform use keys (`h1.*`, `h2.*`, `h6.*`, `h7.*`, `cal.*`, `platform.*`, `cap.*`, `tree.*`) that stay undefined until the jobs have run. Table V was redesigned around what the offline study measured (bytes, ratio, bound, recall, both windows)
  - `grep 'PENDING result key' docs/paper/midterm/main.log | sort -u` lists the keys still to generate

### Phase 4: Results pipeline (Python)
**Goal:** numbers and data figures flow from CSVs

- [ ] **Task 4.1:** Create `analysis/make_results_tex.py` and `analysis/plot_paper.py`; extend `analysis/benchmark.mplstyle` with the tokens above
  - ✓ 2026-10-05 offline half: `analysis/make_results_tex.py` (87 keys from `results/offline/`, `--check` lists keys the paper uses but nothing defines), `analysis/offline_tables.py` (typed readers that raise on a missing column or an ambiguous row), `analysis/plot_paper.py` (Fig. 6 only), `analysis/benchmark.mplstyle`. Not done: the GPU keys and Figs. 5 and 7, which need the C0 to C2 result files and Task 005's readers
  - IBM Plex Sans is not installed as a TrueType font on the author's Mac, so Fig. 6 is set in Arial through the style file's fallback list. The copy inside TeX Live is OpenType and embeds with a font-type mismatch warning, so it is not used. Installing the TrueType family fixes it with no code change
- [x] ✓ 2026-10-05 **Task 4.2:** Run on the offline results as soon as Task 004 delivers them (Fig. 6, Table V)
  - `docs/paper/midterm/generated/results.tex`, `docs/paper/midterm/figures/results-2-window-vs-bits.pdf`. The paper builds to 8 pages with H3 to H5, Table V and Fig. 6 filled; 44 GPU and platform keys print PENDING
- [x] ✓ 2026-10-05 (13 files, strict) **Task 4.3:** `uv run ruff check analysis/` and `uv run mypy analysis/`

### Phase 5: Fill and finish
**Goal:** a complete paper for you to revise

- [ ] **Task 5.1:** Run the pipeline on C0, C1 and C2; fill Tables III and IV, Figs. 5 and 7, the abstract's numbers
- [ ] **Task 5.2:** Build QA: page count, reference column, `pdffonts`, no PENDING left, every Section IV number traced to a key, page-by-page visual check
- [ ] **Task 5.3:** Hand over with a list of the sentences that state claims, so your revision time goes there first

### Phase 6: Your revision and the talk
- [ ] **Task 6.1:** 👤 You revise the text (about 5.5 hours budgeted); text freeze 2026-10-16; submit about 2026-10-17
- [ ] **Task 6.2:** Export Figures 1 to 4 at slide size for the talk; the 6×256 walk-through uses `gpu_tree`'s source
