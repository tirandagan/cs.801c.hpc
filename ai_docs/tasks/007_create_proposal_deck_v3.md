# Task 007 – Create proposal deck v3

**Complexity:** 🟡 STANDARD, a presentation deliverable (sections 1, 2, 4, 6, 11 of `task_template.md`; no code sections apply)
**Created:** 2026-10-04
**Status:** Approved 2026-10-04; not started (waits for Task 003)
**Spec baseline:** `ai_docs/docs/tiran_project/cuda_vector_similarity_benchmark_spec_final.md` (commit `c38324a`); the deck presents spec v2 from Task 003
**Roadmap phase:** roadmap not yet generated
**Depends on:** Task 003 (hypotheses, names and thresholds fixed). Needs no benchmark result
**Written for:** an agent with no memory of the planning session. This file plus the files it links are the whole brief

---

## 1. Task Overview

### Task Title

**Title:** Create proposal deck v3, re-presenting the project as revised by the literature review and the instructor's feedback

### Goal Statement

**Goal:** After this task a deck exists, saved as v3 beside v1 and v2, that a listener who saw the
2026-09-15 proposal can follow from "what I proposed" through "what the feedback and the literature
showed" to "what I will now build, measure and claim". It states the revised hypotheses and how
each can fail, credits the prior work the revision rests on, and shows the path to the final
project. It contains no measured result, because none exists yet.

---

## 2. Decisions

The medium was decided by the author on 2026-10-04: **PowerPoint in the Stevens deck style** (the default below). Occasion and length remain at the default unless the author says otherwise.

| Choice | Default | Alternative |
|---|---|---|
| Medium and look | PowerPoint (`.pptx`) in the Stevens deck style of the Week 4 and Week 5 decks: Saira headings, IBM Plex Sans body, Stevens red `#A32638`, light blue and orange data cells, native vector shapes. One visual language then serves this deck, the paper and the midterm talk | HTML deck like v2 (fullscreen and speaker-notes keys), either in v2's own look (Archivo and Caveat, accent `#EC3013`) or restyled to the Stevens language |
| Occasion and length | A 10 to 12 minute re-presentation, about 14 slides, usable to brief Prof. Yu and as the opening of the 2026-10-20 talk | A 5 minute version: slides marked ★ below only |

---

## 3. Read first, in this order

| # | File | Take from it |
|---|---|---|
| 1 | [Task 006, section 0](006_create_midterm_paper_draft.md) | The task map; **the table of deviations from the original proposal (§0.3)**; **the literature gaps (§0.4)**; the research file index |
| 2 | [proposal_deck_v2_extract/slides.md](../docs/tiran_project/proposal_deck_v2_extract/slides.md) | What v2 said, slide by slide, with speaker notes; the figures beside it as `slide-N-fig-M.svg` |
| 3 | [50_approved_plan.md](../research/2026-10-04_midterm_debate/50_approved_plan.md) | Thesis, the seven hypotheses with refutation rules, arms, sweep, timeline |
| 4 | [Task 003](003_create_spec_v2_midterm_scope.md) | Exact names, the quantizer definition, the change inventory |
| 5 | [related_work.md](../docs/literature/related_work.md) | Positioning; the closest-prior-work table; which references are verified. **Cite only entries marked VERIFIED** |
| 6 | [40_verdict.md](../research/2026-10-04_midterm_debate/40_verdict.md) | The reasoning behind each change (M1 to M10), for speaker notes |
| 7 | [05_position_feasibility.md](../research/2026-10-04_midterm_debate/05_position_feasibility.md), section B | Why the v1 sweep would have measured the launch constant; the size table |
| 8 | [04_position_course.md](../research/2026-10-04_midterm_debate/04_position_course.md), sections B and E | Which taught technique does what; the course's vocabulary |
| 9 | [Task 005](005_build_midterm_benchmark.md), §8 and §10 | The two kernel designs, for the "then and now" slide |
| 10 | [Task 006](006_create_midterm_paper_draft.md), §6 "Visual style" and "Figures" | The style tokens and the four conceptual figures the paper also uses |
| 11 | [Task 001, §5](001_batched_query_impact_analysis.md) | An earlier critique of deck v2; its recommendations are superseded, its observations about v2 are not |

The instructor's feedback and the author's later decisions are quoted in the
[debate README](../research/2026-10-04_midterm_debate/README.md) and the approved plan's Context.

---

## 4. Context & Problem Definition

### Problem Statement

Deck v2 proposed a three-arm benchmark whose hypothesis was that parallel restructuring, not the
GPU itself, produces the speedup, on candidate sets of 20 to 100 vectors. The instructor's response
was that the problem risked being too simple, should be tested at appropriate scale (for instance
multiple GPUs), and needed either a better approach or real innovation in the use of CUDA. A
literature review and a structured debate then showed that the v2 hypothesis cannot be refuted,
that its baselines are strawmen, that its sweep sits below the GPU's launch cost, and that the
midterm's mandatory data-reduction requirement had no place in it. The project changed. No deck
says so.

### The story the deck tells

1. What I proposed.
2. What I was told, and what I did about it.
3. What is already known, and so what I must not claim.
4. What that broke in my proposal.
5. What nobody has measured.
6. The revised question, design and hypotheses.
7. How each hypothesis can fail, and when I will know.
8. Where this goes for the final.

### Success Criteria

- [ ] Saved as `ai_docs/docs/tiran_project/Project Proposal Presentation - Tiran Dagan v3.<ext>`; v1 and v2 untouched
- [ ] Every slide's title is its message as a sentence; one message per slide
- [ ] A slide that shows the before and after of the proposal, built from Task 006 §0.3
- [ ] Prior work is credited by name on the "already known" slide and wherever a borrowed idea appears
- [ ] No measured benchmark number appears. Estimates are labelled as estimates with their source
- [ ] All seven hypotheses appear with their refutation rules
- [ ] Speaker notes on every slide, written to be spoken, each ending with the transition to the next
- [ ] The last slide carries the AI-use statement required by the syllabus
- [ ] Exports to PDF; body text at least 18 pt at slide size; readable in grayscale

---

## 6. Requirements

### Slide outline

★ marks the five-minute version.

| # | Message (the slide title says this) | Content and source | Figure |
|---|---|---|---|
| 1 ★ | Cover: the project, revised | New working title without unqualified "re-ranking"; "proposal, revision 3"; one line on what changed | v2 `slide-1-fig-1.svg`, restyled |
| 2 | In September I proposed three arms and one hypothesis | v2 slides 5, 6 and 8 in one frame ([slides.md](../docs/tiran_project/proposal_deck_v2_extract/slides.md)) | v2 `slide-5-fig-1.svg`, simplified |
| 3 ★ | The feedback was: too simple, wrong scale, show innovation | The three points, quoted; what was done: literature review, structured debate ([README](../research/2026-10-04_midterm_debate/README.md)) | none; three short statements |
| 4 ★ | Most of what I proposed to show is already published | A timeline strip of the closed questions, each with its citation ([related_work.md](../docs/literature/related_work.md), "Closest prior work"; Task 006 §0.4, "Already published") | new: timeline strip |
| 5 | Three things in my proposal would not have survived review | The hypothesis that cannot fail; the scalar CPU and one-thread GPU; candidate sets smaller than the launch cost, with the size table as labelled estimates (Task 006 §0.3 rows 1, 2, 4; [feasibility B](../research/2026-10-04_midterm_debate/05_position_feasibility.md)) | new: small table |
| 6 ★ | Three things have not been measured | The gaps table, first three rows (Task 006 §0.4) | none |
| 7 ★ | Revised thesis: the cost is bytes moved per link | Host, PCIe, device memory; the model's three terms; the three scopes ([approved plan](../research/2026-10-04_midterm_debate/50_approved_plan.md); Task 003 C1) | paper Fig. 1 at slide size |
| 8 | Data reduction the course's way: an error-bounded 8-bit code | ε, bin width 2ε, code, exception path; scored without decompressing; the full SZ pipeline measured offline as the comparator (Task 003 "Quantizer"; [Task 004](004_build_offline_fidelity_study.md)) | paper Fig. 2 at slide size |
| 9 ★ | Scan everything coarsely, rescore only what the bound cannot rule out | The certified window on the score axis; certified against empirical width; credit to VA-file and FEXIPRO; this is the author's wide-window idea made measurable (Task 006 §0.3 row 8; [verdict M2, M4](../research/2026-10-04_midterm_debate/40_verdict.md)) | paper Fig. 3 at slide size |
| 10 | The CUDA design, then and now | v2's 6 × 256 tree with its second kernel beside one warp per candidate with a shuffle reduction; which Week 2 and Week 3 ideas each one exercises; why the tree becomes an ablation row ([Task 005 §8](005_build_midterm_benchmark.md)) | v2 `slide-6-fig-1.svg` beside paper Fig. 4 |
| 11 ★ | Scale: four GPUs now, nodes for the final | One thread per GPU over shards; capacity by format; shards across MPI ranks next ([Task 005](005_build_midterm_benchmark.md) `gpu_shard`; [course position D](../research/2026-10-04_midterm_debate/04_position_course.md)) | new: four shard strips, capacity table |
| 12 ★ | Seven hypotheses, each with the result that would refute it | H1 to H7: prediction and "refuted if" (approved plan; Task 003 predictions file) | none; one table |
| 13 | The experiment: arms, two regimes, three jobs | Arms table; N labelled "re-rank depth" and "exact search over a shard"; offline study first; fair CPU baseline; repetitions and intervals (Task 003 C5 to C7; Task 005 §11) | new: compact matrix |
| 14 | Every taught technique has a job to do | Week 1 to Week 5, one line each ([verdict M8](../research/2026-10-04_midterm_debate/40_verdict.md)) | none; five rows |
| 15 ★ | What changed since v2, at a glance | Six to eight rows of Task 006 §0.3 as before and after | none; one table |
| 16 ★ | Timeline, what waits for the final, and three questions | Dates from the approved plan; the deferred list; the three questions for Prof. Yu; the AI-use statement | new: timeline strip |

### Content rules

- **No results.** Nothing measured on the benchmark exists. The 4,000-row pilot may be mentioned only as a pilot whose widths do not transfer to a million vectors.
- **Estimates are labelled.** Sizes and the capacity figures are arithmetic and are fine: 6,144 bytes per FP32 vector, 1,536 bytes per 8-bit vector, so roughly 13 to 14 million against roughly 55 million vectors in the 78.7 GiB the smoke test found free on one H100. Anything derived from the smoke test's timing constants carries the words "estimate from a plumbing check".
- **Credit, then claim.** Use "we measure" and "to our knowledge". Never present filter-and-refine, the offload threshold, or coarse-then-exact scoring as new.
- **Say what the sources say.** The absence of a streamed crossover is "consistent with and extending" the offload-threshold paper, never "replicating" it. The published SZ3 ratio on embeddings is a zero-error figure; at a lossy bound the ratio is this project's prediction. "To our knowledge" is scoped to deterministic quantization-error bounds on text embeddings. The dossier's findings section lists every such correction.
- **Workload wording.** "Re-rank depth" for N ≤ 10^4, "exact search over a shard" for N ≥ 10^5. No relevance or answer-quality claim.
- **Course vocabulary.** Host and device, warp, resident blocks, coalesced access, shared memory and barriers, reduction, error bound, quantization, compression ratio ([course position E](../research/2026-10-04_midterm_debate/04_position_course.md)). Define roofline, arithmetic intensity and top-K at first use or avoid them.
- **Honesty about expectations.** Slide 12 says plainly that H2 predicts the GPU loses when data must cross PCIe at Q = 1, and that H4 may fail.

### Design

Tokens and figure rules are in [Task 006 §6](006_create_midterm_paper_draft.md). First drafts of the four shared concept figures are on the design canvas https://claude.ai/artifact/T4RqHUGPj7zTs4WDhbGPgW, built on the author's "Stevens" design system (https://claude.ai/artifact/EiiGCbtc9KFcquYLyFSHvz). The deck's figures
are the fuller versions; the paper's column-width figures are simplified from the same drawings, so
build them from one SVG source per concept with a slide export and a column export. v2's SVGs are
starting material for slides 1, 2 and 10 only; redraw them in the chosen look instead of pasting
them, because their content changes. Pitch v1's dark raster infographics are not used.

Reference files for the Stevens look, outside the repo:
`/Users/tirandagan/Library/CloudStorage/Dropbox/03 Academic/Stevens/03 My Courses/CS 810C Modern Parallel and Distributed Computing/Slides/Week5-Compression [TD].pptx`
(and its `.pdf` rendering), and `ai_docs/docs/course_slides/Week4 - Introduction to OpenMP.pptx`.

---

## 11. Implementation Plan

### Phase 1: Outline and notes
**Goal:** the argument is right before anything is drawn

- [ ] **Task 1.1:** Write `ai_docs/docs/tiran_project/proposal_deck_v3/outline.md`: per slide, the title sentence, the bullet content with its source link, and full speaker notes
- [ ] **Task 1.2:** Trace check: every factual statement in the outline points at a linked file; every cited work is VERIFIED in the dossier

### Phase 2: Figures
**Goal:** one drawing per concept, usable at slide and column size

- [ ] **Task 2.1:** Draw the four shared concept figures (pipeline, quantizer, window, kernels) as SVG sources with the Task 006 tokens; export slide-size versions to `ai_docs/docs/tiran_project/proposal_deck_v3/figures/`
- [ ] **Task 2.2:** Draw the deck-only figures: timeline strip, shard and capacity figure, experiment matrix

### Phase 3: Build
**Goal:** the deck file exists

- [ ] **Task 3.1:** Build the deck in the chosen medium from the outline and figures; notes in the notes pane (or `data-speaker-notes` for HTML, as v2 does)
- [ ] **Task 3.2:** Export a PDF beside it

### Phase 4: Review (AI-only)
- [ ] **Task 4.1:** Render every slide to an image and inspect: one message per slide, legible type, grayscale-safe, no clipped text
- [ ] **Task 4.2:** Content audit against the rules in §6: no result, estimates labelled, credit given, vocabulary, AI-use statement present

### Phase 5: Your review
- [ ] **Task 5.1:** 👤 You review the deck and the notes; changes are applied to `outline.md` first, then to the deck, so the two never diverge
