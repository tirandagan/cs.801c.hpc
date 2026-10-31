# Task 012 – Create the IWBDR-6 reviewer objection register

**Complexity:** 🟡 STANDARD, documents only (sections 1, 2, 4, 11 of `task_template.md`). The code,
kernel, memory, CLI and CSV sections do not apply: nothing under `src/`, `include/`, `analysis/`,
`results/` or `docs/paper/` changes in this task.
**Created:** 2026-10-29. **Revised:** 2026-10-30, after the author asked whether this was the right
way to think about it; the reflection and the author's "yes - revise it" are the reason for the
revision (§2 "What changed in the revision").
**Status:** In progress (Phase 1 venue evidence running; Phase 2 done early). Approved 2026-10-30 ("b", after an A preview). The author approved shortlist items 1–7 on 30 Oct; all are applied and the paper builds at 10 pages (see `shortlist.md`). Backup before the edits: `docs/paper/ieee/backup/2026-10-30_pre-shortlist/`.
**Spec baseline:** `docs/spec/spec_v2.md` with the v3 and v4 deltas (latest spec commit `4a0c265`).
The task reads the paper; it changes no spec.
**Roadmap phase:** roadmap not yet generated; serves Task 010 Phase 5
**Venue:** [IWBDR-6](https://mercury-hpg.github.io/IWBDR-6/), the 6th International Workshop on Big
Data Reduction at IEEE BigData 2026. Due 30 Oct 2026 AoE, which is **31 Oct 07:59 EDT**;
notification 13 Nov; camera-ready 20 Nov ([venue table](../research/2026-10-06_novelty_search/06_ieee_venues.md), row IWBDR-6).
**Clock:** job C4's registered cut is **30 Oct 12:00 EDT** (Task 010 §2 "Coordination"). Numbers in
the PDF may change at that cut; text and structure do not.
**Paper under review:** `docs/paper/ieee/exact_embedding_search_8bit_gpu.tex` at `7a24b3d` plus
uncommitted edits (the author's abstract of 2026-10-29, the introduction's four subsections, Fig. 1's
shorter caption). Each review phase snapshots the PDF it read.
**Depends on:** [Task 010](010_build_iwbdr6_ieee_paper.md). Fixes chosen from this task are made
under Task 010, never here.

---

## 1. Task Overview

### Task Title

Create the IWBDR-6 reviewer objection register for the IEEE paper.

### Goal Statement

After this task, `docs/research/2026-10-29_iwbdr_reviewer_objections/` holds two things:

1. **A pre-submission shortlist** (`shortlist.md`, one page), ready by about 14:00 EDT on 30 Oct.
   It lists the weak points a reviewer at this workshop would score down that can be fixed in text
   and within 10 pages, each with proposed wording for the author to approve. It concentrates on
   page 1 (title, abstract, Fig. 1, contributions) and on fit to the workshop.
2. **The full register** (`README.md`), ordered by the criteria reviewers score on, for the
   camera-ready (20 Nov) and the talk. Each entry gives the objection as a reviewer would put it,
   where the paper is exposed, what it already has to answer, what the reviewer would ask, the
   cost, and when to deal with it.

Evidence about the venue comes from IWBDR alone (author, 2026-10-29: "Focus only on the submission
target conference, not other conferences in ieee").

---

## 2. Strategic Analysis

### Frame: a reviewer's scoring decision, not an inventory

A workshop reviewer reads page 1 closely, skims the rest, and scores a handful of criteria. The
register is organized by those criteria, so it stays bounded and ranked: for each one, the
strongest objections, whether the paper already answers them, and the cheapest answer. Default
criteria, replaced by IWBDR's own review form if Phase 1 finds one:

| Criterion | The question a reviewer asks |
|---|---|
| **Fit** (first) | Is this a data-reduction paper, or a vector-search paper that uses a quantizer? |
| Novelty | What is new beyond scalar quantization, filter-and-refine with a bound, and computation on codes, all published? |
| Soundness | Are the comparisons fair (hardware, settings, queries), and are the claims exactly what was measured? |
| Clarity | Can page 1 be read correctly in two minutes? |
| Significance | Does anyone in the reduction community gain from it? |

Fit comes first because the paper, by the author's direction (Task 010 §2), opens with what HNSW
misses, and its first listed contribution is the comparison with the index. A compression reviewer
can read page 1 as out of scope.

### D1: what counts as evidence of "prior pushback" (Recommended: IWBDR-only proxies)

IWBDR's reviews and rejected papers are not public (CyberChair, single-blind, at least three
reviews), so past pushback cannot be read; it has to be inferred. What the committee values *can*
be read, from:
- the IWBDR-6 call, its review form if public, its chairs and program committee;
- the committee members' own published papers, which set the norms they review against (the
  chairs are Jiannan Tian, first author of cuSZ, and Daoce Wang);
- the accepted papers of IWBDR-1 to IWBDR-5: how they evaluate and how they word claims.

The alternative, public reviews from OpenReview venues, is outside the author's stated scope. A
non-IWBDR source may inform the *content* of a weak point (as the seed findings below do), never
the claim that this venue's reviewers would raise it.

### D2: independence of the reviews

- **Anchoring.** The Phase 3 reviewers get the PDF and the call, not the seed findings and not
  this session's reasoning; seeds are merged afterwards.
- **One model family.** The AI reviewers are the same model family that wrote the paper and its
  novelty search, so they share blind spots. Two mitigations: each persona is briefed with the
  evaluation norms found in committee members' published papers (described as norms, never as an
  impersonation of a named person); and a 👤 human read of page 1 by a co-author or the instructor,
  which is the only truly independent check before submission.

### D3: what to review when

Text, structure and claims are reviewed now. Numbers are reviewed only after the C4 cut at
12:00 EDT and a rebuild; a review of numbers before then reviews a moving target.

### Expectations

With a one-week camera-ready, workshop reviewers mostly ask for citations, clarifications and
narrower claims, rarely for new experiments. Requests that need a GPU job are recorded for the final
paper or a journal version, not promised for camera-ready.

### What changed in the revision (2026-10-30)

The first version enumerated every objection with three fixed reviewer personas, run in parallel
with no time box. It missed fit as the leading risk, chose personas before knowing the committee
(two of three were outsiders to compression), treated AI reviewers as independent, gave page 1 no
special attention, ignored the noon change of numbers, and looked only for norms the paper fails,
not for precedents that show fit.

---

## 4. Context & Problem Definition

### Rules the register must respect

- Paper rules from Task 010 §2 and `CLAUDE.md` "Say what the sources say": no new algorithm is
  claimed and neither is the exactness of the answer; numbers enter only through `\result{}` keys;
  any H8 statement meets Task 010 §2's five conditions; the index is FAISS's at pgvector's default
  parameter values.
- A citation is added to the paper only after it is VERIFIED in `docs/literature/related_work.md`.
  The shortlist and register may name unverified sources and mark them so.
- A suggested experiment that needs a GPU job is a 👤 job and is never a pre-submission fix.
- Earlier reviewer-style records are linked, not repeated: the midterm debate's IEEE-reviewer
  position ([01_position_ieee.md](../research/2026-10-04_midterm_debate/01_position_ieee.md) and its
  rounds) and the novelty search's per-claim verdicts and wording fixes
  ([README §2 to §4](../research/2026-10-06_novelty_search/README.md)).
- Submission checklist items (page limit, fonts, repository link, AI-use statement as IEEE requires
  it) live in Task 010 Phase 3 and 5. The register lists one only where a reviewer would react to
  it, and links there.

### Seed findings already in the repository (merged after Phase 3; not given to the reviewers)

| ID | Criterion | Weak point | Source |
|---|---|---|---|
| S1 | Novelty | Prior art the repo's literature record says to credit is not cited: Mackenzie and Moffat (SIGIR-AP 2023) report 6.17 bits and the same 1.30× entropy gain as our H5; the VA+-file (CIKM 2000) measured filtered against visited vectors against bits per dimension; EAHR (arXiv 2608.07152) has a deterministic int8 bound with fp32 refinement on text embeddings, on a CPU; SZOps (SC24-W) and PackKV (IPDPS 2026) compute on SZ-style codes; Seidl and Kriegel (SIGMOD 1998); Mageirakos et al. (exact search on an H100 ties the CPU); Feng et al. (SC24) on prediction failing for embeddings; EmbdC (CCGrid 2026). None is in `refs.bib`. | `related_work.md` §9 (lines 455–475); novelty search README rows 39, 43, 60, 155–156 |
| S2 | Fit, novelty | cuSZ (VERIFIED [M]), whose first author chairs IWBDR-6, is not cited in a GPU-plus-SZ paper. | `related_work.md` line 372; venue table |
| S3 | Soundness | The "certified" margin is not stated. §III-A gives the bound in exact arithmetic; the selection's enlarged δ (encoder slack plus fp32 summation allowance, `include/validation.h:107`) is never written down, yet §V-B and the threats paragraph refer back to it. **Fixed 2026-10-30** (author approved): one sentence in §III-A gives δ′, and the title was changed to "Error-Bounded 8-Bit Codes for Certified Top-10 Embedding Search on a GPU" under this task's criteria; the paper still builds at 10 pages, with little room left. | 2026-10-29 session |
| S4 | Novelty | H5 holds by a narrow margin (gain 1.297 against a 1.3 threshold) and replicates S1's Mackenzie and Moffat result. | key `h5.gain.n1e6`; S1 |
| S5 | Significance | One corpus, one embedding model, in-distribution queries (held-out corpus rows); stated in the threats paragraph. | §V threats |
| S6 | Clarity | Figs. 6 and 7 (`fig:rows`, `fig:gpuindex`) carry 74 and 107-word captions; the author wants captions short with detail in the body. | 2026-10-29 session |
| S7 | Soundness | The data-availability link points to a repository that was private on 2026-10-28. | Task 010 Phase 5 |
| S8 | Clarity, soundness | The abstract as of 2026-10-30 07:00 EDT: (a) "pgvector's default parameters (neighbourhood of 40)": 40 is efSearch; the neighbor count is M = 16 (§IV). (b) It leads with `ann.hnsw.default.missshare` (41.1%), build A's miss share, which §V-A labels an observation with no registered verdict because H8 (a) was voided; Task 010 §2's conditions require that label, and build B's share is left out. (c) "outperformed CPU only (as high as `cmp.h14b.ratio`x)": that ratio compares our query with HNSW's most accurate setting, not with a CPU exact scan, and it is one comparison, not a maximum. (d) "miinimal", and a final sentence that does not parse. The abstract is the author's text in progress: the shortlist proposes wording, the author decides. | 2026-10-30 check of `exact_embedding_search_8bit_gpu.tex` |
| S9 | Fit | Page 1 opens with HNSW's misses, and contribution 1 is the index comparison; data reduction first appears in the introduction's Approach. | `sections/01_introduction.tex` |

### Output formats

**`shortlist.md`** (one page): at most eight items, each with the criterion, the problem in one
sentence, the proposed text (exact wording for approval), and its effect on the page count. Items
that touch the abstract or a numbered claim are marked for re-checking after the C4 cut.

**`README.md`** (the register): the five weakest points in plain language at the top; then one
table per criterion, in the order of §2, with these columns:

| Column | Content |
|---|---|
| ID | R1, R2, … ranked within the criterion |
| Objection | One sentence |
| As a reviewer would ask it | The question in a reviewer's words |
| Where | Section, page and line of the snapshot PDF |
| What the paper already has | Section or `\result{}` key that answers it, or "nothing"; "answered" if the paper already answers it clearly |
| Ask | What the reviewer would ask us to do |
| Cost | text only / new citation (verify first) / offline run / 👤 GPU job / out of scope |
| Severity | reject risk / major / minor |
| Handling | before submission / camera-ready / state as limitation / talk Q&A / future work |
| Basis | IWBDR proxy (D1), Phase 3 review, or seed ID |

Below the tables: **fit precedents** (past IWBDR papers that apply reduction to a downstream task,
with DOI and verification status), and **what was searched and not found**.

---

## 11. Implementation Plan

Nothing here touches JARVIS, and nothing submits the paper.

### Phase 1: Committee and page 1 (AI, start at approval, done by about 13:00 EDT)

- [x] IWBDR-6 call, review form if public, chairs and program committee from the workshop's site;
      for each member: affiliation and a one-line research area, classified as compression,
      GPU/HPC systems, vector search or other. The mix sets Phase 3's personas ✓ 2026-10-30
      (15 PC: 12 compression, 1 GPU/HPC, 1 AI/ML, 1 other, 0 vector search; no review form; the
      paper's co-author Xiaodong Yu is on the PC; CyberChair says 6 Nov, the site 30 Oct)
- [x] Two or three accepted papers from IWBDR-1 to IWBDR-5 that apply reduction to a downstream
      task (analysis, AI/ML data, queries on compressed data), with DOI: fit precedents, marked
      unverified until added to `related_work.md` ✓ 2026-10-30 (three, DOIs confirmed by the agent)
- [x] Page-1 review against fit and clarity: title, abstract, Fig. 1 and its caption, the
      introduction's four subsections and the contributions list; S8 and S9 checked in place
      ✓ 2026-10-30 (pages 1–2 of the 30 Oct build; new: contribution 1 states no hardware)
- [x] Draft `shortlist.md` from the page-1 review and the text-only seeds (S1 to S3, S6, S8, S9),
      with proposed wording; citations proposed only as "verify, then cite" ✓ 2026-10-30
      (`docs/research/2026-10-29_iwbdr_reviewer_objections/shortlist.md`, eight items, draft until
      the venue evidence is in)
- [x] Output: `venue_evidence.md` (committee and precedents) and the draft `shortlist.md` ✓ 2026-10-30
      (`docs/research/2026-10-29_iwbdr_reviewer_objections/`; shortlist items 9–12 added from it)

### Phase 2: Pre-submission choices (👤 author, by about 14:00 EDT)

- [x] 👤 Read `shortlist.md`; approve, change or drop each item. Approved items are made under
      Task 010, with a rebuild that stays at 10 pages ✓ 2026-10-30 (items 1–7 applied; the
      closing of the abstract reworded on the author's comment; AI statement shortened on the
      author's request; items 8–9 are submission reminders)
- [ ] 👤 Optional, and the only independent check: a co-author or the instructor reads page 1 of
      the rebuilt PDF and says what the paper is about and where it belongs

### Phase 3: Reviews matched to the committee (AI, after the C4 cut and a rebuild)

- [ ] `make pdf` in `docs/paper/ieee/`; copy the PDF to the research folder as
      `reviewed_draft.pdf`, recording the commit and any uncommitted edits
- [ ] Three fresh-context reviewers, their mix set by Phase 1's committee (default if the
      committee is not published: two error-bounded compression reviewers, one GPU/HPC systems
      reviewer). With 12 of 15 PC members in compression, use three compression reviewers with
      different emphases: GPU compressors (throughput, ratio, named hardware), accuracy
      guarantees and quantities of interest, and compression of AI/ML data such as embeddings. Each gets only `reviewed_draft.pdf`, the IWBDR-6 call, the scoring criteria of
      §2, and the evaluation norms Phase 1 found for that area. Each writes an IEEE workshop review:
      summary, a score and a sentence per criterion, strengths, weaknesses, questions to the
      authors, requested changes, overall recommendation and confidence
- [ ] Output: `reviews/01_*.md` to `reviews/03_*.md`

### Phase 4: Norms of past editions and the register (AI)

- [ ] For the accepted papers of IWBDR-1 to IWBDR-5 nearest to ours (GPU compression, AI/ML data,
      error-bounded or accuracy-guaranteed reduction, computation on compressed data): the
      evaluation each reports (metrics, baselines, datasets, hardware) and how it words claims; the
      norms nearly all of them meet, and whether ours does. Appended to `venue_evidence.md`, every
      claim with its URL
- [ ] Merge the Phase 3 reviews, the seeds, the failed norms and the shortlist items not fixed in
      Phase 2 into `README.md` (§4 "Output formats"); rank within each criterion by severity, then
      by how many sources raised the point
- [ ] Check every "What the paper already has" entry against the submitted text
- [ ] Update the research folder's row in `docs/README.md` and this task's rows there and in
      Task 006 §0.1

### Phase 5: Camera-ready and talk (👤 author, after notification on 13 Nov)

- [ ] 👤 Set each register row against the actual reviews: which were raised, which were not, and
      what the camera-ready changes
- [ ] 👤 Carry the talk Q&A rows into the talk preparation
