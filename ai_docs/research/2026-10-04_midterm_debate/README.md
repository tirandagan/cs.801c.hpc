# Midterm research debate, 2026-10-04

The record behind the midterm redirection. Five read-only researchers each wrote a position paper,
four of them then debated over three rounds, and a moderator who took no part tallied the result.
Twenty agent runs in all, orchestrated as one workflow from the planning session.

**What is decided is in `50_approved_plan.md`** (approved by the author on 2026-10-04). Everything
else here is the evidence and argument that led to it. Positions are not decisions.

## How to read the numbers

No file here contains a benchmark result. Figures are one of:

- **derivations** from the smoke-test constants in `ai_docs/docs/jarvis/09_verified_environment.md`,
  which that file itself labels plumbing checks;
- **estimates** by one member, marked as such;
- **one pilot** by the literature member in Round 4 (4,000 real rows, 150 held-out queries), which
  its author says does not transfer to N = 10^6.

Citations carry the verification tag their author gave them. The cleaned, re-verified list is
`ai_docs/docs/literature/related_work.md`; cite from there, not from these files.

## What each stage was given

| Stage | Input beyond the earlier stages |
|---|---|
| Position papers | Project brief: spec v1, the 2026-09-29 expansion, repo state, course requirements. Midterm date unknown. |
| Round 2 | Syllabus facts: report due about 2026-10-17, talk 2026-10-20, grading weights, generative-AI policy, the instructor's research (SZx, FZ-GPU, gZCCL), three exemplar papers. |
| Rounds 3 and 4 | The author's answers: about 20 hours of his time, an AI-written draft with disclosure, the instructor's proposal feedback ("too simple", "appropriate scale (for instance, multiple GPUs)"), the author's wide-window idea, and a certified-window candidate from the coordinator offered for attack. |

Decided by the author after the verdict, so not reflected in the debate files: the four-GPU shard
scan is core (the spec's 6×256 design is measured at one N and otherwise shown in the talk); talk
preparation is inside the 20 hours; AI-assisted code is acceptable; the paper uses short
representative code listings and conceptual illustrations in the style of the Week 4 and Week 5
decks.

## Files

| File | Content |
|---|---|
| `01_position_ieee.md` | What makes a paper of this kind publishable at an IEEE venue; three thesis framings; paper skeleton; venue tiers |
| `02_position_literature_gpu.md` | GPU exact search, CPU-versus-GPU methodology, offload thresholds, reductions, performance models |
| `03_position_literature_retrieval.md` | RAG, re-ranking, embedding compression, SZ-family compressors, datasets |
| `04_position_course.md` | Submission checklist; every taught technique mapped to a use or marked decoration; data-reduction design |
| `05_position_feasibility.md` | Soundness of spec v1 and the expansion; back-of-envelope numbers; tiered plan; risks |
| `11` to `14` `_round2_*.md` | Positions on ten motions, Socratic questions to each other member, fact-checks |
| `21` to `24` `_round3_*.md` | Answers, concessions, attack on the certified-window candidate, verdict on the wide-window idea, votes |
| `29_round3_tally.md` | Moderator's tally after Round 3 (superseded) |
| `31` to `34` `_round4_*.md` | Resolution of the motions still open, including the pilot on real embeddings |
| `40_verdict.md` | Final verdict: resolution, votes, dissent and decisive evidence per motion; concessions; unanswered questions |
| `50_approved_plan.md` | The approved plan |

## The ten motions

M1 thesis and hypotheses · M2 novelty and positioning · M3 midterm scope · M4 data reduction ·
M5 baselines and controls · M6 workload and data · M7 measurement and statistics ·
M8 course-technique coverage · M9 paper form · M10 feasibility.

Nine closed by consensus; M3 by a three-to-one majority (the dissent was over whether the two-stage
pipeline is executed or only composed from its parts, and the dissenting member did not claim the
majority position was wrong).

## Corrections after the reference check

A source-level check of every citation ran after the plan was approved
(`../../docs/literature/related_work.md`, section 7, "Findings from the verification pass"). It
found statements in this folder that say more than their sources do. The files here are left as
they were written; the corrected wording lives in spec v2 and Tasks 004, 006 and 007.

- **"Replicates Wilkinson et al."** (approved plan, H2). That paper's grid stops at dimension 4,096,
  has no discrete NVIDIA GPU, and warns that finding no offload threshold does not mean the CPU wins
  at every size. Read as "consistent with, and extending".
- **"Else cite Xiao"** (approved plan, offline study and cut order). Xiao's SZ3 ratio of 1.08x is at
  zero error. It cannot stand in for a measurement at a lossy bound; if SZ3 and SZx are not run,
  that clause of H5 is not tested.
- **"Why SZ-family compressors gain little on embeddings"** as a known fact. Published only at zero
  error; at a lossy bound it is H5's prediction.
- **The quantizer's citation.** The interval of twice the error bound is Tao et al., IPDPS 2017,
  not Di and Cappello 2016.
- **Das et al.** The disputed details are in the paper's body (H200, K = 1,000, r = 8, M = 8,000,
  host-side gather). It does sweep over-fetch depth, up to 20,000, so "reports no r sweep" and
  "largest 8,000" are wrong. Recall and latency against re-rank depth are therefore published for
  one format pair; what remains distinct here is the deterministic bound and bytes per vector as
  the variable.
- **Extended RaBitQ** reports recall against bits on this project's exact dataset (CPU, IVF index).
- **GAIPS** (SIGIR 2021) describes bound-based pruning on a GPU; only its abstract could be read.
- **Jiao et al.** treat four families of quantities of interest, none of them a ranking; "top-K as
  a preserved quantity of interest" is this project's extension, "in the sense of" that paper.
- **KBLAS "50 to 60%"** applies to symmetric and Hermitian matrices, not general ones.
- **Production oversampling factors.** Only r = 8 is verified.
