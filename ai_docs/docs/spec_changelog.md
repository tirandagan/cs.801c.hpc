# Spec change log

Versions are stored side by side in `tiran_project/` and never overwritten.

| Version | File | Adopted | Status |
|---|---|---|---|
| v1 | `tiran_project/cuda_vector_similarity_benchmark_spec_final.md` | commit `26ede37`, moved in `c38324a` | superseded for the midterm; kept as the record of the original design |
| v2 | `tiran_project/cuda_vector_similarity_benchmark_spec_v2.md` | 2026-10-04 | current |

## v1 → v2 (2026-10-04)

Decided in the research debate of 2026-10-04 and approved by the author the same day. Evidence
files are under `../research/2026-10-04_midterm_debate/`. The proposal-level before and after is
section 0.3 of `../tasks/006_create_midterm_paper_draft.md`; the task that applied these changes is
`../tasks/003_create_spec_v2_midterm_scope.md`.

Categories: 🟢 parameter-only, 🟡 additive, 🔴 breaking.

| ID | Cat. | v1 | v2 | Change | Reason | Evidence |
|---|---|---|---|---|---|---|
| C1 | 🔴 | §16, §21 | §1, §16, §21, §23 | Thesis is "bytes moved per link plus a launch constant"; hypotheses H1 to H7 with numeric refutation rules replace the two v1 hypotheses | v1's first hypothesis cannot be refuted; its second is the ratio of two constants | `40_verdict.md` M1; `05_position_feasibility.md` B(1) |
| C2 | 🔴 | §5–§12, §14 | §5–§12, §14 | Six arms. `gpu_warp` is the measured kernel; v1's design survives as `gpu_tree`, an ablation row; GPU serial is removed | A scalar CPU and a one-thread GPU are strawmen; the tree's overhead confounds the bytes prediction | `40_verdict.md` M3, M5; `13_round2_course.md` M3 |
| C3 | 🔴 | – | §22 | Data reduction: SZ quantizer at a fixed rate, scored in the compressed domain, exact rescoring of a certified window | Mandatory midterm clause; the instructor's research area; a bare type cast was judged too thin | `40_verdict.md` M4; `04_position_course.md` C |
| C4 | 🔴 | §20 | §20, §24 | Up to four GPUs on one node in scope; the 2026-09-29 expansion (Q sweep, tiled arm, pgvector, BEIR/nDCG, N = 10^7) deferred or cut | Instructor's feedback named scale and multiple GPUs; the expansion cost 25 to 35 hours | `README.md`; `40_verdict.md` M3; author's decision after the verdict |
| C5 | 🟡 | §15 | §2, §15 | N from 10^2 to 3×10^6 in two labelled regimes; K = 10; three scopes derived from per-phase timings | Only N ≥ 10^5 is bandwidth-informative; documented re-rank sets are far smaller | `05_position_feasibility.md` B(1); `03_position_literature_retrieval.md` bucket 2 |
| C6 | 🟡 | §17 | §17 | At least 30 repetitions, intervals, launch batching, in-binary calibration, pre-registered predictions, NUMA binding | Syllabus outcome "accuracy and reproducibility"; smoke constants are plumbing checks | `40_verdict.md` M7 |
| C7 | 🟡 | §18 | §18 | FP64 oracle with a derived tolerance; lossy arms validated against the error bound; recall 1.000 for any certified result | Sequential FP32 summation is the least accurate arm | `02_position_literature_gpu.md` M7 |
| C8 | 🟡 | §2 | §2, §25 | Real embeddings offline for every fidelity result; synthetic for timing; embedding model named correctly | Score gaps and per-dimension statistics of real data decide the window and the ratio | `40_verdict.md` M6 |
| C9 | 🟡 | build | §26 | Shared flags gain `-march=sapphirerapids` and `-fopenmp`; still one variable for every translation unit | Without them the CPU arm is a scalar loop | `14_round2_feas.md` fact-check 3 |
| C10 | 🟡 | §17 | §17 | Results and calibration CSV schemas defined | No results exist yet, so the schema can be set once | Task 003 §4 |
| C11 | 🟢 | – | §26 | Report in LaTeX IEEEtran, PDF figures, AI-use disclosure | Course format; author's decision | `40_verdict.md` M9 |
| C12 | 🟢 | – | – | Course is CS 810-C; syllabus facts folded into the course knowledge base | Syllabus | `course_slides/course_knowledge_base.md` |
