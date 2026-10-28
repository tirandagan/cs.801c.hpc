# Spec change log

Versions are stored side by side in this folder, `docs/spec/`, and never overwritten.

On 2026-10-06 the files were renamed when `ai_docs/docs/tiran_project/` became `docs/spec/`:
`cuda_vector_similarity_benchmark_spec_final.md` → `spec_v1.md`, `…_spec_v2.md` → `spec_v2.md`,
`…_spec_v3.md` → `spec_v3_delta.md`. Only the file names and the paths inside them changed.

| Version | File | Adopted | Status |
|---|---|---|---|
| v1 | `spec_v1.md` | commit `26ede37`, moved in `c38324a` | superseded for the midterm; kept as the record of the original design |
| v2 | `spec_v2.md` | 2026-10-04 | current, and the base that v3 amends |
| v3 | `spec_v3_delta.md` | approved 2026-10-05 | current, as a delta over v2: §1, §16, §20 and §25 change, the rest is read from v2 |
| v4 | `spec_v4_delta.md` | approved 2026-10-27; amendments C16 and C17 drafted 2026-10-28 | current, as a delta over v3: §16, §17, §20 and §25 change (C14, C15); C16 and C17 add §14 and §18 and amend §16, §17 and §20 |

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
| C12 | 🟢 | – | – | Course is CS 810-C; syllabus facts folded into the course knowledge base | Syllabus | `../course/course_knowledge_base.md` |

## v2 → v3 (2026-10-05)

Asked for by the author on 2026-10-05: can "exact rankings" be claimed as a contribution against
approximate indexes? The investigation's answer is no (section 8 of `../literature/related_work.md`).
What it leaves is one context measurement, registered as H8 in `midterm_predictions.md`.
The task that builds it is `../tasks/008_add_index_recall_comparator.md`. IDs continue from
C12 so that no ID is used twice.

| ID | Cat. | v2 | v3 | Change | Reason | Evidence |
|---|---|---|---|---|---|---|
| C13 | 🟡 | §1, §16, §20, §25 | §1, §16, §20, §25 | One library-built index (FAISS: HNSW at the parameter values pgvector documents as defaults, and IVF-Flat) becomes an offline recall comparator on the 10^6 corpus and the same queries; hypothesis H8 added. Implementing or tuning an index, running pgvector or any database, timing the index and comparing products stay out | The paper says an index "misses some of the true neighbors" with no number and no citation. The measurement puts the certificate of §22 beside what an index returns on the same queries. It is context for H4 and no new claim | `../literature/related_work.md` §8; `midterm_predictions.md` H8 and its section 9 entry |

**Gate for C13.** The workflow asks for `make clean && make` and `--validate` after every change.
C13 changes no file under `src/`, `include/`, `Makefile` or `jobs/`, so the binary that validated on
2026-10-05 is unchanged. The gate is recorded as not applicable to this change, approved by the
author on 2026-10-05. `ruff` and `mypy` on `analysis/` are the gates that apply, inside Task 008.

**Baselines.** No timing-relevant requirement changes, so no experiment baseline goes stale. No
column of the results CSV changes.

**Status.** Approved by the author on 2026-10-05, with the thresholds of H8 kept as written. The
pointers in `CLAUDE.md` are updated. The commit `spec-v3 C13` is the author's to make. The branch
`spec-update/2026-10-05` was not created, because another session was working in the same tree.

## v3 → v4 (drafted 2026-10-27)

Asked for by the author on 2026-10-27: the index's time per query is "a critical metric" for the
paper, and the window width should come with a rule that relates it to K. The tasks that build the
changes are `../tasks/009_add_hnsw_query_timing_jarvis.md` (C14) and work package A of
`../tasks/011_build_gpu_selection_pipeline.md` (C15). IDs continue from C13. Task 011's later
changes (device selection, real corpora on the device, query batches, N = 10^7) were reserved as
C16 onwards and not part of v4. On 2026-10-28 C16 and C17 were added to v4 as amendments (below);
C18 onwards stay reserved for the final.

| ID | Cat. | v3 | v4 | Change | Reason | Evidence |
|---|---|---|---|---|---|---|
| C14 | 🟡 | §16, §17, §20, §25 | §16, §17, §20, §25 | The index comparator of C13 is also timed: build A of the HNSW index and the IVF-Flat index, rebuilt in job C3 on a `gpu-h100sxm` node, searched on one core of the GPU's NUMA node, one query per call. Three results file kinds are added; the efSearch grid is widened to H8's, ANN-Benchmarks' and the window check's efforts, and nprobe to 1,000. H8 gains clause (c) | A reader's first question is what the index costs at each accuracy, on the machine whose GPU ran the scan. The laptop times of the window-check note span two machines and are not paper numbers | `../research/2026-10-27_hnsw_window_check/README.md`; `../research/2026-10-27_hnsw_benchmark_search/README.md` §2, §7; `midterm_predictions.md` H8 (c) |
| C15 | 🟡 | §16, §25 | §16, §25 | H10 added: the certified window measured at K ∈ {1, 2, 5, 10, 20, 50, 100} on the 10^4, 10^5 and 10^6 corpora, against the model W_cert ≈ K·e^{2δλ} of `midterm_predictions.md` §5, with a capacity table for a fixed-size buffer | The author asked whether W ≈ r·K holds ("9.5 × K" at K = 10). The recorded K = 10 and K = 100 summaries suggest it does at the median; a rule needs more K, more N and a per-query test of the model | `../../results/offline/window_rows1000000_chosen_summary.csv`; `midterm_predictions.md` §5, H10 |

**Amendment to C14, 2026-10-27, before job C3 existed.** Two details of §17 changed while Task 009
was built; no prediction, threshold or grid changed. (1) The per-search file keeps only the columns
that vary (`family, effort, rep, query, search_ns`) and the job's provenance moved to the sidecar,
because with the provenance in every row the file would be about 110 MB, over the repository host's
100 MB limit; the accuracy and null-call files follow suit. (2) Efforts whose untimed median is above
25 ms get 3 timed passes instead of 10, recorded per effort in the sidecar, so that the IVF searches
of 256 to 1,000 lists fit the job's time limit.

**Second amendment to C14, 2026-10-27, 22:50, before it ran.** A fallback run C3b, without a GPU on
16 cores of a shared `gpu-h100sxm` node, because job C3 (1216040) had no start estimate before the
IWBDR-6 deadline with every H100 allocated. Its files are of kind `c3b`. The predictions file
registers which run judges H8 (c) (section 9, 22:50). Approved by the author ("both so we can have
preliminary results").

**Gate for C14 and C15.** Neither changes a file under `src/`, `include/`, `Makefile` or `jobs/c0`
to `c2`, so the binary that ran C1 is unchanged and the `make` and `--validate` gate is not
applicable. `ruff` and `mypy` on `analysis/` are the gates that apply, inside the two tasks. C14 adds
`jobs/c3_hnsw_time.sbatch`, which `measurement-auditor` reviews before the author submits it.

**Baselines.** No timing-relevant requirement of the GPU benchmark changes, so no experiment
baseline goes stale. No column of the results CSV changes.

**Status.** Approved by the author on 2026-10-27 ("approve C14 and C15"), after the amendment of
§17 and the clarifications of H8 (c) in the predictions file's section 9. The predictions (H8 (c),
H10) were first committed in `da45fdd` and their clarifications with this approval, all before job
C3 was submitted and before the window study ran at the new K. The branch `spec-update/2026-10-27`
was not created, because other sessions had uncommitted work in the same tree, and the changes went
to `main` in the author's commits rather than one commit per change.

### Amendments to v4: C16 and C17 (drafted 2026-10-28)

Asked for by the author on 2026-10-28, reversing the deferral of 2026-10-27: "DO NOT DEFER the GPU
based selection - i want to prove we can get the performance numbers way down and better than hnsw in
terms of wall time". The task that builds them is the fast path of
`../tasks/011_build_gpu_selection_pipeline.md` (section 0.5), approved the same day with the author's
choices: real queries and synthetic data in one job, C4 submitted twice (a whole node and one GPU,
neither exclusive), Claude submits the validate job and C4, no new scan kernel. At 06:40 the author
added: "as long as you document what architecture the run was executed on, so we can draw conclusion
based on various hardware we didnt run it on later in the article".

| ID | Cat. | v3/v4 | v4 | Change | Reason | Evidence |
|---|---|---|---|---|---|---|
| C16 | 🟡 | §14, §16, §17, §18, §20 | §14, §16, §17, §18, §20 | Selection on the device into scope: arms `two_stage_gpu` (rescore reads the pinned host corpus over PCIe), `two_stage_gpu_res` (rescore reads an FP32 copy on the device) and `gpu_warp_topk` (FP32 scan, top K on the device). Radix select and compaction; certified mode with a capacity X and a timed host fallback pass; fixed-W mode returning the host's set. The new arms' clock is the whole query, prescale and query upload included, unlike the frozen `two_stage`. Their meanings of the v2 columns (`select_ms`: the host prescale and the final top K). H11 added | Job C1 put 10.2 of the 8-bit pipeline's 11.2 ms at N = 10^6 in the host's selection; the scan itself is 0.822 ms. A whole query on the device is the measurement the paper's wall-time comparison needs | `../experiments/001_device_selection/notes.md`; Task 011 §0.4; `midterm_predictions.md` H11 |
| C17 | 🟡 | §16, §17, §18, §20 | §16, §17, §18, §20 | The real 10^6 corpus (999,000 rows) and its 1,000 held-out queries on the device, minimal: our corpus only. File kinds `c4real` and `c4ans`; the shard hashes checked by the job script through the existing Python code (a departure from Task 011's binary-side check); the in-process cross-check against `gpu_warp_topk`; the answers checked against the FP64 oracle on the laptop. A hardware record in every run, and `--calibrate` in every C4 run. H12 and H14 added | Exactness on real window widths and on the queries HNSW answered can only be shown on the real corpus; synthetic scores crowd, and their certified windows are hundreds of rows wide. The hardware record lets the paper carry the measured phases to GPUs that were not run | Task 011 §0.4, D4; `midterm_predictions.md` H12, H14 |

**Gate for C16 and C17.** Both change files under `src/`, `include/`, `Makefile` and `jobs/`, so the
workflow's gate applies: `make clean && make` on the login node with zero warnings, and `--validate`
with the new checks of §18 plus `compute-sanitizer` (memcheck, racecheck, synccheck) on an H100 (the
validate job), before job C4. `measurement-auditor` reviews the sources and the C4 job scripts before
C4 is submitted. `ruff` and `mypy` gate the new readers in `analysis/`.

**Baselines.** No requirement of an arm C1 measured changes, and no kernel C1 measured changes, so
experiment 001's baseline (job C1) stays valid. Job C4 re-measures C1's `two_stage` and `gpu_warp`
rows at its synthetic points, and they are compared with that baseline within the per-point band of
`../experiments/001_device_selection/rollback.md` (0.95 × the lower of C1's two run medians to 1.05 ×
the higher) before any new number is read.
No column of the results CSV changes; the new file kinds are additive.

**Status.** Drafted 2026-10-28; 👤 the author approves and commits. The predictions they judge (H11,
H12, H14) and the rule naming the run that judges them are in `midterm_predictions.md` (the fifth
commit and section 9) and are committed before job C4 is submitted.
