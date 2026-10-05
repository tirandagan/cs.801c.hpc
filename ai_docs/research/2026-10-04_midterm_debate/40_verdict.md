# Final verdict
> Moderator's tally of the four-member debate, 2026-10-04. The moderator took no part in the debate.
> Status meanings: consensus = all four final votes compatible; majority = three of four with the dissent recorded.

Converged: **True**

## M1 (consensus)
**Resolution.** Thesis: on one H100 at Q = 1, exact top-K cosine scoring costs bytes moved per link (HBM, PCIe) plus a launch constant; an error-bounded reduced-precision code turns the FP32 scan into a reduced scan plus exact FP32 rescoring of a window whose width is set by the score-error bound and the embeddings' score-gap distribution.

Hypotheses (tolerances committed to git before C1; no fitted constants):
- H1 bytes model: with t0, B_pcie and B_read calibrated in the binary, kernel-only and device-resident time at N ≥ 10^5 matches t0 + N·D·b/B within tolerance, and the int8/FP32 kernel ratio approaches 4 (about 1 at N ≤ 10^3).
- H2 null, labelled replication of Wilkinson et al.: at Q = 1 the streamed GPU never beats NUMA-local cpu_simd_omp in any format. FEAS adds a break-even thread count p* of about 4 to 6.
- H3 bound: zero violations of |coarse − exact| ≤ δ = ε·‖q‖₁; score-error RMS within 10% of ε/√3.
- H4 window: median W_cert(int8) ≤ 100·K at N = 10^6, and W_99 ≤ 8K; W is predicted from ε and the score-gap density before it is measured.
- H5 SZ negative result: prediction plus entropy coding gains under 1.3× over fixed-rate int8; SZ3/SZx at matched ε stay under 6× overall.
- H6 two-stage (added in Round 4): executed scan + select + rescore time equals the composed sum within tolerance, and a break-even window or N is reported.

Dropped as hypotheses: 'decomposition, not hardware' (the GPU-serial control); 'reduction creates the streamed crossover'; the above-ridge Q prediction (moved to Future Work); LIT's 'W_cert at least 10× W_prob' and 'the certified optimum is FP16'.

Not reconciled; one value each must be fixed before C1: the H1 refutation threshold for the int8 ratio (IEEE: interval upper end below 3.4; FEAS: outside 3 to 4; COURSE: below 2.5); the model tolerance (IEEE 15%, COURSE and FEAS 20%); the H6 tolerance (IEEE 15%, COURSE 20%).

**Votes.** IEEE (R3, medium, 'H4 may fail'): thesis as above; int8 ratio ≥ 3.4×; H2 as the null; RMS within 10% of ε/√3 and max never above ε‖q‖₁; median W_cert(int8) ≤ 100·K at N = 10^6 and W_99 ≤ 8K; entropy coding under 1.3×. LIT (R3, medium; R4 withdrew its two window hypotheses): same thesis; scan speedup approaches 32/b at N ≥ 10^5; W_prob predicted within a factor of 2; no streamed crossover at Q = 1. COURSE (R3, high; R4 withdrew the ≥1.5× two-stage claim): same thesis; model within 20%, int8 ≥ 3× (falsified below 2.5×); zero violations; W_cert from the score-gap density; SZ negative result. FEAS (R3, high): same thesis; model within ±20%; int8 3 to 4×; streamed GPU loses to 16 local threads with p* about 4 to 6; certified window non-vacuous at 8 bits and vacuous at 4 or fewer; SZ3/SZx under 6×.

**Dissent.** None on the thesis or the hypothesis families. The numeric thresholds above differ between members and were never put to a vote.

**Decisive evidence.** (1) The cancellation argument from FEAS and LIT: a DRAM-bound CPU reading the same b-byte format cancels b, so reduction cannot create a streamed crossover at Q = 1. LIT read the Wilkinson et al. PDF ('no offload thresholds are produced' for square GEMV at one iteration and Transfer-Always) and found no measurement showing a multi-threaded AVX-512 dot product is compute-bound. (2) The falsifiability challenge to the GPU-serial hypothesis from IEEE, LIT and FEAS, which COURSE could not answer. (3) VA-file and FEXIPRO prior art, which turned the window from a method into a measurement. (4) LIT's Round 4 pilot, which made LIT withdraw the FP16-certified hypotheses.

## M2 (consensus)
**Resolution.** No new algorithm or technique is claimed. The paper is positioned as VA-file-style filter-and-refine under an SZ error-bound contract, measured on a GPU for 1,536-d text embeddings.

Dropped as already known: the certified window as a method (VA-file, VLDB'98; FEXIPRO, SIGMOD'17; Xiang et al., SIGIR'19); bound-driven re-ranking (RaBitQ); coarse-then-exact scoring on GPU (Das et al.); PCIe dominance and the offload-threshold concept (Gregg and Hazelwood; Wilkinson et al.); 'SZ on embeddings: not found' (Xiao reports SZ3 at 1.08×); recall against bits on OpenAI-1536 embeddings (Extended RaBitQ).

Labelled replication: the FP32 timing and the absence of a streamed crossover at Q = 1 (Wilkinson et al.); the SZ-family ratio (Xiao), reported as 'replication plus mechanism'.

Claimed, worded 'we measure' and 'to our knowledge': (1) the per-link bytes model with in-binary calibrated constants on embedding-shaped scoring, including reduced formats; (2) certified versus empirical window width on real 1,536-d embeddings as a function of the error bound, predicted from the score-gap distribution; (3) the SZ-family negative result with its mechanism (autocorrelation, entropy). The framing is top-K as the preserved quantity of interest of an error-bounded code (Jiao et al., PVLDB 16(4)).

Venue tier: a course paper now. A PMBS/HPEC-class workshop submission is realistic only with the final's multi-GPU results. 'Publishable' is not a midterm goal.

**Votes.** IEEE (R3, high): no novel technique; timing is replication of Wilkinson; filter-refine credited to VA-file and FEXIPRO; Das is the production counterpart; course paper now. LIT (R3, high): drop the certified window as a method, 'SZ on embeddings not found', PCIe dominance and the FP32 threshold map; claim the window measurement, the model and the mechanism. COURSE (R3, high): claim no algorithm; VA-file-style filter-and-refine under an SZ contract, measured on GPU. FEAS (R3, medium): same drop list; claim the calibrated model, the ε-to-window analysis and the SZ negative result with mechanism.

**Dissent.** None on substance. IEEE keeps the window measurement as a numbered contribution only if W is predicted from ε and the score-gap density before it is measured and W_cert/W_99 is reported at three corpus sizes; otherwise it is an application note. GAIPS (SIGIR'21) content remains UNVERIFIED, so every priority statement carries 'to our knowledge'.

**Decisive evidence.** VA-file PDF text read by COURSE and FEAS (scan of 4 to 8-bit approximations, bounds, filter, exact refine; 'less than 0.1% of the vectors remain' at N = 500,000). FEXIPRO PDF read by COURSE. Xiang et al. PDF read by IEEE and LIT (four recommender datasets at d = 50, norm-ordered pruning, no quantized bounds, no text embeddings). Wilkinson et al. PDF read by LIT. Xiao Table 2 and the Extended RaBitQ paper read by LIT (the latter through a summariser). LIT's search found no deterministic-bound GPU filter-and-refine on embeddings at D ≥ 768, no published certified window width and no score-gap distribution; the search was not exhaustive.

## M3 (majority)
**Resolution.** Note: the Round 4 ballots refer to an 'agreed core' and a 'leading resolution' from an earlier moderator summary that was not in the material given to me. I reconstructed the core from the Round 3 votes.

Scope: Q = 1 only. K = 10 on the GPU; K = 100 offline only.

Arms:
- FP64 CPU oracle (validation only).
- cpu_simd_omp in FP32 and int8, with a thread sweep (FEAS: {1, 4, 16}); no CPU FP16 arm.
- The spec's 6×256 two-kernel design in FP32 only, as the ablation and code-explanation rung, at about three N values ≤ 10^5.
- gpu_warp (single kernel, warp-shuffle reduction) in FP32 and int8, with a gather-rescore mode.
- FP16 as a template instantiation of gpu_warp at scan-regime N, only if it costs at most 0.25 author hours; it becomes core if the M4 switch rule gives FP16 the certified role.
- Two-stage pipeline, executed with host selection and no new kernel (majority: IEEE, COURSE, FEAS): int8 scan, D2H of N scores, one host threshold pass, host gather of W FP32 rows, H2D, the existing FP32 kernel at N = W. Synthetic data, W injected from the offline study, the composed sum printed beside the executed time. About 35 to 50 host lines and 0.75 to 1 author hour.

Sweep: synthetic data; scan regime N ∈ {10^5, 3×10^5, 10^6} with 3×10^6 wanted by IEEE and COURSE; re-rank depth N ∈ {10^2, 10^3, 10^4}; residency-knee points. Three scopes (kernel-only, device-resident as headline, streamed-pinned) come from per-phase timings of the same CSV rows.

Stretch, in order: four-GPU single-node shard scan (about 2 author hours, a separate job); one real-slice confirmation run on the device (0.75 hours).

Deferred to the final: Q sweep, tiled arm, device-side selection and compaction, __dp4a, the real 1M set on the device, MPI and multi-node, the BEIR/nDCG quality half, N = 10^7.

Cut: pgvector, the pageable-transfer scope, a gpu_serial sweep (at most one ablation row), cuBLAS beyond a link probe in C0.

Not reconciled inside the majority: the W grid (IEEE {80, 10^3, 10^4} at N ∈ {10^6, 3×10^6}; COURSE {8K, W_99, W_cert}; FEAS rK for r = 2, 4, 8 plus W_prob and W_cert); the upper N (10^6 or 3×10^6).

**Votes.** IEEE (R4, high): agreed core; FP16 timed if templated; two-stage executed with host selection at six points with the composed sum beside it; thread sweep; four-GPU run first stretch; __dp4a, device selection and real data on the device go to the final. LIT (R4, high): composed two-stage with host selection logged as its own timed phase plus the gather-rescore mode; FP16 timed only if free; K = 100 offline; thread sweep accepted; __dp4a below the line; four-GPU first stretch. COURSE (R4, medium): agreed core; FP16 as free rider, core if the switch fires; executed fixed-W pipeline with host selection beside the composed time; one correctness run on the real 100k slice; thread sweep in; __dp4a out; four-GPU first stretch. FEAS (R4, high): agreed core; FP16 template kernel at scan N; executed two-stage with host selection and injected W; thread sweep {1, 4, 16}, first to cut; __dp4a only if C0's int8/FP32 ratio is below 3.4; stretch order four-GPU, then the real-slice run.

**Dissent.** LIT's final ballot is composed timing with selection as a timed phase, not an executed pipeline. LIT gave up the executed arm as a concession in the same round in which IEEE and FEAS moved to it; LIT does not claim the executed arm is wrong or infeasible. Other residual differences: FEAS keeps __dp4a conditional on C0 while the other three put it below the line; COURSE wants one real-100k correctness run in the core, FEAS makes it the second stretch item, IEEE defers real data on the device to the final. IEEE's rule (if the instructor says on 10-06 that multiple GPUs must appear, the four-GPU run goes above the line and the 6×256 sweep becomes talk-only) was proposed in the last round and nobody responded.

**Decisive evidence.** FEAS's pricing: tiled arm plus Q sweep at 25 to 35 hours; FP16 as one template instantiation at 0.25 author hours; the two-stage driver at 0.75 author hours with no new kernel. The spec (lines 1099 to 1105, per FEAS) already times H2D, both kernels and D2H separately, so all three scopes are sums over one CSV row. The Task 001 ridge (Q ≈ 25) was computed for an A100. The cuVS refine API takes per-query candidate lists, so shared-matrix and per-query workloads coincide only at Q = 1. Das et al. §6.2.1 has the host gather candidates, so no gather kernel is required. FEAS retracted 'host selection would dominate' after three members derived, from smoke-test constants, that D2H of 4 MB of scores and one host pass are paid by the single-stage FP32 design too. These are derivations, not measurements.

## M4 (consensus)
**Resolution.** Technique: the Week 5 SZ quantizer at a fixed rate. Bin width Δ = 2ε, 8-bit codes (|k| ≤ 127), per-dimension centre (mean) as the predictor, stored as int8 with a fixed stride on the device, scored in the compressed domain. The query stays FP32 and unit-norm; per FEAS, the per-dimension centre and bin width fold into a host-prescaled query, so the kernel does not need to know them. Exact FP32 rescoring of the window follows.

Exceptions: saturate the code in place and keep a sparse host side list (row, dimension, residual), applied to the returned scores on the host after D2H (about 10 lines, no kernel change), so one uniform δ holds. The exception rate is always reported. 'Exception rows join the rescore list' is a fallback only when few rows are affected (FEAS: under 0.1% of rows; COURSE: at most W rows).

ε: user-set and swept offline only, because kernel time does not depend on ε at a fixed rate. The range-fitted value is the zero-exception endpoint of the sweep. The GPU runs a single ε chosen by a rule committed in advance.

Certified-format switch rule, committed before the offline study and decided about 10-08: int8 holds the certified role if median W_cert(int8) ≤ 100·K at N = 10^6 (≤ 1,000 at K = 10); otherwise FP16 takes the certified role and int8 becomes the probabilistic-band format. Recall of 1.000 is required whenever a result is called certified.

FP16: a rung, with a stated bound. The lecture teaches only the absolute bound, so the relative bound is cited from the SZ literature, not from the lecture.

Where in the pipeline: storage and on-device compute, transfer bytes in the streamed scope, and a capacity table (vectors per 80 GB by format).

Offline study on real embeddings: score error (RMS against ε/√3, maximum against ε‖q‖₁, violations); W_cert and W_99 for K = 10 and 100 at three corpus sizes; recall@10 for r ∈ {1, 2, 4, 8} and for 16-, 8-, 4- and 1-bit codes; lag-1 autocorrelation along dimensions and rows; code entropy; previous-dimension against per-dimension-mean predictors; bitshuffle plus zstd as the lossless control; SZ3 and SZx at matched ε only if they build within 30 to 60 minutes, otherwise cite Xiao.

Metrics: bytes per vector and ratio; maximum and RMS score error against the bounds; exception rate; W_cert and W_99; recall@10 before and after rescoring; stage times; resident capacity.

Not reconciled: (a) global bin width (COURSE, IEEE) or per-dimension scale with a user-set clip multiple (LIT) as the primary code; FEAS sweeps both offline. (b) The rule that picks the GPU's ε: IEEE's 'smallest ε whose side list stays under a committed cap' or COURSE's 'the ε that minimises W_cert, exception rows included'. (c) How FP16 is labelled: pointwise-relative via Di et al. (IEEE, LIT, FEAS) or an absolute-ε rung with the relative bound cited to Liang et al. (COURSE).

**Votes.** IEEE (R4, high): Week 5 quantizer at 8 bits; user-set ε swept offline; host side list; certified format by the committed W_cert rule; FP16 as the pointwise-relative mode. LIT (R4, high): int8 primary (dissent withdrawn); per-dimension centre and scale; user-set clip multiple swept with range-fit as endpoint; side list; FP16 as an offline rung; recall 1.000 required when certified. COURSE (R4, high): int8 primary with the switch rule; user-set global ε swept offline; per-dimension centre; side list by the cheapest valid rule; FP16 as an absolute-ε rung. FEAS (R4, high): int8 SZ quantizer with user-set swept ε, prescaled query and host side list; certified role decided on 10-08 by W_cert ≤ 1,000.

**Dissent.** No member dissents from the design. The three sub-choices listed as not reconciled were left to the offline study or to a rule the author must commit. The pilot is single-member evidence that arrived in the final round and was not reviewed by the others; its window widths do not transfer to N = 10^6. Moderator's arithmetic, not a member's claim: COURSE's absolute FP16 bound assumes every component is below 0.125, while the pilot's largest component is 7.13 standard deviations, about 0.18.

**Decisive evidence.** The grader is first author of SZx and the course notes (lines 375 to 382, which I checked) teach SZ with an absolute bound, Δ = 2ε, |k| ≤ R and an exception path 'stored separately'; a bare cast was judged too thin. LIT's Round 4 pilot (4,000 real rows, 150 held-out queries, N = 3,850; a pilot, not the study): int8 score-error RMS 4.119e-4 against ε/√3 = 4.117e-4; worst error 9.7% of δ; zero certificate violations; W_cert median 31 and maximum 67 at K = 10 (FP16: 10 and 13); exceptions at global ε = 5e-4 touch 6.0% of vectors, about 65× COURSE's Gaussian estimate, which killed 'send exception candidates to rescoring'. Derivations agreed by members: δ about 0.012 to 0.022 for int8 depending on ε and scaling; δ ≤ 4.9e-4 for FP16.

## M5 (consensus)
**Resolution.** - Speedup denominator: cpu_simd_omp only (SIMD plus OpenMP, NUMA-local threads), reading the same reduced formats as the GPU (FP32 and int8). This needs -march=sapphirerapids and -fopenmp for the CPU arm, which changes the 'identical flags' rule in CLAUDE.md.
- Scalar CPU and the FP64 oracle are for validation, never a denominator.
- GPU-serial: no longer a hypothesis. At most one ablation row (gpu_warp launched with one thread, N ≤ 10^4) and one talk slide; first item cut.
- cuBLAS SGEMV: a link probe in C0, kept only if it links first time. The ceiling is the measured HBM bound from a read-only sum kernel.
- Production's fixed oversampling factors (r = 2, 4, 8) appear as reference marks on the window figures.
- Out of the midterm: pgvector, FAISS-GPU, MKL, PyTorch.
- Core placement: the H2 verdict is read at the largest thread count bound to GPU-local cores with numactl; split-socket rows are printed, flagged and excluded. If binding fails in C0, the result is reported as unresolved at the logged placement.

**Votes.** IEEE (R3, high): Round 2 position (scalar CPU is oracle only; cpu_simd_omp in the same reduced formats is the denominator; GPU-serial is one ablation row; pgvector cut), with cuBLAS reduced to a link probe in its Round 3 M3 and CPU int8 conditional on costing at most 1 author hour. LIT (R3, high): cpu_simd_omp in the same formats; fixed-r oversampling as the production comparator; cuBLAS conditional; no gpu_serial; no pgvector. COURSE (R3, high): cpu_simd_omp in FP32 and int8 is the denominator; cuBLAS only if it links first time; pgvector out. FEAS (R3, high): cpu_simd_omp is the only denominator; cuBLAS link probe; gpu_serial one row or nothing; fixed r as reference marks.

**Dissent.** None. Minor spread: LIT wants no gpu_serial at all, the others allow one row.

**Decisive evidence.** The build flags (-O3 -std=c++17 with no -march and no -fopenmp), confirmed independently by all four members and by me in CLAUDE.md line 135, make the spec's CPU arm a scalar loop. The falsifiability challenge removed GPU-serial as a hypothesis. LIT found no evidence that cuBLAS SGEMV runs at the bandwidth bound on an N × 1,536 shape (KBLAS once beat cuBLAS GEMV by 50 to 60%).

## M6 (consensus)
**Resolution.** - Timing: synthetic data only.
- Fidelity, window and entropy results: the real dataset (Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M; 1,000,000 rows; float64 column; 9.55 GB download), cast to FP32, analysed offline on the author's laptop. The 100k slice runs first, then the full 1M; W is reported at three corpus sizes.
- Queries: held-out corpus rows, disclosed as such. Ground truth: the FP64 oracle. Candidates are true near neighbours, not random rows.
- No relevance, nDCG or question-answering claims; fidelity to the exact ranking only.
- Labels: N ≤ 10^4 is 're-rank depth', N ≥ 10^5 is 'exact flat search over a shard'. Bandwidth claims apply to N ≥ 10^5 only, and unqualified 're-ranking' leaves the title.
- Spec line 57 ties 1,536 dimensions to text-embedding-3-small while the dataset is text-embedding-3-large at 1,536; the spec revision must fix this.

**Votes.** IEEE (R3, medium): synthetic for timing; real slice of at least 100k with true neighbours and held-out rows as queries for everything offline; W at three corpus sizes. LIT (R3, medium): real 1M embeddings; held-out rows as queries; label the workload 'exact search over a shard'. COURSE (R3, medium): real embeddings for every fidelity and window result, held-out rows as queries (disclosed); synthetic for the N sweep. FEAS (R3, medium): synthetic for timing; real for fidelity, 100k first then 1M; held-out rows with an FP64 oracle; no relevance claims.

**Dissent.** None. The full 1M study depends on the author approving a local Python environment; the fallback is 100k with one 1M check.

**Decisive evidence.** Hugging Face datasets-server record checked by LIT and FEAS (1,000,000 rows, float64 × 1,536, 9.55 GB download, 12.87 GB decoded). FEAS checked the laptop: 24 GB RAM, 227 GB free, so 6.1 GB of FP32 fits if shards are cast on read and the oracle is chunked. Documented re-rank sets are 10^1 to 10^3 candidates (largest 8,000 in Das et al.), which is launch-bound, so the scan regime needed its own label.

## M7 (consensus)
**Resolution.** - Repetitions: warmup, then at least 30 timed repetitions where cheap; one CSV row per repetition with per-phase cudaEvent timings (H2D, kernels, D2H).
- Summary: median with an order-statistic (nonparametric) 95% interval, plus the minimum.
- Small N: launch batching.
- Model: t0, B_pcie (H2D and D2H) and B_read (a read-only sum kernel, not memcpy) calibrated inside the binary in every job. No fitted constants; the fraction of the bound reached is reported as an outcome.
- Pre-registration: predictions and tolerances committed to git before C1. Smoke-test constants never appear in the paper.
- Validation: against the FP64 oracle with a derived tolerance (not a fixed 1e-5); FP32 rounding added to δ; the certificate self-check (zero violations, recall 1.000).
- Jobs: C0 (calibration and pilot) and C1 (the sweep, run twice in randomized order). A separate repeat job C2 is the first thing cut.
- Threats to validity: core placement and split sockets (logged), one GPU model and one node, synthetic timing data, held-out rows as queries, window widths measured at limited corpus sizes.

**Votes.** IEEE (R3, high): at least 30 repetitions, median with order-statistic interval, launch batching, in-binary calibration, tolerances committed before C1, two campaigns. LIT (R3, high): as its Round 2 position (median with nonparametric 95% interval, two independent jobs, in-binary calibration, FP64 oracle) plus the certified self-check and predictions committed before C1. COURSE (R3, high): at least 30 repetitions; median with order-statistic 95% interval; two jobs; in-binary calibration; predictions committed before C1. FEAS (R3, high): the same, plus the minimum, launch batching, a committed predictions file, and core placement logged as a threat.

**Dissent.** None. Moderator's observation: LIT and COURSE voted for a sweep in two independent jobs, while IEEE and FEAS (Round 4) replicate only the calibration across jobs and run the sweep twice inside C1. The model tolerance (15% or 20%) is not reconciled.

**Decisive evidence.** The syllabus outcome 'attention to accuracy and reproducibility' made COURSE withdraw 'warmup and median suffice'. The environment note labels the smoke-test constants 'never benchmark results' (line 115, which I checked), so calibration must happen inside each binary. Every repetition is already a CSV row, so intervals cost no sbatch trip.

## M8 (consensus)
**Resolution.** One element per taught week, each tied to an experiment or table:
- Week 1 (scale up, scale out, compress): the capacity table (vectors per 80 GB by format) and the staged multi-GPU design for the final.
- Week 2 (shared memory, barriers, host-device flow): the 6×256 two-kernel arm with its tree reduction; this is the code-explanation arm for the talk.
- Week 3 (warps, coalescing, residency): gpu_warp, a three-rung ablation table (6×256, then shuffle tail, then gpu_warp), and the residency knee as a prediction read from the same sweep.
- Week 4 (OpenMP): the cpu_simd_omp baseline (parallel for, static schedule, reduction) and its thread sweep.
- Week 5 (compression): the full SZ pipeline in use: prediction, quantization with ε and Δ = 2ε, the exception path, and entropy and lossless coding as a measured negative control.

Withdrawn or deferred: constant memory, layout transposition and bank-conflict ablations; the __dp4a rung; GPU-serial as a taught-technique showcase.

**Votes.** IEEE (R3, medium): 6×256; gpu_warp with a three-rung table and a dp4a rung (dp4a withdrawn in R4); the OpenMP baseline; the full pipeline with the bound in use; the capacity table. LIT (R3, high): 6×256; shuffle kernel; OpenMP baseline; ε, Δ, exceptions, entropy; scale-out staging. COURSE (R3, medium): the same five-week mapping, including exceptions. FEAS (R3, high): one element per week as in LIT's list, plus the OpenMP thread sweep.

**Dissent.** None. Caveat: the 6×256 sweep is high in every cut order, and IEEE would make it talk-only if a multi-GPU run is required. If it is cut, Week 2 coverage exists only in the talk.

**Decisive evidence.** The 13-day date and the 20-hour budget made COURSE withdraw its extra ablations. The three-rung table comes free from kernels already being built. The course notes teach the SZ exception path, so the pipeline must include it.

## M9 (consensus)
**Resolution.** Settled by the author: a full AI-written LaTeX draft in IEEEtran, with explicit disclosure, which he then revises into his own voice.

Form:
- Six pages (the course requires at least five including references); references within one column, about 15 entries.
- Course section order: Introduction, Background, Design and Methods, Experiment Results, Related Work, then the Acknowledgment.
- Numbered contributions, each pointing at a section, worded 'we measure'.
- Table IV (hypothesis, prediction, verdict) is the spine.

Drafting before results exist: result values as \result{} macros; before C0 the axes are empty and marked PENDING; dashed model lines are drawn only from constants calibrated inside the C0 binary; measured points are markers with intervals; smoke-test predictions stay in a git-committed predictions file, never in the paper.

Figures and tables named by members (the list is my compilation; no member tabled a final one, and only 'Table IV' is a member's number): a conceptual pipeline figure; time against N per format with model lines; the window figure (W_cert and W_99 against bits or ε, with production r marked); recall against latency with W as the parameter; the three-rung ablation table; the reduction and SZ-comparator table; the capacity table; Table IV. The per-section page budget from IEEE's Round 1 outline was adopted by reference and is not in the transcripts I was given.

AI disclosure, IEEE's proposed Acknowledgment wording: 'Generative AI was used in this work. Claude (Anthropic; [model, version], via Claude Code) [n] produced the first draft of Sections I–VII from the author's outline and results, and generated the benchmark source code and analysis scripts to the author's specification. The experimental design and literature search were developed with the same system. The author approved the design, ran all experiments, checked every reported number against the raw data, revised the text, and is responsible for the content.' The AI system is also cited as a numbered reference.

**Votes.** IEEE (R3, high on form): the author's choice; six pages; Acknowledgment names system, sections and level, code included; Table IV; \result{} macros; model lines only. LIT (R3, high): IEEEtran, six pages, AI draft with disclosure, 15 references. COURSE (R3, settled): IEEEtran, six pages, AI-written draft, disclosed and cited. FEAS (R3, high): as settled.

**Dissent.** No dissent on form. IEEE and COURSE still hold that disclosure meets only the syllabus's citation sentence and that the instructor should confirm in writing on 10-06 that AI-written, disclosed code is acceptable; COURSE wants a three-line notice sent beforehand. FEAS withdrew the same dissent in Round 4 on the strength of the author's statement. This is the author's call.

**Decisive evidence.** The author's decision in the second addendum, and his recorded statement 'AI-assisted code is fine' (in the memory file). IEEE fetched the IEEE conference policy: disclosure 'in the acknowledgments section', the system and sections identified, 'the level at which the AI system was used', with code in scope.

## M10 (consensus)
**Resolution.** Cut line: 20 author hours.

The only table that prices the Round 4 scope is FEAS's: approvals 1.5; instructor question on 10-06 0.25; code walkthrough 6.25; offline study 1.5; C0 and C1 (sweep run twice) plus one retry 1.5; results review 1.0; prose revision 6.0; contingency 2.0; total 20.0. Talk preparation (about 3 hours) falls after 10-17 and is outside this table.

Critical path: spec-v2 one-pager, flags and predictions approved about 10-05; instructor questions 10-06; offline study first, with the certified-format verdict by 10-08; C0 (calibration, pilot, link and numactl probes, host-selection timing) 10-08 or 10-09; C1 10-11 or 10-12; code freeze 10-12; text freeze 10-16; submit 10-17; talk 10-20. Build order: gpu_warp first, 6×256 second. Grace days stay in reserve.

Cut order if late: the thread sweep and any repeat job; then the 6×256 sweep (one N, or talk only); then FP16, the cuBLAS probe and the GPU-serial row. If the offline study exceeds 3 hours: drop the SZ3/SZx builds (cite Xiao), then the predictor variants, then fall back to 100k with one 1M check.

Minimum viable paper: the offline study, C0 calibration and model lines (IEEE). If the instructor refuses AI-written kernels: gpu_warp in FP32 and int8 (about 60 lines), a scalar CPU loop with OpenMP pragmas and the offline study, with the 6×256 arm in the talk only (FEAS's fallback, backed by IEEE and COURSE).

Below the line, with FEAS's prices: four-GPU shard run (2 h, first stretch); real-slice run (0.75 h); __dp4a (1 h); 1-bit kernel (1.5 h, LIT's price); device selection kernels (3 h); Q sweep (4 h or more); N = 10^7; pageable; BEIR/nDCG.

Risks: the window hypothesis failing at N = 10^6; the instructor requiring multiple GPUs at the midterm; queue waits against 2 hours of contingency, which absorbs one failed campaign and nothing else; a ruling against AI-written code; split-socket core placement.

**Votes.** IEEE (R3, medium): 20 hours including 3 for the talk; walkthrough 4, offline study 2.5, campaigns 3, revising 5, slack 1. LIT (R3, medium): 20 hours with the talk outside; code review 4, three sbatch trips 2, revision 6, slack 2. COURSE (R3, medium): 19.5 hours including 3 for the talk; walk-through 4, three campaigns 2, revision 5, no contingency line. FEAS (R4): 20.0 hours with the talk outside, as itemised in the resolution.

**Dissent.** No member dissents from the 20-hour cut line, the order of work or the cut order. The four hour tables are not the same plan, though. IEEE and COURSE count the talk inside the 20 hours; LIT and FEAS count it outside. Walkthrough estimates run from 4 to 6.25 hours. Only FEAS re-costed after Round 4 added the executed two-stage arm, the FP16 kernel and the side list. Moderator's arithmetic: FEAS's items plus 3 hours of talk come to 23, so if the talk is inside the budget, the contingency goes and about 1 more hour must be cut.

**Decisive evidence.** The second addendum's 20-hour budget, and FEAS's concession that its 45 to 55 hours were total person-hours. The spec's per-phase timing makes the three scopes free. FEAS re-costed after Round 4 and still reached 20.0.

## Consolidated approach

Not done: memory was not updated and no plan file was written, because this role has no write tool. The facts to record are the first author question.

Tally. No motion is open: nine reach consensus and M3 is a three-to-one majority. Several thresholds were never reconciled; the motions list them.

Thesis. On one H100 at Q = 1, exact top-K cosine scoring costs bytes moved per link plus a launch constant. An error-bounded code turns the FP32 scan into a reduced-precision scan plus exact rescoring of a window whose width follows from the bound and the embeddings' score gaps.

Hypotheses, with tolerances committed to git before the sweep:
- H1: a model calibrated in the binary predicts scan time at N ≥ 10^5, and int8 approaches 4× over FP32.
- H2: a streamed GPU never beats NUMA-local SIMD plus OpenMP (replicating Wilkinson et al.).
- H3: zero bound violations; score-error RMS near ε/√3.
- H4: the median certified window for int8 is at most 100·K at N = 10^6.
- H5: prediction plus entropy coding gains under 1.3× over fixed-rate int8.
- H6: executed two-stage time matches the sum of its parts.

The author's wide-window idea (unanimous). It is sound but weaker than it sounds as a quality claim. With one embedding scoring both stages, widening converges on brute-force top-K; the index is out of scope, so no baseline window exists; relevance needs judged queries; Quinn et al. and Das et al. already publish the strong form. The team adopts it with window width as the independent variable: recall against width per bytes per vector, certified against empirical width, and the widest window inside a latency budget. The coordinator's certified window is VA-file and FEXIPRO prior art and survives only as a measurement. This partly answers "too simple"; it does not deliver multiple GPUs.

Experiments. First, offline on the laptop with the real 1M embeddings: error against the bound, window widths, recall for 16-, 8-, 4- and 1-bit codes, entropy, and lossless and SZ comparators. Then two sbatch jobs: C0 for calibration and probes, C1 for the sweep run twice in randomized order. The sweep is synthetic, N from 10^2 to 10^6, device-resident as the headline scope.

Arms and controls. FP64 oracle; `cpu_simd_omp` in FP32 and int8 as the only denominator, with a thread sweep; the 6×256 design as the ablation rung; `gpu_warp` in FP32 and int8, plus FP16 if it costs at most 0.25 author hours; a two-stage pipeline with host selection. Three members execute that pipeline and print the composed sum beside it; LIT voted for composed timing only. `gpu_serial` is no longer a hypothesis, cuBLAS gets a link probe, and pgvector is cut.

Data reduction. The Week 5 SZ quantizer at 8 bits (Δ = 2ε, per-dimension centre, scored in the compressed domain), a user-set ε swept offline, exceptions in a host side list, then exact FP32 rescoring. int8 holds the certified role if H4 passes; otherwise FP16 does.

Statistics. At least 30 repetitions, median with an order-statistic 95% interval, launch batching at small N, no fitted constants, core placement logged.

Course coverage. Week 1: capacity table. Week 2: the 6×256 arm. Week 3: `gpu_warp` and a three-rung table. Week 4: OpenMP. Week 5: the full compression pipeline.

Paper. IEEEtran, six pages, course section order, a hypothesis–prediction–verdict table, about 15 references, an AI-written draft disclosed in the Acknowledgment and cited. Pending results stay as empty axes.

Plan. The cut line is 20 author hours. Offline verdict by 10-08, C0 by 10-09, C1 by 10-12, text freeze 10-16. The minimum viable paper is the offline study, calibration and model lines.

Further ideas.
- Four-GPU shard scan: first stretch item; all four.
- Bound-driven multi-GPU top-K with MPI: final; IEEE, LIT, COURSE.
- `__dp4a` scan: withdrawn by IEEE; FEAS keeps it conditional.
- 1-bit `__popc` scan: LIT only.
- SZ-compressor link break-even: FEAS only; final.

Biggest risks. The only window evidence is LIT's 4,000-row pilot, which does not transfer to 10^6; if H4 fails, the paper reads as "int8 is 4× faster". The instructor named multiple GPUs. Contingency is two hours. There is no written instructor ruling on AI-written code.

### Critical Files for Implementation
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/tiran_project/cuda_vector_similarity_benchmark_spec_final.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/CLAUDE.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/course_slides/course_knowledge_base.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/docs/jarvis/09_verified_environment.md
- /Users/tirandagan/dev/stevens/cs.801c.hpc/ai_docs/tasks/001_batched_query_impact_analysis.md

## Concessions

- IEEE conceded to LIT and FEAS (Rounds 2 to 3) that precision reduction cannot create a streamed crossover at Q = 1, because a DRAM-bound CPU reading the same format cancels the bytes-per-element term. H2 became the null hypothesis.
- IEEE conceded to FEAS, LIT and COURSE (Rounds 2 to 3) the tiled arm, the Q sweep and the above-ridge half of its H1: FEAS priced them at 25 to 35 hours and the Task 001 ridge was computed for an A100.
- IEEE conceded to COURSE (Round 3) that a negative result testing only the previous-value predictor is not credible to an FZ-GPU author. The offline study gained per-dimension-mean predictors, autocorrelation on both axes, bitshuffle plus zstd, and SZ3/SZx if they build.
- IEEE conceded (Round 3) that 'publishable' is not a midterm goal, and that its 'the author writes every sentence' is overridden by the author's own decision.
- IEEE conceded in Round 4: it withdrew __dp4a in exchange for the timed FP16 kernel; gave up 'composed only' for the two-stage arm; conceded 'report the exception rate only' to COURSE's side list, because a user-set ε would otherwise break the certificate; conceded a range-fitted ε to COURSE's user-set ε; and accepted 'first stretch item' as meeting its multi-GPU dissent.
- LIT conceded to FEAS and COURSE (Round 2) a Q = 1 midterm, and reversed its Round 1 'do not touch SZ' because the grader is SZx's first author.
- LIT conceded to IEEE and FEAS (Round 3) that Wilkinson et al. already cover the FP32 offload result, so it is labelled replication; that it has no evidence a multi-threaded AVX-512 dot product is compute-bound; and that 'SZ on embeddings: not found' was wrong (Xiao, Table 2).
- LIT conceded to COURSE (Round 3) that prefix truncation is not a compression transform; it moves to the workload description.
- LIT withdrew in Round 4, on its own pilot, its dissent that int8 is wrong for a certified claim, along with the hypotheses 'W_cert at least 10× W_prob' and 'the certified optimum is FP16'. It declared its own 'send exception candidates to rescoring' rule dead (it would rescore 6 to 44% of the corpus), accepted COURSE's side list, and gave up the executed two-stage arm with r and W sweeps.
- COURSE conceded to IEEE, LIT and FEAS (Rounds 2 to 3) that the GPU-serial 'decomposition, not hardware' claim cannot be falsified. It becomes at most one ablation row and is the first item cut.
- COURSE conceded to FEAS (Round 2) that gpu_warp is needed, because testing the 32/b prediction on the 6×256 kernel would be confounded by barrier overhead; it moved cpu_simd_omp into the core; and it conceded to IEEE and LIT that median-only statistics are not enough.
- COURSE conceded to IEEE and LIT (Round 3) that 'a host-side control is enough' was wrong for this grader, so SZ3/SZx ratios at matched ε must be printed; and that it has no evidence a per-dimension-mean predictor lowers entropy.
- COURSE conceded in Round 4: it withdrew its registered ≥1.5× two-stage prediction in favour of a break-even N*; gave up the real 1M set on the device and a GPU ε sweep; and withdrew its Round 2 fallback in favour of FEAS's.
- FEAS conceded to IEEE, LIT and COURSE (Round 3) that its 45 to 55 hours were total person-hours, not author hours; conceded to IEEE that the device-resident scope is free from per-phase timings and becomes the headline; accepted IEEE's condition on placeholders (model lines only from constants calibrated in the C0 binary); conceded to COURSE that the offline ε sweep belongs in the core; and conceded that 'narrower elements create the crossover' was wrong.
- FEAS conceded in Round 4: it retracted 'host selection would dominate the scan'; withdrew its clip-and-widen per-candidate bound in favour of COURSE's side list; withdrew 'int8 retains about 99%' (Qdrant's figures are for other datasets); gave up 'composed only'; and withdrew its M9 dissent on AI-written code on the strength of the author's recorded statement.
- All four dropped pgvector, the BEIR/nDCG quality half and N = 10^7 from the midterm, and all four dropped 'certified window' as a novelty claim after reading the VA-file and FEXIPRO papers.

## Questions nobody answered adequately

- Does a single-GPU midterm with a capacity table satisfy the instructor's 'appropriate scale', or must a four-GPU run appear on 10-20? (IEEE to COURSE. COURSE: the course documents cannot answer it.)
- Does disclosure cure the syllabus sentences 'cannot share solutions or code in either direction' and 'may not submit any work generated by an AI program as your own' for AI-written kernels? Only the instructor can answer; the record holds the author's statement, not the instructor's.
- What does host selection of the K-th coarse score cost at N = 10^6? No measurement exists (estimates run from 0.1 to 1 ms); C0 is meant to measure it.
- What is the two-stage gain? The three estimates conflict: IEEE puts break-even at W of about 2×10^3; COURSE withdrew ≥1.5× and gives a break-even N* between 1.2×10^5 and 1.4×10^6; FEAS predicts 1.5 to 2.7× at N = 10^6 and calls ≥1.5× a fair prediction. All are derivations from smoke-test constants.
- What are the score-tail slope and W_cert at N = 10^6? The only data is LIT's pilot at N = 3,850, which LIT itself says does not transfer. H4 and the certified-format switch depend on it.
- Does GAIPS (SIGIR 2021) already run bound-based pruning with exact verification on a GPU? Its content is UNVERIFIED (search summary only; ACM returned 403).
- Does cuBLAS SGEMV run at the bandwidth bound on an N × 1,536 shape, and does it link on JARVIS? No evidence either way.
- Do SZ3 and SZx build on the laptop within 30 to 60 minutes? Untested.
- Does the CPU stay DRAM-bound when reading int8? FEAS's decode estimate (about 37 GB/s of int8 bytes per core) is unverified until C0.
- Does numactl binding to GPU-local cores work on JARVIS? The environment note marks it 'verify', and both smoke jobs got cores split across sockets.
- Which falsification thresholds apply? The int8 ratio (3.4, 3.0 or 2.5), the model tolerance (15% or 20%) and the executed-versus-composed tolerance (15% or 20%) were never put to a vote.
- Which rule picks the single ε the GPU runs, and is the primary code global or per-dimension in bin width? IEEE's and COURSE's rules differ, LIT votes per-dimension scale, and FEAS's 'the kernel need not know' arrived in the last round without a reply.
- Is talk preparation inside the 20 hours? The tables split two to two, and only FEAS re-costed after Round 4.
- IEEE's Round 4 rule (if the instructor requires multiple GPUs, the four-GPU run displaces the 6×256 sweep) received no response.
- Is one real-100k confirmation run on the device core (COURSE), a stretch item (FEAS) or deferred to the final (IEEE)?
- Moderator's observation: COURSE's absolute-bound presentation of FP16 requires every component below 0.125, but LIT's pilot reports a largest component of 7.13 standard deviations, about 0.18. Neither member saw the other's number.
- Moderator's observation: FEAS predicts a break-even thread count of 4 to 6 but reduced the thread sweep to {1, 4, 16}, which can only bracket it between 4 and 16.
- Citations still unconfirmed at source: the Das et al. body details (H200, K = 1,000, r = 8, M = 8,000 were read through a summariser; IEEE found them absent from the abstract); the ZCCL journal venue; Kuffo et al., cited by COURSE with no identifier; and the two SZ pointwise-relative papers (Di et al., DOI 10.1109/TPDS.2018.2859932; Liang et al., DOI 10.1109/CLUSTER.2018.00036), both confirmed by search only.
- The per-section page budget and a final figure list were not restated after Round 1, and the 'agreed core' and 'leading resolution' texts that the Round 4 ballots cite were not in the material given to the moderator.

## Questions for the author

- Memory: your request 'update your memory accordingly' was NOT carried out. The moderator role is read-only with no write tool, and no plan file was written. I checked the memory folder: midterm-paper-decisions-2026-10.md already holds the 20-hour budget, the AI-draft decision, the instructor's feedback, your wide-window idea and the instructor's research; research-objective-expansion-2026-09.md already carries the 2026-10-04 re-opening note. Not recorded anywhere yet (a search for VA-file, FEXIPRO and float64 finds nothing): (a) the 'certified window' is VA-file, FEXIPRO, Xiang et al. and RaBitQ prior art and must not be claimed as new; (b) the dataset's embedding column is float64 (9.55 GB download, 12.87 GB decoded); (c) the laptop has 24 GB RAM and its python3 lacks numpy, pyarrow and zstandard; (d) LIT's 4,000-row pilot table, labelled as a pilot; (e) Extended RaBitQ already reports recall against bits on OpenAI-1536 embeddings; (f) the lecture teaches only the absolute SZ bound; (g) this tally, stored as the team's recommendation pending your approval, not as your decision. The main session has to write these.
- Is the roughly 3 hours of talk preparation inside your 20 hours or on top of them? If inside, the plan has no contingency and about 1 more hour must be cut in advance.
- Will you ask the instructor on 2026-10-06 whether one GPU with N up to 10^6 or 3×10^6, a capacity table and a concrete multi-GPU design for the final meets 'appropriate scale', or whether a multi-GPU run must appear at the midterm?
- Will you get the instructor's written confirmation that an AI-written, disclosed draft and AI-written, disclosed code are acceptable? IEEE and COURSE recommend it (COURSE: a three-line notice before 10-06); your recorded position is 'AI-assisted code is fine'.
- Will you ask the instructor whether a fixed-rate SZ-style quantizer scored in the compressed domain counts as the required data reduction, or whether a lecture compressor must run on the transferred data?
- Do you approve replacing spec v1 and the 2026-09-29 expansion with this scope? CLAUDE.md calls the design 'fixed by spec, not open for redesign' and requires identical compile flags; the fair CPU arm needs -march=sapphirerapids and -fopenmp.
- Do you approve a local Python environment (uv with numpy, pyarrow, zstandard), the 9.55 GB dataset download and, time permitting, building SZ3 and SZx on your laptop for the offline study?
- Before C1, fix one value for each unreconciled threshold: the int8 ratio that refutes H1 (3.4, 3.0 or 2.5); the model tolerance (15% or 20%); the executed-versus-composed tolerance; the side-list cap or other rule that picks the GPU's single ε; and global or per-dimension bin width as the primary code.
- Do you pre-authorise the four-GPU stretch run (about 2 author hours and a separate job), and do you accept IEEE's rule that it displaces the 6×256 sweep if the instructor requires multiple GPUs?
- Is one real-100k confirmation run on the device part of the core (COURSE) or a stretch item (FEAS)?
- Do you accept the team's unanimous view that the midterm is a course paper and that 'publishable at an IEEE venue' waits for the final's multi-GPU results?
- Do you accept dropping unqualified 're-ranking' from the title in favour of 'exact search over a shard', and dropping relevance claims from the midterm?
- Which model and version string goes in the Acknowledgment and the reference, and can you stand behind each sentence of the proposed statement (you approved the design, ran all experiments, checked every number)?
- Will any of the five grace days be spent on the midterm report? COURSE recommends holding them in reserve.
- The claude.ai Runway connectors need authorising in your claude.ai connector settings and are unavailable until then. Nothing in this debate needed them.
