# Task 010 – Build the IWBDR-6 IEEE workshop paper

**Complexity:** 🟡 STANDARD, documents only (sections 1, 2, 4, 6, 11 of `task_template.md`). The code, kernel, memory, CLI and CSV sections do not apply: nothing under `src/`, `include/`, `analysis/` or `results/` changes.
**Created:** 2026-10-27
**Status:** In progress (Phases 1 and 2 drafted, 2026-10-28). The author said on 28 Oct: "start drafting the IEEE paper now in docs/paper/ieee/ per Task 010 — use \result{} keys for every C3 and C4 number so they fill in when the runs land, lead with H8 (b), and keep within 10 pages including references", and then gave the story the paper tells (§2 "The author's story"). The draft builds at 9 pages with only C4 keys PENDING. Next: re-read §11 Phase 2's C4 paragraphs when C4 lands, then Phases 3 and 4. Earlier, on 27 Oct, the author had chosen to wait for the results before drafting. Task 008 Phase 3 is done, and the H8 departure is committed (`d085624`). C3 (1216040) is queued: on 28 Oct Slurm estimated the start at 29 Oct 12:45 EDT, before the 29 Oct 18:00 cutoff. Its fallback C3b (1216060) ran on the night of 27 Oct (files committed in `6916683`), and its numbers are preliminary: C3 replaces them if it completes by the cutoff (see §2 "Coordination"). **Device selection is now in this paper** (author to the other session, 2026-10-28: "DO NOT DEFER the GPU based selection"): job C4 measures the whole GPU query on the 1,000 real queries, under H11, H12 and H14, with a registered cut at 30 Oct 12:00 EDT (see §2 "Coordination"). The framing is the author's (see "Author's direction" at the top of §2). §2's options 1 and 2 are superseded, and the rest of this file is revised when drafting starts.
**Spec baseline:** `docs/spec/spec_v2.md` with `docs/spec/spec_v3_delta.md` (both at commit `6f9dcfd`). The paper describes spec v2 as built and measured.
**Roadmap phase:** roadmap not yet generated; follows Task 006
**Venue:** [IWBDR-6](https://mercury-hpg.github.io/IWBDR-6/), the 6th International Workshop on Big Data Reduction at IEEE BigData 2026. **Due 30 Oct 2026, Anywhere on Earth.** Chosen by the author on 2026-10-27, from the novelty search's venue list ([README §6](../research/2026-10-06_novelty_search/README.md)).
**Depends on:** Task 006 (the source paper, its `generated/results.tex` and figures). Task 005's jobs C0 to C2 (done: `results/2026-10-11_*` and `results/2026-10-15_*`). Task 008 Phase 3 for the H8 numbers (see §2, decision 2).
**Format sources:** IEEE's template, unmodified, in [`docs/paper/ieee/template/`](../paper/ieee/template/), including `IEEEtran_HOWTO.pdf`, the class manual. The rules used here are restated in §6 so that this file stands alone.

---

## 1. Task Overview

### Task Title

Build the IWBDR-6 IEEE workshop paper from the midterm paper on IEEE's conference template.

### Goal Statement

After this task, `docs/paper/ieee/` holds a full IWBDR-6 paper: 10 pages including references, built
from IEEE's conference template in plain conference mode. It meets the workshop's limits and IEEE
Xplore's PDF checklist. The text is ported from the midterm paper (`docs/paper/midterm/`) and
reframed for reviewers from the error-bounded compression community. The author revises it and
submits it through BigData's CyberChair before the deadline. The midterm paper itself is not
changed.

---

## 2. Strategic Analysis

### Author's direction (2026-10-27, supersedes decisions 1 and 2 below)

On framing, the author's words: "lead with the massive quality improvement over existing hnsw
standard methodologies and, assuming we get the performance gain we discussed - the tremendous
benefits of a gpu-first approach over traditional cpu approaches. leave room for benchmarking
using one of the benchmarks the agent 'EF search HNSW benchmark' identified". On the H8 numbers:
"we are writing a new paper for ieee ... reuse valid findings from the original paper and
incorporate new findings since."

How this is read here:
- **It is a new paper**, not a trimmed port. It reuses the midterm's findings that still hold and
  adds what has been found since: [`2026-10-27_hnsw_window_check/`](../research/2026-10-27_hnsw_window_check/)
  and [`2026-10-27_hnsw_benchmark_search/`](../research/2026-10-27_hnsw_benchmark_search/README.md).
- **Lead:** what HNSW at standard settings misses on our corpus (H8 and the window check), then
  the exact GPU scan against CPU approaches. That is C1's exact CPU scan, plus HNSW on the node's
  CPU at equal time per query, which comes from Task 009's job C3 ("the performance gain we
  discussed").
- **Slot:** an efSearch sweep under ANN-Benchmarks' protocol (one core, one query), on the
  `dbpedia-openai-1000k-angular` row set, which is our corpus. This is Task 009's output.
- **Data reduction stays as the mechanism.** The error-bounded code and the certified window are
  how the exact scan reads fewer bytes, and they make the paper fit IWBDR-6's topics.
- **Wording:** "massive" and "tremendous" are the author's intent, not paper wording. The paper
  states measured numbers and does not claim exactness as new (CLAUDE.md "Say what the sources
  say").

### Coordination with the session that drives Tasks 008, 009 and 011 (2026-10-27)

That session ("HNSW vs. 8bit") owns Tasks 008 Phase 3, 009 and 011. The author approves them
there, and a relay from this session does not count. This task does not
touch those task files, `docs/spec/`, `results/`, `jobs/`, `src/`, `include/` or the `analysis/`
modules they change. That session messages this one as each key or figure lands.

The author's decisions there, relayed on 27 Oct: Task 008 Phase 3 proceeds. Task 009 takes option A
(one `gpu-h100sxm` core), with the wider efSearch grid and IVF timing. Its prediction was committed
in `d085624`, and job C3 was submitted on 27 Oct at 22:46 as 1216040. On 28 Oct the author told
that session "DO NOT DEFER the GPU based selection", so Task 011's fast path puts selection on the
GPU before 30 Oct (spec v4 C16, C17 in `eb00091`; H11, H12, H14 committed in `613dab2` before
job C4; code in `aba9733`).

**Job C4 and its predictions** (`midterm_predictions.md` §4, and §9 2026-10-28 for which run
judges). C4 measures the whole query (query in, top 10 out) of the GPU pipeline on the same 1,000
real queries HNSW answered, and checks every answer against the FP64 oracle. It is submitted
twice: 1216260 (whole node) and 1216261 (one GPU, 16 cores of a node others may share). Either may
land on an H100 SXM or an H100 NVL, and every number names its GPU.
- H11: device selection at most 0.1 ms; whole query at most 1.2 × the 8-bit scan; the host-selection
  pipeline (11.22 ms) at least 8 × slower. Synthetic inputs, N = 10^6.
- H12: the exact top 10 for every real query in every repetition, in each of the three device arms.
- H14: at the GPU's whole-query time, at least 10% of HNSW's answers are wrong (the largest efSearch
  not slower than the GPU), and HNSW at efSearch 5,120 is at least 10 × slower. One H100 against one
  CPU core, and the paper says so. HNSW times come from C3 (or C3b), not from C4.
- **Which run judges:** the timing clauses use the whole-node run if it completes by 30 Oct 12:00
  EDT, otherwise the 1-GPU run, labelled with its sharing and GPU model. H12 is judged on every run
  that completes.
- **Cut rule:** if neither C4 run completes by 30 Oct 12:00 EDT, H11, H12 and H14 are "not tested",
  the paper reports the quality result only, names device selection as work in progress, and gives
  no number. No estimate stands in.
- **Space:** one figure and one paragraph are kept for C4. No C4 time is quoted before its keys
  resolve, and the planning estimate (about 1 ms) never enters the paper. A run with any violation
  never judges.
- **Keys** (names fixed by `6a5c924`; the generator `analysis/make_results_tex.py` is the
  authority, PENDING until C4 lands):
  - `c4.{run, host, commit, place.s, cutoff.s}`;
  - the hardware record `hw.{gpu, cpu, partition, sms, l2.mib, peakbw.gbs, readbw.gbs,
    readbw.fp32.gbs, h2d.gbs, d2h.gbs, pcie.s, t0.us}`;
  - H11 on synthetic data: `sel.{host|res|pcie|topk|scan8|scan32}.{n1e5|n1e6|n3e6}`,
    `sel.speedup.{n}{,.lo,.hi}`, `sel.h11a{,.ms,.lo,.hi,.threshold}`, `sel.h11b{,.threshold}`,
    `sel.h11c{,.threshold}`;
  - H12 on real queries: `real.{rows, queries, reps}`, `real.{host|res|pcie|topk}.{ms, lo,
    hi, min, p99, fallbacks, wmax, wmed}` (the generator's names, checked 2026-10-28; the
    relayed list gave the time as `real.{tag}` alone), `real.{tag}.exactq`,
    `real.{tag}.unstable`, `real.speedup{,.lo,.hi}`,
    `real.h12{,.agree.s,.bound,.differing,.runs}`;
  - H14 against HNSW: `cmp.{host|res|pcie|topk}`, `cmp.tgpu.{ms,lo,hi}`,
    `cmp.h14a{,.ef,.ms,.missq,.missshare,.missshare.lo,.missshare.hi,.threshold}`,
    `cmp.h14b{,.ef,.hnsw.ms,.missshare,.threshold}`, `cmp.ivf.{missshare,np}`.
- **Figures:** `results-5-gpu-vs-index.pdf` and `results-6-phases.pdf`, drawn only once C4 exists.
  The draft uses results-5 (Fig. 7) and leaves results-6 out; there is room for it if wanted.

### The author's story (2026-10-28, given while the draft was being written)

The author's message, in short: frame the eye-opening results carefully, so the paper is not
caught in a mistake. While looking for GPU-first approaches to RAG retrieval, the author found
no widely adopted example, so set out to find the shortcomings of current approaches and build a
GPU-first one. Current approaches trade quality for speed, and testing shows a risk that the
selected candidates exclude strong matches. Give the midterm talk's example: the facts about a
company's operating income are retrieved, but not the note on a one-time reversal that changes
what the numbers mean. Mention use cases in the abstract and the conclusion: zero-omission
retrieval, and many questions asked of one large corpus, such as generating training data from a
store of verified facts. Leave that last thought open.

How the draft tells it, and where it had to be reworded to stay true:
- **pgvector does not use FAISS.** It has its own HNSW. The paper says "an HNSW index built with
  FAISS at pgvector's default parameter values" and states that pgvector itself was not tested
  (§II-A, §V-G).
- **The misses come from the graph search**, not from rounding. Rounding enters only the 8-bit
  scan, and the certificate absorbs it.
- **No measured lost fact.** H8 measures a top ten that differs from the exact one. The
  quarterly-report example (midterm talk, slide 4) is in the Introduction, labelled as invented,
  with the sentence "We did not measure which passages an index drops or what a dropped passage
  does to an answer." Relevance is listed as untested in §V-G.
- **GPU-first exact search exists** (FAISS on GPUs, [`johnson2021billion`], and the production
  pipeline of [`das2026gpuretrieval`]). The paper does not say none exists. It says what is
  unreported: a certified window from a deterministic bound on these embeddings, on a GPU with the
  selection on the device.
- **"100% accuracy"** is written as "the exact top ten for `\result{real.res.exactq}` of
  `\result{real.queries}` queries in every repetition", which the keys decide. The method is
  described as built from known parts.
- **Use cases** are in the abstract (one sentence), the Introduction and the Conclusion, each
  marked as untested.

### The author's four points (2026-10-28, after C4 landed)

1. **Like-for-like comparison.** §IV "Comparison" paragraph and Table I ("How Each Method Was Set
   Up and Scored", `tab:setup`, full width). Every method reads the same rows and queries and is
   scored by the same rule. Each knob was widened far past its default: efSearch K to 512K,
   nprobe to every list, and the GPU's window certified per query. The window-check finding goes
   in without numbers: FAISS's HNSW scores every visited vector exactly, so a rescored top W
   equals its own top ten. §V-F's last paragraph states the hardware is unequal.
2. **Benchmark.** The author chose "cite the protocol", not a harness-check run. ANN-Benchmarks
   was verified at source (`related_work.md` §12: [`aumuller2020annbenchmarks`] VERIFIED [F] §3.5,
   [`annbenchmarks2025repo`] VERIFIED [F] `datasets.py`), and the entries were added to
   `verified_refs.bib` and this paper's `refs.bib`. §IV now has a "Benchmark protocol" paragraph:
   a single CPU and thread, one query at a time, our own timing code, and the benchmark's DBpedia
   sets built from the original embedding of the same passages (identifier match: our check).
   The harness check (Katz's curve) stays a final-paper option.
3. **Overhead against N.** The author chose a time-against-rows chart with the measured CPU/GPU
   cutoff. The data put the cutoff the other way round from the author's first framing: below
   10^3 to 10^4 rows a 16-thread host scan beats the GPU, and HNSW was timed only at 10^6. The
   figure `results-8-time-vs-rows.pdf` and six `c1.*` keys were requested from the other session
   (spec in the message of 2026-10-28). Delivered the same evening (on disk, uncommitted):
   `c1.{cpu16,gpu}.{int8,fp32}(.res).{n1e2..n3e6}.ms`, run A, with `.a`/`.b` variants. The
   crossover lies between 10^3 and 10^4 in both runs and both formats. The figure is Fig. 6 on
   page 8. It replaces results-4, which is dropped
   (results-5 carries the index curves). Equation (4) in §III-C splits T(N, K) into terms, and
   §V-E reports each term at three N.
4. **Parameters.** K, the window multiple r = W_cert/K and the capacity C are named in §III-B,
   with C in §III-C. Equation (4) uses N, d, b, K and r. §V-B says to plan for about rK rows.
   §V-G names other K, other C and batched queries on the GPU as follow-up.

C4 landed on 2026-10-28 (job 1216260, H100 NVL on g002, before its cutoff). All 207 keys resolve,
and all verdicts hold. The text names the H100 NVL, and the second rescore pass is counted in
repetitions (30 of 30,000, one query). The other session confirmed that C3b judges H8 (c) and H14
unless C3 completes by 29 Oct 18:00 EDT. C3 was estimated for 30 Oct 07:00. Paper length after
these changes: 10 pages, with page 10 holding only the last eight references.

**The window rule (Task 011 WP-A, H10; the author asked for it in this paper, 2026-10-28).**
Offline on the laptop: 1,000 real queries, K = 1 to 100, at 10^4, 10^5 and 10^6 rows. H10 was
registered in `da45fdd`. The result is in `6a5c924` (per-query and summary CSVs in
`results/offline/window_rule_rows*`). Keys, defined without waiting for any job:
`rule.n1e{4,5,6}.k{1,2,5,10,20,50,100}.{ratio, ratiomax, wmed, wmax, model}` (median and worst
W_cert/K, the same in rows, the share within 2 × of the model), `rule.worst.k10.{ratio, rows, n}`,
`rule.cap.k10.{zero, p1}` (capacity for 0% and 1% fallback at 10^6, K = 10), `rule.cap.bound`
(the rule-of-three bound), `rule.queries`, `rule.h10a.{spread, k5.change, k20.change, k50.change,
verdict, verdict.s}` and `rule.h10b.{factor, threshold, share, verdict, verdict.s}`. Figure
`results-7-window-rule.pdf`. What the paper says, as relayed (the keys decide the numbers):
- H10 holds at 10^6. A typical query needs a certified window of about 3 × K rows, flat across K
  and corpus size.
- The per-query model W ≈ K·e^{2δλ} predicts the window within a factor of 2 for most queries.
- The hardest query needs about 9 to 14 × K, so a fixed buffer is a capacity, not a guarantee.
  The certificate keeps every answer exact, and a wider window only triggers a second rescore pass.
- **The plain reading goes into the text and caption**, because the author found the chart hard to
  read until it was explained:
  - The 8-bit scan is approximate, so every row within its error margin of the K-th best is rescored
    exactly.
  - x is the number of answers asked for; y is the rows rescored per answer.
  - Solid is the typical query (flat, near 3). Dashed is the hardest query (high at small K,
    falling as K grows). Dotted is the formula's prediction, lying on the typical line.
  - Takeaway: plan for about 3 × K, reserve about 10 × K, and the answer is exact either way.
  - Keep "guarantee" (the certificate) apart from "capacity" (the buffer size). The reserve only
    decides how often the second rescore pass runs.

**Space for the new results.** One figure and one paragraph for C4, one figure and one paragraph
for the window rule, beside C3's timing figure. Ten pages include the references, so the port
from the midterm cuts to make room.

Its timeline:

| Item | What it gives the paper | Expected | Risk |
|---|---|---|---|
| Task 008 Phase 3 (laptop) | Registered H8 accuracy at 10^6: the `ann.*` keys | **Done 27 Oct** | n/a |
| Task 009 job C3 (1216040) | HNSW time per query on one `gpu-h100sxm` core: `ann.time.*` keys and `results-4-index-time.pdf` | Queued; estimated start 29 Oct 12:45 EDT (as of 28 Oct evening); the other session regenerates the keys and messages this one | Medium (queue) |
| Task 009 job C3b (1216060) | The same timing on 16 cores of a shared node, no GPU (files of kind `c3b`) | **Ran 27 Oct night**, committed in `6916683`. Preliminary: never written into the paper as final | Fallback only |
| Task 011 WP-A (laptop) | Window-width rule over K and N, with its figure | 28 to 29 Oct | Feasible |
| Task 011 job C4 (1216260, 1216261) | Device selection and the whole GPU query on the real queries: H11, H12, H14, one figure, one paragraph | Estimated 28 Oct 22:00 (whole node) and 23:30 (1-GPU, `c4b`); cut at 30 Oct 12:00 EDT | Medium (queue) |

**H8 at 10^6 (Task 008 Phase 3, 2026-10-27, [`results/offline/VERDICT_H8.md`](../../results/offline/VERDICT_H8.md)):**
H8 (a) is **invalid**. Both builds miss on about 41% of queries at efSearch 40, but build B's mean
recall is 0.8974, below the registered 0.90 floor. H8 (b) **holds**: no efSearch on the grid is
exact, and 103 to 105 queries still miss at efSearch 640. The registered consequence of an invalid
(a) is "one sentence in its threats and no result paragraph". Any departure must be logged in
`midterm_predictions.md` §9 (owned by the other session) before text is written.

**The author's choice (2026-10-27): option 2, lead with what held.** The disclosed departure is in
predictions §9, and an "H8 observed at 10^6" block follows H8 in §4. Both were written by the
other session (Task 008 Phase 4) and committed by the author in `d085624` (2026-10-27 22:39), so
H8 text may now be written. Any H8 paragraph in this paper must meet these five conditions:
1. Say H8 (a) was registered and voided by its own registered recall floor, giving build B's
   recall `\result{ann.hnsw.replicate.recall}` (0.897) against `\result{ann.floor}` (0.90).
2. Report the re-examination: metric, parameters and row map as registered, no fault found.
3. Show both builds' miss shares as observed numbers, labelled as not a registered verdict.
4. State H8 (b) as registered: `\result{ann.h8b.verdict}` (Holds).
5. Never say (a) holds (`\result{ann.h8a.verdict}` is "Invalid").

Keys now in `docs/paper/midterm/generated/results.tex` (30 in all), among them:
`ann.hnsw.default.{recall, missq, missshare, missshare.lo, missshare.hi, worst, ndis, ndisfrac}`,
`ann.hnsw.replicate.{recall, missq, missshare, lo, hi}`, `ann.hnsw.max.{ef, recall, missq, ndis}`,
`ann.hnsw.r999.ef`, `ann.ivf.p1.{recall, missq, missshare, ndis}`, `ann.ivf.p32.{recall, ndis}`,
`ann.scan8.missq` (the 8-bit scan alone, before rescoring), `ann.floor`, and
`ann.h8a.verdict(.s)` / `ann.h8b.verdict(.s)`. The lead sentence is (b): at 16 times the default
effort (`\result{ann.hnsw.max.ef}`), `\result{ann.hnsw.max.missq}` of 1,000 queries still miss.

**Timing keys (H8 (c), names fixed by `6916683`; Task 009 Phase 5).** They are generated from
whichever run the registered rule names, so the paper uses `\result{}` keys only and never types a
timing number. C3b's preliminary values hold until C3 lands, then the keys are regenerated:
- `ann.time.run` (C3 or C3b), `ann.time.place.s` (a sentence end naming where it ran),
  `ann.time.host`, `ann.time.cpu`, `ann.time.null.us` (cost of the call itself).
- Per effort, `ann.time.ef<E>.{ms, lo, hi, p99, min, missq, passes}` for efSearch E in
  {10, 20, 40, 80, 120, 160, 200, 320, 400, 600, 640, 800, 1280, 2560, 5120}, and
  `ann.time.np<P>.{…}` for nprobe P in {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000}.
- H8 (c1), at the 8-bit pipeline's whole-query time (11.22 ms): `ann.time.pipe.{ref, threshold,
  ef, ms, missq, missshare, missshare.lo, missshare.hi}` and `ann.h8c1.verdict(.s)`.
- H8 (c2), at the FP32 scan's 2.016 ms (top 10 not timed): the same under `ann.time.scan` and
  `ann.h8c2`.
- Figure `results-4-index-time.pdf` (in the midterm's `figures/`): time per query (log) against
  the share of queries with a wrong top 10. HNSW and IVF are labelled "1 CPU core", and the H100
  8-bit whole query and the FP32 scan ("top 10 untimed") sit at zero. The x label has a second
  line naming the node ("Indexes: one core of [a shared] H100 node"). The caption rule below
  still applies.

Rules for quoting, agreed with that session:
- H8's registered numbers come only from Task 008 Phase 3. The window-check note is a one-build
  follow-up, and its laptop HNSW times are never paper numbers.
- GPU selection: quote only measured facts. At 10^6 the 8-bit pipeline takes 11.2 ms, of which host
  selection is 10.2 ms and the 8-bit scan kernel 0.82 ms. The FP32 scan takes 2.02 ms in the
  resident scope. Device selection is quoted only through C4's keys; if C4 misses the cut it is
  named as work in progress with no projected time.
- C1's GPU rows use synthetic data, and the top-10 pick is untimed. Any caption that puts them
  beside HNSW times says so. The GPU's exactness on real queries rests on validation, not on a
  timed real-query run.
- H8's tie tolerance (9.26e-5) and ANN-Benchmarks' recall (1e-3 in distance) are different
  definitions and are never mixed.
- The near-tie sentence is not ported. Misses spread evenly over ranks 1 to 10, and 103 of 974
  were the true #1.
- H8 (c) is judged on C3 if C3 completes by 29 Oct 18:00 EDT, otherwise on C3b (predictions §9,
  2026-10-27 22:50). Every C3b number says "16 cores of a shared `gpu-h100sxm` node, no GPU
  allocated", with a threats sentence on the neighbours' load. If neither lands, the paper says
  the index was not timed, as the midterm does.
- Any caption or sentence with index times names the run and where it ran
  (`\result{ann.time.run}`, `\result{ann.time.place.s}`) and says the GPU times are from job C1
  on the same node type.

### Decision 1: what the paper leads with

The midterm paper leads with a cost model (time follows bytes moved per link) and treats the 8-bit
code as one way to move fewer bytes. IWBDR-6's topics are "accuracy-guarantee data reduction" and
"mathematical methods with provable error bounds". Its steering committee (Sheng Di, Xin Liang)
and chairs come from the SZ line of work that our quantizer follows.

- **A. Lead with data reduction (recommended).** Title, abstract and introduction lead with the
  error-bounded 8-bit code and the guaranteed rescoring window: the bound held with zero
  violations on 10^6 real embeddings (H3), the window's width against code width (H4), and the
  gain from prediction and entropy coding (H5). The GPU sections become what the code buys on an
  H100: the int8 scan against FP32 (H1), two-stage composition (H6), and shards on four GPUs (H7).
  The streamed-scope result (H2) and calibration shrink to the space they need. This matches the
  venue's reviewers, and every number already exists.
- **B. Keep the midterm's framing.** Less rewriting, but the cost-model story is HPEC's or
  CCGrid's ground ([novelty README §6](../research/2026-10-06_novelty_search/README.md)), and a
  data-reduction workshop would read the compression as a side lever.

### Decision 2: the index-recall numbers (H8)

The midterm abstract and introduction quote H8: an HNSW index at common default settings returned
a wrong top ten for a large share of queries. Those keys are PENDING because Task 008 Phase 3, the
registered 10^6 run, has not run. Task 008 estimates it at under 30 minutes on the laptop.

- **A. Run Task 008 Phase 3 first, then keep one motivating paragraph and the abstract's sentence
  (recommended).** The run is pre-registered and laptop-only (Claude may run it), and the
  introduction's motivation rests on it. It needs the author's "proceed" in Task 008, a separate
  approval from this task's B. Fallback: if it has not finished by the end of 29 Oct, apply B.
- **B. Drop the paper's own H8 numbers** and motivate from the four VERIFIED papers on HNSW
  omissions ([`related_work.md` §11](../literature/related_work.md)). This is safe and costs no
  run, but the paper loses its own evidence.

### Decided here (no author decision needed)

- **Pipeline outputs are shared and text is copied.** `main.tex` reads `\input{../midterm/generated/results}`,
  and `\graphicspath` points at `../midterm/figures/`. One CSV gives one `results.tex`, which feeds
  both papers, as CLAUDE.md requires. The text, `macros.tex`, `refs.bib` and `bstctl.bib` are copied
  into `docs/paper/ieee/` because this paper's text diverges by design. If a data figure needs a
  different size for this paper, that is a change to `analysis/plot_paper.py` outside this task:
  raise it, do not hand-edit a figure.
- **Plain `\documentclass[conference]{IEEEtran}`, letter paper, not `compsoc`.** BigData's call
  says "IEEE Computer Society Proceedings Manuscript Formatting Guidelines", but its only link is
  IEEE's standard conference-template page. The HOWTO (§II-D2) says many Computer Society
  conferences use the traditional format. If the chairs say otherwise, it is a one-option switch.
- **The class's dash after "Abstract" and "Index Terms" is restored.** The author chose this on
  2026-10-27. The midterm's `macros.tex` §8 patch is not ported. The author's prose still has no
  dashes.
- **Code listings become figures.** The midterm floats `lstlisting` with `float=tb`. IEEE floats only
  figures and tables (HOWTO §X-B), so each listing goes inside `figure` with a `\caption`.
- **`plex-mono` and `\usepackage[T1]{fontenc}` are dropped.** IEEEtran manages the fonts (HOWTO
  App. D). Listings use the class's typewriter font. Check that underscores in listings still print.
- **The "missed neighbours were near-ties" sentence is not ported** (midterm `04_results.tex`
  l. 193). It misreads the shortfall column, which measures the substitute row
  ([`2026-10-27_hnsw_window_check/`](../research/2026-10-27_hnsw_window_check/)). The IEEE paper
  says only what that check supports.
- ~~Task 009 (HNSW timing on a JARVIS node) is not in this paper.~~ Superseded on 27 Oct by the
  author's direction and the coordination above: C14 was approved, H8 (c) committed and C3/C3b
  run, so the index times are in §V-F. Laptop HNSW times still never enter a paper.

---

## 4. Context & Problem Definition

### Problem Statement

The midterm paper is a course paper. It follows course rules that IEEE does not share (a
one-column reference list, which forces "et al." above three authors) and carries things IEEE
forbids or advises against: a patched class, a footnote in the abstract, seven index terms,
floating code listings, a `plex-mono` font swap, and PENDING keys. It also argues for a course
audience. IWBDR-6 needs the same evidence in IEEE form, inside 10 pages including references,
argued for data-reduction reviewers, in three days.

### Success Criteria

Each item is checked in Phase 3 with the command shown.

- [ ] `make pdf` in `docs/paper/ieee/` builds from clean. `pdfinfo exact_embedding_search_8bit_gpu.pdf` shows **10 pages or
      fewer** and page size **612 x 792 pts**. There is no appendix.
- [ ] The class is unmodified: no `\patchcmd` of an IEEEtran command, and no `geometry`, font,
      `hyperref` or spacing package (`grep -E 'patchcmd|geometry|hyperref|fontenc|plex' *.tex`
      returns nothing). `grep -c hyperref exact_embedding_search_8bit_gpu.fls` is 0, so the PDF has no links or bookmarks.
- [ ] `make check` reports 0 PENDING keys, and no red text remains.
- [ ] The abstract is one paragraph of 250 words or fewer, with no footnote, citation, math or
      abbreviation. There are 3 to 5 index terms.
- [ ] References use `IEEEtran.bst`, with every author named below six (`bstctl.bib`
      `CTLmax_names_forced_etal = "5"`).
- [ ] Every float is a `figure` or `table` with its `\label` after its `\caption`, placed `[t]`.
      Text refers to "Fig.~\ref{}", and equations as "(n)" via `\eqref`.
- [ ] `pdffonts exact_embedding_search_8bit_gpu.pdf` lists only Type 1 fonts, each embedded and subset.
- [ ] No template guidance text remains (`diff` against `template/`'s sample shows no shared
      prose).
- [ ] The Acknowledgment discloses AI use as IEEE requires: it names each AI system, says which
      sections it touched, and at what level. Every sentence is true at submission (§6).
- [ ] Claims are scoped per CLAUDE.md "Say what the sources say" and the novelty record's
      [wording fixes, §4](../research/2026-10-06_novelty_search/README.md). The voice matches the
      midterm's: first person, no dashes in prose, no notes to the author.
- [ ] Only VERIFIED references are cited, for what their read depth supports.

---

## 6. Requirements

### Venue and format rules

| Rule | Source |
|---|---|
| Full paper: at most 10 pages **including references**; no appendix | workshop page; BigData 2026 paper call |
| "single-spaced, 2-column pages in IEEE Xplore format", PDF | workshop page |
| Single-blind: names and affiliation stay on the paper | workshop page, BigData call |
| Submit through BigData's CyberChair, workshop entry "The 6th International Workshop on BigData Reduction" ([submission link](https://wi-lab.com/cyberchair/2026/bigdata26/scripts/submit.php?subarea=S58&undisplay_detail=1&wh=/cyberchair/2026/bigdata26/scripts/ws_submit.php)) | workshop page |
| Notification 13 Nov; camera-ready 20 Nov; one author registers and presents (virtual allowed) | workshop page (dates marked tentative) |
| Conference mode, 10 pt, letter; do not alter margins, fonts, spacing or the class | IEEE template page, sample `.tex`, HOWTO §II and App. D |
| Remove all template guidance text | IEEE template page |
| Title: no symbols, math, footnotes or subtitle; title case; avoid "new" and "novel" | sample `.tex`, HOWTO §IV-A, IEEE Author Center |
| Abstract: one paragraph, up to 250 words, self-contained (no abbreviations, footnotes, references or equations); 3 to 5 keywords | IEEE Author Center "Structure Your Paper", sample `.tex` |
| Author list: `\IEEEauthorblockN` / `\IEEEauthorblockA` (dept., organization, city, country, e-mail) | sample `.tex` |
| Figures: caption below, `[t]`, vector PDF, figure text at 8 pt, axis labels as words with units in parentheses. Tables: caption above, title case. Floats are figures or tables only | sample `.tex`, HOWTO §X |
| Citations `\cite{a,b}` with `cite.sty`; "[3]", not "Ref. [3]"; all authors below six | sample `.tex`, HOWTO §VII |
| Final PDF: fonts embedded, no links or bookmarks, no security, no timestamps or draft marks | IEEE Author Center "Meet IEEE Xplore Requirements" |
| AI content disclosed in the Acknowledgment, naming the system, the sections and the level | IEEE Author Center "Submission Policies" |

The full guides, with the measured column width (252 pt = 3.49 in), the IEEEeqnarray syntax and
the post-acceptance steps (eCF, copyright notice, PDF eXpress), are in the author's Claude memory
as `ieee-conference-latex-guide`, `ieee-conference-submission-requirements` and
`iwbdr6-submission-2026-10`.

### Page budget (20 columns including references)

The original targets (a port of the midterm's sections) are superseded by the new structure.
Measured on the draft of 2026-10-28: **9 pages, of which page 9 holds only the last six
references**, so about 1.7 pages are free. Seven figures (one a PENDING frame for results-5) and
two tables. Cut from the midterm to make room: the three code listings, the kernel and pipeline
concept figures, the platform, factors and calibration tables, the shard-scaling figure and
`gpu_tree`.

| Part | Contents |
|---|---|
| Title, abstract, index terms | Abstract 246 words once filled; 5 index terms |
| I. Introduction | HNSW omissions (verified papers), the invented quarterly-report example, H8 (b), the GPU-first question, data reduction, use cases, four contributions |
| II. Background and Related Work | Indexes and pgvector's defaults; SZ quantization with Fig. 1; filter and refine; GPU exact search |
| III. Method | Code and bound; certified window and the model (eq. 4, H10) with Fig. 2; the query on the GPU, host and device selection |
| IV. Experimental Setup | Data and tie rule; index (C3/C3b); GPU runs (C1, C4); statistics; validation; Table I, the predictions and verdicts |
| V. Results | A index misses (H8 a, b); B window (H3, H4, H10) with Fig. 3; C code width and SZ (H5) with Fig. 4 and Table II; D scan time (H1, H2, H7) with Fig. 5; E device selection (H6, H11, H12); F index at equal time (H8 c, H14) with Figs. 6 and 7; G threats |
| VI. Conclusion, Acknowledgment | Use cases left open; AI statement naming both systems |
| References | 28 entries, all names below six |

### Files

New, under `docs/paper/ieee/`: `main.tex` (renamed `exact_embedding_search_8bit_gpu.tex` on 2026-10-28), `macros.tex` (ported without the §8 patch, `plex-mono`
or T1), `sections/0N_*.tex`, `refs.bib` and `bstctl.bib` (copies; maximum set to 5), `Makefile`,
`latexmkrc` and `.gitignore` (same build as the midterm's), and `draft_YYYY-MM-DD.pdf` snapshots.
Outside it: the row for this task in Task 006 §0.1, and the rows in `docs/README.md`. Nothing
under `docs/paper/midterm/`, `analysis/`, `src/`, `include/` or `results/` changes.

### AI-use statement (must be true at submission)

The midterm's statement says Claude Fable 5.1 produced the first draft of Sections I to VI, the
code and the scripts. This paper's port and rewrite is done by Claude Opus 5.5 (2026-10-27). The
new statement names both systems, each with a `refs.bib` entry. It says which sections each one
drafted or rewrote and at what level, and keeps the author's role sentence. Phase 2 drafts it, and
the author approves it in Phase 5.

---

## 11. Implementation Plan

Timeline: Phases 1 to 4 by the end of 28 Oct, the author's revision on 29 Oct, submission on
30 Oct (AoE, so the evening of 30 Oct in New Jersey is still in time).

### Phase 1: Skeleton that builds (AI)

- [x] Create the files listed in §6 ✓ 2026-10-28: `docs/paper/ieee/{main.tex, macros.tex,
      refs.bib, bstctl.bib, Makefile, latexmkrc, .gitignore}` and `sections/01_introduction.tex`
      to `07_acknowledgment.tex`. The sections were written new from the midterm's text, not
      copied unchanged, because the structure changed (§6 "Page budget").
- [x] Wire in `../midterm/generated/results` ✓ 2026-10-28 (`main.tex`). Figures come through
      `\paperfig` in `macros.tex` with `\figdir` = `../midterm/figures`, so a missing figure
      draws a PENDING frame instead of failing.
- [x] Build ✓ 2026-10-28: `make pdf` builds, 9 pages, letter. Measured against §6 above.
- [x] Add this folder's files to `docs/README.md` (`### paper/ieee/`) ✓ 2026-10-28

### Phase 2: Port and reframe the text (AI)

- [x] H8 ✓ 2026-10-28: Task 008 Phase 3 keys are in `results.tex`. §V-A leads with (b) and
      meets the five conditions (`sections/05_results.tex`); the Introduction leads with (b).
- [x] Title and abstract, 5 index terms ✓ 2026-10-28 (`main.tex`). Title for the author to
      approve. Abstract 246 words with the C4 keys filled.
- [x] Introduction ✓ 2026-10-28, with the author's story (§2) and the contributions scoped per
      the novelty record (`sections/01_introduction.tex`)
- [x] Background and Related Work merged, Method, Setup, Results and Conclusion ✓ 2026-10-28,
      no appendix (`sections/02` to `06`)
- [x] Listings dropped rather than moved into figures, to make room ✓ 2026-10-28; the near-tie
      sentence not carried over
- [x] `bstctl.bib` maximum set to 5; reference list rebuilt ✓ 2026-10-28
- [x] AI-use statement drafted ✓ 2026-10-28 (`sections/07_acknowledgment.tex`). The author
      confirms in Phase 5 that "submitted cluster jobs on my instruction" and "checked the
      reported numbers against the raw data" are true.
- [ ] **When C4 lands, re-read the sentences its outcome decides**: the abstract's H12 and H14
      sentence, §V-E's second paragraph ("With no failure in ... the rule of three" is true only
      with zero failures), §V-F's second paragraph, Fig. 7's caption and the Conclusion. If the
      cut rule applies (no C4 run by 30 Oct 12:00 EDT), rewrite those as "not tested", name
      device selection as work in progress, and drop Fig. 7 and the abstract's C4 numbers.
      The other session checked on 28 Oct, on fixture files, that all 45 C4 keys the draft uses
      are written. Three cases leave some PENDING with real data:
      `cmp.h14a.{ef, missshare, missshare.lo, missshare.hi}` exist only if some efSearch's
      median is at or below the GPU's time. If none is, H14 (a) is "not tested" and the GPU was
      faster than HNSW at its lowest effort, so the abstract's "given the same time" sentence and
      §V-F's second paragraph must be rewritten for that case. `real.{res,pcie,topk}.{exactq,
      unstable}` come only from the run that judges. A C4 run that ends after the cutoff still
      fills the keys, with a generator WARNING, but H11, H12 and H14 are then "not tested" for
      this paper, whatever the keys print.
- [ ] When C3 lands, check that §V-F and Fig. 6 still read correctly (the keys change, the
      wording "IVF needed more time than HNSW for the same share of misses" is read off the
      figure, and the caption names the run through `ann.time.run`).

### Phase 3: Fit and compliance (AI)

- [ ] 10 pages or fewer, last-page columns balanced with `\IEEEtriggeratref{N}` (no `balance` or
      `flushend`)
- [ ] Every §4 success criterion checked with its command, results noted here
- [ ] Snapshot `draft_2026-10-DD.pdf`

### Phase 4: Review (AI)

- [ ] A fresh-context read of the built PDF against §4 and §6 by a subagent given the PDF, the
      guide rules and the IWBDR-6 topics, not this session's reasoning. Findings fixed or listed
      for the author.

### Phase 5: 👤 Revision and submission (author)

- [ ] 👤 Revise the text into your voice, and approve the title and the AI-use statement
      (both changed on 2026-10-30 under Task 012: title "Error-Bounded 8-Bit Codes for Certified
      Top-10 Embedding Search on a GPU"; AI statement cut to systems, sections and level, with one
      reference naming both models. Also declare in CyberChair any conflict with the chairs, see
      Task 012 `shortlist.md` item 9)
- [ ] 👤 Make the repository link work for reviewers. §IV "Availability." (p. 5) cites
      https://github.com/tirandagan/cs.801c.hpc, which was **private** on 2026-10-28. It also
      tracks the course's lecture decks (`docs/course/slides/`, 7 files, also in history), which
      are the instructor's material. Choose one of: make the repository public after dealing with
      the decks (history rewrite, or a fresh public repository); publish a separate public
      snapshot and change the URL; or say "available on request". Before submission, commit and
      push every results file the paper cites (the C4 CSV was untracked on 2026-10-28) and the
      paper itself.
- [ ] 👤 Submit the PDF on CyberChair under "The 6th International Workshop on BigData Reduction"
      before 30 Oct AoE. Claude never submits.
- [ ] 👤 After acceptance (13 Nov): sign the eCF; add the first-page copyright notice only if the
      camera-ready instructions ask for it; run PDF eXpress if invited; camera-ready by 20 Nov
