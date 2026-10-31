# Pre-submission shortlist (Task 012, Phase 1) — DRAFT

**Date:** 2026-10-30, about 08:30 EDT. **Read:** pages 1–2 of the build of 30 Oct (title, abstract,
index terms, Introduction A–D, Fig. 1) and the passages they point to. **Status:** items 1–7 applied; items 9–12 added after the venue evidence (`venue_evidence.md`)
came in at about 10:00 EDT.
**Backup of the paper before any of these edits:** `docs/paper/ieee/backup/2026-10-30_pre-shortlist/`.

Each item: criterion, the problem, proposed text, the effect on the page count. The paper has
almost no room on page 10, so items 4–6 (new references, about 3 lines each) are paid for by
item 7. Items that use `\result{}` keys are re-checked after the C4 cut at 12:00 EDT.

**If time is short, do them in this order: 1, 4, 2, 6, 5, 7, 3.**

---

### 1. Abstract — clarity and soundness (major) — **APPLIED 2026-10-30** (author: "perfect"; still 10 pages)

Problems in the current text (the author's edit of 29 Oct): "neighbourhood of 40" is efSearch,
the search effort (the neighbor count is M = 16, §II-A); 41.1% is build A's default-effort miss
share, which §V-A labels an observation with no registered verdict because H8 (a) was voided
(Task 010 §2's conditions), and build B (41.5%) is not shown; "outperformed CPU only (as high as
16.4x)" quotes the ratio against HNSW's most accurate setting, not against a CPU scan, and it is
one comparison, not a maximum; the index's hardware (one CPU core) is not stated; "miinimal";
the last sentence does not parse.

Proposed (keeps the author's RAG opening and "quantization", restores registered numbers, adds
the hardware and the GPU-against-CPU number the author seems to want):

```latex
Graph indexes trade exactness for speed in retrieval-augmented generation (RAG). We built an
exact query for a graphics processing unit (GPU) on error-bounded data reduction. Eight-bit
quantization cuts the bytes scanned fourfold and bounds each coarse score's error
deterministically, so the rows rescored exactly provably contain the true top ten. On one
million real text embeddings, with the codes preloaded in GPU memory, the query returned the
exact top ten for \result{real.res.exactq} of \result{real.queries} queries in a median of
\result{cmp.tgpu.ms}~ms, \result{rows.cpu.over.query.n1e6} times faster than an exact 8-bit scan
on 16 CPU threads. A FAISS hierarchical navigable small world (HNSW) graph built at pgvector's
defaults and timed on one CPU core got at least \result{cmp.faster.missshare} of the queries
wrong at every setting faster than our query, and its most accurate setting still missed on
\result{cmp.h14b.missshare} at \result{cmp.h14b.ratio} times our time. Re-ranking cannot recover
neighbors an index never visits, so a graph index cannot guarantee the exact top ten however its
output is re-ranked. A scan that scores every row can, and error-bounded 8-bit codes make that
scan affordable on a GPU.
```

Closing sentences revised on the author's comment (2026-10-30): the old last sentence left the
implication unstated. The new ending states it without claiming exactness as ours: a full `fp32`
scan is exact too, and so was IVF when it scanned every list (§V-F, `cmp.np1000.ratio` times our
time), so the contribution named is the cost of the scan, not its exactness (`CLAUDE.md`, "Say
what the sources say"). It also avoids "only", which exact tree indexes with pruning bounds would
contradict in principle.

Note on the 14×: `rows.cpu.over.query.n1e6` is on synthetic data at 10^6 rows, against a host
scan that does not pick a top ten (§V-E). If that is too much qualification for an abstract, drop
the clause. If the author wants the 41% kept, the only form that meets Task 010 §2 is both builds
as observations with a pointer, e.g. "at its default search effort it missed on about 41% of the
queries in two builds (Section V-A)"; not recommended, because the abstract then quotes a
number whose registered test was voided. Page effect: about +1 line.

**Later on 2026-10-30 (author's request):** a takeaway sentence for RAG was added to the abstract
("its retrieval step can return the exact top ten for every query, with no misses, faster than the
index can approach that accuracy"), and the abstract was tightened to stay at 17 lines and 10 pages.
The source is the authority; this block's wording above is superseded.

### 2. Contribution 1 states no hardware — soundness (major) — **APPLIED 2026-10-30**

"An exact query that beats the index at its own trade" compares an H100 GPU with HNSW on one CPU
thread (Table II, "One core of an H100 SXM node, one thread"). A GPU-systems reviewer will read
it as a GPU-against-one-core claim. Proposed first sentence of item 1:

```latex
\item An exact query on the GPU, set against a graph index on one CPU core. With the codes ...
```

Page effect: 0 lines.

### 3. Fit signal before page 2's second column — fit (minor, free) — **APPLIED 2026-10-30**

A compression reviewer reads a full column on RAG and HNSW before "error-bounded data reduction"
appears (Approach, page 2). Proposed: `\subsection{Approach: Error-Bounded Data Reduction}`.
Page effect: 0 lines if the heading stays on one line. (Reordering the contributions so the two
reduction results come first would be a stronger signal but reverses the author's direction to
lead with the index result, Task 010 §2; not proposed.)

### 4. H5 replicates an uncited result — novelty (reject risk with a reviewer who knows it) — **APPLIED 2026-10-30** (§V-C, after "rather than to this corpus"; wording: "on another collection of dense retrieval vectors")

§V-C's 6.17 bits per element and 1.30× entropy gain are the numbers Mackenzie and Moffat report
for 256 uniform bins on dense retrieval vectors (SIGIR-AP 2023, doi:10.1145/3624918.3625316,
Table 3; `related_work.md` §9). Proposed, after the sentence giving the gain:

```latex
Mackenzie and Moffat measured the same 6.17 bits for 256 uniform bins on dense retrieval
vectors~\cite{mackenzie2023}.
```

Verified 2026-10-30: `mackenzie2023lossy`, VERIFIED [F] (`related_work.md` §13); BibTeX in `refs.bib`, not yet cited.
Page effect: about +4 lines (1 text, 3 reference).

### 5. "Arithmetic on quantized codes" is asserted without a citation — novelty (major) — **APPLIED 2026-10-30** (SZOps only: "…arithmetic on quantized codes, SZ's included")

Introduction C: "Filter and refine with a bound is decades old [10], [11], and so is arithmetic
on quantized codes." Proposed: cite SZOps (SC24 workshops, doi:10.1109/SCW63240.2024.00042),
computation on SZ codes from this workshop's own community; PackKV (IPDPS 2026) optional.
Verified 2026-10-30: `agarwal2024szops`, VERIFIED [A], citable for operations on SZ's quantized
data (not for inner products or ranking); BibTeX in `refs.bib`, not yet cited. Page effect: about +3 lines per reference.

### 6. cuSZ is not cited — fit and novelty (major at this venue) — **APPLIED 2026-10-30**

A GPU-plus-SZ paper at a workshop chaired by cuSZ's first author cites FZ-GPU but not cuSZ.
Proposed, §II-B: "cuSZ~\cite{tian2020cusz} and FZ-GPU~\cite{zhang2023fzgpu} run quantization and
encoding on the GPU". Verified 2026-10-30: `tian2020cusz`, VERIFIED [M], citable for existence and topic; BibTeX in
`refs.bib`, not yet cited. Page effect: about +3 lines.

### 7. Shorter captions for Figs. 6 and 7 — clarity (author's rule), and it pays for 4–6 — **APPLIED 2026-10-30** (freed less than estimated; see the note below)

Fig. 6 (`fig:rows`, 74 words) and Fig. 7 (`fig:gpuindex`, 107 words). Proposed captions:

```latex
% Fig. 6
\caption{Median time per query against the number of rows, all measured, none fitted. Scans
and the device pipeline use synthetic data; HNSW is marked with its share of queries that miss.}
% Fig. 7
\caption{Share of queries with a wrong top 10 against median time per query on the
\result{real.queries} real queries, with the settings that matter below the chart.}
```

Moved into the body: for Fig. 6 (§V-E, after "Fig. 6 shows how the terms … scale"), the batch of
100 launches at $N \le 10^4$ and the crossover band; for Fig. 7 (§V-F, after its first sentence),
the orange line, the red and grey areas, the cold point, the PCIe variant's order effect and the
host-selection pipeline left undrawn. The hardware sentence is already in §V-F. Page effect:
estimated −6 to −9 lines net; the build decides.

### 8. Repository link — reproducibility (reminder, not text)

Reviewers are single-blind and may open the link in §IV "Availability", which pointed to a
private repository on 28 Oct. The decision and steps are in Task 010 Phase 5.

### 9. Conflict of interest to declare — submission form (reminder, not text) — **CONFIRMED**

The IWBDR-6 site lists "Xiaodong Yu, Stevens Institute of Technology" on the program committee
(checked 2026-10-30); the paper's third author is Xiaodong Yu of Stevens, and he co-chaired
IWBDR-5's program (`venue_evidence.md` §2–3). He also co-authored FZ-GPU with chair Jiannan Tian.
Declare the conflict when submitting so that he does not review the paper. He is also the person
best placed to confirm the deadline (item 10) and to read page 1 (Phase 2).

### 10. The deadline is ambiguous — submission (decision, not text)

The workshop site says 30 Oct 2026; the CyberChair submission page for IWBDR-6 says "Until Nov 6,
2026, 11.59pm *Anywhere on Earth (AoE)*" (both read 2026-10-30). Safest: submit by 30 Oct AoE
regardless, ask the chairs (or item 9's co-author) which date holds, and if 6 Nov holds, use the
week to run Phase 3 and update the PDF in CyberChair before it closes.

### 11. The certificate is a quantity-of-interest guarantee, and the paper does not say so — fit (major for this committee)

Twelve of fifteen PC members work on error-bounded compression, and the QoI-preserving paper
(`jiao2022qoi`, VERIFIED [F], already in `refs.bib`, uncited) is by PC members Jiao, Guo, Zhao and
Tao with chair Tian and steering member Di. `related_work.md` (lines 44 and 78) already proposed the
framing. Proposed, after "We treat the reduced copy as error-bounded data reduction." in §I-C:

```latex
The top-$K$ set is the quantity of interest the bound must preserve, in the sense
of~\cite{jiao2022qoi}, but it is restored by rescoring rather than by a tighter $\varepsilon$.
```

Page effect: about +5 lines (2 text, 3 reference).

### 12. EmbdC, a steering member's error-bounded compression of embeddings, is not cited — novelty (major for this committee)

Jiang, Yang, Liu, Di, Jin, "EmbdC: Error-Bounded Lossy Video Embedding Compression for On-Device
LLM Inference," DCC 2026, p. 441, doi:10.1109/dcc66757.2026.00068 (Crossref record opened
2026-10-30; [M], so cite for topic only). Proposed, §II-B after the GPU compressors:

```latex
Error-bounded compression has also been applied to embeddings, for on-device LLM
inference~\cite{jiang2026embdc}.
```

Page effect: about +4 lines. Items 11 and 12 need about 9 lines; page 10 is full, so they need the
two unused allowances (tighten our own added text, shrink Fig. 7) and the author's approval.

---

### Applied on 2026-10-30: what it took to stay at 10 pages

Items 2, 3 and 7 kept 10 pages; item 4 then overflowed by 4 lines. The author allowed, in order:
tightening our own added text, shrinking Fig. 7, merging the two AI references, dropping item 5,
and asked that the AI text be minimal. The AI statement was shortened to IEEE's three elements
(systems, sections, level) with one reference naming both models; that alone brought the paper
back to 10 pages, and items 6 and 5 then fitted without any other cut. Page 10 is full, so a
longer number at the C4 cut could overflow again; the unused allowances (tighten our text, shrink
Fig. 7) are the first remedies.

**Not on this list, for the register:** VA+-file and EAHR beside the "to our knowledge" claim
(its GPU scope already holds, and there is no room); comparison with a GPU index such as CAGRA;
a second corpus or embedding model; scalar quantization with rescoring as standard practice in
vector databases (§II-C's "same shape, adds a certificate" answers it in part).
