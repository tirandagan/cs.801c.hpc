# IWBDR-6 paper: what changed on 29–30 October, and what we learned about the committee

**To:** the co-authors. **From:** Tiran Dagan. **Date:** 30 October 2026.

The paper is now titled **"Error-Bounded 8-Bit Codes for Certified Top-10 Embedding Search on a
GPU."** It still builds at 10 pages. A copy of the paper as it stood before these edits is in
`docs/paper/ieee/backup/2026-10-30_pre-shortlist/`.

## Why we changed it: fit

IWBDR is a data-reduction workshop, and the earlier draft read like a vector-search paper. Its
title ended "Measured Against a Graph Index", page 1 opened with HNSW's misses, and error-bounded
reduction first appeared in the second column of page 2. A compression reviewer could have judged
it out of scope before reaching the method. The committee research below confirmed the risk:
nobody on this year's committee works on vector search.

The changes made for fit:

- **Title.** It now opens with "Error-Bounded", the community's own term, and drops the index
  comparison.
- **Introduction.** It now has four subsections: Motivation, Challenges, Approach and
  Contributions. The third is titled "Approach: Error-Bounded Data Reduction", so the reduction is
  named in a heading on page 2.
- **The community's own work is now cited.**
  - cuSZ, beside FZ-GPU, as GPU SZ compressors.
  - SZOps, for computing on SZ's quantized codes, which the paper had asserted without a source.
  - Mackenzie and Moffat (SIGIR-AP 2023), who measured the same 6.17 bits per value for entropy
    coding 8-bit codes on dense retrieval vectors that our H5 result reports. A reviewer who knew
    that paper would otherwise have seen our result as an uncited repeat.
- **"Certified" is now backed in the text.** Section III-A gives the margin the window actually
  uses. It adds the encoder's rounding and the rounding of the 32-bit scores, so the guarantee
  holds in floating point and not only in exact arithmetic.

Other changes, not about fit:

- **Abstract.** It is rewritten with the pre-registered numbers, and it says that the index was
  timed on one CPU core. It now ends by stating the implication: re-ranking cannot recover what an
  index never visits, so a graph index cannot guarantee the exact top ten. A scan that scores every
  row can, and the 8-bit codes make that scan affordable.
- **Contribution 1** states the hardware: a GPU query set against an index on one CPU core.
- **Captions** of Figs. 1, 6 and 7 are now one or two sentences, with their detail moved into the
  text.
- **AI-use statement** is cut to what IEEE requires: the systems, the sections and the level of
  use, with one reference.

## What we learned about the committee

All findings are from the workshop's pages and the members' published papers, read on 30 October
(`venue_evidence.md`, every claim with its URL).

- **This year's chairs.**
  - Jiannan Tian (Oakland University) is the program chair. He is cuSZ's first author and works on
    GPU error-bounded compression (SZ3, GPZ).
  - Daoce Wang (University of Nebraska Omaha) is the program co-chair. He works on in-situ and
    streaming compression (AMRIC, STZ).
  - The steering members are Sheng Di (Argonne) and Xin Liang (Oregon State).
- **Xiaodong's role.** Xiaodong co-chaired the program of IWBDR-5 last year, with Zhaorui Zhang.
  This year he is listed as a program committee member, not a chair. He co-authored FZ-GPU
  (HPDC 2023) with Jiannan Tian, Sheng Di and Xin Liang. The paper cites FZ-GPU and now cites cuSZ.
- **Committee mix.** The committee has 15 members:
  - 12 work on error-bounded compression;
  - 1 on GPU systems (Martin Burtscher);
  - 1 on AI/ML with compression (Zhaorui Zhang);
  - 1 on visualization;
  - none on vector search.
- **Review process.** No review form is published. Each paper gets at least three single-blind
  reviews, and the workshop plans to accept at least six papers. Last year six of ten accepted
  papers had no compression term in their titles, so in practice scope has been read loosely.
- **What their papers report.**
  - Compression ratio and rate-distortion against SZ and ZFP.
  - Maximum point-wise error, as evidence that the bound holds.
  - Throughput against earlier compressors on named hardware.
  - For application papers, a downstream quality measure. Ours is the exactness of the top ten,
    which fits that pattern.
- **Closest committee work.** EmbdC (DCC 2026), co-authored by steering member Sheng Di, is
  error-bounded compression of video embeddings for on-device LLM inference.

## Proposed, not yet applied

- **Name the certificate as a quantity-of-interest guarantee.** The idea is that the top-K set is
  the quantity the bound must preserve, restored by rescoring rather than by a tighter ε. The
  sentence would cite Jiao et al., "Toward Quantity-of-Interest Preserving Lossy Compression for
  Scientific Data" (PVLDB 2022). Its authors include PC members Jiao, Guo, Zhao and Tao, chair
  Tian, and steering member Di.
- **Cite EmbdC** for its topic.

Together these need about nine lines, so they depend on small cuts elsewhere.

## Questions for Xiaodong

1. **Conflict of interest.** As a member of this year's committee and a co-author of the paper,
   should the conflict be declared in CyberChair, and with whom: the committee as a whole, or
   Jiannan Tian as well, given FZ-GPU?
2. **Deadline.** The workshop's page says 30 October; the CyberChair submission page says
   "Until Nov 6, 2026, 11.59pm AoE". Which one holds? We plan to submit by 30 October either way
   and, if 6 November holds, upload a revised PDF before then.
3. **Page 1.** Would you read the title, abstract and the first page of the introduction and say
   whether a compression reviewer would see a data-reduction paper?
4. **Scope.** Is a "certified top-10" framed as a quantity of interest the right way to present
   the work to this committee, or would they expect rate-distortion and maximum-error results
   alongside it?
