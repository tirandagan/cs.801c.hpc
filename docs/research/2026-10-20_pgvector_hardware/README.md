# What hardware published pgvector HNSW numbers come from (2026-10-20)

**Why.** On 2026-10-20 a laptop pilot timed FAISS HNSW and IVF against an exact scan at the same
volumetrics as the GPU benchmark (one query, top ten, 999,000 rows of 1,536-d
`text-embedding-3-large`). To say where that laptop, and the JARVIS Xeon node, sit against the
hardware pgvector is normally benchmarked and deployed on, four sources were opened at source.
This is a research record; the spec (v3 §25) still forbids timing an index in the midterm paper,
and nothing here enters the paper. It informs slide 6 of the midterm deck and the talk's notes.

**Rule applied.** Only a page opened at source is citable, and only for what it literally says.
Architecture (ARM Graviton against x86) is marked *inferred from AWS naming* where the page does
not state it; that inference is not citable.

## Summary

| Source | Hardware | Arch | Dataset | HNSW params | Latency / QPS | Recall | Opened |
|---|---|---|---|---|---|---|---|
| Supabase blog, pgvector 0.5.0 HNSW (2023-09-06) | 2XL add-on: 8-core CPU, 32 GB; also 4XL: 16-core, 64 GB | not stated | dbpedia-entities-openai-1M, 1,536-d | m 24, efC 56; ef_search 40 default, 100 → acc@10 0.98, 250 → 0.99 | relative only ("over six times" IVFFlat; 4XL +69% QPS over 2XL) | 0.98 / 0.99 | VERIFIED at source |
| Supabase docs, "Choosing compute add-on" | Micro (1 GB) to 16XL (256 GB); cores not listed | not stated | dbpedia-entities-openai-1M, 1,536-d (XL and up) | m 24, efC 56, ef_search 250 | 2XL 560 QPS, mean 36 ms, p95 58 ms; 4XL 950 QPS, 21 ms; 16XL 2,200 QPS, 15 ms | "0.99 for benchmarks" | VERIFIED at source |
| J. Katz, "The 150x pgvector speedup" (2024-04-30) | r7gd.16xlarge and r7i.16xlarge, 64 vCPU, 512 GiB each | r7gd: Graviton3 (inferred from naming); r7i: x86-64 (post mentions x86-64 SIMD for r7i) | dbpedia-openai-1000k-angular (1M; dims not stated on the page) | m 16, efC 256; ef_search ∈ {10…800}; queries serial | at ~0.99 recall: 243–253 QPS, p99 5.5–5.7 ms (r7gd); 255–265 QPS, p99 5.2–5.4 ms (r7i) | 0.992–0.993 | VERIFIED at source |
| AWS Database Blog, BQ on Aurora (2026-08-18) | query tests on r8g.4xlarge (16 vCPU, 128 GB) and r8g.large (2 vCPU, 16 GB); builds on r8g.12xlarge | r8g: Graviton4 (inferred from naming) | OpenAI 5M, 1,536-d; LAION 100M, 768-d | m 16, efC 256; ef_search 256 (HNSW) | OpenAI 5M on r8g.large: HNSW 78 QPS, p99 1,356 ms; HNSW+BQ 138 QPS, p99 18.9 ms | 0.934 / 0.951 | VERIFIED at source |

Not opened, not citable: Instaclustr's and ComparEdge's summaries (the latter says Supabase runs ARM
instances; unverified), the Tencent Cloud report (16 vCPU, pgvector 0.8.0, ef_search 120, 225 QPS,
7.2 ms p99 at 99.2% recall@100), the Timescale pgvectorscale posts (c7i.8xlarge pairs, 50M rows;
dimensions disputed between sources), the Neon posts.

## Per source

### Supabase, "pgvector v0.5.0: Faster semantic search with HNSW indexes" (2023-09-06)
https://supabase.com/blog/increase-performance-pgvector-hnsw

- Test 2: "1,000,000 vectors by OpenAI", 1,536 dimensions, "a 2XL compute add-on (8-core CPU and
  32GB RAM)", "`m`: 24", "`ef_construction`: 56". For accuracy@10 of 0.98 they "increased
  [ef_search] from the default 40 to 100"; for 0.99 "further raised it to 250". HNSW "demonstrated
  over six times better performance" than IVFFlat at the same accuracy; no absolute QPS.
- Scaling: "a 4XL compute add-on (with a 16-core CPU and 64GB of RAM)" gave "a 69% increase in
  QPS for an accuracy@10 of 0.99". With m 32, efC 80 on the 4XL, 0.99 was reached at ef_search
  100, "a 35% increase in QPS".
- CPU architecture: not mentioned.

### Supabase docs, "Choosing your Compute Add-on" (undated; master branch)
https://github.com/supabase/supabase/blob/master/apps/docs/content/guides/ai/choosing-compute-addon.mdx

- 1,536-d table (dbpedia-entities-openai-1M at XL and above), m 24, efC 56, ef_search 250,
  "Accuracy was 0.99 for benchmarks": 2XL 560 QPS, mean 0.036 s, p95 0.058 s, 32 GB RAM; 4XL
  950 QPS, 0.021 s mean; 8XL 1,650 QPS, 0.016 s; 16XL 2,200 QPS, 0.015 s mean, 0.020 s p95.
- Cores are not listed on this page (the blog post gives 8 cores for 2XL and 16 for 4XL).
  Instance family and architecture are not stated. QPS is a throughput figure under concurrent
  clients, so mean latency here is not single-query latency.

### Jonathan Katz, "The 150x pgvector speedup: a year-in-review" (2024-04-30)
https://jkatz05.com/post/postgres/pgvector-performance-150x-speedup/

- "I used a `r7gd.16xlarge` and a `r7i.16xlarge`, both of which have 64 vCPU and 512GiB of RAM."
  r7gd on local NVMe, r7i on gp3. The page does not state the architecture; it mentions x86-64
  for r7i in the context of pgvector 0.7.0's SIMD dispatch. AWS naming puts r7gd on Graviton3
  and r7i on Intel Sapphire Rapids (inference, not citable).
- `dbpedia-openai-1000k-angular`; m 16, efC 256; `hnsw.ef_search` ∈ {10, 20, 40, 80, 120, 200,
  400, 800}; "Queries were executed serially."
- At ~99% recall, pgvector 0.5.0 to 0.7.0: r7gd 243 to 253 QPS, p99 5.74 to 5.51 ms; r7i 255 to
  265 QPS, p99 5.42 to 5.22 ms. The ef_search behind each row is not stated. The 150× figure is
  build time, not query time.

### AWS Database Blog, "Scale pgvector with binary quantization on Amazon Aurora PostgreSQL" (2026-08-18)
https://aws.amazon.com/blogs/database/scale-pgvector-with-binary-quantization-on-amazon-aurora-postgresql/

- OpenAI 5M, 1,536-d, queried on "r8g.large (2 vCPUs, 16 GB RAM)": HNSW recall 0.934, max QPS
  78, p99 1,356 ms; HNSW+BQ recall 0.951, 138 QPS, p99 18.9 ms. Indexes built on r8g.12xlarge
  with m 16, efC 256; plain HNSW queried at ef_search 256.
- LAION 100M, 768-d, on r8g.4xlarge (16 vCPU, 128 GB): HNSW recall 0.965, 3,336 QPS warm.
- The 1.36 s p99 for plain HNSW on a 2-vCPU, 16 GB instance is an index that does not fit the
  buffer cache; the post itself says HNSW is fastest when the index fits in memory.

## How to place the M5 Pro and the JARVIS Xeon against these

- **Single-query, single-thread is the right comparison.** pgvector answers each query in one
  backend process; Katz ran queries serially; the laptop pilot searched on one FAISS thread.
  Supabase's QPS figures are concurrent-client throughput and do not give single-query latency.
- **At matched recall, the laptop FAISS numbers sit within about 2× of production pgvector.**
  Katz, 64-vCPU AWS instance, ~0.99 recall, serial: p99 5.2 to 5.7 ms (about 4 ms per query from
  the QPS). Laptop FAISS, efSearch 640, recall 0.986: median 2.2 ms. FAISS is a library without
  Postgres's heap fetches and tuple checks, and the M5 Pro has far more memory bandwidth per
  core than a 64-vCPU Graviton partition, so the gap is in the expected direction and size.
- **No production benchmark reports the default effort.** Every published run raises ef_search
  until recall reaches 0.98 or 0.99 (Supabase 100 to 250, Katz up to 800, AWS 256). The laptop's
  0.19 ms at ef_search 40 and recall 0.896 is the shipped default that nobody benchmarks, which
  is the point slide 5 makes.
- **Core counts and bandwidth class.** Supabase 2XL: 8 cores, 32 GB. Katz: 64 vCPU, 512 GiB.
  JARVIS node: 2 × 32-core Xeon 8462Y+, 503 GB, AVX-512; the CPU arm used 16 cores of one socket
  and reached 129 GB/s. M5 Pro: 18 threads, unified memory. The exact CPU scans (30 ms laptop,
  47.6 ms JARVIS 16 threads, 91 ms laptop 1 thread) are of the same order as Supabase's 2XL mean
  latency (36 ms) at 0.99 recall under load, which says a brute-force scan on a modern CPU is not
  absurd against a loaded Postgres index; it is still 20 to 150× the single-query index latency.
- **ARM against x86.** Katz's r7i (x86-64) and r7gd rows agree within 5%, so for pgvector's HNSW
  search at this size the architecture mattered less than the storage and the version.

## Citable?

- Supabase blog 2023-09-06: yes, for the 2XL/4XL core and memory figures, parameters, and the
  ef_search values that reached 0.98/0.99; not for absolute QPS (none given).
- Supabase compute add-on page: yes, for the table values as throughput under load at 0.99; not
  for cores or architecture (not stated); it is an undated docs page on a moving branch, so cite
  with an access date.
- Katz 2024-04-30: yes, for instance types, parameters, serial execution, and the QPS/p99 rows;
  not for the architecture or the dimensions (not stated on the page).
- AWS blog 2026-08-18: yes, for its instance classes and numbers; note the 5M-row test is not the
  1M volumetrics.
- None of these may be used in the midterm paper as a timing comparator (spec v3 §25). They may
  be cited in the final's related work once entered in `docs/literature/related_work.md` with
  read depth, which has not been done.
