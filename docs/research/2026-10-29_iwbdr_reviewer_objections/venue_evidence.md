Date: 2026-10-30. Scope rule: evidence about the venue comes only from IWBDR itself (IWBDR-1 to IWBDR-6) and from the published work of its organizers and program committee members. Other conferences' reviews, OpenReview and other IEEE venues are not used as evidence of what this venue's reviewers think. IWBDR's reviews and rejected papers are not public and are not guessed at here.

# IWBDR venue evidence

Every claim below names the URL it was read from. "Crossref" means the Crossref REST API (`https://api.crossref.org/works?query.bibliographic=<title>`), which returned the DOI, title, container (IEEE BigData proceedings), pages and authors. "OpenAlex" means the OpenAlex API (`https://api.openalex.org/`), which was used for author records, publication lists and abstracts.

## 1. IWBDR-6 call and review criteria

Source for this section, unless another URL is given: https://mercury-hpg.github.io/IWBDR-6/

**Event.** "IWBDR-6: The 6th International Workshop on Big Data Reduction", held with IEEE BigData 2026 in Phoenix, Arizona, on Dec. 14–17, 2026; the specific date is to be announced. The workshop is hybrid. The page says the 1st to 5th editions ran with IEEE BigData 2020, 2021, 2022, 2023 and 2025, so there was no 2024 edition.

**Framing text (verbatim excerpts).**
- "AI/ML training corpora and foundation-model checkpoints now reach tens to hundreds of terabytes per run"
- "IWBDR-6 brings the data-reduction community together to share results, identify new directions, and build collaborations around three research pillars: reduction ratio at scale, the accuracy-performance trade-off, and information preservation."
- "IWBDR-6 targets IEEE BigData attendees facing data-volume bottlenecks across HPC simulations, AI/ML pipelines, cloud and edge analytics, and experimental facilities, where reduction-specific techniques such as error-bounded lossy compression, progressive reduction, and neural-hybrid encoders are rarely covered in depth."

**Topics of Interest (verbatim).** "The research topics covered by IWBDR-6 include, but are not limited to:"

Data reduction techniques for big data issues in high-performance computing (HPC), cloud computing, Internet-of-Things (IoT), edge computing, machine learning and deep learning, and other big data areas:
- Lossy and lossless compression methods
- Approximate computation methods
- Compressive/compressed sensing methods
- Reduction methods for unstructured data
- Tensor decomposition methods
- Data deduplication methods
- Domain/motif-specific methods, such as (un)structured meshes, particles, tensors
- Accuracy-guarantee data reduction methods
- Optimal design of data reduction methods
- Progressive data reduction methods
- Methods to provide reduced models/representations

Additional topics of interest:
- Mathematical methods with provable error bounds on data, features, and derived quantities of interest
- Metrics and infrastructures to evaluate reduction methods and assess quality/fidelity of reduced data
- Uncertainty quantification for reduction methods/models/representations
- Benchmark applications and datasets for big data reduction
- Data analysis and visualization techniques leveraging reduced data
- Characterizing the impact of data reduction techniques on applications
- Mitigating artifacts produced by scientific data compressors
- Hardware-software co-design of data reduction
- Trade-offs between accuracy & performance on emerging computing hardware and platforms
- Resource-constrained and/or time-constrained data reduction methods
- Software, tools, and programming models for managing reduced data
- Runtime systems and supports for data reduction
- Development of composable data reduction pipelines/workflows
- Automation of data reduction in scientific workflows
- Data reduction challenges and solutions in observational and experimental environments

Compared with the IWBDR-5 list (https://apecs-lab.github.io/iwbdr25/pages/call-for-contribution.md), IWBDR-6 adds "Mitigating artifacts produced by scientific data compressors" and rewords the error-bound item. IWBDR-5 read "robustly estimable or provable error bounds for both data and quantities of interest"; IWBDR-6 reads "provable error bounds on data, features, and derived quantities of interest".

**Review process.** "Each submission receives at least three single-blind reviews from the Program Committee, and the workshop accepts at least six regular papers to fill a full session." No review form, scoring rubric or list of review criteria is published on the site.

The IEEE BigData 2026 call for workshop proposals (https://bigdataieee.org/BigData2026/calls/workshops/) says workshop organizers are responsible for "forming the program committees, reviewing and selecting the papers", that accepted papers go into "the Workshop Proceedings published by the IEEE Computer Society Press", and that "Workshops should cover at least a single session (6 regular papers)". It gives no shared review form.

**Submission rules (verbatim from the site).**
- "Submissions are single-blind."
- "Submissions are required to be within 6 pages for short paper (including references) or 10 pages for full paper (including references)."
- "Submissions must be in PDF format, with single-spaced, 2-column pages in IEEE Xplore format."
- "All submission deadlines are Anywhere on Earth (AOE)."
- "Camera-ready version of accepted papers must be compliant with the IEEE Xplore format for publication."
- "At least one author of every accepted paper must register and present (in person or virtually)."
- The site's submission pop-up says: "Make sure you are submitting to 'The 6th International Workshop on BigData Reduction' as indicated on the top-right corner."

The CyberChair page (https://wi-lab.com/cyberchair/2026/bigdata26/scripts/submit.php?subarea=S58&undisplay_detail=1&wh=/cyberchair/2026/bigdata26/scripts/ws_submit.php) says: "Papers should be formatted to IEEE Computer Society Proceedings Manuscript Formatting Guidelines" and "Papers should be up to 10 pages (references included), in the IEEE 2-column format."

**Important dates (the site marks them tentative).**
- Full paper submission deadline: October 30, 2026 (Friday)
- Author notification: November 13, 2026 (Friday)
- Camera-ready deadline: November 20, 2026 (Friday)
- Workshop: December 14–17, 2026, exact date to be announced

The two sources disagree on the deadline. The CyberChair submission page reads "Until Nov 6, 2026, 11.59pm *Anywhere on Earth (AoE)*" and "The camera ready submission site will open on Nov 13, 2026." The workshop site gives October 30.

**Organizers.**
- Program chairs: Jiannan Tian (Oakland University) and Daoce Wang (co-chair, University of Nebraska Omaha).
- Steering committee: Sheng Di (Argonne National Laboratory) and Xin Liang (Oregon State University).
- Keynote: "To be determined".

**Program committee.** It is published: 15 names, listed in Section 2.

## 2. Chairs and program committee

The affiliations are those printed on https://mercury-hpg.github.io/IWBDR-6/. Each person is classified by their publication record, using OpenAlex author records and works searches. The classification is this document's judgment from the titles shown, not a label the venue assigns. Some OpenAlex author records merge people who share a name; where that happened, the evidence below is the specific DOI, not the merged profile.

| Person | Role | Affiliation (IWBDR-6 site) | Category | Evidence (representative own papers) |
|---|---|---|---|---|
| Jiannan Tian | Program chair | Oakland University | error-bounded/lossy compression (GPU) | OpenAlex https://openalex.org/A5064166827: "cuSZ" (PACT 2020) https://doi.org/10.1145/3410463.3414624; "SZ3: A Modular Framework for Composing Prediction-Based Error-Bounded Lossy Compressors" (IEEE TBD 2022) https://doi.org/10.1109/tbdata.2022.3201176; "GPZ: GPU-Accelerated Lossy Compressor for Particle Data" (ICS 2026) https://doi.org/10.1145/3797905.3800524. He was also web chair of IWBDR-1 to IWBDR-3 and a PC member of IWBDR-4 and IWBDR-5. |
| Daoce Wang | Program co-chair | University of Nebraska Omaha | error-bounded/lossy compression | OpenAlex https://openalex.org/A5017676165: "AMRIC: A Novel In Situ Lossy Compression Framework for Efficient I/O in Adaptive Mesh Refinement Applications" (SC 2023) https://doi.org/10.1145/3581784.3613212; "STZ: A High Quality and High Speed Streaming Lossy Compression Framework for Scientific Data" (SC 2025) https://doi.org/10.1145/3712285.3759795; "Accelerating AI Compression through Lightweight Lossless Encoding and Pipelined Workflows" (IPDPS 2026) https://doi.org/10.1109/ipdps65963.2026.00056 |
| Sheng Di | Steering | Argonne National Laboratory | error-bounded/lossy compression | OpenAlex https://openalex.org/A5066430343: "Significantly Improving Lossy Compression for Scientific Data Sets Based on Multidimensional Prediction and Error-Controlled Quantization" (IPDPS 2017) https://doi.org/10.1109/ipdps.2017.115; "EmbdC: Error-Bounded Lossy Video Embedding Compression for On-Device LLM Inference" (DCC 2026) https://doi.org/10.1109/dcc66757.2026.00068, also listed at CCGrid 2026 https://doi.org/10.1109/ccgrid68966.2026.00022. The DCC abstract reads in part: "intermediate embeddings can be 26× larger than original videos ... no compression solution exists to address the high dimensionality and unique layout of these embeddings." |
| Xin Liang | Steering | Oregon State University | error-bounded/lossy compression | OpenAlex https://openalex.org/A5103064768: "Error-Controlled Lossy Compression Optimized for High Compression Ratios of Scientific Datasets" (IEEE BigData 2018) https://doi.org/10.1109/bigdata.2018.8622520; SZ3 (above); "FeatureZ: A General Framework for Feature-Preserving Compression via Pointwise Bounds and Star Classification" (arXiv 2026) https://doi.org/10.48550/arxiv.2610.12371 |
| Allison Baker | PC | National Center for Atmospheric Research | error-bounded/lossy compression (climate data) | OpenAlex https://openalex.org/A5067337048: "ClimateBenchPress (v1.0): a benchmark for lossy compression of climate data" (GMD 2026) https://doi.org/10.5194/gmd-19-5933-2026; IWBDR-1 paper "Assessing Differences in Large Spatio-temporal Climate Datasets with a New Python package" https://doi.org/10.1109/BigData50022.2020.9378100. She also has earlier numerical linear algebra work (SIAM). |
| Martin Burtscher | PC | Texas State University | GPU/HPC systems (with floating-point compression) | OpenAlex https://openalex.org/A5103125276 (OpenAlex search also returns a namesake in physiology, who is not this person): "FPC: A High-Speed Compressor for Double-Precision Floating-Point Data" (IEEE TC 2008) https://doi.org/10.1109/tc.2008.131; "A quantitative study of irregular programs on GPUs" (IISWC 2012) https://doi.org/10.1109/iiswc.2012.6402918; "SLEEK: Compressing Memory Copies for Floating-Point Data on GPUs" (IPDPS 2026) https://doi.org/10.1109/ipdps65963.2026.00022 |
| Jon Calhoun | PC | Clemson University | error-bounded/lossy compression (with resilience) | OpenAlex https://openalex.org/A5003772863: IWBDR-3 paper "Exploring Data Corruption Inside SZ" https://doi.org/10.1109/BigData55660.2022.10020891; "Layer Adaptive Error-Bounded Compression for Federated Learning on Edge Devices" (2026) https://doi.org/10.1109/ais69919.2026.11621065. He co-authored four IWBDR papers (Section 3). |
| Franck Cappello | PC | Argonne National Laboratory | error-bounded/lossy compression (with HPC resilience) | OpenAlex https://openalex.org/A5046613458: "Fast Error-Bounded Lossy HPC Data Compression with SZ" (IPDPS 2016) https://doi.org/10.1109/ipdps.2016.11; "KVStream: Adaptive Parallel Storage Management for KV Caching in Large-Scale LLM Serving" (arXiv 2026) https://doi.org/10.48550/arxiv.2610.31827. He gave the IWBDR-2 keynote. |
| Jieyang Chen | PC | University of Oregon | error-bounded/lossy compression (GPU, MGARD) | OpenAlex https://openalex.org/A5063649910: "MGARD+: Optimizing Multilevel Methods for Error-Bounded Scientific Data Reduction" (IEEE TC 2021) https://doi.org/10.1109/tc.2021.3092201; "Evaluating Modern GPU Interconnect: PCIe, NVLink, NV-SLI, NVSwitch and GPUDirect" (TPDS 2019) https://doi.org/10.1109/tpds.2019.2928289. He was an IWBDR-4 program chair. |
| Soumya Dutta | PC | Los Alamos National Laboratory | other (scientific visualization, in situ data summarization) | The OpenAlex record https://openalex.org/A5088361669 lists IIT Kanpur / IISc as last-known institutions and appears to merge more than one person. By DOI: "A terminology for in situ visualization and analysis systems" (IJHPCA 2020) https://doi.org/10.1177/1094342020935991; "In situ data-driven adaptive sampling for large-scale simulation data summarization" (ISAV 2018) https://doi.org/10.1145/3281464.3281467 |
| Pascal Grosset | PC | Los Alamos National Laboratory | error-bounded/lossy compression (with visualization) | OpenAlex https://openalex.org/A5088426387: "Understanding GPU-Based Lossy Compression for Extreme-Scale Cosmological Simulations" (IPDPS 2020) https://doi.org/10.1109/ipdps47924.2020.00021; "Foresight: Analysis That Matters for Data Reduction" (SC 2020) https://doi.org/10.1109/sc41405.2020.00087 |
| Hanqi Guo | PC | Ohio State University | error-bounded/lossy compression (topology-preserving), with a scientific-visualization background | OpenAlex https://openalex.org/A5054749881: "Preserving Discrete Morse–Smale Complexes in Error-Bounded Lossy Compression" (TVCG 2026) https://doi.org/10.1109/tvcg.2026.3684385; "InSituNet: Deep Image Synthesis for Parameter Space Exploration of Ensemble Simulations" (TVCG 2019) https://doi.org/10.1109/tvcg.2019.2934312 |
| Pu Jiao | PC | The University of Texas Rio Grande Valley | error-bounded/lossy compression | OpenAlex https://openalex.org/A5043807913 (last-known institution there: University of Kentucky): "Toward Quantity-of-Interest Preserving Lossy Compression for Scientific Data" (PVLDB 2022) https://doi.org/10.14778/3574245.3574255; "Mitigating Artifacts in Pre-quantization Based Scientific Data Compressors with Quantization-aware Interpolation" (IPDPS 2026) https://doi.org/10.1109/ipdps65963.2026.00024 |
| Shaomeng Li | PC | National Center for Atmospheric Research | error-bounded/lossy compression | OpenAlex https://openalex.org/A5071014389 (last-known institution there: Nvidia): "Lossy Scientific Data Compression With SPERR" (IPDPS 2023) https://doi.org/10.1109/ipdps54959.2023.00104; "What to Support When You're Compressing" (SC 2025) https://doi.org/10.1145/3712285.3759856; IWBDR-2 paper "Using Neural Networks for Two Dimensional Scientific Data Compression" https://doi.org/10.1109/BigData52589.2021.9671627 |
| Jesus Pulido | PC | Los Alamos National Laboratory | error-bounded/lossy compression (with visualization/sampling) | OpenAlex https://openalex.org/A5030549072: "Understanding GPU-Based Lossy Compression for Extreme-Scale Cosmological Simulations" (IPDPS 2020) https://doi.org/10.1109/ipdps47924.2020.00021; "Foresight" (SC 2020) https://doi.org/10.1109/sc41405.2020.00087 |
| Dingwen Tao | PC | University of Chinese Academy of Sciences | error-bounded/lossy compression (with ML systems) | OpenAlex https://openalex.org/A5063703614: IPDPS 2017 SZ paper https://doi.org/10.1109/ipdps.2017.115; SZ3 (above); "Tools-CC-Bench: a Benchmark Suite for Collective Communication with Compression in HPC and AI Workloads" (arXiv 2026) https://doi.org/10.48550/arxiv.2609.08739. He was an IWBDR-1 to IWBDR-3 program chair. |
| Xiaodong Yu | PC | Stevens Institute of Technology | error-bounded/lossy compression (GPU) | By DOI (the OpenAlex record https://openalex.org/A5102950844 merges unrelated works): "cuSZp: An Ultra-fast GPU Error-bounded Lossy Compression Framework with Optimized End-to-End Performance" (SC 2023) https://doi.org/10.1145/3581784.3607048; "Compression Error Sensitivity Analysis for Different Experts in MoE Model Inference" (SC 2025 workshops) https://doi.org/10.1145/3731599.3767377; "ZCCL: Significantly Improving Collective Communication With Error-Bounded Lossy Compression" (arXiv 2025) https://doi.org/10.48550/arxiv.2502.18554. He was an IWBDR-5 program co-chair. |
| Zhaorui Zhang | PC | The Hong Kong Polytechnic University | AI/ML (distributed training systems), using error-bounded compression | By DOI (the OpenAlex record merges a namesake in chemistry): "FedCSpc: A Cross-Silo Federated Learning System With Error-Bounded Lossy Parameter Compression" (TPDS 2025) https://doi.org/10.1109/tpds.2025.3564736; "An Optimized Error-controlled MPI Collective Framework Integrated with Lossy Compression" (IPDPS 2024) https://doi.org/10.1109/ipdps57955.2024.00072; "Momentum-driven adaptive synchronization model for distributed DNN training on HPC clusters" (JPDC 2021) https://doi.org/10.1016/j.jpdc.2021.09.007. He was an IWBDR-5 program co-chair. |
| Kai Zhao | PC | Florida State University | error-bounded/lossy compression | OpenAlex https://openalex.org/A5100643410: IWBDR-1 paper "SDRBench: Scientific Data Reduction Benchmark for Lossy Compressors" https://doi.org/10.1109/BigData50022.2020.9378449; "TZ: Achieving High-Ratio Scientific Data Compression on GPUs with Global Data Decomposition" (HPDC 2026) https://doi.org/10.1145/3806645.3807811. He was an IWBDR-4 program chair. |

**Counts for the 15 PC members.**
- error-bounded/lossy compression: 12 (Baker, Calhoun, Cappello, J. Chen, Grosset, Guo, Jiao, S. Li, Pulido, Tao, Yu, Zhao)
- GPU/HPC systems: 1 (Burtscher)
- AI/ML: 1 (Z. Zhang)
- other: 1 (Dutta, scientific visualization)
- vector search / IR / databases: 0

All four chairs and steering members are in error-bounded/lossy compression. Six of the people listed have GPU compressor work among the papers cited above (Tian, Yu, J. Chen, Grosset, Pulido, Zhao). One PC member has published a PCIe/NVLink interconnect evaluation (J. Chen). PC members' own publications include error-bounded compression applied to AI/ML data:
- embeddings: Di, EmbdC
- federated-learning parameters: Z. Zhang, FedCSpc; Calhoun, layer-adaptive FL compression
- MoE expert weights: Yu
- KV-cache storage: Cappello, KVStream

None of the people listed has a vector search, ANN index or IR paper among the works retrieved (see Section 6 for how far that search went).

**Institutional overlap.** PC member Xiaodong Yu is listed at Stevens Institute of Technology. IWBDR-5's web chair was also at Stevens, and its remote Zoom link was a stevens.zoom.us address (https://apecs-lab.github.io/iwbdr25/pages/organizations.md, https://apecs-lab.github.io/iwbdr25/pages/introductions.md).

## 3. Past editions and accepted papers

Paper IDs and titles come from each edition's program as published. DOIs, page ranges and (for IWBDR-1) author lists come from Crossref. Within each year, IWBDR papers fall in a contiguous page range of the IEEE BigData proceedings.

### IWBDR-1 (IEEE BigData 2020, virtual, Dec. 10, 2020)

- Site: https://iwbdr.github.io/iwbdr20/. Program chairs: Dingwen Tao and Sheng Di. Keynote: Bill Spotz (DOE ASCR).
- Page limits: 4 pages (short) or 8 pages (full), including references. Not double-blind.
- The program lists titles only; the authors below are from Crossref. Proceedings pages 2639–2724.

| Title (as in Crossref) | Authors | DOI |
|---|---|---|
| SDRBench: Scientific Data Reduction Benchmark for Lossy Compressors | K. Zhao, S. Di, X. Liang (Crossref: "Xin Lian"), S. Li, D. Tao, J. Bessac, Z. Chen, F. Cappello | 10.1109/BigData50022.2020.9378449 |
| Assessing Differences in Large Spatio-temporal Climate Datasets with a New Python package | A. Pinard, D. M. Hammerling, A. H. Baker | 10.1109/BigData50022.2020.9378100 |
| Accelerating Text Mining Using Domain-Specific Stop Word Lists | F. Alshanik, A. Apon, A. Herzog, I. Safro, J. Sybrandt | 10.1109/BigData50022.2020.9378226 |
| LCFI: A Fault Injection Tool for Studying Lossy Compression Error Propagation in HPC Programs | B. Shan, A. Shamji, J. Tian, G. Li, D. Tao | 10.1109/BigData50022.2020.9378104 |
| A middle-ware approach to leverage the distributed data de-duplication capability on HPC and Cloud storage systems (short) | H.-b. Chen, S. Tang, S. Fu | 10.1109/BigData50022.2020.9377841 |
| Interpretable Visualization and Higher-Order Dimension Reduction for ECoG Data | K. Geyer, F. Campbell, A. Chang, J. Magnotti, M. Beauchamp, G. I. Allen | 10.1109/BigData50022.2020.9378462 |
| Efficient Data Management in Neutron Scattering Data Reduction Workflows at ORNL | W. F. Godoy, P. F. Peterson, S. E. Hahn, J. J. Billings | 10.1109/BigData50022.2020.9377836 |
| Topology Preserving Data Reduction for Computing Persistent Homology | N. O. Malott, A. M. Sens, P. A. Wilsey | 10.1109/BigData50022.2020.9378216 |
| Combining Spatial and Temporal Properties for Improvements in Data Reduction | M. Hickman Fulp, A. Biswas, J. C. Calhoun | 10.1109/BigData50022.2020.9378457 |
| A Fast, Scalable, Universal Approach For Distributed Data Aggregations | N. Perera et al. (10 authors, incl. G. Fox) | 10.1109/BigData50022.2020.9378124 |

### IWBDR-2 (IEEE BigData 2021, virtual, Dec. 17, 2021)

- Site: https://iwbdr.github.io/iwbdr21/. Program chairs: Dingwen Tao, Xin Liang, Sheng Di. Keynote: Franck Cappello, "High Ratio, Speed and Accuracy Customizable Scientific Data Compression with SZ".
- Page limits: 6 pages (short) or 10 pages (full). Not double-blind.
- Authors are as printed in the program. Proceedings pages 2941–2997.

| ID | Title | Authors | DOI |
|---|---|---|---|
| S15202 | Efficient loading of reduced data ensembles produced at ORNL SNS/HFIR neutron time-of-flight facilities | W. Godoy, A. Savici, S. Hahn, P. Peterson | 10.1109/BigData52589.2021.9671354 |
| BigD302 | LCTL: Lightweight Compression Template Library | J. Hildebrandt, A. Berthold, D. Habich, W. Lehner | 10.1109/BigData52589.2021.9671706 |
| S15205 | On Large-Scale Matrix-Matrix Multiplication on Compressed Structures | S. G. Krishna, A. Narasimhan, S. Radhakrishnan, R. Veras | 10.1109/BigData52589.2021.9671829 |
| S15206 | Tuning Parallel Data Compression and I/O for Large-scale Earthquake Simulation | H. Tang, S. Byna, N. A. Petersson, D. McCallen | 10.1109/BigData52589.2021.9671876 |
| S15207 | Using Neural Networks for Two Dimensional Scientific Data Compression | L. Hayne, J. Clyne, S. Li | 10.1109/BigData52589.2021.9671627 |
| BigD312 | Prototyping: Sample Selection for Imbalanced Data | E. Schwalb | no BigData 2021 DOI found (see Section 6) |
| S15204 | Fast Machine Learning in Data Science with a Comprehensive Data Summarization | S. T. Al-Amin, C. Ordonez | 10.1109/BigData52589.2021.9671356 |
| S15203 | Improving Lossy Compression for SZ by Exploring the Best-Fit Lossless Compression Techniques | J. Liu, S. Li, S. Di, X. Liang, K. Zhao, D. Tao, Z. Chen, F. Cappello | 10.1109/BigData52589.2021.9671954 |

### IWBDR-3 (IEEE BigData 2022, Osaka, Dec. 18, 2022)

- Site: https://iwbdr.github.io/iwbdr22/. Program chairs: Dingwen Tao, Xin Liang, Sheng Di.
- Invited talk: Feng Zhang (Renmin University), "Compressed Data Direct Processing for Big Data Reduction".
- Proceedings pages 3139–3185.

| ID | Title | Authors | DOI |
|---|---|---|---|
| S11201 | Machine Learning Platform for Extreme Scale Computing on Compressed IoT Data | S. Tirupathi et al. (20 authors) | 10.1109/BigData55660.2022.10020540 |
| S11202 | Lossy Compression to Reduce Latency of Local Image Transfer for Autonomous Off-Road Perception Systems | M. Faykus, B. Selee, J. Calhoun, M. Smith | 10.1109/BigData55660.2022.10020267 |
| BigD616 | Estimating Potential Error in Sampling Interpolation | M. Hickman Fulp, D. Fulp, J. Calhoun | 10.1109/BigData55660.2022.10020913 |
| S11204 | Towards Guaranteeing Error Bound in DCT-based Lossy Compression | J. Chen, A. Moon, S. W. Son | 10.1109/BigData55660.2022.10020345 |
| S11203 | Exploring Data Corruption Inside SZ | R. Shan, J. C. Calhoun | 10.1109/BigData55660.2022.10020891 |
| BigD247 | Extraction of Power Consumption Patterns using Non-negative Tucker Decomposition | T. Moriyama, M. Hosoe, M. Kuwano, Y. Minamino | 10.1109/BigData55660.2022.10020469 |

### IWBDR-4 (IEEE BigData 2023, Sorrento, Dec. 15–18, 2023)

- Site: https://iwbdr.github.io/iwbdr23/. Program chairs: Kai Zhao, Sian Jin, Jieyang Chen. The site has no program section. The repository's last commit is dated 2023-11-13 (https://api.github.com/repos/iwbdr/iwbdr23/commits).
- The IEEE BigData 2023 program PDF (https://bigdataieee.org/BigData2023/files/BigData2023_ProgramSchedule.pdf) lists "The Fourth International Workshop on Big Data Reduction (IWBDR-4)" at 8:00–12:30 in Boardroom 6, with the organizers' names. It gives no paper list for this workshop.
- **The accepted-paper list was not found.**
- An unconfirmed lead, not evidence: Crossref shows four BigData 2023 papers on consecutive pages 4223–4257.
  - "PSNR-Aware Quantization for DCT-based Lossy Compression", 10.1109/BigData59044.2023.10386333
  - "Exploring Wavelet Transform Usages for Error-bounded Scientific Data Compression", 10.1109/BigData59044.2023.10386386
  - "GLEm-Net: Unified Framework for Data Reduction with Categorical and Numerical Features", 10.1109/BigData59044.2023.10386901
  - "GAME: Improving Efficiency and Effectiveness of Knowledge-Graph Rule Mining via Data Reduction", 10.1109/BigData59044.2023.10386384

  No IWBDR or conference page seen confirms that these were IWBDR-4 papers.
- A web-search summary claimed that "SRN-SZ" was an IWBDR-4 paper. The program PDF places BigD317 "SRN-SZ: Deep Learning-Based Scientific Error-bounded Lossy Compression with Super-resolution Neural Networks" in main-conference session S35 (High Performance/Parallel Computing Platforms), not in IWBDR-4.

### IWBDR-5 (IEEE BigData 2025, Macau, Dec. 8, 2025)

- Site: https://apecs-lab.github.io/iwbdr25/. Its content loads from `pages/*.md`; the program page (https://apecs-lab.github.io/iwbdr25/pages/program.md) lists paper IDs only.
- Program co-chairs: Xiaodong Yu (Stevens) and Zhaorui Zhang (PolyU).
- Invited talks (https://apecs-lab.github.io/iwbdr25/pages/talks.md): Benben Liu, "Embodied AI: From Robotic Reasoning and Manipulation to Multi-Robot Collaboration"; Zhuoran Ji, "Accelerating Zero-Knowledge Proofs with Multi-GPU Systems".
- Submissions were "NOT double-blind" (https://apecs-lab.github.io/iwbdr25/pages/call-for-contribution.md).
- Titles and authors come from the IEEE BigData 2025 workshop schedule, WS01 (https://conferences.cis.um.edu.mo/ieeebigdata2025/workshop_schedule.html). Proceedings pages 4765–4854.

| ID | Title | Authors | DOI |
|---|---|---|---|
| S01203 | SZ3_SIMD: Accelerating Error-Bounded Lossy Compression With Architecture Independent SIMD | C. Zou, B. Ghimire, J. Calhoun | 10.1109/BigData66926.2025.11401598 |
| S01209 (short) | Temporal Entropy Gating for Storage Aware Video Analytics | E. Silverstein, A. Todorov | 10.1109/BigData66926.2025.11401436 |
| S01208 | Accuracy and Efficiency Trade-Offs in LLM-Based Malware Detection and Explanation: A Comparative Study of Parameter Tuning vs. Full Fine-Tuning | S. Gravereaux, S. R. Islam | 10.1109/BigData66926.2025.11401473 |
| S01212 | TensorNTT: Architecture-Aware Optimizations for Number-Theoretic Transform on Tensor Core Unit | X. Yin, S. Wang, Z. Zhang, Z. Zhou, L. Ju, Z. Ji | 10.1109/BigData66926.2025.11402438 |
| S01201 | Domain-Specific Data Compression for Nextflow with COMET-FLOW | N. De Mecquenem et al. (8 authors, incl. U. Leser) | 10.1109/BigData66926.2025.11401604 |
| BigD522 | GraphRouter: Adaptive Acyclic k-Path Counting with High Precision | Y. Yi, Y. Peng, T. Li, H. Jin, X. Gan | 10.1109/BigData66926.2025.11402111 (Crossref pages "1-10") |
| S01206 | Fast and Faithful: A Lightweight Spatio-Temporal GNN for Semi-Supervised Air Quality Forecasting with Inductive Capability | Y. Xu et al. (9 authors) | 10.1109/BigData66926.2025.11401865 |
| S01205 (short) | LSM-CAD: A Lightweight and Semantic-guided Multi-model Algorithm for Campus Anomaly Detection | C. Wang, R. Luo, M. Sun, Z. Zhang, P. Lin | 10.1109/BigData66926.2025.11401754 |
| S01204 | Similarity-Aware Techniques for Deduplication in Large-Scale Remote Sensing Data | Y. Wang, G. Zhang, J. Wang, H. Qi, C. Wang | 10.1109/BigData66926.2025.11400813 |
| S01212 (ID as printed, duplicating TensorNTT's) | SLMFORGE: Small Language Models for Federated Feature Selection via Union Aggregation in Cybersecurity | S. Sheikhi | 10.1109/BigData66926.2025.11401511 |

Observation from the titles above: in IWBDR-5, six of the ten titles contain no compression, reduction or deduplication term (S01208, S01212 TensorNTT, BigD522, S01206, S01205, S01212 SLMFORGE). SLMFORGE is about feature selection. In every edition, some main-track "BigD" papers were scheduled into the IWBDR session (BigD302 and BigD312 in 2021; BigD616 and BigD247 in 2022; BigD522 in 2025).

## 4. Fit precedents

Each precedent below is accepted at IWBDR, found in that edition's program, and has its DOI confirmed through Crossref.

1. **"On Large-Scale Matrix-Matrix Multiplication on Compressed Structures"**
   - Authors: Sudhindra Gopal Krishna, Aditya Narasimhan, Sridhar Radhakrishnan, Richard Veras.
   - Edition: IWBDR-2 (2021), paper S15205.
   - DOI: 10.1109/BigData52589.2021.9671829.
   - Status: found in program (https://iwbdr.github.io/iwbdr21/); DOI confirmed.
   - Why it is a precedent: it computes directly on compressed representations (compressed sparse matrix and Compressed Binary Trees) without decompressing first (OpenAlex abstract), which is the closest IWBDR match to scoring 8-bit codes in place.

2. **"Machine Learning Platform for Extreme Scale Computing on Compressed IoT Data"**
   - Authors: Seshu Tirupathi et al. (20 authors).
   - Edition: IWBDR-3 (2022), paper S11201.
   - DOI: 10.1109/BigData55660.2022.10020540.
   - Status: found in program (https://iwbdr.github.io/iwbdr22/); DOI confirmed.
   - Why it is a precedent: it judges error-bounded lossy compression by the accuracy of a downstream analytic run on the compressed data. The abstract reports "an improvement of 9% in accuracy ... for AutoML models on lossy compressed data".

3. **"Lossy Compression to Reduce Latency of Local Image Transfer for Autonomous Off-Road Perception Systems"**
   - Authors: Max Faykus, Bradley Selee, Jon Calhoun, Melissa Smith.
   - Edition: IWBDR-3 (2022), paper S11202.
   - DOI: 10.1109/BigData55660.2022.10020267.
   - Status: found in program; DOI confirmed.
   - Why it is a precedent: lossy compression sits inside an AI pipeline. It is judged by task accuracy (mIoU) against compression ratio and by data-transfer speedup, which is the same "bytes moved versus answer quality" trade our paper makes. Co-author Jon Calhoun is on the IWBDR-6 PC.

Also relevant, but weaker:
- "LCFI: A Fault Injection Tool for Studying Lossy Compression Error Propagation in HPC Programs" (IWBDR-1, 10.1109/BigData50022.2020.9378104). It studies how lossy-compression error propagates through downstream programs.
- "Towards Guaranteeing Error Bound in DCT-based Lossy Compression" (IWBDR-3, 10.1109/BigData55660.2022.10020345). It treats a strict error-bound guarantee as the contribution.
- The IWBDR-3 invited talk "Compressed Data Direct Processing for Big Data Reduction" (Feng Zhang). It is a talk, not a paper, and has no DOI.

## 5. Evaluation norms (preliminary)

These are based only on abstracts (OpenAlex records for the DOIs above) and on one open full text, SDRBench (https://arxiv.org/pdf/2101.03201). Most IWBDR full texts are closed access according to OpenAlex.

- **Compression ratio and rate-distortion against SZ/ZFP-family baselines.**
  - SDRBench (IWBDR-1, full text) names the following metrics:
    - compression/decompression speed, compression ratio and PSNR
    - rate-distortion (bit rate vs. PSNR)
    - maximum absolute error, maximum point-wise relative error and SSIM
    - autocorrelation and distribution of compression errors
  - SDRBench compares SZ 2.1, ZFP 0.5.5 and SZ(Hybrid) on real scientific datasets, run on the Bebop server, using the Z-checker tool.
  - The IWBDR-2 neural-network paper reports PSNR at low bit rates and maximum point-wise error against SZ and ZFP.
  - The IWBDR-3 DCT paper reports compression ratio and rate distortion on "real-world HPC datasets".
  - The IWBDR-3 SZ-corruption paper reports compression ratio and PSNR.
- **Error-bound adherence as a claim.**
  - IWBDR-3 DCT paper: "precisely guaranteeing the user-defined error bound".
  - IWBDR-2 neural-network paper: "competitive in controlling maximum point-wise error".
  - IWBDR-1 LCFI: error propagation into program outputs.
- **Throughput and speedup over prior compressors on named hardware.**
  - IWBDR-5 SZ3_SIMD: "five CPUs and seven real-world HPC applications datasets", baselines vecSZ, SZ3.2 and SZ3.3, reporting compression ratio, prediction-and-quantization throughput speedup and total throughput speedup.
  - IWBDR-2 earthquake paper: "up to 13X performance improvement and a compression ratio of up to 251".
- **Downstream task quality for application papers.**
  - IWBDR-3 IoT platform: AutoML accuracy on lossy-compressed versus aggregated data.
  - IWBDR-3 perception: mIoU at each JPEG compression ratio, plus transfer-time speedups, on the Rellis-3D dataset.
- **The PC's own GPU compression work (not IWBDR papers).**
  - cuSZp (Yu et al.): "NVIDIA A100 GPU with 6 representative scientific datasets", end-to-end throughput versus cuSZ, compression ratio, reconstructed-data quality.
  - C-Coll (Z. Zhang et al., IPDPS 2024): SZx customized for MPI collectives, real-world scientific datasets.
  - FedCSpc: SZ3 inside federated learning, model accuracy, "a GPU cluster with 65 GPUs".
- **Not seen in any IWBDR abstract or full text read:**
  - a GPU compressor paper (SZ3_SIMD is CPU SIMD; its abstract mentions cuSZ only as the origin of dual quantization)
  - cuSZp or SZx as a baseline
  - embedding, vector-search or retrieval datasets
  - recall or top-k metrics

## 6. Searched and not found

- **IWBDR-6 review form or criteria.** Looked on https://mercury-hpg.github.io/IWBDR-6/, the CyberChair submission page (URL in Section 1) and https://bigdataieee.org/BigData2026/calls/workshops/. Not found. The only stated process is "at least three single-blind reviews".
- **Acceptance rates or submission counts for any IWBDR edition.** Looked on all five past-edition sites and the IWBDR-6 site. Not found.
- **IWBDR-4 accepted papers.** Looked on:
  - https://iwbdr.github.io/iwbdr23/ (no program) and its GitHub commit history (https://api.github.com/repos/iwbdr/iwbdr23/commits, last commit 2023-11-13)
  - https://bigdataieee.org/BigData2023/Workshops.html
  - the BigData 2023 program PDF (IWBDR-4 slot only, no papers)
  - https://bigdataieee.org/BigData2023/AcceptedPapers.html (no S38-prefixed workshop IDs)
  - the computer.org CSDL table of contents (https://www.computer.org/csdl/proceedings/bigdata/2023/1TUOf7Za4r6), which renders by JavaScript and returned no readable content
  - two web searches

  Not found.
- **DBLP.** Every request to dblp.org (tables of contents and API) returned an Anubis bot-protection page, so DBLP was not used. OpenAlex and Crossref were used instead.
- **IEEE Xplore.** Not queried directly. DOIs were taken from Crossref.
- **A BigData 2021 DOI for BigD312, "Prototyping: Sample Selection for Imbalanced Data" (E. Schwalb), listed in the IWBDR-2 program.** Searched Crossref. It returns only a CSCI 2021 paper with the same title and author (10.1109/CSCI54926.2021.00109). Not confirmed as the IWBDR paper.
- **An IWBDR paper on embeddings, vector search, nearest-neighbour search, KV caches, model weights or LLM data reduction.** Read the IWBDR-1, -2, -3 and -5 programs. None found. The nearest are the application papers in Section 4.
- **Vector-search, ANN-index or IR papers by IWBDR-6 chairs or PC members.**
  - OpenAlex title searches for "embedding" and "nearest neighbor" across all 19 names returned no vector-search paper by these people. The hits were namesakes or unrelated, apart from Sheng Di's EmbdC, which compresses embeddings and does not search them.
  - Searches for "KV cache", "vector search", "retrieval" and "LLM" were rate-limited (HTTP 429) or timed out and did not complete. This check is therefore partial.
- **The IWBDR-5 site's program titles.** https://apecs-lab.github.io/iwbdr25/pages/program.md gives only paper IDs, and its slot list (for example S01202 at 12:10) differs from the BigData 2025 schedule, which puts S01212 TensorNTT there. Titles were taken from the BigData 2025 schedule.
- **Full texts of the three fit precedents.** OpenAlex marks all three as closed access. Only abstracts were read.
