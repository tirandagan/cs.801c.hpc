The review report from reviewer #1:

*1: Is the paper relevant to the Workshop?
  [_] No
  [X] Yes

*2: How innovative is the paper?
  [_] 5 (Very innovative)
  [X] 4 (Innovative)
  [_] 3 (Marginally)
  [_] 2 (Not very much)
  [_] 1 (Not)
  [_] 0 (Not at all)

*3: How would you rate the technical quality of the paper?
  [_] 5 (Very high)
  [_] 4 (High)
  [_] 3 (Good)
  [X] 2 (Needs improvement)
  [_] 1 (Low)
  [_] 0 (Very low)

*4: How is the presentation?
  [_] 5 (Excellent)
  [_] 4 (Good)
  [_] 3 (Above average)
  [_] 2 (Below average)
  [_] 1 (Fair)
  [X] 0 (Poor)

*5: Is the paper of interest to Workshop users and practitioners?
  [_] 3 (Yes)
  [X] 2 (May be)
  [_] 1 (No)
  [_] 0 (Not applicable)

*6: What is your confidence in your review of this paper?
  [_] 2 (High)
  [X] 1 (Medium)
  [_] 0 (Low)

*7: Overall recommendation
  [_] 5 (Strong Accept: top quality)
  [_] 4 (Accept: a regular paper)
  [_] 3 (Weak Accept: could be a poster)
  [_] 2 (Weak Reject: don't like it, but won't argue to reject it)
  [X] 1 (Reject: will argue to reject it)
  [_] 0 (Strong Reject: hopeless)

*8: Detailed comments for the authors
  This paper describes and evaluates a fixed-rate compression idea for speeding up exact queries on GPUs. The idea is to lossily compress the data by a factor of 4 with a known error bound, perform an approximate search on the compressed data to find the top matches using a tolerance that accounts for the error bound, and then perform an exact search on only the candidates that were returned by the approximate search.

I like the presented idea and the performance results. Having said that, I think the paper writeup needs to be improved before it can be published.

In general, the paper is hard to read, does not flow well, and seems convoluted (for example, the Experimental Setup is one of the most complicated I have ever seen). Some of the tables are non-standard (e.g., Table II). The paper contains lots of (somewhat random) hypotheses, several of which are then refuted. The text and experiments contain random-looking floating-point (tolerance) values without explanation where they come from. The result section is too long and contains lots of unimportant experiments. Instead, it should focus on one aspect in each subsection. Overall, there are too many unimportant details that obfuscate the main points and contributions. The paper should focus on the key issues and leave out the rest to make it clearer and easier to follow.

Moreover, please write the paper for a broader audience. For example, start the introduction at a higher level. What is the domain and problem in layman's terms? Include an example early on. Moreover, please introduce/explain technical terms such as retrieval-augmented generation, pgvector, text embedding, FAISS, layered proximity graph, and inner-product retrieval. Basically, target a broader audience by teaching the readers about the topic so they, too, can understand and benefit from the paper even if they are not experts in the field.

Other comments:

Table I shows that your approach is really not SZ but some different algorithm that only shares the quantizer (and the idea of the side list, though it is implemented differently). Hence, I don't understand why the paper calls the algorithm SZ.

Section "C. The Query on the GPU" could use bullets that start with the name of each described version.

"8-bit SZ code" should probably be "8-bit quantization code" as you are only using SZ's quantizer, which uses an approach that predates SZ.

"A vector then occupies 1,536 bytes where it took 6,144." Doesn't the final size depend on number of exceptions?

"Only the side list varies with the data, and at the chosen epsilon it holds the exceptions of 7 of the 999,000 rows." Doesn't that depend on the data?

"The query is prescaled once, as c0 = q · μ and q′j = Δqj, and the coarse score of a row is ˜s = c0 + Σ︁j q′j kj." Why is this done? Please explain.

"rounding in its subtraction and division can enlarge the element error by a relative factor of at most 127.5 · 2−22." If this is a general statement, a proof is needed. If it only pertains to the tested inputs, please say so.

"five shuffle steps reduce the partial sums into lane 0. It uses no shared memory and no barrier." Strictly speaking, the synchronization (the mask) in the shuffles are barriers.

What does "which favors it by those microseconds" mean?

"counts as a hit if its exact score is at least the tenth exact score minus τ = 9.26×10−5." Why this tolerance?

It is unclear whether 1 or 4 GPUs were used in compute node.

Result section A is missing table with results.

Why the sentence "Read it this way."?

"At the same ε, SZ3 compresses the fp32 matrix by 4.58 to 5.10 times." What is the value of epsilon?

"Lossless compression of the fp32 values gains at most 1.20." Which lossless compressor was used to obtain this result?

========================================================
The review report from reviewer #2:

SECTION 1 : Comments to be Released to Author(s)

*1: Is the paper relevant to the Workshop?
[X] No
[_] Yes
*2: How innovative is the paper?
[_] 5 (Very innovative)
[_] 4 (Innovative)
[X] 3 (Marginally)
[_] 2 (Not very much)
[_] 1 (Not)
[_] 0 (Not at all)
*3: How would you rate the technical quality of the paper?
[_] 5 (Very high)
[_] 4 (High)
[X] 3 (Good)
[_] 2 (Needs improvement)
[_] 1 (Low)
[_] 0 (Very low)
*4: How is the presentation?
[_] 5 (Excellent)
[_] 4 (Good)
[X] 3 (Above average)
[_] 2 (Below average)
[_] 1 (Fair)
[_] 0 (Poor)
*5: Is the paper of interest to Workshop users and practitioners?
[X] 3 (Yes)
[_] 2 (May be)
[_] 1 (No)
[_] 0 (Not applicable)
*6: What is your confidence in your review of this paper?
[X] 2 (High)
[_] 1 (Medium)
[_] 0 (Low)
*7: Overall recommendation
[_] 5 (Strong Accept: top quality)
[_] 4 (Accept: a regular paper)
[X] 3 (Weak Accept: could be a poster)
[_] 2 (Weak Reject: don't like it, but won't argue to reject it)
[_] 1 (Reject: will argue to reject it)
[_] 0 (Strong Reject: hopeless)
*8: Detailed comments for the authors
In this paper, the authors present a GPU-accelerated exact search approach for top-10 nearest neighbor retrieval using 8-bit quantized embeddings instead of 32-bit floats, achieving a 75% reduction in data size. By leveraging error-bounded quantization codes, the method guarantees that the rescored candidates strictly contain the true top results. They evaluate their technique on a dataset of 1 million text embeddings across 1,000 queries, achieving 100% top-10 exactness with zero misses.

Strengths:

- demonstration that achieving a 75% reduction size can still give you a top 10
- detailed performance eval: the authors did a good job on the evaluation

Weaknesses:

- limited dataset evaluation: they only evaluate on one dataset, how much do we believe that this would work for other datasets
- they compare their GPU based approach against a CPU version which is not really fair
- no real evaluation on a RAG though they use it to motivate the paper

I'm between 3 (weak accept and accept). On one hand, I think that showing that you can achieve the same top-10 results using 8 bits instead of 32 bits is great but on the other hand, they only tested on one dataset and are comparing a GPU technique to a CPU technique (not really fair here).

Also I think this paper leads to other questions: 1) How does the accuracy change if we go to top 20, top 30, .... 2) Can we do 16 bits representation?

========================================================
The review report from reviewer #3:

*1: Is the paper relevant to the Workshop?
  [_] No
  [X] Yes

*2: How innovative is the paper?
  [_] 5 (Very innovative)
  [_] 4 (Innovative)
  [_] 3 (Marginally)
  [X] 2 (Not very much)
  [_] 1 (Not)
  [_] 0 (Not at all)

*3: How would you rate the technical quality of the paper?
  [_] 5 (Very high)
  [_] 4 (High)
  [X] 3 (Good)
  [_] 2 (Needs improvement)
  [_] 1 (Low)
  [_] 0 (Very low)

*4: How is the presentation?
  [_] 5 (Excellent)
  [_] 4 (Good)
  [X] 3 (Above average)
  [_] 2 (Below average)
  [_] 1 (Fair)
  [_] 0 (Poor)

*5: Is the paper of interest to Workshop users and practitioners?
  [_] 3 (Yes)
  [X] 2 (May be)
  [_] 1 (No)
  [_] 0 (Not applicable)

*6: What is your confidence in your review of this paper?
  [X] 2 (High)
  [_] 1 (Medium)
  [_] 0 (Low)

*7: Overall recommendation
  [_] 5 (Strong Accept: top quality)
  [_] 4 (Accept: a regular paper)
  [_] 3 (Weak Accept: could be a poster)
  [X] 2 (Weak Reject: don't like it, but won't argue to reject it)
  [_] 1 (Reject: will argue to reject it)
  [_] 0 (Strong Reject: hopeless)

*8: Detailed comments for the authors
  The paper stores embeddings as 8-bit codes, scans all of them on a GPU, and then rescores a few rows in fp32 to get the exact top 10. The work is done carefully, and I liked that the predictions were written down before the experiments and that failed predictions are reported too. My problem is mainly with the comparisons.

The speed numbers compare a full H100 GPU with HNSW running on one CPU core. That is not a fair fight. A full scan depends on memory bandwidth, and a GPU has far more of it than one core. So most of the 14x and 16x speedups come from the hardware, not from your method. It is true that HNSW misses some neighbors, and that is useful to show, but the speed claim only works because the index got one core. Please compare on the same GPU: a plain fp32 or fp16 exact scan (like FAISS GPU flat) and a GPU graph index like CAGRA. HNSW on all CPU cores would also help.

From Fig. 7, a plain fp32 scan on the same GPU already looks exact and only a little slower than your method. If that is right, the 8-bit code only saves about 10 to 15 percent. Please measure this directly and say it clearly, because that is the real gain from your idea.

Storing vectors in 8 bits is already common. FAISS has SQ8, many vector databases store int8 vectors, and some already scan int8 and then rescore extra rows. Your code is basically simple int8 quantization around the mean. Calling it the SZ quantizer doesn’t add much once prediction and entropy coding are removed. What is new is using the error bound to decide how many rows to rescore. The paper should say that plainly and compare with existing int8-plus-rescore systems.

The main GPU pipeline also keeps a full fp32 copy of the data on the GPU for rescoring, so it uses more GPU memory, not less. Only the PCIe version saves memory.

Matching the fp32 ranking exactly is not the same as getting better answers. Embeddings are already a rough measure of relevance, and the paper never checks if exact results help RAG answers. The example in the introduction is made up. Even a small test showing that missed neighbors change answers would help a lot.

========================================================
