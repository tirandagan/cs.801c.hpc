// gpu_tree.cu - spec v1's 6 x 256 two-kernel design, kept as written.
//
// This is the course's shared-memory design (spec sections 5 to 12): six
// blocks per candidate, 256 threads per block, exactly one dimension per
// thread, an eight-level tree reduction in shared memory with a barrier after
// every level, and a second kernel that combines each candidate's six
// partials. Two kernels exist because separate blocks cannot __syncthreads()
// with one another.
//
// It is one ablation row and the code walked through in the talk. DO NOT
// OPTIMIZE IT: its value is that it is the original design, and its reduction
// overhead is exactly what the measured kernel (gpu_warp) avoids. A strided
// loop, a warp shuffle or a merged kernel here would delete the comparison.

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>

#include "cuda_utils.h"
#include "kernels.h"
#include "timing.h"

// Kernel 1: element-wise products, then the block's tree reduction.
// blockIdx.x = 45 gives candidate 7, chunk 3; thread 42 there handles
// dimension 3 * 256 + 42 = 810.
__global__ void tree_partials_kernel(const float* __restrict__ cands,
                                     const float* __restrict__ query, std::size_t n,
                                     float* __restrict__ partial_dot,
                                     float* __restrict__ partial_norm) {
    // Both arrays have the launched block size, from the one shared constant.
    __shared__ float shared_dot[THREADS_PER_BLOCK];
    __shared__ float shared_norm[THREADS_PER_BLOCK];

    const std::size_t cand  = blockIdx.x / BLOCKS_PER_CANDIDATE;
    const int         chunk = static_cast<int>(blockIdx.x % BLOCKS_PER_CANDIDATE);
    const int         tid   = static_cast<int>(threadIdx.x);
    const int         dim   = chunk * THREADS_PER_BLOCK + tid;

    // Guard the loads, not the thread: an out-of-range thread contributes 0.0f
    // and still reaches every barrier below. Returning early here would leave
    // the rest of the block waiting at __syncthreads().
    float x = 0.0f;
    float q = 0.0f;
    if (cand < n && dim < DIMS) {
        x = cands[cand * DIMS + dim];  // cand is size_t: the index is widened
        q = query[dim];
    }
    shared_dot[tid]  = q * x;
    shared_norm[tid] = x * x;
    __syncthreads();  // all 256 terms are visible before the first level

    // 256 -> 128 -> 64 -> 32 -> 16 -> 8 -> 4 -> 2 -> 1: eight levels.
    for (int stride = THREADS_PER_BLOCK / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_dot[tid]  += shared_dot[tid + stride];
            shared_norm[tid] += shared_norm[tid + stride];
        }
        // CRITICAL: this barrier stays outside the branch. Every thread of the
        // block must reach it at every level, including the threads that added
        // nothing; inside the branch it would be undefined behaviour.
        __syncthreads();
    }

    if (tid == 0 && cand < n) {
        partial_dot[blockIdx.x]  = shared_dot[0];
        partial_norm[blockIdx.x] = shared_norm[0];
    }
}

// Kernel 2: one thread per candidate adds its six partials and divides. There
// is no barrier in this kernel, so an early return is safe.
__global__ void tree_combine_kernel(const float* __restrict__ partial_dot,
                                    const float* __restrict__ partial_norm, float query_norm,
                                    std::size_t n, float* __restrict__ scores) {
    const std::size_t cand = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (cand >= n) {
        return;
    }
    float dot = 0.0f;
    float nn  = 0.0f;
    for (int chunk = 0; chunk < BLOCKS_PER_CANDIDATE; ++chunk) {
        dot += partial_dot[cand * BLOCKS_PER_CANDIDATE + chunk];
        nn  += partial_norm[cand * BLOCKS_PER_CANDIDATE + chunk];
    }
    scores[cand] = dot / (query_norm * sqrtf(nn));
}

void run_gpu_tree(const TreeJob& job, const RepSink& sink) {
    const std::size_t n       = job.n;
    const std::size_t blocks1 = n * BLOCKS_PER_CANDIDATE;
    const std::size_t blocks2 = (n + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    if (job.host_rows == nullptr || job.query == nullptr || job.scores == nullptr || n == 0 ||
        n > kTreeMaxCandidates || job.batch_m < 1 || blocks1 > static_cast<std::size_t>(INT_MAX)) {
        std::fprintf(stderr, "gpu_tree: invalid job (n=%zu, limit %zu, batch=%d)\n", n,
                     kTreeMaxCandidates, job.batch_m);
        std::exit(EXIT_FAILURE);
    }
    const unsigned int grid1 = static_cast<unsigned int>(blocks1);
    const unsigned int grid2 = static_cast<unsigned int>(blocks2);

    // Every buffer is owned here and freed on every exit path, the 6N partials
    // that travel between the two kernels included.
    DeviceBuffer<float> d_cands(n * DIMS);
    DeviceBuffer<float> d_query(static_cast<std::size_t>(DIMS));
    DeviceBuffer<float> d_partial_dot(blocks1);
    DeviceBuffer<float> d_partial_norm(blocks1);
    DeviceBuffer<float> d_scores(n);
    EventPair           h2d;
    EventPair           kernel1;
    EventPair           kernel2;
    EventPair           d2h;

    // The query is uploaded once, outside every timed region; its norm was
    // computed once on the host (spec section 11) and arrives by value.
    CUDA_CHECK(cudaMemcpy(d_query.get(), job.query, d_query.size_bytes(),
                          cudaMemcpyHostToDevice));

    for (int rep = -job.warmup; rep < job.runs; ++rep) {
        const Clock::time_point begin = Clock::now();

        h2d.start();
        CUDA_CHECK(cudaMemcpy(d_cands.get(), job.host_rows, d_cands.size_bytes(),
                              cudaMemcpyHostToDevice));
        h2d.stop();

        kernel1.start();
        for (int m = 0; m < job.batch_m; ++m) {
            tree_partials_kernel<<<grid1, THREADS_PER_BLOCK>>>(
                d_cands.get(), d_query.get(), n, d_partial_dot.get(), d_partial_norm.get());
            CUDA_CHECK(cudaGetLastError());
        }
        kernel1.stop();

        kernel2.start();
        for (int m = 0; m < job.batch_m; ++m) {
            tree_combine_kernel<<<grid2, THREADS_PER_BLOCK>>>(
                d_partial_dot.get(), d_partial_norm.get(), job.query_norm, n, d_scores.get());
            CUDA_CHECK(cudaGetLastError());
        }
        kernel2.stop();

        d2h.start();
        CUDA_CHECK(cudaMemcpy(job.scores, d_scores.get(), d_scores.size_bytes(),
                              cudaMemcpyDeviceToHost));
        d2h.stop();

        CUDA_CHECK(cudaDeviceSynchronize());  // before the host clock stops
        const Clock::time_point end = Clock::now();

        PhaseTimes t;
        t.h2d_ms     = h2d.ms();
        t.kernel1_ms = kernel1.ms() / job.batch_m;
        t.kernel2_ms = kernel2.ms() / job.batch_m;
        t.d2h_ms     = d2h.ms();
        t.total_ms   = ms_between(begin, end);
        sink(rep, t);
    }
}
