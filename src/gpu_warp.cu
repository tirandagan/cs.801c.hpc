// gpu_warp.cu - one warp per candidate: the kernel the hypotheses are tested on.
//
// Mapping (spec v2 section 14). A block has 256 threads, eight warps, and each
// warp owns one candidate. Lane l of the warp accumulates elements l, l + 32,
// l + 64, ... in registers, so at every step the 32 lanes read 32 consecutive
// 4-byte words: one coalesced 128-byte transaction. Five __shfl_down_sync
// steps then fold the 32 partial sums into lane 0, which writes the score.
//
// There is no shared memory and no barrier, and one launch produces the final
// scores. That is deliberate: the bytes model predicts kernel time from bytes
// read, and a reduction with its own cost would be confounded with it.
//
// In int8 the same mapping runs over 384 packed words per candidate, 12 per
// lane; each word is unpacked into four codes and multiplied by four values of
// the host-prescaled query.
//
// Every launch of these kernels is in this file. two_stage and gpu_shard reach
// them through WarpScanner.

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>

#include "cuda_utils.h"
#include "kernels.h"
#include "timing.h"

namespace {

constexpr int          kWordsPerRow     = DIMS / 4;                // 384 packed words
constexpr unsigned int kThreadsPerBlock = WARPS_PER_BLOCK * WARP;  // 256

}  // namespace

// FP32 cosine: dot and candidate norm from the same bytes, read once.
__global__ void warp_score_fp32_kernel(const float* __restrict__ cands,
                                       const float* __restrict__ query, float query_norm,
                                       std::size_t n, float* __restrict__ scores) {
    const std::size_t cand =
        static_cast<std::size_t>(blockIdx.x) * WARPS_PER_BLOCK + threadIdx.x / WARP;
    const int lane = static_cast<int>(threadIdx.x % WARP);

    // `cand` is the same for all 32 lanes, so this guard is uniform within the
    // warp: either every lane loads or none does, and all of them reach the
    // shuffles below. Index arithmetic is widened before the multiply.
    float dot = 0.0f;
    float nn  = 0.0f;
    if (cand < n) {
        const float* c = cands + cand * DIMS;
        for (int i = lane; i < DIMS; i += WARP) {
            const float x = c[i];
            dot += query[i] * x;
            nn  += x * x;
        }
    }

    // 32 -> 16 -> 8 -> 4 -> 2 -> 1. The full mask is correct because every lane
    // of the warp holds a value (zero when the warp is out of range).
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        dot += __shfl_down_sync(0xffffffffu, dot, offset);
        nn  += __shfl_down_sync(0xffffffffu, nn, offset);
    }

    if (lane == 0 && cand < n) {
        scores[cand] = dot / (query_norm * sqrtf(nn));
    }
}

// Compressed-domain dot product: coarse = c0 + sum_d qscaled[d] * k[d]. The
// codes arrive as little-endian 32-bit words, code 4j in the low byte.
__global__ void warp_score_int8_kernel(const std::uint32_t* __restrict__ words,
                                       const float* __restrict__ qscaled, float c0,
                                       std::size_t n, float* __restrict__ scores) {
    const std::size_t cand =
        static_cast<std::size_t>(blockIdx.x) * WARPS_PER_BLOCK + threadIdx.x / WARP;
    const int lane = static_cast<int>(threadIdx.x % WARP);

    float acc = 0.0f;
    if (cand < n) {  // uniform within the warp, as above
        const std::uint32_t* w = words + cand * kWordsPerRow;
        for (int j = lane; j < kWordsPerRow; j += WARP) {
            const std::uint32_t v = w[j];
            const float*        s = qscaled + 4 * j;
            acc += s[0] * static_cast<float>(static_cast<std::int8_t>(v)) +
                   s[1] * static_cast<float>(static_cast<std::int8_t>(v >> 8)) +
                   s[2] * static_cast<float>(static_cast<std::int8_t>(v >> 16)) +
                   s[3] * static_cast<float>(static_cast<std::int8_t>(v >> 24));
        }
    }

    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }

    if (lane == 0 && cand < n) {
        scores[cand] = c0 + acc;
    }
}

// ---------------------------------------------------------------------------
// WarpScanner: the buffers and event pairs of one scan on the current device
// ---------------------------------------------------------------------------
struct WarpScanner::Impl {
    Format                      format;
    std::size_t                 capacity;
    DeviceBuffer<unsigned char> rows;    // FP32 values or packed codes
    DeviceBuffer<float>         query;   // q, or the prescaled query
    DeviceBuffer<float>         scores;
    float                       scalar    = 0.0f;  // |q|, or c0
    bool                        query_set = false;
    EventPair                   h2d;
    EventPair                   kernel;
    EventPair                   d2h;

    Impl(Format f, std::size_t capacity_rows)
        : format(f),
          capacity(capacity_rows),
          rows(capacity_rows * row_bytes(f)),
          query(static_cast<std::size_t>(DIMS)),
          scores(capacity_rows) {}
};

WarpScanner::WarpScanner(Format format, std::size_t capacity_rows) {
    if (capacity_rows == 0) {
        std::fprintf(stderr, "gpu_warp: a scan needs at least one candidate\n");
        std::exit(EXIT_FAILURE);
    }
    impl_ = std::make_unique<Impl>(format, capacity_rows);
}

WarpScanner::~WarpScanner() = default;

void WarpScanner::set_query(const float* query, float scalar) {
    CUDA_CHECK(cudaMemcpy(impl_->query.get(), query, impl_->query.size_bytes(),
                          cudaMemcpyHostToDevice));
    impl_->scalar    = scalar;
    impl_->query_set = true;
}

void WarpScanner::upload(const void* host_rows, std::size_t n) {
    if (n == 0 || n > impl_->capacity) {
        std::fprintf(stderr, "gpu_warp: upload of %zu rows into a scan of %zu\n", n,
                     impl_->capacity);
        std::exit(EXIT_FAILURE);
    }
    impl_->h2d.start();
    CUDA_CHECK(cudaMemcpy(impl_->rows.get(), host_rows, n * row_bytes(impl_->format),
                          cudaMemcpyHostToDevice));
    impl_->h2d.stop();
}

void WarpScanner::launch(std::size_t n, int batch_m) {
    const std::size_t blocks = (n + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    if (n == 0 || n > impl_->capacity || batch_m < 1 || !impl_->query_set ||
        blocks > static_cast<std::size_t>(INT_MAX)) {
        std::fprintf(stderr, "gpu_warp: invalid launch (n=%zu capacity=%zu batch=%d query=%d)\n",
                     n, impl_->capacity, batch_m, impl_->query_set ? 1 : 0);
        std::exit(EXIT_FAILURE);
    }
    const unsigned int grid   = static_cast<unsigned int>(blocks);
    const float*       query  = impl_->query.get();
    float*             scores = impl_->scores.get();
    const float        scalar = impl_->scalar;

    // batch_m > 1 only at N <= 10^4, where one launch is too short for the
    // event timer; the recorded span is divided by batch_m by the caller.
    impl_->kernel.start();
    if (impl_->format == Format::fp32) {
        const float* cands = static_cast<const float*>(static_cast<const void*>(impl_->rows.get()));
        for (int m = 0; m < batch_m; ++m) {
            warp_score_fp32_kernel<<<grid, kThreadsPerBlock>>>(cands, query, scalar, n, scores);
            CUDA_CHECK(cudaGetLastError());  // launch-configuration errors, per launch
        }
    } else {
        const std::uint32_t* words =
            static_cast<const std::uint32_t*>(static_cast<const void*>(impl_->rows.get()));
        for (int m = 0; m < batch_m; ++m) {
            warp_score_int8_kernel<<<grid, kThreadsPerBlock>>>(words, query, scalar, n, scores);
            CUDA_CHECK(cudaGetLastError());
        }
    }
    impl_->kernel.stop();  // execution errors surface when the pair is read
}

void WarpScanner::download(float* host_scores, std::size_t n) {
    if (n == 0 || n > impl_->capacity) {
        std::fprintf(stderr, "gpu_warp: download of %zu scores from a scan of %zu\n", n,
                     impl_->capacity);
        std::exit(EXIT_FAILURE);
    }
    impl_->d2h.start();
    CUDA_CHECK(cudaMemcpy(host_scores, impl_->scores.get(), n * sizeof(float),
                          cudaMemcpyDeviceToHost));
    impl_->d2h.stop();
}

WarpPassTimes WarpScanner::times() {
    WarpPassTimes t;
    t.h2d_ms    = impl_->h2d.ms();
    t.kernel_ms = impl_->kernel.ms();
    t.d2h_ms    = impl_->d2h.ms();
    return t;
}

void* WarpScanner::device_rows() {
    return impl_->rows.get();
}

void* WarpScanner::device_scores() {
    return impl_->scores.get();
}

std::size_t WarpScanner::capacity_rows() const {
    return impl_->capacity;
}

Format WarpScanner::format() const {
    return impl_->format;
}

// ---------------------------------------------------------------------------
// The gpu_warp arm
// ---------------------------------------------------------------------------
// One repetition is the complete streamed path: host-to-device copy of the
// candidates, the scan, device-to-host copy of the scores. Each phase has its
// own event pair; the three scopes are sums of these phases taken in analysis.
// The query is uploaded once, before the first repetition, and is in no scope.
void run_gpu_warp(const WarpJob& job, const RepSink& sink) {
    if (job.host_rows == nullptr || job.query == nullptr || job.scores == nullptr ||
        job.n == 0 || job.batch_m < 1) {
        std::fprintf(stderr, "gpu_warp: invalid job\n");
        std::exit(EXIT_FAILURE);
    }
    WarpScanner scan(job.format, job.n);
    scan.set_query(job.query, job.scalar);

    for (int rep = -job.warmup; rep < job.runs; ++rep) {
        const Clock::time_point begin = Clock::now();
        scan.upload(job.host_rows, job.n);
        scan.launch(job.n, job.batch_m);
        scan.download(job.scores, job.n);
        CUDA_CHECK(cudaDeviceSynchronize());  // the device is idle before the host clock stops
        const Clock::time_point end = Clock::now();

        const WarpPassTimes pass = scan.times();
        PhaseTimes          t;
        t.h2d_ms     = pass.h2d_ms;
        t.kernel1_ms = pass.kernel_ms / job.batch_m;
        t.d2h_ms     = pass.d2h_ms;
        t.total_ms   = ms_between(begin, end);
        sink(rep, t);
    }
}
