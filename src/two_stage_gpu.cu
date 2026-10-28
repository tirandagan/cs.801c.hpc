// two_stage_gpu.cu - selection on the device: the whole query on the GPU.
//
// The frozen two_stage arm sends all N coarse scores to the host, selects the
// window there (10.2 of its 11.2 ms at 10^6 in job C1), gathers the window's
// FP32 rows and sends them back. Here only the query goes to the device and
// only the window comes back:
//
//   K1  the scan: WarpScanner, C1's gpu_warp kernel, unchanged
//   K2  selection: the side-list correction (int8 arms), four 8-bit radix
//       passes that find the r-th largest score, one compaction pass that
//       lists every row of the window
//   K3  FP32 rescore of the listed rows, one warp per row, reading each row
//       from the device copy of the corpus or from pinned host memory over PCIe
//
// The window is the one two_stage.cpp selects on the host, row for row:
//   certified (window == 0): r = K, then every row whose coarse score, in
//     double, is at least c_(K) - 2 * delta (spec v2 section 22);
//   fixed (window == W): r = W, every row above the W-th score, then rows
//     equal to it in ascending row order until there are W.
// gpu_warp_topk applies the fixed rule with r = K to the FP32 scores.
//
// Radix select. A float maps to an unsigned key that orders as the float does.
// Pass p counts digit p (8 bits, most significant first) of every key whose
// higher digits equal the digits already chosen; the bucket holding the r-th
// largest key fixes digit p. Each block of a later pass recomputes the earlier
// choices from their histograms, so no launch is spent on bookkeeping and the
// host never waits for the device inside the query.
//
// The certified window can be wider than the rescore grid (the capacity X).
// Warps beyond the window's width exit at once; when the window is wider than
// X, the host learns it from the count it copies back and rescores the rest in
// a second pass, timed in the same repetition.
//
// Every launch of these kernels is in this file. main.cpp reaches them through
// GpuPipeline (kernels.h).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <vector>

#include "cuda_utils.h"
#include "data_gen.h"
#include "kernels.h"
#include "quantize.h"
#include "timing.h"
#include "validation.h"

namespace {

constexpr int           kRadixBits      = 8;
constexpr int           kBuckets        = 1 << kRadixBits;          // 256
constexpr int           kPasses         = 32 / kRadixBits;          // 4
constexpr unsigned int  kSelectThreads  = kBuckets;                 // one thread per bucket
constexpr unsigned int  kRescoreThreads = WARPS_PER_BLOCK * WARP;   // one warp per row
constexpr unsigned int  kSideThreads    = 256;
constexpr int           kBlocksPerSm    = 4;
constexpr std::uint32_t kNoDigit        = kBuckets;  // the lane holds no key of this pass

static_assert(kSelectThreads % WARP == 0, "selection kernels run whole warps");
static_assert(32 % kRadixBits == 0, "the passes cover the 32-bit key exactly");

}  // namespace

// Outside the anonymous namespace because GpuPipeline::Impl holds them.
// Written by the selection kernels and copied back at the head of the result.
struct SelectHeader {
    std::uint32_t count;      // rows in the window
    std::uint32_t nonfinite;  // non-finite scores seen by the first pass
    std::uint32_t tie_pass;   // 1 when rows equal to the r-th score were taken in row order
    std::uint32_t reserved;
    float         kth;        // the r-th largest score
    float         reserved2;
    double        threshold;  // certified: kth - 2 * delta, in double
};

struct SelectScratch {
    std::uint32_t hist[kPasses][kBuckets];
    SelectHeader  header;
};

struct SelectState {
    std::uint32_t prefix;     // the digits chosen so far, in place
    std::uint32_t remaining;  // rank of the target among the keys that match the prefix
    std::uint32_t equal;      // after the last pass: keys equal to the target
};

// Larger float, larger key. -0.0 orders just below +0.0, where the host's float
// comparison calls them equal; scores of exactly zero do not occur here.
__device__ __forceinline__ std::uint32_t order_key(float x) {
    const std::uint32_t u = __float_as_uint(x);
    return (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float key_float(std::uint32_t key) {
    return __uint_as_float((key & 0x80000000u) != 0u ? (key & 0x7fffffffu) : ~key);
}

// The choices of the first `passes` passes. Every thread of a block of
// kSelectThreads calls it and receives the same state. `suffix` holds kBuckets
// values and `pick` three; both are shared memory.
__device__ SelectState resolve_passes(const SelectScratch* scratch, int passes, std::uint32_t r,
                                      std::uint32_t* suffix, std::uint32_t* pick) {
    SelectState st{0u, r, 0u};
    const int   t = static_cast<int>(threadIdx.x);
    for (int p = 0; p < passes; ++p) {
        suffix[t] = scratch->hist[p][t];
        __syncthreads();
        // suffix[b] becomes the number of matching keys in buckets b .. 255.
        for (int offset = 1; offset < kBuckets; offset <<= 1) {
            const std::uint32_t add = t + offset < kBuckets ? suffix[t + offset] : 0u;
            __syncthreads();
            suffix[t] += add;
            __syncthreads();
        }
        // Exactly one bucket holds the target while 1 <= r <= the keys counted.
        const std::uint32_t above = t + 1 < kBuckets ? suffix[t + 1] : 0u;
        if (above < st.remaining && suffix[t] >= st.remaining) {
            pick[0] = static_cast<std::uint32_t>(t);
            pick[1] = above;
            pick[2] = suffix[t] - above;
        }
        __syncthreads();
        st.prefix |= pick[0] << (32 - kRadixBits * (p + 1));
        st.remaining -= pick[1];
        st.equal = pick[2];
        __syncthreads();  // the next pass rewrites suffix and pick
    }
    return st;
}

// Pass `pass` of the radix select. The loop runs over warp-aligned bases, so
// every lane of a warp makes the same iterations and the warp-wide match sees
// all 32 lanes.
__global__ void radix_histogram_kernel(const float* __restrict__ scores, std::size_t n,
                                       std::uint32_t r, int pass, SelectScratch* scratch) {
    __shared__ std::uint32_t suffix[kBuckets];
    __shared__ std::uint32_t pick[3];
    __shared__ std::uint32_t local[kBuckets];
    const SelectState st    = resolve_passes(scratch, pass, r, suffix, pick);
    const int         shift = 32 - kRadixBits * (pass + 1);
    const std::uint32_t mask = pass == 0 ? 0u : ~0u << (32 - kRadixBits * pass);
    local[threadIdx.x]       = 0u;
    __syncthreads();

    const int         lane      = static_cast<int>(threadIdx.x % WARP);
    const std::size_t stride    = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    std::uint32_t     nonfinite = 0u;
    for (std::size_t base = static_cast<std::size_t>(blockIdx.x) * blockDim.x + (threadIdx.x - lane);
         base < n; base += stride) {
        const std::size_t i     = base + lane;
        std::uint32_t     digit = kNoDigit;
        if (i < n) {
            const float x = scores[i];
            nonfinite += isfinite(x) ? 0u : 1u;
            const std::uint32_t key = order_key(x);
            if ((key & mask) == st.prefix) {
                digit = (key >> shift) & static_cast<std::uint32_t>(kBuckets - 1);
            }
        }
        // Lanes with the same digit add once, through the lowest of them.
        const unsigned int peers = __match_any_sync(0xffffffffu, digit);
        if (digit != kNoDigit && lane == __ffs(static_cast<int>(peers)) - 1) {
            atomicAdd(&local[digit], static_cast<std::uint32_t>(__popc(peers)));
        }
    }
    __syncthreads();
    if (local[threadIdx.x] != 0u) {
        atomicAdd(&scratch->hist[pass][threadIdx.x], local[threadIdx.x]);
    }
    if (pass == 0) {
        for (int offset = WARP / 2; offset > 0; offset >>= 1) {
            nonfinite += __shfl_down_sync(0xffffffffu, nonfinite, offset);
        }
        if (lane == 0 && nonfinite != 0u) {
            atomicAdd(&scratch->header.nonfinite, nonfinite);
        }
    }
}

// Lists the window: one atomic per warp reserves the warp's slots.
__global__ void compact_kernel(const float* __restrict__ scores, std::size_t n, std::uint32_t r,
                               bool certified, double two_delta, SelectScratch* scratch,
                               std::uint32_t* __restrict__ list) {
    __shared__ std::uint32_t suffix[kBuckets];
    __shared__ std::uint32_t pick[3];
    const SelectState st        = resolve_passes(scratch, kPasses, r, suffix, pick);
    const float       kth       = key_float(st.prefix);
    const double      threshold = static_cast<double>(kth) - two_delta;  // as two_stage.cpp forms it
    const bool        all_ties  = st.remaining == st.equal;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        scratch->header.kth       = kth;
        scratch->header.threshold = certified ? threshold : 0.0;
    }

    const int         lane   = static_cast<int>(threadIdx.x % WARP);
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t base = static_cast<std::size_t>(blockIdx.x) * blockDim.x + (threadIdx.x - lane);
         base < n; base += stride) {
        const std::size_t i    = base + lane;
        bool              take = false;
        if (i < n) {
            const float x = scores[i];
            if (certified) {
                take = static_cast<double>(x) >= threshold;
            } else {
                const std::uint32_t key = order_key(x);
                take = key > st.prefix || (all_ties && key == st.prefix);
            }
        }
        const unsigned int ballot = __ballot_sync(0xffffffffu, take);
        if (ballot != 0u) {  // uniform within the warp
            std::uint32_t first = 0u;
            if (lane == 0) {
                first = atomicAdd(&scratch->header.count, static_cast<std::uint32_t>(__popc(ballot)));
            }
            first = __shfl_sync(0xffffffffu, first, 0);
            if (take) {
                list[first + static_cast<std::uint32_t>(__popc(ballot & ((1u << lane) - 1u)))] =
                    static_cast<std::uint32_t>(i);
            }
        }
    }
}

// Fixed widths only, and only when more rows equal the r-th score than the
// window has room for: takes the lowest-numbered of them, as the host's row
// tie rule does. One block walks the rows in order; it returns at once when
// the compaction took every tie, which is the usual case.
__global__ void tie_kernel(const float* __restrict__ scores, std::size_t n, std::uint32_t r,
                           SelectScratch* scratch, std::uint32_t* __restrict__ list) {
    __shared__ std::uint32_t suffix[kBuckets];
    __shared__ std::uint32_t pick[3];
    __shared__ std::uint32_t warp_total[kSelectThreads / WARP];
    __shared__ std::uint32_t start;
    const SelectState st = resolve_passes(scratch, kPasses, r, suffix, pick);
    if (st.remaining == st.equal) {
        return;  // uniform in the block
    }
    if (threadIdx.x == 0) {
        start                     = scratch->header.count;
        scratch->header.tie_pass  = 1u;
    }
    __syncthreads();

    const int     lane  = static_cast<int>(threadIdx.x % WARP);
    const int     warp  = static_cast<int>(threadIdx.x / WARP);
    std::uint32_t taken = 0u;  // the same in every thread
    for (std::size_t base = 0; base < n && taken < st.remaining; base += blockDim.x) {
        const std::size_t  i      = base + threadIdx.x;
        const bool         equal  = i < n && order_key(scores[i]) == st.prefix;
        const unsigned int ballot = __ballot_sync(0xffffffffu, equal);
        if (lane == 0) {
            warp_total[warp] = static_cast<std::uint32_t>(__popc(ballot));
        }
        __syncthreads();
        std::uint32_t before = 0u, tile = 0u;
        for (int w = 0; w < static_cast<int>(kSelectThreads / WARP); ++w) {
            before += w < warp ? warp_total[w] : 0u;
            tile += warp_total[w];
        }
        const std::uint32_t rank =
            taken + before + static_cast<std::uint32_t>(__popc(ballot & ((1u << lane) - 1u)));
        if (equal && rank < st.remaining) {
            list[start + rank] = static_cast<std::uint32_t>(i);
        }
        taken += tile;
        __syncthreads();  // the next tile rewrites warp_total
    }
    if (threadIdx.x == 0) {
        scratch->header.count = start + st.remaining;
    }
}

// The int8 arms: each exception adds q_d * residual to its row's coarse score,
// in the host's order and with the host's arithmetic (one product and one sum
// in double, unfused, then one rounding to float). One thread per row.
__global__ void side_list_kernel(float* __restrict__ scores, const std::uint32_t* __restrict__ group_row,
                                 const std::uint32_t* __restrict__ group_begin, std::uint32_t groups,
                                 const std::uint32_t* __restrict__ dims,
                                 const float* __restrict__ residuals, const float* __restrict__ query) {
    const std::uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) {
        return;
    }
    const std::uint32_t row = group_row[g];
    float               s   = scores[row];
    for (std::uint32_t e = group_begin[g]; e < group_begin[g + 1]; ++e) {
        s = static_cast<float>(__dadd_rn(static_cast<double>(s),
                                         __dmul_rn(static_cast<double>(query[dims[e]]),
                                                   static_cast<double>(residuals[e]))));
    }
    scores[row] = s;
}

// FP32 cosine of the listed rows in slots [slot_begin, min(count, slot_limit)).
// The arithmetic is warp_score_fp32_kernel's. A warp whose slot is past the
// end returns as a whole, and there is no barrier.
__global__ void rescore_kernel(const std::uint32_t* __restrict__ list, const SelectScratch* scratch,
                               std::uint32_t slot_begin, std::uint32_t slot_limit,
                               const float* __restrict__ rows, const float* __restrict__ query,
                               float query_norm, SelectHeader* out_header,
                               std::uint32_t* __restrict__ out_rows, float* __restrict__ out_scores) {
    if (out_header != nullptr && blockIdx.x == 0 && threadIdx.x == 0) {
        *out_header = scratch->header;
    }
    const std::uint32_t count = scratch->header.count;
    const std::uint32_t end   = count < slot_limit ? count : slot_limit;
    const std::size_t   slot  = slot_begin +
                             static_cast<std::size_t>(blockIdx.x) * WARPS_PER_BLOCK + threadIdx.x / WARP;
    const int lane = static_cast<int>(threadIdx.x % WARP);
    if (slot >= end) {
        return;
    }
    const std::uint32_t row = list[slot];
    const float*        c   = rows + static_cast<std::size_t>(row) * DIMS;
    float               dot = 0.0f;
    float               nn  = 0.0f;
    for (int i = lane; i < DIMS; i += WARP) {
        const float x = c[i];
        dot += query[i] * x;
        nn  += x * x;
    }
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        dot += __shfl_down_sync(0xffffffffu, dot, offset);
        nn  += __shfl_down_sync(0xffffffffu, nn, offset);
    }
    if (lane == 0) {
        out_rows[slot - slot_begin]   = row;
        out_scores[slot - slot_begin] = dot / (query_norm * sqrtf(nn));
    }
}

// gpu_warp_topk: the K listed rows and their scan scores, nothing recomputed.
__global__ void gather_top_kernel(const std::uint32_t* __restrict__ list, const SelectScratch* scratch,
                                  std::uint32_t limit, const float* __restrict__ scores,
                                  SelectHeader* out_header, std::uint32_t* __restrict__ out_rows,
                                  float* __restrict__ out_scores) {
    const std::uint32_t slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot == 0) {
        *out_header = scratch->header;
    }
    const std::uint32_t count = scratch->header.count;
    if (slot < (count < limit ? count : limit)) {
        out_rows[slot]   = list[slot];
        out_scores[slot] = scores[list[slot]];
    }
}

// ---------------------------------------------------------------------------
// GpuPipeline
// ---------------------------------------------------------------------------
struct GpuPipeline::Impl {
    PipelineSetup                setup;
    bool                         reduced   = true;   // the two_stage_gpu arms
    bool                         certified = false;
    std::uint32_t                rank      = 0;      // r: K, or the fixed width W
    std::size_t                  capacity  = 0;      // slots of the first rescore pass
    unsigned int                 radix_blocks = 1;
    std::unique_ptr<WarpScanner> scan;
    DeviceBuffer<float>          rows_copy;            // two_stage_gpu_res
    const float*                 rows_device = nullptr;  // where the rescore reads rows
    DeviceBuffer<float>          query;                // exact q
    DeviceBuffer<std::uint32_t>  group_row;            // side list, grouped by row
    DeviceBuffer<std::uint32_t>  group_begin;
    DeviceBuffer<std::uint32_t>  side_dims;
    DeviceBuffer<float>          side_residuals;
    std::uint32_t                groups = 0;
    DeviceBuffer<SelectScratch>  scratch;
    DeviceBuffer<std::uint32_t>  list;                 // capacity n: compaction never overflows
    DeviceBuffer<unsigned char>  result;               // header, capacity rows, capacity scores
    PinnedBuffer<unsigned char>  result_host;
    DeviceBuffer<std::uint32_t>  overflow_rows;        // certified only
    DeviceBuffer<float>          overflow_scores;
    PinnedBuffer<std::uint32_t>  overflow_rows_host;
    PinnedBuffer<float>          overflow_scores_host;
    PinnedBuffer<float>          staging;              // q' then q
    std::vector<std::uint32_t>   position;
    EventPair                    h2d;
    EventPair                    select;
    EventPair                    rescore;
    EventPair                    rescore_fallback;
    EventPair                    d2h;
    EventPair                    d2h_fallback;

    SelectHeader*  result_header() { return reinterpret_cast<SelectHeader*>(result.get()); }
    std::uint32_t* result_rows() {
        return reinterpret_cast<std::uint32_t*>(result.get() + sizeof(SelectHeader));
    }
    float* result_scores() {
        return reinterpret_cast<float*>(result.get() + sizeof(SelectHeader) +
                                        capacity * sizeof(std::uint32_t));
    }
    const std::uint32_t* host_rows_out() const {
        return reinterpret_cast<const std::uint32_t*>(result_host.get() + sizeof(SelectHeader));
    }
    const float* host_scores_out() const {
        return reinterpret_cast<const float*>(result_host.get() + sizeof(SelectHeader) +
                                              capacity * sizeof(std::uint32_t));
    }
};

namespace {

[[noreturn]] void pipeline_die(const char* message) {
    std::fprintf(stderr, "gpu pipeline: %s\n", message);
    std::exit(EXIT_FAILURE);
}

unsigned int blocks_for(std::size_t items, unsigned int threads) {
    return static_cast<unsigned int>((items + threads - 1) / threads);
}

}  // namespace

GpuPipeline::GpuPipeline(const PipelineSetup& setup) : impl_(std::make_unique<Impl>()) {
    Impl&             m = *impl_;
    const std::size_t n = setup.n;
    m.setup             = setup;
    m.reduced           = setup.kind != PipelineKind::gpu_warp_topk;
    m.certified         = m.reduced && setup.window == 0;
    const std::size_t k = static_cast<std::size_t>(setup.k);

    if (setup.host_rows == nullptr || n == 0 || setup.k < 1 || k > n ||
        n > static_cast<std::size_t>(UINT32_MAX)) {
        pipeline_die("invalid setup (rows, n or k)");
    }
    if (m.reduced && (setup.host_codes == nullptr || setup.centre == nullptr ||
                      !(setup.delta > 0.0f) || !(setup.eps > 0.0) ||
                      (setup.side_count > 0 && setup.side == nullptr))) {
        pipeline_die("invalid setup (codes, centre, delta, eps or side list)");
    }
    if (m.certified && (setup.capacity < k || setup.capacity > n)) {
        pipeline_die("the capacity of a certified window must lie in [K, n]");
    }
    if (m.reduced && !m.certified && (setup.window < k || setup.window > n)) {
        pipeline_die("a fixed window must lie in [K, n]");
    }
    m.rank     = static_cast<std::uint32_t>(m.reduced && !m.certified ? setup.window : k);
    m.capacity = m.certified ? setup.capacity : static_cast<std::size_t>(m.rank);

    int device = 0, sms = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    m.radix_blocks = std::max(1u, std::min(blocks_for(n, kSelectThreads),
                                           static_cast<unsigned int>(sms * kBlocksPerSm)));

    // Resident inputs: uploaded once, outside every phase.
    if (m.reduced) {
        m.scan = std::make_unique<WarpScanner>(Format::int8, n);
        m.scan->upload(setup.host_codes, n);
        if (setup.kind == PipelineKind::two_stage_gpu_res) {
            m.rows_copy.allocate(n * DIMS);
            CUDA_CHECK(cudaMemcpy(m.rows_copy.get(), setup.host_rows, n * DIMS * sizeof(float),
                                  cudaMemcpyHostToDevice));
            m.rows_device = m.rows_copy.get();
        } else {
            // Zero-copy: the kernel reads the pinned rows over PCIe. No fallback
            // to a copy: an arm that quietly read device memory would be the other arm.
            int unified = 0;
            CUDA_CHECK(cudaDeviceGetAttribute(&unified, cudaDevAttrUnifiedAddressing, device));
            if (unified == 0) {
                pipeline_die("two_stage_gpu needs unified addressing to read pinned rows");
            }
            void* mapped = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&mapped, const_cast<float*>(setup.host_rows), 0));
            m.rows_device = static_cast<const float*>(mapped);
        }
        m.query.allocate(static_cast<std::size_t>(DIMS));

        // The side list grouped by row, so one thread applies a row's entries in order.
        std::vector<std::uint32_t> group_row, group_begin, dims;
        std::vector<float>         residuals;
        for (std::size_t i = 0; i < setup.side_count; ++i) {
            const Sz8Exception& e = setup.side[i];
            if (i > 0 && e.row < setup.side[i - 1].row) {
                pipeline_die("the side list must be sorted by row");
            }
            if (i == 0 || e.row != setup.side[i - 1].row) {
                group_row.push_back(e.row);
                group_begin.push_back(static_cast<std::uint32_t>(i));
            }
            dims.push_back(e.dim);
            residuals.push_back(e.residual);
        }
        group_begin.push_back(static_cast<std::uint32_t>(setup.side_count));
        m.groups = static_cast<std::uint32_t>(group_row.size());
        if (m.groups > 0) {
            m.group_row.allocate(group_row.size());
            m.group_begin.allocate(group_begin.size());
            m.side_dims.allocate(dims.size());
            m.side_residuals.allocate(residuals.size());
            CUDA_CHECK(cudaMemcpy(m.group_row.get(), group_row.data(),
                                  group_row.size() * sizeof(std::uint32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(m.group_begin.get(), group_begin.data(),
                                  group_begin.size() * sizeof(std::uint32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(m.side_dims.get(), dims.data(), dims.size() * sizeof(std::uint32_t),
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(m.side_residuals.get(), residuals.data(),
                                  residuals.size() * sizeof(float), cudaMemcpyHostToDevice));
        }
    } else {
        m.scan = std::make_unique<WarpScanner>(Format::fp32, n);
        m.scan->upload(setup.host_rows, n);
    }
    gpu_synchronize();
    m.scan->times();  // clears the upload's pair: setup, not a phase

    m.scratch.allocate(1);
    m.list.allocate(n);
    const std::size_t result_bytes =
        sizeof(SelectHeader) + m.capacity * (sizeof(std::uint32_t) + sizeof(float));
    m.result.allocate(result_bytes);
    m.result_host.allocate(result_bytes);
    if (m.certified) {
        m.overflow_rows.allocate(n);
        m.overflow_scores.allocate(n);
        m.overflow_rows_host.allocate(n);
        m.overflow_scores_host.allocate(n);
    }
    m.staging.allocate(2 * static_cast<std::size_t>(DIMS));
    m.position.reserve(m.capacity);
}

GpuPipeline::~GpuPipeline() = default;

std::size_t GpuPipeline::capacity() const {
    return impl_->capacity;
}

void GpuPipeline::query(const float* q, PhaseTimes& t, PipelineAnswer& a) {
    Impl&                m = *impl_;
    const PipelineSetup& s = m.setup;
    const std::size_t    n = s.n;
    t                      = PhaseTimes{};
    const Clock::time_point begin = Clock::now();

    // Host: the query's prescale, as main.cpp computes it for two_stage.
    float* const qscaled = m.staging.get();
    float* const qexact  = m.staging.get() + DIMS;
    std::memcpy(qexact, q, static_cast<std::size_t>(DIMS) * sizeof(float));
    const float query_norm = query_norm_once(q);
    float       c0         = 0.0f;
    double      two_delta  = 0.0;
    if (m.reduced) {
        c0        = sz8_prescale_query(q, s.centre, s.delta, qscaled);
        two_delta = 2.0 * certified_delta(s.eps, query_l1_norm(q), static_cast<double>(c0),
                                          static_cast<double>(s.delta));
    }
    const Clock::time_point prescale_end = Clock::now();

    // The query in: q' for the scan and q for the corrections and the rescore.
    m.h2d.start();
    if (m.reduced) {
        m.scan->set_query(qscaled, c0);
        CUDA_CHECK(cudaMemcpy(m.query.get(), qexact, static_cast<std::size_t>(DIMS) * sizeof(float),
                              cudaMemcpyHostToDevice));
    } else {
        m.scan->set_query(qexact, query_norm);
    }
    m.h2d.stop();

    // K1: the scan.
    m.scan->launch(n, 1);

    // K2: selection.
    float* const          scores  = static_cast<float*>(m.scan->device_scores());
    SelectScratch* const  scratch = m.scratch.get();
    std::uint32_t* const  list    = m.list.get();
    const std::uint32_t   cap     = static_cast<std::uint32_t>(m.capacity);
    m.select.start();
    CUDA_CHECK(cudaMemsetAsync(scratch, 0, sizeof(SelectScratch)));
    if (m.groups > 0) {
        side_list_kernel<<<blocks_for(m.groups, kSideThreads), kSideThreads>>>(
            scores, m.group_row.get(), m.group_begin.get(), m.groups, m.side_dims.get(),
            m.side_residuals.get(), m.query.get());
        CUDA_CHECK(cudaGetLastError());
    }
    for (int pass = 0; pass < kPasses; ++pass) {
        radix_histogram_kernel<<<m.radix_blocks, kSelectThreads>>>(scores, n, m.rank, pass, scratch);
        CUDA_CHECK(cudaGetLastError());
    }
    compact_kernel<<<m.radix_blocks, kSelectThreads>>>(scores, n, m.rank, m.certified, two_delta,
                                                       scratch, list);
    CUDA_CHECK(cudaGetLastError());
    if (!m.certified) {
        tie_kernel<<<1, kSelectThreads>>>(scores, n, m.rank, scratch, list);
        CUDA_CHECK(cudaGetLastError());
    }
    if (!m.reduced) {
        gather_top_kernel<<<blocks_for(cap, kSelectThreads), kSelectThreads>>>(
            list, scratch, cap, scores, m.result_header(), m.result_rows(), m.result_scores());
        CUDA_CHECK(cudaGetLastError());
    }
    m.select.stop();

    // K3: the exact rescore of the window's first `capacity` rows.
    if (m.reduced) {
        m.rescore.start();
        rescore_kernel<<<blocks_for(cap, WARPS_PER_BLOCK), kRescoreThreads>>>(
            list, scratch, 0u, cap, m.rows_device, m.query.get(), query_norm, m.result_header(),
            m.result_rows(), m.result_scores());
        CUDA_CHECK(cudaGetLastError());
        m.rescore.stop();
    }

    // The window back: header, rows and scores in one copy.
    m.d2h.start();
    CUDA_CHECK(cudaMemcpy(m.result_host.get(), m.result.get(), m.result.size_bytes(),
                          cudaMemcpyDeviceToHost));
    m.d2h.stop();
    SelectHeader header;
    std::memcpy(&header, m.result_host.get(), sizeof header);
    if (header.nonfinite != 0u) {
        std::fprintf(stderr, "gpu pipeline: the scan returned %u non-finite scores\n", header.nonfinite);
        std::exit(EXIT_FAILURE);
    }
    const std::size_t count = header.count;
    if ((!m.certified && count != m.rank) || count < static_cast<std::size_t>(s.k) || count > n) {
        std::fprintf(stderr, "gpu pipeline: the selection listed %zu rows (rank %u, k %d)\n", count,
                     m.rank, s.k);
        std::exit(EXIT_FAILURE);
    }

    // Fallback: a certified window wider than the capacity is finished in a second pass.
    const std::size_t first = std::min(count, m.capacity);
    const std::size_t extra = count - first;
    a.fallback              = extra > 0;
    if (a.fallback) {
        m.rescore_fallback.start();
        rescore_kernel<<<blocks_for(extra, WARPS_PER_BLOCK), kRescoreThreads>>>(
            list, scratch, cap, static_cast<std::uint32_t>(count), m.rows_device, m.query.get(),
            query_norm, nullptr, m.overflow_rows.get(), m.overflow_scores.get());
        CUDA_CHECK(cudaGetLastError());
        m.rescore_fallback.stop();
        m.d2h_fallback.start();
        CUDA_CHECK(cudaMemcpy(m.overflow_rows_host.get(), m.overflow_rows.get(),
                              extra * sizeof(std::uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(m.overflow_scores_host.get(), m.overflow_scores.get(),
                              extra * sizeof(float), cudaMemcpyDeviceToHost));
        m.d2h_fallback.stop();
    }

    // Host: the final top K over the window's exact scores, ties to the lower row.
    const Clock::time_point final_begin = Clock::now();
    a.window.assign(m.host_rows_out(), m.host_rows_out() + first);
    a.window_scores.assign(m.host_scores_out(), m.host_scores_out() + first);
    if (extra > 0) {
        a.window.insert(a.window.end(), m.overflow_rows_host.get(), m.overflow_rows_host.get() + extra);
        a.window_scores.insert(a.window_scores.end(), m.overflow_scores_host.get(),
                               m.overflow_scores_host.get() + extra);
    }
    m.position.resize(count);
    std::iota(m.position.begin(), m.position.end(), 0u);
    const float*         exact = a.window_scores.data();
    const std::uint32_t* rows  = a.window.data();
    std::partial_sort(m.position.begin(), m.position.begin() + s.k, m.position.end(),
                      [exact, rows](std::uint32_t x, std::uint32_t y) {
                          return exact[x] > exact[y] || (exact[x] == exact[y] && rows[x] < rows[y]);
                      });
    a.top_k.resize(static_cast<std::size_t>(s.k));
    a.top_scores.resize(static_cast<std::size_t>(s.k));
    for (int i = 0; i < s.k; ++i) {
        a.top_k[static_cast<std::size_t>(i)]      = rows[m.position[static_cast<std::size_t>(i)]];
        a.top_scores[static_cast<std::size_t>(i)] = exact[m.position[static_cast<std::size_t>(i)]];
    }
    const Clock::time_point final_end = Clock::now();

    gpu_synchronize();  // the device is idle before the host clock stops
    const Clock::time_point end = Clock::now();

    a.tie_pass   = header.tie_pass != 0u;
    a.kth_coarse = m.reduced ? header.kth : 0.0f;
    a.threshold  = m.certified ? header.threshold : 0.0;

    const WarpPassTimes scan = m.scan->times();
    t.h2d_ms     = m.h2d.ms();
    t.kernel1_ms = scan.kernel_ms;
    t.kernel2_ms = m.select.ms();
    t.rescore_ms = m.rescore.ms() + m.rescore_fallback.ms();
    t.d2h2_ms    = m.d2h.ms() + m.d2h_fallback.ms();
    t.select_ms  = ms_between(begin, prescale_end) + ms_between(final_begin, final_end);
    t.total_ms   = ms_between(begin, end);
}
