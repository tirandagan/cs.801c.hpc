// gpu_shard.cu - gpu_warp over equal shards on several devices (H7).
//
// The corpus is split into g contiguous shards, one per device. One OpenMP
// thread per device launches gpu_warp on its shard and copies its scores back;
// each device has its own buffers and its own event pairs. Wall time is taken
// around the parallel region, from the moment every thread is ready to the
// moment every device has synchronized. That is the `resident` scope: the
// candidates are on the devices before the clock starts.
//
// This shard-per-device shape is what the final project distributes across
// MPI ranks.
//
// Where the rows come from. At the sizes of the shard sweep (4 x 10^6 FP32
// vectors, 4 x 10^7 codes) host copies would dominate the job, so each device
// fills its own shard with the counter-based generator of data_gen.h (spec v2
// section 24). Row r of the corpus is the same whatever g is, so strong
// scaling compares the same data. --validate runs that fill at small N,
// copies it back and compares it byte for byte with the host's copy of the
// same generator, and also runs the host-data path.
//
// The device-side int8 fill uses a zero centre (the generator is symmetric
// about zero) and cannot store exceptions; it counts saturated elements and
// the run stops if there is one.

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include <omp.h>

#include "cuda_utils.h"
#include "data_gen.h"
#include "kernels.h"
#include "timing.h"

namespace {

constexpr unsigned int kFillThreadsPerBlock = WARPS_PER_BLOCK * WARP;  // 256

}  // namespace

// One warp per row, like the scan. Pass 1 sums the squares of the row's raw
// integers (an exact integer sum, so the reduction order cannot matter); pass 2
// regenerates each integer and scales it by the row's inverse norm.
__global__ void shard_fill_fp32_kernel(float* __restrict__ rows, std::size_t n_local,
                                       std::uint64_t first_row, std::uint32_t seed) {
    const std::size_t cand =
        static_cast<std::size_t>(blockIdx.x) * WARPS_PER_BLOCK + threadIdx.x / WARP;
    const int           lane = static_cast<int>(threadIdx.x % WARP);
    const std::uint64_t row  = first_row + cand;

    unsigned int sum_squares = 0;
    if (cand < n_local) {  // uniform within the warp
        for (int d = lane; d < DIMS; d += WARP) {
            const int raw = counter_raw(seed, row, d);
            sum_squares += static_cast<unsigned int>(raw * raw);
        }
    }
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        sum_squares += __shfl_down_sync(0xffffffffu, sum_squares, offset);
    }
    sum_squares = __shfl_sync(0xffffffffu, sum_squares, 0);  // lane 0's total to every lane

    if (cand < n_local) {
        const double inv_norm = inverse_norm(sum_squares);
        float*       out      = rows + cand * DIMS;
        for (int d = lane; d < DIMS; d += WARP) {
            out[d] = unit_value(counter_raw(seed, row, d), inv_norm);
        }
    }
}

// The same rows, quantized on the device with a zero centre. Arithmetic
// matches sz8_encode_with_centre (include/quantize.h) element for element:
// divide, round half to even, clamp.
__global__ void shard_fill_int8_kernel(std::int8_t* __restrict__ codes, std::size_t n_local,
                                       std::uint64_t first_row, std::uint32_t seed, float delta,
                                       unsigned int* __restrict__ saturated) {
    const std::size_t cand =
        static_cast<std::size_t>(blockIdx.x) * WARPS_PER_BLOCK + threadIdx.x / WARP;
    const int           lane = static_cast<int>(threadIdx.x % WARP);
    const std::uint64_t row  = first_row + cand;

    unsigned int sum_squares = 0;
    if (cand < n_local) {
        for (int d = lane; d < DIMS; d += WARP) {
            const int raw = counter_raw(seed, row, d);
            sum_squares += static_cast<unsigned int>(raw * raw);
        }
    }
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        sum_squares += __shfl_down_sync(0xffffffffu, sum_squares, offset);
    }
    sum_squares = __shfl_sync(0xffffffffu, sum_squares, 0);

    if (cand < n_local) {
        const double inv_norm = inverse_norm(sum_squares);
        std::int8_t* out      = codes + cand * DIMS;
        unsigned int clipped  = 0;
        for (int d = lane; d < DIMS; d += WARP) {
            const float x   = unit_value(counter_raw(seed, row, d), inv_norm);
            const float bin = rintf(x / delta);
            float       k   = bin;
            if (!(k >= -kCodeLimit)) {
                k = -kCodeLimit;
            } else if (k > kCodeLimit) {
                k = kCodeLimit;
            }
            clipped += (bin != k) ? 1u : 0u;
            out[d] = static_cast<std::int8_t>(k);
        }
        if (clipped != 0u) {
            atomicAdd(saturated, clipped);
        }
    }
}

namespace {

// The scanners of all shards. Each one belongs to its device, and that device
// must be current when it is destroyed, whichever way the function is left.
struct ShardSet {
    std::vector<std::unique_ptr<WarpScanner>> scan;

    ~ShardSet() {
        for (std::size_t dev = 0; dev < scan.size(); ++dev) {
            if (scan[dev]) {
                CUDA_CHECK_TEARDOWN(cudaSetDevice(static_cast<int>(dev)));
                scan[dev].reset();
            }
        }
        CUDA_CHECK_TEARDOWN(cudaSetDevice(0));
    }
};

unsigned int fill_grid(std::size_t n_local) {
    const std::size_t blocks = (n_local + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    if (blocks > static_cast<std::size_t>(INT_MAX)) {
        std::fprintf(stderr, "gpu_shard: shard of %zu rows is too large to fill\n", n_local);
        std::exit(EXIT_FAILURE);
    }
    return static_cast<unsigned int>(blocks);
}

// Fills the current device's shard. Returns the number of saturated elements
// (always 0 in fp32).
unsigned int fill_on_device(WarpScanner& scan, Format format, std::size_t n_local,
                            std::uint64_t first_row, std::uint32_t seed, float delta) {
    const unsigned int grid = fill_grid(n_local);
    if (format == Format::fp32) {
        float* rows = static_cast<float*>(scan.device_rows());
        shard_fill_fp32_kernel<<<grid, kFillThreadsPerBlock>>>(rows, n_local, first_row, seed);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        return 0u;
    }
    DeviceBuffer<unsigned int> d_saturated(1);
    CUDA_CHECK(cudaMemset(d_saturated.get(), 0, d_saturated.size_bytes()));
    std::int8_t*  codes = static_cast<std::int8_t*>(scan.device_rows());
    unsigned int* count = d_saturated.get();
    shard_fill_int8_kernel<<<grid, kFillThreadsPerBlock>>>(codes, n_local, first_row, seed,
                                                           delta, count);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    unsigned int saturated = 0;
    CUDA_CHECK(cudaMemcpy(&saturated, d_saturated.get(), sizeof saturated,
                          cudaMemcpyDeviceToHost));
    return saturated;
}

// Bytes of the current device's shard that differ from the host's copy.
std::uint64_t compare_fill(WarpScanner& scan, const unsigned char* expected, std::size_t bytes) {
    std::vector<unsigned char> found(bytes);
    CUDA_CHECK(cudaMemcpy(found.data(), scan.device_rows(), bytes, cudaMemcpyDeviceToHost));
    std::uint64_t mismatches = 0;
    for (std::size_t i = 0; i < bytes; ++i) {
        mismatches += (found[i] != expected[i]) ? 1u : 0u;
    }
    return mismatches;
}

}  // namespace

ShardReport run_gpu_shard(const ShardJob& job, const RepSink& sink) {
    const int         gpus = job.gpus;
    const std::size_t n    = job.n_total;
    int               visible = 0;
    CUDA_CHECK(cudaGetDeviceCount(&visible));
    if (job.query == nullptr || job.scores == nullptr || gpus < 1 || job.batch_m < 1 ||
        n < static_cast<std::size_t>(gpus) || (!job.device_fill && job.host_rows == nullptr) ||
        (job.device_fill && job.format == Format::int8 && !(job.fill_delta > 0.0f))) {
        std::fprintf(stderr, "gpu_shard: invalid job (n=%zu gpus=%d)\n", n, gpus);
        std::exit(EXIT_FAILURE);
    }
    if (gpus > visible) {  // never run fewer devices than asked for
        std::fprintf(stderr, "gpu_shard: %d devices requested, %d visible\n", gpus, visible);
        std::exit(EXIT_FAILURE);
    }

    ShardReport report;
    ShardSet    shards;
    shards.scan.resize(static_cast<std::size_t>(gpus));
    const std::size_t          bytes_per_row = row_bytes(job.format);
    const unsigned char* const host_bytes    = static_cast<const unsigned char*>(job.host_rows);

    // Allocate and fill every shard, untimed, one device after another.
    for (int dev = 0; dev < gpus; ++dev) {
        const std::size_t first   = shard_begin(n, gpus, dev);
        const std::size_t n_local = shard_begin(n, gpus, dev + 1) - first;
        CUDA_CHECK(cudaSetDevice(dev));
        shards.scan[static_cast<std::size_t>(dev)] =
            std::make_unique<WarpScanner>(job.format, n_local);
        WarpScanner& scan = *shards.scan[static_cast<std::size_t>(dev)];
        scan.set_query(job.query, job.scalar);

        if (job.device_fill) {
            const unsigned int saturated =
                fill_on_device(scan, job.format, n_local, first, job.fill_seed, job.fill_delta);
            if (saturated != 0u) {
                std::fprintf(stderr,
                             "gpu_shard: %u elements saturated in the device fill of shard %d. "
                             "The device fill stores no exceptions; use a larger --eps.\n",
                             saturated, dev);
                std::exit(EXIT_FAILURE);
            }
            if (host_bytes != nullptr) {
                report.fill_compared = true;
                report.fill_mismatch_bytes += compare_fill(
                    scan, host_bytes + first * bytes_per_row, n_local * bytes_per_row);
            }
        } else {
            scan.upload(host_bytes + first * bytes_per_row, n_local);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        scan.times();  // clears the setup upload's event pair; it is not a phase
    }
    CUDA_CHECK(cudaSetDevice(0));

    omp_set_dynamic(0);
    std::vector<WarpPassTimes>       pass(static_cast<std::size_t>(gpus));
    std::vector<std::vector<double>> kernel_ms(static_cast<std::size_t>(gpus));
    std::vector<std::vector<double>> d2h_ms(static_cast<std::size_t>(gpus));

    for (int rep = -job.warmup; rep < job.runs; ++rep) {
        Clock::time_point begin;
        Clock::time_point end;
        int               team = 0;

#pragma omp parallel num_threads(gpus)
        {
            const int         dev     = omp_get_thread_num();
            const std::size_t first   = shard_begin(n, gpus, dev);
            const std::size_t n_local = shard_begin(n, gpus, dev + 1) - first;
            WarpScanner&      scan    = *shards.scan[static_cast<std::size_t>(dev)];
            CUDA_CHECK(cudaSetDevice(dev));

#pragma omp single
            team = omp_get_num_threads();
            // The single above ends with a barrier: from here every thread is
            // ready. The next single stamps the start and releases them together.
#pragma omp single
            begin = Clock::now();

            if (team == gpus) {
                scan.launch(n_local, job.batch_m);
                scan.download(job.scores + first, n_local);
                CUDA_CHECK(cudaDeviceSynchronize());
            }

#pragma omp barrier
            // Every device has synchronized before the stop is stamped.
#pragma omp single
            end = Clock::now();

            if (team == gpus) {
                pass[static_cast<std::size_t>(dev)] = scan.times();
            }
        }

        if (team != gpus) {  // a smaller team would silently skip devices
            std::fprintf(stderr, "gpu_shard: OpenMP gave %d threads for %d devices\n", team, gpus);
            std::exit(EXIT_FAILURE);
        }

        // One row per repetition: the slowest device's phases, and the wall
        // time around the region, which is what H7's efficiency is computed from.
        PhaseTimes t;
        for (int dev = 0; dev < gpus; ++dev) {
            const WarpPassTimes& p      = pass[static_cast<std::size_t>(dev)];
            const double         kernel = p.kernel_ms / job.batch_m;
            t.kernel1_ms = kernel > t.kernel1_ms ? kernel : t.kernel1_ms;
            t.d2h_ms     = p.d2h_ms > t.d2h_ms ? p.d2h_ms : t.d2h_ms;
            if (rep >= 0) {
                kernel_ms[static_cast<std::size_t>(dev)].push_back(kernel);
                d2h_ms[static_cast<std::size_t>(dev)].push_back(p.d2h_ms);
            }
        }
        t.total_ms = ms_between(begin, end);
        sink(rep, t);
    }

    for (int dev = 0; dev < gpus; ++dev) {
        report.device_rows.push_back(shard_begin(n, gpus, dev + 1) - shard_begin(n, gpus, dev));
        report.device_kernel_ms.push_back(
            summarize(kernel_ms[static_cast<std::size_t>(dev)]).median);
        report.device_d2h_ms.push_back(summarize(d2h_ms[static_cast<std::size_t>(dev)]).median);
    }
    return report;
}
