// calibrate.cu - the constants of the bytes model, measured in this binary.
//
//   T_kernel(N)   = t0 + N * DIMS * b / B_read
//   T_resident(N) = T_kernel(N) + 4N / B_d2h
//   T_streamed(N) = T_resident(N) + N * DIMS * b / B_h2d
//
// Every job measures these itself, with the same binary and on the same device
// as the sweep it precedes. Nothing is fitted to the sweep, and the constants
// of the smoke test never stand in for them.
//
// One row per constant per repetition, per device:
//   t0             ms       GPU span of one empty kernel <<<1, 1>>> between two events
//   t0_host        ms       the same launch seen by the host: launch to synchronized
//   t0_batched     ms       span of kLaunchBatch back-to-back empty launches, per launch
//   event_floor    ms       two events with nothing between them (the timer's floor)
//   B_h2d_256MiB   bytes/s  pinned host-to-device copy of 256 MiB
//   B_h2d_1GiB     bytes/s  pinned host-to-device copy of 1 GiB
//   B_d2h_256MiB   bytes/s  pinned device-to-host copy of 256 MiB
//   B_d2h_1GiB     bytes/s  pinned device-to-host copy of 1 GiB
//   B_read_fp32    bytes/s  read-only sum kernel, 1,536 words per warp (the fp32 scan's pattern)
//   B_read_int8    bytes/s  read-only sum kernel, 384 words per warp (the int8 scan's pattern)
// Rates are bytes moved divided by the measured span, with nothing subtracted.
//
// The read kernel has gpu_warp's access pattern and no arithmetic to hide
// behind: each lane reads every 32nd word of its warp's stretch, so a warp
// issues one coalesced 128-byte load per step. The buffer is 4 GiB, far above
// the 50 MiB L2 cache, and every warp's sum is checked on the host so the
// reads cannot have been skipped.

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "cuda_utils.h"
#include "kernels.h"
#include "timing.h"

namespace {

constexpr int          kLaunchBatch     = 100;
constexpr std::size_t  kSmallCopyBytes  = 256ull << 20;  // 256 MiB
constexpr std::size_t  kLargeCopyBytes  = 1ull << 30;    // 1 GiB
constexpr std::size_t  kReadTargetBytes = 4ull << 30;    // "at least 4 GiB"
constexpr std::size_t  kRowBytesFp32    = static_cast<std::size_t>(DIMS) * sizeof(float);
constexpr unsigned int kReadThreads     = WARPS_PER_BLOCK * WARP;  // 256
constexpr int          kFillByte        = 1;  // every word reads 0x01010101

}  // namespace

__global__ void empty_kernel() {}

// Sums `words_per_warp` consecutive words per warp with gpu_warp's lane stride.
__global__ void read_sum_u32_kernel(const std::uint32_t* __restrict__ words,
                                    std::size_t n_words, int words_per_warp,
                                    std::size_t n_warps, std::uint32_t* __restrict__ out) {
    const std::size_t warp_id =
        static_cast<std::size_t>(blockIdx.x) * WARPS_PER_BLOCK + threadIdx.x / WARP;
    const int lane = static_cast<int>(threadIdx.x % WARP);

    std::uint32_t acc = 0;
    if (warp_id < n_warps) {  // uniform within the warp
        const std::size_t begin = warp_id * static_cast<std::size_t>(words_per_warp);
        std::size_t       end   = begin + static_cast<std::size_t>(words_per_warp);
        if (end > n_words) {
            end = n_words;
        }
        for (std::size_t j = begin + static_cast<std::size_t>(lane); j < end; j += WARP) {
            acc += words[j];
        }
    }
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }
    if (lane == 0 && warp_id < n_warps) {
        out[warp_id] = acc;
    }
}

namespace {

void emit(const CalibrationSink& sink, const char* constant, double value, const char* unit,
          int device, int rep) {
    if (rep < 0) {
        return;  // warmup: measured, never written
    }
    CalibrationRow row;
    row.constant  = constant;
    row.value     = value;
    row.unit      = unit;
    row.gpu_index = device;
    row.rep       = rep;
    sink(row);
}

double bytes_per_second(std::size_t bytes, double ms) {
    return static_cast<double>(bytes) / (ms * 1e-3);
}

void calibrate_launch(int device, int warmup, int runs, const CalibrationSink& sink) {
    EventPair pair;
    for (int rep = -warmup; rep < runs; ++rep) {
        // One empty kernel: GPU span between two events, and the host's view.
        const Clock::time_point host_begin = Clock::now();
        pair.start();
        empty_kernel<<<1, 1>>>();
        CUDA_CHECK(cudaGetLastError());
        pair.stop();
        CUDA_CHECK(cudaDeviceSynchronize());
        const double host_ms = ms_between(host_begin, Clock::now());
        emit(sink, "t0", pair.ms(), "ms", device, rep);
        emit(sink, "t0_host", host_ms, "ms", device, rep);

        // Back-to-back launches inside one pair, as the sweep batches them at small N.
        pair.start();
        for (int m = 0; m < kLaunchBatch; ++m) {
            empty_kernel<<<1, 1>>>();
            CUDA_CHECK(cudaGetLastError());
        }
        pair.stop();
        emit(sink, "t0_batched", pair.ms() / kLaunchBatch, "ms", device, rep);

        // The timer's own floor.
        pair.start();
        pair.stop();
        emit(sink, "event_floor", pair.ms(), "ms", device, rep);
    }
}

void calibrate_copies(int device, int warmup, int runs, const CalibrationSink& sink) {
    PinnedBuffer<unsigned char>  host(kLargeCopyBytes);
    DeviceBuffer<unsigned char>  dev(kLargeCopyBytes);
    EventPair                    pair;
    for (std::size_t i = 0; i < kLargeCopyBytes; ++i) {  // touch every page before timing
        host.get()[i] = static_cast<unsigned char>(i);
    }
    struct Size {
        std::size_t bytes;
        const char* h2d;
        const char* d2h;
    };
    const Size sizes[] = {{kSmallCopyBytes, "B_h2d_256MiB", "B_d2h_256MiB"},
                          {kLargeCopyBytes, "B_h2d_1GiB", "B_d2h_1GiB"}};
    for (const Size& size : sizes) {
        for (int rep = -warmup; rep < runs; ++rep) {
            pair.start();
            CUDA_CHECK(cudaMemcpy(dev.get(), host.get(), size.bytes, cudaMemcpyHostToDevice));
            pair.stop();
            emit(sink, size.h2d, bytes_per_second(size.bytes, pair.ms()), "bytes_per_s", device,
                 rep);

            pair.start();
            CUDA_CHECK(cudaMemcpy(host.get(), dev.get(), size.bytes, cudaMemcpyDeviceToHost));
            pair.stop();
            emit(sink, size.d2h, bytes_per_second(size.bytes, pair.ms()), "bytes_per_s", device,
                 rep);
        }
    }
}

// Returns false if any warp's sum is wrong, i.e. the kernel did not read what
// the rate claims it read.
bool calibrate_read(int device, int warmup, int runs, const CalibrationSink& sink) {
    std::size_t free_bytes  = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));

    // Whole FP32 rows, so both patterns divide the buffer exactly; rounded up
    // so the buffer is at least 4 GiB. A device too small for that (a desktop
    // card) gets half its free memory and a warning: its B_read is a plumbing
    // check, not a calibration.
    std::size_t rows = (kReadTargetBytes + kRowBytesFp32 - 1) / kRowBytesFp32;
    if (rows * kRowBytesFp32 + (256ull << 20) > free_bytes) {
        rows = free_bytes / 2 / kRowBytesFp32;
        std::printf("WARNING: device %d has %.1f GiB free; B_read uses %.2f GiB, below the "
                    "4 GiB the predictions file requires\n",
                    device, static_cast<double>(free_bytes) / (1ull << 30),
                    static_cast<double>(rows * kRowBytesFp32) / (1ull << 30));
    }
    if (rows == 0) {
        std::fprintf(stderr, "calibrate: no device memory for the read buffer\n");
        std::exit(EXIT_FAILURE);
    }
    const std::size_t bytes   = rows * kRowBytesFp32;
    const std::size_t n_words = bytes / sizeof(std::uint32_t);
    std::printf("device %d: read buffer %zu bytes (%.3f GiB)\n", device, bytes,
                static_cast<double>(bytes) / (1ull << 30));

    DeviceBuffer<std::uint32_t> d_words(n_words);
    CUDA_CHECK(cudaMemset(d_words.get(), kFillByte, bytes));
    CUDA_CHECK(cudaDeviceSynchronize());

    struct Pattern {
        int         words_per_warp;
        const char* constant;
    };
    const Pattern patterns[] = {{DIMS, "B_read_fp32"}, {DIMS / 4, "B_read_int8"}};
    bool          all_read   = true;
    EventPair     pair;

    for (const Pattern& pattern : patterns) {
        const std::size_t n_warps = n_words / static_cast<std::size_t>(pattern.words_per_warp);
        const std::size_t blocks  = (n_warps + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
        if (blocks > static_cast<std::size_t>(INT_MAX)) {
            std::fprintf(stderr, "calibrate: read grid too large\n");
            std::exit(EXIT_FAILURE);
        }
        const unsigned int          grid = static_cast<unsigned int>(blocks);
        DeviceBuffer<std::uint32_t> d_out(n_warps);
        std::vector<std::uint32_t>  h_out(n_warps);

        for (int rep = -warmup; rep < runs; ++rep) {
            pair.start();
            read_sum_u32_kernel<<<grid, kReadThreads>>>(
                d_words.get(), n_words, pattern.words_per_warp, n_warps, d_out.get());
            CUDA_CHECK(cudaGetLastError());
            pair.stop();
            emit(sink, pattern.constant, bytes_per_second(bytes, pair.ms()), "bytes_per_s",
                 device, rep);
        }

        // Consume the result: every warp must have summed all of its words.
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.get(), d_out.size_bytes(),
                              cudaMemcpyDeviceToHost));
        const std::uint32_t word     = 0x01010101u * static_cast<std::uint32_t>(kFillByte);
        const std::uint32_t expected = word * static_cast<std::uint32_t>(pattern.words_per_warp);
        std::size_t         wrong    = 0;
        for (std::uint32_t sum : h_out) {
            wrong += (sum != expected) ? 1u : 0u;
        }
        if (wrong != 0) {
            std::fprintf(stderr, "calibrate: %s: %zu of %zu warp sums are wrong on device %d\n",
                         pattern.constant, wrong, n_warps, device);
            all_read = false;
        }
    }
    return all_read;
}

}  // namespace

bool run_calibrate(int warmup, int runs, const CalibrationSink& sink) {
    int devices = 0;
    CUDA_CHECK(cudaGetDeviceCount(&devices));
    bool ok = true;
    for (int device = 0; device < devices; ++device) {
        // Each device's buffers are created and destroyed inside the calls
        // below, while that device is current.
        CUDA_CHECK(cudaSetDevice(device));
        calibrate_launch(device, warmup, runs, sink);
        calibrate_copies(device, warmup, runs, sink);
        ok = calibrate_read(device, warmup, runs, sink) && ok;
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    if (devices > 0) {
        CUDA_CHECK(cudaSetDevice(0));
    }
    return ok;
}
