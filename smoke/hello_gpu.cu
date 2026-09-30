// hello_gpu.cu — JARVIS smoke test and hardware census.
//
// Device query, context-creation cost, launch latency, event-timer floor, and a vector add at
// three sizes with pageable and pinned host memory. Deliberately trivial: every number here is a
// plumbing check or a hardware fact, never a benchmark result.
//
// Usage: hello_gpu <csv_path> [--quick]
//   csv_path  one row per timed repetition (warmups never written); use /dev/null to discard
//   --quick   1 MiB pageable only, no pinned probe (for the compute-sanitizer job step)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n",                \
                         cudaGetErrorName(err_), __FILE__, __LINE__,            \
                         cudaGetErrorString(err_));                             \
            std::exit(EXIT_FAILURE);                                            \
        }                                                                       \
    } while (0)

namespace {

constexpr int    kThreadsPerBlock   = 256;
constexpr int    kWarmupReps        = 1;
constexpr int    kTimedReps         = 5;
constexpr int    kLaunchLatencyReps = 200;
constexpr int    kEventFloorReps    = 100;
constexpr size_t kPinnedProbeBytes  = 4ull << 30;                        // 4 GiB
constexpr size_t kSizesBytes[]      = {1u << 20, 16u << 20, 256u << 20}; // per buffer
constexpr size_t kQuickSizeBytes    = 1u << 20;

using Clock = std::chrono::steady_clock;

__global__ void empty_kernel() {}

__global__ void vector_add(const float* a, const float* b, float* c, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

struct RepTiming {
    float  h2d_ms;
    float  kernel_ms;
    float  d2h_ms;
    double total_ms;
    double checksum;
};

struct DeviceInfo {
    std::string name;
    int         major;
    int         minor;
};

double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

float event_ms(cudaEvent_t start, cudaEvent_t stop) {
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    return ms;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

double minimum(const std::vector<double>& v) { return *std::min_element(v.begin(), v.end()); }

double stddev(const std::vector<double>& v) {
    if (v.size() < 2) return 0.0;
    double mean = 0.0;
    for (double x : v) mean += x;
    mean /= static_cast<double>(v.size());
    double acc = 0.0;
    for (double x : v) acc += (x - mean) * (x - mean);
    return std::sqrt(acc / static_cast<double>(v.size() - 1));
}

std::string iso_timestamp() {
    char buf[32];
    std::time_t t = std::time(nullptr);
    std::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%S", std::localtime(&t));
    return buf;
}

std::string job_id() {
    const char* id = std::getenv("SLURM_JOB_ID");
    return id ? id : "none";
}

int attr(cudaDeviceAttr a, int device) {
    int v = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&v, a, device));
    return v;
}

void print_versions() {
    int rt = 0, drv = 0;
    CUDA_CHECK(cudaRuntimeGetVersion(&rt));
    CUDA_CHECK(cudaDriverGetVersion(&drv));
    std::printf("=== versions ===\n");
    std::printf("cuda_runtime=%d.%d\n", rt / 1000, (rt % 1000) / 10);
    std::printf("cuda_driver=%d.%d\n", drv / 1000, (drv % 1000) / 10);
}

DeviceInfo print_device_properties(int device) {
    cudaDeviceProp p{};
    CUDA_CHECK(cudaGetDeviceProperties(&p, device));
    int    sm_khz   = attr(cudaDevAttrClockRate, device);
    int    mem_khz  = attr(cudaDevAttrMemoryClockRate, device);
    int    bus_bits = attr(cudaDevAttrGlobalMemoryBusWidth, device);
    double hbm_gbps = 2.0 * mem_khz * 1e3 * (bus_bits / 8.0) / 1e9;

    std::printf("=== device ===\n");
    std::printf("name=%s\n", p.name);
    std::printf("compute_cap=%d.%d\n", p.major, p.minor);
    std::printf("arch=sm_%d%d\n", p.major, p.minor);
    std::printf("pci_bus_id=%04x:%02x:%02x.0\n", p.pciDomainID, p.pciBusID, p.pciDeviceID);
    std::printf("sm_count=%d\n", p.multiProcessorCount);
    std::printf("sm_clock_mhz=%d\n", sm_khz / 1000);
    std::printf("mem_clock_mhz=%d\n", mem_khz / 1000);
    std::printf("mem_bus_bits=%d\n", bus_bits);
    std::printf("hbm_theoretical_gbps=%.0f\n", hbm_gbps);
    std::printf("l2_cache_mib=%.1f\n", p.l2CacheSize / 1048576.0);
    std::printf("global_mem_gib=%.1f\n", static_cast<double>(p.totalGlobalMem) / (1ull << 30));
    std::printf("shared_per_block_kib=%zu\n", p.sharedMemPerBlock / 1024);
    std::printf("shared_per_sm_kib=%zu\n", p.sharedMemPerMultiprocessor / 1024);
    std::printf("max_threads_per_sm=%d\n", p.maxThreadsPerMultiProcessor);
    std::printf("regs_per_block=%d\n", p.regsPerBlock);
    std::printf("warp_size=%d\n", p.warpSize);
    std::printf("async_engines=%d\n", p.asyncEngineCount);
    std::printf("concurrent_kernels=%d\n", p.concurrentKernels);
    std::printf("ecc_enabled=%d\n", p.ECCEnabled);
    std::printf("compute_mode=%d\n", static_cast<int>(p.computeMode));
    return DeviceInfo{p.name, p.major, p.minor};
}

// Must run before any other call that creates the primary context (cudaSetDevice,
// cudaGetDeviceProperties in some drivers, cudaMalloc, launches). Driver initialisation
// (cudaGetDeviceCount) is timed separately by the caller.
double measure_context_init() {
    auto t0 = Clock::now();
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaFree(nullptr));
    return ms_between(t0, Clock::now());
}

void measure_launch_overheads() {
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    auto t0 = Clock::now();
    empty_kernel<<<1, 1>>>();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    double first_launch_ms = ms_between(t0, Clock::now());

    std::vector<double> event_us, host_us;
    for (int i = 0; i < kLaunchLatencyReps; ++i) {
        auto h0 = Clock::now();
        CUDA_CHECK(cudaEventRecord(start));
        empty_kernel<<<1, 1>>>();
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        host_us.push_back(ms_between(h0, Clock::now()) * 1e3);
        event_us.push_back(event_ms(start, stop) * 1e3);
    }

    std::vector<double> floor_us;
    for (int i = 0; i < kEventFloorReps; ++i) {
        CUDA_CHECK(cudaEventRecord(start));
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        floor_us.push_back(event_ms(start, stop) * 1e3);
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    std::printf("first_launch_ms=%.3f\n", first_launch_ms);
    std::printf("empty_kernel_gpu_span_us_median=%.2f\n", median(event_us));
    std::printf("empty_kernel_gpu_span_us_min=%.2f\n", minimum(event_us));
    std::printf("launch_to_sync_host_us_median=%.2f\n", median(host_us));
    std::printf("event_floor_us_median=%.2f\n", median(floor_us));
}

// Runs warmup + timed repetitions of H2D -> kernel -> D2H for one buffer size. Returns false on
// a verification failure. Every allocation made here is released before returning.
bool run_vector_add(size_t bytes, bool pinned, const DeviceInfo& dev, std::ofstream& csv) {
    const size_t n      = bytes / sizeof(float);
    const int    blocks = static_cast<int>((n + kThreadsPerBlock - 1) / kThreadsPerBlock);

    float *h_a, *h_b, *h_c;
    if (pinned) {
        CUDA_CHECK(cudaMallocHost(&h_a, bytes));
        CUDA_CHECK(cudaMallocHost(&h_b, bytes));
        CUDA_CHECK(cudaMallocHost(&h_c, bytes));
    } else {
        h_a = static_cast<float*>(std::malloc(bytes));
        h_b = static_cast<float*>(std::malloc(bytes));
        h_c = static_cast<float*>(std::malloc(bytes));
        if (!h_a || !h_b || !h_c) {
            std::fprintf(stderr, "host malloc failed\n");
            std::exit(EXIT_FAILURE);
        }
    }
    for (size_t i = 0; i < n; ++i) {  // values stay exact in FP32
        h_a[i] = static_cast<float>(i % 1024);
        h_b[i] = 2.0f * static_cast<float>(i % 1024);
    }

    float *d_a, *d_b, *d_c;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));

    cudaEvent_t ev[6];
    for (auto& e : ev) CUDA_CHECK(cudaEventCreate(&e));

    std::vector<RepTiming> timed;
    bool pass = true;

    for (int rep = -kWarmupReps; rep < kTimedReps && pass; ++rep) {
        auto t0 = Clock::now();
        CUDA_CHECK(cudaEventRecord(ev[0]));
        CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaEventRecord(ev[1]));

        CUDA_CHECK(cudaEventRecord(ev[2]));
        vector_add<<<blocks, kThreadsPerBlock>>>(d_a, d_b, d_c, n);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(ev[3]));

        CUDA_CHECK(cudaEventRecord(ev[4]));
        CUDA_CHECK(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaEventRecord(ev[5]));

        CUDA_CHECK(cudaEventSynchronize(ev[5]));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto t1 = Clock::now();

        double checksum = 0.0;  // verification sits outside the timed region
        for (size_t i = 0; i < n; ++i) {
            float expected = 3.0f * static_cast<float>(i % 1024);
            if (h_c[i] != expected) {
                std::fprintf(stderr, "FAIL at %zu: got %f expected %f\n", i, h_c[i], expected);
                pass = false;
                break;
            }
            checksum += h_c[i];
        }

        if (rep >= 0 && pass) {
            RepTiming t{event_ms(ev[0], ev[1]), event_ms(ev[2], ev[3]), event_ms(ev[4], ev[5]),
                        ms_between(t0, t1), checksum};
            timed.push_back(t);
            csv << iso_timestamp() << ',' << job_id() << ',' << dev.name << ','
                << dev.major << '.' << dev.minor << ',' << bytes << ','
                << (pinned ? "pinned" : "pageable") << ',' << rep << ','
                << t.h2d_ms << ',' << t.kernel_ms << ',' << t.d2h_ms << ','
                << t.total_ms << ',' << t.checksum << '\n';
        }
    }

    for (auto& e : ev) CUDA_CHECK(cudaEventDestroy(e));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    if (pinned) {
        CUDA_CHECK(cudaFreeHost(h_a));
        CUDA_CHECK(cudaFreeHost(h_b));
        CUDA_CHECK(cudaFreeHost(h_c));
    } else {
        std::free(h_a);
        std::free(h_b);
        std::free(h_c);
    }
    if (!pass) return false;

    std::vector<double> h2d, ker, d2h, tot;
    for (const auto& t : timed) {
        h2d.push_back(t.h2d_ms);
        ker.push_back(t.kernel_ms);
        d2h.push_back(t.d2h_ms);
        tot.push_back(t.total_ms);
    }
    const double gb = static_cast<double>(bytes) / 1e9;
    std::printf("\n--- vector_add  size=%zu MiB per buffer  host=%s  blocks=%d x %d threads  reps=%d (warmup %d) ---\n",
                bytes >> 20, pinned ? "pinned" : "pageable", blocks, kThreadsPerBlock, kTimedReps,
                kWarmupReps);
    std::printf("%-10s %12s %12s %12s\n", "stage", "median_ms", "min_ms", "stddev_ms");
    std::printf("%-10s %12.4f %12.4f %12.4f\n", "h2d", median(h2d), minimum(h2d), stddev(h2d));
    std::printf("%-10s %12.4f %12.4f %12.4f\n", "kernel", median(ker), minimum(ker), stddev(ker));
    std::printf("%-10s %12.4f %12.4f %12.4f\n", "d2h", median(d2h), minimum(d2h), stddev(d2h));
    std::printf("%-10s %12.4f %12.4f %12.4f\n", "total", median(tot), minimum(tot), stddev(tot));
    std::printf("h2d_gbps=%.1f  kernel_gbps=%.1f  d2h_gbps=%.1f  (medians; kernel moves 3 buffers)\n",
                2.0 * gb / (median(h2d) * 1e-3), 3.0 * gb / (median(ker) * 1e-3),
                gb / (median(d2h) * 1e-3));
    return true;
}

void probe_large_pinned() {
    void* p  = nullptr;
    auto  t0 = Clock::now();
    cudaError_t err = cudaMallocHost(&p, kPinnedProbeBytes);
    double ms = ms_between(t0, Clock::now());
    if (err == cudaSuccess) {
        CUDA_CHECK(cudaFreeHost(p));
        std::printf("pinned_probe_4gib=ok alloc_ms=%.1f\n", ms);
    } else {
        std::printf("pinned_probe_4gib=failed error=%s\n", cudaGetErrorString(err));
        (void)cudaGetLastError();  // clear the error state so later calls are clean
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <csv_path> [--quick]\n", argv[0]);
        return EXIT_FAILURE;
    }
    bool quick = false;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--quick") == 0) {
            quick = true;
        } else {
            std::fprintf(stderr, "unknown flag: %s\n", argv[i]);
            return EXIT_FAILURE;
        }
    }

    std::ofstream csv(argv[1]);
    if (!csv) {
        std::fprintf(stderr, "cannot open %s\n", argv[1]);
        return EXIT_FAILURE;
    }
    csv << std::setprecision(12);
    csv << "timestamp,job_id,gpu_name,compute_cap,size_bytes,host_mem,rep,h2d_ms,kernel_ms,d2h_ms,total_ms,checksum\n";

    print_versions();
    int  count = 0;
    auto d0    = Clock::now();
    CUDA_CHECK(cudaGetDeviceCount(&count));
    double driver_init_ms = ms_between(d0, Clock::now());
    std::printf("device_count=%d\n", count);
    if (count == 0) {
        std::fprintf(stderr, "no CUDA device visible\n");
        return EXIT_FAILURE;
    }
    double context_init_ms = measure_context_init();
    DeviceInfo dev = print_device_properties(0);

    std::printf("=== overhead ===\n");
    std::printf("driver_init_ms=%.3f\n", driver_init_ms);
    std::printf("context_init_ms=%.3f\n", context_init_ms);
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    std::printf("mem_free_gib=%.1f mem_total_gib=%.1f\n", static_cast<double>(free_b) / (1ull << 30),
                static_cast<double>(total_b) / (1ull << 30));
    measure_launch_overheads();

    std::printf("=== vector_add ===\n");
    bool pass = true;
    if (quick) {
        pass = run_vector_add(kQuickSizeBytes, false, dev, csv);
    } else {
        for (size_t bytes : kSizesBytes) pass = pass && run_vector_add(bytes, false, dev, csv);
        pass = pass && run_vector_add(kSizesBytes[2], true, dev, csv);
        std::printf("\n=== pinned_probe ===\n");
        probe_large_pinned();
    }

    std::printf("\nRESULT=%s\n", pass ? "PASS" : "FAIL");
    return pass ? EXIT_SUCCESS : EXIT_FAILURE;
}
