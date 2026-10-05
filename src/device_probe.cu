// device_probe.cu - prints what `make` needs to know about each visible GPU.
//
// The target architecture is discovered, not assumed: run this inside a job
// (or on the desktop) and build with the -arch it prints. It contains no
// kernel, so the binary runs on any device whatever ARCH it was built with.
// (Device queries lifted from smoke/hello_gpu.cu.)
//
// Usage: device_probe

#include <cstdio>
#include <cstdlib>

#include "cuda_utils.h"

namespace {

int attribute(cudaDeviceAttr attr, int device) {
    int value = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&value, attr, device));
    return value;
}

}  // namespace

int main() {
    int runtime = 0;
    int driver  = 0;
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
    CUDA_CHECK(cudaDriverGetVersion(&driver));
    std::printf("cuda_runtime=%d.%d\n", runtime / 1000, (runtime % 1000) / 10);
    std::printf("cuda_driver=%d.%d\n", driver / 1000, (driver % 1000) / 10);

    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    std::printf("device_count=%d\n", count);
    if (count == 0) {
        std::fprintf(stderr, "no CUDA device visible\n");
        return EXIT_FAILURE;
    }

    for (int device = 0; device < count; ++device) {
        cudaDeviceProp p{};
        CUDA_CHECK(cudaGetDeviceProperties(&p, device));
        const int    mem_khz  = attribute(cudaDevAttrMemoryClockRate, device);
        const int    bus_bits = attribute(cudaDevAttrGlobalMemoryBusWidth, device);
        const double hbm_gbps = 2.0 * mem_khz * 1e3 * (bus_bits / 8.0) / 1e9;

        std::printf("=== device %d ===\n", device);
        std::printf("name=%s\n", p.name);
        std::printf("compute_cap=%d.%d\n", p.major, p.minor);
        std::printf("arch=sm_%d%d\n", p.major, p.minor);
        std::printf("pci_bus_id=%04x:%02x:%02x.0\n", p.pciDomainID, p.pciBusID, p.pciDeviceID);
        std::printf("sm_count=%d\n", p.multiProcessorCount);
        std::printf("sm_clock_mhz=%d\n", attribute(cudaDevAttrClockRate, device) / 1000);
        std::printf("mem_clock_mhz=%d\n", mem_khz / 1000);
        std::printf("mem_bus_bits=%d\n", bus_bits);
        std::printf("memory_theoretical_gbps=%.0f\n", hbm_gbps);
        std::printf("l2_cache_mib=%.1f\n", p.l2CacheSize / 1048576.0);
        std::printf("global_mem_gib=%.1f\n", static_cast<double>(p.totalGlobalMem) / (1ull << 30));
        std::printf("shared_per_block_kib=%zu\n", p.sharedMemPerBlock / 1024);
        std::printf("warp_size=%d\n", p.warpSize);
        std::printf("async_engines=%d\n", p.asyncEngineCount);
        std::printf("ecc_enabled=%d\n", p.ECCEnabled);
        std::printf("compute_mode=%d\n", static_cast<int>(p.computeMode));
    }

    cudaDeviceProp first{};
    CUDA_CHECK(cudaGetDeviceProperties(&first, 0));
    std::printf("\nbuild with: make ARCH=sm_%d%d   (add MARCH=native on a host that is not "
                "Sapphire Rapids)\n",
                first.major, first.minor);
    return EXIT_SUCCESS;
}
