// gpu_runtime.cu - the host-safe face of the CUDA runtime.
//
// main.cpp and two_stage.cpp are host-only translation units: they never
// include cuda_runtime.h. What they need from the runtime (device discovery,
// page-locked host memory, a synchronization point) is wrapped here, with
// every call checked. A failed initialisation exits; nothing in this project
// falls back to the CPU.

#include <cstddef>
#include <cstdio>

#include "cuda_utils.h"
#include "kernels.h"

int gpu_device_count() {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    return count;
}

GpuInfo gpu_device_info(int device) {
    GpuInfo        info;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    std::snprintf(info.name, sizeof info.name, "%s", prop.name);
    info.major      = prop.major;
    info.minor      = prop.minor;
    info.pci_domain = prop.pciDomainID;
    info.pci_bus    = prop.pciBusID;
    info.pci_device = prop.pciDeviceID;
    info.sm_count   = prop.multiProcessorCount;
    info.l2_bytes   = prop.l2CacheSize;
    CUDA_CHECK(cudaDeviceGetAttribute(&info.memory_clock_khz, cudaDevAttrMemoryClockRate, device));
    CUDA_CHECK(cudaDeviceGetAttribute(&info.memory_bus_bits, cudaDevAttrGlobalMemoryBusWidth, device));
    CUDA_CHECK(cudaDeviceGetAttribute(&info.sm_clock_khz, cudaDevAttrClockRate, device));

    // Free memory is a property of the device that is current, so make it
    // current for the query and put the previous one back afterwards.
    int previous = 0;
    CUDA_CHECK(cudaGetDevice(&previous));
    CUDA_CHECK(cudaSetDevice(device));
    CUDA_CHECK(cudaMemGetInfo(&info.free_bytes, &info.total_bytes));
    CUDA_CHECK(cudaSetDevice(previous));

    CUDA_CHECK(cudaRuntimeGetVersion(&info.runtime_version));
    CUDA_CHECK(cudaDriverGetVersion(&info.driver_version));
    return info;
}

void gpu_select_device(int device) {
    CUDA_CHECK(cudaSetDevice(device));
    // Forces context creation (about 120 ms on an H100 node) here, outside
    // every timed region, instead of inside the first timed call.
    CUDA_CHECK(cudaFree(nullptr));
}

void gpu_synchronize() {
    CUDA_CHECK(cudaDeviceSynchronize());
}

int gpu_teardown_errors() {
    return cuda_teardown_error_count().load();
}

void* pinned_alloc(std::size_t bytes) {
    void*             ptr = nullptr;
    const cudaError_t err = cudaMallocHost(&ptr, bytes);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "pinned_alloc: %zu bytes of page-locked host memory refused\n",
                     bytes);
    }
    CUDA_CHECK(err);
    return ptr;
}

// Called from PinnedBuffer's destructor, so a failure is reported and counted
// rather than turned into an exit.
void pinned_free(void* ptr) {
    CUDA_CHECK_TEARDOWN(cudaFreeHost(ptr));
}
