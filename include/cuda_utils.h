// cuda_utils.h - CUDA_CHECK and the owning device buffer.
//
// Included from .cu translation units only. Host-only code reaches the GPU
// through the wrappers in kernels.h and never includes this header.
#ifndef CUDA_UTILS_H
#define CUDA_UTILS_H

#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstdlib>

#include <cuda_runtime.h>

// Wrap every CUDA runtime call. A benchmark that continues past a CUDA failure
// reports timings for work that never ran, so the only response is to stop.
// (Lifted unchanged from smoke/hello_gpu.cu.)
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

// Failed releases seen by destructors, summed over the process.
inline std::atomic<int>& cuda_teardown_error_count() {
    static std::atomic<int> count{0};
    return count;
}

// For destructors only. A destructor must not call std::exit, so a failed
// release is reported and counted; main() turns a non-zero count into a
// failing exit status through gpu_teardown_errors().
#define CUDA_CHECK_TEARDOWN(call)                                               \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA teardown error %s at %s:%d: %s\n",       \
                         cudaGetErrorName(err_), __FILE__, __LINE__,            \
                         cudaGetErrorString(err_));                             \
            cuda_teardown_error_count().fetch_add(1);                           \
        }                                                                       \
    } while (0)

// Owning wrapper for one device allocation: freed on every exit path. The
// buffer belongs to the device that is current when it is allocated, and that
// device must be current again when it is destroyed.
template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(std::size_t count) { allocate(count); }
    ~DeviceBuffer() { release(); }
    DeviceBuffer(const DeviceBuffer&)            = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void allocate(std::size_t count) {
        release();
        if (count > 0) {
            void* raw = nullptr;
            CUDA_CHECK(cudaMalloc(&raw, count * sizeof(T)));
            ptr_   = static_cast<T*>(raw);
            count_ = count;
        }
    }
    T*          get() const { return ptr_; }
    std::size_t count() const { return count_; }
    std::size_t size_bytes() const { return count_ * sizeof(T); }

private:
    void release() {
        if (ptr_ != nullptr) {
            CUDA_CHECK_TEARDOWN(cudaFree(ptr_));
            ptr_   = nullptr;
            count_ = 0;
        }
    }
    T*          ptr_   = nullptr;
    std::size_t count_ = 0;
};

#endif  // CUDA_UTILS_H
