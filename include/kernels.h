// kernels.h - shared names (spec v2 section 26) and the host-safe launch wrappers.
//
// Everything in this header compiles under a plain host compiler: no CUDA type,
// qualifier or launch syntax appears here. main.cpp and the other .cpp files see
// the GPU only through these declarations; the definitions live in the .cu files
// named beside each group.
#ifndef KERNELS_H
#define KERNELS_H

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "timing.h"

// ---------------------------------------------------------------------------
// Names and geometry (spec v2 section 26)
// ---------------------------------------------------------------------------
constexpr int DIMS            = 1536;  // embedding dimension
constexpr int WARP            = 32;    // lanes per warp
constexpr int WARPS_PER_BLOCK = 8;     // gpu_warp: candidates per 256-thread block
constexpr int TOP_K           = 10;    // default ranking depth

// int8 codes saturate at +-127 (spec v2 section 22).
constexpr float kCodeLimit = 127.0f;

// gpu_tree only (spec v1 sections 5 to 12).
constexpr int THREADS_PER_BLOCK    = 256;
constexpr int BLOCKS_PER_CANDIDATE = 6;

static_assert(DIMS % WARP == 0, "gpu_warp gives every lane the same number of elements");
static_assert(DIMS % 4 == 0, "the int8 scan reads four codes per 32-bit word");
static_assert((DIMS / 4) % WARP == 0, "the int8 scan gives every lane the same number of words");
static_assert(THREADS_PER_BLOCK * BLOCKS_PER_CANDIDATE == DIMS,
              "gpu_tree maps exactly one dimension to one thread");
static_assert((THREADS_PER_BLOCK & (THREADS_PER_BLOCK - 1)) == 0,
              "the tree reduction halves a power-of-two block");

enum class Format { fp32, int8 };

inline const char* format_name(Format format) {
    return format == Format::fp32 ? "fp32" : "int8";
}

// Bytes one candidate occupies: 6,144 in fp32, 1,536 in int8.
inline std::size_t row_bytes(Format format) {
    return format == Format::fp32 ? static_cast<std::size_t>(DIMS) * sizeof(float)
                                  : static_cast<std::size_t>(DIMS);
}

// Called once per repetition, warmups included (rep < 0 for a warmup). The
// caller validates the repetition's output and writes the CSV row for rep >= 0.
using RepSink = std::function<void(int rep, const PhaseTimes& times)>;

// ---------------------------------------------------------------------------
// Device runtime (src/gpu_runtime.cu)
// ---------------------------------------------------------------------------
struct GpuInfo {
    char        name[256]       = {0};
    int         major           = 0;  // compute capability
    int         minor           = 0;
    std::size_t total_bytes     = 0;
    std::size_t free_bytes      = 0;
    int         pci_domain      = 0;
    int         pci_bus         = 0;
    int         pci_device      = 0;
    int         runtime_version = 0;  // 1000 * major + 10 * minor
    int         driver_version  = 0;
    // The hardware record (spec v4 C17): what a result can be carried to other GPUs with.
    int         sm_count         = 0;
    int         sm_clock_khz     = 0;  // peak
    int         memory_clock_khz = 0;  // peak
    int         memory_bus_bits  = 0;
    int         l2_bytes         = 0;
};

// Theoretical device-memory bandwidth in GB/s (double data rate): what the
// measured read bandwidth of --calibrate is compared with.
inline double gpu_peak_bandwidth_gbs(const GpuInfo& gpu) {
    return 2.0 * static_cast<double>(gpu.memory_clock_khz) * 1e3 *
           (static_cast<double>(gpu.memory_bus_bits) / 8.0) / 1e9;
}

int     gpu_device_count();           // exits on a CUDA error; 0 means no device
GpuInfo gpu_device_info(int device);
void    gpu_select_device(int device);  // makes the device current and creates its context
void    gpu_synchronize();              // checked cudaDeviceSynchronize on the current device
int     gpu_teardown_errors();          // failed releases reported by destructors

void* pinned_alloc(std::size_t bytes);  // page-locked host memory; exits on failure
void  pinned_free(void* ptr);

// Owning page-locked host buffer. Transfers are timed from pinned memory only.
template <typename T>
class PinnedBuffer {
public:
    PinnedBuffer() = default;
    explicit PinnedBuffer(std::size_t count) { allocate(count); }
    ~PinnedBuffer() { release(); }
    PinnedBuffer(const PinnedBuffer&)            = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;

    void allocate(std::size_t count) {
        release();
        if (count > 0) {
            ptr_   = static_cast<T*>(pinned_alloc(count * sizeof(T)));
            count_ = count;
        }
    }
    T*          get() const { return ptr_; }
    std::size_t count() const { return count_; }
    std::size_t size_bytes() const { return count_ * sizeof(T); }

private:
    void release() {
        if (ptr_ != nullptr) {
            pinned_free(ptr_);
            ptr_   = nullptr;
            count_ = 0;
        }
    }
    T*          ptr_   = nullptr;
    std::size_t count_ = 0;
};

// ---------------------------------------------------------------------------
// cpu_oracle (src/cpu_oracle.cpp): FP64, one thread, the trust anchor
// ---------------------------------------------------------------------------
struct OracleRow {
    double dot     = 0.0;  // q . c
    double cosine  = 0.0;  // q . c / (|q| |c|)
    double sum_abs = 0.0;  // sum_d |q_d c_d|, the scale of the FP32 summation error
};

double    oracle_query_norm(const float* query);
OracleRow oracle_score_row(const float* query, double query_norm, const float* row);

// Scores the first n rows. Returns the sum of the cosines so the work is consumed.
double run_cpu_oracle(const float* query, const float* rows, std::size_t n,
                      double* cosine, double* dot, double* sum_abs);

// ---------------------------------------------------------------------------
// cpu_simd_omp (src/cpu_simd_omp.cpp): the only speedup denominator
// ---------------------------------------------------------------------------
struct CpuJob {
    Format       format  = Format::fp32;
    const void*  rows    = nullptr;  // fp32: n x DIMS floats; int8: n x DIMS codes
    std::size_t  n       = 0;
    const float* query   = nullptr;  // fp32: q; int8: prescaled query delta * q
    float        scalar  = 0.0f;     // fp32: |q|; int8: c0 = q . centre
    int          threads = 1;
    int          batch_m = 1;
    int          warmup  = 0;
    int          runs    = 1;
    float*       scores  = nullptr;  // n scores, overwritten every pass
};

int  cpu_available_threads();              // processors this process may run on
int  cpu_team_size(int requested_threads);  // threads OpenMP actually grants
void run_cpu_simd_omp(const CpuJob& job, const RepSink& sink);

// ---------------------------------------------------------------------------
// gpu_warp (src/gpu_warp.cu): one warp per candidate, the measured kernel
// ---------------------------------------------------------------------------
struct WarpPassTimes {
    double h2d_ms    = 0.0;
    double kernel_ms = 0.0;  // whole event span, all batched launches included
    double d2h_ms    = 0.0;
};

// Device buffers and event pairs for one scan on the device that is current
// when the object is created. two_stage and gpu_shard compose scans from it,
// so the kernels are launched from one translation unit only.
class WarpScanner {
public:
    WarpScanner(Format format, std::size_t capacity_rows);
    ~WarpScanner();
    WarpScanner(const WarpScanner&)            = delete;
    WarpScanner& operator=(const WarpScanner&) = delete;

    // Untimed. fp32: query and |q|. int8: prescaled query and c0.
    void set_query(const float* query, float scalar);

    void upload(const void* host_rows, std::size_t n);    // host-to-device event pair
    void launch(std::size_t n, int batch_m);              // kernel event pair, batch_m launches
    void download(float* host_scores, std::size_t n);     // device-to-host event pair
    WarpPassTimes times();  // synchronizes on each recorded pair; unrecorded phases read 0.0

    void*       device_rows();    // opaque device address of the candidate buffer
    void*       device_scores();  // opaque device address of the scores the last launch wrote
    std::size_t capacity_rows() const;
    Format      format() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct WarpJob {
    Format       format    = Format::fp32;
    const void*  host_rows = nullptr;  // pinned
    std::size_t  n         = 0;
    const float* query     = nullptr;
    float        scalar    = 0.0f;
    int          batch_m   = 1;
    int          warmup    = 0;
    int          runs      = 1;
    float*       scores    = nullptr;  // pinned, n scores
};

void run_gpu_warp(const WarpJob& job, const RepSink& sink);

// ---------------------------------------------------------------------------
// gpu_tree (src/gpu_tree.cu): spec v1's 6 x 256 two-kernel design, ablation row
// ---------------------------------------------------------------------------
constexpr std::size_t kTreeMaxCandidates = 100000;  // spec v2 section 13

struct TreeJob {
    const float* host_rows  = nullptr;  // pinned, n x DIMS
    std::size_t  n          = 0;
    const float* query      = nullptr;
    float        query_norm = 0.0f;     // computed once on the host (spec section 11)
    int          batch_m    = 1;
    int          warmup     = 0;
    int          runs       = 1;
    float*       scores     = nullptr;  // pinned, n scores
};

void run_gpu_tree(const TreeJob& job, const RepSink& sink);

// ---------------------------------------------------------------------------
// two_stage (src/two_stage.cpp): int8 scan, host selection, FP32 rescore
// ---------------------------------------------------------------------------
struct Sz8Exception;  // include/quantize.h

struct TwoStageJob {
    const void*         host_codes = nullptr;  // pinned, n x DIMS codes
    const float*        host_rows  = nullptr;  // pinned FP32 corpus, source of the gather
    std::size_t         n          = 0;
    const float*        query      = nullptr;  // exact stage
    float               query_norm = 0.0f;
    const float*        qscaled    = nullptr;  // coarse stage
    float               c0         = 0.0f;
    const Sz8Exception* side       = nullptr;  // sorted by row
    std::size_t         side_count = 0;
    std::size_t         window     = 0;        // rows rescored; 0 selects the certified window
    double              cert_delta = 0.0;      // bound used by the certified window
    int                 k          = TOP_K;
    int                 warmup     = 0;
    int                 runs       = 1;
};

struct TwoStageView {
    const float*         coarse   = nullptr;  // n coarse scores, side list applied
    const std::uint32_t* window   = nullptr;  // rows rescored, in gather order
    const float*         exact    = nullptr;  // their FP32 cosine scores
    std::size_t          window_w = 0;
    const std::uint32_t* top_k    = nullptr;  // final answer, best first
    int                  k        = 0;
};

using TwoStageSink =
    std::function<void(int rep, const PhaseTimes& times, const TwoStageView& view)>;

void run_two_stage(const TwoStageJob& job, const TwoStageSink& sink);

// ---------------------------------------------------------------------------
// Device selection (src/two_stage_gpu.cu): the whole query on the GPU
// ---------------------------------------------------------------------------
// two_stage_gpu       int8 scan, selection on the device, FP32 rescore of the window
//                     reading the rows from pinned host memory over PCIe (zero-copy)
// two_stage_gpu_res   the same, rescoring from an FP32 copy of the corpus on the device
// gpu_warp_topk       gpu_warp fp32 over every row, then the top K selected on the device
// Only the query goes to the device and only the window's rows and scores come back.
enum class PipelineKind { two_stage_gpu, two_stage_gpu_res, gpu_warp_topk };

struct PipelineSetup {
    PipelineKind        kind       = PipelineKind::two_stage_gpu_res;
    const void*         host_codes = nullptr;  // pinned, n x DIMS codes (the two_stage_gpu arms)
    const float*        host_rows  = nullptr;  // pinned FP32 corpus, n x DIMS
    std::size_t         n          = 0;
    const Sz8Exception* side       = nullptr;  // sorted by row
    std::size_t         side_count = 0;
    const float*        centre     = nullptr;  // DIMS values, for the per-query prescale
    float               delta      = 0.0f;     // bin width of the code
    double              eps        = 0.0;
    std::size_t         window     = 0;        // 0: certified window; else a fixed width in [K, n]
    std::size_t         capacity   = 0;        // certified: rows rescored before a fallback pass
    int                 k          = TOP_K;
};

// One query's answer. The vectors are reused from query to query.
struct PipelineAnswer {
    std::vector<std::uint32_t> top_k;          // K rows, best first; ties go to the lower row
    std::vector<float>         top_scores;     // their FP32 cosines
    std::vector<std::uint32_t> window;         // every row rescored (gpu_warp_topk: the K rows)
    std::vector<float>         window_scores;  // their FP32 cosines
    bool                       fallback   = false;  // the certified window exceeded the capacity
    bool                       tie_pass   = false;  // fixed rule: ties at the r-th score taken by row
    float                      kth_coarse = 0.0f;   // two_stage_gpu arms: the K-th coarse score
    double                     threshold  = 0.0;    // certified: kth_coarse - 2 * delta
};

// Device state for one arm over one corpus: codes, rows and buffers are set up
// once, untimed. query() runs one whole query and times every phase:
//   select_ms   host: the query's prescale (q', c0, delta) and the final top K
//   h2d_ms      the query to the device
//   kernel1_ms  the scan (WarpScanner, C1's kernel)
//   kernel2_ms  selection: side-list correction, four radix passes, compaction
//   rescore_ms  FP32 rescore of the window, a fallback pass included
//   d2h2_ms     the window's rows and scores back, a fallback copy included
//   total_ms    host wall time from the prescale to the answer, device idle
class GpuPipeline {
public:
    explicit GpuPipeline(const PipelineSetup& setup);
    ~GpuPipeline();
    GpuPipeline(const GpuPipeline&)            = delete;
    GpuPipeline& operator=(const GpuPipeline&) = delete;

    void        query(const float* q, PhaseTimes& times, PipelineAnswer& answer);
    std::size_t capacity() const;  // rescore slots of the first pass

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// ---------------------------------------------------------------------------
// gpu_shard (src/gpu_shard.cu): gpu_warp over equal shards, one thread per device
// ---------------------------------------------------------------------------
struct ShardJob {
    Format       format      = Format::fp32;
    std::size_t  n_total     = 0;
    int          gpus        = 1;
    bool         device_fill = true;     // counter-based fill on the device (spec section 24)
    std::uint32_t fill_seed  = 0;        // device fill: seed of the counter generator
    float        fill_delta  = 0.0f;     // device fill, int8: bin width; the centre is zero
    const void*  host_rows   = nullptr;  // host path: rows to upload. Device path: optional
                                         // expected bytes; when given, the fill is compared
    const float* query       = nullptr;  // fp32: q; int8: prescaled query
    float        scalar      = 0.0f;     // fp32: |q|; int8: c0
    int          batch_m     = 1;
    int          warmup      = 0;
    int          runs        = 1;
    float*       scores      = nullptr;  // pinned, n_total scores, shard after shard
};

struct ShardReport {
    bool          fill_compared       = false;
    std::uint64_t fill_mismatch_bytes = 0;  // device-filled bytes that differ from host_rows
    // Per device, over the timed repetitions: the CSV row holds only the
    // slowest device's phases, so the others are reported on the console.
    std::vector<std::size_t> device_rows;
    std::vector<double>      device_kernel_ms;  // median, per launch
    std::vector<double>      device_d2h_ms;     // median
};

// First row of shard `shard` when n_total rows are split over `gpus` devices.
// Shards differ in size by at most one row when gpus does not divide n_total.
inline std::size_t shard_begin(std::size_t n_total, int gpus, int shard) {
    return n_total * static_cast<std::size_t>(shard) / static_cast<std::size_t>(gpus);
}

ShardReport run_gpu_shard(const ShardJob& job, const RepSink& sink);

// ---------------------------------------------------------------------------
// Calibration (src/calibrate.cu): the constants of the bytes model
// ---------------------------------------------------------------------------
struct CalibrationRow {
    const char* constant  = "";
    double      value     = 0.0;
    const char* unit      = "";
    int         gpu_index = 0;
    int         rep       = 0;
};

using CalibrationSink = std::function<void(const CalibrationRow& row)>;

// Measures every constant on every visible device: warmup untimed passes, then
// `runs` rows per constant. Returns false if a read-back check failed.
bool run_calibrate(int warmup, int runs, const CalibrationSink& sink);

#endif  // KERNELS_H
