// timing.h - the one copy of the timing harness.
//
// Host side: the monotonic clock, the per-repetition record that becomes one
// CSV row, and the summary printed on the console (median, order-statistic 95%
// interval, minimum). Device side, visible to .cu files only: an owning pair
// of CUDA events recorded in the stream of the work they time.
#ifndef TIMING_H
#define TIMING_H

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <vector>

#ifdef __CUDACC__
#include "cuda_utils.h"
#endif

// steady_clock is monotonic. system_clock can jump and high_resolution_clock
// may alias it, so neither is used anywhere in this project.
using Clock = std::chrono::steady_clock;

inline double ms_between(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

// One timed repetition, one CSV row. Phases an arm does not have stay 0.0.
// Scopes (kernel, resident, streamed) are derived in analysis, never stored.
struct PhaseTimes {
    // Every GPU arm. For the CPU arms kernel1_ms holds the scoring time.
    // kernel1_ms and kernel2_ms are per launch: the event span divided by batch_m.
    double h2d_ms     = 0.0;
    double kernel1_ms = 0.0;
    double kernel2_ms = 0.0;  // gpu_tree; the device pipelines' selection span
    double d2h_ms     = 0.0;
    // The two_stage arms (rescore and d2h2 also the device pipelines'; spec v4 §17).
    double select_ms  = 0.0;
    double gather_ms  = 0.0;
    double h2d2_ms    = 0.0;
    double rescore_ms = 0.0;
    double d2h2_ms    = 0.0;
    // Host wall time of the whole repetition, stopped after the device has
    // synchronized. Includes all batch_m launches.
    double total_ms   = 0.0;
};

// Sum of the seven phases of two_stage, compared with total_ms by H6.
inline double composed_two_stage_ms(const PhaseTimes& t) {
    return t.kernel1_ms + t.d2h_ms + t.select_ms + t.gather_ms + t.h2d2_ms + t.rescore_ms +
           t.d2h2_ms;
}

struct Summary {
    double median   = 0.0;
    double lower    = 0.0;   // order-statistic 95% interval of the median
    double upper    = 0.0;
    double minimum  = 0.0;
    bool   interval = false; // false when too few repetitions give 95% coverage
    int    count    = 0;
};

// Median, minimum and the narrowest symmetric pair of order statistics whose
// coverage of the median under Binomial(n, 1/2) is at least 95%. For n = 30
// that pair is the 10th and 21st smallest values.
inline Summary summarize(std::vector<double> values) {
    Summary s;
    s.count = static_cast<int>(values.size());
    if (values.empty()) {
        return s;
    }
    std::sort(values.begin(), values.end());
    const std::size_t n = values.size();
    s.minimum = values.front();
    s.median  = (n % 2 == 1) ? values[n / 2] : 0.5 * (values[n / 2 - 1] + values[n / 2]);
    s.lower   = values.front();
    s.upper   = values.back();

    const double log_half_n = -static_cast<double>(n) * std::log(2.0);
    std::vector<double> pmf(n + 1);
    for (std::size_t k = 0; k <= n; ++k) {
        pmf[k] = std::exp(std::lgamma(static_cast<double>(n) + 1.0) -
                          std::lgamma(static_cast<double>(k) + 1.0) -
                          std::lgamma(static_cast<double>(n - k) + 1.0) + log_half_n);
    }
    for (std::size_t j = n / 2; j >= 1; --j) {  // rank j is 1-based
        double coverage = 0.0;
        for (std::size_t k = j; k + j <= n; ++k) {
            coverage += pmf[k];
        }
        if (coverage >= 0.95) {
            s.lower    = values[j - 1];
            s.upper    = values[n - j];
            s.interval = true;
            break;
        }
    }
    return s;
}

#ifdef __CUDACC__

// Two events recorded in the default stream around one phase. ms() waits for
// the stop event before reading, so it doubles as the phase's execution-error
// check. A pair that was not recorded since the last read reports 0.0.
class EventPair {
public:
    EventPair() {
        CUDA_CHECK(cudaEventCreate(&start_));
        CUDA_CHECK(cudaEventCreate(&stop_));
    }
    ~EventPair() {
        CUDA_CHECK_TEARDOWN(cudaEventDestroy(start_));
        CUDA_CHECK_TEARDOWN(cudaEventDestroy(stop_));
    }
    EventPair(const EventPair&)            = delete;
    EventPair& operator=(const EventPair&) = delete;

    void start() { CUDA_CHECK(cudaEventRecord(start_)); }
    void stop() {
        CUDA_CHECK(cudaEventRecord(stop_));
        recorded_ = true;
    }
    double ms() {
        if (!recorded_) {
            return 0.0;
        }
        float elapsed = 0.0f;
        CUDA_CHECK(cudaEventSynchronize(stop_));
        CUDA_CHECK(cudaEventElapsedTime(&elapsed, start_, stop_));
        recorded_ = false;
        return static_cast<double>(elapsed);
    }

private:
    cudaEvent_t start_    = nullptr;
    cudaEvent_t stop_     = nullptr;
    bool        recorded_ = false;
};

#endif  // __CUDACC__

#endif  // TIMING_H
