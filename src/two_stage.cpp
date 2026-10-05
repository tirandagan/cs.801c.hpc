// two_stage.cpp - reduced scan, host selection, exact rescore of a window (H6).
//
// One repetition runs the whole pipeline, every phase timed on its own:
//
//   kernel1_ms  gpu_warp int8 scan of all N candidates (codes resident on the device)
//   d2h_ms      N coarse scores to the host
//   select_ms   host: side-list correction, selection of the window of W rows,
//               and the final top-K over the W rescored rows
//   gather_ms   host: W FP32 rows copied from the pinned corpus into pinned staging
//   h2d2_ms     staging to the device
//   rescore_ms  gpu_warp fp32 over the W rows
//   d2h2_ms     W exact scores to the host
//
// total_ms is the host wall time around all of it. H6 compares it with the sum
// of the seven phases. GPU phases are event pairs; host phases are
// steady_clock spans that start after a blocking copy has returned.
//
// The window is either a fixed width W (the widths measured offline, spec
// section 25) or, with window == 0, the certified window of spec section 22:
// every candidate whose coarse score is at least c_(K) - 2 * delta. Rescoring
// the certified window returns the exact top K.
//
// This file is host-only. It drives the device through WarpScanner and never
// includes a CUDA header.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

#include "kernels.h"
#include "quantize.h"

namespace {

// Best first; ties go to the lower row so the result does not depend on the
// library's partitioning order.
struct ByScoreDescending {
    const float* scores;
    bool operator()(std::uint32_t a, std::uint32_t b) const {
        return scores[a] > scores[b] || (scores[a] == scores[b] && a < b);
    }
};

bool all_finite(const float* values, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(values[i])) {
            return false;
        }
    }
    return true;
}

// Puts the window's rows in order[0, w) and returns w. `order` is refilled on
// every call so each repetition starts from the same state.
std::size_t select_window(const float* coarse, std::size_t n, std::size_t fixed_w, int k,
                          double cert_delta, std::vector<std::uint32_t>& order) {
    std::iota(order.begin(), order.end(), 0u);
    const ByScoreDescending better{coarse};
    if (fixed_w > 0) {
        if (fixed_w < n) {  // one nth_element pass; the window itself stays unsorted
            std::nth_element(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(fixed_w),
                             order.end(), better);
        }
        return fixed_w;
    }
    // Certified: find the K-th largest coarse score, then keep every candidate
    // within 2 * delta of it. A candidate below that threshold cannot be among
    // the exact top K.
    std::nth_element(order.begin(), order.begin() + (k - 1), order.end(), better);
    const double threshold = static_cast<double>(coarse[order[static_cast<std::size_t>(k - 1)]]) -
                             2.0 * cert_delta;
    const auto split = std::partition(order.begin(), order.end(), [&](std::uint32_t row) {
        return static_cast<double>(coarse[row]) >= threshold;
    });
    return static_cast<std::size_t>(split - order.begin());
}

}  // namespace

void run_two_stage(const TwoStageJob& job, const TwoStageSink& sink) {
    const std::size_t n = job.n;
    if (job.host_codes == nullptr || job.host_rows == nullptr || job.query == nullptr ||
        job.qscaled == nullptr || n == 0 || job.k < 1 || static_cast<std::size_t>(job.k) > n ||
        n > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()) ||
        (job.window != 0 && (job.window < static_cast<std::size_t>(job.k) || job.window > n)) ||
        (job.window == 0 && !(job.cert_delta > 0.0))) {
        std::fprintf(stderr, "two_stage: invalid job (n=%zu window=%zu k=%d)\n", n, job.window,
                     job.k);
        std::exit(EXIT_FAILURE);
    }

    // Coarse stage: the codes are resident. They are uploaded once here, and
    // that copy belongs to no phase of the pipeline.
    WarpScanner coarse_scan(Format::int8, n);
    coarse_scan.set_query(job.qscaled, job.c0);
    coarse_scan.upload(job.host_codes, n);
    gpu_synchronize();
    coarse_scan.times();  // clears the upload's event pair; the value is not a phase

    PinnedBuffer<float>        coarse(n);
    std::vector<std::uint32_t> order(n);

    // Priming pass, untimed. It fixes the window width, which is the same on
    // every repetition because the data is, and it checks that both stages
    // return finite scores: a NaN would break the ordering the selections
    // rely on.
    coarse_scan.launch(n, 1);
    coarse_scan.download(coarse.get(), n);
    gpu_synchronize();
    coarse_scan.times();
    if (!all_finite(coarse.get(), n)) {
        std::fprintf(stderr, "two_stage: the coarse scan returned a non-finite score\n");
        std::exit(EXIT_FAILURE);
    }
    sz8_apply_side_list(coarse.get(), job.side, job.side_count, job.query);
    const std::size_t window_w =
        select_window(coarse.get(), n, job.window, job.k, job.cert_delta, order);

    PinnedBuffer<float>        staging(window_w * DIMS);
    PinnedBuffer<float>        exact(window_w);
    std::vector<std::uint32_t> position(window_w);
    std::vector<std::uint32_t> top_k(static_cast<std::size_t>(job.k));
    WarpScanner                rescore_scan(Format::fp32, window_w);
    rescore_scan.set_query(job.query, job.query_norm);

    const std::size_t row_size = static_cast<std::size_t>(DIMS) * sizeof(float);
    const auto gather = [&](std::size_t w) {
        for (std::size_t j = 0; j < w; ++j) {
            std::memcpy(staging.get() + j * DIMS,
                        job.host_rows + static_cast<std::size_t>(order[j]) * DIMS, row_size);
        }
    };

    gather(window_w);
    rescore_scan.upload(staging.get(), window_w);
    rescore_scan.launch(window_w, 1);
    rescore_scan.download(exact.get(), window_w);
    gpu_synchronize();
    rescore_scan.times();
    if (!all_finite(exact.get(), window_w)) {
        std::fprintf(stderr, "two_stage: the rescore returned a non-finite score\n");
        std::exit(EXIT_FAILURE);
    }

    for (int rep = -job.warmup; rep < job.runs; ++rep) {
        const Clock::time_point begin = Clock::now();

        // 1. Reduced scan, then N coarse scores to the host (blocking copy).
        coarse_scan.launch(n, 1);
        coarse_scan.download(coarse.get(), n);

        // 2. Host selection.
        const Clock::time_point select_begin = Clock::now();
        sz8_apply_side_list(coarse.get(), job.side, job.side_count, job.query);
        const std::size_t w =
            select_window(coarse.get(), n, job.window, job.k, job.cert_delta, order);
        const Clock::time_point select_end = Clock::now();
        if (w != window_w) {
            std::fprintf(stderr, "two_stage: window width changed between passes (%zu, %zu)\n",
                         window_w, w);
            std::exit(EXIT_FAILURE);
        }

        // 3. Gather the window's FP32 rows into pinned staging.
        gather(w);
        const Clock::time_point gather_end = Clock::now();

        // 4. Exact rescore of the window (blocking copies on both sides).
        rescore_scan.upload(staging.get(), w);
        rescore_scan.launch(w, 1);
        rescore_scan.download(exact.get(), w);

        // 5. Final top-K over the W exact scores; counted in select_ms.
        const Clock::time_point final_begin = Clock::now();
        std::iota(position.begin(), position.end(), 0u);
        const float*               exact_scores = exact.get();
        const std::uint32_t*       rows         = order.data();
        std::partial_sort(position.begin(), position.begin() + job.k, position.end(),
                          [exact_scores, rows](std::uint32_t a, std::uint32_t b) {
                              return exact_scores[a] > exact_scores[b] ||
                                     (exact_scores[a] == exact_scores[b] && rows[a] < rows[b]);
                          });
        for (int i = 0; i < job.k; ++i) {
            top_k[static_cast<std::size_t>(i)] = order[position[static_cast<std::size_t>(i)]];
        }
        const Clock::time_point final_end = Clock::now();

        gpu_synchronize();  // the device is idle before the host clock stops
        const Clock::time_point end = Clock::now();

        const WarpPassTimes scan_times    = coarse_scan.times();
        const WarpPassTimes rescore_times = rescore_scan.times();
        PhaseTimes          t;
        t.kernel1_ms = scan_times.kernel_ms;
        t.d2h_ms     = scan_times.d2h_ms;
        t.select_ms  = ms_between(select_begin, select_end) + ms_between(final_begin, final_end);
        t.gather_ms  = ms_between(select_end, gather_end);
        t.h2d2_ms    = rescore_times.h2d_ms;
        t.rescore_ms = rescore_times.kernel_ms;
        t.d2h2_ms    = rescore_times.d2h_ms;
        t.total_ms   = ms_between(begin, end);

        TwoStageView view;
        view.coarse   = coarse.get();
        view.window   = order.data();
        view.exact    = exact.get();
        view.window_w = w;
        view.top_k    = top_k.data();
        view.k        = job.k;
        sink(rep, t, view);
    }
}
