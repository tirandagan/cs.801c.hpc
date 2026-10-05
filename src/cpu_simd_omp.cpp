// cpu_simd_omp.cpp - the fair CPU baseline and the only speedup denominator.
//
// `parallel for schedule(static)` over candidates, `simd reduction` over
// dimensions, in both formats, so the CPU reads exactly the bytes the GPU arm
// it is compared with reads. It is built with the same flags as every other
// translation unit (-O3, -march, -fopenmp): a scalar or single-threaded
// baseline would inflate every GPU ratio.
//
// Binding to the GPU's NUMA node is done by the job script (numactl or
// taskset); this file only reports how many processors it was given.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include <omp.h>

#include "kernels.h"

namespace {

void score_fp32(const float* rows, std::size_t n, const float* query, float query_norm,
                int threads, float* scores) {
#pragma omp parallel for schedule(static) num_threads(threads)
    for (std::size_t c = 0; c < n; ++c) {
        const float* x   = rows + c * DIMS;
        float        dot = 0.0f;
        float        nn  = 0.0f;
#pragma omp simd reduction(+ : dot, nn)
        for (int d = 0; d < DIMS; ++d) {
            dot += query[d] * x[d];
            nn  += x[d] * x[d];
        }
        scores[c] = dot / (query_norm * std::sqrt(nn));
    }
}

// coarse = c0 + sum_d qscaled[d] * k[d]: the dot product in the compressed
// domain, with the centre and the bin width folded into c0 and qscaled.
void score_int8(const std::int8_t* codes, std::size_t n, const float* qscaled, float c0,
                int threads, float* scores) {
#pragma omp parallel for schedule(static) num_threads(threads)
    for (std::size_t c = 0; c < n; ++c) {
        const std::int8_t* k   = codes + c * DIMS;
        float              acc = 0.0f;
#pragma omp simd reduction(+ : acc)
        for (int d = 0; d < DIMS; ++d) {
            acc += qscaled[d] * static_cast<float>(k[d]);
        }
        scores[c] = c0 + acc;
    }
}

}  // namespace

int cpu_available_threads() {
    return omp_get_num_procs();
}

int cpu_team_size(int requested_threads) {
    omp_set_dynamic(0);  // the team size must be the one requested, or the row says otherwise
    int team = 0;
#pragma omp parallel num_threads(requested_threads)
    {
#pragma omp single
        team = omp_get_num_threads();
    }
    return team;
}

void run_cpu_simd_omp(const CpuJob& job, const RepSink& sink) {
    if (job.rows == nullptr || job.query == nullptr || job.scores == nullptr || job.n == 0 ||
        job.threads < 1 || job.batch_m < 1) {
        std::fprintf(stderr, "cpu_simd_omp: invalid job\n");
        std::exit(EXIT_FAILURE);
    }
    omp_set_dynamic(0);

    for (int rep = -job.warmup; rep < job.runs; ++rep) {
        const Clock::time_point begin = Clock::now();
        for (int m = 0; m < job.batch_m; ++m) {
            if (job.format == Format::fp32) {
                score_fp32(static_cast<const float*>(job.rows), job.n, job.query, job.scalar,
                           job.threads, job.scores);
            } else {
                score_int8(static_cast<const std::int8_t*>(job.rows), job.n, job.query,
                           job.scalar, job.threads, job.scores);
            }
        }
        const Clock::time_point end = Clock::now();

        PhaseTimes t;
        t.total_ms   = ms_between(begin, end);
        t.kernel1_ms = t.total_ms / job.batch_m;  // the scoring time, per pass
        sink(rep, t);
    }
}
