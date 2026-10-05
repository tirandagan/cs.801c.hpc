// cpu_oracle.cpp - the trust anchor: FP64 accumulation, one thread, plain loops.
//
// Every other arm is validated against these scores, so this file mirrors the
// mathematics of spec section 3 as directly as it can be written and shares no
// code with any arm it judges. Once it passes, it is left alone: a failing arm
// is fixed in the arm, never here.
//
// It is the correctness reference only, never a speedup denominator.

#include <cmath>
#include <cstddef>

#include "kernels.h"

double oracle_query_norm(const float* query) {
    double sum = 0.0;
    for (int d = 0; d < DIMS; ++d) {
        const double q = static_cast<double>(query[d]);
        sum += q * q;
    }
    return std::sqrt(sum);
}

OracleRow oracle_score_row(const float* query, double query_norm, const float* row) {
    double dot     = 0.0;
    double norm_sq = 0.0;
    double sum_abs = 0.0;
    for (int d = 0; d < DIMS; ++d) {
        const double q    = static_cast<double>(query[d]);
        const double c    = static_cast<double>(row[d]);
        const double term = q * c;  // exact: two 24-bit significands fit in 53 bits
        dot     += term;
        norm_sq += c * c;
        sum_abs += std::fabs(term);
    }
    OracleRow out;
    out.dot     = dot;
    out.cosine  = dot / (query_norm * std::sqrt(norm_sq));
    out.sum_abs = sum_abs;
    return out;
}

double run_cpu_oracle(const float* query, const float* rows, std::size_t n, double* cosine,
                      double* dot, double* sum_abs) {
    const double query_norm = oracle_query_norm(query);  // once, reused for every candidate
    double       checksum   = 0.0;
    for (std::size_t c = 0; c < n; ++c) {
        const OracleRow r = oracle_score_row(query, query_norm, rows + c * DIMS);
        cosine[c]  = r.cosine;
        dot[c]     = r.dot;
        sum_abs[c] = r.sum_abs;
        // The checksum consumes every score: without a use, -O3 may delete the loop.
        checksum += r.cosine;
    }
    return checksum;
}
