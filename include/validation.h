// validation.h - the predicates that gate every timing (spec v2 section 18).
//
// Lossless arms (fp32), per candidate, against the FP64 oracle:
//     |ref - got| <= kAbs + DIMS * u * sum_d |q_d c_d|,   u = 2^-24, kAbs = 1e-6
// The tolerance is the summation error bound of an FP32 dot product, with the
// sum of magnitudes taken by the oracle. It replaces a fixed relative
// tolerance because no FP32 arm is a reference for another.
//
// Lossy arm (int8), per candidate, against the oracle's dot product:
//     |coarse - exact| <= eps * |q|_1 + the lossless term
// with zero violations required.
//
// Scores are never compared bit for bit: parallel reductions sum in a
// different order than the oracle does.
#ifndef VALIDATION_H
#define VALIDATION_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

#include "kernels.h"

constexpr double kUnitRoundoff = 5.9604644775390625e-8;  // 2^-24
constexpr double kAbsTolerance = 1e-6;

inline double lossless_tolerance(double sum_abs_terms) {
    return kAbsTolerance + static_cast<double>(DIMS) * kUnitRoundoff * sum_abs_terms;
}

// A NaN never satisfies <=, and the explicit test makes an infinity fail too.
inline bool lossless_ok(double ref, float got, double sum_abs_terms) {
    return std::isfinite(got) &&
           std::fabs(ref - static_cast<double>(got)) <= lossless_tolerance(sum_abs_terms);
}

inline bool bound_ok(double exact, float coarse, double eps, double q_l1, double sum_abs_terms) {
    return std::isfinite(coarse) &&
           std::fabs(exact - static_cast<double>(coarse)) <=
               eps * q_l1 + lossless_tolerance(sum_abs_terms);
}

// What one repetition's output looks like against the oracle. These three
// values are the last three CSV columns.
struct Verdict {
    double        checksum     = 0.0;  // sum of the scores checked
    double        max_abs_err  = 0.0;  // infinity if a score is not finite
    std::uint64_t violations   = 0;
    std::size_t   first_bad    = 0;    // index of the first violation, if any
};

namespace validation_detail {

inline void record(Verdict& v, std::size_t index, double ref, float got, bool ok) {
    v.checksum += static_cast<double>(got);
    const double err = std::isfinite(got) ? std::fabs(ref - static_cast<double>(got))
                                          : std::numeric_limits<double>::infinity();
    if (err > v.max_abs_err) {
        v.max_abs_err = err;
    }
    if (!ok) {
        if (v.violations == 0) {
            v.first_bad = index;
        }
        ++v.violations;
    }
}

}  // namespace validation_detail

inline Verdict check_lossless(const float* got, const double* ref, const double* sum_abs,
                              std::size_t n) {
    Verdict v;
    for (std::size_t i = 0; i < n; ++i) {
        validation_detail::record(v, i, ref[i], got[i], lossless_ok(ref[i], got[i], sum_abs[i]));
    }
    return v;
}

inline Verdict check_bound(const float* coarse, const double* exact, const double* sum_abs,
                           std::size_t n, double eps, double q_l1) {
    Verdict v;
    for (std::size_t i = 0; i < n; ++i) {
        validation_detail::record(v, i, exact[i], coarse[i],
                                  bound_ok(exact[i], coarse[i], eps, q_l1, sum_abs[i]));
    }
    return v;
}

// Bound on |coarse - q.x| that a certified window relies on (spec section 22):
// the quantization bound eps * |q|_1, plus a rigorous allowance for evaluating
// c0 + sum_d q'_d k_d in FP32 (every |k_d| <= 127, so the summed magnitudes are
// at most |c0| + 127 * delta * |q|_1), plus room for the difference between a
// dot product and a cosine of unit-norm FP32 vectors.
//
// The encoder forms (x - centre) / delta in FP32. Rounding in the subtraction
// and the division can carry a value across a bin edge when it lies within
// 127.5 * 2^-23 bins of one, so a stored element can miss eps by a relative
// 127.5 * 2^-22, about 3e-5. kEncoderSlack allows for it; without it the word
// "certified" would rest on a bound that holds only in exact arithmetic.
constexpr double kEncoderSlack = 127.5 * 4.0 * kUnitRoundoff;  // 127.5 * 2^-22

inline double certified_delta(double eps, double q_l1, double c0, double delta) {
    return eps * q_l1 * (1.0 + kEncoderSlack) +
           2.0 * static_cast<double>(DIMS) * kUnitRoundoff *
               (std::fabs(c0) + 127.0 * delta * q_l1) +
           4.0 * kAbsTolerance;
}

// Indices of the k largest scores, best first; ties go to the lower index.
template <typename T>
inline std::vector<std::uint32_t> top_k_indices(const T* scores, std::size_t n, int k) {
    std::vector<std::uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0u);
    const std::size_t keep = std::min(n, static_cast<std::size_t>(k > 0 ? k : 0));
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(keep),
                      order.end(), [scores](std::uint32_t a, std::uint32_t b) {
                          return scores[a] > scores[b] || (scores[a] == scores[b] && a < b);
                      });
    order.resize(keep);
    return order;
}

struct TopKCheck {
    int  hits             = 0;      // returned rows that are in the oracle's top K
    bool same_set         = false;  // recall 1.000 by strict set equality
    bool within_tolerance = false;  // every returned row is in the top K up to FP32 rounding
};

// `got` holds k distinct row indices. A returned row outside the oracle's set
// is tolerated only when its exact score is within rounding of the oracle's
// K-th score: two candidates that close cannot be ordered by an FP32 stage.
inline TopKCheck check_top_k(const std::uint32_t* got, int k,
                             const std::vector<std::uint32_t>& want,
                             const double* exact_cosine, const double* sum_abs) {
    TopKCheck check;
    if (k <= 0 || want.size() != static_cast<std::size_t>(k)) {
        return check;
    }
    double worst_want_tolerance = 0.0;
    for (std::uint32_t w : want) {
        worst_want_tolerance = std::max(worst_want_tolerance, lossless_tolerance(sum_abs[w]));
    }
    const double kth = exact_cosine[want.back()];
    bool distinct = true;
    bool close    = true;
    for (int i = 0; i < k; ++i) {
        for (int j = 0; j < i; ++j) {
            distinct = distinct && got[i] != got[j];
        }
        if (std::find(want.begin(), want.end(), got[i]) != want.end()) {
            ++check.hits;
        } else if (!(exact_cosine[got[i]] >=
                     kth - lossless_tolerance(sum_abs[got[i]]) - worst_want_tolerance)) {
            close = false;
        }
    }
    check.same_set         = distinct && check.hits == k;
    check.within_tolerance = distinct && close;
    return check;
}

#endif  // VALIDATION_H
