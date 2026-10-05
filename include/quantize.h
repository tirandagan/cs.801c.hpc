// quantize.h - the 8-bit error-bounded code of spec v2 section 22 (host only).
//
// For dimension d with centre mu_d and absolute error bound eps: bin width
// delta = 2 * eps, code k = round_half_even((x - mu) / delta) saturated to
// [-127, 127]. A saturated element is an exception: its row, dimension and
// residual x - (mu + k * delta) go to a host side list, and adding
// q_d * residual to the row's coarse score removes that element's error.
//
// The reference implementation is analysis/quantize.py. The codes produced
// here must equal its codes bit for bit, so the element arithmetic is FP32
// throughout and in the same order: subtract, divide, round half to even,
// clamp. Residuals may differ from the reference in the last bit, because a
// compiler may contract mu + k * delta into one fused multiply-add.
#ifndef QUANTIZE_H
#define QUANTIZE_H

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "kernels.h"

struct Sz8Exception {
    std::uint32_t row;
    std::uint16_t dim;
    float         residual;  // x - (centre + k * delta)
};

// Bin width as the reference computes it: 2 * eps in double, rounded to FP32.
inline float sz8_delta(double eps) {
    return static_cast<float>(2.0 * eps);
}

// Unclamped bin index. std::nearbyint rounds half to even under the default
// rounding mode, like np.rint; std::lround would round half away from zero.
inline float sz8_bin(float x, float centre, float delta) {
    return std::nearbyint((x - centre) / delta);
}

// The negated comparison sends a NaN to -127 and marks it saturated, so a bad
// input surfaces as a NaN residual instead of an undefined conversion.
inline float sz8_clamp(float bin) {
    if (!(bin >= -kCodeLimit)) {
        return -kCodeLimit;
    }
    return bin > kCodeLimit ? kCodeLimit : bin;
}

// Per-dimension mean of the first n rows, accumulated in double, in row order
// so the result does not depend on the thread count.
inline void sz8_compute_centre(const float* rows, std::size_t n, float* centre) {
    std::vector<double> total(DIMS, 0.0);
    for (std::size_t r = 0; r < n; ++r) {
        const float* x = rows + r * DIMS;
        for (int d = 0; d < DIMS; ++d) {
            total[d] += static_cast<double>(x[d]);
        }
    }
    for (int d = 0; d < DIMS; ++d) {
        centre[d] = static_cast<float>(total[d] / static_cast<double>(n));
    }
}

// Entry point that takes the centre (used for the golden sample, whose centre
// comes from a corpus larger than the sample, and for a zero-centre code).
// Writes n x DIMS codes, replaces `side` with the exceptions in row-major
// order, and returns the bin width.
inline float sz8_encode_with_centre(const float* rows, std::size_t n, const float* centre,
                                    double eps, std::int8_t* codes,
                                    std::vector<Sz8Exception>& side) {
    const float delta = sz8_delta(eps);
    side.clear();
    for (std::size_t r = 0; r < n; ++r) {
        const float* x         = rows + r * DIMS;
        std::int8_t* k         = codes + r * DIMS;
        int          saturated = 0;
        for (int d = 0; d < DIMS; ++d) {
            const float bin     = sz8_bin(x[d], centre[d], delta);
            const float clamped = sz8_clamp(bin);
            saturated += (bin != clamped) ? 1 : 0;
            k[d] = static_cast<std::int8_t>(clamped);
        }
        if (saturated == 0) {
            continue;
        }
        for (int d = 0; d < DIMS; ++d) {  // rare path: collect this row's exceptions
            const float bin     = sz8_bin(x[d], centre[d], delta);
            const float clamped = sz8_clamp(bin);
            if (bin != clamped) {
                Sz8Exception e;
                e.row      = static_cast<std::uint32_t>(r);
                e.dim      = static_cast<std::uint16_t>(d);
                e.residual = x[d] - (centre[d] + clamped * delta);
                side.push_back(e);
            }
        }
    }
    return delta;
}

// Entry point that computes the centre from the rows it encodes.
inline float sz8_encode(const float* rows, std::size_t n, double eps, float* centre,
                        std::int8_t* codes, std::vector<Sz8Exception>& side) {
    sz8_compute_centre(rows, n, centre);
    return sz8_encode_with_centre(rows, n, centre, eps, codes, side);
}

// Query side, once per query: qscaled[d] = delta * q[d]; returns c0 = q . centre.
// The device then computes coarse = c0 + sum_d qscaled[d] * k[d].
inline float sz8_prescale_query(const float* query, const float* centre, float delta,
                                float* qscaled) {
    double c0 = 0.0;
    for (int d = 0; d < DIMS; ++d) {
        c0 += static_cast<double>(query[d]) * static_cast<double>(centre[d]);
        qscaled[d] = delta * query[d];
    }
    return static_cast<float>(c0);
}

// Host, after the scores have returned: each exception adds q_d * residual to
// its row's score. Accumulated through double so the correction costs one
// rounding per entry.
inline void sz8_apply_side_list(float* scores, const Sz8Exception* side, std::size_t count,
                                const float* query) {
    for (std::size_t i = 0; i < count; ++i) {
        const Sz8Exception& e = side[i];
        scores[e.row] = static_cast<float>(
            static_cast<double>(scores[e.row]) +
            static_cast<double>(query[e.dim]) * static_cast<double>(e.residual));
    }
}

// Number of distinct rows in a side list sorted by row.
inline std::size_t sz8_exception_rows(const std::vector<Sz8Exception>& side) {
    std::size_t rows = 0;
    for (std::size_t i = 0; i < side.size(); ++i) {
        if (i == 0 || side[i].row != side[i - 1].row) {
            ++rows;
        }
    }
    return rows;
}

// ---------------------------------------------------------------------------
// Golden sample check
// ---------------------------------------------------------------------------
// File written by analysis/export_golden.py, little-endian:
//   char[8]  magic "SZ8GOLD1"      uint32 version (1)   uint32 rows
//   uint32   dims                  uint32 side_count    float64 eps
//   float32  delta                 uint32 reserved (0)
//   float32  centre[dims]          float32 vectors[rows * dims]
//   int8     codes[rows * dims]    uint32 side_rows[side_count]
//   uint32   side_dims[side_count] float32 side_residual[side_count]
struct GoldenReport {
    bool          pass              = false;
    std::string   error;            // non-empty when the file could not be used
    std::size_t   rows              = 0;
    std::size_t   side_expected     = 0;
    std::size_t   side_found        = 0;
    double        eps               = 0.0;
    bool          delta_equal       = false;
    std::uint64_t code_mismatches   = 0;
    std::size_t   first_bad_row     = 0;
    int           first_bad_dim     = 0;
    int           first_bad_want    = 0;
    int           first_bad_got     = 0;
    bool          side_positions_ok = false;
    double        max_residual_diff = 0.0;
    bool          residuals_ok      = false;
};

namespace quantize_detail {

template <typename T>
inline bool read_array(std::FILE* file, std::vector<T>& out, std::size_t count) {
    out.resize(count);
    return count == 0 || std::fread(out.data(), sizeof(T), count, file) == count;
}

}  // namespace quantize_detail

// Encodes the sample's vectors with the sample's centre and eps, then compares:
// codes byte for byte, exception positions exactly, residuals to a few ulps.
inline GoldenReport sz8_check_golden(const std::string& path) {
    GoldenReport report;
    std::FILE*   file = std::fopen(path.c_str(), "rb");
    if (file == nullptr) {
        report.error = "cannot open " + path;
        return report;
    }

    unsigned char header[40];
    std::uint32_t version = 0, rows = 0, dims = 0, side_count = 0, reserved = 0;
    double        eps        = 0.0;
    float         file_delta = 0.0f;
    bool          ok         = std::fread(header, 1, sizeof header, file) == sizeof header;
    if (ok) {
        std::memcpy(&version, header + 8, 4);
        std::memcpy(&rows, header + 12, 4);
        std::memcpy(&dims, header + 16, 4);
        std::memcpy(&side_count, header + 20, 4);
        std::memcpy(&eps, header + 24, 8);
        std::memcpy(&file_delta, header + 32, 4);
        std::memcpy(&reserved, header + 36, 4);
    }
    if (!ok || std::memcmp(header, "SZ8GOLD1", 8) != 0 || version != 1u || reserved != 0u) {
        report.error = path + ": not an SZ8GOLD1 version 1 file (or a big-endian host)";
    } else if (dims != static_cast<std::uint32_t>(DIMS) || rows == 0u) {
        report.error = path + ": expected " + std::to_string(DIMS) + " dimensions and at least one row";
    } else if (!(eps > 0.0)) {
        report.error = path + ": eps must be positive";
    }

    std::vector<float>         centre, vectors, want_residual;
    std::vector<std::int8_t>   want_codes;
    std::vector<std::uint32_t> want_rows, want_dims;
    if (report.error.empty()) {
        const std::size_t elements = static_cast<std::size_t>(rows) * DIMS;
        ok = quantize_detail::read_array(file, centre, DIMS) &&
             quantize_detail::read_array(file, vectors, elements) &&
             quantize_detail::read_array(file, want_codes, elements) &&
             quantize_detail::read_array(file, want_rows, side_count) &&
             quantize_detail::read_array(file, want_dims, side_count) &&
             quantize_detail::read_array(file, want_residual, side_count);
        if (!ok) {
            report.error = path + ": file is shorter than its header says";
        } else if (std::fgetc(file) != EOF) {
            report.error = path + ": file is longer than its header says";
        }
    }
    std::fclose(file);
    if (!report.error.empty()) {
        return report;
    }

    report.rows          = rows;
    report.eps           = eps;
    report.side_expected = side_count;

    std::vector<std::int8_t>  codes(vectors.size());
    std::vector<Sz8Exception> side;
    const float delta = sz8_encode_with_centre(vectors.data(), rows, centre.data(), eps,
                                               codes.data(), side);
    report.delta_equal = std::memcmp(&delta, &file_delta, sizeof delta) == 0;
    report.side_found  = side.size();

    for (std::size_t i = 0; i < codes.size(); ++i) {
        if (codes[i] != want_codes[i]) {
            if (report.code_mismatches == 0) {
                report.first_bad_row  = i / DIMS;
                report.first_bad_dim  = static_cast<int>(i % DIMS);
                report.first_bad_want = want_codes[i];
                report.first_bad_got  = codes[i];
            }
            ++report.code_mismatches;
        }
    }

    report.side_positions_ok = side.size() == side_count;
    report.residuals_ok      = report.side_positions_ok;
    for (std::size_t i = 0; report.side_positions_ok && i < side.size(); ++i) {
        if (side[i].row != want_rows[i] || side[i].dim != want_dims[i]) {
            report.side_positions_ok = false;
            report.residuals_ok      = false;
            break;
        }
        const std::size_t at = static_cast<std::size_t>(side[i].row) * DIMS + side[i].dim;
        const double diff = std::fabs(static_cast<double>(side[i].residual) -
                                      static_cast<double>(want_residual[i]));
        // A few ulps of the reconstructed value: the room one fused
        // multiply-add in centre + k * delta can take.
        const double tolerance =
            8.0 * static_cast<double>(FLT_EPSILON) *
            (std::fabs(static_cast<double>(vectors[at])) +
             std::fabs(static_cast<double>(centre[side[i].dim])) +
             static_cast<double>(kCodeLimit) * static_cast<double>(delta));
        if (diff > report.max_residual_diff) {
            report.max_residual_diff = diff;
        }
        if (!(diff <= tolerance)) {
            report.residuals_ok = false;
        }
    }

    report.pass = report.delta_equal && report.code_mismatches == 0 &&
                  report.side_positions_ok && report.residuals_ok;
    return report;
}

#endif  // QUANTIZE_H
