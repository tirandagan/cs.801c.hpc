// data_gen.h - seeded input generation and the one-time query-norm precompute.
//
// Two generators produce unit-norm FP32 rows from the same integer recipe:
//
//   StreamGenerator  one std::mt19937, drawn in order: the query first, then
//                    the candidates row by row. main.cpp owns the only
//                    instance, so every arm at a sweep point reads the same
//                    bytes, and the corpus at N is the first N rows of the
//                    stream.
//   counter_*        a counter-based generator that can produce any element
//                    without the ones before it. gpu_shard fills its shards
//                    with it on the device (spec v2 section 24); the host
//                    calls the same functions to check that fill.
//
// Every value is built from integer arithmetic and single correctly rounded
// floating-point operations (int to double, sqrt, divide, multiply, double to
// float). There is no multiply-add for a compiler to contract and no library
// distribution, so host and device, and any two compilers, produce the same
// bits.
//
// The stream generator is host-only and is hidden from .cu translation units
// (the query precompute is visible to them: src/two_stage_gpu.cu prescales each
// query on the host). That keeps <random> out of them: with
// -march set, libstdc++'s <random> pulls in x86 intrinsics headers, which the
// CUDA front end has no reason to parse.
#ifndef DATA_GEN_H
#define DATA_GEN_H

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "kernels.h"

#ifdef __CUDACC__
#define VECSIM_HOST_DEVICE __host__ __device__
#else
#define VECSIM_HOST_DEVICE
#endif

constexpr std::uint32_t kDefaultSeed = 42u;

// The four bytes of one 32-bit draw, summed and centred: an integer in
// [-510, 510], symmetric about zero, close to a normal shape (kurtosis 2.7).
VECSIM_HOST_DEVICE inline int centred_byte_sum(std::uint32_t draw) {
    return static_cast<int>((draw & 0xffu) + ((draw >> 8) & 0xffu) + ((draw >> 16) & 0xffu) +
                            (draw >> 24)) - 510;
}

// DIMS squares of at most 510^2 sum to less than 2^32.
static_assert(static_cast<std::uint64_t>(DIMS) * 510u * 510u < 0xffffffffull,
              "the sum of squares of one row fits in 32 bits");

VECSIM_HOST_DEVICE inline double inverse_norm(std::uint32_t sum_squares) {
    return 1.0 / sqrt(static_cast<double>(sum_squares));
}

VECSIM_HOST_DEVICE inline float unit_value(int raw, double inv_norm) {
    return static_cast<float>(static_cast<double>(raw) * inv_norm);
}

// Draw for element (row, dim) of the counter-based corpus: the SplitMix64
// finalizer applied to a counter offset by the seed.
VECSIM_HOST_DEVICE inline std::uint32_t counter_draw(std::uint32_t seed, std::uint64_t row,
                                                     int dim) {
    std::uint64_t z = row * static_cast<std::uint64_t>(DIMS) + static_cast<std::uint64_t>(dim);
    z += (static_cast<std::uint64_t>(seed) + 1u) * 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return static_cast<std::uint32_t>(z >> 32);
}

VECSIM_HOST_DEVICE inline int counter_raw(std::uint32_t seed, std::uint64_t row, int dim) {
    return centred_byte_sum(counter_draw(seed, row, dim));
}

// Host copy of one row of the counter-based corpus (the device fill kernels in
// src/gpu_shard.cu compute the same values).
inline void counter_fill_row(std::uint32_t seed, std::uint64_t row, float* out) {
    std::uint32_t sum_squares = 0;
    for (int d = 0; d < DIMS; ++d) {
        const int raw = counter_raw(seed, row, d);
        sum_squares += static_cast<std::uint32_t>(raw * raw);
    }
    const double inv_norm = inverse_norm(sum_squares);
    for (int d = 0; d < DIMS; ++d) {
        out[d] = unit_value(counter_raw(seed, row, d), inv_norm);
    }
}

// Query norm, computed once and reused for every candidate (spec section 11).
// Accumulated in double so the FP32 arms all divide by the same, best value.
// (Host code; visible to .cu files too, because the device pipeline
// prescales each query on the host, src/two_stage_gpu.cu.)
inline float query_norm_once(const float* query) {
    double sum = 0.0;
    for (int d = 0; d < DIMS; ++d) {
        sum += static_cast<double>(query[d]) * static_cast<double>(query[d]);
    }
    return static_cast<float>(std::sqrt(sum));
}

// |q|_1, the factor that turns the element bound eps into the score bound.
inline double query_l1_norm(const float* query) {
    double sum = 0.0;
    for (int d = 0; d < DIMS; ++d) {
        sum += std::fabs(static_cast<double>(query[d]));
    }
    return sum;
}

#ifndef __CUDACC__

#include <cstdio>
#include <cstdlib>
#include <random>

// The single sequential generator behind the query and the host corpus.
class StreamGenerator {
public:
    explicit StreamGenerator(std::uint32_t seed) : rng_(seed) {}

    // Writes the next unit-norm vector of DIMS values.
    void next_unit_row(float* out) {
        int           raw[DIMS];
        std::uint32_t sum_squares = 0;
        for (int d = 0; d < DIMS; ++d) {
            raw[d] = centred_byte_sum(static_cast<std::uint32_t>(rng_()));
            sum_squares += static_cast<std::uint32_t>(raw[d] * raw[d]);
        }
        if (sum_squares == 0) {
            std::fprintf(stderr, "data_gen: generated a zero vector; choose another seed\n");
            std::exit(EXIT_FAILURE);
        }
        const double inv_norm = inverse_norm(sum_squares);
        for (int d = 0; d < DIMS; ++d) {
            out[d] = unit_value(raw[d], inv_norm);
        }
    }

private:
    std::mt19937 rng_;
};

#endif  // !__CUDACC__

#endif  // DATA_GEN_H
