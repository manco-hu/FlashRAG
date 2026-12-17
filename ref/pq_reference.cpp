#include "../common/pq_abi.hpp"

namespace {
using namespace flashrag;
constexpr uint32_t subspaces = code_bytes;

float adc_score(const uint8_t* code, const float* lut) {
    float partial[subspaces];
    for (uint32_t m = 0; m < subspaces; ++m) {
        partial[m] = lut[m * codewords + code[m]];
    }
    for (uint32_t width = subspaces / 2; width != 0; width /= 2) {
        for (uint32_t i = 0; i < width; ++i) {
            partial[i] = partial[2 * i] + partial[2 * i + 1];
        }
    }
    return partial[0];
}
}

extern "C" void flashrag_score(const uint8_t* codes, uint32_t rows,
                               const float* lut, float* scores) {
    for (uint32_t row = 0; row < rows; ++row) {
        scores[row] = adc_score(codes + uint64_t(row) * subspaces, lut);
    }
}

// Return the total matches so callers can detect a truncated output buffer.
extern "C" uint32_t flashrag_filter(const uint8_t* codes, uint32_t rows,
                                    const float* lut, const float* thresholds,
                                    uint32_t list, uint32_t* records, uint32_t capacity) {
    uint32_t matches = 0;
    for (uint32_t row = 0; row < rows; ++row) {
        const float score = adc_score(codes + uint64_t(row) * subspaces, lut);
        for (uint32_t level = 0; level < levels; ++level) {
            if (score <= thresholds[level]) {
                if (matches < capacity) {
                    records[matches] = pack(level, list, row);
                }
                ++matches;
                break;
            }
        }
    }
    return matches;
}
