#pragma once
#include <cstdint>

namespace flashrag {

constexpr uint32_t code_bytes = 64;
constexpr uint32_t codewords = 256;
constexpr uint32_t lut_entries = code_bytes * codewords;
constexpr uint32_t levels = 4;
constexpr uint32_t list_bits = 11;
constexpr uint32_t row_bits = 19;
constexpr uint32_t max_lists = 1U << list_bits;
constexpr uint32_t max_rows_per_list = 1U << row_bits;
constexpr uint32_t descriptor_words = 4;
constexpr uint32_t result_words = 3;

enum DescriptorWord : uint32_t { offset_beats, rows, list_id, lut_id };
enum ResultWord : uint32_t { written, matched, status };
enum Status : uint32_t { invalid_batch = 1, invalid_thresholds = 2, invalid_descriptor = 4 };

constexpr uint32_t pack(uint32_t level, uint32_t list, uint32_t row) {
    return (level << (list_bits + row_bits)) | (list << row_bits) | row;
}

}  // namespace flashrag
