#include "pq_filter.hpp"
#include <array>
#include <cassert>
#include <iostream>
#include <vector>

extern "C" uint32_t flashrag_filter(const uint8_t*, uint32_t, const float*,
                                    const float*, uint32_t, uint32_t*, uint32_t);

int main() {
    using namespace flashrag;
    constexpr uint32_t sentinel = 0x5A5A5A5A;
    std::array<ap_uint<512>, 64> beats{};
    std::array<uint8_t, 64 * code_bytes> raw{};
    std::array<float, 2 * lut_entries> luts{};
    for (uint32_t i = 0; i < luts.size(); ++i) {
        luts[i] = static_cast<float>((i * 19 + i / 253) % 123) / 64.0f;
    }
    for (uint32_t row = 0; row < 64; ++row) {
        for (uint32_t m = 0; m < code_bytes; ++m) {
            const uint8_t code = uint8_t(row * 19 + m * 23 + row * m);
            beats[row].range(8 * m + 7, 8 * m) = code;
            raw[row * code_bytes + m] = code;
        }
    }

    const std::array<uint32_t, 16> desc = {
        4,  10,  0,    1,
        21, 0,   123,  0,
        30, 24,  2047, 0,
        0,  0,   0,    0,
    };
    const float thresholds[levels] = {48.0f, 56.0f, 60.0f, 64.0f};
    std::vector<uint32_t> expected;
    for (uint32_t i = 0; i < 3; ++i) {
        const uint32_t* d = desc.data() + i * descriptor_words;
        std::array<uint32_t, 64> local{};
        const auto matches = flashrag_filter(
            raw.data() + d[offset_beats] * code_bytes, d[rows],
            luts.data() + d[lut_id] * lut_entries, thresholds,
            d[list_id], local.data(), local.size());
        expected.insert(expected.end(), local.begin(), local.begin() + matches);
    }
    assert(!expected.empty() && expected.size() < 34);
    for (uint32_t capacity : {0U, 3U, 64U}) {
        std::array<uint32_t, 64> records;
        records.fill(sentinel);
        uint32_t result[result_words] = {};
        fpga_pq_filter(beats.data(), luts.data(), thresholds, desc.data(), 3,
                       capacity, records.data(), result);
        assert(result[status] == 0);
        assert(result[matched] == expected.size());
        const uint32_t n = capacity < expected.size() ? capacity : expected.size();
        assert(result[written] == n);
        for (uint32_t i = 0; i < records.size(); ++i) {
            assert(records[i] == (i < n ? expected[i] : sentinel));
        }
    }

    uint32_t invalid[result_words] = {};
    uint32_t records[64] = {};
    const float equal[levels] = {48.0f, 56.0f, 56.0f, 72.0f};
    fpga_pq_filter(beats.data(), luts.data(), equal, desc.data(), 3, 64, records, invalid);
    assert(invalid[status] == invalid_thresholds && invalid[written] == 0);
    const uint32_t bad_desc[16] = {0, max_rows_per_list + 1, 0, 0};
    fpga_pq_filter(beats.data(), luts.data(), thresholds, bad_desc, 1, 64, records, invalid);
    assert(invalid[status] == invalid_descriptor && invalid[written] == 0);

    luts.fill(0.0f);
    const float boundary[levels] = {0.0f, 1.0f, 2.0f, 3.0f};
    const uint32_t single[16] = {0, 1, 2047, 0};
    fpga_pq_filter(beats.data(), luts.data(), boundary, single, 1, 64, records, invalid);
    assert(invalid[status] == 0 && invalid[written] == 1 && invalid[matched] == 1);
    assert(records[0] == pack(0, 2047, 0));

    std::cout << "FPGA C++ kernel agrees with CPU reference, including truncation and input validation.\n";
}
