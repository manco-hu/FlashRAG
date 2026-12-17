#include "pq_filter.hpp"
#include <hls_stream.h>

namespace {
using namespace flashrag;
using Beat = ap_uint<512>;

struct Candidate {
    uint32_t record;
    bool pass;
};

template <unsigned Width>
struct Reduce {
    static float sum(const float (&values)[Width]) {
#pragma HLS INLINE
        float partial[Width / 2];
#pragma HLS ARRAY_PARTITION variable=partial complete
        for (unsigned i = 0; i < Width / 2; ++i) {
#pragma HLS UNROLL
            partial[i] = values[2 * i] + values[2 * i + 1];
        }
        return Reduce<Width / 2>::sum(partial);
    }
};

template <>
struct Reduce<1> {
    static float sum(const float (&values)[1]) {
#pragma HLS INLINE
        return values[0];
    }
};

void load_codes(const Beat* codes, uint32_t offset, uint32_t count,
                hls::stream<Beat>& stream) {
    for (uint32_t row = 0; row < count; ++row) {
#pragma HLS PIPELINE II=1
        stream.write(codes[offset + row]);
    }
}

void score_codes(const float* src, uint32_t lut, const float thresholds[levels],
                 uint32_t list, uint32_t count, hls::stream<Beat>& codes,
                 hls::stream<Candidate>& candidates) {
    float table[code_bytes][codewords];
#pragma HLS ARRAY_PARTITION variable=table complete dim=1
#pragma HLS BIND_STORAGE variable=table type=ram_1p impl=bram

    for (uint32_t m = 0; m < code_bytes; ++m) {
        for (uint32_t word = 0; word < codewords; ++word) {
#pragma HLS PIPELINE II=1
            table[m][word] = src[lut * lut_entries + m * codewords + word];
        }
    }

    for (uint32_t row = 0; row < count; ++row) {
#pragma HLS PIPELINE II=1
        const Beat beat = codes.read();
        float entries[code_bytes];
#pragma HLS ARRAY_PARTITION variable=entries complete
        for (uint32_t m = 0; m < code_bytes; ++m) {
#pragma HLS UNROLL
            const uint8_t code = beat.range(8 * m + 7, 8 * m);
            entries[m] = table[m][code];
        }
        const float score = Reduce<code_bytes>::sum(entries);
        const bool first = score <= thresholds[0];
        const bool second = score <= thresholds[1];
        const bool third = score <= thresholds[2];
        const bool pass = score <= thresholds[3];
        const uint32_t level = first ? 0 : second ? 1 : third ? 2 : 3;
        candidates.write({pack(level, list, row), pass});
    }
}

void store_records(hls::stream<Candidate>& candidates, uint32_t count,
                   uint32_t capacity, uint32_t* output, uint32_t start,
                   uint32_t& new_written, uint32_t& new_matched) {
    uint32_t kept = start;
    uint32_t match_count = 0;
    for (uint32_t row = 0; row < count; ++row) {
#pragma HLS PIPELINE II=1
        const Candidate candidate = candidates.read();
        if (candidate.pass) {
            ++match_count;
            if (kept < capacity) {
                output[kept++] = candidate.record;
            }
        }
    }
    new_written = kept;
    new_matched = match_count;
}

void scan_list(const Beat* codes, const float* luts, const float thresholds[levels],
               uint32_t offset, uint32_t count, uint32_t list, uint32_t lut,
               uint32_t capacity, uint32_t* records, uint32_t start,
               uint32_t& next, uint32_t& list_match_count) {
#pragma HLS DATAFLOW
    hls::stream<Beat> incoming;
    hls::stream<Candidate> outgoing;
#pragma HLS STREAM variable=incoming depth=64
#pragma HLS STREAM variable=outgoing depth=64
    load_codes(codes, offset, count, incoming);
    score_codes(luts, lut, thresholds, list, count, incoming, outgoing);
    store_records(outgoing, count, capacity, records, start, next, list_match_count);
}
}  // namespace

extern "C" void fpga_pq_filter(
    const ap_uint<512>* pq_codes_in, const float* adc_luts_in,
    const float* thresholds_in, const uint32_t* shard_descs,
    uint32_t num_shards, uint32_t max_out_recs, uint32_t* records_out,
    uint32_t* result_out) {
#pragma HLS INTERFACE m_axi port=pq_codes_in offset=slave bundle=gmem_pq depth=64 max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=adc_luts_in offset=slave bundle=gmem_lut depth=32768 max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=thresholds_in offset=slave bundle=gmem_ctl depth=4
#pragma HLS INTERFACE m_axi port=shard_descs offset=slave bundle=gmem_ctl depth=16
#pragma HLS INTERFACE m_axi port=records_out offset=slave bundle=gmem_out depth=64
#pragma HLS INTERFACE m_axi port=result_out offset=slave bundle=gmem_out depth=3
#pragma HLS INTERFACE s_axilite port=pq_codes_in bundle=control
#pragma HLS INTERFACE s_axilite port=adc_luts_in bundle=control
#pragma HLS INTERFACE s_axilite port=thresholds_in bundle=control
#pragma HLS INTERFACE s_axilite port=shard_descs bundle=control
#pragma HLS INTERFACE s_axilite port=num_shards bundle=control
#pragma HLS INTERFACE s_axilite port=max_out_recs bundle=control
#pragma HLS INTERFACE s_axilite port=records_out bundle=control
#pragma HLS INTERFACE s_axilite port=result_out bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
    using namespace flashrag;
    float thresholds[levels];
#pragma HLS ARRAY_PARTITION variable=thresholds complete
    for (uint32_t level = 0; level < levels; ++level) {
        thresholds[level] = thresholds_in[level];
    }

    uint32_t flags = 0;
    if (num_shards > max_lists) {
        flags |= invalid_batch;
    }
    if (!(thresholds[0] < thresholds[1] && thresholds[1] < thresholds[2]
          && thresholds[2] < thresholds[3])) {
        flags |= invalid_thresholds;
    }

    uint32_t total_written = 0;
    uint32_t total_matched = 0;
    if (!flags) {
        for (uint32_t shard = 0; shard < num_shards; ++shard) {
            const uint32_t base = shard * descriptor_words;
            const uint32_t offset = shard_descs[base + offset_beats];
            const uint32_t count = shard_descs[base + rows];
            const uint32_t list = shard_descs[base + list_id];
            const uint32_t lut = shard_descs[base + lut_id];
            if (list >= max_lists || lut >= num_shards || count > max_rows_per_list
                || (count != 0 && offset > UINT32_MAX - (count - 1))) {
                flags |= invalid_descriptor;
                break;
            }
            if (count != 0) {
                uint32_t next;
                uint32_t list_match_count;
                scan_list(pq_codes_in, adc_luts_in, thresholds, offset, count, list, lut,
                          max_out_recs, records_out, total_written, next, list_match_count);
                total_written = next;
                total_matched += list_match_count;
            }
        }
    }

    result_out[written] = total_written;
    result_out[matched] = total_matched;
    result_out[status] = flags;
}
