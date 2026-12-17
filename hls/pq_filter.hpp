#pragma once

#include <ap_int.h>
#include "../common/pq_abi.hpp"

extern "C" void fpga_pq_filter(
    const ap_uint<512>* pq_codes_in,
    const float* adc_luts_in,
    const float* thresholds_in,
    const uint32_t* shard_descs,
    uint32_t num_shards,
    uint32_t max_out_recs,
    uint32_t* records_out,
    uint32_t* result_out);
