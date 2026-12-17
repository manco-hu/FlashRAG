"""Summarize the critical path from single-retrieval SmartSSD generation logs."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean


SEARCH_STAGES = {
    "ivf_route_ms": "route_ms",
    "residual_lut_ms": "lut_ms",
    "threshold_sample_ms": "sample_ms",
    "threshold_reduce_ms": "threshold_ms",
    "p2p_read_ms": "p2p_ms",
    "fpga_upload_ms": "upload_ms",
    "fpga_kernel_wait_ms": "kernel_ms",
    "fpga_readback_ms": "readback_ms",
    "candidate_id_map_ms": "id_mapping_ms",
    "rerank_read_ms": "candidate_read_ms",
    "rerank_adc_ms": "candidate_adc_merge_ms",
    "rerank_sort_ms": "candidate_sort_ms",
}


def milliseconds(start, end):
    return (end - start) / 1e6


def decompose(row):
    lookup, = row["lookups"]
    prefill, = row["refreshes"]
    start_ns = row["started_ns"]
    first_token_start, first_token_end = row["decode_spans_ns"][0]
    assert row["output_tokens"] >= 1 and prefill["at_token"] == 0
    assert math.isclose(row["ttft_ms"], milliseconds(start_ns, first_token_end), abs_tol=0.001)

    detail = lookup["retrieval_detail"]
    search = {name: detail[key] for name, key in SEARCH_STAGES.items()}
    assert detail["lists"] == lookup["nprobes"] == 128
    vector_search = lookup["pure_retrieval"]["wall_ms"]
    search["search_other_ms"] = vector_search - sum(search.values())
    lookup_stages = {
        "query_encode_ms": lookup["query_encode"]["wall_ms"],
        "vector_preparation_ms": lookup["vector_preparation"]["wall_ms"],
        **search,
        "passage_fetch_ms": lookup["passage_fetch"]["wall_ms"],
    }
    lookup_stages["lookup_other_ms"] = lookup["wall_ms"] - sum(lookup_stages.values())
    prefill_boundary_ms = milliseconds(prefill["started_ns"], prefill["ended_ns"])
    assert -0.01 <= prefill["gpu_ms"] <= prefill_boundary_ms + 0.01
    stages = {
        "decoder_start_submit_ms": milliseconds(start_ns, lookup["started_ns"]),
        **lookup_stages,
        "lookup_to_prefill_ms": milliseconds(lookup["ended_ns"], prefill["started_ns"]),
        "prefill_host_sync_ms": prefill_boundary_ms - prefill["gpu_ms"],
        "prefill_gpu_ms": prefill["gpu_ms"],
        "prefill_to_first_step_ms": milliseconds(prefill["ended_ns"], first_token_start),
        "first_token_step_ms": milliseconds(first_token_start, first_token_end),
    }
    assert min(stages.values()) >= -0.01
    assert math.isclose(sum(stages.values()), row["ttft_ms"], abs_tol=0.001)
    return {
        "request_id": row["request_id"],
        "conversation_no": row["conversation_no"],
        "turn_no": row["turn_no"],
        "ttft_ms": row["ttft_ms"],
        "retrieval_ms": lookup["wall_ms"],
        "vector_search_ms": vector_search,
        "prefill_ms": prefill_boundary_ms,
        "prompt_tokens": prefill["prompt_tokens"],
        "encode_major_faults": lookup["query_encode"]["major_faults"],
        "encode_cpu_system_ms": lookup["query_encode"]["cpu_system_ms"],
        "search_major_faults": lookup["pure_retrieval"]["major_faults"],
        "search_ssd_read_bytes": lookup["pure_retrieval"]["block_device_io"]["read_bytes"],
        "fpga_p2p_bytes": detail["p2p_bytes"],
        **stages,
    }


def percentile(values, p):
    sorted_values = sorted(values)
    index = p * (len(sorted_values) - 1)
    lower, upper = math.floor(index), math.ceil(index)
    fraction = index - lower
    return (1 - fraction) * sorted_values[lower] + fraction * sorted_values[upper]


def stats(values):
    return {name: round(val, 4) for name, val in {
        "mean": mean(values), "p50": percentile(values, 0.5), "p95": percentile(values, 0.95),
    }.items()}


def analyze(rows):
    columns = [key for key in rows[0] if not key.endswith("_no") and key != "request_id"]
    ttft_order = sorted(rows, key=lambda row: row["ttft_ms"])
    tail = ttft_order[-math.ceil(len(rows) * 0.05):]
    central = ttft_order[int(len(rows) * 0.45):math.ceil(len(rows) * 0.55)]
    search_order = sorted(rows, key=lambda row: row["vector_search_ms"])
    search_tail = search_order[-math.ceil(len(rows) * 0.05):]
    return {
        "requests": len(rows),
        "all": {key: stats([row[key] for row in rows]) for key in columns},
        "central_count": len(central),
        "central_mean": {key: round(mean(row[key] for row in central), 4) for key in columns},
        "ttft_tail_count": len(tail),
        "ttft_tail_mean": {key: round(mean(row[key] for row in tail), 4) for key in columns},
        "search_tail_count": len(search_tail),
        "search_tail_mean": {key: round(mean(row[key] for row in search_tail), 4) for key in columns},
        "ttft_tail_ids": [row["request_id"] for row in tail],
        "slowest": list(reversed(ttft_order[-5:])),
        "encode_over_5s": sum(row["query_encode_ms"] > 5000 for row in rows),
        "encode_over_30s": sum(row["query_encode_ms"] > 30000 for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("answers", type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    with args.answers.open(encoding="utf-8") as stream:
        answers = [json.loads(line) for line in stream]
    rows = [decompose(row) for row in answers if row["status"] == "ok" and row["ttft_ms"] is not None]
    if not rows:
        parser.error("no successful requests with a visible first token")
    if args.csv:
        with args.csv.open("x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(analyze(rows), indent=2))


if __name__ == "__main__":
    main()
