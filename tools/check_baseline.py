"""Audit completed SmartSSD QReCC runs and optionally compare with PipeRAG."""

import argparse
import json
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def check_request(row, number):
    def check(value, message):
        require(value, f"Request {number}: {message}")

    check(row["request_id"] == number and row["status"] == "ok", "bad request ID or status")
    check(row["retrieval_calls"] == row["retrieval_used"] == len(row["lookups"]) == 1,
          "expected one retrieval")
    check(len(row["refreshes"]) == 1, "expected one prefill")
    prompt = row["refreshes"][0]
    lookup = row["lookups"][0]
    detail = lookup["retrieval_detail"]
    check(lookup["nprobes"] == detail["lists"] == 128, "incorrect nprobe")
    p2p_bytes = detail["p2p_bytes"]
    scanned = detail.get("scanned_pq_bytes", p2p_bytes)
    retries = detail.get("kernel_retry_count", 0)
    extra = detail.get("recovery_p2p_bytes", 0)
    initial = p2p_bytes - extra
    check(scanned > 0 and detail["kernel_ms"] > 0, "no FPGA activity")
    check(0 <= initial <= scanned and detail.get("ddr_hit_bytes", 0) == scanned - initial,
          "P2P and DDR byte counts do not match scanned bytes")
    check(0 <= extra <= scanned and (extra > 0) == (retries > 0)
          and 0 <= detail.get("cpu_fallback_count", 0) <= retries,
          "inconsistent FPGA recovery counters")
    scored = detail.get("candidate_adc_rows", detail["retained"])
    check(10 <= scored <= detail["retained"] and detail["candidate_code_bytes"] == scored * 64,
          "ADC candidate count")
    if "candidate_level_counts" in detail:
        levels = detail["candidate_level_counts"]
        cutoff = detail["candidate_level_cutoff"]
        check(len(levels) == 4 and sum(levels) == detail["retained"], "candidate level counts")
        check(cutoff in range(4) and sum(levels[:cutoff + 1]) == scored, "candidate level cutoff")
        check(10 <= detail["candidate_map_rows"] <= scored, "candidate ID map count")
    ids = [p["passage_id"] for p in row["passages"]]
    check(len(ids) == len(set(ids)) == 10, "expected ten distinct passages")
    check(ids == [p["id"] for p in prompt["passage_shifts"]], "evidence order")
    check(all(p["source_tokens"] == p["used_tokens"] > 0 and p["shift_tokens"] == 0
              for p in prompt["passage_shifts"]), "truncated or empty passage")
    check(prompt["shared_kv_tokens"] == row["retained_kv_tokens"] == row["retained_kv_bytes"] == 0,
          "unexpected cross-request KV reuse")
    check(prompt["prefill_tokens"] == prompt["prompt_tokens"] > 0, "incomplete prefill")
    check(row["output_tokens"] == len(row["token_ids"]) and row["output_tokens"] <= 192,
          "invalid token count")
    check(row["prefill_gpu_ms"] > 0 and row["final_kv_bytes"] > 0, "missing GPU/KV evidence")
    return ids


def audit(directory, control=None, hashes=None):
    manifest = load(directory / "manifest.json")
    summary = load(directory / "summary.json")
    require(manifest["status"] == summary["status"] == "complete", "run incomplete")
    require(manifest["backend"] == "smartssd" and not manifest["retrieval_only"],
            "expected a SmartSSD generation run")
    count = manifest["planned_requests"]
    require(count == summary["requests"] == summary["succeeded"] > 0, "request count mismatch")
    require(control or not hashes, "--prompt-hashes requires --piperag")
    if control:
        other = load(control / "summary.json")
        settings = other["settings"]
        require(other["effective_seed_nprobes"] == 128 and settings["top_ks"] == [10]
                and settings["single_retrieval"] and settings["passage_tokens"] is None
                and not settings["reuse_kv_cache"] and settings["max_new_tokens"] == 192,
                "incompatible PipeRAG configuration")
    readers = [lines(directory / name) for name in ("requests.jsonl", "answers.jsonl", "events.jsonl")]
    if control:
        readers.append(lines(control / "answers.jsonl"))
    if hashes:
        readers.append(iter(hashes.read_text().splitlines()))
    result = {"requests": 0, "length_limit": [], "empty_answers": [], "generated_tokens": 0}
    if control:
        result.update(different_passages=[], different_output_tokens=[], different_finish_reason=[])
        if hashes:
            result["different_prompt_hashes"] = []
    for number, (request, row, event, *extra) in enumerate(zip(*readers, strict=True), 1):
        require(request["request_id"] == event["request_id"] == number
                and request["text_sha256"] == row["text_sha256"], f"Request {number}: log mismatch")
        ids = check_request(row, number)
        result["requests"] += 1
        result["generated_tokens"] += row["output_tokens"]
        if row["finish_reason"] == "length":
            result["length_limit"].append(number)
        if not row["answer"].strip():
            result["empty_answers"].append(number)
        if control:
            native = extra[0]
            require(all(native[key] == row[key] for key in ("conversation_no", "turn_no", "query")),
                    f"Request {number}: different question")
            require(native["retrieval_calls"] == native["retrieval_used"] == 1
                    and native["initial_reused_kv_tokens"] == 0, "different PipeRAG schedule")
            if ids != [hit["id"] for hit in native["lookups"][0]["hits"]]:
                result["different_passages"].append(number)
            if hashes and row["prompt_ids_sha256"] != extra[1]:
                result["different_prompt_hashes"].append(number)
            if row["token_ids"] != native["token_ids"]:
                result["different_output_tokens"].append(number)
            if row["finish_reason"] != native["finish_reason"]:
                result["different_finish_reason"].append(number)
    require(result["requests"] == count, "missing log entries")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--piperag", type=Path, help="native single-retrieval PipeRAG output")
    parser.add_argument("--prompt-hashes", type=Path, help="one native prompt token hash per line")
    args = parser.parse_args()
    print(json.dumps(audit(args.directory, args.piperag, args.prompt_hashes), indent=2))
