"""Retrieval adapters for the serial SmartSSD RAG baseline."""

from collections import defaultdict
from time import perf_counter_ns

from pq_samples import CODE_BYTES
from qrecc_fpga import adc, mapped_rows


def score_candidates(candidates, plan_by_list, reference, codes):
    by_list = defaultdict(list)
    for candidate in candidates:
        by_list[candidate["list_id"]].append(candidate["row"])

    ranked = []
    read_ns = score_ns = 0
    for list_id, rows in by_list.items():
        shard, lut = plan_by_list[list_id]
        start = perf_counter_ns()
        selected = mapped_rows(codes, shard)[rows]
        read_ns += perf_counter_ns() - start
        start = perf_counter_ns()
        distances = adc(reference, selected, lut)
        base = shard["id_offset"] // 8
        ranked.extend((float(score), base + row) for row, score in zip(rows, distances))
        score_ns += perf_counter_ns() - start
    return ranked, read_ns, score_ns


def rank_candidates(candidates, plans, reference, codes, ids, top_k):
    if top_k < 1:
        raise ValueError("top_k must be positive")
    buckets = [[] for _ in range(4)]
    for candidate in candidates:
        buckets[candidate["level"]].append(candidate)
    counts = [len(bucket) for bucket in buckets]
    last_level = max((level for level, count in enumerate(counts) if count), default=-1)
    plan_by_list = {shard["list_id"]: (shard, lut) for shard, lut in plans}

    scores = {}
    read_ns = score_ns = sort_ns = map_ns = 0
    scored_rows = mapped_rows_count = 0
    cutoff = None
    pending = []
    for level, bucket in enumerate(buckets):
        if not bucket:
            continue
        pending.extend(bucket)
        if len(pending) + len(scores) < top_k and level < last_level:
            continue
        ranked, read_elapsed, score_elapsed = score_candidates(pending, plan_by_list, reference, codes)
        cutoff = level
        scored_rows += len(ranked)
        read_ns += read_elapsed
        score_ns += score_elapsed
        pending.clear()

        start = perf_counter_ns()
        ranked.sort()
        sort_ns += perf_counter_ns() - start
        start = perf_counter_ns()
        boundary = None
        for distance, position in ranked:
            # Equal distances can straddle the Top-K position. Resolve all of
            # those IDs so the original (ADC distance, Faiss ID) tie rule holds.
            if boundary is not None and distance > boundary:
                break
            doc_id = int(ids[position])
            mapped_rows_count += 1
            if doc_id not in scores:
                scores[doc_id] = distance
                if len(scores) == top_k:
                    boundary = distance
        map_ns += perf_counter_ns() - start
        # Duplicate IDs may require the next level even when raw counts suffice.
        if len(scores) >= top_k:
            break

    start = perf_counter_ns()
    neighbors = sorted(scores.items(), key=lambda pair: (pair[1], pair[0]))[:top_k]
    sort_ns += perf_counter_ns() - start
    return neighbors, {
        "candidate_read_ms": read_ns / 1e6,
        "candidate_adc_merge_ms": score_ns / 1e6,
        "candidate_sort_ms": sort_ns / 1e6,
        "id_mapping_ms": map_ns / 1e6,
        "candidate_level_counts": counts,
        "candidate_level_cutoff": cutoff,
        "candidate_adc_rows": scored_rows,
        "candidate_map_rows": mapped_rows_count,
        "candidate_code_bytes": scored_rows * CODE_BYTES,
    }


def smartssd_search(session, worker, vector, top_k):
    candidates, plans, timing = session.scan(worker, vector, resolve_ids=False)
    neighbors, ranking = rank_candidates(candidates, plans, session.reference, session.codes, session.ids, top_k)
    return neighbors, {**timing, **ranking}
