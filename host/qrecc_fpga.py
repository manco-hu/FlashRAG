#!/usr/bin/env python3
"""Run QReCC Design 2 queries on SmartSSD and optionally check CPU ADC parity."""

import argparse
import json
import struct
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import faiss
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
from calibrate_thresholds import (
    load_reference, open_index, residual_lut, sample_estimate, sample_indices,
)
from pq_samples import load_samples, mapped_rows

MIB = 1024 * 1024
ROW_MASK = (1 << 19) - 1
LIST_MASK = (1 << 11) - 1
TIMINGS = ("p2p_ms", "upload_ms", "kernel_ms", "readback_ms", "recovery_ms")
WORKER_READY = b"FRPQDDR2"
REPLY = struct.Struct("<5d13I")
DEFAULT_DDR_CACHE_MIB = 512
MAX_DDR_CACHE_MIB = 1024
BATCH_COUNTERS = ("p2p_bytes", "ddr_hit_lists", "ddr_evictions", "ddr_bypass_bytes")
RECOVERY_COUNTERS = (
    "recovery_p2p_bytes", "invalid_record_count", "invalid_header_count",
    "descriptor_mismatch_count", "readback_retry_count", "kernel_retry_count", "cpu_fallback_count",
)


def adc(reference, rows, lut):
    scores = np.empty(len(rows), dtype=np.float32)
    reference.flashrag_score(rows, len(rows), lut, scores)
    return scores


def prepare(index, reference, query, centroids, books, layout, codes, probes,
            sample_rows, strategy, multipliers, timings=None, *, packed_samples=None):
    start = perf_counter()
    coarse_dists, ids = index.quantizer.search(query[None, :], probes)
    route_ms = (perf_counter() - start) * 1000
    lut_ms = sample_ms = 0.0
    plans, samples = [], []
    for list_id in map(int, ids[0]):
        shard = layout[list_id]
        if shard["rows"] != index.invlists.list_size(list_id):
            raise ValueError(f"export and Faiss disagree about the size of list {list_id}")
        if not shard["rows"]:
            continue
        start = perf_counter()
        lut = residual_lut(query, centroids[list_id], books)
        lut_ms += (perf_counter() - start) * 1000
        plans.append((shard, lut))
        if strategy == "sample":
            start = perf_counter()
            if packed_samples is None:
                rows = mapped_rows(codes, shard)
                sample = rows[sample_indices(len(rows), sample_rows)]
            else:
                sample = packed_samples[list_id]
            samples.append(adc(reference, sample, lut))
            sample_ms += (perf_counter() - start) * 1000
    if not plans:
        raise ValueError("query routed to no nonempty lists")
    start = perf_counter()
    estimate = sample_estimate(samples) if strategy == "sample" else max(float(coarse_dists.min()), 1e-9)
    thresholds = np.asarray(multipliers * estimate, dtype="<f4")
    if not np.isfinite(thresholds).all() or not np.all(np.diff(thresholds) > 0):
        raise ValueError(f"thresholds must be finite and strictly increasing: {thresholds}")
    if timings is not None:
        timings.update(route_ms=route_ms, lut_ms=lut_ms, sample_ms=sample_ms,
                       threshold_ms=(perf_counter() - start) * 1000)
    return plans, thresholds


def batches(plans, capacity):
    batch, used = [], 0
    for shard, lut in plans:
        size = shard["aligned_bytes"]
        if size > capacity:
            raise ValueError(f"list {shard['list_id']} needs {size} bytes; increase --batch-mib")
        if used + size > capacity:
            yield batch
            batch, used = [], 0
        batch.append((shard, lut))
        used += size
    if batch:
        yield batch


def read_exact(pipe, size):
    data = pipe.read(size)
    if len(data) != size:
        raise RuntimeError("FPGA worker exited or sent an incomplete response; see its stderr")
    return data


def run_batch(worker, batch, thresholds):
    worker.stdin.write(struct.pack("<I", len(batch)))
    worker.stdin.write(thresholds.tobytes())
    for shard, _ in batch:
        worker.stdin.write(struct.pack(
            "<QIII", shard["code_offset"], shard["aligned_bytes"], shard["rows"], shard["list_id"]
        ))
    for _, lut in batch:
        worker.stdin.write(lut.astype("<f4", copy=False).tobytes())
    worker.stdin.flush()
    response = REPLY.unpack(read_exact(worker.stdout, REPLY.size))
    times = response[:len(TIMINGS)]
    count, p2p, hits, evictions, bypass, resident, *recovery = response[len(TIMINGS):]
    if count > sum(shard["rows"] for shard, _ in batch):
        raise RuntimeError("worker returned an invalid record count")
    scanned = sum(shard["aligned_bytes"] for shard, _ in batch)
    if (not bypass <= p2p <= scanned or hits > len(batch)
            or (hits == 0) != (p2p == scanned) or (hits == len(batch)) != (p2p == 0)):
        raise RuntimeError("worker returned inconsistent DDR cache counters")
    recovery_p2p, _, _, _, rereads, reruns, fallback = recovery
    if (rereads not in (0, 1) or reruns not in (0, 1) or fallback not in (0, 1)
            or recovery_p2p != scanned * reruns or (fallback and (not reruns or count))):
        raise RuntimeError("worker returned inconsistent recovery counters")
    records = np.frombuffer(read_exact(worker.stdout, count * 4), dtype="<u4")
    stats = dict(zip(TIMINGS + BATCH_COUNTERS, (*times, p2p, hits, evictions, bypass)))
    stats.update(zip(RECOVERY_COUNTERS, recovery))
    stats["p2p_bytes"] += recovery_p2p
    stats["ddr_resident_bytes"] = resident
    return records, stats


def cpu_shard_records(reference, codes, shard, lut, thresholds):
    values = adc(reference, mapped_rows(codes, shard), lut)
    # The FPGA retains finite scores that pass the largest threshold.
    rows = np.flatnonzero(values <= thresholds[-1]).astype(np.uint32)
    levels = np.searchsorted(thresholds, values[rows], side="left").astype(np.uint32)
    return (levels << 30) | (shard["list_id"] << 19) | rows, values


def verify_records(reference, codes, plans, thresholds, records):
    scores, matched = [], []
    offset = 0
    for shard, lut in plans:
        expected, values = cpu_shard_records(reference, codes, shard, lut, thresholds)
        scores.append(values)
        if not np.array_equal(expected, records[offset:offset + len(expected)]):
            raise RuntimeError(f"CPU/FPGA candidate mismatch at list {shard['list_id']}, record {offset}")
        offset += len(expected)
        matched.append(values <= thresholds[-1])
    if offset != len(records):
        raise RuntimeError(f"unexpected extra FPGA candidate records after the final list: {len(records) - offset}")
    scores = np.concatenate(scores)
    matched = np.concatenate(matched)
    report = {"cpu_match": True}
    if len(scores) >= 100:
        top = np.argpartition(scores, (24, 49, 99, 199) if len(scores) >= 200 else 99)[:100]
        ordered = top[np.argsort(scores[top], kind="stable")]
        report.update(top10_adc_coverage=float(matched[ordered[:10]].mean()),
                      top100_adc_coverage=float(matched[ordered].mean()))
    return report


def candidates(records, plans, ids=None):
    layout = {shard["list_id"]: shard for shard, _ in plans}
    result = []
    for word in map(int, records):
        list_id, row, level = (word >> 19) & LIST_MASK, word & ROW_MASK, word >> 30
        shard = layout.get(list_id)
        if shard is None or row >= shard["rows"]:
            raise RuntimeError(f"invalid FPGA record {word:#010x}")
        candidate = {"list_id": list_id, "row": row, "level": level}
        if ids is not None:
            candidate["doc_id"] = int(ids[shard["id_offset"] // 8 + row])
        result.append(candidate)
    return result


def load_export(data, *, metadata_bytes=None):
    if metadata_bytes is None:
        metadata_bytes = (data / "shard_meta.json").read_bytes()
    metadata = json.loads(metadata_bytes)
    if (metadata["version"], metadata["alignment"], metadata["code_bytes"]) != (1, 4096, 64):
        raise ValueError("expected the Design 2 aligned residual IVF-PQ export")
    codes = np.memmap(data / "pq_codes.bin", dtype=np.uint8, mode="r")
    ids = np.memmap(data / "id_map.bin", dtype="<i8", mode="r")
    layout = {}
    for shard in metadata["lists"]:
        list_id, rows = shard["list_id"], shard["rows"]
        code_offset, id_offset = shard["code_offset"], shard["id_offset"]
        aligned = (rows * 64 + 4095) // 4096 * 4096
        if (list_id in layout or not 0 <= list_id <= LIST_MASK or not 0 <= rows <= 1 << 19
                or code_offset < 0 or code_offset % 4096 or code_offset + aligned > codes.size
                or aligned != shard["aligned_bytes"] or id_offset < 0 or id_offset % 8
                or id_offset // 8 + rows > ids.size):
            raise ValueError(f"invalid export metadata for list {list_id}")
        layout[list_id] = shard
    return metadata, layout, codes, ids


def load_calibration(path):
    # Faiss writes this C-level diagnostic to stdout when opening the on-disk lists.
    prefix = "IO_FLAG_ONDISK_SAME_DIR: updating ondisk filename from "
    lines = path.read_text().splitlines()
    return json.loads("\n".join(line for line in lines if not line.startswith(prefix)))


class FPGAQuery:
    def __init__(self, data, calibration, strategy, batch_mib, device, xclbin, *,
                 skip_precompute=False, ddr_cache_mib=0):
        if not 0 <= ddr_cache_mib <= MAX_DDR_CACHE_MIB:
            raise ValueError(f"ddr_cache_mib must be between 0 and {MAX_DDR_CACHE_MIB}")
        self.ddr_cache_mib = ddr_cache_mib
        self.probes = calibration["nprobe"]
        self.sample_rows = calibration["sample_rows_per_list"]
        self.strategy = strategy
        self.multipliers = np.asarray(calibration["thresholds"][strategy]["calibrated_threshold_multipliers"])
        if (self.multipliers.shape != (4,) or not np.isfinite(self.multipliers).all()
                or not np.all(np.diff(self.multipliers) > 0) or self.sample_rows < 1):
            raise ValueError("invalid calibration thresholds or sample size")
        self.reference = load_reference(ROOT / "ref/libpq_reference.so")
        metadata_bytes = (data / "shard_meta.json").read_bytes()
        metadata, self.layout, self.codes, self.ids = load_export(data, metadata_bytes=metadata_bytes)
        self.packed_samples = (
            load_samples(data, self.layout, metadata_bytes, self.sample_rows)
            if strategy == "sample" else None
        )
        self.index_path = Path(metadata["source_index"]).resolve()
        self.index = open_index(self.index_path, skip_precompute=skip_precompute)
        if (self.index.nlist != len(self.layout) or self.index.d != metadata["dimensions"]
                or not 1 <= self.probes <= self.index.nlist):
            raise ValueError("calibration, Faiss index and SmartSSD export do not agree")
        self.centroids = np.memmap(data / "centroids.f32", dtype="<f4", mode="r",
                                   shape=(self.index.nlist, self.index.d))
        pq = self.index.pq
        self.books = np.memmap(data / "codebooks.f32", dtype="<f4", mode="r",
                               shape=(pq.M, pq.ksub, pq.dsub))
        self.capacity = batch_mib * MIB
        self.command = [str(ROOT / "host/fpga_query_worker"), device, str(xclbin),
                        str(data / "pq_codes.bin"), str(batch_mib), str(self.probes), str(ddr_cache_mib)]

    @contextmanager
    def worker(self):
        with subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
            try:
                if read_exact(worker.stdout, len(WORKER_READY)) != WORKER_READY:
                    raise RuntimeError("FPGA worker protocol mismatch; rebuild the Host worker")
                yield worker
                worker.stdin.close()
                if worker.wait(timeout=30):
                    raise RuntimeError(f"FPGA worker failed during teardown (status {worker.returncode})")
            except BaseException:
                if worker.poll() is None:
                    worker.terminate()
                    try:
                        worker.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        worker.kill()
                raise

    def scan(self, worker, query, *, limit_lists=None, verify=False, resolve_ids=True):
        start = perf_counter()
        stages = {}
        plans, thresholds = prepare(
            self.index, self.reference, query, self.centroids, self.books, self.layout, self.codes,
            self.probes, self.sample_rows, self.strategy, self.multipliers, timings=stages,
            packed_samples=self.packed_samples,
        )
        plans = plans[:limit_lists]
        planning_ms = (perf_counter() - start) * 1000
        times = dict.fromkeys(TIMINGS, 0.0)
        counters = dict.fromkeys(BATCH_COUNTERS + RECOVERY_COUNTERS, 0)
        resident = 0
        parts, docs = [], []
        decode_ms = fallback_ms = 0.0
        recovered_batches = []
        readback_bytes = 0
        for batch_number, batch in enumerate(batches(plans, self.capacity), 1):
            records, stats = run_batch(worker, batch, thresholds)
            # Count accepted FPGA records and one result header per logical batch.
            readback_bytes += records.nbytes + 3 * 4
            if stats["cpu_fallback_count"]:
                fallback_start = perf_counter()
                records = np.concatenate([
                    cpu_shard_records(self.reference, self.codes, shard, lut, thresholds)[0]
                    for shard, lut in batch
                ])
                fallback_ms += (perf_counter() - fallback_start) * 1000
            if stats["readback_retry_count"] or stats["kernel_retry_count"]:
                recovered_batches.append({"batch": batch_number,
                                          **{name: stats[name] for name in RECOVERY_COUNTERS}})
            decode_start = perf_counter()
            docs.extend(candidates(records, batch, self.ids if resolve_ids else None))
            decode_ms += (perf_counter() - decode_start) * 1000
            parts.append(records)
            for name in TIMINGS:
                times[name] += stats[name]
            for name in BATCH_COUNTERS + RECOVERY_COUNTERS:
                counters[name] += stats[name]
            resident = stats["ddr_resident_bytes"]
            if resident > self.ddr_cache_mib * MIB:
                raise RuntimeError("worker reported DDR usage above the configured cache capacity")
        wall_ms = (perf_counter() - start) * 1000
        rows = sum(shard["rows"] for shard, _ in plans)
        scanned = sum(shard["aligned_bytes"] for shard, _ in plans)
        hits = scanned - (counters["p2p_bytes"] - counters["recovery_p2p_bytes"])
        times["recovery_ms"] += fallback_ms
        record = {
            "strategy": self.strategy, "thresholds": thresholds.tolist(),
            "sample_source": ("packed" if self.packed_samples is not None else "pq_codes")
            if self.strategy == "sample" else None,
            "lists": len(plans), "batches": len(parts), "scanned_rows": rows,
            "scanned_pq_bytes": scanned,
            "ddr_cache_mib": self.ddr_cache_mib, "ddr_hit_bytes": hits,
            "ddr_hit_fraction": hits / scanned if scanned else 0.0, "ddr_resident_bytes": resident,
            **counters,
            "readback_bytes": readback_bytes, "recovered_batches": recovered_batches,
            "cpu_fallback_ms": fallback_ms,
            "planning_ms": planning_ms, "query_ms": wall_ms,
            "id_mapping_ms": decode_ms if resolve_ids else 0.0,
            "candidate_decode_ms": 0.0 if resolve_ids else decode_ms,
            **stages, **times, "retained": len(docs), "retained_fraction": len(docs) / rows if rows else 0.0,
        }
        if verify:
            record.update(verify_records(self.reference, self.codes, plans, thresholds, np.concatenate(parts)))
            if counters["cpu_fallback_count"]:
                record.update(cpu_match=None, final_records_cpu_match=True)
        return docs, plans, record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--queries", type=Path, help="query vectors (.npy), overrides the path in calibration")
    parser.add_argument("--output", required=True, type=Path, help="new JSON Lines result file")
    parser.add_argument("--data", type=Path, default=Path("/mnt/smartssd/flashrag-design2-pq64"))
    parser.add_argument("--xclbin", type=Path, default=ROOT / "hls/build/fpga_pq_filter.xclbin")
    parser.add_argument("--device", default="0007:04:00.1")
    parser.add_argument("--strategy", choices=("sample", "centroid"), default="sample")
    parser.add_argument("--query-start", type=int, help="default: first held-out query in calibration")
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--limit-lists", type=int, help="scan only the first N nonempty routed lists")
    parser.add_argument("--batch-mib", type=int, default=32)
    parser.add_argument("--ddr-cache-mib", type=int, default=0, help="on-card shard cache in MiB, 0 disables it")
    parser.add_argument("--verify", action="store_true", help="compare each FPGA record to CPU ADC")
    args = parser.parse_args()
    if not 1 <= args.batch_mib <= 64 or args.count <= 0 or (
        args.limit_lists is not None and args.limit_lists <= 0
    ):
        parser.error("expected positive list/query counts and --batch-mib between 1 and 64")
    if not 0 <= args.ddr_cache_mib <= MAX_DDR_CACHE_MIB:
        parser.error(f"--ddr-cache-mib must be between 0 and {MAX_DDR_CACHE_MIB}")

    calibration = load_calibration(args.calibration)
    faiss.omp_set_num_threads(2)
    session = FPGAQuery(args.data, calibration, args.strategy, args.batch_mib, args.device, args.xclbin,
                        ddr_cache_mib=args.ddr_cache_mib)
    query_file = args.queries or calibration.get("queries")
    if not query_file:
        parser.error("--queries is required when the calibration does not specify a query file")
    queries = np.load(query_file, mmap_mode="r", allow_pickle=False)
    first = calibration["calibration_queries"] if args.query_start is None else args.query_start
    if (queries.ndim != 2 or queries.shape[1] != session.index.d
            or not 0 <= first < first + args.count <= len(queries)):
        raise ValueError("query shape or requested range does not match the calibration input")
    with args.output.open("x", encoding="utf-8") as output, session.worker() as worker:
        for query_id in range(first, first + args.count):
            query = np.ascontiguousarray(queries[query_id], dtype=np.float32)
            if not np.isfinite(query).all():
                raise ValueError(f"query {query_id} contains nonfinite values")
            docs, _, trace = session.scan(worker, query, limit_lists=args.limit_lists, verify=args.verify)
            record = {"query_id": query_id, **trace}
            output.write(json.dumps({**record, "candidates": docs}) + "\n")
            output.flush()
            print(json.dumps(record), file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
