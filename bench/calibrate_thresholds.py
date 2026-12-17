#!/usr/bin/env python3
"""Compare centroid and in-list sample threshold estimates against QReCC PQ-ADC."""

import argparse
import ctypes
import json
import sys
from pathlib import Path

import faiss
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from export_shards import open_index
from pq_samples import CODE_BYTES, DEFAULT_SAMPLE_ROWS, sample_indices


BUDGETS = np.array([25, 50, 100, 200])


def load_reference(path):
    reference = ctypes.CDLL(str(path.resolve(strict=True)))
    reference.flashrag_score.argtypes = [
        np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS"),
        ctypes.c_uint32,
        np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS"),
    ]
    reference.flashrag_score.restype = None
    return reference


def residual_lut(query, centroid, books):
    delta = (query - centroid).reshape(books.shape[0], 1, books.shape[2]) - books
    return np.sum(delta * delta, axis=2, dtype=np.float32)


def sample_estimate(samples):
    return max(float(np.quantile(np.concatenate(samples), 0.01)), 1e-9)


def scan_query(index, reference, centroids, books, query, probes, sample_rows):
    coarse_dists, routed = index.quantizer.search(query[None, :], probes)
    sizes = [index.invlists.list_size(int(i)) for i in routed[0]]
    scores = np.empty(sum(sizes), dtype=np.float32)
    ids = np.empty(len(scores), dtype=np.int64)
    samples = []
    offset = 0
    for list_id, size in zip(routed[0], sizes):
        if not size:
            continue
        list_id = int(list_id)
        lut = residual_lut(query, centroids[list_id], books)
        codes = index.invlists.get_codes(list_id)
        try:
            reference.flashrag_score(
                faiss.rev_swig_ptr(codes, size * CODE_BYTES), size, lut, scores[offset:offset + size],
            )
        finally:
            index.invlists.release_codes(list_id, codes)
        list_ids = index.invlists.get_ids(list_id)
        try:
            ids[offset:offset + size] = faiss.rev_swig_ptr(list_ids, size)
        finally:
            index.invlists.release_ids(list_id, list_ids)
        # Evenly spaced in-list sample, computed by LUT lookup before a real FPGA scan.
        samples.append(scores[offset + sample_indices(size, sample_rows)])
        offset += size
    if len(scores) < BUDGETS[-1]:
        raise ValueError("Too few candidates for threshold calibration")
    nearest = np.argpartition(scores, BUDGETS - 1)
    top100 = nearest[:100]
    sorted_top100 = top100[np.argsort(scores[top100], kind="stable")]
    _, faiss_ids = index.search(query[None, :], 100)
    return (
        scores,
        scores[nearest[BUDGETS - 1]],
        sorted_top100,
        len(np.intersect1d(ids[top100], faiss_ids[0])) / 100.0,
        {
            "centroid": max(float(np.min(coarse_dists)), 1e-9),
            "sample": sample_estimate(samples),
        },
    )


def calibrate(args):
    faiss.omp_set_num_threads(args.threads)
    index = open_index(args.index)
    if not 1 <= args.probes <= index.nlist:
        raise ValueError("--probes must be between 1 and nlist")
    index.nprobe = args.probes
    query_file = np.load(args.queries, mmap_mode="r", allow_pickle=False)
    if query_file.ndim != 2 or query_file.shape[1] != index.d:
        raise ValueError(f"Expected queries with {index.d} columns")
    if not 1 <= args.fit < args.count <= len(query_file):
        raise ValueError("Expected 1 <= --fit < --count <= available queries")
    queries = np.ascontiguousarray(query_file[:args.count], dtype=np.float32)
    if not np.isfinite(queries).all():
        raise ValueError("Query vectors must be finite")
    reference = load_reference(args.reference)
    centroids = faiss.downcast_index(index.quantizer).reconstruct_n(0, index.nlist)
    books = faiss.vector_to_array(index.pq.centroids).reshape(index.pq.M, index.pq.ksub, index.pq.dsub)
    fitting = {"centroid": [], "sample": []}
    results = {"centroid": [], "sample": []}
    parity = []
    for query_id, query in enumerate(queries):
        scores, exact_quantiles, top100, overlap, estimates = scan_query(
            index, reference, centroids, books, query, args.probes, args.sample_rows,
        )
        parity.append(overlap)
        for name, value in estimates.items():
            if query_id < args.fit:
                fitting[name].append(exact_quantiles / value)
                continue
            if query_id == args.fit:
                fitting[name] = np.quantile(fitting[name], 0.90, axis=0)
            thresholds = np.asarray(fitting[name] * value, dtype=np.float32)
            matched = int(np.count_nonzero(scores <= thresholds[-1]))
            results[name].append({
                "matched": matched,
                "candidates": len(scores),
                "top10_coverage": float(np.mean(scores[top100[:10]] <= thresholds[-1])),
                "top100_coverage": float(np.mean(scores[top100] <= thresholds[-1])),
            })
        if (query_id + 1) % 10 == 0:
            print(f"Scanned {query_id + 1}/{len(queries)} queries", file=sys.stderr, flush=True)

    summary = {}
    for name, records in results.items():
        candidates = sum(row["candidates"] for row in records)
        matched = sum(row["matched"] for row in records)
        summary[name] = {
            "calibrated_threshold_multipliers": fitting[name].tolist(),
            "mean_top10_adc_coverage": float(np.mean([row["top10_coverage"] for row in records])),
            "mean_top100_adc_coverage": float(np.mean([row["top100_coverage"] for row in records])),
            "retained_fraction": matched / candidates,
            "median_retained": float(np.median([row["matched"] for row in records])),
            "p95_retained": float(np.quantile([row["matched"] for row in records], 0.95)),
        }
    return {
        "queries": str(args.queries),
        "calibration_queries": args.fit,
        "held_out_queries": args.count - args.fit,
        "nprobe": args.probes,
        "sample_rows_per_list": args.sample_rows,
        "mean_adc_top100_overlap_with_faiss": float(np.mean(parity)),
        "thresholds": summary,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True, type=Path)
    parser.add_argument("--queries", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--fit", type=int, default=24)
    parser.add_argument("--count", type=int, default=124)
    parser.add_argument("--probes", type=int, default=128)
    parser.add_argument("--sample-rows", type=int, default=DEFAULT_SAMPLE_ROWS)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.sample_rows < 1 or args.threads < 1:
        parser.error("--sample-rows and --threads must be positive")
    print(json.dumps(calibrate(args), indent=2))


if __name__ == "__main__":
    main()
