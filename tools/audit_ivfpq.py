#!/usr/bin/env python3
"""Read Faiss IVF-PQ metadata without changing the index or its inverted lists."""

import argparse
import json
import statistics
from pathlib import Path

import faiss


def audit(path):
    flags = faiss.IO_FLAG_READ_ONLY | faiss.IO_FLAG_ONDISK_SAME_DIR
    index = faiss.read_index(str(path.resolve(strict=True)), flags)
    ivf = faiss.downcast_index(faiss.extract_index_ivf(index))
    if not isinstance(ivf, faiss.IndexIVFPQ):
        raise ValueError(f"Expected IndexIVFPQ, found {type(ivf).__name__}")

    lists = faiss.downcast_InvertedLists(ivf.invlists)
    sizes = [int(lists.list_size(list_id)) for list_id in range(ivf.nlist)]
    total = sum(sizes)
    page_bytes = 4096
    metrics = {faiss.METRIC_L2: "L2", faiss.METRIC_INNER_PRODUCT: "inner_product"}
    transforms = []
    if isinstance(index, faiss.IndexPreTransform):
        transforms = [
            type(faiss.downcast_VectorTransform(index.chain.at(i))).__name__
            for i in range(index.chain.size())
        ]

    return {
        "index_path": str(path.resolve()),
        "faiss_version": faiss.__version__,
        "index_type": type(index).__name__,
        "ivf_type": type(ivf).__name__,
        "quantizer_type": type(faiss.downcast_index(ivf.quantizer)).__name__,
        "inverted_lists_type": type(lists).__name__,
        "transforms": transforms,
        "metric": metrics.get(ivf.metric_type, ivf.metric_type),
        "dimensions": ivf.d,
        "nlist": ivf.nlist,
        "serialized_nprobe": ivf.nprobe,
        "pq_subspaces": ivf.pq.M,
        "pq_bits_per_subspace": ivf.pq.nbits,
        "pq_code_bytes": ivf.code_size,
        "by_residual": ivf.by_residual,
        "index_ntotal": index.ntotal,
        "list_sizes": {
            "empty": sizes.count(0),
            "min": min(sizes),
            "median": statistics.median(sizes),
            "max": max(sizes),
            "total": total,
        },
        "estimated_export_bytes": {
            "codes_with_4096_byte_list_alignment": sum(
                (size * ivf.code_size + page_bytes - 1) // page_bytes * page_bytes
                for size in sizes
            ),
            "int64_ids": total * 8,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path, help="Existing Faiss index file to inspect")
    args = parser.parse_args()
    print(json.dumps(audit(args.index), indent=2))


if __name__ == "__main__":
    main()
