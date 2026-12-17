#!/usr/bin/env python3
"""Export the existing residual IVF-PQ index for Design 2 into a new directory."""

import argparse
import json
import os
import struct
from pathlib import Path

import faiss

from pq_samples import CODE_BYTES, build_samples

PAGE = 4096


def open_index(path, *, skip_precompute=False):
    flags = faiss.IO_FLAG_READ_ONLY | faiss.IO_FLAG_ONDISK_SAME_DIR
    if skip_precompute:
        flags |= faiss.IO_FLAG_SKIP_PRECOMPUTE_TABLE
    index = faiss.read_index(str(path.resolve(strict=True)), flags)
    if (
        not isinstance(index, faiss.IndexIVFPQ)
        or index.metric_type != faiss.METRIC_L2
        or not index.by_residual
        or index.pq.nbits != 8
        or index.pq.M != CODE_BYTES
        or index.code_size != CODE_BYTES
    ):
        raise ValueError("Expected an untransformed residual L2 IndexIVFPQ with 64x8-bit PQ")
    return index


def export(index_path, target, list_ids):
    index = open_index(index_path)
    lists = index.invlists
    if list_ids is None:
        list_ids = range(index.nlist)
    if len(set(list_ids)) != len(list_ids) or any(i < 0 or i >= index.nlist for i in list_ids):
        raise ValueError("List IDs must be unique and within the IVF index")

    target.mkdir()
    metadata = []
    with (target / "pq_codes.bin").open("xb") as codes_out, (target / "id_map.bin").open("xb") as ids_out:
        for list_id in list_ids:
            rows = lists.list_size(list_id)
            code_offset = codes_out.tell()
            id_offset = ids_out.tell()
            code_bytes = rows * CODE_BYTES
            padding = -code_bytes % PAGE
            if rows:
                codes = lists.get_codes(list_id)
                try:
                    codes_out.write(faiss.rev_swig_ptr(codes, code_bytes))
                finally:
                    lists.release_codes(list_id, codes)
                ids = lists.get_ids(list_id)
                try:
                    ids_out.write(faiss.rev_swig_ptr(ids, rows).astype("<i8", copy=False))
                finally:
                    lists.release_ids(list_id, ids)
                codes_out.write(bytes(padding))
            metadata.append({
                "list_id": list_id,
                "code_offset": code_offset,
                "aligned_bytes": code_bytes + padding,
                "rows": rows,
                "id_offset": id_offset,
            })

    centroids = faiss.downcast_index(index.quantizer).reconstruct_n(0, index.nlist)
    centroids.astype("<f4", copy=False).tofile(target / "centroids.f32")
    codebooks = faiss.vector_to_array(index.pq.centroids).reshape(index.pq.M, index.pq.ksub, index.pq.dsub)
    codebooks.astype("<f4", copy=False).tofile(target / "codebooks.f32")

    with (target / "shard_meta.bin").open("xb") as handle:
        handle.write(struct.pack("<8sII", b"FRPQSHRD", 1, len(metadata)))
        for shard in metadata:
            handle.write(struct.pack(
                "<IIQQQ", shard["list_id"], shard["rows"], shard["code_offset"],
                shard["aligned_bytes"], shard["id_offset"],
            ))

    with (target / "shard_meta.partial").open("x", encoding="utf-8") as handle:
        json.dump({
            "version": 1,
            "source_index": str(index_path.resolve()),
            "dimensions": index.d,
            "source_nlist": index.nlist,
            "alignment": PAGE,
            "code_bytes": CODE_BYTES,
            "metric": "L2",
            "by_residual": True,
            "lists": metadata,
        }, handle, indent=2)
        handle.write("\n")
    os.replace(target / "shard_meta.partial", target / "shard_meta.json")
    build_samples(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("target", type=Path, help="New directory with an existing parent")
    parser.add_argument("--list", type=int, action="append", dest="list_ids", help="Export only these lists")
    args = parser.parse_args()
    export(args.index, args.target, args.list_ids)


if __name__ == "__main__":
    main()
