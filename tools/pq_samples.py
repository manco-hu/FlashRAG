"""Pack and load the deterministic threshold samples from a Design 2 PQ export."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


CODE_BYTES = 64
DEFAULT_SAMPLE_ROWS = 32
SAMPLE_VERSION = 1


def mapped_rows(codes, shard):
    offset = shard["code_offset"]
    end = offset + shard["rows"] * CODE_BYTES
    return codes[offset:end].reshape(-1, CODE_BYTES)


def sample_indices(rows, sample_rows):
    count = min(rows, sample_rows)
    if not count:
        return np.empty(0, dtype=np.int64)
    return (np.arange(count, dtype=np.int64) * 2 + 1) * rows // (2 * count)


def sample_path(data, sample_rows):
    return data / f"pq_samples_{sample_rows}.npz"


def source_identity(data, metadata_bytes, sample_rows):
    info = (data / "pq_codes.bin").stat()
    return json.dumps({
        "version": SAMPLE_VERSION,
        "sample_rows": sample_rows,
        "metadata_sha256": hashlib.sha256(metadata_bytes).hexdigest(),
        "pq_bytes": info.st_size,
        "pq_mtime_ns": info.st_mtime_ns,
    }, sort_keys=True)


def sample_slices(layout, sample_rows):
    offset = 0
    slices = {}
    for list_id, shard in sorted(layout.items()):
        end = offset + min(shard["rows"], sample_rows)
        slices[list_id] = slice(offset, end)
        offset = end
    return slices, offset


def build_samples(data, sample_rows=DEFAULT_SAMPLE_ROWS):
    metadata_path = data / "shard_meta.json"
    metadata_bytes = metadata_path.read_bytes()
    metadata = json.loads(metadata_bytes)
    if metadata["version"] != 1 or metadata["code_bytes"] != CODE_BYTES:
        raise ValueError("expected Design 2 shard metadata")
    layout = {shard["list_id"]: shard for shard in metadata["lists"]}
    if len(layout) != len(metadata["lists"]) or sample_rows < 1:
        raise ValueError("invalid shard layout or sample count")

    identity = source_identity(data, metadata_bytes, sample_rows)
    slices, count = sample_slices(layout, sample_rows)
    size = (data / "pq_codes.bin").stat().st_size
    codes = np.memmap(data / "pq_codes.bin", dtype=np.uint8, mode="r") if size else np.empty(0, dtype=np.uint8)
    packed = np.empty((count, CODE_BYTES), dtype=np.uint8)
    for list_id, shard in layout.items():
        rows = shard["rows"]
        offset = shard["code_offset"]
        if rows < 0 or offset < 0 or offset + rows * CODE_BYTES > size:
            raise ValueError(f"invalid PQ bounds for list {list_id}")
        if rows:
            packed[slices[list_id]] = mapped_rows(codes, shard)[sample_indices(rows, sample_rows)]
    if source_identity(data, metadata_path.read_bytes(), sample_rows) != identity:
        raise ValueError("PQ export changed during sample construction")

    path = sample_path(data, sample_rows)
    output = NamedTemporaryFile(dir=data, prefix=".pq_samples_", delete=False)
    tmp = Path(output.name)
    try:
        with output:
            np.savez(output, codes=packed, identity=identity)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path, count


def load_samples(data, layout, metadata_bytes, sample_rows):
    path = sample_path(data, sample_rows)
    try:
        archive = np.load(path, allow_pickle=False)
    except FileNotFoundError:
        return None
    with archive:
        identity = source_identity(data, metadata_bytes, sample_rows)
        if archive["identity"].item() != identity:
            raise ValueError(f"sample table does not match the current PQ export: {path}")
        packed = archive["codes"]
    slices, count = sample_slices(layout, sample_rows)
    if packed.shape != (count, CODE_BYTES) or packed.dtype != np.uint8 or not packed.flags.c_contiguous:
        raise ValueError(f"invalid packed sample data: {path}")
    return {list_id: packed[span] for list_id, span in slices.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="existing Design 2 export directory")
    parser.add_argument("--sample-rows", type=int, default=DEFAULT_SAMPLE_ROWS)
    args = parser.parse_args()
    path, count = build_samples(args.data, args.sample_rows)
    print(f"{path} | {count:,} samples | {count * CODE_BYTES:,} PQ bytes")


if __name__ == "__main__":
    main()
