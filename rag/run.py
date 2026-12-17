"""Run one retrieval per request and generate with the installed PipeRAG decoder."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter_ns
import traceback

import faiss
import torch
import transformers

import backend
from catalog import catalog, fetch_passages
from generate import MODEL, answer_quality, tegra_monitor
from gptq_llama import Decoder
from measure import disk_stats_path, measured
from pipeline import generate, milliseconds
from qrecc_fpga import (
    DEFAULT_DDR_CACHE_MIB, MAX_DDR_CACHE_MIB, RECOVERY_COUNTERS, FPGAQuery, load_calibration,
)
from retrieval import configure_bge_threads, get_inputs, load_encoder, prepare, stats
from retrievers import smartssd_search
from shared import DATASET, RUN_ID, database_lock, positive, read_json, require_mount, write_json


ROOT = Path(__file__).resolve().parents[1]
PIPERAG = Path(sys.modules["gptq_llama"].__file__).resolve().parent
TOP_K, NPROBE, MAX_NEW_TOKENS, THREADS = 10, 128, 192, 2
DEFAULT_CALIBRATION = ROOT / "config/qrecc-thresholds.json"


class EmptyRetrieval(RuntimeError):
    def __init__(self, timing):
        super().__init__("retrieval returned no candidates")
        self.timing = timing


def lookup_resources(args, disk, stack):
    stack.enter_context(database_lock(args.db_dir, write=False))
    db = stack.enter_context(catalog(args.db_dir, readonly=True))
    threads = configure_bge_threads(THREADS)
    encoder, encode_init = measured(lambda: load_encoder("cpu"), disk)
    faiss.omp_set_num_threads(THREADS)
    if args.backend == "smartssd":
        calibration = load_calibration(args.calibration)
        if calibration["nprobe"] != NPROBE:
            raise ValueError(f"calibration must use nprobe={NPROBE}")
        session, index_init = measured(
            lambda: FPGAQuery(args.data_dir, calibration, "sample", 32, args.device, args.xclbin,
                              skip_precompute=True, ddr_cache_mib=args.ddr_cache_mib), disk,
        )
        if session.index_path != (args.db_dir / "index.faiss").resolve():
            raise ValueError("SmartSSD export and passage catalog belong to different indexes")
        worker, worker_init = measured(lambda: stack.enter_context(session.worker()), disk)

        def retrieve(vector):
            return smartssd_search(session, worker, vector, TOP_K)

        ef_search = faiss.downcast_index(session.index.quantizer).hnsw.efSearch
    else:
        plan = read_json(args.db_dir / "ready.json")
        options = argparse.Namespace(nprobes=NPROBE, tuned_config=None, threads=THREADS)
        index, index_init = measured(lambda: backend.open_search(options, args.db_dir, plan), disk)
        worker_init = None

        def retrieve(vector):
            return backend.search(index, vector, TOP_K), {}

        ef_search = faiss.downcast_index(faiss.extract_index_ivf(index).quantizer).hnsw.efSearch

    def lookup(text, nprobe):
        if nprobe != NPROBE:
            raise ValueError("retrieval probe count changed within a baseline run")
        start = perf_counter_ns()
        raw, encode = measured(lambda: encoder.encode([text])[0], disk)
        vector, normalize = measured(lambda: prepare(raw), disk)
        (neighbors, detail), search = measured(lambda: retrieve(vector), disk)
        if any(row < 0 or not math.isfinite(distance) for row, distance in neighbors):
            raise RuntimeError("invalid retrieval row ID or distance")
        hits, fetch = measured(lambda: fetch_passages(db, neighbors), disk)
        end = perf_counter_ns()
        timing = {
            "started_ns": start, "ended_ns": end, "wall_ms": milliseconds(start, end),
            "query_encode": encode, "vector_preparation": normalize, "pure_retrieval": search,
            "passage_fetch": fetch, "retrieval_detail": detail,
            "neighbors": [{"faiss_rowid": row, "passage_id": hit["id"], "rank": hit["rank"],
                           "distance": distance, "text_sha256": sha256_text(hit["contents"])}
                          for (row, distance), hit in zip(neighbors, hits)],
        }
        if not hits:
            raise EmptyRetrieval(timing)
        return hits, timing

    return lookup, {
        "bge_load": encode_init, "bge_cpu_threads": threads, "index_open": index_init,
        "fpga_worker_open": worker_init, "faiss_threads": faiss.omp_get_max_threads(),
        "hnsw_ef_search": ef_search,
    }


def sha256_text(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def file_identity(path, *, digest=False):
    info = path.stat()
    result = {"path": str(path), "bytes": info.st_size, "mtime_ns": info.st_mtime_ns}
    if digest:
        fingerprint = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                fingerprint.update(block)
        result["sha256"] = fingerprint.hexdigest()
    return result


def memory_snapshot():
    wanted = {"MemAvailable", "SwapTotal", "SwapFree"}
    result = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        if key in wanted:
            result[f"{key}_kib"] = int(value.split()[0])
    return result


def append_line(file, row):
    file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    file.flush()


def summarize(rows, wall_ms, status):
    complete = [row for row in rows if row["status"] == "ok"]
    summary = {
        "status": status, "requests": len(rows), "succeeded": len(complete),
        "underfilled": sum(row.get("underfilled", False) for row in complete),
        "empty_retrieval": sum(row["status"] == "empty_retrieval" for row in rows),
        "request_wall_ms": wall_ms, "requests_per_second": 1000 * len(complete) / wall_ms if wall_ms else None,
    }
    for name in ("ttft_ms", "tpot_ms", "e2e_ms", "answer_ready_ms", "retrieval_ready_ms", "query_encode_ms",
                 "pure_retrieval_ms", "passage_fetch_ms", "prefill_wall_ms", "decode_wall_ms"):
        summary[name] = stats([row[name] for row in complete if row.get(name) is not None])
    for name in ("hit_at_10", "recall_at_10", "mrr_at_10", "exact_match", "token_f1"):
        values = [row[name] for row in rows if row.get(name) is not None]
        summary[name] = {"count": len(values), "mean": sum(values) / len(values) if values else None}
    details = [lookup["retrieval_detail"] for row in complete for lookup in row["lookups"]
               if "readback_retry_count" in lookup["retrieval_detail"]]
    if details:
        summary["fpga_recovery"] = {
            **{name: sum(detail[name] for detail in details) for name in RECOVERY_COUNTERS},
            "affected_requests": [
                row["request_id"] for row in complete
                if any(lookup["retrieval_detail"].get("recovered_batches") for lookup in row["lookups"])
            ],
            "recovery_ms": sum(detail["recovery_ms"] for detail in details),
            "cpu_fallback_ms": sum(detail["cpu_fallback_ms"] for detail in details),
        }
    return summary


def quality(turn, reference, answer, matches):
    result = answer_quality(answer, reference)
    if turn.relevant:
        ranks = [hit["rank"] for hit in matches if hit["passage_id"] in turn.relevant]
        found = {hit["passage_id"] for hit in matches if hit["passage_id"] in turn.relevant}
        result.update(hit_at_10=float(bool(ranks)), recall_at_10=len(found) / len(turn.relevant),
                      mrr_at_10=1 / min(ranks) if ranks else 0.0)
    return result


def run(args, parser):
    turns, _ = get_inputs(args, parser)
    refs = {}
    if args.query is None:
        qrecc = read_json(args.dataset_dir / f"qrecc_{args.split}.json")
        refs = {(row["Conversation_no"], row["Turn_no"]): row.get("Truth_answer") for row in qrecc}
    disk = disk_stats_path(args.db_dir, None)
    plan = read_json(args.db_dir / "ready.json")
    if plan["backend"] != backend.NAME or plan["source_run"] != RUN_ID:
        raise RuntimeError("passage catalog index manifest differs from the QReCC source")
    files = {name: file_identity(args.db_dir / name, digest=name != "inverted-lists.ivfdata"
                                and name != "passages.sqlite3")
             for name in ("ready.json", "index.faiss", "inverted-lists.ivfdata", "passages.sqlite3")}
    kernel = PIPERAG / ".venv-generation/gptq_matvec.so"
    if not args.retrieval_only:
        for name in ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json"):
            files[name] = file_identity(MODEL / name, digest=name != "model.safetensors")
        files["gptq_kernel"] = file_identity(kernel, digest=True)
        files["decoder_source"] = file_identity(PIPERAG / "gptq_llama.py", digest=True)
    if args.backend == "smartssd":
        subprocess.run(["make", "-s", "-C", str(ROOT / "host"), "fpga_query_worker"], check=True)
        subprocess.run(["make", "-s", "-C", str(ROOT / "ref"), "libpq_reference.so"], check=True)
        files.update(xclbin=file_identity(args.xclbin, digest=True),
                     fpga_worker=file_identity(ROOT / "host/fpga_query_worker", digest=True),
                     calibration=file_identity(args.calibration, digest=True),
                     shard_metadata=file_identity(args.data_dir / "shard_meta.json", digest=True))
    manifest = {
        "backend": args.backend, "retrieval_only": args.retrieval_only,
        "source_run": RUN_ID, "split": args.split if args.query is None else None,
        "query_field": args.query_field if args.query is None else None,
        "settings": {"top_k": TOP_K, "nprobe": NPROBE, "cpu_threads": THREADS,
                     "max_new_tokens": MAX_NEW_TOKENS, "min_new_tokens": 0, "retrievals_per_request": 1,
                     "passage_tokens": None, "greedy": True, "reuse_kv": False, "concurrency": 1},
        "files": files, "environment": {"kernel": platform.release(), "python": sys.version,
                                          "faiss": faiss.__version__, "torch": torch.__version__,
                                          "transformers": transformers.__version__},
        "memory_before_startup": memory_snapshot(), "status": "running", "planned_requests": len(turns),
    }
    if args.backend == "smartssd":
        manifest["settings"]["ddr_cache_mib"] = args.ddr_cache_mib
        manifest["settings"]["verify_fpga_transfers"] = os.environ.get("SMARTSSD_VERIFY_TRANSFERS") == "1"
    write_json(args.output_dir / "manifest.json", manifest)
    rows = []
    request_start = None
    wall_ms = None
    try:
        torch.set_num_interop_threads(1)
        if not args.retrieval_only:
            try:
                torch.cuda.init()
            except RuntimeError as error:
                if (platform.release() == "5.15.199-tegra-smartssd-p2p-r3"
                        and not Path("/sys/bus/host1x/devices/drm").exists()):
                    raise RuntimeError(
                        f"{error} Missing Tegra DRM on R3. Run bash tools/restore-r3-cuda.sh"
                    ) from error
                raise
        with tegra_monitor(args.output_dir), ThreadPoolExecutor(max_workers=1) as pool, ExitStack() as resources:
            stack = ExitStack()
            resources.callback(lambda: pool.submit(stack.close).result())
            lookup, startup = pool.submit(lookup_resources, args, disk, stack).result()
            if not args.retrieval_only:
                decoder, startup["llama_load"] = measured(lambda: Decoder(MODEL, kernel, None), disk)
            startup["memory_after_startup"] = memory_snapshot()
            manifest["startup"] = startup
            write_json(args.output_dir / "manifest.json", manifest)
            requests = resources.enter_context((args.output_dir / "requests.jsonl").open("x", encoding="utf-8"))
            answers = resources.enter_context((args.output_dir / "answers.jsonl").open("x", encoding="utf-8"))
            events = resources.enter_context((args.output_dir / "events.jsonl").open("x", encoding="utf-8"))
            request_start = perf_counter_ns()
            for number, turn in enumerate(turns, 1):
                request = {"request_id": number, "conversation_no": turn.conversation, "turn_no": turn.turn,
                           "split": manifest["split"], "query": turn.text, "text_sha256": sha256_text(turn.text)}
                reference = refs.get((turn.conversation, turn.turn))
                append_line(requests, {**request, "has_answer_label": bool(reference),
                                       "has_passage_labels": bool(turn.relevant)})
                start = perf_counter_ns()
                try:
                    if args.retrieval_only:
                        (_, timing), device = measured(lambda: pool.submit(lookup, turn.text, NPROBE).result(), disk)
                        answer = {"lookups": [timing], "refreshes": [], "retrieval_calls": 1,
                                  "query_encode_ms": timing["query_encode"]["wall_ms"],
                                  "pure_retrieval_ms": timing["pure_retrieval"]["wall_ms"],
                                  "passage_fetch_ms": timing["passage_fetch"]["wall_ms"],
                                  "retrieval_ready_ms": device["wall_ms"]}
                    else:
                        answer, device = measured(lambda: generate(
                            decoder, lambda query, nprobes: pool.submit(lookup, query, nprobes),
                            turn.text, mode="sync", interval=None, query_window=64,
                            max_tokens=MAX_NEW_TOKENS, min_tokens=0, seed_nprobes=NPROBE,
                            choose_probes=None, reuse_kv=False,
                        ), disk)
                        if (answer["retrieval_calls"] != 1 or answer["retrieval_used"] != 1
                                or len(answer["refreshes"]) != 1):
                            raise RuntimeError("expected exactly one retrieval and one initial prefill")
                        answer["answer_ready_ms"] = device["wall_ms"]
                        answer["retrieval_ready_ms"] = milliseconds(
                            answer["started_ns"], answer["refreshes"][0]["started_ns"])
                        prompt_ids = decoder.cached_ids[:answer["refreshes"][0]["prompt_tokens"]]
                        answer["prompt_ids_sha256"] = sha256_text(json.dumps(prompt_ids, separators=(",", ":")))
                        answer["final_kv_bytes"] = sum(t.numel() * t.element_size()
                                                       for layer in decoder.cache for t in layer)
                    neighbors = answer["lookups"][0]["neighbors"]
                    row = {**request, "status": "ok", **answer, "underfilled": len(neighbors) < TOP_K,
                           "passages": neighbors, **quality(turn, reference if not args.retrieval_only else None,
                                                          answer.get("answer", ""), neighbors)}
                    append_line(events, {"request_id": number, "arrived_ns": start,
                                         "resources": device, "lookups": answer["lookups"],
                                         "refreshes": answer["refreshes"], "system_memory": memory_snapshot()})
                except EmptyRetrieval as error:
                    row = {**request, "status": "empty_retrieval", "answer": "", "passages": [],
                           **quality(turn, reference if not args.retrieval_only else None, "", [])}
                    append_line(events, {"request_id": number, "arrived_ns": start,
                                         "lookup": error.timing, "system_memory": memory_snapshot()})
                except Exception as error:
                    row = {**request, "status": "error", "error": str(error)}
                    append_line(answers, row)
                    rows.append(row)
                    raise
                append_line(answers, row)
                rows.append(row)
                print(f"[{number}/{len(turns)}] {row['status']} | {len(row['passages'])} passages"
                      f" | {row.get('output_tokens', 0)} tokens", flush=True)
                if len(turns) == 1 and row["status"] == "ok" and "answer" in row:
                    print(row["answer"], flush=True)
            wall_ms = milliseconds(request_start, perf_counter_ns())
        manifest["status"] = "complete"
    except BaseException:
        manifest["status"] = "failed"
        raise
    finally:
        if wall_ms is None and request_start is not None:
            wall_ms = milliseconds(request_start, perf_counter_ns())
        write_json(args.output_dir / "manifest.json", manifest)
        write_json(args.output_dir / "summary.json", summarize(rows, wall_ms, manifest["status"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--query", help="single question instead of a QReCC test turn")
    inputs.add_argument("--limit", type=positive, help="number of consecutive QReCC turns (default: 1)")
    parser.add_argument("--backend", choices=("smartssd", "faiss"), default="smartssd")
    parser.add_argument("--retrieval-only", action="store_true", help="diagnose online encoding, retrieval and fetch")
    parser.add_argument("--split", choices=("test", "train"), default="test")
    parser.add_argument("--dataset-dir", type=Path, default=DATASET)
    parser.add_argument("--db-dir", type=Path, default=backend.DEFAULT_DB)
    parser.add_argument("--data-dir", type=Path, default=Path("/mnt/smartssd/flashrag-design2-pq64"))
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--xclbin", type=Path, default=ROOT / "hls/build/fpga_pq_filter.xclbin")
    parser.add_argument("--device", default="0007:04:00.1")
    parser.add_argument("--ddr-cache-mib", type=int,
                        help=f"SmartSSD on-card cache in MiB (default: {DEFAULT_DDR_CACHE_MIB}, 0 disables)")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.ddr_cache_mib is None:
        args.ddr_cache_mib = DEFAULT_DDR_CACHE_MIB if args.backend == "smartssd" else 0
    if not 0 <= args.ddr_cache_mib <= MAX_DDR_CACHE_MIB:
        parser.error(f"--ddr-cache-mib must be between 0 and {MAX_DDR_CACHE_MIB}")
    if args.backend != "smartssd" and args.ddr_cache_mib:
        parser.error("--ddr-cache-mib requires the smartssd backend")
    args.query_field, args.query_vectors = "rewrite", None
    if args.query is None and args.limit is None:
        args.limit = 1
    args.db_dir = args.db_dir.resolve()
    require_mount(args.db_dir)
    if args.backend == "smartssd":
        args.data_dir = args.data_dir.resolve()
        require_mount(args.data_dir)
    if args.output_dir is None:
        args.output_dir = ROOT / "runs" / f"{args.backend}-single-{datetime.now():%Y%m%d-%H%M%S}"
    args.output_dir.mkdir(parents=True, exist_ok=False)
    print(f"Results: {args.output_dir}", flush=True)
    with (args.output_dir / "stderr.log").open("x", encoding="utf-8", buffering=1) as log:
        os.dup2(log.fileno(), sys.stderr.fileno())
        try:
            run(args, parser)
        except Exception as error:
            traceback.print_exc()
            print(f"Run failed: {error}. See {args.output_dir / 'stderr.log'}", flush=True)
            raise SystemExit(1) from error


if __name__ == "__main__":
    main()
