"""Standalone LongCodeZip Compression Worker (runs inside `longcodezip` conda env).
(benchmarks/coding/longcodezip_worker.py)

Invoked automatically as Stage 1 by `run_coding_benchmark.py` after stopping Ollama,
so LongCodeZip runs safely on GPU 0 with zero VRAM contention and exits cleanly before
Ollama inference starts. Supports per-task incremental JSONL resume.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="LongCodeZip Stage-1 Pre-Compression Worker")
    parser.add_argument("--input-jsonl", type=str, required=True, help="Input coding tasks JSONL")
    parser.add_argument("--output-jsonl", type=str, required=True, help="Output compressed cache JSONL")
    parser.add_argument(
        "--comp-model",
        type=str,
        default="Qwen/Qwen2.5-Coder-1.5B-Instruct",
        help="HF Coder model used by LongCodeZip for AMI perplexity scoring",
    )
    parser.add_argument("--rate", type=float, default=0.5, help="Target compression ratio (default: 0.5)")
    parser.add_argument("--rank-only", action="store_true", help="Coarse-grained only (default: coarse + fine)")
    parser.add_argument("--instruction", type=str, default="Complete the next line of Python code given the context.")
    args = parser.parse_args()

    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    import torch

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        print(f"[LongCodeZip Worker] Active GPU 0: {gpu_name}", flush=True)
    else:
        print("[LongCodeZip Worker] WARNING: Running on CPU (no CUDA detected).", flush=True)

    in_path = Path(args.input_jsonl)
    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_ids: set[str] = set()
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    done_ids.add(str(rec["task_id"]))
                except Exception:
                    pass

    tasks = []
    with in_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                tasks.append(json.loads(line))

    pending = [t for t in tasks if str(t["id"]) not in done_ids]
    print(
        f"[LongCodeZip Worker] Total tasks={len(tasks)}, cached={len(done_ids)}, pending={len(pending)}",
        flush=True,
    )
    if not pending:
        print("[LongCodeZip Worker] All tasks already cached. Exiting.", flush=True)
        return

    from longcodezip import LongCodeZip

    t_load0 = time.perf_counter()
    compressor = LongCodeZip(model_name=args.comp_model)
    print(
        f"[LongCodeZip Worker] Loaded '{args.comp_model}' in {time.perf_counter() - t_load0:.1f}s.",
        flush=True,
    )

    with out_path.open("a", encoding="utf-8") as fout:
        for idx, t in enumerate(pending, 1):
            tid = str(t["id"])
            code_ctx = t["context"]
            query_tail = t["query"]
            t0 = time.perf_counter()
            try:
                res = compressor.compress_code_file(
                    code=code_ctx,
                    query=query_tail,
                    instruction=args.instruction,
                    rate=args.rate,
                    rank_only=args.rank_only,
                )
                comp_prompt = str(res.get("compressed_prompt", code_ctx))
                # Strip duplicated instruction prefix if LongCodeZip prepended it
                if comp_prompt.startswith(args.instruction):
                    comp_prompt = comp_prompt[len(args.instruction):].lstrip("\n")
                err = ""
            except Exception as exc:
                comp_prompt = code_ctx
                err = f"{type(exc).__name__}: {exc}"
            dt = time.perf_counter() - t0

            row = {
                "task_id": tid,
                "compressed_context": comp_prompt,
                "comp_overhead_sec": round(dt, 4),
                "comp_model": args.comp_model,
                "rate": args.rate,
                "error": err,
            }
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()

            if idx % 10 == 0 or idx == len(pending) or idx == 1:
                print(
                    f"  [LongCodeZip] {idx:3d}/{len(pending)} | {tid} | "
                    f"{len(code_ctx)} -> {len(comp_prompt)} chars | {dt:.2f}s"
                    + (f" | ERR={err}" if err else ""),
                    flush=True,
                )

    print("[LongCodeZip Worker] Done. Releasing GPU memory on process exit.", flush=True)


if __name__ == "__main__":
    main()
