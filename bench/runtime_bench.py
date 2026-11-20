"""Runtime benchmark: one model, one process. Compare engine variants.

    python bench/runtime_bench.py
    python bench/runtime_bench.py --prompt-len 512 --new-tokens 128 --batch 8

Variants that aren't implemented yet print the exercise they're waiting on.
Watch how TTFT (prefill) and decode tokens/sec change as you finish R1-R3.
"""

from __future__ import annotations

import argparse
import copy
import time

import torch

from mini_inference.engine import generate_batch, generate_naive, generate_with_kv_cache
from mini_inference.model import ModelConfig, load_model, num_params
from mini_inference.quantize import quantize_model_int8, weight_bytes


def make_prompt(n: int, salt: int = 0) -> str:
    base = f"The quick brown fox {salt} jumps over the lazy dog. "
    return (base * (n // len(base) + 1))[:n]


def row(name, ttft_ms, tps, total_s, mb, note=""):
    print(f"{name:<22} {ttft_ms:>9} {tps:>12} {total_s:>9} {mb:>9}  {note}")


def fmt(x, spec):
    return format(x, spec) if isinstance(x, (int, float)) else x


def run_single(name, fn, model, prompt, new_tokens):
    try:
        fn(model, prompt, 4)  # warmup
        r = fn(model, prompt, new_tokens)
        row(name, fmt(r.ttft_s * 1000, ".1f"), fmt(r.decode_tokens_per_s, ".1f"),
            fmt(r.total_s, ".2f"), fmt(weight_bytes(model) / 1e6, ".1f"))
        return r
    except NotImplementedError as e:
        row(name, "-", "-", "-", "-", f"waiting on {str(e).split(':')[0]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt-len", type=int, default=256)
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=torch.get_num_threads())
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    model = load_model(ModelConfig())
    print(f"TinyGPT: {num_params(model)/1e6:.1f}M params, threads={args.threads}, "
          f"prompt={args.prompt_len} tokens, new={args.new_tokens} tokens\n")
    row("variant", "TTFT(ms)", "decode tok/s", "total(s)", "weights MB")
    print("-" * 70)

    prompt = make_prompt(args.prompt_len)
    base = run_single("naive", generate_naive, model, prompt, args.new_tokens)
    cached = run_single("kv_cache (R1)", generate_with_kv_cache, model, prompt, args.new_tokens)
    if base and cached:
        same = base.token_ids == cached.token_ids
        print(f"{'':<22} kv_cache speedup: {base.total_s / cached.total_s:.1f}x, "
              f"identical output: {same}")

    # Quantized copy (R3)
    try:
        qmodel = quantize_model_int8(copy.deepcopy(model))
        run_single("int8 + naive (R3)", generate_naive, qmodel, prompt, args.new_tokens)
        run_single("int8 + kv_cache", generate_with_kv_cache, qmodel, prompt, args.new_tokens)
    except NotImplementedError as e:
        row("int8 (R3)", "-", "-", "-", "-", f"waiting on {str(e).split(':')[0]}")

    # Batching (R2): throughput across the whole batch
    prompts = [make_prompt(args.prompt_len, salt=i % 10) for i in range(args.batch)]
    print(f"\nBatching {args.batch} same-length prompts (throughput = all tokens / wall time):")
    t0 = time.perf_counter()
    for p in prompts:
        generate_with_kv_cache_or_naive(model, p, args.new_tokens)
    seq = time.perf_counter() - t0
    print(f"  one at a time: {seq:.2f}s  -> {args.batch * args.new_tokens / seq:.0f} tok/s")
    try:
        t0 = time.perf_counter()
        generate_batch(model, prompts, args.new_tokens)
        bat = time.perf_counter() - t0
        print(f"  batched:       {bat:.2f}s  -> {args.batch * args.new_tokens / bat:.0f} tok/s "
              f"({seq / bat:.1f}x)")
    except NotImplementedError:
        print("  batched:       waiting on R2")


def generate_with_kv_cache_or_naive(model, prompt, n):
    try:
        return generate_with_kv_cache(model, prompt, n)
    except NotImplementedError:
        return generate_naive(model, prompt, n)


if __name__ == "__main__":
    main()
