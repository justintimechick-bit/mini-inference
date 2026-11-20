"""Load test: many concurrent clients hitting the router.

    python bench/load_test.py --concurrency 8 --duration 30
    python bench/load_test.py --concurrency 2 --duration 60 --ramp-to 12   # watch the autoscaler

Reports throughput, latency percentiles, errors, and which replicas/clouds
served the traffic. Run it while `mini-infer deploy` is running, and try
`mini-infer chaos fail --cloud aws-us-east` in a third terminal mid-test.
"""

from __future__ import annotations

import argparse
import asyncio
import random
import statistics
import time
from collections import Counter

import httpx


def pct(xs: list[float], p: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))]


async def client_loop(cid, http, args, stop_at, start_at, results):
    rng = random.Random(cid)
    while time.time() < stop_at:
        if time.time() < start_at:
            await asyncio.sleep(0.1)
            continue
        prompt = "Tell me about inference. " * rng.randint(2, 10)
        body = {"prompt": prompt, "max_new_tokens": args.new_tokens}
        t0 = time.perf_counter()
        try:
            r = await http.post(f"{args.router}/generate", json=body)
            dt = time.perf_counter() - t0
            if r.status_code == 200:
                d = r.json()
                results.append(("ok", dt, d["replica"], d["cloud"], d["completion_tokens"], d.get("attempts", 1)))
            else:
                results.append(("error", dt, f"HTTP {r.status_code}", "-", 0, 0))
        except httpx.HTTPError as e:
            results.append(("error", time.perf_counter() - t0, type(e).__name__, "-", 0, 0))


async def main_async(args):
    results: list = []
    t_start = time.time()
    stop_at = t_start + args.duration
    peak = max(args.concurrency, args.ramp_to or 0)
    async with httpx.AsyncClient(timeout=120) as http:
        tasks = []
        for cid in range(peak):
            # With --ramp-to, extra clients join evenly over the first half of the test.
            if cid < args.concurrency:
                start_at = t_start
            else:
                frac = (cid - args.concurrency + 1) / (peak - args.concurrency)
                start_at = t_start + frac * args.duration / 2
            tasks.append(client_loop(cid, http, args, stop_at, start_at, results))
        await asyncio.gather(*tasks)
    elapsed = time.time() - t_start

    ok = [r for r in results if r[0] == "ok"]
    errs = [r for r in results if r[0] == "error"]
    lat = [r[1] for r in ok]
    toks = sum(r[4] for r in ok)
    print(f"\n{len(results)} requests in {elapsed:.1f}s  (peak concurrency {peak})")
    print(f"  ok: {len(ok)}   errors: {len(errs)}   retried: {sum(1 for r in ok if r[5] > 1)}")
    print(f"  throughput: {len(ok)/elapsed:.2f} req/s, {toks/elapsed:.0f} tokens/s")
    if lat:
        print(f"  latency p50 {pct(lat,50):.2f}s  p95 {pct(lat,95):.2f}s  p99 {pct(lat,99):.2f}s  "
              f"mean {statistics.mean(lat):.2f}s")
    print("  served by replica:", dict(Counter(r[2] for r in ok)))
    print("  served by cloud:  ", dict(Counter(r[3] for r in ok)))
    if errs:
        print("  errors:", dict(Counter(r[2] for r in errs)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--router", default="http://127.0.0.1:8000")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--ramp-to", type=int, default=None, help="grow to this many clients")
    ap.add_argument("--duration", type=float, default=30)
    ap.add_argument("--new-tokens", type=int, default=32)
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
