# mini-inference

A laptop-sized inference platform for practicing **Chapter 0 of *Inference Engineering***.

Chapter 0 says doing inference well takes three layers working together. This repo has a small, working version of each, and exercises that upgrade each one:

| Layer | What Chapter 0 says it does | Where it lives here |
|---|---|---|
| **Runtime** | Make one model on one instance as fast and efficient as possible | `model.py`, `engine.py`, `quantize.py`, `prefix_cache.py`, `server.py` |
| **Infrastructure** | Scale across clusters, regions and clouds without silos; keep uptime | `router.py`, `policies.py`, the deployer in `cli.py` |
| **Tooling** | Give engineers the right abstraction: control without drowning in plumbing | `model.yaml`, `config.py`, the `mini-infer` CLI |

```
                     ┌──────────────────────── mini-infer deploy model.yaml ─────────────────────────┐
                     │                                                                                │
 client ──HTTP──▶  router :8000  ── routing policy (I1) ── health + failover (I2) ──┐   autoscaler (I3)│
                     │                                                               │   watches load,  │
                     │      cloud "aws-us-east"              cloud "gcp-us-central"  │   adds/removes   │
                     │   ┌──────────────┐ ┌──────────────┐  ┌──────────────┐ ...  ◀──┘   replicas       │
                     │   │ replica :8101│ │ replica :8103│  │ replica :8102│                           │
                     │   │ queue → model│ │ queue → model│  │ queue → model│   ← runtime: KV cache (R1),│
                     │   └──────────────┘ └──────────────┘  └──────────────┘     batching (R2), int8 (R3)│
                     └────────────────────────────────────────────────────────────────────────────────┘
```

The model is a tiny GPT (≈11M parameters) with **random weights**, so its output is gibberish. That's on purpose: this repo is about how a model is *served*, not how good it is. Everything that matters for serving is real: prefill vs decode, attention cost growing with sequence length, KV caching, batching, precision, queues, cold starts, outages.

One CPU thread per replica plays the role of "one GPU". "Clouds" are labels on local processes, and an outage is a switch you flip with `mini-infer chaos`.

## Setup (macOS / Linux, Python 3.10+)

```bash
cd mini-inference
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest tests/test_baseline.py          # should be all green
```

## Tour the baseline (15 minutes)

**1. Runtime: one model, one process.**

```bash
python bench/runtime_bench.py
```

You'll see time-to-first-token (TTFT, the prefill phase) and decode tokens/sec for the naive engine. The other rows say `waiting on R1`, `R2`, `R3` until you do those exercises.

**2. Infrastructure + tooling: the whole platform.** Terminal 1:

```bash
mini-infer deploy model.yaml
```

That starts a router and 2 replicas (one per "cloud") and runs the autoscaler loop. Terminal 2:

```bash
mini-infer generate "Hello, inference"
mini-infer status
python bench/load_test.py --concurrency 4 --duration 20
```

**3. Break it.** Run a longer load test and take a cloud down halfway through:

```bash
python bench/load_test.py --concurrency 4 --duration 30 &
sleep 10 && mini-infer chaos fail --cloud aws-us-east
```

In the baseline, `mini-infer status` shows the router *knows* the aws replica is unhealthy, but it keeps sending it traffic anyway, so every request routed there fails with a 503. The autoscaler never adds replicas either, however long the queue gets. Fixing those is your job. `mini-infer chaos recover --cloud aws-us-east` brings it back.

Reference numbers from a 2-core cloud VM (yours will differ):

| | baseline | after the exercises |
|---|---|---|
| decode speed, 256-token prompt | 28 tok/s (naive) | 370 tok/s with KV cache (**12×**) |
| 8 requests, one at a time vs batched | 357 tok/s | 798 tok/s batched (**2.2×**) |
| weight memory | 44.4 MB fp32 | 12.5 MB int8 (**3.5× smaller**, but *slower* on CPU: see R3) |
| cloud outage under load | 13 of 55 requests failed | 0 of 158 failed (2 retried) |
| load ramps from 1 to 10 clients | stuck at 2 replicas | scales 1 → 4, back to 1 after cooldown |

## Exercises

See **[EXERCISES.md](EXERCISES.md)**. Each one has a failing test that turns green when you're done:

```bash
pytest tests/test_exercises.py -k R1 -v     # one exercise
pytest tests/test_exercises.py -q           # overall progress
```

Suggested order: **R1 → R2 → R3 → I1 → I2 → I3 → T1 → T2**, then the stretch goals (R4, R5, I4, concept labs).

## Working with Claude Code

This repo is set up to be built *with* Claude Code, not *by* it. Open the folder and run `claude`. `CLAUDE.md` tells Claude Code you're here to learn, so by default it explains, reviews and hints rather than writing the exercise code for you. Two project slash commands help:

- `/hint R1` gives the next hint for an exercise, one level at a time.
- `/check R1` runs that exercise's tests and the baseline tests, then explains any failure.

Ask it to "explain how the router picks a replica" or "review my KVCache.update" any time. If you want it to just write something, say so explicitly.

**Stuck?** Reference solutions are on the `solutions` branch:

```bash
git diff main solutions -- mini_inference/engine.py
```

## Repo map

```
mini_inference/
  tokenizer.py      96-character vocabulary (printable ASCII + newline)
  model.py          TinyGPT, KVCache                         R1
  engine.py         naive / kv-cache / batched / speculative R1 R2 R5
  quantize.py       weight-only int8                         R3
  prefix_cache.py   re-use KV cache across requests          R4
  server.py         one replica: queue + model + /metrics    T1
  policies.py       routing, autoscaling, placement          I1 I2 I3
  router.py         front door, health checks, retries       I2
  config.py         model.yaml -> DeployConfig               T2
  cli.py            mini-infer deploy/status/generate/chaos  I4
bench/
  runtime_bench.py  single-process speed + memory
  load_test.py      concurrent clients against the router
tests/
  test_baseline.py  green from the start; keep it green
  test_exercises.py red until you solve each exercise
```
