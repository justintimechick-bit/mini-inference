# Progress log

My path through [docs/GUIDE.md](docs/GUIDE.md). Each step gets a status, the numbers I measured, and
what I learned. Baseline numbers come first so every later step has something to compare against.

**Status key:** ⬜ not started · 🟨 in progress · ✅ done

| Step | Exercise | Status | Tests |
|---|---|---|---|
| 0 | Setup and tour | 🟨 | baseline 9/9 ✅ · exercises 2/32 (expected) |
| 1 | R1 KV cache | ✅ | R1 3/3 · baseline 9/9 · platform 9× req/s |
| 2 | R2 batching | 🟨 | 2a ✅ · 2b ⬜ (stretch) · bench ⬜ |
| 3 | R3 int8 quantization | ⬜ | |
| 4 | I1 least-loaded routing | ⬜ | |
| 5 | I2 failover | ⬜ | |
| 6 | I3 autoscaling | ⬜ | |
| 7 | T1 / T2 / T3 tooling | ⬜ | |
| ★ | Stretch: R4, R5, R2c, I4, labs | ⬜ | |

---

## Step 0: Setup and tour

**Started:** 2026-11-22

### Setup (0.1 to 0.5)

- The first `.venv` was built on Python 3.9 (the project needs 3.10 or newer) and had nothing
  installed in it. `pytest` only "worked" because it resolved to anaconda's copy, which happens to
  have torch. Rebuilt the venv from `/opt/anaconda3/bin/python` (3.13.9) and installed with
  `pip install -e ".[dev]"` plus `numpy`. torch is 2.15.0.
- Gotcha: the conda `(base)` env is active alongside `.venv`. After activating, run `hash -r` and
  check that `which pytest` points into `.venv`.
- Baseline: **9/9 pass**. Exercise tests: **30 failed, 2 passed** (expected, since nothing is
  implemented yet).

### 0.6 Runtime benchmark (naive engine)

TinyGPT 11.1M params, 5 threads, prompt 256 tokens, 128 new tokens.

| variant | TTFT (ms) | decode tok/s | total (s) | weights MB |
|---|---|---|---|---|
| naive (run 1) | 9.4 | 92.5 | 1.38 | 44.4 |
| naive (run 2) | 8.5 | 94.3 | 1.36 | 44.4 |

Batching 8 same-length prompts, one at a time: **11.0 s → 93 tok/s** (no gain over a single request).

**Takeaways**
- 44.4 MB = 11.1M params × 4 bytes (fp32).
- Prefill handles 256 tokens in ~9 ms, but each decode step takes ~10.6 ms, *longer than the entire
  prefill*. The naive engine runs the whole sequence again on every step and keeps no K/V. That's the
  waste R1 removes.
- Decode makes up almost all of the total latency for long outputs.

### 0.7 to 0.8 Platform tour

`mini-infer deploy model.yaml`: router on :8000 (round_robin), 2 replicas (aws-us-east-r1 :8101,
gcp-us-central-r2 :8102), cold start 0.8 s each. The autoscaler says `want 2` forever because
`desired_replicas` is still the I3 placeholder.

**Single request**, `mini-infer generate "Hello, inference"`:

| prompt tok | completion tok | queue ms | TTFT ms | generate ms | decode tok/s |
|---|---|---|---|---|---|
| 16 | 32 | 0.0 | 3.4 | 89.3 | 360.9 |

Decode ran at 361 tok/s on 1 thread, against 94 tok/s on 5 threads in the bench. The difference is
sequence length (16 vs 256 tokens): the naive engine's cost per step grows with the context. So naive
decode tok/s *drops* as outputs get longer.

**Load test**, `--concurrency 4 --duration 20` (prompts are ~50 to 250 tokens):

| requests | errors | req/s | tok/s | p50 | p95 | p99 | split |
|---|---|---|---|---|---|---|---|
| 126 | 0 | 6.12 | 196 | 0.67 s | 1.02 s | 1.14 s | 63 / 63 |

- Little's Law check: 6.12 req/s × 0.65 s ≈ 4.0 = concurrency, so the system is full.
- Each replica serves one request at a time; with 4 users and 2 replicas, about half of each
  request's latency is queueing.
- p99 ≈ 2× p50 because of the mix of prompt lengths. Round robin can't see which replica is stuck
  behind a long prompt; that's what I1 addresses.

### 0.9 Chaos drill (before I2)

Ran with aws **already down** (left failed from an earlier attempt):

| requests | ok | errors | retried | req/s (ok) | p50 | served by |
|---|---|---|---|---|---|---|
| 252 | 126 | 126 (HTTP 503) | 0 | 4.10 | 0.98 s | gcp only |

- Exactly half failed: round robin kept alternating onto the dead replica even though `status`
  showed `healthy False`. The router *knows* but doesn't *act*. That's I2 (`eligible()` ignores
  health, and `MAX_ATTEMPTS = 1` means no retries).
- Failures return almost instantly, so those clients immediately sent their next request to gcp,
  and gcp's queue grew. Lesson: a fast-failing replica turns its share of traffic into extra load on
  the survivors. You need capacity headroom.
- Lesson for the drill itself: always `mini-infer chaos recover --cloud aws-us-east` before
  rerunning.

**Still to do for Step 0:** rerun the drill starting from a healthy state, record the result, then
recover and stop the platform.

---

## Step 1 (R1): KV cache

**Started:** 2026-11-25

### 1a. `KVCache.update` ✅

`test_R1_kvcache_update_appends` passes; baseline still 9/9.

- K/V shape is `(batch, heads, tokens, head_dim)`. Adding a token adds a **row** along dim 2
  (tokens). `head_dim` is fixed by the architecture (`d_model / n_heads`) and never grows.
- `update` must return the **full** stored history (`self.k[layer]`), not just `k_new`. Returning
  only the new piece passes the first call by accident (the two are the same then), but on decode
  the new token would attend only to itself and forget the prompt.
- Cache memory grows linearly with sequence length × layers × heads × head_dim × 2 (K and V).

### 1b. Positions ✅

`start = cache.seq_len() if cache is not None else 0`, then positions run `start .. start+T`.
In `test_R1_cached_forward` the prefill check passes now and the failure has moved into the decode
loop (100% of logits mismatched), which is the 1c mask bug. Baseline 9/9.

- With a cache, a decode step has `T = 1`, but that token is really at position `seq_len()`. The
  old `arange(0, T)` labelled every decoded token "position 0".
- Read `seq_len()` *before* the block loop, because each block's `update` grows the cache.
- Gotchas I hit: `B` in `B, T = idx.shape` is the **batch size**, not the cached count, and
  `arange(start, B+T)` doesn't crash on every input, it just gives the wrong range. Also, pytest reads
  the saved file, so save before running tests.

### 1c. Attention mask ✅

`if q.shape[2] == k.shape[2]:` use `is_causal=True`, else call SDPA with no mask.
`test_R1_cached_forward_matches_full_forward` passes: cached logits match the full pass for prefill
and for every decode step. Baseline 9/9.

- The causal mask exists only to hide **future** keys. During decode the single query is the newest
  token, so nothing in the cache is in its future, and it needs no mask.
- `is_causal=True` lines the triangle up from the top-left. With 1 query and N keys it keeps only the
  first row, so the new token could see only token 0. That's why 100% of the logits were wrong.
- Prefill into an empty cache still has queries == keys (0 cached + 10 new = 10 keys), so it gets
  the normal triangle. Only decode hits the `else`.
- `shape[2]` is indexed by **position** (batch=0, heads=1, tokens=2, head_dim=3), the same `2` as
  `torch.cat(dim=2)` in 1a.
- Not handled (bonus): several new queries on top of a non-empty cache would need a custom offset mask.

### 1d. `generate_with_kv_cache` ✅

All 3 R1 tests pass (cached greedy tokens == naive tokens for every prompt). Baseline 9/9.

It's `generate_naive` with two changes:
1. `cache = model.new_cache()` **once, before the loop**, then `model(x, cache)`. A fresh cache
   per step would throw away the prompt and reset positions to 0.
2. After the step-0 prefill, `x = nxt`, so only the single new token is fed each step. `x` is
   *which tokens to process now*; `cache` is *the memory of what came before*. They're separate
   arguments (`x = cache` crashed with `'KVCache' object has no attribute 'shape'`).

Step 0 is still the **prefill** (the whole prompt, fills the cache), and TTFT is still measured
after it. Every later step is a 1-token **decode**.

### Measurements (2026-11-27)

`bench/runtime_bench.py`, TinyGPT 11.1M params, 5 threads, 128 new tokens. Output identical to
naive in every run.

| prompt len | naive TTFT (ms) | kv TTFT (ms) | naive decode tok/s | kv decode tok/s | naive total (s) | kv total (s) | speedup |
|---|---|---|---|---|---|---|---|
| 64  | 3.4  | 3.6  | 183.5 | 1139.8 | 0.70 | 0.12 | 6.0× |
| 256 | 9.3  | 8.7  | 88.1  | 1029.5 | 1.45 | 0.13 | 11.0× |
| 768 | 26.1 | 26.0 | 34.7  | 747.3  | 3.69 | 0.20 | 18.8× |

Run 2 (my own terminal):

| prompt len | naive TTFT (ms) | kv TTFT (ms) | naive decode tok/s | kv decode tok/s | naive total (s) | kv total (s) | speedup |
|---|---|---|---|---|---|---|---|
| 64  | 3.3  | 3.3  | 198.1 | 1253.9 | 0.64 | 0.10 | 6.2× |
| 768 | 24.8 | 25.7 | 36.2  | 867.8  | 3.53 | 0.17 | 20.5× |

Same pattern; absolute tok/s varies ~10% between runs, so compare ratios, not single numbers.

Batching section, 8 prompts one at a time (now on the kv_cache engine): 1.07 s → **956 tok/s** (was 93).

My predictions beforehand: TTFT "might decrease slightly" (actually unchanged within noise, since
prefill is the same pass in both engines); decode "probably a lot" (✅ ~11× at 256).

### Takeaways: which engine cares more about prompt length?

**Naive**, by far. Going from a 64- to a 768-token prompt (12× longer), naive decode got ~5.5× slower,
kv_cache only ~1.4× slower, so the speedup grows with context (6× → 11× → 20×).

- Naive re-runs the whole sequence every step: with a 768-token prompt, step 1 processes 769 tokens
  and step 100 processes 868. Every decode step costs about as much as a fresh prefill.
- kv_cache feeds exactly **1** token per decode step. The projections, MLP and head do the same work
  regardless of context.
- What still grows for kv_cache: the one new query attends over **every cached key/value** (1 row ×
  N columns), so attention reads grow with context. That's the only part that scales, so the
  slowdown is small.
- TTFT is the same in both engines because prefill is the same full pass. The cache helps decode,
  not prefill.
- The trade-off: the cache sits in memory for the whole request and grows by one row per token per
  layer. Speed is bought with memory, and that memory is what limits how many long requests fit at
  once.

### Platform: `engine: kv_cache` in `model.yaml`, redeployed

Same setup as Step 0: 2 replicas, round_robin, 1 thread each, `load_test.py --concurrency 4 --duration 20`.

| engine | requests | errors | req/s | tok/s | p50 | p95 | p99 | split |
|---|---|---|---|---|---|---|---|---|
| naive (Step 0) | 126 | 0 | 6.12 | 196 | 0.67 s | 1.02 s | 1.14 s | 63 / 63 |
| kv_cache | 1109 | 0 | **55.30** | **1769** | **0.07 s** | 0.09 s | 0.09 s | 555 / 554 |
| change | | | 9.0× | 9.0× | 9.6× faster | 11× | 13× | |

- **Only the runtime layer changed.** Same routing, autoscaling and clouds, and the platform
  handles 9× the traffic on the same hardware.
- 9×, not the bench's 11×: each request still pays fixed costs the cache doesn't touch (HTTP, the
  router hop, prefill, tokenizing), and these outputs are short (~32 tokens), where naive's
  re-computation hurts least.
- **The tail tightened.** p99/p50 went from 1.7× to 1.3×. Naive's cost per request depended heavily
  on prompt length (prompts are ~50 to 250 tokens), so long prompts made slow outliers. kv decode is
  nearly flat in context length, so requests cost about the same.
- Little's Law still holds: 55.3 req/s × 0.07 s ≈ 3.9 ≈ concurrency 4, so the system is still full.
  It's just draining each request 9× faster.

**Finished:** 2026-11-27 · **Commit:** ac44d64

---

## Step 2 (R2): Batching

**Started:** 2026-11-29

### 2a. `generate_batch`, same-length prompts ✅

`test_R2_batch_same_length_matches_naive` passes (4 prompts × 9 tokens, batched tokens == naive
tokens for each). R1 3/3, baseline 9/9.

It's my 1d loop with batch size B instead of 1. **The model and cache needed no changes**: batch is
already the first dimension of every shape, and 1a/1b/1c work for any B as long as prompts are the
same length.

- Input: `torch.tensor(all_ids)`, a list of B id-lists → `(B, T)`. Every row must be the same
  length, because a tensor is a rectangle (R2b fails with `expected sequence of length 5 ... (got 25)`).
- Output: `nxt` is `(B, 1)`, where row `i` belongs to prompt `i`. Keep one list per **prompt**
  (`new[i]`) and append `nxt[i, 0]` each step. `x = nxt` still works as the next input.
- Every prompt shares each forward pass, so they all get the **same TTFT and the same total time**.
  Nobody finishes before the batch does.
- Python lessons: shape letters in comments (`B, T`) and field names (`token_ids`, `prompt_tokens`)
  are **labels, not variables**. Blanks get filled with names that were assigned with `=` or passed
  as arguments. Use `[[] for _ in range(B)]`, not `[[]] * B` (that's B references to one list).
- `prompt_tokens` must be `len(all_ids[i])` (the prompt), not `len(new[i])` (the output). The test
  doesn't check it, so a bug there would pass silently.

### Still to do
- 2b (stretch): different-length prompts (`-k R2b`)
- Measure: batching section of `runtime_bench.py` with `--batch 1, 4, 16, 32`

<!-- Template for each step:
**Started:** YYYY-MM-DD · **Finished:** YYYY-MM-DD · **Commit:** <sha>

### What I built
### Where I got stuck
### Measurements (compare with the Step 0 baseline)
### Takeaways
-->
