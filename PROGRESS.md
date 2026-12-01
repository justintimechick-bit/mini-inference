# Progress log

My path through [docs/GUIDE.md](docs/GUIDE.md). Each step gets a status, the numbers I measured, and
what I learned. Baseline numbers come first so every later step has something to compare against.

**Status key:** ⬜ not started · 🟨 in progress · ✅ done

| Step | Exercise | Status | Tests |
|---|---|---|---|
| 0 | Setup and tour | 🟨 | baseline 9/9 ✅ · exercises 2/32 (expected) |
| 1 | R1 KV cache | ✅ | R1 3/3 · baseline 9/9 · platform 9× req/s |
| 2 | R2 batching | ✅ | R2 + R2b 2/2 · R1 3/3 · baseline 9/9 |
| 3 | R3 int8 quantization | ✅ | R3 3/3 · 44.4 → 12.5 MB · int8+kv 4.2× slower on CPU |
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

### Measurements (2026-12-01), Apple M5 Pro

**Gotcha:** `--batch` only changes the **"Batching" section at the bottom** of `runtime_bench.py`.
The top table (naive / kv_cache / int8) is always a single request, so it doesn't move.

Default settings (prompt 256, 128 new tokens, 5 threads). "One at a time" = the kv_cache engine run N times.

| batch | one at a time | batched | speedup |
|---|---|---|---|
| 1  | 0.13 s, ~960 tok/s | 0.13 s | 0.9–1.1× (noise: a batch of 1 *is* one request) |
| 4  | 0.54 s, 951 tok/s  | 0.70 s, 727 tok/s | **0.8×** (repeatable, so batching is slower!) |
| 8  | 0.96 s, 1062 tok/s | 0.82 s, 1245 tok/s | 1.2× |
| 16 | 2.13 s, 964 tok/s  | 1.78 s, 1151 tok/s | 1.2× |
| 32 | 4.16 s, 985 tok/s  | 2.86 s, 1431 tok/s | **1.5×** (peak) |
| 64 | 7.72 s, 1061 tok/s | 6.07 s, 1349 tok/s | 1.3× (falling again) |

Follow-up experiments:

| setup | batch 4 | batch 16 |
|---|---|---|
| `--threads 1` (prompt 256) | 0.7× | 0.7× |
| `--threads 1 --prompt-len 16 --new-tokens 32` (tiny KV cache) | 0.8× | **2.5×** |

### Takeaways
- Gains are much smaller than the guide's "about 2×", and they level off and then fall. Batching
  only helps when **reading the weights** is the bottleneck, and here it often isn't.
- **The KV cache is the new memory bottleneck.** Per token, K+V = 2 × 384 × 4 B × 6 layers ≈ 18 KB.
  A 384-token sequence is ≈ 7 MB, which fits in the M5 Pro's 16 MB L2. A batch of 16 is ≈ 110 MB, which
  doesn't, and `torch.cat` copies the whole cache every step. Shrinking the cache (16-token prompts)
  turned batch 16 from 0.7× into 2.5×. That's evidence for this explanation, not proof.
- Batch 4 is slower even with a tiny cache. My best guess is small-batch overhead: at batch 1 each
  matmul is a matrix × vector, which has a fast special-case path on CPU. Unconfirmed.
- **The latency trade-off:** at batch 32 every request finishes at 2.86 s, against 0.13 s alone. That's
  ~22× worse latency for 1.5× more throughput.
- On a GPU, weights are GBs (far bigger than any cache), so batch-1 decode is strongly memory-bound
  and batching pays off much more. There, KV-cache **memory** is what limits how big a batch can be,
  which is why vLLM's PagedAttention manages KV memory so carefully.

### 2b. Different-length prompts (bucketing) ✅

Both R2 tests pass; R1 3/3, baseline 9/9.

- Moved the 2a body into a helper, `_generate_same_length`. `generate_batch` now groups prompt
  **positions** by token length in a dict (`{5: [0], 25: [1], 14: [2], 1: [3]}`), runs the helper once
  per group, and writes each result back with `results[pos] = res` so the output order matches the
  input order (`.append` would have kept the *processing* order instead).
- Limitation: prompts only share a batch if they have exactly the same length. The ragged test has 4
  different lengths, so it becomes 4 batches of 1, with no speedup. Real engines pad prompts to a
  common length and mask the padding, or use continuous batching.
- **Why padding would be faster:** not list handling (microseconds), but the number of **forward
  passes**. Bucketing the ragged test means 4 weight reads per decode step for 4 tokens; padded into
  one `(4, T)` rectangle, it's 1 read for 4 tokens. The mask must hide pad positions, and since the
  pads live in the KV cache, it has to hide them on **every decode step** (so the 1c "decode = no
  mask" shortcut breaks). Left padding keeps the new tokens right after the real ones, but then
  positions must be computed per row. Cost: pad tokens waste prefill compute.
- Groups run one after another, so later groups wait for earlier ones. Each group's `t0` starts
  fresh, so the reported TTFT **hides** that wait.
- Python lessons: `enumerate` gives `(position, item)` pairs; `zip` walks two lists in step; a
  list-comprehension variable (`j`) only exists inside its brackets; `print` + `pytest -s` shows what a
  variable really holds (strings instead of positions in `groups`).

**Finished:** 2026-12-01 · **Commit:** 4ed26c6

---

## Step 3 (R3): int8 quantization

**Started:** 2026-12-01

### `Int8Linear` ✅

All 3 R3 tests pass; R1+R2 still pass, baseline 9/9.

| check | result |
|---|---|
| one layer, relative output error | **0.40%** (test allows 2%) |
| model weights | **44.4 MB → 12.5 MB** (3.55× smaller) |
| still fp32 (embeddings + LayerNorms) | 1.8 MB |
| top-1 token agreement vs fp32 (full model, one sentence) | 94% |

- **Scale = a ruler.** int8 has 127 ticks each side of 0; scale = tick spacing = `row_max / 127`,
  so the biggest weight lands on tick 127. Store `round(w / scale)` as int8 + one fp32 scale per row;
  use `q × scale`. Rounding is the only place precision is lost.
- One scale **per row**: a single global scale would be set by the biggest weight anywhere, and
  small rows would round to 0.
- 3.55×, not 4×: the per-row scales and the unquantized "select pieces" (embeddings, LayerNorms)
  stay fp32.
- `register_buffer` keeps int8 + scale on the module (counted in `weight_bytes`), and since the
  original `linear` isn't kept, the fp32 weight is dropped.
- Python lessons: anything `forward` needs from `__init__` must be stored on `self` (locals vanish);
  a class with two `def forward` silently uses the **last** one; the string in `register_buffer` is
  the *name*, the second argument is the *value*.

### Measurements (2026-12-01)

`runtime_bench.py` defaults (prompt 256, 128 new tokens, 5 threads), two runs averaged:

| variant | TTFT (ms) | decode tok/s | total (s) | weights MB |
|---|---|---|---|---|
| naive (fp32) | 8.6 | 92.0 | 1.39 | 44.4 |
| kv_cache (fp32) | 8.7 | 1008 | 0.13 | 44.4 |
| int8 + naive | 11.4 | 73.7 | 1.74 | **12.5** |
| int8 + kv_cache | 11.6 | **238** | 0.55 | **12.5** |

My predictions: weights ≈ 12.5 MB ✅ (exactly); "a lot slower" ✅ for kv_cache (**4.2×** slower), but
only ~20% slower for naive.

### Takeaways
- **Why int8 hurts kv_cache far more than naive:** `forward` rebuilds the *whole* fp32 weight matrix
  on every call, a fixed cost per forward pass. Naive's passes process ~256-384 tokens each, so the
  big matmul hides that cost (~20%). A kv decode pass processes **1 token**, a tiny matmul, so the
  rebuild dominates (4.2×). Prefill (TTFT) is in between: ~1.3× slower.
- Worse, the rebuild **writes a fresh 44 MB fp32 copy** every step, so int8 decode moves *more*
  memory than fp32 decode, which defeats the point on a memory-bound phase.
- General lesson: **overhead per call vs work per call.** An optimization with fixed per-call
  overhead pays off on big calls (prefill) and hurts on small ones (decode).

### What a GPU does differently
- **Fused dequantization:** the int8 → float conversion happens inside the matmul kernel, in
  registers, right before each weight is used. No fp32 copy is ever written, so decode reads
  **1 byte/weight instead of 4**. The conversion math is nearly free; the CPU version's cost was the
  44 MB of memory traffic.
- Memory-bound decode ≈ bytes moved, so the ceiling is **~4×** faster decode (I first guessed 16×).
  In practice ~2-3×, because scales, KV-cache reads and activations don't shrink.
- **Low-precision tensor cores** (int8/fp8) do the math directly, at ~2× the throughput of 16-bit.
  That helps the **compute-bound** phase (prefill/TTFT, big batches), while fewer bytes helps the
  **memory-bound** phase (decode). Chapter 0: "access more compute" + "reduce memory burden".
- The freed memory can hold a bigger KV cache, which means bigger batches (links back to R2).
- Lesson: runtime gains need **software and hardware** together. The same idea is 4× slower or
  2-3× faster depending on the kernel.

**Finished:** 2026-12-01

<!-- Template for each step:
**Started:** YYYY-MM-DD · **Finished:** YYYY-MM-DD · **Commit:** <sha>

### What I built
### Where I got stuck
### Measurements (compare with the Step 0 baseline)
### Takeaways
-->
