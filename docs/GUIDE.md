# mini-inference: A Beginner's Step-by-Step Guide

> Markdown transcription of [beginners-guide.pdf](beginners-guide.pdf) (Nov 20, 2026), kept in the repo
> so it can be searched and referenced. The PDF is the original; if the two disagree, trust the PDF.

## How to use this guide

Work through one step at a time, in order, and only move on when that step's tests pass. Each step
builds on the one before it, so expect to spread the whole path over several sessions.

Every step has the same shape:

1. **The idea:** what problem you're solving, in plain words, tied back to Chapter 0.
2. **What to do:** small sub-steps, each with a test command so you know when it works.
3. **Hints:** three levels per sub-step. Hint 1 is the concept, Hint 2 says where to look, Hint 3 is
   close to pseudocode. Read one, try again, and only read the next if you're still stuck.
4. **Measure:** a benchmark to run afterwards. This is where you see *why* the technique matters, so
   don't skip it.

**Working with Claude Code.** Open a terminal in the project folder and run `claude`. The project's
`CLAUDE.md` tells it you're learning, so it explains and hints instead of writing the exercise code
for you. Useful things to type:

- `/hint R1` for the next hint on an exercise (each repeat goes one level deeper).
- `/check R1` to run that exercise's tests and get the failures explained.
- "Explain what this line does" or "why does this test fail?" any time.
- "Show me the solution for this part" when you've genuinely had enough. That's allowed.

**Save your progress with git** after each step, so you can always get back to a working version:

```bash
git add -A && git commit -m "R1 done"
```

**If you're completely stuck**, the reference answers are on a separate git branch. This shows the
answer for one file without switching your code:

```bash
git diff main solutions -- mini_inference/model.py
```

**The map.** Steps 1 to 3 speed up each replica, Steps 4 to 6 manage many replicas across clouds,
and Step 7 polishes the config you control it all with.

```
                                   ┌ Cloud: aws-us-east ──────────────────┐
                                   │  Replica                             │
                              ┌──▶ │  Steps 1-3: KV cache, batching, int8 │
┌────────┐   ┌──────────────────┐  │  Requests wait in a queue, then run  │
│ Client │──▶│ Router           │  └──────────────────────────────────────┘
└────────┘   │ Step 4: least-   │  ┌ Cloud: gcp-us-central ───────────────┐
             │   loaded         │  │  Replica                             │
             │ Step 5: failover │─▶│  Steps 1-3: KV cache, batching, int8 │
             └──────────────────┘  │  Requests wait in a queue, then run  │
                    ▲ configures   └──────────────────────────────────────┘
┌───────────────────┴────────────┐               ▲
│ model.yaml + mini-infer CLI    │  ┌────────────┴─────────────────────┐
│ Step 7: one config file,       │  │ Autoscaler                       │
│   clear errors                 │  │ Step 6: adds and removes replicas│
└────────────────────────────────┘  └──────────────────────────────────┘
```

---

## Step 0: Set up and take the tour

Before writing any code, get the project running and watch the baseline misbehave. Seeing the
problems first makes every exercise feel like a fix rather than homework.

**0.1 Check Python.** Run `python3 --version`. You need 3.10 or newer. If it's older, install the
latest from python.org (or `brew install python` if you use Homebrew).

**0.2 Unzip and enter the folder.**

```bash
cd ~/Downloads/mini-inference
```

**0.3 Create a virtual environment and install.** A virtual environment ("venv") is a private box of
Python packages for this project only. The install downloads PyTorch, so it takes a few minutes.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Your prompt now starts with `(.venv)`. Every time you open a new Terminal window for this project,
run `source .venv/bin/activate` again.

**0.4 Run the baseline tests.** All 9 should pass:

```bash
pytest tests/test_baseline.py
```

**0.5 Run the exercise tests.** Almost all fail, and that's expected. Each failure is an exercise
waiting for you:

```bash
pytest tests/test_exercises.py -q
```

**0.6 Benchmark one model.** Note the "decode tok/s" for `naive`. You'll beat it by a lot in Step 1.

```bash
python bench/runtime_bench.py
```

**0.7 Start the whole platform.** In Terminal window 1 (it keeps running; Ctrl-C stops everything):

```bash
mini-infer deploy model.yaml
```

You'll see a router start, then two replicas, one in each pretend cloud, each with a "cold start"
time.

**0.8 Talk to it.** Open Terminal window 2, activate the venv, and try:

```bash
mini-infer generate "Hello, inference"
mini-infer status
python bench/load_test.py --concurrency 4 --duration 20
```

The generated text is gibberish because the model's weights are random. That's intentional: this
project is about serving a model, not about how smart it is. Look at the numbers instead:
`ttft_ms`, `decode_tokens_per_s`, and which replica answered.

**0.9 Break it.** In window 2, start a load test and take one cloud down 10 seconds in:

```bash
python bench/load_test.py --concurrency 4 --duration 30 &
sleep 10 && mini-infer chaos fail --cloud aws-us-east
```

When it finishes, you'll see errors. Run `mini-infer status`: the router *knows* the aws replica is
unhealthy, but keeps sending it traffic anyway. Also notice the deploy window never adds replicas,
however busy it gets. Steps 4 to 6 fix exactly this. Run
`mini-infer chaos recover --cloud aws-us-east` to bring it back, then Ctrl-C in window 1.

---

## Concepts you need first

You only need six ideas to do every exercise: tokens, forward passes, prefill vs decode, keys and
values, tensor shapes, and how to read a test failure. Read this once now and come back when a step
mentions something unfamiliar.

**Tokens.** Models work on numbers, not text. A tokenizer turns text into a list of integers. Ours is
the simplest possible: each character is one token, so `"Hi"` becomes two numbers. Real models use
smarter tokenizers, but nothing else changes.

**A forward pass.** Calling `model(ids)` runs the token ids through every layer and returns *logits*:
for every position, a score for each of the 96 possible next characters. The highest score at the
last position is the model's guess for the next token. Picking the highest every time is called
*greedy* decoding, and it's what all the tests use, because it makes the output repeatable.

**Generating text = a loop.** Predict one token, append it, run the model again, repeat. Open
`engine.py` and read `generate_naive`: it's about 15 lines and every exercise in the runtime layer is
a variation on it.

**Prefill vs decode.** The first pass of the loop processes the whole prompt; that's *prefill*, and
its duration is the *time to first token* (TTFT). Every pass after that adds one token; that's
*decode*, measured in *tokens per second*. Prefill does lots of math at once; decode does a little
math but has to read all the model's weights every step. Most runtime tricks target one phase or the
other.

**Keys and values.** Inside each layer, attention lets every token look back at the tokens before
it. Each token produces a *query* ("what am I looking for?"), a *key* ("what do I contain?") and a
*value* ("what do I pass on?"). A token compares its query with all earlier keys, then mixes their
values. The crucial fact for Step 1: a token's key and value never change once computed, so
recomputing them every step is pure waste.

**Tensor shapes.** A tensor is an n-dimensional array, and almost every bug in this project is a
shape bug. The comments use letters: `B` = batch (how many sequences), `T` = tokens in the sequence,
`C` = channels (numbers per token). Inside attention, tensors are `(B, n_heads, T, head_dim)`. When
confused, add `print(x.shape)` and run the test again.

**Latency vs throughput.** Latency is how long *one* request takes (the load test reports p50, the
typical request, and p95, the slow ones). Throughput is how much work the whole system does per
second. Batching (Step 2) trades a little latency for a lot of throughput.

**Reading a failing test.** Run one exercise at a time with `-k`, and add `-x` to stop at the first
failure:

```bash
pytest tests/test_exercises.py -k R1 -v -x
```

- `NotImplementedError: R1: ...` means you haven't started that function yet.
- `assert [5, 9, ...] == [5, 2, ...]` shows the values that differed: compare them to find *where*
  things go wrong.
- `Tensor-likes are not close!` comes from comparing two tensors; it tells you how many elements
  differed and by how much.

**Experiment in the Python shell.** Type `python`, then try things directly:

```python
from mini_inference.model import load_model, ModelConfig
import torch
m = load_model(ModelConfig(d_model=64, n_heads=4, n_layers=2))
m(torch.tensor([[1, 2, 3]])).shape   # -> torch.Size([1, 3, 96])
```

---

## Step 1 (R1): Add a KV cache

The naive loop recomputes keys and values for the *whole* sequence on every step; a KV cache stores
them once and reuses them, which made decoding about 12× faster in testing. This is the most
important step and the hardest one, so take it slowly. It has three small bugs-to-fix in `model.py`
and one function to write in `engine.py`.

**Chapter 0 link:** *Caching: re-use the KV cache, the cached results of the attention algorithm.*

### 1a. Make the cache store things

Fill in `KVCache.update` in `mini_inference/model.py`. It receives the new keys and values for one
layer and must return *all* keys and values so far (old + new).

Check: `pytest tests/test_exercises.py -k test_R1_kvcache_update_appends -v`

- **Hint 1:** The cache is just two lists, `self.k` and `self.v`, with one slot per layer. The first
  time a layer calls `update`, its slot is `None`.
- **Hint 2:** The shape is `(batch, heads, tokens, head_dim)`, so "adding more tokens" means joining
  along dimension 2. Look up `torch.cat`.
- **Hint 3:** If the slot is empty, store the new tensors. Otherwise set the slot to
  `torch.cat([old, new], dim=2)`. Either way, return the slot's contents for k and v.

### 1b. Fix the positions

The model adds a *position embedding* so it knows where each token sits. In `TinyGPT.forward`, the
line `pos = torch.arange(0, T)` assumes the input always starts at position 0. With a cache, a single
new token might be at position 37.

- **Hint 1:** How many tokens has the cache already seen? There's a method for that on `KVCache`.
- **Hint 2:** Read that number *before* the loop over blocks runs, because each block adds to the
  cache as it goes.
- **Hint 3:** `start = cache.seq_len() if cache is not None else 0`, then positions run from `start`
  to `start + T`.

### 1c. Fix the attention mask

Attention must stop tokens from looking at the *future*. `is_causal=True` does that, but it assumes
queries and keys line up one-to-one. During decode you have 1 query and many keys, and
`is_causal=True` then lets the new token see only the very first key.

Check 1b and 1c together: `pytest tests/test_exercises.py -k test_R1_cached_forward -v`

- **Hint 1:** For the newest token, which earlier tokens is it allowed to see? (All of them.) So does
  it need a mask at all?
- **Hint 2:** Compare `q.shape[2]` (number of queries) with `k.shape[2]` (number of keys). Equal means
  no cache was involved yet, so the normal causal mask is right.
- **Hint 3:** If they're equal, keep `is_causal=True`. If there's exactly one query, call
  `scaled_dot_product_attention(q, k, v)` with no mask. (Several new queries on top of a cache needs a
  custom mask; the tests don't require it, but it's a good bonus.)

### 1d. Write the cached generation loop

Fill in `generate_with_kv_cache` in `engine.py`. It must produce exactly the same tokens as
`generate_naive`.

Check: `pytest tests/test_exercises.py -k R1 -v` (all R1 tests)

- **Hint 1:** Start by copying the body of `generate_naive`. Only two things change.
- **Hint 2:** Change 1: create a cache with `model.new_cache()` and pass it to every `model(...)`
  call. Change 2: what you feed the model each step.
- **Hint 3:** The first call feeds the whole prompt (that's prefill). After that, set `x = nxt`
  instead of concatenating, so each call feeds just the one newest token.

**Measure.** Run `python bench/runtime_bench.py` and compare the `naive` and `kv_cache` rows. Then try
`--prompt-len 64` and `--prompt-len 768`. Which engine slows down more with longer prompts, and why?
Finally, set `engine: kv_cache` in `model.yaml`, redeploy, and send a request: the whole platform got
faster without touching the infrastructure.

---

## Step 2 (R2): Batch several requests together

Running 8 prompts through the model in the same forward pass roughly doubled total throughput in
testing, because each decode step reads the model's weights once instead of 8 times. You'll write
one function, `generate_batch` in `engine.py`, building on your Step 1 loop.

**Chapter 0 link:** *Batching: run incoming requests in parallel, weaving them together on a
token-by-token basis.*

### 2a. Same-length prompts

Check: `pytest tests/test_exercises.py -k test_R2_batch_same -v`

- **Hint 1:** The model already accepts a batch: input shape `(B, T)` gives logits `(B, T, 96)`. You
  don't need to change the model at all.
- **Hint 2:** Tokenize each prompt with `prompt_ids(model, p, max_new_tokens)`, then
  `torch.tensor(list_of_id_lists)` gives a `(B, T)` tensor, as long as every list has the same
  length. Use your KV cache loop from 1d.
- **Hint 3:** Each step, `pick_next(logits, 0.0, None)` returns shape `(B, 1)`, one new token per
  prompt. Keep a separate Python list per prompt and append `int(nxt[i, 0])` to list `i`. At the end,
  build one `GenerationResult(token_ids, decode(token_ids), prompt_tokens, ttft, total)` per prompt,
  in the original order.

### 2b. Different-length prompts (stretch)

Check: `pytest tests/test_exercises.py -k R2b -v`

- **Hint 1:** Different lengths can't be stacked into one rectangle. The simplest correct fix: don't
  stack them.
- **Hint 2:** Group prompts that share a length, and run 2a once per group. A dictionary from length
  to a list of prompt *positions* works well.
- **Hint 3:** Write the results into a list of size `len(prompts)` using the remembered positions, so
  the output order matches the input order. (The "real" approach, padding plus an attention mask, is
  a great follow-up once this passes.)

**Measure.** The bottom of `runtime_bench.py` compares one-at-a-time with batched. Try `--batch 1`,
`4`, `16` and `32`. Where does the gain level off? And notice the trade-off: in a batch, every
request waits for the whole batch, so latency per request rises even as throughput rises.

---

## Step 3 (R3): Quantize the weights to int8

Storing each weight as an 8-bit integer instead of a 32-bit float shrinks the model about 3.5×, from
44.4 MB to 12.5 MB in testing. You'll write one small class, `Int8Linear` in `quantize.py`; the code
that swaps it into the model is already written.

**Chapter 0 link:** *Quantization: lower the precision of select pieces of the model to access more
compute and reduce memory burden.*

### 3a. The idea in one example

An int8 can only hold whole numbers from −127 to 127. To squeeze a row of weights like
`[0.02, −0.10, 0.05]` into that range, divide by a *scale* so the biggest value lands on 127. Here
the biggest is 0.10, so the scale is 0.10 / 127. Store the rounded results (`25, −127, 64`) as int8,
plus the one scale. To use them, multiply back: `25 × scale ≈ 0.0197`. Close enough, at a quarter of
the memory.

### 3b. Write `Int8Linear`

Check: `pytest tests/test_exercises.py -k R3 -v`

- **Hint 1:** `linear.weight` has shape `(out_features, in_features)`. You want one scale per *row*
  (per output feature), so each row gets its own best fit.
- **Hint 2:** `w.abs().amax(dim=1, keepdim=True)` gives each row's largest absolute value, shape
  `(out, 1)`. Store results with `self.register_buffer("name", tensor)`, not as `nn.Parameter`, and
  don't keep the original float weight (a test checks this).
- **Hint 3:** In `__init__`: `scale = row_max / 127` (guard against zero with `.clamp(min=1e-8)`),
  then `q = torch.round(w / scale).to(torch.int8)`; register both. In `forward`: rebuild the float
  weight as `self.q.float() * self.scale` and return `x @ weight.t()`.

**Measure.** `runtime_bench.py` now shows int8 rows. Memory drops a lot, but speed probably gets
*worse*. That's not a bug: on a CPU, converting int8 back to float on every call costs time. GPUs
have special hardware that does math directly in low precision, which is where the speed comes from.
Also notice that only the `Linear` layers were quantized, not the embeddings: those are the "select
pieces" from the chapter.

---

## Step 4 (I1): Send requests to the least busy replica

You now leave the single model behind and move to the infrastructure layer: deciding *which*
replica gets each request. Round robin takes turns blindly, so a replica stuck on a long request
builds a queue while others sit idle; least-loaded routing fixes that with about five lines in
`policies.py`.

**Chapter 0 link:** *No matter how performant a single instance of a model server is, it will
eventually receive more traffic than it can handle. This is a systems problem.*

**Before you start:** read `round_robin` in `policies.py`. Each `Replica` has an `in_flight` count
(requests sent to it and not yet answered), and `RouterState` holds a counter that survives between
requests.

Check: `pytest tests/test_exercises.py -k I1 -v`

- **Hint 1:** "Least loaded" = the replica with the smallest `in_flight`. The tricky part is ties:
  when everything is idle, all replicas have 0, and you must not always pick the first one.
- **Hint 2:** First find the lowest `in_flight` value with `min(...)`. Then collect every replica that
  has that value. Then choose among *those* the way round robin does.
- **Hint 3:** `low = min(r.in_flight for r in candidates)`,
  `tied = [r for r in candidates if r.in_flight == low]`, pick
  `tied[state.rr_counter % len(tied)]`, add 1 to `state.rr_counter`, and return the pick.

**Measure.** Run the platform with `policy: round_robin` and then `policy: least_loaded` in
`model.yaml` (redeploy between them). Each time, run
`python bench/load_test.py --concurrency 6 --duration 30` and compare the p95 latency. The load test
sends prompts of random lengths, which is exactly when blind turn-taking hurts.

---

## Step 5 (I2): Survive a cloud outage

The goal is zero failed requests when a whole cloud goes down mid-test; with the reference solution,
0 of 158 requests failed during the drill. Two changes get you there: skip replicas known to be
unhealthy, and retry a failed request on a different replica.

**Chapter 0 link:** *Thoughtful multi-cloud infrastructure also improves reliability, protecting
against downtime in any individual region or cloud provider.*

**Before you start:** in `router.py`, read `health_loop` (it already marks replicas healthy or not
every second) and the `/generate` function. In `policies.py`, read `eligible` and `select_replica`.

### 5a. Skip unhealthy replicas

Check: `pytest tests/test_exercises.py -k "I2_eligible or I2_whole" -v`

- **Hint 1:** `eligible` currently lets every replica through. It should drop two kinds: replicas
  whose `healthy` is `False`, and replicas whose `name` is in `exclude`.
- **Hint 2:** This is a one-line list comprehension with two conditions joined by `and`.
- **Hint 3:** `return [r for r in replicas if r.healthy and r.name not in exclude]`

### 5b. Retry on another replica

Check: `pytest tests/test_exercises.py -k I2 -v` (all I2 tests)

- **Hint 1:** Right now `MAX_ATTEMPTS = 1`, so any replica failure becomes the user's error. Allow a
  few attempts.
- **Hint 2:** Find the `TODO(I2)` comment in `/generate`. At that point a replica just failed with a
  5xx error or a connection error. Two things should happen: this request must not try that replica
  again, and *future* requests should avoid it too, until the health checker sees it recover.
- **Hint 3:** Set `MAX_ATTEMPTS = 3`. At the TODO, add `exclude.add(r.name)` and set
  `r.healthy = False`. The loop then asks `select_replica` again, which now skips it.

**Measure: the chaos drill.** Redeploy, then in window 2:

```bash
python bench/load_test.py --concurrency 4 --duration 30 &
sleep 10 && mini-infer chaos fail --cloud aws-us-east
```

Target: `errors: 0`. The "retried" count shows how many requests your retry rescued. Then think: why
does the router *not* retry a 400 error (like a prompt that's too long)? What happens if every
replica is down?

---

## Step 6 (I3): Autoscale with demand

You'll write the rule that decides how many replicas should be running: add them fast when load
rises, remove them slowly when it falls. In testing, a load ramp from 1 to 10 clients took the
platform from 1 replica to 4, then back to 1 after the cooldown. The process-starting code already
exists; you only write the decision, `desired_replicas` in `policies.py`.

**Chapter 0 link:** *At first, the problems are around autoscaling: knowing when to add and remove
replicas and figuring out how to do so quickly.*

**Before you start:** read the docstring of `desired_replicas` slowly. It is the full specification.
Then trace the test `test_I3_scale_down_waits_for_cooldown` by hand with the settings it uses (min 1,
max 4, target 2 in-flight per replica, cooldown 10 s):

| Time (s) | Replicas now | In flight | Should return | Why |
|---|---|---|---|---|
| 0 | 1 | 8 | 4 | 8 / 2 = 4 needed, so scale up at once |
| 5 | 4 | 0 | 4 | Only 5 s since the last change: still cooling down |
| 11 | 4 | 0 | 1 | 11 s of quiet: scale down to the minimum |

Check: `pytest tests/test_exercises.py -k I3 -v`

- **Hint 1:** Work in four stages, in order: how many replicas would the load *like*, clamp to min and
  max, block a scale-*down* during cooldown, and record the time if the answer changed.
- **Hint 2:** "Replicas needed" rounds *up*: 5 requests at 2 per replica need 3 replicas, not 2.5. Use
  `math.ceil`. For clamping, `max(low, min(value, high))` is a common pattern.
- **Hint 3:** `target = ceil(in_flight / cfg.target_in_flight_per_replica)`, then clamp it. If
  `target < current` and `now - state.last_scale_t < cfg.scale_down_cooldown_s`, set
  `target = current`. If `target != current`, set `state.last_scale_t = now`. Return `target`.

**Measure.** In `model.yaml` set `min_replicas: 1`, redeploy, and in window 2 run:

```bash
python bench/load_test.py --concurrency 1 --ramp-to 10 --duration 60
```

Watch window 1: new replicas appear as `in_flight` grows, each with its cold start time printed.
After the test, they drain and stop once the cooldown passes. Then try `scale_down_cooldown_s: 0` and
watch replicas start and stop over and over. That's called *flapping*, and it's why the cooldown
exists.

---

## Step 7 (T1, T2, T3): Make the tooling friendly

The last layer is about the person using the platform: one line of YAML should switch on an
optimization (T1), and a mistake in that YAML should produce a clear message instead of a Python
crash (T2). Then you'll reflect on where the right level of abstraction sits (T3).

**Chapter 0 link:** *Enough control to run mission-critical inference confidently, but enough
abstraction to work productively.*

### 7a (T1). Turn int8 on from the config

Needs Step 3 done. Edit `build_model` in `server.py`.

Check: `pytest tests/test_exercises.py -k T1 -v`

- **Hint 1:** Three cases: `"none"` (already handled), `"int8"` (use your Step 3 code), and anything
  else (refuse with a helpful error).
- **Hint 2:** Import `quantize_model_int8` from `.quantize`. The test for unknown values expects a
  `ValueError` whose message mentions `int8`, so list the valid options in the message.
- **Hint 3:** Check the value against `("none", "int8")` first and
  `raise ValueError(f"unknown quantization {quantization!r}; choose one of ...")` if it's not there.
  Then load the model, and if it's `"int8"`, return `quantize_model_int8(model)`.

**Try it:** set `quantization: int8` in `model.yaml`, redeploy, and run
`curl localhost:8101/metrics`. The `weight_mb` field shows the smaller model, on every replica, from
one line of config.

### 7b (T2). Helpful config errors

Today a typo like `min_replica:` crashes with a cryptic `TypeError`, and `min_replicas: 3` with
`max_replicas: 2` is silently accepted. Edit `parse_config` in `config.py`.

Check: `pytest tests/test_exercises.py -k T2 -v`. The test lists seven mistakes to catch, and each
error message must contain a specific word: open `test_T2_bad_config_gives_actionable_error` to see
them.

- **Hint 1:** Two kinds of check. *Shape* checks: unknown or missing fields. *Sense* checks: values
  that are each valid but wrong together (min above max, fewer cloud slots than `min_replicas`, a
  policy name that doesn't exist).
- **Hint 2:** For unknown fields, compare each key in the YAML section with the dataclass's field
  names, which you can get with `dataclasses.fields(SomeClass)`. Raise `ConfigError` with a message
  that names the bad key. Run the sense checks after building the `DeployConfig`.
- **Hint 3:** Write a helper `_build(cls, raw_dict, section_name)` that checks keys, then returns
  `cls(**raw_dict)`, and use it for every section. For the capacity check, add up `max_replicas`
  across `clouds` and compare with `autoscaling.min_replicas`. Bonus: `difflib.get_close_matches` lets
  you add "Did you mean `min_replicas`?"

### 7c (T3). Reflect

Write a short `NOTES.md` in the project answering:

1. Which `model.yaml` settings would you hide from someone who just wants an API? Which would a power
   user want added?
2. The CLI hides ports, processes, health checks and retries. What would you lose if it also hid
   `clouds`?
3. Chapter 0 describes a spectrum from "black box" to "basic constructs". Where does `mini-infer` sit
   on it?

There's no test here; it's a good thing to discuss with Claude Code.

---

## After the main path: stretch goals

Once Steps 1 to 7 pass, you've touched every layer from Chapter 0. The stretch goals go deeper into
techniques the book covers in later chapters; pick whichever sounds fun. Full descriptions are in
`EXERCISES.md`.

| Exercise | What you build | Test? | Where the book goes deeper |
|---|---|---|---|
| R4 Prefix caching | Reuse one request's KV cache for the next request that starts the same way | Yes, `-k R4` | Chapter 5, KV cache re-use |
| R5 Speculative decoding | A small model guesses tokens, the big one checks several at once | Yes, `-k R5` | Chapter 5, speculative decoding |
| R2c Dynamic batching | Make the replica server group waiting requests into batches | No | Chapter 4, inference engines |
| I4 Capacity bug hunt | Find why scale-down after an outage can keep only the broken replicas, and fix it in `cli.py` | No | Chapter 7, production |
| Parallelism lab | Compare 1 replica with 4 threads vs 4 replicas with 1 thread | No | Chapter 5, parallelism |
| Disaggregation lab | Split prefill and decode into separate endpoints that hand over the KV cache | No | Chapter 5, disaggregation |

Two tips for the stretch goals:

- **R5:** with random weights, a different draft model almost never agrees with the target, so
  speculation looks useless here. The test also tries `draft = target` (perfect agreement) to check
  your logic. Ask Claude Code why real speedups need a draft that is small *and* usually right.
- **I4:** reproduce the bug first: take `aws-us-east` down during a ramp test, wait for the
  scale-down, then run `mini-infer status`. Seeing it happen is half the lesson.

When you're done with the repo entirely, a natural next project is swapping the random model for a
small real one from Hugging Face using the Transformers library, then later serving a real model on a
cloud GPU with an inference engine like vLLM, which Chapter 4 introduces.

---

## Troubleshooting and glossary

Most problems come from three things: the venv isn't active, you're in the wrong folder, or an old
platform is still running.

| What you see | What it means | Fix |
|---|---|---|
| `command not found: mini-infer` or `pytest` | The venv isn't active in this Terminal window | `source .venv/bin/activate` |
| `ModuleNotFoundError: No module named 'mini_inference'` | Package not installed, or you're outside the project folder | `cd` into `mini-inference`, then `pip install -e ".[dev]"` |
| `address already in use` / router failed to start | A previous `deploy` is still running somewhere | Ctrl-C it, or run `pkill -f mini_inference` |
| A replica "failed to start" | It crashed while loading | Read `logs/<replica name>.log` in the project folder |
| Every request fails after you changed `model.yaml` | You turned on something you haven't built yet (for example `engine: kv_cache` before Step 1) | Switch it back, or finish that step |
| `collected 0 items` from pytest | Wrong folder, or a `-k` name that matches nothing | Run from the project folder; check the spelling after `-k` |
| A baseline test started failing | Your change broke something outside the exercise | Run `git diff` to see what you changed since your last commit |

### Glossary

| Term | Meaning |
|---|---|
| Token | One unit of text the model reads or writes; here, one character |
| Logits | The model's score for every possible next token |
| Prefill | Processing the whole prompt in the first forward pass |
| Decode | Generating the answer one token per forward pass |
| TTFT | Time to first token: how long prefill takes |
| KV cache | Saved attention keys and values, so they aren't recomputed every step |
| Batching | Running several requests through the model in the same forward pass |
| Quantization | Storing numbers in lower precision (here int8) to save memory |
| Replica | One running copy of the model server |
| Router | The single front door that forwards each request to a replica |
| In flight | Requests sent to a replica and not yet answered |
| Cold start | Time for a new replica to load its model and become ready |
| Health check | The router asking each replica "are you OK?" every second |
| Failover | Sending traffic elsewhere when part of the system is down |
| Capacity | How many replicas each cloud can hold (`max_replicas` per cloud) |
| p50 / p95 | The latency that 50% / 95% of requests come in under |
