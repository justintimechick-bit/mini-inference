# Exercises

Each exercise maps to an idea from Chapter 0. Do them in order; later ones build on earlier ones.

For each one: read the TODOs in the files listed, make the test pass, then **measure**. The measurement is the point. A passing test means it's correct; the benchmark shows you *why it matters*.

Need a nudge? In Claude Code, `/hint <id>`. Totally stuck? `git diff main solutions -- <file>`.

---

## Runtime layer

> *"Optimizing the performance of a single model on a single GPU-backed instance."*

### R1 — KV cache  ⭐ start here

**Chapter 0:** *Caching: re-use the KV cache, the cached results of the attention algorithm.*

`generate_naive` re-runs the model over the **entire** sequence for every new token. Token 500 pays for tokens 1–499 again. With a KV cache, each layer keeps the keys and values it already computed, and each decode step only processes the one new token.

**Files:** `model.py` (`KVCache.update`, plus two `TODO(R1)` comments that hide real bugs), `engine.py` (`generate_with_kv_cache`)
**Test:** `pytest tests/test_exercises.py -k R1 -v`
**Measure:** `python bench/runtime_bench.py`. Compare decode tok/s for naive vs kv_cache. Then try `--prompt-len 64` and `--prompt-len 768`. Which engine cares more about prompt length, and why?
**Then:** set `runtime.engine: kv_cache` in `model.yaml` and redeploy. Your whole platform just got faster without touching the infrastructure layer.

**Nudge:** the test `test_R1_cached_forward_matches_full_forward` checks the model alone, before you write the generation loop. Get that passing first. If logits match for the prefill but not for decode steps, think about *what position* the new token is at, and *which keys* it should be allowed to see.

### R2 — Batching

**Chapter 0:** *Batching: run incoming requests in parallel, weaving them together on a token-by-token basis to increase throughput.*

Decode is memory-bound: each step reads every weight to produce one token. If you process 8 sequences in the same forward pass, you read the weights once and get 8 tokens.

**Files:** `engine.py` (`generate_batch`)
**Test:** `-k R2` (same-length prompts), then `-k R2b` (different lengths, stretch)
**Measure:** the "Batching" section of `runtime_bench.py`. Try `--batch 1, 4, 16, 32`. Where does throughput stop improving? What happens to the latency of *each individual* request as the batch grows?

**Nudge:** same-length prompts stack into a `(batch, seq)` tensor with no masking. For R2b, the simplest correct approach is to group prompts by length. Padding plus attention masks is the "real" way (and a good stretch).

**R2c (concept lab, no test):** the replica server runs one request at a time. Change the worker in `server.py` to pull up to N waiting requests from the queue and run them as one batch. That's *dynamic batching*. *Continuous batching* (what vLLM and SGLang do) goes further: requests join and leave the batch at every token step. Sketch how you'd do that with per-sequence KV caches.

### R3 — Quantization

**Chapter 0:** *Quantization: lower the precision of select pieces of the model to access more compute and reduce memory burden.*

**Files:** `quantize.py` (`Int8Linear`)
**Test:** `-k R3`
**Measure:** `runtime_bench.py` shows weights MB and speed for int8. Memory drops about 3.5×. Speed probably gets *worse*. Explain why to yourself (or to Claude): what would a GPU with int8/fp8 kernels do differently? Why are embeddings and LayerNorms left in fp32 ("select pieces")?

**Nudge:** per-output-row scale = `max(|row|) / 127`. Store the int8 weights with `register_buffer`, not as an `nn.Parameter`.

### R4 — Prefix caching (stretch)

**Chapter 0:** *…between requests that share prefixes.* R1 re-used the cache *within* one request; this re-uses it *across* requests.

**Files:** `prefix_cache.py`
**Test:** `-k R4`
**Then (no test):** add a `generate_with_prefix_cache(model, prompt, ..., prefix_cache)` that looks up the longest cached prefix, prefills only the remaining tokens, and stores the new prompt's cache. Measure TTFT for 20 requests that share a 600-token "system prompt".

### R5 — Speculative decoding (stretch)

**Chapter 0:** *Speculation: generate and validate draft tokens to produce more than one token per forward pass during decode.*

**Files:** `engine.py` (`generate_speculative`)
**Test:** `-k R5`
**Think about:** with random weights, a different draft model almost never agrees with the target, so acceptance is near 0% and speculation is pure overhead. With `draft = target`, acceptance is 100% but there's nothing to gain. Real speedups need a small draft that *usually* agrees with a big target. What acceptance rate and draft/target cost ratio do you need to break even? (Optional: swap in a real pair like SmolLM2-135M / SmolLM2-360M from Hugging Face to see it work.)

### Concept labs: parallelism and disaggregation (no tests)

- **Parallelism:** with one CPU there's no second GPU, but you can feel the trade-off. Run `runtime_bench.py --threads 1` vs `--threads 4`, and compare that to 4 replicas with 1 thread each under `load_test.py`. Which wins for latency? For throughput?
- **Disaggregation:** prefill is compute-bound, decode is memory-bound. Sketch (or build) a split: a `prefill` endpoint that returns the KV cache (serialized with `torch.save` into bytes) and a `decode` endpoint that continues from it. What does moving the cache between workers cost?

---

## Infrastructure layer

> *"No matter how performant a single instance of a model server is, it will eventually receive more traffic than it can handle… This is a systems problem."*

### I1 — Least-loaded routing

Round robin ignores how busy each replica is. One slow request (a long prompt) creates a queue behind it while other replicas sit idle.

**Files:** `policies.py` (`least_loaded`)
**Test:** `-k I1`
**Measure:** deploy with `routing.policy: least_loaded`, run `load_test.py --concurrency 6 --duration 30`, and compare p95 latency against round robin.

### I2 — Health-aware failover

**Chapter 0:** *Thoughtful multi-cloud infrastructure also improves reliability, protecting against downtime in any individual region or cloud provider.*

**Files:** `policies.py` (`eligible`), `router.py` (`MAX_ATTEMPTS` and the `TODO(I2)` in `/generate`)
**Test:** `-k I2`
**Measure:** the chaos drill from the README. Target: **zero** client-visible errors when `aws-us-east` goes down mid-test.
**Think about:** why should a `400` from a replica *not* trigger a retry? What happens if every replica is unhealthy? Is retrying ever dangerous?

### I3 — Autoscaling

**Chapter 0:** *At first, the problems are around autoscaling: knowing when to add and remove replicas and figuring out how to do so quickly.*

**Files:** `policies.py` (`desired_replicas`; its docstring is the spec)
**Test:** `-k I3`
**Measure:** set `min_replicas: 1`, deploy, and run `load_test.py --concurrency 1 --ramp-to 10 --duration 60`. Watch the deploy terminal: replicas get added as `in_flight` rises, each with a printed **cold start** time. After the test, they drain and stop once the cooldown passes. Try `scale_down_cooldown_s: 0` to see flapping.

### I4 — Capacity and the unified pool (stretch, no test)

**Chapter 0:** *Past a certain scale… problems are defined by capacity… The final level… treats all available resources as a single unified pool of compute.*

- Set the clouds' `max_replicas` to 1 each and ramp the load. The autoscaler *wants* 4 replicas but placement says no: that's a capacity problem, not a policy problem.
- **A real bug to find:** take `aws-us-east` down during a ramp test and let it scale back down. Which replicas does `Deployer.scale_down` remove? Could you end up keeping only the broken ones? Fix the victim selection in `cli.py`. Should the autoscaler count unhealthy replicas as capacity at all? (This was discovered while testing the solutions.)

---

## Tooling layer

> *"Enough control to run mission-critical inference confidently, but enough abstraction to work productively."*

### T1 — Expose a runtime option

**Files:** `server.py` (`build_model`)
**Test:** `-k T1`
**Then:** set `runtime.quantization: int8` in `model.yaml`, redeploy, and check `weight_mb` in `curl localhost:8101/metrics`. One line of YAML now controls a runtime optimization across every replica: that's what the tooling layer is for.

### T2 — Errors a human can act on

A typo in `model.yaml` currently produces a Python `TypeError` traceback, and `min_replicas: 3, max_replicas: 2` deploys happily.

**Files:** `config.py` (`parse_config`)
**Test:** `-k T2` (it lists exactly which mistakes must be caught)
**Bonus:** "Did you mean `min_replicas`?" suggestions (`difflib.get_close_matches`).

### T3 — Where's the right abstraction? (reflection)

Write a short `NOTES.md` answering:

1. Which knobs in `model.yaml` would you *remove* for a user who just wants an API? Which would a power user *add*?
2. The CLI hides ports, processes, health checks and retries. What would you lose if it also hid `clouds`?
3. Chapter 0 describes a spectrum from "black box" to "basic constructs". Where does `mini-infer` sit, and where would you move it for a team running mission-critical traffic?
