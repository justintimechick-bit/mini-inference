"""Generation loops: the heart of the RUNTIME layer.

LLM inference has two phases:
  * prefill: process the whole prompt at once (compute-bound, sets time-to-first-token)
  * decode:  produce one token per forward pass (memory-bound, sets tokens/sec)

`generate_naive` is the baseline. It works, but it re-runs the model over the
ENTIRE sequence for every new token, so each decode step gets slower as the
sequence grows. Exercises R1, R2 and R5 improve on it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from .model import TinyGPT
from .tokenizer import NEWLINE_ID, decode, encode


@dataclass
class GenerationResult:
    token_ids: list[int]  # newly generated tokens only
    text: str  # decoded new tokens
    prompt_tokens: int
    ttft_s: float  # time to first (new) token
    total_s: float  # wall time for the whole generation
    extra: dict = field(default_factory=dict)  # anything else worth reporting

    @property
    def decode_tokens_per_s(self) -> float:
        """Tokens/sec during decode (excludes the first token, which is prefill)."""
        n = len(self.token_ids) - 1
        dt = self.total_s - self.ttft_s
        return n / dt if n > 0 and dt > 0 else 0.0


def prompt_ids(model: TinyGPT, prompt: str, max_new_tokens: int) -> list[int]:
    """Tokenize and validate a prompt. Raises ValueError if it can't fit."""
    ids = encode(prompt) or [NEWLINE_ID]  # the model needs at least one token
    if len(ids) + max_new_tokens > model.cfg.max_seq_len:
        raise ValueError(
            f"prompt ({len(ids)} tokens) + max_new_tokens ({max_new_tokens}) "
            f"exceeds max_seq_len ({model.cfg.max_seq_len})"
        )
    return ids


def pick_next(logits: torch.Tensor, temperature: float, gen: torch.Generator | None) -> torch.Tensor:
    """logits: (batch, vocab) -> next token ids (batch, 1). Greedy when temperature == 0."""
    if temperature <= 0:
        return logits.argmax(dim=-1, keepdim=True)
    probs = torch.softmax(logits / temperature, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=gen)


@torch.inference_mode()
def generate_naive(
    model: TinyGPT,
    prompt: str,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    seed: int = 0,
) -> GenerationResult:
    """Baseline: recompute the whole sequence on every step. No cache, batch size 1."""
    ids = prompt_ids(model, prompt, max_new_tokens)
    gen = torch.Generator().manual_seed(seed)
    x = torch.tensor([ids])
    new: list[int] = []
    t0 = time.perf_counter()
    ttft = 0.0
    for step in range(max_new_tokens):
        logits = model(x)[:, -1, :]  # <- full forward pass over ALL tokens, every step
        nxt = pick_next(logits, temperature, gen)
        new.append(int(nxt.item()))
        x = torch.cat([x, nxt], dim=1)
        if step == 0:
            ttft = time.perf_counter() - t0
    total = time.perf_counter() - t0
    return GenerationResult(new, decode(new), len(ids), ttft, total)


@torch.inference_mode()
def generate_with_kv_cache(
    model: TinyGPT,
    prompt: str,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    seed: int = 0,
) -> GenerationResult:
    """[Exercise R1] Same output as generate_naive, but with a KV cache.

    TODO(R1):
      1. Create a cache with model.new_cache().
      2. Prefill: run the whole prompt through the model ONCE with the cache.
      3. Decode: feed only the single newest token each step, reusing the cache.
    You will also need to finish KVCache.update and fix two TODOs in model.py.
    """

    ids = prompt_ids(model, prompt, max_new_tokens)          # same
    gen = torch.Generator().manual_seed(seed)                # same
    cache = model.new_cache()                                              # NEW: make the cache (once!)
    x = torch.tensor([ids])                                  # same: step 0 feeds the whole prompt
    new: list[int] = []                                      # same
    t0 = time.perf_counter()                                 # same
    ttft = 0.0                                               # same
    for step in range(max_new_tokens):                       # same
        logits = model(x, cache)[:, -1, :]                     # CHANGED: pass the cache in
        nxt = pick_next(logits, temperature, gen)            # same
        new.append(int(nxt.item()))                          # same
        x = nxt                                              # CHANGED: next input = only the new token
        if step == 0:                                        # same
            ttft = time.perf_counter() - t0                  # same
    total = time.perf_counter() - t0                         # same
    return GenerationResult(new, decode(new), len(ids), ttft, total)   # same


@torch.inference_mode()
def generate_batch(
    model: TinyGPT,
    prompts: list[str],
    max_new_tokens: int = 64,
) -> list[GenerationResult]:
    """[Exercise R2] Greedy-generate for several prompts with batched forward passes.

    Must return exactly what generate_naive would return for each prompt
    (same tokens, same order as `prompts`).

    TODO(R2):  prompts that all have the same token length.
    TODO(R2b): prompts of different lengths (stretch). Any approach is fine:
               bucketing by length, or padding + attention masks.
    """
        # 1. group prompt POSITIONS by token length
    groups = {}
    for i, p in enumerate(prompts):                 # i = position, p = prompt text
        n = len(prompt_ids(model, p, max_new_tokens))
        if n not in groups:
            groups[n] = []                    # start an empty list for this length
        groups[n].append(i)                       # remember this prompt's position
    # 2. run each group as one batch; put results back in their original slots
    results = [None] * len(prompts)
    for length, positions in groups.items():
        group_prompts = [prompts[j] for j in positions]
        group_results = _generate_same_length(model, group_prompts, max_new_tokens)
        for pos, res in zip(positions, group_results):
            results[pos] = res
    return results


def _generate_same_length(model, prompts, max_new_tokens):
    all_ids = [prompt_ids(model, p, max_new_tokens) for p in prompts]   # one id list per prompt
    B = len(prompts)                                                    # how many prompts
    cache = model.new_cache()
    x = torch.tensor(all_ids)                       # (B, T): see #1
    new = [[] for _ in range(B)]                # one empty list per prompt: see #2
    t0 = time.perf_counter()
    ttft = 0.0
    for step in range(max_new_tokens):
        logits = model(x, cache)[:, -1, :]      # (B, vocab)
        nxt = pick_next(logits, 0.0, None)      # (B, 1), greedy
        for i in range(B):
            new[i].append(int(nxt[i, 0]))     # row i → prompt i's list
        x = nxt                             # see #3
        if step == 0:
            ttft = time.perf_counter() - t0
    total = time.perf_counter() - t0
    results = []
    for i in range(B):
        results.append(GenerationResult(new[i], decode(new[i]), len(all_ids[i]), ttft, total))
    return results

@torch.inference_mode()
def generate_speculative(
    target: TinyGPT,
    draft: TinyGPT,
    prompt: str,
    max_new_tokens: int = 64,
    k: int = 4,
) -> GenerationResult:
    """[Exercise R5, stretch] Greedy speculative decoding.

    The small `draft` model guesses k tokens; the `target` model checks all of
    them in ONE forward pass and keeps the longest correct prefix (+1 token of
    its own). Output must equal generate_naive(target, ...) exactly.

    Put the acceptance rate and target forward-pass count in result.extra as
    "acceptance_rate" and "target_forward_passes".
    """
    raise NotImplementedError("R5: implement generate_speculative (see EXERCISES.md)")


ENGINES = {
    "naive": generate_naive,
    "kv_cache": generate_with_kv_cache,
}
