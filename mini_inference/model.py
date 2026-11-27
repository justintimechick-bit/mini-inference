"""A tiny GPT-style decoder-only transformer.

The weights are RANDOM on purpose. This repo is about inference engineering
(how a model is served), not about model quality, so the text it produces is
gibberish. Everything that matters for serving is real: prefill vs decode,
attention cost growing with sequence length, KV caching, batching, precision.

Default size (d_model=384, 6 layers) is ~10.7M parameters, small enough for a
laptop CPU but big enough that the runtime optimizations show up in timings.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .tokenizer import VOCAB_SIZE


@dataclass
class ModelConfig:
    d_model: int = 384
    n_heads: int = 6
    n_layers: int = 6
    max_seq_len: int = 1024
    seed: int = 0  # same seed -> same "weights" in every replica
    vocab_size: int = VOCAB_SIZE


class KVCache:
    """Per-layer cache of attention keys and values.            [Exercise R1]

    During decode, every new token attends to ALL previous tokens. Without a
    cache, the model recomputes keys/values for the whole sequence on every
    step. With a cache, each step only computes K/V for the new token(s) and
    appends them here.

    Shapes: self.k[layer] and self.v[layer] are
        (batch, n_heads, seq_len_so_far, head_dim)
    """

    def __init__(self, n_layers: int):
        self.k: list[torch.Tensor | None] = [None] * n_layers
        self.v: list[torch.Tensor | None] = [None] * n_layers

    def seq_len(self) -> int:
        """How many token positions are already cached."""
        return 0 if self.k[0] is None else self.k[0].shape[2]

    def update(
        self, layer: int, k_new: torch.Tensor, v_new: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append the new keys/values for `layer` and return the FULL (past + new) k and v.

        TODO(R1): implement this. k_new / v_new have shape
        (batch, n_heads, num_new_tokens, head_dim).
        """
        
        if self.k[layer] is None:
            self.k[layer] = k_new
            self.v[layer] = v_new
        else:
            self.k[layer] = torch.cat([self.k[layer], k_new], dim = 2)
            self.v[layer] = torch.cat([self.v[layer], v_new], dim = 2)
        return self.k[layer], self.v[layer]

class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.layer_idx = layer_idx
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor, cache: KVCache | None = None) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, n_heads, T, head_dim)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        if cache is not None:
            k, v = cache.update(self.layer_idx, k, v)

        # TODO(R1): `is_causal=True` is correct when q and k cover the SAME
        # positions (no cache). Is it still correct when q is 1 new token and
        # k covers the whole history? Read the docs for
        # torch.nn.functional.scaled_dot_product_attention carefully.
        if q.shape[2] == k.shape[2]:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            y = F.scaled_dot_product_attention(q, k, v)

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.out(y)


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.up = nn.Linear(cfg.d_model, 4 * cfg.d_model, bias=False)
        self.down = nn.Linear(4 * cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.gelu(self.up(x)))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg, layer_idx)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor, cache: KVCache | None = None) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), cache)
        x = x + self.mlp(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        gen = torch.Generator().manual_seed(cfg.seed)
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # Deterministic random init so every replica serves the "same model".
        with torch.no_grad():
            for p in self.parameters():
                if p.dim() >= 2:
                    p.normal_(0.0, 0.08, generator=gen)

    def new_cache(self) -> KVCache:
        return KVCache(self.cfg.n_layers)

    def forward(self, idx: torch.Tensor, cache: KVCache | None = None) -> torch.Tensor:
        """idx: (batch, num_tokens) token ids -> logits (batch, num_tokens, vocab)."""
        B, T = idx.shape
        # TODO(R1): if `cache` already holds earlier tokens, which positions are
        # these new tokens at?
        start = cache.seq_len() if cache is not None else 0
        pos = torch.arange(start, start+T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x, cache)
        return self.lm_head(self.ln_f(x))


def load_model(cfg: ModelConfig | None = None) -> TinyGPT:
    """'Loading weights' = deterministic random init. Returns a model in eval mode."""
    model = TinyGPT(cfg or ModelConfig())
    model.eval()
    return model


def num_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
