"""Prefix caching: re-use the KV cache between requests that share a prefix.   [Exercise R4, stretch]

Many requests start the same way (a long system prompt, a few-shot template, a
chat history). If we keep the KV cache from earlier requests, a new request
that starts with the same tokens can skip most of its prefill, which cuts
time-to-first-token.

Requires R1 (a working KVCache).
"""

from __future__ import annotations

from .model import KVCache


class PrefixCache:
    """Maps token-id prefixes to the KVCache that was computed for them.

    TODO(R4):
      insert(ids, cache): remember a COPY of `cache` for exactly these token ids.
      lookup(ids):        find the LONGEST stored key that is a prefix of `ids`;
                          return (matched_length, a copy of its cache), or
                          (0, None) if nothing matches.
    Copies matter: the caller will keep appending to the returned cache.
    Keep at most `max_entries` entries (evict the least recently used).
    """

    def __init__(self, max_entries: int = 32):
        self.max_entries = max_entries

    def insert(self, ids: list[int], cache: KVCache) -> None:
        raise NotImplementedError("R4: implement PrefixCache.insert (see EXERCISES.md)")

    def lookup(self, ids: list[int]) -> tuple[int, KVCache | None]:
        raise NotImplementedError("R4: implement PrefixCache.lookup (see EXERCISES.md)")

    def __len__(self) -> int:
        raise NotImplementedError("R4: implement PrefixCache.__len__")
