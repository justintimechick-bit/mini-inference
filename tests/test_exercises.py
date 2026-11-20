"""Exercise tests: these FAIL on a fresh clone. Make them pass one exercise at a time.

    pytest tests/test_exercises.py -k R1      # just the KV cache exercise
    pytest tests/test_exercises.py -v         # everything, to see your progress

Test names start with the exercise id (R1, R2, ..., I1, ..., T1, ...).
"""

import math

import httpx
import pytest
import torch
from fastapi.testclient import TestClient

from mini_inference import router as router_mod
from mini_inference.config import AutoscaleConfig, ConfigError, parse_config
from mini_inference.engine import (
    generate_batch,
    generate_naive,
    generate_speculative,
    generate_with_kv_cache,
)
from mini_inference.model import KVCache, ModelConfig, load_model
from mini_inference.policies import (
    Replica,
    RouterState,
    ScalerState,
    desired_replicas,
    eligible,
    least_loaded,
    select_replica,
)
from mini_inference.prefix_cache import PrefixCache
from mini_inference.quantize import Int8Linear, quantize_model_int8, weight_bytes
from mini_inference.server import build_model
from mini_inference.tokenizer import encode

PROMPTS = ["The KV cache stores keys", "and values for every token so"]


# ============================================================ R1: KV cache


def test_R1_kvcache_update_appends():
    cache = KVCache(n_layers=2)
    k1 = torch.randn(1, 4, 5, 16)
    k, v = cache.update(0, k1, k1.clone())
    assert k.shape == (1, 4, 5, 16)
    assert cache.seq_len() == 5
    k2 = torch.randn(1, 4, 1, 16)
    k, v = cache.update(0, k2, k2.clone())
    assert k.shape == (1, 4, 6, 16)
    assert torch.equal(k[:, :, :5], k1) and torch.equal(k[:, :, 5:], k2)


def test_R1_cached_forward_matches_full_forward(model):
    """Feeding tokens incrementally through a cache must give the same logits as one big pass."""
    ids = torch.tensor([encode("prefill this, then decode")])
    full = model(ids)
    cache = model.new_cache()
    prefill = model(ids[:, :10], cache)  # prefill 10 tokens
    torch.testing.assert_close(prefill, full[:, :10], atol=1e-4, rtol=1e-4)
    for t in range(10, ids.shape[1]):  # then decode one token at a time
        step = model(ids[:, t : t + 1], cache)
        torch.testing.assert_close(step[:, 0], full[:, t], atol=1e-4, rtol=1e-4)


def test_R1_generation_matches_naive(model):
    for p in PROMPTS:
        naive = generate_naive(model, p, 40)
        cached = generate_with_kv_cache(model, p, 40)
        assert cached.token_ids == naive.token_ids
        assert cached.prompt_tokens == naive.prompt_tokens
        assert 0 < cached.ttft_s <= cached.total_s


# ============================================================ R2: batching


def test_R2_batch_same_length_matches_naive(model):
    prompts = ["aaaa bbbb", "cccc dddd", "eeee ffff", "gggg hhhh"]  # all 9 tokens
    batched = generate_batch(model, prompts, 30)
    assert [r.token_ids for r in batched] == [generate_naive(model, p, 30).token_ids for p in prompts]


def test_R2b_batch_ragged_matches_naive(model):
    prompts = ["short", "a much longer prompt here", "mid length one", "x"]
    batched = generate_batch(model, prompts, 30)
    assert [r.token_ids for r in batched] == [generate_naive(model, p, 30).token_ids for p in prompts]


# ============================================================ R3: quantization


def test_R3_int8_linear_is_close():
    torch.manual_seed(0)
    lin = torch.nn.Linear(256, 128, bias=False)
    q = Int8Linear(lin)
    x = torch.randn(4, 256)
    rel_err = (q(x) - lin(x)).norm() / lin(x).norm()
    assert rel_err < 0.02
    assert any(b.dtype == torch.int8 for b in q.buffers()), "store the weight as an int8 buffer"
    assert not any(p.dtype == torch.float32 and p.numel() == 256 * 128 for p in q.parameters()), \
        "don't keep the fp32 weight around"


def test_R3_quantized_model_uses_much_less_memory():
    model = load_model(ModelConfig())
    before = weight_bytes(model)
    after = weight_bytes(quantize_model_int8(model))
    assert after / before < 0.35, f"{before/1e6:.1f}MB -> {after/1e6:.1f}MB"


def test_R3_quantized_model_mostly_agrees(small_cfg):
    ids = torch.tensor([encode("quantization lowers precision of select pieces")])
    ref = load_model(small_cfg)(ids).argmax(-1)
    q = quantize_model_int8(load_model(small_cfg))(ids).argmax(-1)
    agreement = (ref == q).float().mean().item()
    assert agreement >= 0.9, f"top-1 agreement {agreement:.0%}"


# ============================================================ R4: prefix caching (stretch)


def _cache_of(n_tokens, value=0.0):
    c = KVCache(n_layers=1)
    c.k[0] = torch.full((1, 1, n_tokens, 2), value)
    c.v[0] = torch.full((1, 1, n_tokens, 2), value)
    return c


def test_R4_lookup_finds_longest_prefix():
    pc = PrefixCache()
    pc.insert([1, 2, 3], _cache_of(3, 1.0))
    pc.insert([1, 2, 3, 4, 5], _cache_of(5, 2.0))
    n, c = pc.lookup([1, 2, 3, 4, 5, 6, 7])
    assert n == 5 and c.seq_len() == 5 and c.k[0][0, 0, 0, 0] == 2.0
    n, c = pc.lookup([1, 2, 3, 9])
    assert n == 3 and c.seq_len() == 3
    assert pc.lookup([9, 9]) == (0, None)


def test_R4_lookup_returns_a_copy():
    pc = PrefixCache()
    pc.insert([1, 2], _cache_of(2))
    _, c = pc.lookup([1, 2, 3])
    c.k[0].add_(100)  # caller keeps using its cache...
    _, again = pc.lookup([1, 2, 3])
    assert again.k[0].abs().max() == 0  # ...without corrupting the stored one


def test_R4_evicts_least_recently_used():
    pc = PrefixCache(max_entries=2)
    pc.insert([1], _cache_of(1))
    pc.insert([2], _cache_of(1))
    pc.lookup([1, 5])  # touch [1]
    pc.insert([3], _cache_of(1))  # evicts [2]
    assert len(pc) == 2
    assert pc.lookup([2])[0] == 0 and pc.lookup([1])[0] == 1


# ============================================================ R5: speculative decoding (stretch)


def test_R5_speculative_matches_target_greedy(small_cfg):
    target = load_model(small_cfg)
    draft = load_model(ModelConfig(d_model=32, n_heads=2, n_layers=1, max_seq_len=256, seed=1))
    for p in PROMPTS:
        spec = generate_speculative(target, draft, p, 30, k=4)
        assert spec.token_ids == generate_naive(target, p, 30).token_ids
        assert 0.0 <= spec.extra["acceptance_rate"] <= 1.0


def test_R5_perfect_draft_saves_target_passes(small_cfg):
    target = load_model(small_cfg)
    spec = generate_speculative(target, target, "perfect draft", 30, k=4)  # draft == target
    assert spec.extra["acceptance_rate"] == 1.0
    assert spec.extra["target_forward_passes"] <= 30 / 4 + 1


# ============================================================ I1: least-loaded routing


def test_I1_least_loaded_picks_idlest_replica():
    reps = [Replica("a", "u", "c", in_flight=3), Replica("b", "u", "c", in_flight=0),
            Replica("c", "u", "c", in_flight=1)]
    assert least_loaded(reps, RouterState()).name == "b"


def test_I1_least_loaded_spreads_ties():
    reps = [Replica(n, "u", "c") for n in "abc"]
    state = RouterState()
    picked = {least_loaded(reps, state).name for _ in range(3)}
    assert picked == {"a", "b", "c"}


# ============================================================ I2: health-aware failover


def test_I2_eligible_skips_unhealthy_and_excluded():
    reps = [Replica("a", "u", "c1", healthy=False), Replica("b", "u", "c1"), Replica("c", "u", "c2")]
    assert [r.name for r in eligible(reps)] == ["b", "c"]
    assert [r.name for r in eligible(reps, exclude={"b"})] == ["c"]


def test_I2_whole_cloud_down_fails_over_to_other_cloud():
    reps = [Replica("a1", "u", "aws", healthy=False), Replica("a2", "u", "aws", healthy=False),
            Replica("g1", "u", "gcp")]
    state = RouterState()
    assert {select_replica(reps, "round_robin", state).cloud for _ in range(5)} == {"gcp"}


def test_I2_router_retries_on_another_replica():
    def handle(req: httpx.Request):
        if req.url.host == "down":
            return httpx.Response(503, json={"detail": "down"})
        return httpx.Response(200, json={"text": "ok", "replica": "up", "cloud": "gcp"})

    app = router_mod.create_app(health_interval_s=0, transport=httpx.MockTransport(handle))
    with TestClient(app) as c:
        c.post("/register", json={"name": "down", "url": "http://down", "cloud": "aws"})
        c.post("/register", json={"name": "up", "url": "http://up", "cloud": "gcp"})
        r = c.post("/generate", json={"prompt": "x"})
        assert r.status_code == 200 and r.json()["attempts"] == 2
        # The failed replica is now marked unhealthy, so the next request goes straight to "up".
        assert app.state.replicas["down"].healthy is False
        assert c.post("/generate", json={"prompt": "x"}).json()["attempts"] == 1


# ============================================================ I3: autoscaling policy


CFG = AutoscaleConfig(min_replicas=1, max_replicas=4, target_in_flight_per_replica=2,
                      scale_down_cooldown_s=10)


def test_I3_scales_up_to_meet_load():
    s = ScalerState()
    assert desired_replicas(1, 5, CFG, s, now=100) == 3  # ceil(5 / 2)
    assert s.last_scale_t == 100


def test_I3_clamps_to_min_and_max():
    assert desired_replicas(2, 100, CFG, ScalerState(), now=0) == 4
    assert desired_replicas(1, 0, CFG, ScalerState(), now=0) == 1


def test_I3_scale_down_waits_for_cooldown():
    s = ScalerState()
    assert desired_replicas(1, 8, CFG, s, now=0) == 4  # burst
    assert desired_replicas(4, 0, CFG, s, now=5) == 4  # lull, but still cooling down
    assert desired_replicas(4, 0, CFG, s, now=11) == 1  # quiet long enough: scale down
    assert s.last_scale_t == 11


def test_I3_no_change_does_not_reset_cooldown():
    s = ScalerState(last_scale_t=0)
    assert desired_replicas(2, 4, CFG, s, now=5) == 2  # exactly at target
    assert s.last_scale_t == 0


# ============================================================ T1: runtime options in config


def test_T1_build_model_int8(small_cfg):
    model = build_model(small_cfg, "int8")
    assert any(isinstance(m, Int8Linear) for m in model.modules())


def test_T1_build_model_rejects_unknown_option(small_cfg):
    with pytest.raises(ValueError, match="int8"):
        build_model(small_cfg, "fp4")


# ============================================================ T2: config validation


def base_raw():
    return {
        "name": "t",
        "runtime": {"engine": "naive"},
        "routing": {"policy": "round_robin"},
        "autoscaling": {"min_replicas": 1, "max_replicas": 2},
        "clouds": [{"name": "a", "max_replicas": 2}],
    }


def test_T2_valid_config_still_parses():
    assert parse_config(base_raw()).name == "t"


@pytest.mark.parametrize(
    "mutate, must_mention",
    [
        (lambda r: r["autoscaling"].update(min_replica=1), "min_replica"),  # typo
        (lambda r: r.update(regoin="us"), "regoin"),  # typo at top level
        (lambda r: r["autoscaling"].update(min_replicas=3, max_replicas=2), "min_replicas"),
        (lambda r: r["routing"].update(policy="fastest"), "least_loaded"),  # lists valid options
        (lambda r: r["runtime"].update(engine="vllm"), "kv_cache"),
        (lambda r: r["autoscaling"].update(min_replicas=2, max_replicas=5)
         or r.update(clouds=[{"name": "a", "max_replicas": 1}]), "capacity"),
        (lambda r: r.pop("name"), "name"),
    ],
)
def test_T2_bad_config_gives_actionable_error(mutate, must_mention):
    raw = base_raw()
    mutate(raw)
    with pytest.raises(ConfigError, match=must_mention):
        parse_config(raw)
