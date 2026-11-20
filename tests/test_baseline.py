"""Baseline tests: these pass on a fresh clone. Keep them green while you work."""

import httpx
import pytest
import torch
from fastapi.testclient import TestClient

from mini_inference import router as router_mod
from mini_inference.config import CloudConfig, RuntimeConfig, load_config
from mini_inference.engine import generate_naive
from mini_inference.model import load_model
from mini_inference.policies import Replica, RouterState, place_replica, round_robin
from mini_inference.server import create_app as create_replica_app
from mini_inference.tokenizer import decode, encode


# ---------------------------------------------------------------- runtime


def test_tokenizer_roundtrip():
    text = "Hello, inference!\nLine two."
    assert decode(encode(text)) == text
    assert decode(encode("héllo")) == "h?llo"  # unknown chars become '?'


def test_model_forward_shape(model):
    logits = model(torch.tensor([[1, 2, 3, 4]]))
    assert logits.shape == (1, 4, model.cfg.vocab_size)


def test_naive_generation_is_deterministic(small_cfg):
    a = generate_naive(load_model(small_cfg), "same prompt", 20)
    b = generate_naive(load_model(small_cfg), "same prompt", 20)  # a second "replica"
    assert a.token_ids == b.token_ids
    assert len(a.token_ids) == 20 and a.prompt_tokens == len("same prompt")
    assert 0 < a.ttft_s <= a.total_s


def test_prompt_too_long_is_rejected(model):
    with pytest.raises(ValueError):
        generate_naive(model, "x" * 250, max_new_tokens=10)  # max_seq_len is 256


# ---------------------------------------------------------------- replica server


def test_replica_server(small_cfg):
    app = create_replica_app(small_cfg, RuntimeConfig(), name="r1", cloud="test")
    with TestClient(app) as c:
        assert c.get("/health").status_code == 200
        r = c.post("/generate", json={"prompt": "hi", "max_new_tokens": 5})
        assert r.status_code == 200 and r.json()["completion_tokens"] == 5
        assert c.get("/metrics").json()["requests_total"] == 1
        assert c.post("/generate", json={"prompt": "x" * 300}).status_code == 400

        c.post("/admin/fail")  # chaos switch
        assert c.get("/health").status_code == 503
        assert c.post("/generate", json={"prompt": "hi"}).status_code == 503
        c.post("/admin/recover")
        assert c.get("/health").status_code == 200


# ---------------------------------------------------------------- infrastructure


def fake_network(handlers):
    """httpx transport that answers requests to http://<host>/... with handlers[host]."""

    def handle(request: httpx.Request) -> httpx.Response:
        return handlers[request.url.host](request)

    return httpx.MockTransport(handle)


def ok_replica(name):
    return lambda req: httpx.Response(200, json={"text": "ok", "replica": name, "cloud": "c"})


def test_router_forwards_and_passes_client_errors_through():
    net = fake_network({
        "r1": ok_replica("r1"),
        "bad": lambda req: httpx.Response(400, json={"detail": "prompt too long"}),
    })
    app = router_mod.create_app(health_interval_s=0, transport=net)
    with TestClient(app) as c:
        c.post("/register", json={"name": "r1", "url": "http://r1", "cloud": "a"})
        assert c.post("/generate", json={"prompt": "x"}).json()["replica"] == "r1"
        c.post("/deregister", json={"name": "r1"})
        c.post("/register", json={"name": "bad", "url": "http://bad", "cloud": "a"})
        assert c.post("/generate", json={"prompt": "x"}).status_code == 400


def test_round_robin_takes_turns():
    reps = [Replica(f"r{i}", f"http://r{i}", "a") for i in range(3)]
    state = RouterState()
    assert [round_robin(reps, state).name for _ in range(6)] == ["r0", "r1", "r2"] * 2


def test_place_replica_spreads_across_clouds_and_respects_capacity():
    clouds = [CloudConfig("a", 2), CloudConfig("b", 2)]
    assert place_replica(clouds, {}) == "a"
    assert place_replica(clouds, {"a": 1}) == "b"
    assert place_replica(clouds, {"a": 2, "b": 2}) is None  # capacity exhausted


# ---------------------------------------------------------------- tooling


def test_default_config_loads():
    cfg = load_config("model.yaml")
    assert cfg.name == "tiny-gpt"
    assert cfg.autoscaling.min_replicas <= cfg.autoscaling.max_replicas
    assert sum(c.max_replicas for c in cfg.clouds) >= cfg.autoscaling.min_replicas
