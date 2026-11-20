"""A single model replica: one process, one model, one HTTP server.

This is the boundary between the RUNTIME layer (everything inside the process)
and the INFRASTRUCTURE layer (everything that manages many of these).

Requests go into a queue and a single worker runs them one at a time, the way
one GPU can only run one forward pass at a time. Queue depth is therefore the
signal that tells the autoscaler this replica is overloaded.

Run one by hand:
    python -m mini_inference.server --config model.yaml --port 8101
"""

from __future__ import annotations

import argparse
import asyncio
import time
from contextlib import asynccontextmanager

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .config import RuntimeConfig, load_config
from .engine import ENGINES
from .model import ModelConfig, TinyGPT, load_model, num_params
from .quantize import weight_bytes


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 64
    temperature: float = 0.0
    seed: int = 0


def build_model(model_cfg: ModelConfig, quantization: str = "none") -> TinyGPT:
    """Load the model the way the runtime config asks for.

    TODO(T1): support quantization == "int8" (use quantize_model_int8 from R3).
    Unknown values should raise ValueError naming the allowed options.
    """
    model = load_model(model_cfg)
    if quantization == "none":
        return model
    raise NotImplementedError(f"T1: quantization={quantization!r} is not wired up yet")


def create_app(
    model_cfg: ModelConfig,
    runtime: RuntimeConfig,
    name: str = "replica-0",
    cloud: str = "local",
) -> FastAPI:
    state = {
        "model": None,
        "failed": False,  # chaos switch: pretend this replica's cloud is down
        "in_flight": 0,  # queued + running
        "requests_total": 0,
        "tokens_total": 0,
        "load_time_s": None,
    }
    queue: asyncio.Queue = asyncio.Queue()
    generate_fn = ENGINES[runtime.engine]

    async def worker() -> None:
        while True:
            req, fut, enq_t = await queue.get()
            queue_s = time.perf_counter() - enq_t
            try:
                result = await asyncio.to_thread(
                    generate_fn,
                    state["model"],
                    req.prompt,
                    req.max_new_tokens,
                    req.temperature,
                    req.seed,
                )
                fut.set_result((result, queue_s))
            except Exception as e:  # surface errors to the waiting request
                fut.set_exception(e)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        torch.set_num_threads(runtime.threads_per_replica)
        t0 = time.perf_counter()
        state["model"] = build_model(model_cfg, runtime.quantization)
        state["load_time_s"] = time.perf_counter() - t0
        task = asyncio.create_task(worker())
        yield
        task.cancel()

    app = FastAPI(title=f"mini-inference replica {name}", lifespan=lifespan)

    @app.post("/generate")
    async def generate(req: GenerateRequest):
        if state["failed"]:
            raise HTTPException(503, f"{name} ({cloud}) is down")
        state["in_flight"] += 1
        try:
            fut = asyncio.get_running_loop().create_future()
            await queue.put((req, fut, time.perf_counter()))
            try:
                result, queue_s = await fut
            except ValueError as e:  # bad input (e.g. prompt too long) -> client error
                raise HTTPException(400, str(e))
        finally:
            state["in_flight"] -= 1
        state["requests_total"] += 1
        state["tokens_total"] += len(result.token_ids)
        return {
            "text": result.text,
            "replica": name,
            "cloud": cloud,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": len(result.token_ids),
            "queue_ms": round(queue_s * 1000, 1),
            "ttft_ms": round(result.ttft_s * 1000, 1),
            "generate_ms": round(result.total_s * 1000, 1),
            "decode_tokens_per_s": round(result.decode_tokens_per_s, 1),
        }

    @app.get("/health")
    async def health():
        if state["failed"] or state["model"] is None:
            raise HTTPException(503, "unhealthy")
        return {"status": "ok"}

    @app.get("/metrics")
    async def metrics():
        model = state["model"]
        return {
            "replica": name,
            "cloud": cloud,
            "in_flight": state["in_flight"],
            "queue_depth": queue.qsize(),
            "requests_total": state["requests_total"],
            "tokens_total": state["tokens_total"],
            "load_time_s": state["load_time_s"],
            "engine": runtime.engine,
            "quantization": runtime.quantization,
            "params": num_params(model) if model else None,
            "weight_mb": round(weight_bytes(model) / 1e6, 2) if model else None,
        }

    @app.post("/admin/fail")
    async def fail():
        state["failed"] = True
        return {"replica": name, "failed": True}

    @app.post("/admin/recover")
    async def recover():
        state["failed"] = False
        return {"replica": name, "failed": False}

    return app


def main() -> None:
    p = argparse.ArgumentParser(description="Run one model replica")
    p.add_argument("--config", default="model.yaml")
    p.add_argument("--name", default="replica-0")
    p.add_argument("--cloud", default="local")
    p.add_argument("--port", type=int, default=8101)
    args = p.parse_args()
    cfg = load_config(args.config)
    app = create_app(cfg.model, cfg.runtime, args.name, args.cloud)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
