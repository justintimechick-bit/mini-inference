"""The router: one endpoint in front of every replica in every cloud.

This is the INFRASTRUCTURE layer's front door. Clients only ever talk to the
router, so replicas can come and go (autoscaling) or disappear (an outage)
without clients noticing, provided the router routes well. Exercises I1 and I2
are about making it route well.

    python -m mini_inference.router --port 8000 --policy round_robin
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
from collections import defaultdict
from contextlib import asynccontextmanager

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .policies import Replica, RouterState, select_replica

# TODO(I2): with one attempt, any replica failure becomes a client-visible error.
MAX_ATTEMPTS = 1


class RegisterRequest(BaseModel):
    name: str
    url: str
    cloud: str


class DeregisterRequest(BaseModel):
    name: str


def create_app(
    policy: str = "round_robin",
    health_interval_s: float = 1.0,
    transport: httpx.AsyncBaseTransport | None = None,  # tests inject a fake network here
) -> FastAPI:
    replicas: dict[str, Replica] = {}
    state = RouterState()
    client = httpx.AsyncClient(transport=transport, timeout=httpx.Timeout(120.0, connect=2.0))

    async def health_loop() -> None:
        """Poll every replica's /health and record the answer on Replica.healthy."""
        while True:
            for r in list(replicas.values()):
                try:
                    resp = await client.get(f"{r.url}/health", timeout=1.0)
                    r.healthy = resp.status_code == 200
                except httpx.HTTPError:
                    r.healthy = False
            await asyncio.sleep(health_interval_s)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        task = asyncio.create_task(health_loop()) if health_interval_s > 0 else None
        yield
        if task:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        await client.aclose()

    app = FastAPI(title="mini-inference router", lifespan=lifespan)
    app.state.replicas = replicas  # handy for tests

    @app.post("/generate")
    async def generate(body: dict):
        exclude: set[str] = set()
        last_error = "no replicas registered"
        for _attempt in range(MAX_ATTEMPTS):
            r = select_replica(list(replicas.values()), policy, state, exclude)
            if r is None:
                break
            r.in_flight += 1
            try:
                resp = await client.post(f"{r.url}/generate", json=body)
            except httpx.HTTPError as e:
                resp, last_error = None, f"{r.name}: {type(e).__name__}"
            finally:
                r.in_flight -= 1

            if resp is not None and resp.status_code < 400:
                r.requests_total += 1
                data = resp.json()
                data["attempts"] = _attempt + 1
                return data
            if resp is not None and resp.status_code < 500:
                # The request itself was bad (e.g. prompt too long): don't blame the replica.
                return JSONResponse(resp.json(), status_code=resp.status_code)

            r.errors_total += 1
            if resp is not None:
                last_error = f"{r.name}: HTTP {resp.status_code}"
            # TODO(I2): this replica just failed. Should it stay eligible for
            # this request? For future requests? (Hint: `exclude`, r.healthy.)

        raise HTTPException(503, f"no replica could serve the request ({last_error})")

    @app.post("/register")
    async def register(req: RegisterRequest):
        replicas[req.name] = Replica(req.name, req.url, req.cloud)
        return {"registered": req.name, "replicas": len(replicas)}

    @app.post("/deregister")
    async def deregister(req: DeregisterRequest):
        replicas.pop(req.name, None)
        return {"deregistered": req.name, "replicas": len(replicas)}

    @app.get("/replicas")
    async def list_replicas():
        return [vars(r) for r in replicas.values()]

    @app.get("/metrics")
    async def metrics():
        per_cloud: dict[str, dict] = defaultdict(lambda: {"replicas": 0, "healthy": 0, "in_flight": 0})
        for r in replicas.values():
            c = per_cloud[r.cloud]
            c["replicas"] += 1
            c["healthy"] += int(r.healthy)
            c["in_flight"] += r.in_flight
        return {
            "policy": policy,
            "replicas": len(replicas),
            "total_in_flight": sum(r.in_flight for r in replicas.values()),
            "per_cloud": dict(per_cloud),
        }

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    return app


def main() -> None:
    p = argparse.ArgumentParser(description="Run the router")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--policy", default="round_robin")
    args = p.parse_args()
    uvicorn.run(create_app(args.policy), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
