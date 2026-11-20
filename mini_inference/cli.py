"""`mini-infer`: the TOOLING layer. One command turns model.yaml into a running platform.

    mini-infer deploy model.yaml          # router + replicas + autoscaler (foreground, Ctrl-C to stop)
    mini-infer status                     # what's running, per cloud
    mini-infer generate "Hello"           # send one request through the router
    mini-infer chaos fail --cloud aws-us-east     # simulate a cloud outage
    mini-infer chaos recover --cloud aws-us-east

Chapter 0 describes a spectrum from "black box" (give us weights, get an API)
to "raw constructs" (here's compute, network, disk). This CLI sits in the
middle: you control the model, runtime and scaling knobs in YAML; it hides
process management, ports, health checks and routing.
"""

from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from .config import DeployConfig, load_config
from .policies import ScalerState, desired_replicas, place_replica

LOG_DIR = Path("logs")


@dataclass
class ReplicaProc:
    name: str
    cloud: str
    port: int
    proc: subprocess.Popen
    started_t: float

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


class Deployer:
    def __init__(self, cfg: DeployConfig, config_path: str):
        self.cfg = cfg
        self.config_path = config_path
        self.router_url = f"http://127.0.0.1:{cfg.router_port}"
        self.http = httpx.Client(timeout=5.0)
        self.router: subprocess.Popen | None = None
        self.replicas: dict[str, ReplicaProc] = {}
        self.next_id = 1
        self.scaler = ScalerState()

    # ------------------------------------------------------------------ processes
    def _popen(self, args: list[str], log_name: str) -> subprocess.Popen:
        LOG_DIR.mkdir(exist_ok=True)
        log = open(LOG_DIR / f"{log_name}.log", "w")
        return subprocess.Popen([sys.executable, "-m", *args], stdout=log, stderr=subprocess.STDOUT)

    def _wait_healthy(self, url: str, timeout_s: float = 60.0) -> bool:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            try:
                if self.http.get(f"{url}/health", timeout=1.0).status_code == 200:
                    return True
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
        return False

    def start_router(self) -> None:
        self.router = self._popen(
            ["mini_inference.router", "--port", str(self.cfg.router_port),
             "--policy", self.cfg.routing.policy],
            "router",
        )
        if not self._wait_healthy(self.router_url, 15):
            raise SystemExit("router failed to start; see logs/router.log")
        print(f"router up at {self.router_url}  (policy: {self.cfg.routing.policy})")

    def counts_by_cloud(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for r in self.replicas.values():
            counts[r.cloud] = counts.get(r.cloud, 0) + 1
        return counts

    def scale_up(self, n: int) -> None:
        """Start n replicas in parallel, wait for them to load, register with the router."""
        starting: list[ReplicaProc] = []
        counts = self.counts_by_cloud()
        for _ in range(n):
            cloud = place_replica(self.cfg.clouds, counts)
            if cloud is None:
                print("  ! capacity exhausted: every cloud is at max_replicas")
                break
            counts[cloud] = counts.get(cloud, 0) + 1
            rid = self.next_id
            self.next_id += 1
            name = f"{cloud}-r{rid}"
            port = self.cfg.replica_base_port + rid
            proc = self._popen(
                ["mini_inference.server", "--config", self.config_path,
                 "--name", name, "--cloud", cloud, "--port", str(port)],
                name,
            )
            starting.append(ReplicaProc(name, cloud, port, proc, time.time()))

        for r in starting:
            if not self._wait_healthy(r.url):
                print(f"  ! {r.name} failed to start; see logs/{r.name}.log")
                r.proc.terminate()
                continue
            cold_start = time.time() - r.started_t
            self.http.post(f"{self.router_url}/register",
                           json={"name": r.name, "url": r.url, "cloud": r.cloud})
            self.replicas[r.name] = r
            print(f"  + {r.name} ready on :{r.port} (cold start {cold_start:.1f}s)")

    def scale_down(self, n: int) -> None:
        """Remove the newest n replicas: stop routing to them, drain, then stop them."""
        victims = sorted(self.replicas.values(), key=lambda r: r.started_t)[-n:]
        for r in victims:
            self.http.post(f"{self.router_url}/deregister", json={"name": r.name})
        for r in victims:
            deadline = time.time() + 30
            while time.time() < deadline:  # drain in-flight requests
                try:
                    if self.http.get(f"{r.url}/metrics").json()["in_flight"] == 0:
                        break
                except httpx.HTTPError:
                    break
                time.sleep(0.2)
            r.proc.terminate()
            del self.replicas[r.name]
            print(f"  - {r.name} drained and stopped")

    def reap_dead(self) -> None:
        for r in list(self.replicas.values()):
            if r.proc.poll() is not None:
                print(f"  ! {r.name} exited (code {r.proc.returncode}); see logs/{r.name}.log")
                self.http.post(f"{self.router_url}/deregister", json={"name": r.name})
                del self.replicas[r.name]

    def shutdown(self) -> None:
        for r in self.replicas.values():
            r.proc.terminate()
        if self.router:
            self.router.terminate()
        for r in self.replicas.values():
            r.proc.wait(timeout=10)
        print("\nshut down.")

    # ------------------------------------------------------------------ main loop
    def run(self) -> None:
        a = self.cfg.autoscaling
        self.start_router()
        print(f"starting {a.min_replicas} replica(s)...")
        self.scale_up(a.min_replicas)
        print(f"\nendpoint: {self.router_url}/generate   (Ctrl-C to stop)\n")
        last_print = 0.0
        while True:
            time.sleep(a.interval_s)
            self.reap_dead()
            try:
                m = self.http.get(f"{self.router_url}/metrics").json()
            except httpx.HTTPError:
                print("  ! router not responding")
                continue
            current = len(self.replicas)
            want = desired_replicas(current, m["total_in_flight"], a, self.scaler, time.time())
            self.scaler.history.append((time.time(), m["total_in_flight"], want))
            if want != current or m["total_in_flight"] or time.time() - last_print > 30:
                clouds = "  ".join(f"{k}:{v['healthy']}/{v['replicas']}"
                                   for k, v in m["per_cloud"].items())
                print(f"[{time.strftime('%H:%M:%S')}] in_flight={m['total_in_flight']:<3} "
                      f"replicas={current} -> want {want}   healthy/total {clouds}")
                last_print = time.time()
            if want > current:
                self.scale_up(want - current)
            elif want < current:
                self.scale_down(current - want)


# ---------------------------------------------------------------------- commands


def _raise_keyboard_interrupt(*_):
    raise KeyboardInterrupt


def cmd_deploy(args) -> None:
    cfg = load_config(args.config)
    d = Deployer(cfg, args.config)
    # Treat `kill` like Ctrl-C so child processes are always cleaned up.
    signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)
    try:
        d.run()
    except KeyboardInterrupt:
        pass
    finally:
        d.shutdown()


def cmd_status(args) -> None:
    replicas = httpx.get(f"{args.router}/replicas").json()
    if not replicas:
        print("no replicas registered")
        return
    print(f"{'replica':<24}{'cloud':<18}{'healthy':<9}{'in_flight':<11}{'served':<8}{'errors'}")
    for r in sorted(replicas, key=lambda r: (r["cloud"], r["name"])):
        print(f"{r['name']:<24}{r['cloud']:<18}{str(r['healthy']):<9}{r['in_flight']:<11}"
              f"{r['requests_total']:<8}{r['errors_total']}")


def cmd_generate(args) -> None:
    body = {"prompt": args.prompt, "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature}
    resp = httpx.post(f"{args.router}/generate", json=body, timeout=120)
    print(json.dumps(resp.json(), indent=2))


def cmd_chaos(args) -> None:
    replicas = [r for r in httpx.get(f"{args.router}/replicas").json() if r["cloud"] == args.cloud]
    if not replicas:
        print(f"no replicas in cloud {args.cloud!r}")
        return
    for r in replicas:
        httpx.post(f"{r['url']}/admin/{args.action}")
        print(f"{args.action}: {r['name']}")


def main() -> None:
    p = argparse.ArgumentParser(prog="mini-infer", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--router", default="http://127.0.0.1:8000", help="router URL")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("deploy", help="start router, replicas and autoscaler")
    s.add_argument("config", nargs="?", default="model.yaml")
    s.set_defaults(func=cmd_deploy)

    s = sub.add_parser("status", help="show replicas per cloud")
    s.set_defaults(func=cmd_status)

    s = sub.add_parser("generate", help="send one request through the router")
    s.add_argument("prompt")
    s.add_argument("--max-new-tokens", type=int, default=32)
    s.add_argument("--temperature", type=float, default=0.0)
    s.set_defaults(func=cmd_generate)

    s = sub.add_parser("chaos", help="simulate a cloud outage")
    s.add_argument("action", choices=["fail", "recover"])
    s.add_argument("--cloud", required=True)
    s.set_defaults(func=cmd_chaos)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
