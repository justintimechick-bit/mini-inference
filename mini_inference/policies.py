"""Routing and scaling DECISIONS, kept as small pure functions so you can test them.

The router (router.py) and the deployer (cli.py) do the plumbing: HTTP calls,
starting and stopping processes. The interesting choices live here:

  * which replica gets this request?            -> select_replica   (I1, I2)
  * how many replicas should exist right now?   -> desired_replicas (I3)
  * which cloud should a new replica go into?   -> place_replica
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .config import AutoscaleConfig, CloudConfig


# --------------------------------------------------------------------------- routing


@dataclass
class Replica:
    name: str
    url: str
    cloud: str
    healthy: bool = True
    in_flight: int = 0  # requests the router has sent here and not yet heard back
    requests_total: int = 0
    errors_total: int = 0


@dataclass
class RouterState:
    rr_counter: int = 0


def round_robin(candidates: list[Replica], state: RouterState) -> Replica:
    """Baseline: take turns, ignoring how busy each replica is."""
    r = candidates[state.rr_counter % len(candidates)]
    state.rr_counter += 1
    return r


def least_loaded(candidates: list[Replica], state: RouterState) -> Replica:
    """[Exercise I1] Send the request to the replica with the fewest in-flight requests.

    TODO(I1): break ties fairly (e.g. round robin among the tied replicas), so
    that an idle cluster still spreads traffic instead of hammering replica 0.
    """
    raise NotImplementedError("I1: implement least_loaded (see EXERCISES.md)")


POLICIES = {"round_robin": round_robin, "least_loaded": least_loaded}


def eligible(replicas: list[Replica], exclude: set[str] = frozenset()) -> list[Replica]:
    """Which replicas may receive this request?                 [Exercise I2]

    TODO(I2): right now EVERY replica is eligible, even ones the health checker
    has marked unhealthy, and even ones that just failed this very request
    (`exclude` holds their names). Filter both out.
    """
    return list(replicas)


def select_replica(
    replicas: list[Replica],
    policy: str,
    state: RouterState,
    exclude: set[str] = frozenset(),
) -> Replica | None:
    candidates = eligible(replicas, exclude)
    if not candidates:
        return None
    return POLICIES[policy](candidates, state)


# --------------------------------------------------------------------------- scaling


@dataclass
class ScalerState:
    last_scale_t: float = -math.inf  # when the replica count last changed
    history: list[tuple[float, int, int]] = field(default_factory=list)  # (t, in_flight, desired)


def desired_replicas(
    current: int,
    total_in_flight: int,
    cfg: AutoscaleConfig,
    state: ScalerState,
    now: float,
) -> int:
    """[Exercise I3] How many replicas should we be running?

    Rules to implement:
      * Target load: ceil(total_in_flight / cfg.target_in_flight_per_replica) replicas.
      * Scale UP immediately when the target is above `current`.
      * Scale DOWN only if the count hasn't changed for cfg.scale_down_cooldown_s
        seconds (prevents flapping: replicas are slow to start, so killing them
        on a brief lull is expensive).
      * Always clamp to [cfg.min_replicas, cfg.max_replicas].
      * When you return a number different from `current`, set
        state.last_scale_t = now.

    TODO(I3): the baseline below never scales: it just keeps `current`.
    """
    return max(cfg.min_replicas, min(current, cfg.max_replicas))


def place_replica(clouds: list[CloudConfig], counts: dict[str, int]) -> str | None:
    """Pick a cloud for a new replica: the one with the most spare capacity.

    Spreading replicas across clouds is what lets you survive one cloud going
    down. Returns None when every cloud is full: that's a CAPACITY problem,
    and no autoscaling policy can fix it.
    """
    best, best_spare = None, 0
    for c in clouds:
        spare = c.max_replicas - counts.get(c.name, 0)
        if spare > best_spare:
            best, best_spare = c.name, spare
    return best
