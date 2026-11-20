"""Deployment config: the TOOLING layer's contract with the engineer.

One YAML file (model.yaml) describes the model, runtime options, autoscaling
and where capacity lives. `mini-infer deploy model.yaml` turns it into a
running router + replicas. Deciding which knobs belong in this file (and which
to hide) is the "right level of abstraction" question from Chapter 0.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .model import ModelConfig


class ConfigError(ValueError):
    """A config problem, with a message a human can act on."""


@dataclass
class RuntimeConfig:
    engine: str = "naive"  # naive | kv_cache   (kv_cache needs R1)
    quantization: str = "none"  # none | int8   (int8 needs R3 + T1)
    threads_per_replica: int = 1  # torch CPU threads per replica process


@dataclass
class AutoscaleConfig:
    min_replicas: int = 1
    max_replicas: int = 4
    target_in_flight_per_replica: float = 2.0
    scale_down_cooldown_s: float = 15.0
    interval_s: float = 2.0


@dataclass
class CloudConfig:
    name: str
    max_replicas: int  # capacity: how many replicas this cloud/region can hold


@dataclass
class RoutingConfig:
    policy: str = "round_robin"  # round_robin | least_loaded  (least_loaded needs I1)


@dataclass
class DeployConfig:
    name: str
    model: ModelConfig = field(default_factory=ModelConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    routing: RoutingConfig = field(default_factory=RoutingConfig)
    autoscaling: AutoscaleConfig = field(default_factory=AutoscaleConfig)
    clouds: list[CloudConfig] = field(default_factory=lambda: [CloudConfig("local", 4)])
    router_port: int = 8000
    replica_base_port: int = 8100


def parse_config(raw: dict) -> DeployConfig:
    """Turn a parsed YAML dict into a DeployConfig.

    TODO(T2): this is the naive version. A typo like `min_replica:` produces a
    cryptic TypeError, and nonsense like min_replicas > max_replicas is
    silently accepted. Make every problem raise ConfigError with a message
    that names the offending field and says how to fix it.
    """
    return DeployConfig(
        name=raw["name"],
        model=ModelConfig(**raw.get("model", {})),
        runtime=RuntimeConfig(**raw.get("runtime", {})),
        routing=RoutingConfig(**raw.get("routing", {})),
        autoscaling=AutoscaleConfig(**raw.get("autoscaling", {})),
        clouds=[CloudConfig(**c) for c in raw.get("clouds", [{"name": "local", "max_replicas": 4}])],
        router_port=raw.get("router_port", 8000),
        replica_base_port=raw.get("replica_base_port", 8100),
    )


def load_config(path: str | Path) -> DeployConfig:
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    return parse_config(raw)
