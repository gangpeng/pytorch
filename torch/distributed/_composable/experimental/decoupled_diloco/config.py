"""Configuration objects for Decoupled DiLoCo."""

from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
from dataclasses import dataclass, fields
from typing import Any


PROTOCOL_VERSION = 1
MAGIC = 0xD11C0C0
SUPPORTED_PAYLOAD_DTYPES = frozenset(
    ("float16", "bfloat16", "float32", "float64")
)
SUPPORTED_LEARNER_SYNC_BACKENDS = frozenset(("gloo",))


def _validate_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    return value


def _validate_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool")
    return value


def _validate_real(value: object, name: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    return value


def _validate_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    return value


def _validate_path(value: object, name: str) -> pathlib.Path:
    if not isinstance(value, (str, os.PathLike)):
        raise TypeError(f"{name} must be a path-like object")
    path = os.fspath(value)
    if not isinstance(path, str):
        raise TypeError(f"{name} must resolve to a string path")
    if not path.strip():
        raise ValueError(f"{name} must be non-empty")
    if path != path.strip():
        raise ValueError(f"{name} must not have surrounding whitespace")
    return pathlib.Path(path)


@dataclass(frozen=True)
class FragmentConfig:
    fragment_id: int
    sync_period_H: int
    stagger_offset_t: int
    overlap_tau: int
    param_names: tuple[str, ...]

    def __post_init__(self) -> None:
        fragment_id = _validate_int(self.fragment_id, "fragment_id")
        sync_period_H = _validate_int(self.sync_period_H, "sync_period_H")
        stagger_offset_t = _validate_int(self.stagger_offset_t, "stagger_offset_t")
        overlap_tau = _validate_int(self.overlap_tau, "overlap_tau")
        if fragment_id < 0:
            raise ValueError(f"fragment_id must be >= 0, got {self.fragment_id}")
        if sync_period_H <= 0:
            raise ValueError(f"sync_period_H must be > 0, got {self.sync_period_H}")
        if not (0 <= stagger_offset_t < sync_period_H):
            raise ValueError(
                f"stagger_offset_t must be in [0, sync_period_H); "
                f"got {self.stagger_offset_t} with H={self.sync_period_H}"
            )
        if overlap_tau <= 0 or overlap_tau > sync_period_H:
            raise ValueError(
                f"overlap_tau must be in (0, sync_period_H]; got {self.overlap_tau}"
            )
        if not isinstance(self.param_names, tuple):
            raise TypeError("FragmentConfig param_names must be a tuple")
        if not self.param_names:
            raise ValueError("FragmentConfig must own at least one parameter")
        if not all(isinstance(name, str) for name in self.param_names):
            raise TypeError("FragmentConfig param_names must contain strings")
        if any(not name.strip() for name in self.param_names):
            raise ValueError("FragmentConfig param_names must be non-empty")
        if any(name != name.strip() for name in self.param_names):
            raise ValueError(
                "FragmentConfig param_names must not have surrounding whitespace"
            )
        if len(set(self.param_names)) != len(self.param_names):
            raise ValueError("FragmentConfig param_names must be unique")

    def is_due(self, step: int) -> bool:
        step = _validate_int(step, "step")
        if step < 0:
            raise ValueError(f"step must be >= 0, got {step}")
        return step > 0 and (step % self.sync_period_H) == self.stagger_offset_t


@dataclass(frozen=True)
class DilocoConfig:
    num_learners_M: int
    quorum_K: int
    max_grace_window_s: float
    outer_lr: float
    outer_momentum: float
    use_rda: bool
    use_nesterov: bool
    heartbeat_interval_s: float
    learner_timeout_s: float
    fragments: tuple[FragmentConfig, ...]
    syncer_host: str
    syncer_port: int
    checkpoint_dir: pathlib.Path
    event_log_dir: pathlib.Path
    learner_sync_backend: str = "gloo"
    bootstrap_timeout_s: float = 300.0
    max_restarts_per_learner: int = 3
    payload_dtype: str = "float32"
    periodic_resync_interval_rounds: int = 0

    def __post_init__(self) -> None:
        num_learners_M = _validate_int(self.num_learners_M, "num_learners_M")
        quorum_K = _validate_int(self.quorum_K, "quorum_K")
        syncer_port = _validate_int(self.syncer_port, "syncer_port")
        max_restarts_per_learner = _validate_int(
            self.max_restarts_per_learner, "max_restarts_per_learner"
        )
        periodic_resync_interval_rounds = _validate_int(
            self.periodic_resync_interval_rounds,
            "periodic_resync_interval_rounds",
        )
        _validate_bool(self.use_rda, "use_rda")
        _validate_bool(self.use_nesterov, "use_nesterov")
        syncer_host = _validate_str(self.syncer_host, "syncer_host")
        learner_sync_backend = _validate_str(
            self.learner_sync_backend, "learner_sync_backend"
        )
        payload_dtype = _validate_str(self.payload_dtype, "payload_dtype")
        checkpoint_dir = _validate_path(self.checkpoint_dir, "checkpoint_dir")
        event_log_dir = _validate_path(self.event_log_dir, "event_log_dir")
        object.__setattr__(self, "checkpoint_dir", checkpoint_dir)
        object.__setattr__(self, "event_log_dir", event_log_dir)
        if num_learners_M <= 0:
            raise ValueError("num_learners_M must be > 0")
        if not (1 <= quorum_K <= num_learners_M):
            raise ValueError(
                f"quorum_K must be in [1, num_learners_M]; "
                f"got K={self.quorum_K}, M={self.num_learners_M}"
            )
        for field_name in (
            "max_grace_window_s",
            "outer_lr",
            "outer_momentum",
            "heartbeat_interval_s",
            "learner_timeout_s",
            "bootstrap_timeout_s",
        ):
            value = _validate_real(getattr(self, field_name), field_name)
            if not math.isfinite(value):
                raise ValueError(f"{field_name} must be finite, got {value}")
        if self.max_grace_window_s < 0:
            raise ValueError("max_grace_window_s must be >= 0")
        if self.outer_lr <= 0:
            raise ValueError("outer_lr must be > 0")
        if not (0 <= self.outer_momentum < 1):
            raise ValueError("outer_momentum must be in [0, 1)")
        if self.heartbeat_interval_s <= 0:
            raise ValueError("heartbeat_interval_s must be > 0")
        if self.learner_timeout_s <= self.heartbeat_interval_s:
            raise ValueError(
                "learner_timeout_s must be greater than heartbeat_interval_s"
            )
        if not syncer_host.strip():
            raise ValueError("syncer_host must be non-empty")
        if syncer_host != syncer_host.strip():
            raise ValueError("syncer_host must not have surrounding whitespace")
        if not learner_sync_backend.strip():
            raise ValueError("learner_sync_backend must be non-empty")
        if learner_sync_backend != learner_sync_backend.strip():
            raise ValueError(
                "learner_sync_backend must not have surrounding whitespace"
            )
        if not payload_dtype.strip():
            raise ValueError("payload_dtype must be non-empty")
        if payload_dtype != payload_dtype.strip():
            raise ValueError("payload_dtype must not have surrounding whitespace")
        if not (0 < syncer_port < 65536):
            raise ValueError(
                f"syncer_port must be in [1, 65535]; got {self.syncer_port}"
            )
        if self.bootstrap_timeout_s <= 0:
            raise ValueError("bootstrap_timeout_s must be > 0")
        if not isinstance(self.fragments, tuple):
            raise TypeError("fragments must be a tuple")
        if not self.fragments:
            raise ValueError("at least one fragment is required")
        if not all(isinstance(frag, FragmentConfig) for frag in self.fragments):
            raise TypeError("fragments must contain FragmentConfig values")
        ids = [f.fragment_id for f in self.fragments]
        if sorted(ids) != list(range(len(ids))):
            raise ValueError(
                f"fragment_ids must be a contiguous range [0, P); got {ids}"
            )
        seen: set[str] = set()
        for frag in self.fragments:
            for name in frag.param_names:
                if name in seen:
                    raise ValueError(
                        f"parameter {name!r} assigned to multiple fragments"
                    )
                seen.add(name)
        if max_restarts_per_learner < 0:
            raise ValueError("max_restarts_per_learner must be >= 0")
        if periodic_resync_interval_rounds < 0:
            raise ValueError("periodic_resync_interval_rounds must be >= 0")
        if learner_sync_backend not in SUPPORTED_LEARNER_SYNC_BACKENDS:
            raise ValueError(
                "learner_sync_backend must be one of "
                f"{sorted(SUPPORTED_LEARNER_SYNC_BACKENDS)}; "
                f"got {self.learner_sync_backend!r}"
            )
        if payload_dtype not in SUPPORTED_PAYLOAD_DTYPES:
            raise ValueError(
                f"payload_dtype must be one of {sorted(SUPPORTED_PAYLOAD_DTYPES)}; "
                f"got {self.payload_dtype!r}"
            )


def _to_log_value(value: Any) -> Any:
    if isinstance(value, pathlib.Path):
        return str(value)
    if isinstance(value, tuple):
        return [_to_log_value(v) for v in value]
    if isinstance(value, FragmentConfig):
        return {
            field.name: _to_log_value(getattr(value, field.name))
            for field in fields(value)
        }
    return value


def config_to_log_dict(config: DilocoConfig) -> dict[str, Any]:
    if not isinstance(config, DilocoConfig):
        raise TypeError("config must be a DilocoConfig")
    return {
        field.name: _to_log_value(getattr(config, field.name))
        for field in fields(config)
    }


def config_fingerprint(config: DilocoConfig) -> str:
    if not isinstance(config, DilocoConfig):
        raise TypeError("config must be a DilocoConfig")
    payload = json.dumps(
        config_to_log_dict(config),
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
