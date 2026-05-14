"""Process registry for Decoupled DiLoCo single-node rendezvous."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


def _validate_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    return value


def _validate_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    return value


def _env_str(env: Mapping[str, object], key: str) -> str:
    if not isinstance(env, Mapping):
        raise TypeError("env must be a Mapping")
    try:
        value = env[key]
    except KeyError as e:
        raise KeyError(f"missing required environment variable {key}") from e
    return _validate_str(value, key)


def _env_int(env: Mapping[str, object], key: str) -> int:
    raw = _env_str(env, key)
    if not raw.strip():
        raise ValueError(f"{key} must be non-empty")
    if raw != raw.strip():
        raise ValueError(f"{key} must not have surrounding whitespace")
    try:
        return int(raw)
    except ValueError as e:
        raise ValueError(f"{key} must be an int; got {raw!r}") from e


@dataclass(frozen=True)
class BootstrapContext:
    registry: "ProcessRegistry"
    role: str
    world_rank: int
    syncer_host: str
    syncer_port: int
    learner_id: int | None = None


@dataclass(frozen=True)
class ProcessRegistry:
    """Static rank mapping for [syncer, learner_0, ..., learner_M-1]."""

    num_learners: int
    syncer_rank: int = 0

    def __post_init__(self) -> None:
        num_learners = _validate_int(self.num_learners, "num_learners")
        syncer_rank = _validate_int(self.syncer_rank, "syncer_rank")
        if num_learners <= 0:
            raise ValueError("num_learners must be > 0")
        if syncer_rank < 0:
            raise ValueError("syncer_rank must be >= 0")
        if syncer_rank > num_learners:
            raise ValueError(
                f"syncer_rank must be in [0, {num_learners}]; got {syncer_rank}"
            )

    @property
    def world_size(self) -> int:
        return self.num_learners + 1

    def rank_for_learner(self, learner_id: int) -> int:
        learner_id = self._validate_learner_id(learner_id)
        rank = learner_id
        if rank >= self.syncer_rank:
            rank += 1
        return rank

    def learner_for_rank(self, rank: int) -> int | None:
        rank = _validate_int(rank, "rank")
        if rank < 0 or rank >= self.world_size:
            raise ValueError(f"rank must be in [0, {self.world_size}); got {rank}")
        if rank == self.syncer_rank:
            return None
        learner_id = rank
        if rank > self.syncer_rank:
            learner_id -= 1
        return learner_id

    def learner_ranks(self) -> dict[int, int]:
        return {
            learner_id: self.rank_for_learner(learner_id)
            for learner_id in range(self.num_learners)
        }

    def syncer_env(self) -> dict[str, str]:
        return {
            "DILOCO_NUM_LEARNERS": str(self.num_learners),
            "DILOCO_WORLD_RANK": str(self.syncer_rank),
            "DILOCO_WORLD_SIZE": str(self.world_size),
            "DILOCO_SYNCER_RANK": str(self.syncer_rank),
            "DILOCO_ROLE": "syncer",
        }

    def learner_env(self, learner_id: int) -> dict[str, str]:
        learner_id = self._validate_learner_id(learner_id)
        return {
            "LEARNER_ID": str(learner_id),
            "DILOCO_LEARNER_ID": str(learner_id),
            "DILOCO_NUM_LEARNERS": str(self.num_learners),
            "DILOCO_WORLD_RANK": str(self.rank_for_learner(learner_id)),
            "DILOCO_WORLD_SIZE": str(self.world_size),
            "DILOCO_SYNCER_RANK": str(self.syncer_rank),
            "DILOCO_ROLE": "learner",
        }

    def rendezvous_env(self, syncer_host: str, syncer_port: int) -> dict[str, str]:
        syncer_host = _validate_str(syncer_host, "syncer_host")
        syncer_port = _validate_int(syncer_port, "syncer_port")
        if not syncer_host.strip():
            raise ValueError("syncer_host must be non-empty")
        if syncer_host != syncer_host.strip():
            raise ValueError("syncer_host must not have surrounding whitespace")
        if not (0 < syncer_port < 65536):
            raise ValueError(f"syncer_port must be in [1, 65535]; got {syncer_port}")
        return {
            "DILOCO_SYNCER_HOST": syncer_host,
            "DILOCO_SYNCER_PORT": str(syncer_port),
        }

    @classmethod
    def from_env(cls, env: Mapping[str, object]) -> "ProcessRegistry":
        registry = cls(
            num_learners=_env_int(env, "DILOCO_NUM_LEARNERS"),
            syncer_rank=_env_int(env, "DILOCO_SYNCER_RANK"),
        )
        world_size = _env_int(env, "DILOCO_WORLD_SIZE")
        if world_size != registry.world_size:
            raise ValueError(
                f"DILOCO_WORLD_SIZE must be {registry.world_size}; got {world_size}"
            )
        return registry

    def world_rank_from_env(self, env: Mapping[str, object]) -> int:
        world_rank = _env_int(env, "DILOCO_WORLD_RANK")
        if not (0 <= world_rank < self.world_size):
            raise ValueError(
                f"DILOCO_WORLD_RANK must be in [0, {self.world_size}); "
                f"got {world_rank}"
            )
        return world_rank

    def role_from_env(self, env: Mapping[str, object]) -> str:
        role = _env_str(env, "DILOCO_ROLE")
        if not role.strip():
            raise ValueError("DILOCO_ROLE must be non-empty")
        if role != role.strip():
            raise ValueError("DILOCO_ROLE must not have surrounding whitespace")
        if role not in ("syncer", "learner"):
            raise ValueError(f"DILOCO_ROLE must be 'syncer' or 'learner'; got {role!r}")
        return role

    def learner_id_from_env(self, env: Mapping[str, object]) -> int:
        learner_id = _env_int(env, "LEARNER_ID")
        diloco_learner_id = _env_int(env, "DILOCO_LEARNER_ID")
        if learner_id != diloco_learner_id:
            raise ValueError(
                "LEARNER_ID and DILOCO_LEARNER_ID must match; "
                f"got {learner_id} and {diloco_learner_id}"
            )
        return self._validate_learner_id(learner_id)

    def rendezvous_from_env(self, env: Mapping[str, object]) -> tuple[str, int]:
        syncer_host = _env_str(env, "DILOCO_SYNCER_HOST")
        syncer_port = _env_int(env, "DILOCO_SYNCER_PORT")
        self.rendezvous_env(syncer_host, syncer_port)
        return syncer_host, syncer_port

    @classmethod
    def parse_bootstrap_env(cls, env: Mapping[str, object]) -> BootstrapContext:
        registry = cls.from_env(env)
        role = registry.role_from_env(env)
        world_rank = registry.world_rank_from_env(env)
        syncer_host, syncer_port = registry.rendezvous_from_env(env)
        learner_id: int | None = None
        if role == "syncer":
            if world_rank != registry.syncer_rank:
                raise ValueError(
                    "syncer DILOCO_WORLD_RANK must match DILOCO_SYNCER_RANK; "
                    f"got {world_rank} and {registry.syncer_rank}"
                )
        else:
            learner_id = registry.learner_id_from_env(env)
            expected_rank = registry.rank_for_learner(learner_id)
            if world_rank != expected_rank:
                raise ValueError(
                    "learner DILOCO_WORLD_RANK must match LEARNER_ID mapping; "
                    f"got rank {world_rank}, expected {expected_rank}"
                )
        return BootstrapContext(
            registry=registry,
            role=role,
            world_rank=world_rank,
            syncer_host=syncer_host,
            syncer_port=syncer_port,
            learner_id=learner_id,
        )

    def _validate_learner_id(self, learner_id: int) -> int:
        learner_id = _validate_int(learner_id, "learner_id")
        if not (0 <= learner_id < self.num_learners):
            raise ValueError(
                f"learner_id must be in [0, {self.num_learners}); got {learner_id}"
            )
        return learner_id
