"""Heartbeat-based learner lifecycle FSM.

States: ALIVE -> SUSPECT -> DEAD. SUSPECT learners still count toward
quorum but the syncer no longer extends grace for them. DEAD learners
are excluded from rounds until a HELLO is observed; then they are
RESYNCED before being marked ALIVE again.

This module is intentionally side-effect free: callers drive
transitions and consume the resulting state. Thread-safe under a
single external lock; no internal locking.
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass, replace

from torch.distributed._composable.experimental.decoupled_diloco.quorum import (
    monotonic_now,
)


def _validate_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    return value


def _validate_real(value: object, name: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    return value


class LearnerState(enum.Enum):
    ALIVE = "ALIVE"
    SUSPECT = "SUSPECT"
    DEAD = "DEAD"


@dataclass
class LearnerStatus:
    learner_id: int
    state: LearnerState
    last_heartbeat: float
    last_round: int = 0
    last_tokens: int = 0
    last_steps: int = 0


class LifecycleTracker:
    """Per-learner status tracker driven by external heartbeats."""

    def __init__(
        self,
        num_learners: int,
        heartbeat_interval_s: float,
        learner_timeout_s: float,
        now_fn: "callable[[], float]" = monotonic_now,
    ) -> None:
        num_learners = _validate_int(num_learners, "num_learners")
        heartbeat_interval_s = _validate_real(
            heartbeat_interval_s, "heartbeat_interval_s"
        )
        learner_timeout_s = _validate_real(learner_timeout_s, "learner_timeout_s")
        if num_learners <= 0:
            raise ValueError("num_learners must be > 0")
        if not math.isfinite(heartbeat_interval_s) or heartbeat_interval_s <= 0:
            raise ValueError("heartbeat_interval_s must be finite and > 0")
        if not math.isfinite(learner_timeout_s):
            raise ValueError("learner_timeout_s must be finite")
        if learner_timeout_s <= heartbeat_interval_s:
            raise ValueError(
                "learner_timeout_s must be greater than heartbeat_interval_s"
            )
        if not callable(now_fn):
            raise TypeError("now_fn must be callable")
        self._heartbeat_s = heartbeat_interval_s
        self._timeout_s = learner_timeout_s
        self._now = now_fn
        # Suspect threshold = timeout; dead threshold = timeout + heartbeat.
        # I.e. one extra interval of grace before marking dead.
        self._suspect_after = learner_timeout_s
        self._dead_after = learner_timeout_s + heartbeat_interval_s
        now = self._now_monotonic()
        self._statuses: dict[int, LearnerStatus] = {
            i: LearnerStatus(
                learner_id=i,
                state=LearnerState.DEAD,
                last_heartbeat=now,
            )
            for i in range(num_learners)
        }

    def _now_monotonic(self) -> float:
        now = _validate_real(self._now(), "now_fn result")
        if not math.isfinite(now) or now < 0:
            raise ValueError("now_fn result must be finite and >= 0")
        return float(now)

    def _status(self, learner_id: int) -> LearnerStatus:
        learner_id = _validate_int(learner_id, "learner_id")
        try:
            return self._statuses[learner_id]
        except KeyError as e:
            raise ValueError(f"unknown learner_id {learner_id}") from e

    def on_hello(self, learner_id: int) -> bool:
        """Mark a learner as just-arrived. Returns True if it was DEAD
        (caller should issue a RESYNC)."""
        status = self._status(learner_id)
        was_dead = status.state == LearnerState.DEAD
        status.state = LearnerState.ALIVE
        status.last_heartbeat = self._now_monotonic()
        status.last_round = 0
        status.last_tokens = 0
        status.last_steps = 0
        return was_dead

    def on_heartbeat(
        self, learner_id: int, round_: int, tokens: int, steps: int
    ) -> tuple[LearnerState, LearnerState] | None:
        round_ = _validate_int(round_, "round")
        tokens = _validate_int(tokens, "tokens")
        steps = _validate_int(steps, "steps")
        if round_ < 0 or tokens < 0 or steps < 0:
            raise ValueError("round, tokens, and steps must be >= 0")
        status = self._status(learner_id)
        old = status.state
        if old == LearnerState.DEAD:
            return None
        status.state = LearnerState.ALIVE
        status.last_heartbeat = self._now_monotonic()
        status.last_round = round_
        status.last_tokens = tokens
        status.last_steps = steps
        if old == LearnerState.SUSPECT:
            return old, LearnerState.ALIVE
        return None

    def on_goodbye(self, learner_id: int) -> tuple[LearnerState, LearnerState] | None:
        status = self._status(learner_id)
        old = status.state
        if old == LearnerState.DEAD:
            return None
        status.state = LearnerState.DEAD
        status.last_heartbeat = self._now_monotonic()
        return old, LearnerState.DEAD

    def force_dead(self, learner_id: int) -> tuple[LearnerState, LearnerState] | None:
        status = self._status(learner_id)
        old = status.state
        if old == LearnerState.DEAD:
            return None
        status.state = LearnerState.DEAD
        status.last_heartbeat = self._now_monotonic()
        return old, LearnerState.DEAD

    def force_suspect(
        self, learner_id: int
    ) -> tuple[LearnerState, LearnerState] | None:
        status = self._status(learner_id)
        old = status.state
        if old != LearnerState.ALIVE:
            return None
        status.state = LearnerState.SUSPECT
        return old, LearnerState.SUSPECT

    def tick(self) -> list[tuple[int, LearnerState, LearnerState]]:
        """Re-evaluate state transitions based on time-since-heartbeat.

        Returns a list of (learner_id, old_state, new_state) tuples for
        every transition that fired during this tick.
        """
        now = self._now_monotonic()
        transitions: list[tuple[int, LearnerState, LearnerState]] = []
        for status in self._statuses.values():
            age = now - status.last_heartbeat
            old = status.state
            new = old
            if old == LearnerState.ALIVE and age >= self._suspect_after:
                new = LearnerState.SUSPECT
            elif old == LearnerState.SUSPECT and age >= self._dead_after:
                new = LearnerState.DEAD
            if new != old:
                status.state = new
                transitions.append((status.learner_id, old, new))
        return transitions

    def alive_ids(self) -> set[int]:
        return {s.learner_id for s in self._statuses.values()
                if s.state == LearnerState.ALIVE}

    def participating_ids(self) -> set[int]:
        """ALIVE + SUSPECT — both can still contribute deltas."""
        return {s.learner_id for s in self._statuses.values()
                if s.state in (LearnerState.ALIVE, LearnerState.SUSPECT)}

    def state(self, learner_id: int) -> LearnerState:
        return self._status(learner_id).state

    def snapshot(self) -> dict[int, LearnerStatus]:
        return {i: replace(s) for i, s in self._statuses.items()}

    def _validated_snapshot(
        self, snapshot: object
    ) -> dict[int, LearnerStatus]:
        if not isinstance(snapshot, dict):
            raise TypeError("lifecycle checkpoint snapshot must be a dict")
        checkpoint_ids: set[int] = set()
        for learner_id in snapshot:
            checkpoint_ids.add(
                _validate_int(learner_id, "lifecycle checkpoint learner_id")
            )
        if checkpoint_ids != set(self._statuses):
            raise ValueError(
                "lifecycle checkpoint learner ids do not match: "
                f"checkpoint={sorted(checkpoint_ids)}, "
                f"tracker={sorted(self._statuses)}"
            )
        restored: dict[int, LearnerStatus] = {}
        for learner_id, status in snapshot.items():
            if not isinstance(status, LearnerStatus):
                raise TypeError("lifecycle checkpoint values must be LearnerStatus")
            _validate_int(status.learner_id, "lifecycle checkpoint learner_id")
            _validate_int(status.last_round, "lifecycle checkpoint last_round")
            _validate_int(status.last_tokens, "lifecycle checkpoint last_tokens")
            _validate_int(status.last_steps, "lifecycle checkpoint last_steps")
            if status.learner_id != learner_id:
                raise ValueError(
                    f"checkpoint key {learner_id} does not match "
                    f"status learner_id {status.learner_id}"
                )
            if not isinstance(status.state, LearnerState):
                raise TypeError("lifecycle checkpoint state must be LearnerState")
            last_heartbeat = _validate_real(
                status.last_heartbeat, "lifecycle checkpoint last_heartbeat"
            )
            if not math.isfinite(last_heartbeat) or last_heartbeat < 0:
                raise ValueError(
                    "lifecycle checkpoint last_heartbeat must be finite and >= 0"
                )
            if (
                status.last_round < 0
                or status.last_tokens < 0
                or status.last_steps < 0
            ):
                raise ValueError(
                    "lifecycle checkpoint round, tokens, and steps must be >= 0"
                )
            restored[learner_id] = replace(status)
        return restored

    def _restore_validated_snapshot(
        self, restored: dict[int, LearnerStatus]
    ) -> None:
        self._statuses = restored

    def load_snapshot(self, snapshot: object) -> None:
        self._restore_validated_snapshot(self._validated_snapshot(snapshot))
