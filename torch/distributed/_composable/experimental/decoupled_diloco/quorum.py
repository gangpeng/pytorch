"""Quorum and adaptive grace-window policy.

Tracks per-learner step-time via EWMA from message timestamps and
computes the grace window from available slack:
  xi_slack = tau * xi_step - (xi_quorum + xi_sync)
  grace_s  = clamp(xi_slack, 0, max_grace_window_s)
"""

from __future__ import annotations

import math
import time


def _validate_real(value: object, name: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    return value


def _validate_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    return value


def _validate_learner_id(value: object, name: str = "learner_id") -> int:
    learner_id = _validate_int(value, name)
    if learner_id < 0:
        raise ValueError(f"{name} must be >= 0, got {learner_id}")
    return learner_id


class StepTimeEWMA:
    """Per-learner exponentially-weighted moving average of step time.

    Learners report cumulative step counters. Update on each observation
    by differencing the counter and timestamp against the learner's
    previous observation.
    """

    def __init__(self, alpha: float = 0.2) -> None:
        alpha = _validate_real(alpha, "alpha")
        if not (0 < alpha <= 1):
            raise ValueError("alpha must be in (0, 1]")
        self._alpha = alpha
        self._last_ts: dict[int, float] = {}
        self._last_steps: dict[int, int] = {}
        self._ewma: dict[int, float] = {}

    def observe(self, learner_id: int, monotonic_ts: float, steps: int) -> None:
        learner_id = _validate_learner_id(learner_id)
        monotonic_ts = _validate_real(monotonic_ts, "monotonic_ts")
        steps = _validate_int(steps, "steps")
        if steps < 0:
            raise ValueError("steps must be >= 0")
        if monotonic_ts < 0:
            raise ValueError("monotonic_ts must be >= 0")
        if not math.isfinite(monotonic_ts):
            return
        prev = self._last_ts.get(learner_id)
        prev_steps = self._last_steps.get(learner_id)
        if prev is None:
            self._last_ts[learner_id] = monotonic_ts
            self._last_steps[learner_id] = steps
            return

        if prev_steps is None:
            self._last_ts[learner_id] = monotonic_ts
            self._last_steps[learner_id] = steps
            self._ewma.pop(learner_id, None)
            return
        if steps < prev_steps:
            if monotonic_ts <= prev:
                return
            self._last_ts[learner_id] = monotonic_ts
            self._last_steps[learner_id] = steps
            self._ewma.pop(learner_id, None)
            return
        step_delta = steps - prev_steps
        if step_delta <= 0:
            return

        dt = (monotonic_ts - prev) / step_delta
        if dt <= 0 or not math.isfinite(dt):
            return
        self._last_ts[learner_id] = monotonic_ts
        self._last_steps[learner_id] = steps
        cur = self._ewma.get(learner_id)
        if cur is None:
            self._ewma[learner_id] = dt
        else:
            self._ewma[learner_id] = self._alpha * dt + (1 - self._alpha) * cur

    def forget(self, learner_id: int) -> None:
        learner_id = _validate_learner_id(learner_id)
        self._last_ts.pop(learner_id, None)
        self._last_steps.pop(learner_id, None)
        self._ewma.pop(learner_id, None)

    def median(self, alive_ids: set[int]) -> float | None:
        if not isinstance(alive_ids, set):
            raise TypeError("alive_ids must be a set")
        for learner_id in alive_ids:
            _validate_learner_id(learner_id, "alive learner_id")
        vals = [self._ewma[i] for i in alive_ids if i in self._ewma]
        if not vals:
            return None
        vals.sort()
        n = len(vals)
        if n % 2 == 1:
            return vals[n // 2]
        return 0.5 * (vals[n // 2 - 1] + vals[n // 2])


class SyncTimeEWMA:
    """Global EWMA of observed sync (commit + broadcast) wall time."""

    def __init__(self, alpha: float = 0.3, initial: float = 0.0) -> None:
        alpha = _validate_real(alpha, "alpha")
        initial = _validate_real(initial, "initial")
        if not (0 < alpha <= 1):
            raise ValueError("alpha must be in (0, 1]")
        if initial < 0 or not math.isfinite(initial):
            raise ValueError("initial must be finite and >= 0")
        self._alpha = alpha
        self._value = initial

    def observe(self, dt: float) -> None:
        dt = _validate_real(dt, "dt")
        if dt < 0 or not math.isfinite(dt):
            return
        if self._value == 0.0:
            self._value = dt
        else:
            self._value = self._alpha * dt + (1 - self._alpha) * self._value

    @property
    def value(self) -> float:
        return self._value


def compute_grace_s(
    *,
    overlap_tau: int,
    step_time_median: float | None,
    quorum_elapsed_s: float,
    sync_time_estimate_s: float,
    max_grace_window_s: float,
) -> float:
    """Compute grace window per the paper's formula.

    Returns 0 if step_time_median is unknown (cold start).
    """
    overlap_tau = _validate_int(overlap_tau, "overlap_tau")
    if overlap_tau <= 0:
        raise ValueError(f"overlap_tau must be > 0, got {overlap_tau}")
    if step_time_median is not None:
        step_time_median = _validate_real(step_time_median, "step_time_median")
    quorum_elapsed_s = _validate_real(quorum_elapsed_s, "quorum_elapsed_s")
    sync_time_estimate_s = _validate_real(
        sync_time_estimate_s, "sync_time_estimate_s"
    )
    max_grace_window_s = _validate_real(max_grace_window_s, "max_grace_window_s")
    if (
        step_time_median is None
        or step_time_median <= 0
        or quorum_elapsed_s < 0
        or sync_time_estimate_s < 0
        or max_grace_window_s <= 0
        or not math.isfinite(step_time_median)
        or not math.isfinite(quorum_elapsed_s)
        or not math.isfinite(sync_time_estimate_s)
        or not math.isfinite(max_grace_window_s)
    ):
        return 0.0
    slack = overlap_tau * step_time_median - (quorum_elapsed_s + sync_time_estimate_s)
    if slack <= 0:
        return 0.0
    return min(slack, max_grace_window_s)


def monotonic_now() -> float:
    """All wall-clock-sensitive logic uses monotonic time, by invariant F9."""
    return time.monotonic()
