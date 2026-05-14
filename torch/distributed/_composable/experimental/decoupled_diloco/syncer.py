"""Central Syncer.

A single process that:
- Collects FRAGMENT_DELTA messages from learners over the
  LEARNER_SYNC_PG (Gloo TCP).
- Folds them into per-fragment streaming aggregators (token-weighted
  mean or RDA).
- Once K deltas land (plus optional grace), applies a Nesterov SGD
  outer step to the global fragment parameters.
- Broadcasts the updated fragment back to alive learners via
  point-to-point sends.
- Tracks learner lifecycle via heartbeats; issues RESYNCs to
  returning learners.

The syncer is the single point of authority for the global parameter
state. Learners only ever derive deltas against the most recent
broadcast they received.
"""

from __future__ import annotations

import enum
import logging
import math
import pathlib
import threading
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field, replace

import torch
import torch.distributed as dist

from torch.distributed._composable.experimental.decoupled_diloco.checkpoint import (
    load_syncer,
    save_syncer,
)
from torch.distributed._composable.experimental.decoupled_diloco.comm import (
    Codec,
    CorruptMessageError,
    Header,
    IdentityCodec,
    LearnerCommTimeout,
    MsgType,
    VersionMismatchError,
    dtype_code,
    recv_msg,
    send_msg,
    validate_encoded_payload,
)
from torch.distributed._composable.experimental.decoupled_diloco.config import (
    DilocoConfig,
    config_fingerprint,
    config_to_log_dict,
)
from torch.distributed._composable.experimental.decoupled_diloco.event_log import (
    EventLog,
)
from torch.distributed._composable.experimental.decoupled_diloco.faults import (
    LearnerStatus,
    LearnerState,
    LifecycleTracker,
)
from torch.distributed._composable.experimental.decoupled_diloco.quorum import (
    StepTimeEWMA,
    SyncTimeEWMA,
    compute_grace_s,
    monotonic_now,
)
from torch.distributed._composable.experimental.decoupled_diloco.rda import (
    StreamingMeanAggregator,
    StreamingRDAAggregator,
    token_weight,
)
from torch.distributed._composable.experimental.decoupled_diloco.registry import (
    ProcessRegistry,
)


_log = logging.getLogger(__name__)
_PROTOCOL_ERROR_THRESHOLD = 3


def _validate_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    return value


def _validate_real(value: object, name: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    return value


def _validate_name(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not value.strip():
        raise ValueError(f"{name} must be non-empty")
    if value != value.strip():
        raise ValueError(f"{name} must not have surrounding whitespace")
    return value


class AggregatorState(enum.Enum):
    IDLE = "IDLE"
    COLLECTING = "COLLECTING"
    COMMITTING = "COMMITTING"
    BROADCASTING = "BROADCASTING"


@dataclass
class FragmentSpec:
    fragment_id: int
    numel: int
    dtype: torch.dtype
    overlap_tau: int

    def __post_init__(self) -> None:
        fragment_id = _validate_int(self.fragment_id, "fragment_id")
        numel = _validate_int(self.numel, "numel")
        overlap_tau = _validate_int(self.overlap_tau, "overlap_tau")
        if not isinstance(self.dtype, torch.dtype):
            raise TypeError("dtype must be a torch.dtype")
        if not self.dtype.is_floating_point:
            raise ValueError(f"dtype must be floating point, got {self.dtype}")
        if fragment_id < 0:
            raise ValueError(f"fragment_id must be >= 0, got {fragment_id}")
        if numel <= 0:
            raise ValueError(f"numel must be > 0, got {numel}")
        if overlap_tau <= 0:
            raise ValueError(f"overlap_tau must be > 0, got {overlap_tau}")


@dataclass
class _Round:
    state: AggregatorState = AggregatorState.IDLE
    round_id: int = 0
    aggregator: object | None = None  # StreamingMean or StreamingRDA
    expected_participants: set[int] | None = None
    observed: set[int] = field(default_factory=set)
    committed: set[int] = field(default_factory=set)
    weights: dict[int, float] = field(default_factory=dict)
    start_monotonic: float = 0.0
    grace_deadline: float | None = None
    quorum_reached_at: float | None = None
    grace_s: float = 0.0
    fold_time_s: float = 0.0
    collection_started_at: float | None = None


def _new_aggregator(use_rda: bool, spec: FragmentSpec, device: torch.device):
    if use_rda:
        return StreamingRDAAggregator(spec.numel, spec.dtype, device)
    return StreamingMeanAggregator(spec.numel, spec.dtype, device)


def _validate_learner_ranks(
    num_learners: int,
    syncer_rank: int,
    learner_ranks: dict[int, int],
) -> None:
    num_learners = _validate_int(num_learners, "num_learners")
    syncer_rank = _validate_int(syncer_rank, "syncer_rank")
    if not isinstance(learner_ranks, dict):
        raise TypeError("learner_ranks must be a dict")
    for learner_id, rank in learner_ranks.items():
        _validate_int(learner_id, "learner_id")
        _validate_int(rank, "learner rank")
    expected_ranks = ProcessRegistry(num_learners, syncer_rank).learner_ranks()
    expected = set(range(num_learners))
    actual = set(learner_ranks)
    if actual != expected:
        raise ValueError(
            "learner_ranks must contain exactly one entry per learner: "
            f"expected={sorted(expected)}, got={sorted(actual)}"
        )
    if syncer_rank < 0:
        raise ValueError(f"syncer_rank must be >= 0, got {syncer_rank}")
    ranks = list(learner_ranks.values())
    if any(rank < 0 for rank in ranks):
        raise ValueError(f"learner ranks must be >= 0, got {ranks}")
    if len(set(ranks)) != len(ranks):
        raise ValueError(f"learner ranks must be unique, got {ranks}")
    if syncer_rank in ranks:
        raise ValueError(
            f"syncer_rank {syncer_rank} must not also be a learner rank"
        )
    if learner_ranks != expected_ranks:
        raise ValueError(
            "learner_ranks must match ProcessRegistry mapping: "
            f"expected={expected_ranks}, got={learner_ranks}"
        )


class FragmentAggregator:
    """Per-fragment state machine + streaming aggregator.

    All public methods are thread-safe under a single internal lock.
    The state machine is documented in the design doc, section 5.4.3.
    """

    def __init__(
        self,
        spec: FragmentSpec,
        global_theta: torch.Tensor,
        config: DilocoConfig,
        device: torch.device,
        event_log: EventLog | None = None,
    ) -> None:
        if not isinstance(spec, FragmentSpec):
            raise TypeError("spec must be a FragmentSpec")
        if not isinstance(global_theta, torch.Tensor):
            raise TypeError("global_theta must be a Tensor")
        if not isinstance(config, DilocoConfig):
            raise TypeError("config must be a DilocoConfig")
        if not isinstance(device, torch.device):
            raise TypeError("device must be a torch.device")
        if event_log is not None and (
            not hasattr(event_log, "log") or not callable(event_log.log)
        ):
            raise TypeError("event_log must provide a callable log method")
        if global_theta.shape != (spec.numel,):
            raise ValueError(
                f"global_theta must be 1D of length numel={spec.numel}; "
                f"got shape {tuple(global_theta.shape)}"
            )
        if not global_theta.dtype.is_floating_point:
            raise ValueError(
                f"global_theta must be floating point, got {global_theta.dtype}"
            )
        if global_theta.dtype != spec.dtype:
            raise ValueError(
                f"global_theta dtype {global_theta.dtype} != fragment dtype "
                f"{spec.dtype}"
            )
        if not torch.isfinite(global_theta).all().item():
            raise ValueError("global_theta must contain only finite values")
        self._spec = spec
        self._cfg = config
        self._device = device
        self._evt = event_log
        self._global_theta = global_theta.to(device)
        # Nesterov momentum buffer for outer SGD.
        self._momentum = torch.zeros_like(self._global_theta)
        self._round = _Round()
        self._last_round_timing: dict[str, float] = {}
        self._lock = threading.Lock()
        self._start_round(0)

    @property
    def fragment_id(self) -> int:
        return self._spec.fragment_id

    @property
    def numel(self) -> int:
        return self._spec.numel

    @property
    def dtype(self) -> torch.dtype:
        return self._spec.dtype

    @property
    def round_id(self) -> int:
        with self._lock:
            return self._round.round_id

    def snapshot_global(self) -> torch.Tensor:
        """Return a CPU copy of the current global parameters."""
        with self._lock:
            return self._global_theta.detach().to("cpu", copy=True)

    def snapshot_global_with_round(self) -> tuple[torch.Tensor, int]:
        """Return a CPU copy of global parameters and their canonical round."""
        with self._lock:
            return (
                self._global_theta.detach().to("cpu", copy=True),
                self._round.round_id,
            )

    def restore_global(self, values: torch.Tensor) -> None:
        """Overwrite global parameters (for checkpoint restore)."""
        if not isinstance(values, torch.Tensor):
            raise TypeError("global_theta must be a Tensor")
        if values.dim() != 1:
            raise ValueError(f"global_theta must be 1D; got dim={values.dim()}")
        if values.numel() != self._spec.numel:
            raise ValueError(
                f"global_theta numel {values.numel()} != fragment numel "
                f"{self._spec.numel}"
            )
        if not values.dtype.is_floating_point:
            raise ValueError(f"global_theta must be floating point, got {values.dtype}")
        if values.dtype != self._spec.dtype:
            raise ValueError(
                f"global_theta dtype {values.dtype} != fragment dtype "
                f"{self._spec.dtype}"
            )
        if not torch.isfinite(values).all().item():
            raise ValueError("global_theta must contain only finite values")
        with self._lock:
            self._global_theta.copy_(
                values.reshape(-1).to(self._device, dtype=self._spec.dtype)
            )
            self._momentum.zero_()

    def state_dict(self) -> dict[str, object]:
        """Return a CPU checkpoint state for this fragment."""
        with self._lock:
            return {
                "fragment_id": self._spec.fragment_id,
                "round_id": self._round.round_id,
                "global_theta": self._global_theta.detach().to("cpu", copy=True),
                "momentum": self._momentum.detach().to("cpu", copy=True),
            }

    def load_state_dict(self, state: dict[str, object]) -> None:
        """Restore global theta, momentum, and next round counter."""
        global_theta, momentum, round_id = self._validated_state_dict(state)
        self._restore_validated_state(global_theta, momentum, round_id)

    def _validated_state_dict(
        self, state: dict[str, object]
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        if not isinstance(state, dict):
            raise TypeError("checkpoint fragment state must be a dict")
        required = {"fragment_id", "round_id", "global_theta", "momentum"}
        missing = required.difference(state)
        if missing:
            raise ValueError(
                f"checkpoint fragment state missing fields: {sorted(missing)}"
            )
        fragment_id = _validate_int(state["fragment_id"], "checkpoint fragment_id")
        if fragment_id != self._spec.fragment_id:
            raise ValueError(
                f"checkpoint fragment_id={fragment_id} does not match "
                f"aggregator fragment_id={self._spec.fragment_id}"
            )
        global_theta = state["global_theta"]
        momentum = state["momentum"]
        if not isinstance(global_theta, torch.Tensor):
            raise TypeError("checkpoint global_theta must be a Tensor")
        if not isinstance(momentum, torch.Tensor):
            raise TypeError("checkpoint momentum must be a Tensor")
        if global_theta.dim() != 1:
            raise ValueError(
                f"checkpoint global_theta must be 1D; got dim={global_theta.dim()}"
            )
        if momentum.dim() != 1:
            raise ValueError(f"checkpoint momentum must be 1D; got dim={momentum.dim()}")
        if global_theta.numel() != self._spec.numel:
            raise ValueError(
                f"checkpoint global_theta numel {global_theta.numel()} != "
                f"fragment numel {self._spec.numel}"
            )
        if momentum.numel() != self._spec.numel:
            raise ValueError(
                f"checkpoint momentum numel {momentum.numel()} != "
                f"fragment numel {self._spec.numel}"
            )
        if not global_theta.dtype.is_floating_point:
            raise ValueError(
                "checkpoint global_theta must be floating point, "
                f"got {global_theta.dtype}"
            )
        if not momentum.dtype.is_floating_point:
            raise ValueError(
                f"checkpoint momentum must be floating point, got {momentum.dtype}"
            )
        if global_theta.dtype != self._spec.dtype:
            raise ValueError(
                f"checkpoint global_theta dtype {global_theta.dtype} != "
                f"fragment dtype {self._spec.dtype}"
            )
        if momentum.dtype != self._spec.dtype:
            raise ValueError(
                f"checkpoint momentum dtype {momentum.dtype} != "
                f"fragment dtype {self._spec.dtype}"
            )
        if not torch.isfinite(global_theta).all().item():
            raise ValueError("checkpoint global_theta must contain only finite values")
        if not torch.isfinite(momentum).all().item():
            raise ValueError("checkpoint momentum must contain only finite values")
        round_id = _validate_int(state["round_id"], "checkpoint round_id")
        if round_id < 0:
            raise ValueError(f"checkpoint round_id must be >= 0, got {round_id}")
        return global_theta, momentum, round_id

    def _restore_validated_state(
        self, global_theta: torch.Tensor, momentum: torch.Tensor, round_id: int
    ) -> None:
        with self._lock:
            self._global_theta.copy_(
                global_theta.reshape(-1).to(self._device, dtype=self._spec.dtype)
            )
            self._momentum.copy_(
                momentum.reshape(-1).to(self._device, dtype=self._spec.dtype)
            )
            self._start_round(round_id)

    def _start_round(self, round_id: int) -> None:
        self._round = _Round(
            state=AggregatorState.COLLECTING,
            round_id=round_id,
            aggregator=_new_aggregator(self._cfg.use_rda, self._spec, self._device),
            start_monotonic=monotonic_now(),
        )

    def on_delta(
        self,
        learner_id: int,
        round_id: int,
        tokens: int,
        steps: int,
        payload: torch.Tensor,
    ) -> str:
        """Fold a single learner delta. Returns a short status string.

        Possible returns:
          - 'accepted'        : delta folded in
          - 'duplicate'       : learner already contributed this round
          - 'stale'           : round_id < current
          - 'future'          : round_id > current (we are not yet caught up)
          - 'wrong_state'     : aggregator is COMMITTING/BROADCASTING
          - 'zero_weight'     : token_weight evaluated to 0
        """
        learner_id = _validate_int(learner_id, "learner_id")
        round_id = _validate_int(round_id, "round_id")
        if learner_id < 0:
            raise ValueError(f"learner_id must be >= 0, got {learner_id}")
        if round_id < 0:
            raise ValueError(f"round_id must be >= 0, got {round_id}")
        with self._lock:
            r = self._round
            if round_id < r.round_id:
                return "stale"
            if round_id > r.round_id:
                return "future"
            if r.state != AggregatorState.COLLECTING:
                return "wrong_state"
            if learner_id in r.observed:
                return "duplicate"
            if not isinstance(payload, torch.Tensor):
                raise TypeError("payload must be a Tensor")
            if payload.dim() != 1:
                raise ValueError(f"payload must be 1D; got dim={payload.dim()}")
            if payload.numel() != self._spec.numel:
                raise ValueError(
                    f"payload numel {payload.numel()} != fragment numel "
                    f"{self._spec.numel}"
                )
            if not payload.dtype.is_floating_point:
                raise ValueError(f"payload must be floating point, got {payload.dtype}")
            if payload.dtype != self._spec.dtype:
                raise ValueError(
                    f"payload dtype {payload.dtype} != fragment dtype "
                    f"{self._spec.dtype}"
                )
            if not torch.isfinite(payload).all().item():
                raise ValueError("payload must contain only finite values")
            w = token_weight(tokens, steps)
            if r.collection_started_at is None:
                r.collection_started_at = monotonic_now()
            r.observed.add(learner_id)
            if w == 0.0:
                return "zero_weight"
            # Move to the syncer device without changing fragment dtype.
            if payload.device != self._device:
                payload = payload.to(device=self._device)
            fold_t0 = monotonic_now()
            r.aggregator.add(payload, w)  # type: ignore[union-attr]
            r.fold_time_s += monotonic_now() - fold_t0
            r.committed.add(learner_id)
            r.weights[learner_id] = w
            return "accepted"

    def maybe_quorum_reached(self, quorum_k: int) -> bool:
        """Return True if K is met *now* and quorum_reached_at is unset."""
        quorum_k = _validate_int(quorum_k, "quorum_k")
        if quorum_k <= 0:
            raise ValueError(f"quorum_k must be > 0, got {quorum_k}")
        with self._lock:
            r = self._round
            if (r.state == AggregatorState.COLLECTING
                    and len(r.committed) >= quorum_k
                    and r.quorum_reached_at is None):
                r.quorum_reached_at = monotonic_now()
                return True
            return False

    def set_grace_deadline(self, deadline_monotonic: float, grace_s: float) -> None:
        deadline_monotonic = _validate_real(deadline_monotonic, "deadline_monotonic")
        grace_s = _validate_real(grace_s, "grace_s")
        if deadline_monotonic < 0 or not math.isfinite(deadline_monotonic):
            raise ValueError("deadline_monotonic must be finite and >= 0")
        if grace_s < 0 or not math.isfinite(grace_s):
            raise ValueError("grace_s must be finite and >= 0")
        with self._lock:
            self._round.grace_deadline = deadline_monotonic
            self._round.grace_s = grace_s

    def time_since_round_start(self) -> float:
        with self._lock:
            return monotonic_now() - self._round.start_monotonic

    def round_weights(self) -> dict[int, float]:
        with self._lock:
            return dict(self._round.weights)

    def round_committed_ids(self) -> set[int]:
        with self._lock:
            return set(self._round.committed)

    def ensure_expected_participants(self, participant_ids: set[int]) -> None:
        if not isinstance(participant_ids, set):
            raise TypeError("participant_ids must be a set")
        for learner_id in participant_ids:
            learner_id = _validate_int(learner_id, "participant learner_id")
            if learner_id < 0:
                raise ValueError(
                    f"participant learner_id must be >= 0, got {learner_id}"
                )
        with self._lock:
            if self._round.expected_participants is None:
                self._round.expected_participants = set(participant_ids)

    def round_expected_participants(self) -> set[int] | None:
        with self._lock:
            if self._round.expected_participants is None:
                return None
            return set(self._round.expected_participants)

    def round_observed_ids(self) -> set[int]:
        with self._lock:
            return set(self._round.observed)

    def collection_elapsed_s(self) -> float | None:
        with self._lock:
            started_at = self._round.collection_started_at
        if started_at is None:
            return None
        return monotonic_now() - started_at

    def round_grace_s(self) -> float:
        with self._lock:
            return self._round.grace_s

    def last_round_timing(self) -> dict[str, float]:
        with self._lock:
            return dict(self._last_round_timing)

    def round_state(self) -> tuple[AggregatorState, int, int, float | None]:
        with self._lock:
            r = self._round
            return r.state, r.round_id, len(r.committed), r.grace_deadline

    def commit_and_advance(self) -> tuple[torch.Tensor, int, int, list[int]]:
        """Aggregate, apply outer Nesterov step, advance to next round.

        Returns (new_global_theta_cpu_view, committed_round_id,
        committed_count, committed_ids).
        """
        with self._lock:
            r = self._round
            if r.state != AggregatorState.COLLECTING:
                raise RuntimeError(
                    f"commit_and_advance called in state {r.state}"
                )
            if not r.committed:
                # Nothing to do; skip the round, theta unchanged.
                committed_ids = sorted(r.committed)
                self._last_round_timing = {
                    "wait_time_s": monotonic_now() - r.start_monotonic,
                    "fold_time_s": r.fold_time_s,
                    "aggregate_time_s": 0.0,
                    "outer_update_time_s": 0.0,
                    "commit_time_s": 0.0,
                }
                self._log_round("skipped", committed_ids, sync_time_s=0.0)
                self._start_round(r.round_id + 1)
                return (
                    self._global_theta.detach().clone(),
                    r.round_id,
                    0,
                    committed_ids,
                )

            commit_t0 = monotonic_now()
            wait_time_s = commit_t0 - r.start_monotonic
            r.state = AggregatorState.COMMITTING
            aggregate_t0 = monotonic_now()
            outer_grad = r.aggregator.finalize()  # type: ignore[union-attr]
            aggregate_time_s = monotonic_now() - aggregate_t0
            # Nesterov SGD with classical formulation:
            #   v_{t+1} = mu * v_t + outer_grad
            #   theta -= lr * (mu * v_{t+1} + outer_grad) if Nesterov
            #   theta -= lr * v_{t+1}                     otherwise
            update_t0 = monotonic_now()
            mu = self._cfg.outer_momentum
            lr = self._cfg.outer_lr
            self._momentum.mul_(mu).add_(outer_grad)
            if self._cfg.use_nesterov:
                step = self._momentum.mul(mu).add(outer_grad)
            else:
                step = self._momentum
            self._global_theta.add_(step, alpha=-lr)
            update_time_s = monotonic_now() - update_t0
            committed_ids = sorted(r.committed)
            r.state = AggregatorState.BROADCASTING
            new_theta = self._global_theta.detach().clone()
            commit_time_s = monotonic_now() - commit_t0
            self._last_round_timing = {
                "wait_time_s": wait_time_s,
                "fold_time_s": r.fold_time_s,
                "aggregate_time_s": aggregate_time_s,
                "outer_update_time_s": update_time_s,
                "commit_time_s": commit_time_s,
            }
            self._log_round("committed", committed_ids, sync_time_s=commit_time_s)
            # Transition to next round AFTER returning the snapshot.
            self._start_round(r.round_id + 1)
            return new_theta, r.round_id, len(committed_ids), committed_ids

    def skip_and_advance(self) -> tuple[torch.Tensor, int, int, list[int]]:
        """Skip the current round without applying partial aggregation."""
        with self._lock:
            r = self._round
            if r.state != AggregatorState.COLLECTING:
                raise RuntimeError(
                    f"skip_and_advance called in state {r.state}"
                )
            committed_ids = sorted(r.committed)
            new_theta = self._global_theta.detach().clone()
            self._last_round_timing = {
                "wait_time_s": monotonic_now() - r.start_monotonic,
                "fold_time_s": r.fold_time_s,
                "aggregate_time_s": 0.0,
                "outer_update_time_s": 0.0,
                "commit_time_s": 0.0,
            }
            self._log_round("skipped", committed_ids, sync_time_s=0.0)
            self._start_round(r.round_id)
            return new_theta, r.round_id, len(committed_ids), committed_ids

    def _log_round(
        self, outcome: str, committed_ids: list[int], sync_time_s: float
    ) -> None:
        if self._evt is None:
            return
        outcome = _validate_name(outcome, "outcome")
        if outcome not in ("committed", "skipped"):
            raise ValueError(f"unknown outcome {outcome!r}")
        if not isinstance(committed_ids, list):
            raise TypeError("committed_ids must be a list")
        seen_committed_ids: set[int] = set()
        for learner_id in committed_ids:
            learner_id = _validate_int(learner_id, "committed learner_id")
            if learner_id < 0:
                raise ValueError(
                    f"committed learner_id must be >= 0, got {learner_id}"
                )
            if learner_id in seen_committed_ids:
                raise ValueError(
                    f"committed_ids contains duplicate learner_id {learner_id}"
                )
            seen_committed_ids.add(learner_id)
        sync_time_s = _validate_real(sync_time_s, "sync_time_s")
        if sync_time_s < 0 or not math.isfinite(sync_time_s):
            raise ValueError(
                f"sync_time_s must be finite and >= 0, got {sync_time_s}"
            )
        r = self._round
        missing_weights = set(committed_ids) - set(r.weights)
        if missing_weights:
            raise ValueError(
                "committed_ids must have weights for learner ids "
                f"{sorted(missing_weights)}"
            )
        self._evt.log(
            "fragment_round",
            fragment_id=self._spec.fragment_id,
            round_id=r.round_id,
            outcome=outcome,
            committed=committed_ids,
            participants=committed_ids,
            num_committed=len(committed_ids),
            K_observed=len(committed_ids),
            weights={
                learner_id: r.weights[learner_id]
                for learner_id in committed_ids
            },
            grace_used_s=r.grace_s,
            sync_time_s=sync_time_s,
        )


class Syncer:
    """Top-level syncer event loop.

    Drives a receiver thread, a quorum-watcher thread, and a thread pool
    for broadcast fan-out. Per-fragment state lives in
    `FragmentAggregator` objects.
    """

    def __init__(
        self,
        config: DilocoConfig,
        learner_sync_pg: dist.ProcessGroup,
        syncer_rank: int,
        learner_ranks: dict[int, int],  # learner_id -> rank in pg
        fragment_specs: dict[int, FragmentSpec],
        initial_global_theta: dict[int, torch.Tensor],
        device: torch.device | None = None,
        event_log: EventLog | None = None,
        codec: Codec | None = None,
    ) -> None:
        if not isinstance(config, DilocoConfig):
            raise TypeError("config must be a DilocoConfig")
        if not isinstance(fragment_specs, dict):
            raise TypeError("fragment_specs must be a dict")
        if not isinstance(initial_global_theta, dict):
            raise TypeError("initial_global_theta must be a dict")
        if event_log is not None and (
            not hasattr(event_log, "log") or not callable(event_log.log)
        ):
            raise TypeError("event_log must provide a callable log method")
        if codec is not None and (
            not hasattr(codec, "encode_delta")
            or not callable(codec.encode_delta)
            or not hasattr(codec, "decode_delta")
            or not callable(codec.decode_delta)
        ):
            raise TypeError("codec must provide encode_delta and decode_delta")
        for fragment_id, spec in fragment_specs.items():
            _validate_int(fragment_id, "fragment_id")
            if not isinstance(spec, FragmentSpec):
                raise TypeError("fragment_specs values must be FragmentSpec")
            if spec.fragment_id != fragment_id:
                raise ValueError(
                    f"fragment_specs key {fragment_id} does not match "
                    f"FragmentSpec.fragment_id {spec.fragment_id}"
                )
        for fragment_id, theta in initial_global_theta.items():
            _validate_int(fragment_id, "fragment_id")
            if not isinstance(theta, torch.Tensor):
                raise TypeError("initial_global_theta values must be Tensor")
        if set(fragment_specs) != set(initial_global_theta):
            raise ValueError(
                "fragment_specs and initial_global_theta must have the same keys"
            )
        _validate_learner_ranks(config.num_learners_M, syncer_rank, learner_ranks)
        self._cfg = config
        self._pg = learner_sync_pg
        self._syncer_rank = syncer_rank
        self._learner_ranks = dict(learner_ranks)
        self._rank_to_learner = {r: lid for lid, r in self._learner_ranks.items()}
        self._device = device or torch.device("cpu")
        self._evt = event_log or EventLog(
            pathlib.Path(config.event_log_dir) / "syncer.jsonl",
            process_tag="syncer",
        )
        self._codec = codec or IdentityCodec()

        self._aggregators: dict[int, FragmentAggregator] = {}
        for fid, spec in fragment_specs.items():
            self._aggregators[fid] = FragmentAggregator(
                spec=spec,
                global_theta=initial_global_theta[fid],
                config=config,
                device=self._device,
                event_log=self._evt,
            )

        self._lifecycle = LifecycleTracker(
            num_learners=config.num_learners_M,
            heartbeat_interval_s=config.heartbeat_interval_s,
            learner_timeout_s=config.learner_timeout_s,
        )
        self._lifecycle_lock = threading.Lock()
        self._resyncing_learners: set[int] = set()
        self._protocol_errors: dict[int, int] = {}
        self._step_ewma = StepTimeEWMA()
        self._sync_ewma = SyncTimeEWMA(initial=0.0)
        self._last_periodic_resync_round = 0
        self._seen_learners: set[int] = set()

        self._stop = threading.Event()
        self._broadcast_pool = ThreadPoolExecutor(
            max_workers=min(32, max(4, config.num_learners_M)),
            thread_name_prefix="diloco-bcast",
        )
        self._aggregator_locks: dict[int, threading.Lock] = {
            fid: threading.Lock() for fid in self._aggregators
        }

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def state_dict(self) -> dict[str, object]:
        """Return a CPU checkpoint state for the syncer's authoritative state."""
        with self._lifecycle_lock:
            lifecycle = self._lifecycle.snapshot()
        return {
            "fragments": {
                fid: agg.state_dict() for fid, agg in self._aggregators.items()
            },
            "lifecycle": lifecycle,
            "sync_time_ewma": self._sync_ewma.value,
            "last_periodic_resync_round": self._last_periodic_resync_round,
            "seen_learners": sorted(self._seen_learners),
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        if not isinstance(state, dict):
            raise TypeError("checkpoint syncer state must be a dict")
        if "fragments" not in state:
            raise ValueError("checkpoint syncer state missing field: fragments")
        fragments = state["fragments"]
        if not isinstance(fragments, dict):
            raise TypeError("checkpoint fragments must be a dict")
        for fid in fragments:
            _validate_int(fid, "checkpoint fragment_id")
        if set(fragments) != set(self._aggregators):
            raise ValueError(
                "checkpoint fragments do not match syncer fragments: "
                f"checkpoint={sorted(fragments)}, "
                f"syncer={sorted(self._aggregators)}"
            )
        restored_fragments: dict[int, tuple[torch.Tensor, torch.Tensor, int]] = {}
        for fid, fragment_state in fragments.items():
            if not isinstance(fragment_state, dict):
                raise TypeError("checkpoint fragment state must be a dict")
            restored_fragments[fid] = self._aggregators[fid]._validated_state_dict(
                fragment_state
            )
        sync_time_ewma = state.get("sync_time_ewma")
        restored_sync_time_ewma = None
        if sync_time_ewma is not None:
            restored_sync_time_ewma = SyncTimeEWMA(
                initial=_validate_real(sync_time_ewma, "checkpoint sync_time_ewma")
            )
        last_periodic_resync_round = _validate_int(
            state.get("last_periodic_resync_round", 0),
            "checkpoint last_periodic_resync_round",
        )
        if last_periodic_resync_round < 0:
            raise ValueError(
                "checkpoint last_periodic_resync_round must be >= 0, "
                f"got {last_periodic_resync_round}"
            )
        lifecycle = state.get("lifecycle")
        restored_lifecycle = None
        if lifecycle is not None:
            if not isinstance(lifecycle, dict):
                raise TypeError("checkpoint lifecycle must be a dict")
            if not all(isinstance(v, LearnerStatus) for v in lifecycle.values()):
                raise TypeError("checkpoint lifecycle values must be LearnerStatus")
            with self._lifecycle_lock:
                restored_lifecycle = self._lifecycle._validated_snapshot(lifecycle)
            heartbeat_now = monotonic_now()
            restored_lifecycle = {
                learner_id: replace(status, last_heartbeat=heartbeat_now)
                for learner_id, status in restored_lifecycle.items()
            }
        seen_learners = state.get("seen_learners", [])
        if not isinstance(seen_learners, list):
            raise TypeError("checkpoint seen_learners must be a list")
        restored_seen: set[int] = set()
        for learner_id in seen_learners:
            learner_id = _validate_int(learner_id, "checkpoint seen learner_id")
            if learner_id not in self._learner_ranks:
                raise ValueError(
                    f"checkpoint seen learner_id {learner_id} is not known"
                )
            if learner_id in restored_seen:
                raise ValueError(
                    f"checkpoint seen_learners contains duplicate learner_id "
                    f"{learner_id}"
                )
            restored_seen.add(learner_id)
        if restored_lifecycle is not None:
            restored_seen.update(
                learner_id
                for learner_id, status in restored_lifecycle.items()
                if status.state != LearnerState.DEAD
            )

        for fid, fragment_state in restored_fragments.items():
            self._aggregators[fid]._restore_validated_state(*fragment_state)
        if restored_sync_time_ewma is not None:
            self._sync_ewma = restored_sync_time_ewma
        self._last_periodic_resync_round = last_periodic_resync_round
        if restored_lifecycle is not None:
            with self._lifecycle_lock:
                self._lifecycle._restore_validated_snapshot(restored_lifecycle)
        self._seen_learners = restored_seen
        self._resyncing_learners.clear()
        self._protocol_errors.clear()
        self._step_ewma = StepTimeEWMA()

    def save_checkpoint(self) -> None:
        save_syncer(pathlib.Path(self._cfg.checkpoint_dir), self.state_dict())

    def load_checkpoint(self) -> bool:
        state = load_syncer(pathlib.Path(self._cfg.checkpoint_dir), event_log=self._evt)
        if state is None:
            return False
        try:
            self.load_state_dict(state)
        except (TypeError, ValueError, RuntimeError) as e:
            self._evt.log(
                "syncer_checkpoint_restore_failed",
                error=str(e),
            )
            raise
        return True

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def serve(self) -> None:
        """Run until stop() is called."""
        receiver = threading.Thread(
            target=self._receiver_loop, name="diloco-rx", daemon=True
        )
        watcher = threading.Thread(
            target=self._quorum_watcher_loop, name="diloco-quorum", daemon=True
        )
        lifecycle = threading.Thread(
            target=self._lifecycle_loop, name="diloco-lifecycle", daemon=True
        )
        receiver.start()
        watcher.start()
        lifecycle.start()
        self._evt.log(
            "syncer_serving",
            learner_ranks=self._learner_ranks,
            config=config_to_log_dict(self._cfg),
            config_fingerprint=config_fingerprint(self._cfg),
        )
        try:
            self._stop.wait()
        finally:
            self._stop.set()
            self._broadcast_pool.shutdown(wait=False, cancel_futures=True)
            join_timeout_s = max(0.1, self._cfg.heartbeat_interval_s)
            watcher.join(timeout=join_timeout_s)
            lifecycle.join(timeout=join_timeout_s)
            receiver.join(timeout=join_timeout_s)
            self._evt.log("syncer_stopping")
            self._evt.close()

    def stop(self) -> None:
        self._stop.set()

    # ------------------------------------------------------------------
    # Receiver
    # ------------------------------------------------------------------

    def _receiver_loop(self) -> None:
        while not self._stop.is_set():
            try:
                recv_t0 = monotonic_now()
                header, payload, src = recv_msg(self._pg, src=None)
                recv_wait_s = monotonic_now() - recv_t0
                if self._stop.is_set():
                    return
            except (CorruptMessageError, VersionMismatchError) as e:
                if self._stop.is_set():
                    return
                self._on_protocol_error(e)
                continue
            except RuntimeError as e:
                if self._stop.is_set():
                    return
                self._evt.log("recv_error", error=str(e))
                continue
            self._dispatch(header, payload, src, recv_wait_s=recv_wait_s)

    def _on_protocol_error(
        self, error: CorruptMessageError | VersionMismatchError
    ) -> None:
        if not isinstance(error, (CorruptMessageError, VersionMismatchError)):
            raise TypeError(
                "error must be a CorruptMessageError or VersionMismatchError"
            )
        src = getattr(error, "src", None)
        if src is not None:
            src = _validate_int(src, "src")
            if src < 0:
                raise ValueError(f"src must be >= 0, got {src}")
        learner_id = None if src is None else self._rank_to_learner.get(src)
        count = None
        if learner_id is not None:
            count = self._protocol_errors.get(learner_id, 0) + 1
        self._evt.log(
            "corrupt_msg",
            learner_id=learner_id,
            src=src,
            error=str(error),
            protocol_error_count=count,
            protocol_error_threshold=_PROTOCOL_ERROR_THRESHOLD,
        )
        if learner_id is None:
            return
        assert count is not None
        self._protocol_errors[learner_id] = count
        if count < _PROTOCOL_ERROR_THRESHOLD:
            return
        with self._lifecycle_lock:
            transition = self._lifecycle.force_dead(learner_id)
            self._step_ewma.forget(learner_id)
        if transition is not None:
            old, new = transition
            self._handle_lifecycle_transitions(
                [(learner_id, old, new)],
                dead_reason="protocol_error",
            )

    def _dispatch(
        self,
        header: Header,
        payload: torch.Tensor | None,
        src: int,
        recv_wait_s: float | None = None,
    ) -> None:
        src = _validate_int(src, "src")
        if src < 0:
            raise ValueError(f"src must be >= 0, got {src}")
        if recv_wait_s is not None:
            recv_wait_s = _validate_real(recv_wait_s, "recv_wait_s")
            if recv_wait_s < 0 or not math.isfinite(recv_wait_s):
                raise ValueError(
                    f"recv_wait_s must be finite and >= 0, got {recv_wait_s}"
                )
        rank_learner_id = self._rank_to_learner.get(src)
        if rank_learner_id is None:
            self._on_protocol_error(
                CorruptMessageError(
                    f"unknown learner rank {src}",
                    src=src,
                )
            )
            return
        if header.learner_id != rank_learner_id:
            self._on_protocol_error(
                CorruptMessageError(
                    f"learner_id mismatch: header={header.learner_id}, "
                    f"rank={rank_learner_id}",
                    src=src,
                )
            )
            return
        learner_id = header.learner_id
        if learner_id not in self._learner_ranks:
            self._on_protocol_error(
                CorruptMessageError(
                    f"unknown learner_id {learner_id}",
                    src=src,
                )
            )
            return
        try:
            mt = header.msg_type
        except AttributeError:
            self._evt.log("bad_header", src=src)
            return

        if mt != MsgType.HELLO and self._learner_is_dead(learner_id):
            self._evt.log(
                "dead_learner_msg",
                learner_id=learner_id,
                src=src,
                msg_type=int(mt),
            )
            self._send_kill(learner_id, reason="dead_learner_msg")
            return

        if mt == MsgType.HELLO:
            self._on_hello(learner_id, src)
        elif mt == MsgType.HEARTBEAT:
            self._on_heartbeat(learner_id, header)
        elif mt == MsgType.FRAGMENT_DELTA:
            if payload is None:
                self._on_protocol_error(
                    CorruptMessageError(
                        f"fragment delta missing payload for fragment_id "
                        f"{header.fragment_id}",
                        src=src,
                    )
                )
                return
            status = self._on_fragment_delta(learner_id, header, payload, recv_wait_s)
            if status is not None:
                self._maybe_commit(header.fragment_id)
        elif mt == MsgType.GOODBYE:
            with self._lifecycle_lock:
                transition = self._lifecycle.on_goodbye(learner_id)
            self._evt.log("learner_goodbye", learner_id=learner_id)
            if transition is not None:
                old, new = transition
                self._evt.log(
                    "learner_state_change",
                    learner_id=learner_id,
                    old=old.value,
                    new=new.value,
                )
                for fid in list(self._aggregators):
                    self._maybe_commit(fid)
        else:
            self._on_protocol_error(
                CorruptMessageError(
                    f"unexpected msg_type {int(mt)} from learner {learner_id}",
                    src=src,
                )
            )

    def _learner_is_dead(self, learner_id: int) -> bool:
        with self._lifecycle_lock:
            return self._lifecycle.state(learner_id) == LearnerState.DEAD

    def _on_hello(self, learner_id: int, src: int) -> None:
        learner_id = _validate_int(learner_id, "learner_id")
        src = _validate_int(src, "src")
        if learner_id < 0:
            raise ValueError(f"learner_id must be >= 0, got {learner_id}")
        if src < 0:
            raise ValueError(f"src must be >= 0, got {src}")
        if learner_id not in self._learner_ranks:
            raise ValueError(f"unknown learner_id {learner_id}")
        was_dead = self._learner_is_dead(learner_id)
        self._evt.log("learner_hello", learner_id=learner_id, was_dead=was_dead)
        needs_resync = learner_id in self._seen_learners
        if needs_resync and not self._resync_learner(learner_id):
            self._exclude_after_resync_failure(learner_id)
            return
        with self._lifecycle_lock:
            old_state = self._lifecycle.state(learner_id)
            self._lifecycle.on_hello(learner_id)
            self._step_ewma.forget(learner_id)
        self._seen_learners.add(learner_id)
        self._protocol_errors.pop(learner_id, None)
        if old_state != LearnerState.ALIVE:
            self._handle_lifecycle_transitions(
                [(learner_id, old_state, LearnerState.ALIVE)]
            )

    def _on_heartbeat(self, learner_id: int, header: Header) -> None:
        with self._lifecycle_lock:
            was_suspect = self._lifecycle.state(learner_id) == LearnerState.SUSPECT
        if was_suspect:
            if not self._resync_recovered_learner(learner_id):
                return
        with self._lifecycle_lock:
            transition = self._lifecycle.on_heartbeat(
                learner_id, header.round, header.tokens, header.steps
            )
        if transition is not None:
            old, new = transition
            self._handle_lifecycle_transitions([(learner_id, old, new)])
        self._step_ewma.observe(learner_id, monotonic_now(), header.steps)
        self._protocol_errors.pop(learner_id, None)

    def _resync_recovered_learner(self, learner_id: int) -> bool:
        learner_id = _validate_int(learner_id, "learner_id")
        if learner_id < 0:
            raise ValueError(f"learner_id must be >= 0, got {learner_id}")
        if learner_id not in self._learner_ranks:
            raise ValueError(f"unknown learner_id {learner_id}")
        if not self._resync_learner(learner_id):
            self._exclude_after_resync_failure(learner_id)
            return False
        with self._lifecycle_lock:
            self._step_ewma.forget(learner_id)
        return True

    def _on_fragment_delta(
        self,
        learner_id: int,
        header: Header,
        payload: torch.Tensor,
        recv_wait_s: float | None = None,
    ) -> str | None:
        learner_id = _validate_int(learner_id, "learner_id")
        if learner_id < 0:
            raise ValueError(f"learner_id must be >= 0, got {learner_id}")
        if learner_id not in self._learner_ranks:
            raise ValueError(f"unknown learner_id {learner_id}")
        if recv_wait_s is not None:
            recv_wait_s = _validate_real(recv_wait_s, "recv_wait_s")
            if recv_wait_s < 0 or not math.isfinite(recv_wait_s):
                raise ValueError(
                    f"recv_wait_s must be finite and >= 0, got {recv_wait_s}"
                )
        fid = header.fragment_id
        agg = self._aggregators.get(fid)
        if agg is None:
            self._on_protocol_error(
                CorruptMessageError(
                    f"unknown fragment_id {fid}",
                    src=self._learner_ranks.get(learner_id),
                )
            )
            return None
        with self._lifecycle_lock:
            was_suspect = self._lifecycle.state(learner_id) == LearnerState.SUSPECT
        if was_suspect:
            self._evt.log(
                "delta_dropped",
                learner_id=learner_id,
                fragment_id=fid,
                round_id=header.round,
                current_round_id=agg.round_id,
                status="resync_required",
            )
            if not self._resync_recovered_learner(learner_id):
                return None
            with self._lifecycle_lock:
                transition = self._lifecycle.on_heartbeat(
                    learner_id, header.round, header.tokens, header.steps
                )
            if transition is not None:
                old, new = transition
                self._handle_lifecycle_transitions([(learner_id, old, new)])
            self._protocol_errors.pop(learner_id, None)
            return None
        try:
            decode_t0 = monotonic_now()
            payload = self._codec.decode_delta(payload)
            decode_time_s = monotonic_now() - decode_t0
            if not isinstance(payload, torch.Tensor):
                raise TypeError("decoded payload must be a Tensor")
            if header.round == agg.round_id:
                with self._lifecycle_lock:
                    expected_participants = self._lifecycle.participating_ids()
                agg.ensure_expected_participants(expected_participants)
            status = agg.on_delta(
                learner_id=learner_id,
                round_id=header.round,
                tokens=header.tokens,
                steps=header.steps,
                payload=payload,
            )
        except (TypeError, ValueError, RuntimeError) as e:
            self._on_protocol_error(
                CorruptMessageError(
                    f"invalid fragment delta: {e}",
                    src=self._learner_ranks.get(learner_id),
                )
            )
            return None
        self._evt.log(
            "delta_received",
            learner_id=learner_id,
            fragment_id=fid,
            round_id=header.round,
            tokens=header.tokens,
            steps=header.steps,
            status=status,
            recv_wait_s=0.0 if recv_wait_s is None else recv_wait_s,
            decode_time_s=decode_time_s,
        )
        if status != "accepted":
            self._evt.log(
                "delta_dropped",
                learner_id=learner_id,
                fragment_id=fid,
                round_id=header.round,
                current_round_id=agg.round_id,
                status=status,
            )
        else:
            self._step_ewma.observe(learner_id, monotonic_now(), header.steps)
        # Liveness signal even outside heartbeats.
        with self._lifecycle_lock:
            transition = self._lifecycle.on_heartbeat(
                learner_id, header.round, header.tokens, header.steps
            )
        if transition is not None:
            old, new = transition
            self._handle_lifecycle_transitions([(learner_id, old, new)])
        self._protocol_errors.pop(learner_id, None)
        return status

    # ------------------------------------------------------------------
    # Quorum watcher
    # ------------------------------------------------------------------

    def _quorum_watcher_loop(self) -> None:
        # Poll period: short enough that grace timers fire promptly,
        # large enough to avoid busy-spin.
        period = max(0.05, self._cfg.heartbeat_interval_s / 10.0)
        while not self._stop.is_set():
            self._stop.wait(period)
            if self._stop.is_set():
                return
            for fid in list(self._aggregators):
                try:
                    self._maybe_commit(fid)
                except Exception:  # noqa: BLE001
                    _log.exception("quorum watcher: error on fragment %d", fid)
                    self._evt.log("quorum_watcher_error", fragment_id=fid)

    def _maybe_commit(self, fid: int) -> None:
        fid = _validate_int(fid, "fragment_id")
        if fid not in self._aggregators:
            raise ValueError(f"unknown fragment_id {fid}")
        agg = self._aggregators[fid]
        lock = self._aggregator_locks[fid]
        # Single-flight: skip if another worker is already handling this fid.
        if not lock.acquire(blocking=False):
            return
        try:
            state, round_id, committed, deadline = agg.round_state()
            if state != AggregatorState.COLLECTING:
                return
            with self._lifecycle_lock:
                alive_ids = self._lifecycle.alive_ids()
                participating_ids = self._lifecycle.participating_ids()
                step_med = self._step_ewma.median(alive_ids)
            # Check if K just got reached.
            if agg.maybe_quorum_reached(self._cfg.quorum_K):
                committed_ids = sorted(agg.round_committed_ids())
                grace_s = compute_grace_s(
                    overlap_tau=agg._spec.overlap_tau,
                    step_time_median=step_med,
                    quorum_elapsed_s=agg.time_since_round_start(),
                    sync_time_estimate_s=self._sync_ewma.value,
                    max_grace_window_s=self._cfg.max_grace_window_s,
                )
                agg.set_grace_deadline(monotonic_now() + grace_s, grace_s)
                self._evt.log(
                    "quorum_reached",
                    fragment_id=fid,
                    round_id=round_id,
                    committed=committed_ids,
                    participants=committed_ids,
                    K_observed=committed,
                    grace_s=grace_s,
                )
                all_alive_committed = (
                    bool(alive_ids) and alive_ids.issubset(set(committed_ids))
                )
                if grace_s <= 0.0 or all_alive_committed:
                    self._do_commit(fid)
                return
            if (
                0 < committed < self._cfg.quorum_K
                and len(participating_ids) < self._cfg.quorum_K
            ):
                self._skip_round(fid, "quorum_impossible")
                return
            observed_ids = agg.round_observed_ids()
            if (
                committed < self._cfg.quorum_K
                and bool(participating_ids)
                and participating_ids.issubset(observed_ids)
            ):
                self._skip_round(fid, "quorum_impossible")
                return
            collection_elapsed_s = agg.collection_elapsed_s()
            if (
                committed < self._cfg.quorum_K
                and collection_elapsed_s is not None
                and collection_elapsed_s >= self._cfg.learner_timeout_s
            ):
                self._skip_round(fid, "round_deadline")
                return
            if (deadline is not None
                    and bool(alive_ids)
                    and alive_ids.issubset(agg.round_committed_ids())):
                self._do_commit(fid)
                return
            # If deadline elapsed, commit (whether or not all alive ids in).
            now = monotonic_now()
            if deadline is not None and now >= deadline:
                self._do_commit(fid)
        finally:
            lock.release()

    def _do_commit(self, fid: int) -> None:
        fid = _validate_int(fid, "fragment_id")
        if fid not in self._aggregators:
            raise ValueError(f"unknown fragment_id {fid}")
        commit_t0 = monotonic_now()
        agg = self._aggregators[fid]
        weights = agg.round_weights()
        grace_s = agg.round_grace_s()
        with self._lifecycle_lock:
            expected_participants = (
                agg.round_expected_participants()
                or self._lifecycle.participating_ids()
            )
        new_theta, round_id, count, committed_ids = agg.commit_and_advance()
        timing = agg.last_round_timing()
        broadcast_t0 = monotonic_now()
        broadcast_timeout_s = self._broadcast_timeout_s()
        targets = self._broadcast_theta(
            fid, round_id, new_theta, broadcast_timeout_s
        )
        missing_participants = sorted(expected_participants - set(committed_ids))
        broadcast_time_s = monotonic_now() - broadcast_t0
        sync_time_s = monotonic_now() - commit_t0
        self._sync_ewma.observe(sync_time_s)
        self._evt.log(
            "round_commit",
            fragment_id=fid,
            round_id=round_id,
            K_observed=count,
            participants=committed_ids,
            missing_participants=missing_participants,
            weights=weights,
            grace_used_s=grace_s,
            sync_time_s=sync_time_s,
            wait_time_s=timing.get("wait_time_s", 0.0),
            fold_time_s=timing.get("fold_time_s", 0.0),
            aggregate_time_s=timing.get("aggregate_time_s", 0.0),
            outer_update_time_s=timing.get("outer_update_time_s", 0.0),
            commit_time_s=timing.get("commit_time_s", 0.0),
            broadcast_time_s=broadcast_time_s,
            broadcast_timeout_s=broadcast_timeout_s,
            targets=targets,
        )
        self._evt.log(
            "broadcast_done",
            fragment_id=fid,
            round_id=round_id,
            count=count,
            targets=targets,
        )
        self._maybe_periodic_resync(round_id + 1)
        self._save_checkpoint_best_effort(
            fragment_id=fid, round_id=round_id, reason="commit"
        )

    def _broadcast_theta(
        self,
        fid: int,
        round_id: int,
        theta: torch.Tensor,
        timeout_s: float | None = None,
    ) -> list[int]:
        fid = _validate_int(fid, "fragment_id")
        round_id = _validate_int(round_id, "round_id")
        if fid not in self._aggregators:
            raise ValueError(f"unknown fragment_id {fid}")
        if round_id < 0:
            raise ValueError(f"round_id must be >= 0, got {round_id}")
        if not isinstance(theta, torch.Tensor):
            raise TypeError("theta must be a Tensor")
        if theta.dim() != 1:
            raise ValueError(f"theta must be 1D; got dim={theta.dim()}")
        agg = self._aggregators[fid]
        if theta.numel() != agg.numel:
            raise ValueError(
                f"theta numel {theta.numel()} != fragment numel {agg.numel}"
            )
        if not theta.dtype.is_floating_point:
            raise ValueError(f"theta must be floating point, got {theta.dtype}")
        if theta.dtype != agg.dtype:
            raise ValueError(
                f"theta dtype {theta.dtype} != fragment dtype {agg.dtype}"
            )
        if not torch.isfinite(theta).all().item():
            raise ValueError("theta must contain only finite values")
        if timeout_s is not None:
            timeout_s = _validate_real(timeout_s, "timeout_s")
            if timeout_s < 0 or not math.isfinite(timeout_s):
                raise ValueError(
                    f"timeout_s must be finite and >= 0, got {timeout_s}"
                )
        with self._lifecycle_lock:
            targets = sorted(
                self._lifecycle.alive_ids() - self._resyncing_learners
            )
        if timeout_s is None:
            timeout_s = self._broadcast_timeout_s()
        payload = theta.detach().to("cpu", copy=False)
        futures = []
        for lid in targets:
            futures.append(
                (
                    lid,
                    self._broadcast_pool.submit(
                        self._send_broadcast,
                        lid,
                        fid,
                        round_id,
                        payload,
                        timeout_s,
                    ),
                )
            )
        succeeded = []
        for lid, fut in futures:
            try:
                fut.result(timeout=timeout_s)
            except FuturesTimeoutError as e:
                self._mark_learner_suspect(lid)
                self._evt.log(
                    "broadcast_send_failed",
                    learner_id=lid,
                    fragment_id=fid,
                    round_id=round_id,
                    error=str(e),
                )
                continue
            except Exception:  # noqa: BLE001
                # Per-target failure is logged inside _send_broadcast.
                continue
            succeeded.append(lid)
        return succeeded

    def _broadcast_timeout_s(self) -> float:
        with self._lifecycle_lock:
            alive_ids = self._lifecycle.alive_ids()
            step_med = self._step_ewma.median(alive_ids)
        if step_med is None:
            return self._cfg.learner_timeout_s
        return min(self._cfg.learner_timeout_s, max(0.0, 2.0 * step_med))

    def _skip_round(self, fid: int, reason: str) -> None:
        fid = _validate_int(fid, "fragment_id")
        reason = _validate_name(reason, "reason")
        if fid not in self._aggregators:
            raise ValueError(f"unknown fragment_id {fid}")
        skip_t0 = monotonic_now()
        agg = self._aggregators[fid]
        weights = agg.round_weights()
        grace_s = agg.round_grace_s()
        with self._lifecycle_lock:
            expected_participants = (
                agg.round_expected_participants()
                or self._lifecycle.participating_ids()
            )
        _, round_id, count, committed_ids = agg.skip_and_advance()
        timing = agg.last_round_timing()
        missing_participants = sorted(expected_participants - set(committed_ids))
        self._evt.log(
            "round_skipped",
            fragment_id=fid,
            round_id=round_id,
            reason=reason,
            count=count,
            K_observed=count,
            committed=committed_ids,
            participants=committed_ids,
            missing_participants=missing_participants,
            weights=weights,
            grace_used_s=grace_s,
            sync_time_s=monotonic_now() - skip_t0,
            wait_time_s=timing.get("wait_time_s", 0.0),
            fold_time_s=timing.get("fold_time_s", 0.0),
            broadcast_time_s=0.0,
            broadcast_timeout_s=0.0,
            targets=[],
        )
        self._save_checkpoint_best_effort(
            fragment_id=fid, round_id=round_id, reason=reason
        )

    def _save_checkpoint_best_effort(
        self, fragment_id: int, round_id: int, reason: str
    ) -> None:
        fragment_id = _validate_int(fragment_id, "fragment_id")
        round_id = _validate_int(round_id, "round_id")
        reason = _validate_name(reason, "reason")
        if fragment_id not in self._aggregators:
            raise ValueError(f"unknown fragment_id {fragment_id}")
        if round_id < 0:
            raise ValueError(f"round_id must be >= 0, got {round_id}")
        try:
            self.save_checkpoint()
        except Exception as e:  # noqa: BLE001
            try:
                self._evt.log(
                    "syncer_checkpoint_failed",
                    fragment_id=fragment_id,
                    round_id=round_id,
                    reason=reason,
                    error=str(e),
                )
            except Exception:  # noqa: BLE001
                _log.warning("failed to write syncer checkpoint event", exc_info=True)

    def _send_broadcast(
        self,
        learner_id: int,
        fragment_id: int,
        round_id: int,
        payload: torch.Tensor,
        timeout_s: float | None = None,
    ) -> None:
        learner_id = _validate_int(learner_id, "learner_id")
        fragment_id = _validate_int(fragment_id, "fragment_id")
        round_id = _validate_int(round_id, "round_id")
        if learner_id < 0:
            raise ValueError(f"learner_id must be >= 0, got {learner_id}")
        if round_id < 0:
            raise ValueError(f"round_id must be >= 0, got {round_id}")
        if timeout_s is not None:
            timeout_s = _validate_real(timeout_s, "timeout_s")
            if timeout_s < 0 or not math.isfinite(timeout_s):
                raise ValueError(
                    f"timeout_s must be finite and >= 0, got {timeout_s}"
                )
        rank = self._learner_ranks.get(learner_id)
        if rank is None:
            error = f"unknown learner_id {learner_id}"
            self._evt.log(
                "broadcast_send_failed",
                learner_id=learner_id,
                fragment_id=fragment_id,
                round_id=round_id,
                error=error,
            )
            raise ValueError(error)
        if fragment_id not in self._aggregators:
            error = f"unknown fragment_id {fragment_id}"
            self._evt.log(
                "broadcast_send_failed",
                learner_id=learner_id,
                fragment_id=fragment_id,
                round_id=round_id,
                error=error,
            )
            raise ValueError(error)
        if timeout_s is None:
            timeout_s = self._cfg.learner_timeout_s
        try:
            agg = self._aggregators[fragment_id]
            if not isinstance(payload, torch.Tensor):
                raise TypeError("payload must be a Tensor")
            if payload.dim() != 1:
                raise ValueError(f"payload must be 1D; got dim={payload.dim()}")
            if payload.numel() != agg.numel:
                raise ValueError(
                    f"payload numel {payload.numel()} != fragment numel {agg.numel}"
                )
            if not payload.dtype.is_floating_point:
                raise ValueError(f"payload must be floating point, got {payload.dtype}")
            if payload.dtype != agg.dtype:
                raise ValueError(
                    f"payload dtype {payload.dtype} != fragment dtype {agg.dtype}"
                )
            if not torch.isfinite(payload).all().item():
                raise ValueError("payload must contain only finite values")
            encoded = validate_encoded_payload(self._codec.encode_delta(payload))
            hdr = Header(
                msg_type=MsgType.FRAGMENT_BCAST,
                learner_id=learner_id,
                round=round_id,
                fragment_id=fragment_id,
                payload_numel=encoded.numel(),
                payload_dtype_code=dtype_code(encoded.dtype),
            )
            send_msg(
                self._pg,
                rank,
                hdr,
                encoded,
                timeout_s=timeout_s,
            )
        except Exception as e:  # noqa: BLE001
            if isinstance(e, LearnerCommTimeout):
                self._mark_learner_suspect(learner_id)
            self._evt.log(
                "broadcast_send_failed",
                learner_id=learner_id,
                fragment_id=fragment_id,
                round_id=round_id,
                error=str(e),
            )
            raise

    def _mark_learner_suspect(self, learner_id: int) -> None:
        with self._lifecycle_lock:
            transition = self._lifecycle.force_suspect(learner_id)
        if transition is not None:
            old, new = transition
            self._handle_lifecycle_transitions([(learner_id, old, new)])

    def _exclude_after_resync_failure(self, learner_id: int) -> None:
        learner_id = _validate_int(learner_id, "learner_id")
        if learner_id < 0:
            raise ValueError(f"learner_id must be >= 0, got {learner_id}")
        if learner_id not in self._learner_ranks:
            raise ValueError(f"unknown learner_id {learner_id}")
        with self._lifecycle_lock:
            transition = self._lifecycle.force_dead(learner_id)
            self._step_ewma.forget(learner_id)
        if transition is None:
            self._send_kill(learner_id, reason="resync_failed")
            return
        old, new = transition
        self._handle_lifecycle_transitions(
            [(learner_id, old, new)],
            dead_reason="resync_failed",
        )

    # ------------------------------------------------------------------
    # Lifecycle ticker
    # ------------------------------------------------------------------

    def _lifecycle_loop(self) -> None:
        period = max(0.1, self._cfg.heartbeat_interval_s / 2.0)
        while not self._stop.is_set():
            self._stop.wait(period)
            if self._stop.is_set():
                return
            with self._lifecycle_lock:
                transitions = self._lifecycle.tick()
                for lid, old, new in transitions:
                    if new == LearnerState.DEAD:
                        self._step_ewma.forget(lid)
            self._handle_lifecycle_transitions(transitions)

    def _handle_lifecycle_transitions(
        self,
        transitions: list[tuple[int, LearnerState, LearnerState]],
        dead_reason: str = "heartbeat_timeout",
    ) -> None:
        if not isinstance(transitions, list):
            raise TypeError("transitions must be a list")
        dead_reason = _validate_name(dead_reason, "dead_reason")
        dead_learners: list[int] = []
        for i, transition in enumerate(transitions):
            if not isinstance(transition, tuple) or len(transition) != 3:
                raise TypeError(f"transitions[{i}] must be a 3-tuple")
            lid, old, new = transition
            lid = _validate_int(lid, "learner_id")
            if lid < 0:
                raise ValueError(f"learner_id must be >= 0, got {lid}")
            if lid not in self._learner_ranks:
                raise ValueError(f"unknown learner_id {lid}")
            if not isinstance(old, LearnerState):
                raise TypeError("old state must be a LearnerState")
            if not isinstance(new, LearnerState):
                raise TypeError("new state must be a LearnerState")
            self._evt.log(
                "learner_state_change",
                learner_id=lid,
                old=old.value,
                new=new.value,
            )
            if new == LearnerState.DEAD:
                dead_learners.append(lid)
        if transitions:
            for fid in list(self._aggregators):
                try:
                    self._maybe_commit(fid)
                except Exception as e:  # noqa: BLE001
                    _log.exception(
                        "lifecycle transition: error on fragment %d", fid
                    )
                    self._evt.log(
                        "lifecycle_commit_error",
                        fragment_id=fid,
                        error=str(e),
                    )
        for lid in dead_learners:
            self._send_kill(lid, reason=dead_reason)

    def _send_kill(self, learner_id: int, reason: str) -> None:
        learner_id = _validate_int(learner_id, "learner_id")
        reason = _validate_name(reason, "reason")
        if learner_id < 0:
            raise ValueError(f"learner_id must be >= 0, got {learner_id}")
        rank = self._learner_ranks.get(learner_id)
        if rank is None:
            error = f"unknown learner_id {learner_id}"
            self._evt.log(
                "learner_kill_failed",
                learner_id=learner_id,
                reason=reason,
                error=error,
            )
            raise ValueError(error)
        try:
            hdr = Header(msg_type=MsgType.KILL, learner_id=learner_id)
            send_msg(
                self._pg,
                rank,
                hdr,
                payload=None,
                timeout_s=self._cfg.learner_timeout_s,
            )
            self._evt.log("learner_kill_sent", learner_id=learner_id, reason=reason)
        except Exception as e:  # noqa: BLE001
            self._evt.log(
                "learner_kill_failed",
                learner_id=learner_id,
                reason=reason,
                error=str(e),
            )

    # ------------------------------------------------------------------
    # Resync
    # ------------------------------------------------------------------

    def _maybe_periodic_resync(self, next_round_id: int) -> None:
        next_round_id = _validate_int(next_round_id, "next_round_id")
        if next_round_id < 0:
            raise ValueError(f"next_round_id must be >= 0, got {next_round_id}")
        interval = self._cfg.periodic_resync_interval_rounds
        if interval <= 0 or next_round_id <= 0:
            return
        if next_round_id % interval != 0:
            return
        if next_round_id <= self._last_periodic_resync_round:
            return
        with self._lifecycle_lock:
            targets = sorted(self._lifecycle.participating_ids())
        succeeded = []
        failed = []
        for learner_id in targets:
            if self._resync_learner(learner_id):
                succeeded.append(learner_id)
            else:
                failed.append(learner_id)
                self._exclude_after_resync_failure(learner_id)
        if not failed:
            self._last_periodic_resync_round = next_round_id
        self._evt.log(
            "periodic_resync",
            round_id=next_round_id,
            targets=targets,
            succeeded=succeeded,
            failed=failed,
        )

    def _resync_learner(self, learner_id: int) -> bool:
        learner_id = _validate_int(learner_id, "learner_id")
        if learner_id < 0:
            raise ValueError(f"learner_id must be >= 0, got {learner_id}")
        rank = self._learner_ranks.get(learner_id)
        if rank is None:
            self._evt.log(
                "resync_failed",
                learner_id=learner_id,
                fragment_id=None,
                error=f"unknown learner_id {learner_id}",
            )
            return False
        with self._lifecycle_lock:
            self._resyncing_learners.add(learner_id)
        try:
            for fid, agg in self._aggregators.items():
                try:
                    payload, round_id = agg.snapshot_global_with_round()
                    encoded = validate_encoded_payload(self._codec.encode_delta(payload))
                    hdr = Header(
                        msg_type=MsgType.RESYNC,
                        learner_id=learner_id,
                        round=round_id,
                        fragment_id=fid,
                        payload_numel=encoded.numel(),
                        payload_dtype_code=dtype_code(encoded.dtype),
                    )
                    send_msg(
                        self._pg,
                        rank,
                        hdr,
                        encoded,
                        timeout_s=self._cfg.learner_timeout_s,
                    )
                    self._evt.log(
                        "resync_sent",
                        learner_id=learner_id,
                        fragment_id=fid,
                        round_id=round_id,
                        numel=payload.numel(),
                        encoded_numel=encoded.numel(),
                    )
                except Exception as e:  # noqa: BLE001
                    if isinstance(e, LearnerCommTimeout):
                        self._mark_learner_suspect(learner_id)
                    self._evt.log(
                        "resync_failed",
                        learner_id=learner_id,
                        fragment_id=fid,
                        error=str(e),
                    )
                    return False
            self._evt.log("resync_done", learner_id=learner_id)
            return True
        finally:
            with self._lifecycle_lock:
                self._resyncing_learners.discard(learner_id)
