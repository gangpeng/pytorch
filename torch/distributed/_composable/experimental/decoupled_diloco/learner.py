"""Learner-side state and helpers.

A learner is internally a synchronous FSDP2 replica. Cross-learner
async work is handled by a separate communicator thread that owns the
Gloo LEARNER_SYNC_PG. The training thread never blocks on the syncer.

This module exposes:
  - FragmentParamView: flatten/scatter helpers for a fragment's params.
  - LearnerComm: heartbeat + recv thread, plus send helpers.
  - DilocoLearner: glue that owns the comm and exposes `step_hooks`
    the training loop calls between inner steps.

The training loop itself is supplied by the user; we don't dictate a
forward/backward shape. See examples/train_nano_lm.py for a complete
end-to-end loop.
"""

from __future__ import annotations

import logging
import math
import sys
import threading
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn

from torch.distributed._composable.experimental.decoupled_diloco.comm import (
    Codec,
    CorruptMessageError,
    Header,
    IdentityCodec,
    LearnerCommTimeout,
    MsgType,
    PendingMessage,
    VersionMismatchError,
    dtype_code,
    isend_msg,
    recv_msg,
    send_msg,
    validate_encoded_payload,
    wait_works,
)
from torch.distributed._composable.experimental.decoupled_diloco.config import (
    DilocoConfig,
    FragmentConfig,
    config_fingerprint,
    config_to_log_dict,
)
from torch.distributed._composable.experimental.decoupled_diloco.event_log import (
    EventLog,
)


_log = logging.getLogger(__name__)
LEARNER_FATAL_EXIT_CODE = 13
_PROTOCOL_ERROR_THRESHOLD = 3
_PAYLOAD_DTYPE_BY_NAME: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
}


def is_nccl_error(error: BaseException) -> bool:
    msg = str(error).lower()
    return any(
        needle in msg
        for needle in (
            "nccl",
            "collective operation timeout",
            "watchdog caught collective operation timeout",
            "processgroupnccl",
        )
    )


def payload_dtype_from_name(name: str) -> torch.dtype:
    if not isinstance(name, str):
        raise TypeError("payload dtype name must be a string")
    if not name.strip():
        raise ValueError("payload dtype name must be non-empty")
    if name != name.strip():
        raise ValueError("payload dtype name must not have surrounding whitespace")
    try:
        return _PAYLOAD_DTYPE_BY_NAME[name]
    except KeyError as e:
        raise ValueError(f"unsupported payload dtype {name!r}") from e


def _nonnegative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _validate_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    return value


def _validate_optional_loss(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("loss must be a real number or None")
    loss = float(value)
    if not math.isfinite(loss):
        raise ValueError(f"loss must be finite, got {loss}")
    return loss


def _adopted_round_id(round_id: int, msg_type: MsgType) -> int:
    return round_id if msg_type == MsgType.RESYNC else round_id + 1


def _validate_msg_type(value: object, name: str) -> MsgType:
    raw_msg_type = _validate_int(value, name)
    try:
        return MsgType(raw_msg_type)
    except ValueError as e:
        raise ValueError(f"unknown {name} {raw_msg_type}") from e


def _validate_inbound_msg_type(value: object, name: str) -> MsgType:
    msg_type = _validate_msg_type(value, name)
    if msg_type not in (MsgType.FRAGMENT_BCAST, MsgType.RESYNC):
        raise ValueError(f"{name} must be FRAGMENT_BCAST or RESYNC")
    return msg_type


def infer_num_tokens(batch: object) -> int:
    num_tokens = getattr(batch, "num_tokens", None)
    if num_tokens is not None:
        return _nonnegative_int(num_tokens, "num_tokens")
    if isinstance(batch, dict) and "num_tokens" in batch:
        return _nonnegative_int(batch["num_tokens"], "num_tokens")
    if isinstance(batch, torch.Tensor):
        return int(batch.numel())
    if isinstance(batch, (tuple, list)):
        return sum(infer_num_tokens(item) for item in batch)
    raise TypeError(
        "cannot infer token count; pass an object with num_tokens or a Tensor"
    )


# ----------------------------------------------------------------------
# FragmentParamView
# ----------------------------------------------------------------------


@dataclass
class _ParamSlot:
    name: str
    shape: torch.Size
    numel: int
    offset: int


class FragmentParamView:
    """Materializes and scatters a fragment's parameters as one flat tensor.

    Stores per-parameter shapes + offsets so we can:
      - flatten unsharded params -> 1D delta payload,
      - scatter a 1D broadcast back into unsharded params,
    all in fragment dtype.

    The `params_resolver` callable returns the *currently-registered*
    parameter object for a given fully-qualified name. After FSDP2
    unshard the module's named_parameters() exposes unsharded views;
    after reshard it exposes sharded DTensors. We always invoke
    `params_resolver` inside an unshard window so we work on full
    tensors.
    """

    def __init__(
        self,
        cfg: FragmentConfig,
        params_resolver,
        dtype: torch.dtype,
    ) -> None:
        if not isinstance(cfg, FragmentConfig):
            raise TypeError("cfg must be a FragmentConfig")
        if not callable(params_resolver):
            raise TypeError("params_resolver must be callable")
        if not isinstance(dtype, torch.dtype):
            raise TypeError("dtype must be a torch.dtype")
        if not dtype.is_floating_point:
            raise ValueError(f"dtype must be floating point, got {dtype}")
        self._cfg = cfg
        self._resolve = params_resolver
        self._dtype = dtype
        slots: list[_ParamSlot] = []
        offset = 0
        device = None
        for name in cfg.param_names:
            p = self._resolve_param(name)
            if device is None:
                device = p.device
            n = int(p.numel())
            slots.append(
                _ParamSlot(name=name, shape=p.shape, numel=n, offset=offset)
            )
            offset += n
        self._slots = slots
        self._total_numel = offset
        assert device is not None
        self._device = device

    @property
    def numel(self) -> int:
        return self._total_numel

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    @property
    def device(self) -> torch.device:
        return self._device

    def _resolve_param(self, name: str) -> torch.Tensor:
        param = self._resolve(name)
        if not isinstance(param, torch.Tensor):
            raise TypeError(f"parameter {name!r} must resolve to a Tensor")
        if param.numel() <= 0:
            raise ValueError(f"parameter {name!r} must have numel > 0")
        if not param.dtype.is_floating_point:
            raise ValueError(
                f"parameter {name!r} must be floating point, got {param.dtype}"
            )
        return param

    def _resolve_slot_param(self, slot: _ParamSlot) -> torch.Tensor:
        param = self._resolve_param(slot.name)
        if param.shape != slot.shape:
            raise ValueError(
                f"parameter {slot.name!r} shape changed from "
                f"{tuple(slot.shape)} to {tuple(param.shape)}"
            )
        return param

    def snapshot(self) -> torch.Tensor:
        """Capture current parameter values into a flat CPU tensor."""
        out = torch.empty(self._total_numel, dtype=self._dtype, device="cpu")
        for slot in self._slots:
            p = self._resolve_slot_param(slot)
            flat = p.detach().to(dtype=self._dtype, device="cpu").reshape(-1)
            if not torch.isfinite(flat).all().item():
                raise ValueError(f"parameter {slot.name!r} must be finite")
            out[slot.offset:slot.offset + slot.numel].copy_(flat)
        return out

    def write_into_params(self, flat: torch.Tensor) -> None:
        """Copy a flat 1D tensor back into the current parameters in place."""
        if not isinstance(flat, torch.Tensor):
            raise TypeError("write payload must be a Tensor")
        if flat.dim() != 1:
            raise ValueError(f"write expected a 1D tensor, got dim={flat.dim()}")
        if flat.numel() != self._total_numel:
            raise ValueError(
                f"write expected numel {self._total_numel}, got {flat.numel()}"
            )
        if not flat.dtype.is_floating_point:
            raise ValueError(f"write payload must be floating point, got {flat.dtype}")
        if flat.dtype != self._dtype:
            raise ValueError(
                f"write payload dtype {flat.dtype} != fragment dtype {self._dtype}"
            )
        if not torch.isfinite(flat).all().item():
            raise ValueError("write expected only finite values")
        for slot in self._slots:
            p = self._resolve_slot_param(slot)
            src = flat[slot.offset:slot.offset + slot.numel].view(slot.shape)
            with torch.no_grad():
                p.copy_(src.to(dtype=p.dtype, device=p.device))


# ----------------------------------------------------------------------
# LearnerComm
# ----------------------------------------------------------------------


class LearnerComm:
    """Owns the Gloo PG socket for this learner.

    Provides blocking send_* methods (to be called from the training
    thread between inner steps) and a daemon receiver thread that
    parks `recv_msg` calls and posts inbound payloads to per-fragment
    queues.

    Only the *intra-learner rank 0* process holds the PG; other
    intra-learner ranks call into FSDP2 only and never touch this
    object directly.
    """

    def __init__(
        self,
        cfg: DilocoConfig,
        pg: dist.ProcessGroup,
        learner_id: int,
        syncer_rank: int,
        event_log: EventLog,
        codec: Codec | None = None,
    ) -> None:
        if not isinstance(cfg, DilocoConfig):
            raise TypeError("cfg must be a DilocoConfig")
        learner_id = _validate_int(learner_id, "learner_id")
        syncer_rank = _validate_int(syncer_rank, "syncer_rank")
        if not (0 <= learner_id < cfg.num_learners_M):
            raise ValueError(
                f"learner_id must be in [0, {cfg.num_learners_M}); got {learner_id}"
            )
        if syncer_rank < 0:
            raise ValueError(f"syncer_rank must be >= 0, got {syncer_rank}")
        if not hasattr(event_log, "log") or not callable(event_log.log):
            raise TypeError("event_log must provide a callable log method")
        if codec is not None and (
            not hasattr(codec, "encode_delta")
            or not callable(codec.encode_delta)
            or not hasattr(codec, "decode_delta")
            or not callable(codec.decode_delta)
        ):
            raise TypeError("codec must provide encode_delta and decode_delta")
        self._cfg = cfg
        self._pg = pg
        self._learner_id = learner_id
        self._syncer_rank = syncer_rank
        self._evt = event_log
        self._codec = codec or IdentityCodec()
        self._payload_dtype = payload_dtype_from_name(cfg.payload_dtype)
        self._stop = threading.Event()
        self._kill_requested = threading.Event()
        self._protocol_errors = 0
        self._fragment_ids = {frag.fragment_id for frag in cfg.fragments}
        # Most recent broadcast/resync for each fragment (consumed by training thread).
        self._inbound_lock = threading.Lock()
        self._inbound: dict[int, tuple[int, torch.Tensor, MsgType]] = {}
        # Counters for heartbeats. Updated by training thread.
        self._counter_lock = threading.Lock()
        self._tokens_seen = 0
        self._steps_taken = 0
        self._last_round_sent = 0
        self._pending_send_lock = threading.Lock()
        self._pending_sends: dict[
            int, tuple[int, PendingMessage | list[dist.Work]]
        ] = {}
        self._receiver: threading.Thread | None = None
        self._heartbeat: threading.Thread | None = None
        self._receiver_started = False
        self._heartbeat_started = False

    # ---- public training-thread API -----------------------------------

    def start(self) -> None:
        self._receiver = threading.Thread(
            target=self._receiver_loop, name="diloco-learner-rx", daemon=True
        )
        self._heartbeat = threading.Thread(
            target=self._heartbeat_loop, name="diloco-learner-hb", daemon=True
        )
        self._receiver.start()
        self._receiver_started = True
        self._evt.log(
            "learner_started",
            config=config_to_log_dict(self._cfg),
            config_fingerprint=config_fingerprint(self._cfg),
        )
        try:
            self.send_hello()
        except Exception:
            self._stop.set()
            self._join_background_threads()
            raise
        self._heartbeat.start()
        self._heartbeat_started = True

    def stop(self) -> None:
        self._stop.set()
        self._reap_all_pending_sends()
        self.send_goodbye()
        self._join_background_threads()

    def _join_background_threads(self) -> None:
        join_timeout_s = max(0.1, self._cfg.learner_timeout_s)
        current = threading.current_thread()
        for thread, started in (
            (self._receiver, self._receiver_started),
            (self._heartbeat, self._heartbeat_started),
        ):
            if thread is None or thread is current or not started:
                continue
            thread.join(timeout=join_timeout_s)

    def update_counters(self, tokens_delta: int, steps_delta: int = 1) -> None:
        tokens_delta = _nonnegative_int(tokens_delta, "tokens_delta")
        steps_delta = _nonnegative_int(steps_delta, "steps_delta")
        if steps_delta <= 0:
            raise ValueError(f"steps_delta must be > 0, got {steps_delta}")
        with self._counter_lock:
            self._tokens_seen += tokens_delta
            self._steps_taken += steps_delta

    def snapshot_counters(self) -> tuple[int, int]:
        with self._counter_lock:
            return self._tokens_seen, self._steps_taken

    def note_round(self, round_id: int) -> None:
        round_id = _nonnegative_int(round_id, "round_id")
        with self._counter_lock:
            self._last_round_sent = max(self._last_round_sent, round_id)

    def kill_requested(self) -> bool:
        return self._kill_requested.is_set()

    def log_inner_step(
        self,
        step_idx: int,
        tokens_in_batch: int,
        loss: float | None = None,
    ) -> None:
        step_idx = _nonnegative_int(step_idx, "step_idx")
        tokens_in_batch = _nonnegative_int(tokens_in_batch, "tokens_in_batch")
        loss = _validate_optional_loss(loss)
        tokens, steps = self.snapshot_counters()
        fields: dict[str, object] = {
            "step": step_idx,
            "tokens": tokens,
            "tokens_in_batch": tokens_in_batch,
            "steps": steps,
        }
        if loss is not None:
            fields["loss"] = loss
        self._evt.log("inner_step", **fields)

    def log_oom(self, resync_requested: bool) -> None:
        if not isinstance(resync_requested, bool):
            raise TypeError("resync_requested must be a bool")
        tokens, steps = self.snapshot_counters()
        self._evt.log(
            "oom",
            tokens=tokens,
            steps=steps,
            resync_requested=resync_requested,
        )

    def log_fatal(self, error: BaseException) -> None:
        if not isinstance(error, BaseException):
            raise TypeError("error must be a BaseException")
        tokens, steps = self.snapshot_counters()
        self._evt.log(
            "fatal",
            tokens=tokens,
            steps=steps,
            error=str(error),
        )

    def log_stale_inbound_apply(
        self,
        fragment_id: int,
        round_id: int,
        current_round_id: int,
        adopted_round_id: int,
        msg_type: MsgType,
    ) -> None:
        fragment_id = _nonnegative_int(fragment_id, "fragment_id")
        round_id = _nonnegative_int(round_id, "round_id")
        current_round_id = _nonnegative_int(current_round_id, "current_round_id")
        adopted_round_id = _nonnegative_int(adopted_round_id, "adopted_round_id")
        msg_type = _validate_inbound_msg_type(msg_type, "msg_type")
        self._evt.log(
            "stale_fragment_apply",
            fragment_id=fragment_id,
            round_id=round_id,
            current_round_id=current_round_id,
            adopted_round_id=adopted_round_id,
            msg_type=msg_type.name,
        )

    def log_inbound_apply_failed(
        self,
        fragment_id: int,
        round_id: int,
        adopted_round_id: int,
        msg_type: MsgType,
        error: BaseException,
    ) -> None:
        fragment_id = _nonnegative_int(fragment_id, "fragment_id")
        round_id = _nonnegative_int(round_id, "round_id")
        adopted_round_id = _nonnegative_int(adopted_round_id, "adopted_round_id")
        msg_type = _validate_inbound_msg_type(msg_type, "msg_type")
        if not isinstance(error, BaseException):
            raise TypeError("error must be a BaseException")
        self._evt.log(
            "inbound_apply_failed",
            fragment_id=fragment_id,
            round_id=round_id,
            adopted_round_id=adopted_round_id,
            msg_type=msg_type.name,
            error=str(error),
        )

    def send_hello(self) -> None:
        hdr = Header(msg_type=MsgType.HELLO, learner_id=self._learner_id)
        send_msg(
            self._pg,
            self._syncer_rank,
            hdr,
            payload=None,
            timeout_s=self._cfg.learner_timeout_s,
        )
        self._evt.log("hello_sent")

    def send_goodbye(self) -> None:
        hdr = Header(msg_type=MsgType.GOODBYE, learner_id=self._learner_id)
        try:
            send_msg(
                self._pg,
                self._syncer_rank,
                hdr,
                payload=None,
                timeout_s=self._cfg.learner_timeout_s,
            )
        except Exception as e:  # noqa: BLE001
            self._evt.log("goodbye_send_failed", error=str(e))
            return
        self._evt.log("goodbye_sent")

    def send_fragment_delta(
        self,
        fragment_id: int,
        round_id: int,
        delta_flat: torch.Tensor,
    ) -> None:
        fragment_id = _validate_int(fragment_id, "fragment_id")
        round_id = _validate_int(round_id, "round_id")
        if not isinstance(delta_flat, torch.Tensor):
            raise TypeError("delta_flat must be a Tensor")
        if fragment_id not in self._fragment_ids:
            raise ValueError(f"unknown fragment_id {fragment_id}")
        if round_id < 0:
            raise ValueError(f"round_id must be >= 0, got {round_id}")
        if delta_flat.dim() != 1:
            raise ValueError(f"delta_flat must be 1D, got dim={delta_flat.dim()}")
        if not delta_flat.dtype.is_floating_point:
            raise ValueError(
                f"delta_flat must be floating point, got {delta_flat.dtype}"
            )
        if delta_flat.dtype != self._payload_dtype:
            raise ValueError(
                f"delta_flat dtype {delta_flat.dtype} != payload dtype "
                f"{self._payload_dtype}"
            )
        if not torch.isfinite(delta_flat).all().item():
            raise ValueError("delta_flat must contain only finite values")
        self._reap_pending_send(fragment_id)
        tokens, steps = self.snapshot_counters()
        payload = validate_encoded_payload(self._codec.encode_delta(delta_flat))
        hdr = Header(
            msg_type=MsgType.FRAGMENT_DELTA,
            learner_id=self._learner_id,
            round=round_id,
            tokens=tokens,
            steps=steps,
            fragment_id=fragment_id,
            payload_numel=payload.numel(),
            payload_dtype_code=dtype_code(payload.dtype),
        )
        works = isend_msg(self._pg, self._syncer_rank, hdr, payload)
        with self._pending_send_lock:
            self._pending_sends[fragment_id] = (round_id, works)
        with self._counter_lock:
            self._last_round_sent = max(self._last_round_sent, round_id)
        self._evt.log(
            "fragment_delta_sent",
            fragment_id=fragment_id,
            round_id=round_id,
            tokens=tokens,
            steps=steps,
            numel=delta_flat.numel(),
            encoded_numel=payload.numel(),
        )
        self._evt.log(
            "fragment_sent",
            fragment_id=fragment_id,
            round_id=round_id,
            tokens=tokens,
            steps=steps,
            numel=delta_flat.numel(),
            encoded_numel=payload.numel(),
        )

    def _reap_pending_send(self, fragment_id: int) -> None:
        with self._pending_send_lock:
            pending = self._pending_sends.pop(fragment_id, None)
        if pending is None:
            return
        round_id, works = pending
        wait_works(
            works,
            timeout_s=self._cfg.learner_timeout_s,
            description=(
                f"fragment {fragment_id} round {round_id} send "
                f"from learner {self._learner_id}"
            ),
        )
        self._evt.log(
            "fragment_send_reaped",
            fragment_id=fragment_id,
            round_id=round_id,
        )

    def _reap_all_pending_sends(self) -> None:
        with self._pending_send_lock:
            fragment_ids = list(self._pending_sends)
        for fragment_id in fragment_ids:
            try:
                self._reap_pending_send(fragment_id)
            except Exception as e:  # noqa: BLE001
                self._evt.log(
                    "fragment_send_reap_failed",
                    fragment_id=fragment_id,
                    error=str(e),
                )

    def pop_inbound(
        self, fragment_id: int
    ) -> tuple[int, torch.Tensor, MsgType] | None:
        """Atomically take the latest inbound update for a fragment."""
        with self._inbound_lock:
            return self._inbound.pop(fragment_id, None)

    def _record_protocol_error(self, error: str, **fields: object) -> None:
        self._protocol_errors += 1
        self._evt.log(
            "corrupt_msg",
            error=error,
            protocol_error_count=self._protocol_errors,
            protocol_error_threshold=_PROTOCOL_ERROR_THRESHOLD,
            **fields,
        )
        if self._protocol_errors >= _PROTOCOL_ERROR_THRESHOLD:
            self._kill_requested.set()
            self._stop.set()

    # ---- background threads -------------------------------------------

    def _receiver_loop(self) -> None:
        while not self._stop.is_set():
            try:
                header, payload, _src = recv_msg(
                    self._pg,
                    src=self._syncer_rank,
                    timeout_s=self._cfg.learner_timeout_s,
                )
            except LearnerCommTimeout:
                continue
            except (CorruptMessageError, VersionMismatchError) as e:
                if self._stop.is_set():
                    return
                self._record_protocol_error(str(e))
                continue
            except RuntimeError as e:
                if self._stop.is_set():
                    return
                self._evt.log("recv_error", error=str(e))
                continue
            if self._stop.is_set():
                return
            mt = header.msg_type
            if mt in (MsgType.FRAGMENT_BCAST, MsgType.RESYNC):
                self._store_inbound_update(header, payload, mt)
            elif mt == MsgType.KILL:
                self._kill_requested.set()
                self._evt.log("kill_received")
                self._stop.set()
                return
            else:
                self._record_protocol_error(
                    f"unexpected msg_type {int(mt)} from syncer"
                )

    def _store_inbound_update(
        self,
        header: Header,
        payload: torch.Tensor | None,
        msg_type: MsgType,
    ) -> None:
        msg_type = _validate_msg_type(msg_type, "msg_type")
        if msg_type not in (MsgType.FRAGMENT_BCAST, MsgType.RESYNC):
            self._record_protocol_error(
                f"unexpected inbound msg_type {int(msg_type)}",
                msg_type=int(msg_type),
                fragment_id=header.fragment_id,
            )
            return
        if header.learner_id != self._learner_id:
            self._record_protocol_error(
                (
                    f"learner_id mismatch: header={header.learner_id}, "
                    f"local={self._learner_id}"
                )
            )
            return
        if header.fragment_id not in self._fragment_ids:
            self._record_protocol_error(
                f"unknown fragment_id {header.fragment_id}",
            )
            return
        if payload is None:
            self._record_protocol_error(
                f"{msg_type.name} missing payload",
                fragment_id=header.fragment_id,
            )
            return
        try:
            payload = self._codec.decode_delta(payload)
            if not isinstance(payload, torch.Tensor):
                raise TypeError("decoded payload must be a Tensor")
            if payload.dim() != 1:
                raise ValueError(f"decoded payload must be 1D; got dim={payload.dim()}")
            if payload.dtype != self._payload_dtype:
                raise ValueError(
                    f"decoded payload dtype {payload.dtype} != payload dtype "
                    f"{self._payload_dtype}"
                )
            if not torch.isfinite(payload).all().item():
                raise ValueError("decoded payload must contain only finite values")
        except (TypeError, ValueError, RuntimeError) as e:
            self._record_protocol_error(
                f"invalid inbound fragment update: {e}",
                fragment_id=header.fragment_id,
            )
            return
        with self._inbound_lock:
            existing = self._inbound.get(header.fragment_id)
            existing_adopted_round = (
                None
                if existing is None
                else _adopted_round_id(existing[0], existing[2])
            )
            new_adopted_round = _adopted_round_id(header.round, msg_type)
            if (
                existing_adopted_round is not None
                and (
                    new_adopted_round < existing_adopted_round
                    or (
                        new_adopted_round == existing_adopted_round
                        and not (
                            existing[2] == MsgType.FRAGMENT_BCAST
                            and msg_type == MsgType.RESYNC
                        )
                    )
                )
            ):
                self._evt.log(
                    "stale_fragment_inbound",
                    fragment_id=header.fragment_id,
                    round_id=header.round,
                    current_round_id=existing[0],
                    adopted_round_id=new_adopted_round,
                    current_adopted_round_id=existing_adopted_round,
                    msg_type=msg_type.name,
                )
                return
            self._inbound[header.fragment_id] = (header.round, payload, msg_type)
        self._protocol_errors = 0
        self._evt.log(
            "fragment_inbound",
            fragment_id=header.fragment_id,
            round_id=header.round,
            msg_type=msg_type.name,
        )
        self._evt.log(
            "fragment_received",
            fragment_id=header.fragment_id,
            round_id=header.round,
            msg_type=msg_type.name,
            numel=payload.numel(),
        )
        if msg_type == MsgType.RESYNC:
            self._evt.log(
                "resync",
                fragment_id=header.fragment_id,
                round_id=header.round,
                numel=payload.numel(),
            )

    def _heartbeat_loop(self) -> None:
        while not self._stop.is_set():
            self._stop.wait(self._cfg.heartbeat_interval_s)
            if self._stop.is_set():
                return
            tokens, steps = self.snapshot_counters()
            with self._counter_lock:
                round_id = self._last_round_sent
            hdr = Header(
                msg_type=MsgType.HEARTBEAT,
                learner_id=self._learner_id,
                round=round_id,
                tokens=tokens,
                steps=steps,
            )
            try:
                send_msg(
                    self._pg,
                    self._syncer_rank,
                    hdr,
                    payload=None,
                    timeout_s=self._cfg.learner_timeout_s,
                )
            except Exception as e:  # noqa: BLE001
                if self._stop.is_set():
                    return
                self._evt.log("heartbeat_send_failed", error=str(e))


# ----------------------------------------------------------------------
# DilocoLearner
# ----------------------------------------------------------------------


class DilocoLearner:
    """High-level glue that the training loop calls into.

    Lifecycle:
      learner = DilocoLearner(model, cfg, ...)
      learner.start()
      for batch in data_loader:
          loss = forward_backward(batch)
          inner_optimizer.step()
          inner_optimizer.zero_grad()
          learner.on_inner_step(step_idx, batch.num_tokens, loss=float(loss))
      learner.stop()

    `on_inner_step` is the only required hook. It (a) updates counters,
    (b) sends fragment deltas that are due this step, (c) applies any
    inbound broadcasts.
    """

    def __init__(
        self,
        model: nn.Module,
        cfg: DilocoConfig,
        comm: LearnerComm,
        intra_pg: dist.ProcessGroup | None,
        is_pg_root: bool,
        payload_dtype: torch.dtype | None = None,
    ) -> None:
        if not isinstance(model, nn.Module):
            raise TypeError("model must be an nn.Module")
        if not isinstance(cfg, DilocoConfig):
            raise TypeError("cfg must be a DilocoConfig")
        required_comm_methods = (
            "start",
            "stop",
            "update_counters",
            "note_round",
            "kill_requested",
            "log_inner_step",
            "pop_inbound",
            "send_fragment_delta",
            "send_hello",
            "log_oom",
            "log_fatal",
            "log_stale_inbound_apply",
            "log_inbound_apply_failed",
        )
        if any(
            not hasattr(comm, method) or not callable(getattr(comm, method))
            for method in required_comm_methods
        ):
            raise TypeError("comm must provide DilocoLearner communication methods")
        if not isinstance(is_pg_root, bool):
            raise TypeError("is_pg_root must be a bool")
        if payload_dtype is not None:
            if not isinstance(payload_dtype, torch.dtype):
                raise TypeError("payload_dtype must be a torch.dtype")
            if not payload_dtype.is_floating_point:
                raise ValueError(
                    f"payload_dtype must be floating point, got {payload_dtype}"
                )
        self._model = model
        self._cfg = cfg
        self._comm = comm
        self._intra_pg = intra_pg
        self._is_pg_root = is_pg_root
        self._payload_dtype = (
            payload_dtype
            if payload_dtype is not None
            else payload_dtype_from_name(cfg.payload_dtype)
        )

        # Build fragment views and theta_last_synced snapshots.
        self._views: dict[int, FragmentParamView] = {}
        self._theta_last_synced: dict[int, torch.Tensor] = {}
        self._round_id: dict[int, int] = {}
        self._resync_pending_fragment_ids: set[int] = set()
        self._resync_request_pending = False

        # Open an unshard window to size views and capture initial theta.
        self._with_unshard(self._build_views_and_baseline)

    # ------------------------------------------------------------------

    def _with_unshard(self, fn) -> None:
        """Call fn while parameters are unsharded; reshard afterwards.

        Falls back to a no-op wrapper if the module isn't FSDP2-wrapped
        (e.g. for unit tests on a plain nn.Module).
        """
        unshard = getattr(self._model, "unshard", None)
        reshard = getattr(self._model, "reshard", None)
        if callable(unshard) and callable(reshard):
            unshard(async_op=False)
            try:
                fn()
            finally:
                reshard()
        else:
            fn()

    def _resolve_param(self, name: str) -> torch.Tensor:
        try:
            return dict(self._model.named_parameters())[name]
        except KeyError as e:
            raise KeyError(f"parameter {name!r} not found in model") from e

    def _build_views_and_baseline(self) -> None:
        for frag in self._cfg.fragments:
            view = FragmentParamView(
                cfg=frag,
                params_resolver=self._resolve_param,
                dtype=self._payload_dtype,
            )
            self._views[frag.fragment_id] = view
            self._theta_last_synced[frag.fragment_id] = view.snapshot()
            self._round_id[frag.fragment_id] = 0

    # ------------------------------------------------------------------

    def start(self) -> None:
        if self._is_pg_root:
            self._comm.start()

    def stop(self) -> None:
        if self._is_pg_root:
            self._comm.stop()

    def fragment_numel(self, fragment_id: int) -> int:
        fragment_id = _validate_int(fragment_id, "fragment_id")
        if fragment_id not in self._views:
            raise ValueError(f"unknown fragment_id {fragment_id}")
        return self._views[fragment_id].numel

    def fragment_state_dict(self) -> dict[str, object]:
        """Return CPU checkpoint state for learner-side fragment tracking."""
        return {
            "fragments": {
                fid: {
                    "round_id": self._round_id[fid],
                    "theta_last_synced": theta.detach().to("cpu", copy=True),
                }
                for fid, theta in self._theta_last_synced.items()
            },
        }

    def load_fragment_state_dict(
        self,
        state: dict[str, object],
        *,
        require_resync: bool = False,
    ) -> None:
        """Restore learner fragment baselines after model state is loaded."""
        if not isinstance(require_resync, bool):
            raise TypeError("require_resync must be a bool")
        if not isinstance(state, dict):
            raise TypeError("checkpoint learner state must be a dict")
        if "fragments" not in state:
            raise ValueError("checkpoint learner state missing field: fragments")
        fragments = state["fragments"]
        if not isinstance(fragments, dict):
            raise TypeError("checkpoint fragments must be a dict")
        for fid in fragments:
            _validate_int(fid, "checkpoint fragment_id")
        if set(fragments) != set(self._views):
            raise ValueError(
                "checkpoint fragments do not match learner fragments: "
                f"checkpoint={sorted(fragments)}, "
                f"learner={sorted(self._views)}"
            )
        restored: dict[int, tuple[int, torch.Tensor]] = {}
        for fid, fragment_state in fragments.items():
            if not isinstance(fragment_state, dict):
                raise TypeError("checkpoint fragment state must be a dict")
            required = {"round_id", "theta_last_synced"}
            missing = required.difference(fragment_state)
            if missing:
                raise ValueError(
                    f"checkpoint fragment state missing fields: {sorted(missing)}"
                )
            theta = fragment_state["theta_last_synced"]
            if not isinstance(theta, torch.Tensor):
                raise TypeError("checkpoint theta_last_synced must be a Tensor")
            view = self._views[fid]
            if theta.dim() != 1:
                raise ValueError(
                    f"checkpoint fragment {fid} theta_last_synced must be 1D; "
                    f"got dim={theta.dim()}"
                )
            if theta.numel() != view.numel:
                raise ValueError(
                    f"checkpoint fragment {fid} numel {theta.numel()} != "
                    f"learner fragment numel {view.numel}"
                )
            if not theta.dtype.is_floating_point:
                raise ValueError(
                    f"checkpoint fragment {fid} theta_last_synced must be "
                    f"floating point, got {theta.dtype}"
                )
            if theta.dtype != self._payload_dtype:
                raise ValueError(
                    f"checkpoint fragment {fid} theta_last_synced dtype "
                    f"{theta.dtype} != payload dtype {self._payload_dtype}"
                )
            if not torch.isfinite(theta).all().item():
                raise ValueError(
                    f"checkpoint fragment {fid} theta_last_synced must be finite"
                )
            round_id = _validate_int(fragment_state["round_id"], "checkpoint round_id")
            if round_id < 0:
                raise ValueError(
                    f"checkpoint fragment {fid} round_id must be >= 0, "
                    f"got {round_id}"
                )
            restored[fid] = (
                round_id,
                theta.reshape(-1).to(
                    dtype=self._payload_dtype,
                    device="cpu",
                    copy=True,
                ),
            )
        for fid, (round_id, theta) in restored.items():
            self._theta_last_synced[fid] = theta
            self._round_id[fid] = round_id
        if require_resync:
            self._resync_pending_fragment_ids = set(self._views)
            self._resync_request_pending = True

    def on_inner_step(
        self,
        step_idx: int,
        tokens_in_batch: int,
        loss: float | None = None,
    ) -> None:
        """Call between inner steps.

        Order of operations matters:
          1. Update counters.
          2. Apply any inbound broadcasts that arrived since last step.
             These update theta_last_synced and the live params.
          3. Send deltas for fragments whose stagger fires at this step.
        """
        step_idx = _nonnegative_int(step_idx, "step_idx")
        tokens_in_batch = _nonnegative_int(tokens_in_batch, "tokens_in_batch")
        loss = _validate_optional_loss(loss)
        if self._is_pg_root and self._comm.kill_requested():
            sys.exit(LEARNER_FATAL_EXIT_CODE)
        if self._is_pg_root:
            self._comm.update_counters(tokens_delta=tokens_in_batch, steps_delta=1)
            self._comm.log_inner_step(step_idx, tokens_in_batch, loss=loss)
        self._apply_inbound()
        if self._is_pg_root and self._comm.kill_requested():
            sys.exit(LEARNER_FATAL_EXIT_CODE)
        if (
            self._is_pg_root
            and self._resync_pending_fragment_ids
            and self._resync_request_pending
        ):
            self._request_resync()
        self._maybe_send_deltas(step_idx)

    # ---- inbound -------------------------------------------------------

    def _apply_inbound(self) -> None:
        """Apply any pending fragment broadcasts.

        Only the PG-root learner rank receives messages; it then
        broadcasts the new values over the intra-learner PG so all
        intra-learner ranks agree before doing the in-place copy.
        """
        for fid, view in self._views.items():
            payload: torch.Tensor | None = None
            new_round = self._round_id[fid]
            msg_type = MsgType.FRAGMENT_BCAST
            if self._is_pg_root:
                got = self._comm.pop_inbound(fid)
                if got is not None:
                    new_round, payload, msg_type = got
            # Intra-learner sync of (have_update, round, msg_type, payload).
            if self._intra_pg is not None:
                broadcast_device = view.device
                flag = torch.tensor(
                    [1 if payload is not None else 0, new_round, int(msg_type)],
                    dtype=torch.int64,
                    device=broadcast_device,
                )
                dist.broadcast(flag, src=0, group=self._intra_pg)
                have = bool(flag[0].item())
                new_round = int(flag[1].item())
                msg_type = MsgType(int(flag[2].item()))
                if have:
                    if payload is None:
                        payload = torch.empty(
                            view.numel,
                            dtype=self._payload_dtype,
                            device=broadcast_device,
                        )
                    else:
                        payload = payload.to(device=broadcast_device)
                    dist.broadcast(payload, src=0, group=self._intra_pg)
                else:
                    payload = None
            if payload is None:
                continue
            adopted_round = _adopted_round_id(new_round, msg_type)
            if msg_type == MsgType.FRAGMENT_BCAST and (
                adopted_round <= self._round_id[fid]
            ):
                self._comm.log_stale_inbound_apply(
                    fragment_id=fid,
                    round_id=new_round,
                    current_round_id=self._round_id[fid],
                    adopted_round_id=adopted_round,
                    msg_type=msg_type,
                )
                continue
            try:
                self._with_unshard(lambda v=view, p=payload: v.write_into_params(p))
            except (TypeError, ValueError, RuntimeError) as e:
                self._comm.log_inbound_apply_failed(
                    fragment_id=fid,
                    round_id=new_round,
                    adopted_round_id=adopted_round,
                    msg_type=msg_type,
                    error=e,
                )
                if msg_type == MsgType.RESYNC:
                    self._resync_pending_fragment_ids.add(fid)
                    self._resync_request_pending = True
                continue
            self._theta_last_synced[fid] = payload.detach().to("cpu", copy=True)
            if msg_type == MsgType.RESYNC:
                self._round_id[fid] = new_round
                self._resync_pending_fragment_ids.discard(fid)
            else:
                self._round_id[fid] = new_round + 1
            if self._is_pg_root:
                self._comm.note_round(self._round_id[fid])

    # ---- outbound ------------------------------------------------------

    def _maybe_send_deltas(self, step_idx: int) -> None:
        if not self._is_pg_root:
            return
        for frag in self._cfg.fragments:
            if not frag.is_due(step_idx):
                continue
            if frag.fragment_id in self._resync_pending_fragment_ids:
                continue
            view = self._views[frag.fragment_id]
            round_id = self._round_id[frag.fragment_id]
            current = None

            def _capture(v=view) -> None:
                nonlocal current
                current = v.snapshot()

            self._with_unshard(_capture)
            assert current is not None
            delta = current - self._theta_last_synced[frag.fragment_id]
            self._comm.send_fragment_delta(
                fragment_id=frag.fragment_id,
                round_id=round_id,
                delta_flat=delta,
            )

    # ---- recovery ------------------------------------------------------

    def reset_after_exception(self) -> None:
        """Call from the training loop on OOM or kindred fault."""
        reset = getattr(self._model, "reset_iter_state", None)
        if callable(reset):
            reset()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._resync_pending_fragment_ids = set(self._views)
        # Force a Resync from the syncer: requeue a HELLO.
        if self._is_pg_root:
            resync_requested = self._request_resync()
            self._comm.log_oom(resync_requested=resync_requested)

    def _request_resync(self) -> bool:
        try:
            self._comm.send_hello()
        except Exception as e:  # noqa: BLE001
            _log.warning("failed to request learner resync after exception: %s", e)
            self._resync_request_pending = True
            return False
        self._resync_request_pending = False
        return True

    def handle_step_exception(self, error: BaseException) -> None:
        if isinstance(error, torch.cuda.OutOfMemoryError):
            self.reset_after_exception()
            return
        is_comm_error = isinstance(error, (LearnerCommTimeout, RuntimeError))
        if is_comm_error and is_nccl_error(error):
            if self._is_pg_root:
                self._comm.log_fatal(error)
            sys.exit(LEARNER_FATAL_EXIT_CODE)
        raise error
