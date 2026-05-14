"""Wire protocol between learners and the syncer.

Each message is a fixed-size header (52 bytes) sent as a CPU uint8
tensor, optionally followed by a variable-size 1D payload tensor.

The header is endian-explicit (struct format) so producers and
consumers agree regardless of host endianness.
"""

from __future__ import annotations

import enum
import math
import struct
import time
from dataclasses import dataclass
from datetime import timedelta
from typing import Protocol

import torch
import torch.distributed as dist

from torch.distributed._composable.experimental.decoupled_diloco.config import (
    MAGIC,
    PROTOCOL_VERSION,
)


# Header layout (little-endian):
#   uint32 magic
#   uint16 version
#   uint16 msg_type
#   uint32 learner_id
#   uint32 fragment_id   (0xFFFFFFFF = no fragment)
#   uint64 round
#   uint64 tokens
#   uint64 steps
#   uint64 payload_numel
#   uint16 payload_dtype_code
#   uint8  flags
#   uint8  reserved
HEADER_FMT = "<IHHIIQQQQHBB"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
NO_FRAGMENT = 0xFFFFFFFF
_UINT8_MAX = 0xFF
_UINT16_MAX = 0xFFFF
_UINT32_MAX = 0xFFFFFFFF
_UINT64_MAX = 0xFFFFFFFFFFFFFFFF


class MsgType(enum.IntEnum):
    HELLO = 1
    HEARTBEAT = 2
    FRAGMENT_DELTA = 3
    FRAGMENT_BCAST = 4
    RESYNC = 5
    GOODBYE = 6
    KILL = 7


# A small, stable mapping of supported payload dtypes. We do *not* use
# torch's internal dtype-to-int APIs because they aren't part of the
# stable interface.
_DTYPE_TO_CODE: dict[torch.dtype, int] = {
    torch.float32: 1,
    torch.float16: 2,
    torch.bfloat16: 3,
    torch.float64: 4,
    torch.int64: 5,
    torch.uint8: 6,
}
_CODE_TO_DTYPE: dict[int, torch.dtype] = {v: k for k, v in _DTYPE_TO_CODE.items()}


def dtype_code(dtype: torch.dtype) -> int:
    if not isinstance(dtype, torch.dtype):
        raise TypeError("dtype must be a torch.dtype")
    try:
        return _DTYPE_TO_CODE[dtype]
    except KeyError as e:
        raise ValueError(f"unsupported payload dtype {dtype}") from e


def code_dtype(code: int) -> torch.dtype:
    code = _validate_int(code, "payload dtype code")
    try:
        return _CODE_TO_DTYPE[code]
    except KeyError as e:
        raise ValueError(f"unknown payload dtype code {code}") from e


class CorruptMessageError(RuntimeError):
    def __init__(self, message: str, src: int | None = None) -> None:
        super().__init__(message)
        self.src = src


class VersionMismatchError(RuntimeError):
    def __init__(self, message: str, src: int | None = None) -> None:
        super().__init__(message)
        self.src = src


class LearnerCommTimeout(TimeoutError):
    pass


class Codec(Protocol):
    def encode_delta(self, delta: torch.Tensor) -> torch.Tensor:
        ...

    def decode_delta(self, encoded: torch.Tensor) -> torch.Tensor:
        ...


class IdentityCodec:
    def encode_delta(self, delta: torch.Tensor) -> torch.Tensor:
        return delta

    def decode_delta(self, encoded: torch.Tensor) -> torch.Tensor:
        return encoded


def validate_encoded_payload(payload: object, name: str = "encoded payload") -> torch.Tensor:
    if not isinstance(payload, torch.Tensor):
        raise TypeError(f"{name} must be a Tensor")
    if payload.dim() != 1:
        raise ValueError(f"{name} must be 1D; got dim={payload.dim()}")
    dtype_code(payload.dtype)
    if not torch.isfinite(payload).all().item():
        raise ValueError(f"{name} must contain only finite values")
    return payload


def _validate_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    return value


def _validate_real(value: object, name: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    return value


def _validate_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool")
    return value


def _validate_name(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not value.strip():
        raise ValueError(f"{name} must be non-empty")
    if value != value.strip():
        raise ValueError(f"{name} must not have surrounding whitespace")
    return value


def _validate_rank(value: object, name: str) -> int:
    rank = _validate_int(value, name)
    if rank < 0:
        raise ValueError(f"{name} must be >= 0")
    return rank


def _is_timeout_runtime_error(error: RuntimeError) -> bool:
    msg = str(error).lower()
    return "timeout" in msg or "timed out" in msg


@dataclass(frozen=True)
class PendingMessage:
    works: list[dist.Work]
    buffers: tuple[torch.Tensor, ...]


@dataclass
class Header:
    msg_type: MsgType
    learner_id: int
    round: int = 0
    tokens: int = 0
    steps: int = 0
    fragment_id: int = NO_FRAGMENT
    payload_numel: int = 0
    payload_dtype_code: int = 0
    flags: int = 0

    def __post_init__(self) -> None:
        msg_type = _validate_int(self.msg_type, "msg_type")
        try:
            self.msg_type = MsgType(msg_type)
        except ValueError as e:
            raise ValueError(f"unknown msg_type {msg_type}") from e
        for field_name, max_value in (
            ("learner_id", _UINT32_MAX),
            ("fragment_id", _UINT32_MAX),
            ("round", _UINT64_MAX),
            ("tokens", _UINT64_MAX),
            ("steps", _UINT64_MAX),
            ("payload_numel", _UINT64_MAX),
            ("payload_dtype_code", _UINT16_MAX),
            ("flags", _UINT8_MAX),
        ):
            value = _validate_int(getattr(self, field_name), field_name)
            if not (0 <= value <= max_value):
                raise ValueError(
                    f"{field_name} must be in [0, {max_value}], got {value}"
                )
        if self.flags != 0:
            raise ValueError(f"flags must be 0, got {self.flags}")
        if self.payload_numel == 0 and self.payload_dtype_code != 0:
            raise ValueError("payload_dtype_code must be 0 when payload_numel is 0")
        if self.payload_numel > 0 and self.payload_dtype_code == 0:
            raise ValueError("payload_dtype_code must be non-zero when payload exists")
        if self.payload_numel > 0:
            code_dtype(self.payload_dtype_code)
        if self.msg_type in (
            MsgType.HELLO,
            MsgType.HEARTBEAT,
            MsgType.GOODBYE,
            MsgType.KILL,
        ):
            if self.fragment_id != NO_FRAGMENT:
                raise ValueError(
                    "fragment_id must be NO_FRAGMENT for control messages"
                )
            if self.payload_numel != 0:
                raise ValueError("payload_numel must be 0 for control messages")
            if (
                self.msg_type != MsgType.HEARTBEAT
                and (self.round != 0 or self.tokens != 0 or self.steps != 0)
            ):
                raise ValueError(
                    "round, tokens, and steps must be 0 for non-heartbeat "
                    "control messages"
                )
        else:
            if self.fragment_id == NO_FRAGMENT:
                raise ValueError("fragment_id must be set for fragment messages")
            if self.payload_numel == 0:
                raise ValueError("payload_numel must be > 0 for fragment messages")

    def pack(self) -> bytes:
        return struct.pack(
            HEADER_FMT,
            MAGIC,
            PROTOCOL_VERSION,
            int(self.msg_type),
            self.learner_id,
            self.fragment_id,
            self.round,
            self.tokens,
            self.steps,
            self.payload_numel,
            self.payload_dtype_code,
            self.flags,
            0,
        )

    @staticmethod
    def unpack(buf: bytes) -> "Header":
        if len(buf) != HEADER_SIZE:
            raise CorruptMessageError(
                f"header buffer wrong size: {len(buf)} != {HEADER_SIZE}"
            )
        (
            magic,
            version,
            msg_type_int,
            learner_id,
            fragment_id,
            rnd,
            tokens,
            steps,
            payload_numel,
            payload_dtype_code,
            flags,
            _reserved,
        ) = struct.unpack(HEADER_FMT, buf)
        if magic != MAGIC:
            raise CorruptMessageError(f"bad magic 0x{magic:08x}")
        if version != PROTOCOL_VERSION:
            raise VersionMismatchError(
                f"protocol version mismatch: peer={version}, local={PROTOCOL_VERSION}"
            )
        if flags != 0:
            raise CorruptMessageError(f"unknown header flags 0x{flags:02x}")
        if _reserved != 0:
            raise CorruptMessageError(
                f"reserved header byte must be zero, got 0x{_reserved:02x}"
            )
        try:
            mt = MsgType(msg_type_int)
        except ValueError as e:
            raise CorruptMessageError(
                f"unknown msg_type {msg_type_int}"
            ) from e
        try:
            return Header(
                msg_type=mt,
                learner_id=learner_id,
                round=rnd,
                tokens=tokens,
                steps=steps,
                fragment_id=fragment_id,
                payload_numel=payload_numel,
                payload_dtype_code=payload_dtype_code,
                flags=flags,
            )
        except ValueError as e:
            raise CorruptMessageError(str(e)) from e


def _bytes_to_uint8_tensor(b: bytes) -> torch.Tensor:
    t = torch.empty(len(b), dtype=torch.uint8)
    # frombuffer requires a writable buffer; pack into a bytearray copy.
    t.copy_(torch.frombuffer(bytearray(b), dtype=torch.uint8))
    return t


def _uint8_tensor_to_bytes(t: torch.Tensor) -> bytes:
    if t.dtype != torch.uint8 or t.dim() != 1:
        raise CorruptMessageError("expected 1D uint8 tensor for header bytes")
    return bytes(t.tolist())


def _validate_payload(header: Header, payload: torch.Tensor | None) -> None:
    if header.payload_numel == 0:
        if payload is not None:
            raise ValueError("payload supplied but header declares no payload")
        return
    if payload is None:
        raise ValueError("header declares a payload but none supplied")
    if not isinstance(payload, torch.Tensor):
        raise TypeError("payload must be a Tensor")
    if payload.dim() != 1:
        raise ValueError(f"payload must be 1D; got dim={payload.dim()}")
    if payload.numel() != header.payload_numel:
        raise ValueError(
            f"payload numel mismatch: header={header.payload_numel}, "
            f"tensor={payload.numel()}"
        )
    expected_dtype = code_dtype(header.payload_dtype_code)
    if payload.dtype != expected_dtype:
        raise ValueError(
            f"payload dtype mismatch: header={expected_dtype}, "
            f"tensor={payload.dtype}"
        )
    if not torch.isfinite(payload).all().item():
        raise ValueError("payload must contain only finite values")


def send_msg(
    pg: dist.ProcessGroup,
    dst: int,
    header: Header,
    payload: torch.Tensor | None,
    group_dst: bool = True,
    timeout_s: float | None = None,
) -> None:
    """Blocking send of header + optional payload.

    The header is transmitted as a uint8 tensor; payload (if any) is
    transmitted as its native dtype. Both go to the same destination
    rank on the given process group.

    `group_dst=True` interprets `dst` as a group-rank (the new API);
    we will fall back to global rank if the binding doesn't accept it.
    """
    dst = _validate_rank(dst, "dst")
    group_dst = _validate_bool(group_dst, "group_dst")
    if timeout_s is not None:
        timeout_s = _validate_real(timeout_s, "timeout_s")
        if timeout_s < 0 or not math.isfinite(timeout_s):
            raise ValueError("timeout_s must be finite and >= 0")
        works = isend_msg(pg, dst, header, payload, group_dst=group_dst)
        wait_works(works, timeout_s, f"send to rank {dst}")
        return

    _validate_payload(header, payload)
    hdr_tensor = _bytes_to_uint8_tensor(header.pack())
    if group_dst:
        try:
            dist.send(hdr_tensor, group_dst=dst, group=pg)
        except TypeError:
            dist.send(hdr_tensor, dst=dst, group=pg)
    else:
        dist.send(hdr_tensor, dst=dst, group=pg)

    if header.payload_numel > 0:
        if group_dst:
            try:
                dist.send(payload, group_dst=dst, group=pg)
            except TypeError:
                dist.send(payload, dst=dst, group=pg)
        else:
            dist.send(payload, dst=dst, group=pg)


def recv_msg(
    pg: dist.ProcessGroup,
    src: int | None = None,
    group_src: bool = True,
    timeout_s: float | None = None,
) -> tuple[Header, torch.Tensor | None, int]:
    """Blocking receive of header + optional payload.

    Returns (header, payload_or_None, actual_src_rank).

    On `CorruptMessageError` / `VersionMismatchError` the header could
    not be parsed; callers should treat the connection as suspect.
    Because we have already consumed the bytes, the caller does NOT
    need to drain a payload.
    """
    if src is not None:
        src = _validate_rank(src, "src")
    group_src = _validate_bool(group_src, "group_src")
    if timeout_s is not None:
        timeout_s = _validate_real(timeout_s, "timeout_s")
        if timeout_s < 0 or not math.isfinite(timeout_s):
            raise ValueError("timeout_s must be finite and >= 0")
        if src is None:
            raise ValueError("timeout_s requires an explicit src")
    hdr_tensor = torch.empty(HEADER_SIZE, dtype=torch.uint8)
    if src is None:
        # dist.recv accepts src=None to receive from any source on
        # backends that support it.
        actual_src = dist.recv(hdr_tensor, group=pg)
        actual_src = _validate_rank(actual_src, "actual_src")
    else:
        _recv_tensor(
            pg,
            hdr_tensor,
            src,
            group_src=group_src,
            timeout_s=timeout_s,
            description=f"header from rank {src}",
        )
        actual_src = src

    try:
        header = Header.unpack(_uint8_tensor_to_bytes(hdr_tensor))
    except (CorruptMessageError, VersionMismatchError) as e:
        e.src = actual_src
        raise

    payload: torch.Tensor | None = None
    if header.payload_numel > 0:
        try:
            dtype = code_dtype(header.payload_dtype_code)
        except ValueError as e:
            raise CorruptMessageError(str(e), src=actual_src) from e
        payload = torch.empty(header.payload_numel, dtype=dtype)
        _recv_tensor(
            pg,
            payload,
            actual_src,
            group_src=group_src if src is not None else False,
            timeout_s=timeout_s,
            description=f"payload from rank {actual_src}",
        )
        try:
            _validate_payload(header, payload)
        except (TypeError, ValueError) as e:
            raise CorruptMessageError(str(e), src=actual_src) from e
    return header, payload, actual_src


def _recv_tensor(
    pg: dist.ProcessGroup,
    tensor: torch.Tensor,
    src: int,
    group_src: bool,
    timeout_s: float | None,
    description: str,
) -> None:
    if timeout_s is None:
        if group_src:
            try:
                dist.recv(tensor, group_src=src, group=pg)
            except TypeError:
                dist.recv(tensor, src=src, group=pg)
        else:
            dist.recv(tensor, src=src, group=pg)
        return
    if group_src:
        try:
            work = dist.irecv(tensor, group_src=src, group=pg)
        except TypeError:
            work = dist.irecv(tensor, src=src, group=pg)
    else:
        work = dist.irecv(tensor, src=src, group=pg)
    wait_works([work], timeout_s, description)


def isend_msg(
    pg: dist.ProcessGroup,
    dst: int,
    header: Header,
    payload: torch.Tensor | None,
    group_dst: bool = True,
) -> PendingMessage:
    """Non-blocking send.

    The returned object keeps send buffers alive until wait_works()
    observes completion.
    """
    dst = _validate_rank(dst, "dst")
    group_dst = _validate_bool(group_dst, "group_dst")
    works: list[dist.Work] = []
    buffers: list[torch.Tensor] = []
    _validate_payload(header, payload)
    hdr_tensor = _bytes_to_uint8_tensor(header.pack())
    buffers.append(hdr_tensor)
    if group_dst:
        try:
            works.append(dist.isend(hdr_tensor, group_dst=dst, group=pg))
        except TypeError:
            works.append(dist.isend(hdr_tensor, dst=dst, group=pg))
    else:
        works.append(dist.isend(hdr_tensor, dst=dst, group=pg))
    if header.payload_numel > 0:
        assert payload is not None
        buffers.append(payload)
        if group_dst:
            try:
                works.append(dist.isend(payload, group_dst=dst, group=pg))
            except TypeError:
                works.append(dist.isend(payload, dst=dst, group=pg))
        else:
            works.append(dist.isend(payload, dst=dst, group=pg))
    return PendingMessage(works=works, buffers=tuple(buffers))


def wait_works(
    works: PendingMessage | list[dist.Work],
    timeout_s: float | None,
    description: str,
) -> None:
    """Wait for c10d Work handles, raising LearnerCommTimeout on timeout."""
    description = _validate_name(description, "description")
    work_list = works.works if isinstance(works, PendingMessage) else works
    if not isinstance(work_list, list):
        raise TypeError("works must be a PendingMessage or list of Work handles")
    if not work_list:
        raise ValueError("works must contain at least one Work handle")
    if timeout_s is not None:
        timeout_s = _validate_real(timeout_s, "timeout_s")
        if timeout_s < 0 or not math.isfinite(timeout_s):
            raise ValueError("timeout_s must be finite and >= 0")
    deadline = None if timeout_s is None else time.monotonic() + timeout_s
    for work in work_list:
        if not hasattr(work, "wait") or not callable(work.wait):
            raise TypeError("work handles must provide a callable wait method")
        remaining_s = None
        if deadline is not None:
            remaining_s = deadline - time.monotonic()
            if remaining_s < 0:
                raise LearnerCommTimeout(
                    f"timed out waiting for {description} after {timeout_s}s"
                )
        timeout = None if remaining_s is None else timedelta(seconds=remaining_s)
        try:
            if timeout is None:
                result = work.wait()
            else:
                result = work.wait(timeout=timeout)
        except TypeError:
            try:
                if timeout is None:
                    result = work.wait()
                else:
                    result = work.wait(remaining_s)
            except RuntimeError as e:
                if _is_timeout_runtime_error(e):
                    raise LearnerCommTimeout(
                        f"timed out waiting for {description} after {timeout_s}s"
                    ) from e
                raise
        except RuntimeError as e:
            if _is_timeout_runtime_error(e):
                raise LearnerCommTimeout(
                    f"timed out waiting for {description} after {timeout_s}s"
                ) from e
            raise
        if result is False:
            raise LearnerCommTimeout(
                f"timed out waiting for {description} after {timeout_s}s"
            )
