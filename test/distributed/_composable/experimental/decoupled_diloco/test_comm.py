"""Unit tests for the wire protocol header pack/unpack."""

from __future__ import annotations

import struct

import torch

from torch.distributed._composable.experimental.decoupled_diloco import (
    comm as comm_mod,
)
from torch.distributed._composable.experimental.decoupled_diloco.comm import (
    HEADER_FMT,
    HEADER_SIZE,
    CorruptMessageError,
    Header,
    IdentityCodec,
    LearnerCommTimeout,
    MsgType,
    NO_FRAGMENT,
    PendingMessage,
    VersionMismatchError,
    code_dtype,
    dtype_code,
    isend_msg,
    recv_msg,
    send_msg,
    validate_encoded_payload,
    _validate_payload,
    wait_works,
)
from torch.distributed._composable.experimental.decoupled_diloco.config import (
    MAGIC,
    PROTOCOL_VERSION,
)
from torch.testing._internal.common_utils import TestCase, run_tests


class TestHeader(TestCase):
    def test_header_size_matches_protocol_layout(self) -> None:
        self.assertEqual(struct.calcsize(HEADER_FMT), HEADER_SIZE)
        self.assertEqual(HEADER_SIZE, 52)

    def test_roundtrip(self) -> None:
        h = Header(
            msg_type=MsgType.FRAGMENT_DELTA,
            learner_id=7,
            round=42,
            tokens=1234,
            steps=10,
            fragment_id=2,
            payload_numel=128,
            payload_dtype_code=dtype_code(torch.float32),
            flags=0,
        )
        buf = h.pack()
        self.assertEqual(len(buf), HEADER_SIZE)
        h2 = Header.unpack(buf)
        self.assertEqual(h2.msg_type, MsgType.FRAGMENT_DELTA)
        self.assertEqual(h2.learner_id, 7)
        self.assertEqual(h2.round, 42)
        self.assertEqual(h2.tokens, 1234)
        self.assertEqual(h2.steps, 10)
        self.assertEqual(h2.fragment_id, 2)
        self.assertEqual(h2.payload_numel, 128)
        self.assertEqual(code_dtype(h2.payload_dtype_code), torch.float32)

    def test_dtype_code_helpers_reject_invalid_types(self) -> None:
        for dtype in (True, "float32"):
            with self.assertRaisesRegex(TypeError, "torch.dtype"):
                dtype_code(dtype)
        for code in (True, 1.0, "1"):
            with self.assertRaisesRegex(TypeError, "payload dtype code"):
                code_dtype(code)

    def test_no_fragment_sentinel(self) -> None:
        h = Header(msg_type=MsgType.HELLO, learner_id=1)
        self.assertEqual(h.fragment_id, NO_FRAGMENT)
        h2 = Header.unpack(h.pack())
        self.assertEqual(h2.fragment_id, NO_FRAGMENT)

    def test_constructor_validates_unsigned_fields(self) -> None:
        with self.assertRaisesRegex(ValueError, "learner_id"):
            Header(msg_type=MsgType.HELLO, learner_id=-1)
        with self.assertRaisesRegex(ValueError, "fragment_id"):
            Header(
                msg_type=MsgType.HELLO,
                learner_id=0,
                fragment_id=NO_FRAGMENT + 1,
            )
        with self.assertRaisesRegex(ValueError, "round"):
            Header(msg_type=MsgType.HELLO, learner_id=0, round=-1)
        with self.assertRaisesRegex(ValueError, "payload_dtype_code"):
            Header(msg_type=MsgType.HELLO, learner_id=0, payload_dtype_code=0x10000)

    def test_constructor_rejects_non_int_scalar_fields(self) -> None:
        for field_name, kwargs in (
            ("msg_type", {"msg_type": True}),
            ("msg_type", {"msg_type": 1.0}),
            ("learner_id", {"learner_id": True}),
            ("learner_id", {"learner_id": 1.0}),
            ("fragment_id", {"fragment_id": True}),
            ("round", {"round": True}),
            ("tokens", {"tokens": True}),
            ("steps", {"steps": True}),
            ("payload_numel", {"payload_numel": True}),
            ("payload_dtype_code", {"payload_dtype_code": True}),
            ("flags", {"flags": True}),
        ):
            header_kwargs = {"msg_type": MsgType.HELLO, "learner_id": 0, **kwargs}
            if field_name == "msg_type":
                header_kwargs["learner_id"] = 0
            with self.assertRaisesRegex(TypeError, field_name):
                Header(**header_kwargs)

    def test_constructor_rejects_nonzero_flags(self) -> None:
        with self.assertRaisesRegex(ValueError, "flags"):
            Header(msg_type=MsgType.HELLO, learner_id=0, flags=1)

    def test_constructor_rejects_empty_payload_dtype(self) -> None:
        with self.assertRaisesRegex(ValueError, "payload_dtype_code"):
            Header(
                msg_type=MsgType.HELLO,
                learner_id=0,
                payload_dtype_code=dtype_code(torch.float32),
            )

    def test_constructor_rejects_missing_payload_dtype(self) -> None:
        with self.assertRaisesRegex(ValueError, "payload_dtype_code"):
            Header(
                msg_type=MsgType.FRAGMENT_DELTA,
                learner_id=0,
                payload_numel=1,
            )

    def test_constructor_rejects_unknown_payload_dtype(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown payload dtype"):
            Header(
                msg_type=MsgType.FRAGMENT_DELTA,
                learner_id=0,
                payload_numel=1,
                payload_dtype_code=999,
            )

    def test_constructor_rejects_control_message_fragment(self) -> None:
        with self.assertRaisesRegex(ValueError, "control messages"):
            Header(msg_type=MsgType.HELLO, learner_id=0, fragment_id=0)

    def test_constructor_rejects_control_message_payload(self) -> None:
        with self.assertRaisesRegex(ValueError, "payload_numel"):
            Header(
                msg_type=MsgType.HELLO,
                learner_id=0,
                payload_numel=1,
                payload_dtype_code=dtype_code(torch.float32),
            )

    def test_non_heartbeat_control_messages_reject_counters(self) -> None:
        for msg_type in (MsgType.HELLO, MsgType.GOODBYE, MsgType.KILL):
            with self.assertRaisesRegex(ValueError, "non-heartbeat"):
                Header(msg_type=msg_type, learner_id=0, round=1)
            with self.assertRaisesRegex(ValueError, "non-heartbeat"):
                Header(msg_type=msg_type, learner_id=0, tokens=1)
            with self.assertRaisesRegex(ValueError, "non-heartbeat"):
                Header(msg_type=msg_type, learner_id=0, steps=1)

    def test_heartbeat_control_message_allows_counters(self) -> None:
        header = Header(
            msg_type=MsgType.HEARTBEAT,
            learner_id=0,
            round=1,
            tokens=2,
            steps=3,
        )

        self.assertEqual(header.round, 1)
        self.assertEqual(header.tokens, 2)
        self.assertEqual(header.steps, 3)

    def test_constructor_rejects_fragment_message_without_fragment(self) -> None:
        with self.assertRaisesRegex(ValueError, "fragment_id"):
            Header(
                msg_type=MsgType.FRAGMENT_BCAST,
                learner_id=0,
                payload_numel=1,
                payload_dtype_code=dtype_code(torch.float32),
            )

    def test_constructor_rejects_fragment_message_without_payload(self) -> None:
        with self.assertRaisesRegex(ValueError, "payload_numel"):
            Header(
                msg_type=MsgType.FRAGMENT_BCAST,
                learner_id=0,
                fragment_id=0,
            )

    def test_bad_magic_raises(self) -> None:
        h = Header(msg_type=MsgType.HELLO, learner_id=0)
        buf = bytearray(h.pack())
        buf[0:4] = struct.pack("<I", 0xDEADBEEF)
        with self.assertRaises(CorruptMessageError) as ctx:
            Header.unpack(bytes(buf))
        self.assertIsNone(ctx.exception.src)

    def test_version_mismatch(self) -> None:
        buf = bytearray(
            struct.pack(
                HEADER_FMT,
                MAGIC,
                PROTOCOL_VERSION + 99,
                int(MsgType.HELLO),
                0,
                NO_FRAGMENT,
                0,
                0,
                0,
                0,
                dtype_code(torch.float32),
                0,
                0,
            )
        )
        with self.assertRaises(VersionMismatchError):
            Header.unpack(bytes(buf))

    def test_bad_msg_type(self) -> None:
        buf = bytearray(
            struct.pack(
                HEADER_FMT,
                MAGIC,
                PROTOCOL_VERSION,
                9999,  # unknown msg_type
                0,
                NO_FRAGMENT,
                0,
                0,
                0,
                0,
                dtype_code(torch.float32),
                0,
                0,
            )
        )
        with self.assertRaises(CorruptMessageError):
            Header.unpack(bytes(buf))

    def test_nonzero_flags_are_corrupt(self) -> None:
        buf = bytearray(Header(msg_type=MsgType.HELLO, learner_id=0).pack())
        buf[-2] = 1

        with self.assertRaisesRegex(CorruptMessageError, "unknown header flags"):
            Header.unpack(bytes(buf))

    def test_nonzero_reserved_byte_is_corrupt(self) -> None:
        buf = bytearray(Header(msg_type=MsgType.HELLO, learner_id=0).pack())
        buf[-1] = 1

        with self.assertRaisesRegex(CorruptMessageError, "reserved header byte"):
            Header.unpack(bytes(buf))

    def test_empty_payload_dtype_is_corrupt(self) -> None:
        buf = bytearray(
            struct.pack(
                HEADER_FMT,
                MAGIC,
                PROTOCOL_VERSION,
                int(MsgType.HELLO),
                0,
                NO_FRAGMENT,
                0,
                0,
                0,
                0,
                dtype_code(torch.float32),
                0,
                0,
            )
        )
        with self.assertRaisesRegex(CorruptMessageError, "payload_dtype_code"):
            Header.unpack(bytes(buf))

    def test_missing_payload_dtype_is_corrupt(self) -> None:
        buf = bytearray(
            struct.pack(
                HEADER_FMT,
                MAGIC,
                PROTOCOL_VERSION,
                int(MsgType.FRAGMENT_DELTA),
                0,
                0,
                0,
                0,
                0,
                1,
                0,
                0,
                0,
            )
        )
        with self.assertRaisesRegex(CorruptMessageError, "payload_dtype_code"):
            Header.unpack(bytes(buf))

    def test_wrong_size(self) -> None:
        with self.assertRaises(CorruptMessageError):
            Header.unpack(b"\x00" * 5)

    def test_unsupported_dtype(self) -> None:
        with self.assertRaises(ValueError):
            dtype_code(torch.complex64)

    def test_payload_dtype_mismatch_raises(self) -> None:
        header = Header(
            msg_type=MsgType.FRAGMENT_DELTA,
            learner_id=0,
            fragment_id=0,
            payload_numel=1,
            payload_dtype_code=dtype_code(torch.float32),
        )
        with self.assertRaisesRegex(ValueError, "payload dtype mismatch"):
            _validate_payload(header, torch.ones(1, dtype=torch.float16))

    def test_non_1d_payload_raises(self) -> None:
        header = Header(
            msg_type=MsgType.FRAGMENT_DELTA,
            learner_id=0,
            fragment_id=0,
            payload_numel=4,
            payload_dtype_code=dtype_code(torch.float32),
        )
        with self.assertRaisesRegex(ValueError, "payload must be 1D"):
            _validate_payload(header, torch.ones(2, 2))

    def test_non_tensor_payload_raises(self) -> None:
        header = Header(
            msg_type=MsgType.FRAGMENT_DELTA,
            learner_id=0,
            fragment_id=0,
            payload_numel=4,
            payload_dtype_code=dtype_code(torch.float32),
        )
        with self.assertRaisesRegex(TypeError, "payload must be a Tensor"):
            _validate_payload(header, [1.0] * 4)

    def test_send_rejects_invalid_destination_rank(self) -> None:
        header = Header(msg_type=MsgType.HELLO, learner_id=0)

        for dst in (True, "1"):
            with self.assertRaisesRegex(TypeError, "dst"):
                send_msg(pg=None, dst=dst, header=header, payload=None)
            with self.assertRaisesRegex(TypeError, "dst"):
                isend_msg(pg=None, dst=dst, header=header, payload=None)
        for fn in (send_msg, isend_msg):
            with self.assertRaisesRegex(ValueError, "dst"):
                fn(pg=None, dst=-1, header=header, payload=None)
        for group_dst in (0, "true"):
            with self.assertRaisesRegex(TypeError, "group_dst"):
                send_msg(
                    pg=None,
                    dst=1,
                    header=header,
                    payload=None,
                    group_dst=group_dst,
                )
            with self.assertRaisesRegex(TypeError, "group_dst"):
                isend_msg(
                    pg=None,
                    dst=1,
                    header=header,
                    payload=None,
                    group_dst=group_dst,
                )

    def test_send_validates_timeout_before_sending(self) -> None:
        header = Header(msg_type=MsgType.HELLO, learner_id=0)
        for timeout_s in (True, "1.0"):
            with self.assertRaisesRegex(TypeError, "timeout_s"):
                send_msg(
                    pg=None,
                    dst=0,
                    header=header,
                    payload=None,
                    timeout_s=timeout_s,
                )
        for timeout_s in (-1.0, float("inf")):
            with self.assertRaisesRegex(ValueError, "timeout_s"):
                send_msg(
                    pg=None,
                    dst=0,
                    header=header,
                    payload=None,
                    timeout_s=timeout_s,
                )

    def test_send_respects_group_dst_flag(self) -> None:
        header = Header(msg_type=MsgType.HELLO, learner_id=0)
        calls: list[tuple[int | None, int | None]] = []
        orig_send = comm_mod.dist.send

        def fake_send(tensor, dst=None, group=None, group_dst=None):
            calls.append((dst, group_dst))

        comm_mod.dist.send = fake_send
        try:
            send_msg(pg=None, dst=3, header=header, payload=None)
            send_msg(pg=None, dst=4, header=header, payload=None, group_dst=False)
        finally:
            comm_mod.dist.send = orig_send

        self.assertEqual(calls, [(None, 3), (4, None)])

    def test_send_timeout_respects_group_dst_flag(self) -> None:
        header = Header(msg_type=MsgType.HELLO, learner_id=0)
        calls: list[tuple[int | None, int | None]] = []
        orig_isend = comm_mod.dist.isend

        def fake_isend(tensor, dst=None, group=None, group_dst=None):
            calls.append((dst, group_dst))
            return _FakeWork(True)

        comm_mod.dist.isend = fake_isend
        try:
            send_msg(pg=None, dst=3, header=header, payload=None, timeout_s=1.0)
            send_msg(
                pg=None,
                dst=4,
                header=header,
                payload=None,
                group_dst=False,
                timeout_s=1.0,
            )
        finally:
            comm_mod.dist.isend = orig_isend

        self.assertEqual(calls, [(None, 3), (4, None)])

    def test_recv_rejects_invalid_source_rank(self) -> None:
        for src in (True, "1"):
            with self.assertRaisesRegex(TypeError, "src"):
                recv_msg(pg=None, src=src)
        with self.assertRaisesRegex(ValueError, "src"):
            recv_msg(pg=None, src=-1)
        for group_src in (0, "true"):
            with self.assertRaisesRegex(TypeError, "group_src"):
                recv_msg(pg=None, src=1, group_src=group_src)
        for timeout_s in (True, "1.0"):
            with self.assertRaisesRegex(TypeError, "timeout_s"):
                recv_msg(pg=None, src=1, timeout_s=timeout_s)
        for timeout_s in (-1.0, float("inf")):
            with self.assertRaisesRegex(ValueError, "timeout_s"):
                recv_msg(pg=None, src=1, timeout_s=timeout_s)
        with self.assertRaisesRegex(ValueError, "explicit src"):
            recv_msg(pg=None, src=None, timeout_s=1.0)

    def test_recv_respects_group_src_flag(self) -> None:
        payload = torch.ones(2)
        header = Header(
            msg_type=MsgType.FRAGMENT_DELTA,
            learner_id=0,
            fragment_id=0,
            payload_numel=payload.numel(),
            payload_dtype_code=dtype_code(payload.dtype),
        )
        header_bytes = torch.tensor(list(header.pack()), dtype=torch.uint8)
        calls: list[tuple[int | None, int | None]] = []
        orig_recv = comm_mod.dist.recv
        recv_count = 0

        def fake_recv(tensor, src=None, group=None, group_src=None):
            nonlocal recv_count
            calls.append((src, group_src))
            if recv_count in (0, 2):
                tensor.copy_(header_bytes)
            else:
                tensor.copy_(payload)
            recv_count += 1
            return src if src is not None else group_src

        comm_mod.dist.recv = fake_recv
        try:
            recv_msg(pg=None, src=3)
            recv_msg(pg=None, src=4, group_src=False)
        finally:
            comm_mod.dist.recv = orig_recv

        self.assertEqual(calls, [(None, 3), (None, 3), (4, None), (4, None)])

    def test_recv_timeout_respects_group_src_flag(self) -> None:
        payload = torch.ones(2)
        header = Header(
            msg_type=MsgType.FRAGMENT_DELTA,
            learner_id=0,
            fragment_id=0,
            payload_numel=payload.numel(),
            payload_dtype_code=dtype_code(payload.dtype),
        )
        header_bytes = torch.tensor(list(header.pack()), dtype=torch.uint8)
        calls: list[tuple[int | None, int | None]] = []
        orig_irecv = comm_mod.dist.irecv
        recv_count = 0

        def fake_irecv(tensor, src=None, group=None, group_src=None):
            nonlocal recv_count
            calls.append((src, group_src))
            if recv_count in (0, 2):
                tensor.copy_(header_bytes)
            else:
                tensor.copy_(payload)
            recv_count += 1
            return _FakeWork(True)

        comm_mod.dist.irecv = fake_irecv
        try:
            recv_msg(pg=None, src=3, timeout_s=1.0)
            recv_msg(pg=None, src=4, group_src=False, timeout_s=1.0)
        finally:
            comm_mod.dist.irecv = orig_irecv

        self.assertEqual(calls, [(None, 3), (None, 3), (4, None), (4, None)])

    def test_recv_timeout_raises(self) -> None:
        orig_irecv = comm_mod.dist.irecv

        def fake_irecv(tensor, src=None, group=None, group_src=None):
            return _FakeWork(False)

        comm_mod.dist.irecv = fake_irecv
        try:
            with self.assertRaisesRegex(LearnerCommTimeout, "header from rank 3"):
                recv_msg(pg=None, src=3, timeout_s=1.0)
        finally:
            comm_mod.dist.irecv = orig_irecv

    def test_recv_rejects_invalid_actual_source_rank(self) -> None:
        header = Header(msg_type=MsgType.HELLO, learner_id=0)
        header_bytes = torch.tensor(list(header.pack()), dtype=torch.uint8)
        orig_recv = comm_mod.dist.recv

        for actual_src in (True, "1", -1):
            def fake_recv(tensor, group=None):
                tensor.copy_(header_bytes)
                return actual_src

            comm_mod.dist.recv = fake_recv
            try:
                if isinstance(actual_src, (bool, str)):
                    with self.assertRaisesRegex(TypeError, "actual_src"):
                        recv_msg(pg=None, src=None)
                else:
                    with self.assertRaisesRegex(ValueError, "actual_src"):
                        recv_msg(pg=None, src=None)
            finally:
                comm_mod.dist.recv = orig_recv

    def test_nonfinite_payload_raises(self) -> None:
        header = Header(
            msg_type=MsgType.FRAGMENT_DELTA,
            learner_id=0,
            fragment_id=0,
            payload_numel=1,
            payload_dtype_code=dtype_code(torch.float32),
        )
        with self.assertRaisesRegex(ValueError, "finite"):
            _validate_payload(header, torch.tensor([float("nan")]))

    def test_validate_encoded_payload_rejects_unsupported_dtype(self) -> None:
        with self.assertRaisesRegex(ValueError, "unsupported payload dtype"):
            validate_encoded_payload(torch.ones(1, dtype=torch.complex64))

    def test_unexpected_payload_raises(self) -> None:
        header = Header(msg_type=MsgType.HELLO, learner_id=0)
        with self.assertRaisesRegex(ValueError, "declares no payload"):
            _validate_payload(header, torch.ones(1))

    def test_recv_unknown_payload_dtype_is_corrupt(self) -> None:
        header_bytes = torch.tensor(
            list(
                struct.pack(
                    HEADER_FMT,
                    MAGIC,
                    PROTOCOL_VERSION,
                    int(MsgType.FRAGMENT_DELTA),
                    0,
                    0,
                    0,
                    0,
                    0,
                    1,
                    999,
                    0,
                    0,
                )
            ),
            dtype=torch.uint8,
        )
        orig_recv = comm_mod.dist.recv

        def fake_recv(tensor, src=None, group=None, group_src=None):
            tensor.copy_(header_bytes)
            return src if src is not None else group_src

        comm_mod.dist.recv = fake_recv
        try:
            with self.assertRaisesRegex(CorruptMessageError, "unknown payload dtype"):
                recv_msg(pg=None, src=7)
        finally:
            comm_mod.dist.recv = orig_recv

    def test_recv_nonfinite_payload_is_corrupt(self) -> None:
        header = Header(
            msg_type=MsgType.FRAGMENT_DELTA,
            learner_id=0,
            fragment_id=0,
            payload_numel=1,
            payload_dtype_code=dtype_code(torch.float32),
        )
        header_bytes = torch.tensor(list(header.pack()), dtype=torch.uint8)
        orig_recv = comm_mod.dist.recv
        recv_count = 0

        def fake_recv(tensor, src=None, group=None, group_src=None):
            nonlocal recv_count
            if recv_count == 0:
                tensor.copy_(header_bytes)
            else:
                tensor.copy_(torch.tensor([float("nan")]))
            recv_count += 1
            return src if src is not None else group_src

        comm_mod.dist.recv = fake_recv
        try:
            with self.assertRaisesRegex(CorruptMessageError, "finite") as ctx:
                recv_msg(pg=None, src=7)
        finally:
            comm_mod.dist.recv = orig_recv

        self.assertEqual(ctx.exception.src, 7)

    def test_identity_codec_roundtrip(self) -> None:
        codec = IdentityCodec()
        delta = torch.tensor([1.0, 2.0])
        encoded = codec.encode_delta(delta)
        decoded = codec.decode_delta(encoded)
        self.assertEqual(decoded, delta)


class _FakeWork:
    def __init__(self, result: bool) -> None:
        self.result = result
        self.timeouts = []

    def wait(self, timeout=None) -> bool:
        self.timeouts.append(timeout)
        return self.result


class _RuntimeErrorWork:
    def __init__(self, message: str) -> None:
        self.message = message

    def wait(self, timeout=None) -> bool:
        raise RuntimeError(self.message)


class TestWorkTimeout(TestCase):
    def test_wait_works_success(self) -> None:
        wait_works([_FakeWork(True)], timeout_s=1.0, description="test")

    def test_wait_works_timeout_raises(self) -> None:
        with self.assertRaises(LearnerCommTimeout):
            wait_works([_FakeWork(False)], timeout_s=1.0, description="test")

    def test_wait_works_converts_runtime_timeout(self) -> None:
        for message in (
            "Operation timed out",
            "Work wait timeout",
        ):
            with self.assertRaises(LearnerCommTimeout):
                wait_works(
                    [_RuntimeErrorWork(message)],
                    timeout_s=1.0,
                    description="test",
                )

    def test_wait_works_preserves_non_timeout_runtime_error(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "connection closed"):
            wait_works(
                [_RuntimeErrorWork("connection closed")],
                timeout_s=1.0,
                description="test",
            )

    def test_wait_works_rejects_empty_work_list(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least one"):
            wait_works([], timeout_s=1.0, description="test")

    def test_wait_works_rejects_non_list_work_handles(self) -> None:
        with self.assertRaisesRegex(TypeError, "works"):
            wait_works((_FakeWork(True),), timeout_s=1.0, description="test")

    def test_wait_works_rejects_invalid_work_handle_entries(self) -> None:
        with self.assertRaisesRegex(TypeError, "wait"):
            wait_works([object()], timeout_s=1.0, description="test")

    def test_wait_works_validates_timeout(self) -> None:
        for timeout_s in (True, "1.0"):
            with self.assertRaisesRegex(TypeError, "timeout_s"):
                wait_works([_FakeWork(True)], timeout_s=timeout_s, description="test")
        for timeout_s in (-1.0, float("inf")):
            with self.assertRaisesRegex(ValueError, "timeout_s"):
                wait_works([_FakeWork(True)], timeout_s=timeout_s, description="test")

    def test_wait_works_validates_description(self) -> None:
        for description in (True, 1):
            with self.assertRaisesRegex(TypeError, "description"):
                wait_works(
                    [_FakeWork(True)],
                    timeout_s=1.0,
                    description=description,
                )
        for description in ("", " send"):
            with self.assertRaisesRegex(ValueError, "description"):
                wait_works(
                    [_FakeWork(True)],
                    timeout_s=1.0,
                    description=description,
                )

    def test_wait_works_accepts_pending_message(self) -> None:
        pending = PendingMessage(
            works=[_FakeWork(True)],
            buffers=(torch.ones(1),),
        )

        wait_works(pending, timeout_s=1.0, description="test")

    def test_wait_works_uses_one_deadline_for_all_handles(self) -> None:
        works = [_FakeWork(True), _FakeWork(True)]
        orig_monotonic = comm_mod.time.monotonic
        ticks = iter((10.0, 10.0, 10.75))
        comm_mod.time.monotonic = lambda: next(ticks)
        try:
            wait_works(works, timeout_s=1.0, description="test")
        finally:
            comm_mod.time.monotonic = orig_monotonic

        self.assertAlmostEqual(works[0].timeouts[0].total_seconds(), 1.0)
        self.assertAlmostEqual(works[1].timeouts[0].total_seconds(), 0.25)

    def test_isend_msg_retains_send_buffers(self) -> None:
        captured: list[torch.Tensor] = []
        orig_isend = comm_mod.dist.isend

        def fake_isend(tensor, dst=None, group=None, group_dst=None):
            captured.append(tensor)
            return _FakeWork(True)

        comm_mod.dist.isend = fake_isend
        try:
            payload = torch.ones(2)
            pending = isend_msg(
                pg=None,
                dst=1,
                header=Header(
                    msg_type=MsgType.FRAGMENT_DELTA,
                    learner_id=0,
                    fragment_id=0,
                    payload_numel=payload.numel(),
                    payload_dtype_code=dtype_code(payload.dtype),
                ),
                payload=payload,
            )
        finally:
            comm_mod.dist.isend = orig_isend

        self.assertEqual(len(captured), 2)
        self.assertEqual(pending.buffers[0].dtype, torch.uint8)
        self.assertIs(pending.buffers[1], payload)

    def test_isend_msg_respects_group_dst_flag(self) -> None:
        calls: list[tuple[int | None, int | None]] = []
        orig_isend = comm_mod.dist.isend

        def fake_isend(tensor, dst=None, group=None, group_dst=None):
            calls.append((dst, group_dst))
            return _FakeWork(True)

        comm_mod.dist.isend = fake_isend
        try:
            header = Header(msg_type=MsgType.HELLO, learner_id=0)
            isend_msg(pg=None, dst=3, header=header, payload=None)
            isend_msg(
                pg=None,
                dst=4,
                header=header,
                payload=None,
                group_dst=False,
            )
        finally:
            comm_mod.dist.isend = orig_isend

        self.assertEqual(calls, [(None, 3), (4, None)])


if __name__ == "__main__":
    run_tests()
