"""Unit tests for learner-side parameter helpers."""

from __future__ import annotations

import dataclasses
import math
import pathlib
import tempfile

import torch
import torch.nn as nn

from torch.distributed._composable.experimental.decoupled_diloco.config import (
    DilocoConfig,
    FragmentConfig,
)
from torch.distributed._composable.experimental.decoupled_diloco.comm import (
    CorruptMessageError,
    Header,
    LearnerCommTimeout,
    MsgType,
    dtype_code,
)
from torch.distributed._composable.experimental.decoupled_diloco import (
    learner as learner_mod,
)
from torch.distributed._composable.experimental.decoupled_diloco.learner import (
    DilocoLearner,
    FragmentParamView,
    LEARNER_FATAL_EXIT_CODE,
    LearnerComm,
    infer_num_tokens,
    is_nccl_error,
    payload_dtype_from_name,
)
from torch.distributed._composable.experimental.decoupled_diloco.examples.train_nano_lm import (
    _restore_learner_checkpoint,
)
from torch.testing._internal.common_utils import TestCase, run_tests


class _FakeComm:
    def __init__(self) -> None:
        self.sent_deltas: list[tuple[int, int, torch.Tensor]] = []
        self.inbound: dict[int, tuple[int, torch.Tensor, MsgType]] = {}
        self.hello_count = 0
        self.tokens = 0
        self.steps = 0
        self.round_id = 0
        self.kill = False
        self._evt = _FakeEventLog()

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def update_counters(self, tokens_delta: int, steps_delta: int = 1) -> None:
        self.tokens += tokens_delta
        self.steps += steps_delta

    def snapshot_counters(self) -> tuple[int, int]:
        return self.tokens, self.steps

    def note_round(self, round_id: int) -> None:
        self.round_id = max(self.round_id, round_id)

    def kill_requested(self) -> bool:
        return self.kill

    def log_inner_step(
        self,
        step_idx: int,
        tokens_in_batch: int,
        loss: float | None = None,
    ) -> None:
        fields: dict[str, object] = {
            "step": step_idx,
            "tokens": self.tokens,
            "tokens_in_batch": tokens_in_batch,
            "steps": self.steps,
        }
        if loss is not None:
            fields["loss"] = loss
        self._evt.log("inner_step", **fields)

    def log_oom(self, resync_requested: bool) -> None:
        self._evt.log(
            "oom",
            tokens=self.tokens,
            steps=self.steps,
            resync_requested=resync_requested,
        )

    def log_fatal(self, error: BaseException) -> None:
        self._evt.log(
            "fatal",
            tokens=self.tokens,
            steps=self.steps,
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
        self._evt.log(
            "inbound_apply_failed",
            fragment_id=fragment_id,
            round_id=round_id,
            adopted_round_id=adopted_round_id,
            msg_type=msg_type.name,
            error=str(error),
        )

    def pop_inbound(
        self, fragment_id: int
    ) -> tuple[int, torch.Tensor, MsgType] | None:
        return self.inbound.pop(fragment_id, None)

    def send_fragment_delta(
        self,
        fragment_id: int,
        round_id: int,
        delta_flat: torch.Tensor,
    ) -> None:
        self.sent_deltas.append((fragment_id, round_id, delta_flat.detach().clone()))

    def send_hello(self) -> None:
        self.hello_count += 1


class _FakeEventLog:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, object]]] = []

    def log(self, event: str, **kwargs: object) -> None:
        self.events.append((event, kwargs))


class _FailingEventLog:
    def log(self, event: str, **kwargs: object) -> None:
        raise OSError("event log unavailable")


class _FakeWork:
    pass


class _NonTensorCodec:
    def encode_delta(self, delta: torch.Tensor) -> torch.Tensor:
        return delta

    def decode_delta(self, encoded: torch.Tensor) -> object:
        return "not a tensor"


class _DecodeErrorCodec:
    def encode_delta(self, delta: torch.Tensor) -> torch.Tensor:
        return delta

    def decode_delta(self, encoded: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("decode failed")


class _EncodeCodec:
    def __init__(self, encoded: object) -> None:
        self.encoded = encoded

    def encode_delta(self, delta: torch.Tensor) -> object:
        return self.encoded

    def decode_delta(self, encoded: torch.Tensor) -> torch.Tensor:
        return encoded


class _BadCodec:
    def encode_delta(self, delta: torch.Tensor) -> torch.Tensor:
        return delta


class _ResettableSequential(nn.Sequential):
    def __init__(self) -> None:
        super().__init__(nn.Linear(3, 2, bias=False))
        self.reset_count = 0

    def reset_iter_state(self) -> None:
        self.reset_count += 1


class _Batch:
    def __init__(self, num_tokens: int) -> None:
        self.num_tokens = num_tokens


def _make_config(tmpdir: pathlib.Path) -> DilocoConfig:
    return DilocoConfig(
        num_learners_M=1,
        quorum_K=1,
        max_grace_window_s=0.0,
        outer_lr=1.0,
        outer_momentum=0.0,
        use_rda=False,
        use_nesterov=False,
        heartbeat_interval_s=1.0,
        learner_timeout_s=10.0,
        fragments=(
            FragmentConfig(
                fragment_id=0,
                sync_period_H=10,
                stagger_offset_t=0,
                overlap_tau=1,
                param_names=("0.weight",),
            ),
        ),
        syncer_host="127.0.0.1",
        syncer_port=29400,
        checkpoint_dir=tmpdir,
        event_log_dir=tmpdir,
    )


class TestDilocoLearner(TestCase):
    def test_constructor_validates_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            model = nn.Sequential(nn.Linear(3, 2, bias=False))
            for field_name, kwargs in (
                ("model", {"model": object()}),
                ("cfg", {"cfg": object()}),
                ("comm", {"comm": object()}),
                ("is_pg_root", {"is_pg_root": 1}),
                ("payload_dtype", {"payload_dtype": "float32"}),
            ):
                fields = {
                    "model": model,
                    "cfg": cfg,
                    "comm": _FakeComm(),
                    "intra_pg": None,
                    "is_pg_root": True,
                }
                fields.update(kwargs)
                with self.assertRaisesRegex(TypeError, field_name):
                    DilocoLearner(**fields)
            with self.assertRaisesRegex(ValueError, "payload_dtype"):
                DilocoLearner(
                    model=model,
                    cfg=cfg,
                    comm=_FakeComm(),
                    intra_pg=None,
                    is_pg_root=True,
                    payload_dtype=torch.int64,
                )

    def test_fragment_param_view_rejects_invalid_constructor_inputs(self) -> None:
        cfg = FragmentConfig(
            fragment_id=0,
            sync_period_H=4,
            stagger_offset_t=0,
            overlap_tau=1,
            param_names=("0.weight",),
        )

        for field_name, kwargs in (
            (
                "cfg",
                {
                    "cfg": object(),
                    "params_resolver": lambda name: None,
                    "dtype": torch.float32,
                },
            ),
            (
                "params_resolver",
                {"cfg": cfg, "params_resolver": None, "dtype": torch.float32},
            ),
            (
                "dtype",
                {
                    "cfg": cfg,
                    "params_resolver": lambda name: None,
                    "dtype": "float32",
                },
            ),
        ):
            with self.assertRaisesRegex(TypeError, field_name):
                FragmentParamView(**kwargs)
        with self.assertRaisesRegex(ValueError, "floating point"):
            FragmentParamView(cfg, lambda name: torch.ones(1), torch.int64)

    def test_fragment_param_view_rejects_invalid_resolved_params(self) -> None:
        cfg = FragmentConfig(
            fragment_id=0,
            sync_period_H=4,
            stagger_offset_t=0,
            overlap_tau=1,
            param_names=("p",),
        )

        with self.assertRaisesRegex(TypeError, "Tensor"):
            FragmentParamView(cfg, lambda name: object(), torch.float32)
        with self.assertRaisesRegex(ValueError, "numel"):
            FragmentParamView(cfg, lambda name: torch.empty(0), torch.float32)
        with self.assertRaisesRegex(ValueError, "floating point"):
            FragmentParamView(
                cfg,
                lambda name: torch.ones(1, dtype=torch.int64),
                torch.float32,
            )

    def test_fragment_param_view_rejects_nonfinite_snapshot(self) -> None:
        model = nn.Sequential(nn.Linear(3, 2, bias=False))
        with torch.no_grad():
            model[0].weight[0, 0] = torch.nan
        params = dict(model.named_parameters())
        view = FragmentParamView(
            FragmentConfig(
                fragment_id=0,
                sync_period_H=4,
                stagger_offset_t=0,
                overlap_tau=1,
                param_names=("0.weight",),
            ),
            params.__getitem__,
            torch.float32,
        )

        with self.assertRaisesRegex(ValueError, "finite"):
            view.snapshot()

    def test_fragment_param_view_rejects_shape_changes(self) -> None:
        cfg = FragmentConfig(
            fragment_id=0,
            sync_period_H=4,
            stagger_offset_t=0,
            overlap_tau=1,
            param_names=("p",),
        )
        param = torch.ones(2, 3)

        def resolve(name: str) -> torch.Tensor:
            return param

        view = FragmentParamView(cfg, resolve, torch.float32)
        param = torch.ones(6)

        with self.assertRaisesRegex(ValueError, "shape changed"):
            view.snapshot()
        with self.assertRaisesRegex(ValueError, "shape changed"):
            view.write_into_params(torch.ones(6))

    def test_fragment_param_view_rejects_invalid_write_payload(self) -> None:
        model = nn.Sequential(nn.Linear(3, 2, bias=False))
        params = dict(model.named_parameters())
        view = FragmentParamView(
            FragmentConfig(
                fragment_id=0,
                sync_period_H=4,
                stagger_offset_t=0,
                overlap_tau=1,
                param_names=("0.weight",),
            ),
            params.__getitem__,
            torch.float32,
        )

        with self.assertRaisesRegex(TypeError, "Tensor"):
            view.write_into_params([1.0] * 6)
        with self.assertRaisesRegex(ValueError, "1D"):
            view.write_into_params(torch.ones(2, 3))
        with self.assertRaisesRegex(ValueError, "floating point"):
            view.write_into_params(torch.ones(6, dtype=torch.int64))
        with self.assertRaisesRegex(ValueError, "write payload dtype"):
            view.write_into_params(torch.ones(6, dtype=torch.float64))
        with self.assertRaisesRegex(ValueError, "finite"):
            view.write_into_params(torch.full((6,), torch.nan))

    def test_resolves_numeric_module_names(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            model = nn.Sequential(nn.Linear(3, 2, bias=False))
            learner = DilocoLearner(
                model=model,
                cfg=_make_config(pathlib.Path(d)),
                comm=_FakeComm(),
                intra_pg=None,
                is_pg_root=True,
            )

        self.assertEqual(learner.fragment_numel(0), 6)

    def test_fragment_numel_validates_fragment_id(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            learner = DilocoLearner(
                model=nn.Sequential(nn.Linear(3, 2, bias=False)),
                cfg=_make_config(pathlib.Path(d)),
                comm=_FakeComm(),
                intra_pg=None,
                is_pg_root=True,
            )

            for fragment_id in (True, "0"):
                with self.assertRaisesRegex(TypeError, "fragment_id"):
                    learner.fragment_numel(fragment_id)
            with self.assertRaisesRegex(ValueError, "fragment_id"):
                learner.fragment_numel(1)

    def test_fragment_state_restores_round_and_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            model = nn.Sequential(nn.Linear(3, 2, bias=False))
            learner = DilocoLearner(
                model=model,
                cfg=cfg,
                comm=_FakeComm(),
                intra_pg=None,
                is_pg_root=True,
            )
            learner._round_id[0] = 3
            learner._theta_last_synced[0] = torch.ones(6)
            state = learner.fragment_state_dict()

            restored_comm = _FakeComm()
            restored = DilocoLearner(
                model=nn.Sequential(nn.Linear(3, 2, bias=False)),
                cfg=cfg,
                comm=restored_comm,
                intra_pg=None,
                is_pg_root=True,
            )
            restored.load_fragment_state_dict(state)
            self.assertEqual(restored._round_id[0], 3)
            self.assertEqual(restored._theta_last_synced[0].tolist(), [1.0] * 6)

            with torch.no_grad():
                restored._resolve_param("0.weight").zero_()
            restored.on_inner_step(step_idx=10, tokens_in_batch=1)
            self.assertEqual(len(restored_comm.sent_deltas), 1)
            fragment_id, round_id, delta = restored_comm.sent_deltas[0]
            self.assertEqual(fragment_id, 0)
            self.assertEqual(round_id, 3)
            self.assertEqual(delta.tolist(), [-1.0] * 6)

    def test_fragment_state_restore_can_block_until_resync(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            source = DilocoLearner(
                model=nn.Sequential(nn.Linear(3, 2, bias=False)),
                cfg=cfg,
                comm=_FakeComm(),
                intra_pg=None,
                is_pg_root=True,
            )
            source._round_id[0] = 3
            source._theta_last_synced[0] = torch.ones(6)
            state = source.fragment_state_dict()

            comm = _FakeComm()
            restored = DilocoLearner(
                model=nn.Sequential(nn.Linear(3, 2, bias=False)),
                cfg=cfg,
                comm=comm,
                intra_pg=None,
                is_pg_root=True,
            )
            with torch.no_grad():
                restored._resolve_param("0.weight").zero_()
            restored.load_fragment_state_dict(state, require_resync=True)

            restored.on_inner_step(step_idx=10, tokens_in_batch=1)
            comm.inbound[0] = (3, torch.zeros(6), MsgType.RESYNC)
            restored.on_inner_step(step_idx=20, tokens_in_batch=1)

        self.assertEqual(comm.hello_count, 1)
        self.assertEqual(len(comm.sent_deltas), 1)
        self.assertEqual(comm.sent_deltas[0][1], 3)
        self.assertEqual(comm.sent_deltas[0][2].tolist(), [0.0] * 6)

    def test_fragment_state_restore_validates_require_resync(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            learner = DilocoLearner(
                model=nn.Sequential(nn.Linear(3, 2, bias=False)),
                cfg=_make_config(pathlib.Path(d)),
                comm=_FakeComm(),
                intra_pg=None,
                is_pg_root=True,
            )
            state = learner.fragment_state_dict()

            with self.assertRaisesRegex(TypeError, "require_resync"):
                learner.load_fragment_state_dict(state, require_resync=1)

    def test_fragment_state_rejects_negative_round(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            learner = DilocoLearner(
                model=nn.Sequential(nn.Linear(3, 2, bias=False)),
                cfg=cfg,
                comm=_FakeComm(),
                intra_pg=None,
                is_pg_root=True,
            )
            state = learner.fragment_state_dict()
            state["fragments"][0]["round_id"] = -1

            with self.assertRaisesRegex(ValueError, "round_id"):
                learner.load_fragment_state_dict(state)

    def test_fragment_state_rejects_missing_fields(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            learner = DilocoLearner(
                model=nn.Sequential(nn.Linear(3, 2, bias=False)),
                cfg=cfg,
                comm=_FakeComm(),
                intra_pg=None,
                is_pg_root=True,
            )
            with self.assertRaisesRegex(ValueError, "fragments"):
                learner.load_fragment_state_dict({})

            state = learner.fragment_state_dict()
            del state["fragments"][0]["theta_last_synced"]
            with self.assertRaisesRegex(ValueError, "missing fields"):
                learner.load_fragment_state_dict(state)

    def test_fragment_state_rejects_non_dict_state(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            learner = DilocoLearner(
                model=nn.Sequential(nn.Linear(3, 2, bias=False)),
                cfg=cfg,
                comm=_FakeComm(),
                intra_pg=None,
                is_pg_root=True,
            )

            with self.assertRaisesRegex(TypeError, "checkpoint learner state"):
                learner.load_fragment_state_dict(["not", "a", "dict"])

    def test_fragment_state_rejects_non_int_scalars(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            learner = DilocoLearner(
                model=nn.Sequential(nn.Linear(3, 2, bias=False)),
                cfg=cfg,
                comm=_FakeComm(),
                intra_pg=None,
                is_pg_root=True,
            )
            state = learner.fragment_state_dict()

            bad_key_state = {
                "fragments": {
                    "0": state["fragments"][0],
                },
            }
            with self.assertRaisesRegex(TypeError, "fragment_id"):
                learner.load_fragment_state_dict(bad_key_state)

            for round_id in (True, "0"):
                bad_round_state = learner.fragment_state_dict()
                bad_round_state["fragments"][0]["round_id"] = round_id
                with self.assertRaisesRegex(TypeError, "round_id"):
                    learner.load_fragment_state_dict(bad_round_state)

    def test_fragment_state_rejects_non_1d_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            learner = DilocoLearner(
                model=nn.Sequential(nn.Linear(3, 2, bias=False)),
                cfg=cfg,
                comm=_FakeComm(),
                intra_pg=None,
                is_pg_root=True,
            )
            state = learner.fragment_state_dict()
            state["fragments"][0]["theta_last_synced"] = torch.zeros(2, 3)

            with self.assertRaisesRegex(ValueError, "1D"):
                learner.load_fragment_state_dict(state)

    def test_fragment_state_rejects_nonfinite_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            learner = DilocoLearner(
                model=nn.Sequential(nn.Linear(3, 2, bias=False)),
                cfg=cfg,
                comm=_FakeComm(),
                intra_pg=None,
                is_pg_root=True,
            )
            state = learner.fragment_state_dict()
            state["fragments"][0]["theta_last_synced"] = torch.full(
                (6,), float("nan")
            )

            with self.assertRaisesRegex(ValueError, "theta_last_synced"):
                learner.load_fragment_state_dict(state)

    def test_fragment_state_rejects_integer_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            learner = DilocoLearner(
                model=nn.Sequential(nn.Linear(3, 2, bias=False)),
                cfg=cfg,
                comm=_FakeComm(),
                intra_pg=None,
                is_pg_root=True,
            )
            state = learner.fragment_state_dict()
            state["fragments"][0]["theta_last_synced"] = torch.ones(
                6, dtype=torch.int64
            )

            with self.assertRaisesRegex(
                ValueError, "theta_last_synced.*floating point"
            ):
                learner.load_fragment_state_dict(state)

    def test_fragment_state_rejects_wrong_baseline_dtype(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = dataclasses.replace(
                _make_config(pathlib.Path(d)),
                payload_dtype="float16",
            )
            learner = DilocoLearner(
                model=nn.Sequential(nn.Linear(3, 2, bias=False)),
                cfg=cfg,
                comm=_FakeComm(),
                intra_pg=None,
                is_pg_root=True,
            )
            state = learner.fragment_state_dict()
            state["fragments"][0]["theta_last_synced"] = torch.ones(
                6, dtype=torch.float32
            )

            with self.assertRaisesRegex(ValueError, "theta_last_synced dtype"):
                learner.load_fragment_state_dict(state)

    def test_fragment_state_rejects_invalid_state_without_partial_restore(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = dataclasses.replace(
                _make_config(pathlib.Path(d)),
                fragments=(
                    FragmentConfig(0, 10, 0, 1, ("0.weight",)),
                    FragmentConfig(1, 10, 0, 1, ("1.weight",)),
                ),
            )
            model = nn.Sequential(
                nn.Linear(3, 2, bias=False),
                nn.Linear(2, 1, bias=False),
            )
            with torch.no_grad():
                for param in model.parameters():
                    param.zero_()
            learner = DilocoLearner(
                model=model,
                cfg=cfg,
                comm=_FakeComm(),
                intra_pg=None,
                is_pg_root=True,
            )
            state = learner.fragment_state_dict()
            state["fragments"][0]["round_id"] = 3
            state["fragments"][0]["theta_last_synced"] = torch.ones(6)
            state["fragments"][1]["theta_last_synced"] = torch.full(
                (2,), float("nan")
            )

            with self.assertRaisesRegex(ValueError, "theta_last_synced"):
                learner.load_fragment_state_dict(state)

        self.assertEqual(learner._round_id[0], 0)
        self.assertEqual(learner._theta_last_synced[0].tolist(), [0.0] * 6)

    def test_configured_payload_dtype_controls_delta_dtype(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = dataclasses.replace(
                _make_config(pathlib.Path(d)),
                payload_dtype="float16",
            )
            comm = _FakeComm()
            model = nn.Sequential(nn.Linear(3, 2, bias=False))
            learner = DilocoLearner(
                model=model,
                cfg=cfg,
                comm=comm,
                intra_pg=None,
                is_pg_root=True,
            )
            with torch.no_grad():
                learner._resolve_param("0.weight").zero_()

            learner.on_inner_step(step_idx=10, tokens_in_batch=1)

        self.assertEqual(comm.sent_deltas[0][2].dtype, torch.float16)

    def test_due_fragment_resends_same_round_without_broadcast(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            comm = _FakeComm()
            model = nn.Sequential(nn.Linear(3, 2, bias=False))
            learner = DilocoLearner(
                model=model,
                cfg=_make_config(pathlib.Path(d)),
                comm=comm,
                intra_pg=None,
                is_pg_root=True,
            )
            with torch.no_grad():
                learner._resolve_param("0.weight").fill_(1.0)

            learner.on_inner_step(step_idx=10, tokens_in_batch=1)
            with torch.no_grad():
                learner._resolve_param("0.weight").fill_(2.0)
            learner.on_inner_step(step_idx=20, tokens_in_batch=1)

        self.assertEqual([round_id for _, round_id, _ in comm.sent_deltas], [0, 0])
        self.assertEqual(comm.sent_deltas[0][2].tolist(), [1.0] * 6)
        self.assertEqual(comm.sent_deltas[1][2].tolist(), [2.0] * 6)

    def test_fragment_broadcast_allows_next_round_send(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            comm = _FakeComm()
            model = nn.Sequential(nn.Linear(3, 2, bias=False))
            learner = DilocoLearner(
                model=model,
                cfg=_make_config(pathlib.Path(d)),
                comm=comm,
                intra_pg=None,
                is_pg_root=True,
            )
            with torch.no_grad():
                learner._resolve_param("0.weight").fill_(1.0)
            learner.on_inner_step(step_idx=10, tokens_in_batch=1)

            comm.inbound[0] = (0, torch.ones(6), MsgType.FRAGMENT_BCAST)
            with torch.no_grad():
                learner._resolve_param("0.weight").fill_(2.0)
            learner.on_inner_step(step_idx=20, tokens_in_batch=1)

        self.assertEqual([round_id for _, round_id, _ in comm.sent_deltas], [0, 1])

    def test_reset_after_exception_resets_and_requests_resync(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            comm = _FakeComm()
            model = _ResettableSequential()
            learner = DilocoLearner(
                model=model,
                cfg=_make_config(pathlib.Path(d)),
                comm=comm,
                intra_pg=None,
                is_pg_root=True,
            )

            learner.reset_after_exception()

        self.assertEqual(model.reset_count, 1)
        self.assertEqual(comm.hello_count, 1)
        self.assertIn(
            ("oom", {"tokens": 0, "steps": 0, "resync_requested": True}),
            comm._evt.events,
        )

    def test_reset_after_exception_blocks_deltas_until_resync(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            comm = _FakeComm()
            model = _ResettableSequential()
            learner = DilocoLearner(
                model=model,
                cfg=_make_config(pathlib.Path(d)),
                comm=comm,
                intra_pg=None,
                is_pg_root=True,
            )
            with torch.no_grad():
                learner._resolve_param("0.weight").fill_(2.0)

            learner.reset_after_exception()
            learner.on_inner_step(step_idx=10, tokens_in_batch=1)
            comm.inbound[0] = (0, torch.ones(6), MsgType.RESYNC)
            learner.on_inner_step(step_idx=20, tokens_in_batch=1)

        self.assertEqual(len(comm.sent_deltas), 1)
        self.assertEqual(comm.sent_deltas[0][1], 0)
        self.assertEqual(comm.sent_deltas[0][2].tolist(), [0.0] * 6)

    def test_reset_after_exception_retries_failed_resync_request(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            comm = _FakeComm()
            model = _ResettableSequential()
            learner = DilocoLearner(
                model=model,
                cfg=_make_config(pathlib.Path(d)),
                comm=comm,
                intra_pg=None,
                is_pg_root=True,
            )
            original_send_hello = comm.send_hello
            attempts = 0

            def send_hello_fails_once() -> None:
                nonlocal attempts
                attempts += 1
                if attempts == 1:
                    raise RuntimeError("store unavailable")
                original_send_hello()

            comm.send_hello = send_hello_fails_once

            learner.reset_after_exception()
            learner.on_inner_step(step_idx=10, tokens_in_batch=1)
            comm.inbound[0] = (0, torch.ones(6), MsgType.RESYNC)
            learner.on_inner_step(step_idx=20, tokens_in_batch=1)

        self.assertEqual(attempts, 2)
        self.assertEqual(comm.hello_count, 1)
        self.assertIn(
            ("oom", {"tokens": 0, "steps": 0, "resync_requested": False}),
            comm._evt.events,
        )
        self.assertEqual(len(comm.sent_deltas), 1)
        self.assertEqual(comm.sent_deltas[0][1], 0)

    def test_failed_resync_apply_retries_resync_request(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            comm = _FakeComm()
            model = _ResettableSequential()
            learner = DilocoLearner(
                model=model,
                cfg=_make_config(pathlib.Path(d)),
                comm=comm,
                intra_pg=None,
                is_pg_root=True,
            )
            with torch.no_grad():
                learner._resolve_param("0.weight").fill_(2.0)

            learner.reset_after_exception()
            comm.inbound[0] = (0, torch.ones(5), MsgType.RESYNC)
            learner.on_inner_step(step_idx=10, tokens_in_batch=1)
            comm.inbound[0] = (0, torch.ones(6), MsgType.RESYNC)
            learner.on_inner_step(step_idx=20, tokens_in_batch=1)

        self.assertEqual(comm.hello_count, 2)
        self.assertEqual(len(comm.sent_deltas), 1)
        self.assertEqual(comm.sent_deltas[0][1], 0)
        self.assertEqual(comm.sent_deltas[0][2].tolist(), [0.0] * 6)
        self.assertTrue(
            any(event == "inbound_apply_failed" for event, _ in comm._evt.events)
        )

    def test_runtime_error_resync_apply_retries_resync_request(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            comm = _FakeComm()
            model = _ResettableSequential()
            learner = DilocoLearner(
                model=model,
                cfg=_make_config(pathlib.Path(d)),
                comm=comm,
                intra_pg=None,
                is_pg_root=True,
            )
            original_with_unshard = learner._with_unshard
            fail_apply = True

            def with_unshard_fails_once(fn) -> None:
                nonlocal fail_apply
                if fail_apply:
                    fail_apply = False
                    raise RuntimeError("unshard failed")
                original_with_unshard(fn)

            learner._with_unshard = with_unshard_fails_once
            learner.reset_after_exception()
            comm.inbound[0] = (0, torch.ones(6), MsgType.RESYNC)
            learner.on_inner_step(step_idx=10, tokens_in_batch=1)
            comm.inbound[0] = (0, torch.ones(6), MsgType.RESYNC)
            learner.on_inner_step(step_idx=20, tokens_in_batch=1)

        self.assertEqual(comm.hello_count, 2)
        self.assertEqual(len(comm.sent_deltas), 1)
        self.assertEqual(comm.sent_deltas[0][1], 0)
        self.assertTrue(
            any(event == "inbound_apply_failed" for event, _ in comm._evt.events)
        )

    def test_inner_step_logs_tokens(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            comm = _FakeComm()
            learner = DilocoLearner(
                model=nn.Sequential(nn.Linear(3, 2, bias=False)),
                cfg=_make_config(pathlib.Path(d)),
                comm=comm,
                intra_pg=None,
                is_pg_root=True,
            )

            learner.on_inner_step(step_idx=1, tokens_in_batch=7, loss=1.25)

        self.assertIn(
            (
                "inner_step",
                {
                    "step": 1,
                    "tokens": 7,
                    "tokens_in_batch": 7,
                    "steps": 1,
                    "loss": 1.25,
                },
            ),
            comm._evt.events,
        )

    def test_inner_step_rejects_invalid_loss_without_updating_counters(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            comm = _FakeComm()
            learner = DilocoLearner(
                model=nn.Sequential(nn.Linear(3, 2, bias=False)),
                cfg=_make_config(pathlib.Path(d)),
                comm=comm,
                intra_pg=None,
                is_pg_root=True,
            )

            for loss in (True, "1.0"):
                with self.assertRaisesRegex(TypeError, "loss"):
                    learner.on_inner_step(step_idx=1, tokens_in_batch=7, loss=loss)
            for loss in (math.inf, math.nan):
                with self.assertRaisesRegex(ValueError, "loss"):
                    learner.on_inner_step(step_idx=1, tokens_in_batch=7, loss=loss)

        self.assertEqual(comm.tokens, 0)
        self.assertEqual(comm.steps, 0)
        self.assertEqual(comm._evt.events, [])

    def test_inner_step_exits_on_syncer_kill(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            comm = _FakeComm()
            comm.kill = True
            learner = DilocoLearner(
                model=nn.Sequential(nn.Linear(3, 2, bias=False)),
                cfg=_make_config(pathlib.Path(d)),
                comm=comm,
                intra_pg=None,
                is_pg_root=True,
            )

            with self.assertRaises(SystemExit) as ctx:
                learner.on_inner_step(step_idx=1, tokens_in_batch=7)

        self.assertEqual(ctx.exception.code, LEARNER_FATAL_EXIT_CODE)
        self.assertEqual(comm.tokens, 0)
        self.assertEqual(comm.steps, 0)

    def test_inner_step_exits_when_inbound_requests_kill(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            comm = _FakeComm()
            learner = DilocoLearner(
                model=nn.Sequential(nn.Linear(3, 2, bias=False)),
                cfg=_make_config(pathlib.Path(d)),
                comm=comm,
                intra_pg=None,
                is_pg_root=True,
            )

            def pop_inbound_requests_kill(fragment_id: int):
                comm.kill = True
                return None

            comm.pop_inbound = pop_inbound_requests_kill

            with self.assertRaises(SystemExit) as ctx:
                learner.on_inner_step(step_idx=10, tokens_in_batch=7)

        self.assertEqual(ctx.exception.code, LEARNER_FATAL_EXIT_CODE)
        self.assertEqual(comm.sent_deltas, [])
        self.assertEqual(comm.tokens, 7)
        self.assertEqual(comm.steps, 1)

    def test_fragment_broadcast_advances_to_next_round(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            comm = _FakeComm()
            comm.inbound[0] = (7, torch.ones(6), MsgType.FRAGMENT_BCAST)
            learner = DilocoLearner(
                model=nn.Sequential(nn.Linear(3, 2, bias=False)),
                cfg=_make_config(pathlib.Path(d)),
                comm=comm,
                intra_pg=None,
                is_pg_root=True,
            )

            learner.on_inner_step(step_idx=1, tokens_in_batch=1)

        self.assertEqual(learner._round_id[0], 8)
        self.assertEqual(comm.round_id, 8)
        self.assertEqual(learner._theta_last_synced[0].tolist(), [1.0] * 6)

    def test_intra_learner_broadcast_uses_fragment_device(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            comm = _FakeComm()
            comm.inbound[0] = (7, torch.ones(6), MsgType.FRAGMENT_BCAST)
            model = nn.Sequential(nn.Linear(3, 2, bias=False))
            devices: list[torch.device] = []
            orig_broadcast = learner_mod.dist.broadcast

            def fake_broadcast(
                tensor: torch.Tensor,
                src: int,
                group: object,
            ) -> None:
                devices.append(tensor.device)

            learner_mod.dist.broadcast = fake_broadcast
            try:
                learner = DilocoLearner(
                    model=model,
                    cfg=_make_config(pathlib.Path(d)),
                    comm=comm,
                    intra_pg=object(),
                    is_pg_root=True,
                )

                learner.on_inner_step(step_idx=1, tokens_in_batch=1)
            finally:
                learner_mod.dist.broadcast = orig_broadcast

        param_device = model[0].weight.device
        self.assertEqual(devices, [param_device, param_device])
        self.assertEqual(learner._theta_last_synced[0].device, torch.device("cpu"))
        self.assertEqual(learner._round_id[0], 8)

    def test_resync_adopts_canonical_round(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            comm = _FakeComm()
            comm.inbound[0] = (7, torch.ones(6), MsgType.RESYNC)
            learner = DilocoLearner(
                model=nn.Sequential(nn.Linear(3, 2, bias=False)),
                cfg=_make_config(pathlib.Path(d)),
                comm=comm,
                intra_pg=None,
                is_pg_root=True,
            )

            learner.on_inner_step(step_idx=1, tokens_in_batch=1)

        self.assertEqual(learner._round_id[0], 7)
        self.assertEqual(comm.round_id, 7)
        self.assertEqual(learner._theta_last_synced[0].tolist(), [1.0] * 6)

    def test_stale_inbound_update_is_not_applied(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            comm = _FakeComm()
            comm.inbound[0] = (2, torch.ones(6), MsgType.FRAGMENT_BCAST)
            learner = DilocoLearner(
                model=nn.Sequential(nn.Linear(3, 2, bias=False)),
                cfg=_make_config(pathlib.Path(d)),
                comm=comm,
                intra_pg=None,
                is_pg_root=True,
            )
            learner._round_id[0] = 4

            learner.on_inner_step(step_idx=1, tokens_in_batch=1)

        self.assertEqual(learner._round_id[0], 4)
        self.assertEqual(learner._theta_last_synced[0].tolist(), [0.0] * 6)
        self.assertIn(
            (
                "stale_fragment_apply",
                {
                    "fragment_id": 0,
                    "round_id": 2,
                    "current_round_id": 4,
                    "adopted_round_id": 3,
                    "msg_type": "FRAGMENT_BCAST",
                },
            ),
            comm._evt.events,
        )

    def test_duplicate_broadcast_for_current_round_is_not_applied(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            comm = _FakeComm()
            comm.inbound[0] = (3, torch.ones(6), MsgType.FRAGMENT_BCAST)
            model = nn.Sequential(nn.Linear(3, 2, bias=False))
            learner = DilocoLearner(
                model=model,
                cfg=_make_config(pathlib.Path(d)),
                comm=comm,
                intra_pg=None,
                is_pg_root=True,
            )
            learner._round_id[0] = 4

            learner.on_inner_step(step_idx=1, tokens_in_batch=1)

        self.assertEqual(learner._round_id[0], 4)
        self.assertEqual(learner._theta_last_synced[0].tolist(), [0.0] * 6)
        self.assertIn(
            (
                "stale_fragment_apply",
                {
                    "fragment_id": 0,
                    "round_id": 3,
                    "current_round_id": 4,
                    "adopted_round_id": 4,
                    "msg_type": "FRAGMENT_BCAST",
                },
            ),
            comm._evt.events,
        )

    def test_same_round_resync_refreshes_current_round(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            comm = _FakeComm()
            comm.inbound[0] = (4, torch.ones(6), MsgType.RESYNC)
            learner = DilocoLearner(
                model=nn.Sequential(nn.Linear(3, 2, bias=False)),
                cfg=_make_config(pathlib.Path(d)),
                comm=comm,
                intra_pg=None,
                is_pg_root=True,
            )
            learner._round_id[0] = 4

            learner.on_inner_step(step_idx=1, tokens_in_batch=1)

        self.assertEqual(learner._round_id[0], 4)
        self.assertEqual(learner._theta_last_synced[0].tolist(), [1.0] * 6)

    def test_older_resync_adopts_canonical_round(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            comm = _FakeComm()
            comm.inbound[0] = (2, torch.ones(6), MsgType.RESYNC)
            learner = DilocoLearner(
                model=nn.Sequential(nn.Linear(3, 2, bias=False)),
                cfg=_make_config(pathlib.Path(d)),
                comm=comm,
                intra_pg=None,
                is_pg_root=True,
            )
            learner._round_id[0] = 4

            learner.on_inner_step(step_idx=1, tokens_in_batch=1)

        self.assertEqual(learner._round_id[0], 2)
        self.assertEqual(learner._theta_last_synced[0].tolist(), [1.0] * 6)
        self.assertFalse(
            any(event == "stale_fragment_apply" for event, _ in comm._evt.events)
        )

    def test_bad_inbound_payload_is_logged_and_dropped(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            comm = _FakeComm()
            comm.inbound[0] = (4, torch.ones(5), MsgType.FRAGMENT_BCAST)
            learner = DilocoLearner(
                model=nn.Sequential(nn.Linear(3, 2, bias=False)),
                cfg=_make_config(pathlib.Path(d)),
                comm=comm,
                intra_pg=None,
                is_pg_root=True,
            )

            learner.on_inner_step(step_idx=1, tokens_in_batch=1)

        self.assertEqual(learner._round_id[0], 0)
        self.assertEqual(learner._theta_last_synced[0].tolist(), [0.0] * 6)
        event, fields = comm._evt.events[-1]
        self.assertEqual(event, "inbound_apply_failed")
        self.assertEqual(fields["fragment_id"], 0)
        self.assertEqual(fields["round_id"], 4)
        self.assertEqual(fields["adopted_round_id"], 5)
        self.assertEqual(fields["msg_type"], "FRAGMENT_BCAST")
        self.assertIn("numel", fields["error"])

    def test_inbound_payload_dtype_mismatch_is_logged_and_dropped(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            comm = _FakeComm()
            comm.inbound[0] = (
                4,
                torch.ones(6, dtype=torch.float64),
                MsgType.FRAGMENT_BCAST,
            )
            learner = DilocoLearner(
                model=nn.Sequential(nn.Linear(3, 2, bias=False)),
                cfg=_make_config(pathlib.Path(d)),
                comm=comm,
                intra_pg=None,
                is_pg_root=True,
            )

            learner.on_inner_step(step_idx=1, tokens_in_batch=1)

        self.assertEqual(learner._round_id[0], 0)
        self.assertEqual(learner._theta_last_synced[0].tolist(), [0.0] * 6)
        event, fields = comm._evt.events[-1]
        self.assertEqual(event, "inbound_apply_failed")
        self.assertIn("write payload dtype", fields["error"])

    def test_inner_step_rejects_negative_tokens(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            learner = DilocoLearner(
                model=nn.Sequential(nn.Linear(3, 2, bias=False)),
                cfg=_make_config(pathlib.Path(d)),
                comm=_FakeComm(),
                intra_pg=None,
                is_pg_root=True,
            )

            with self.assertRaisesRegex(ValueError, "tokens_in_batch"):
                learner.on_inner_step(step_idx=1, tokens_in_batch=-1)

    def test_inner_step_rejects_negative_step_index(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            learner = DilocoLearner(
                model=nn.Sequential(nn.Linear(3, 2, bias=False)),
                cfg=_make_config(pathlib.Path(d)),
                comm=_FakeComm(),
                intra_pg=None,
                is_pg_root=True,
            )

            with self.assertRaisesRegex(ValueError, "step_idx"):
                learner.on_inner_step(step_idx=-1, tokens_in_batch=1)

    def test_inner_step_rejects_bool_and_non_int_step_index(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            learner = DilocoLearner(
                model=nn.Sequential(nn.Linear(3, 2, bias=False)),
                cfg=_make_config(pathlib.Path(d)),
                comm=_FakeComm(),
                intra_pg=None,
                is_pg_root=True,
            )

            for step_idx in (True, 1.5, "1"):
                with self.assertRaisesRegex(TypeError, "step_idx"):
                    learner.on_inner_step(step_idx=step_idx, tokens_in_batch=1)

    def test_inner_step_rejects_bool_and_non_int_tokens(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            learner = DilocoLearner(
                model=nn.Sequential(nn.Linear(3, 2, bias=False)),
                cfg=_make_config(pathlib.Path(d)),
                comm=_FakeComm(),
                intra_pg=None,
                is_pg_root=True,
            )

            for tokens_in_batch in (True, 1.5, "1"):
                with self.assertRaisesRegex(TypeError, "tokens_in_batch"):
                    learner.on_inner_step(step_idx=1, tokens_in_batch=tokens_in_batch)

    def test_nccl_error_detector(self) -> None:
        self.assertTrue(is_nccl_error(RuntimeError("NCCL watchdog timeout")))
        self.assertTrue(
            is_nccl_error(RuntimeError("ProcessGroupNCCL collective failed"))
        )
        self.assertFalse(is_nccl_error(RuntimeError("ordinary runtime error")))

    def test_payload_dtype_from_name(self) -> None:
        self.assertEqual(payload_dtype_from_name("float32"), torch.float32)
        with self.assertRaisesRegex(ValueError, "unsupported payload dtype"):
            payload_dtype_from_name("int8")
        with self.assertRaisesRegex(TypeError, "payload dtype name"):
            payload_dtype_from_name(object())
        with self.assertRaisesRegex(ValueError, "non-empty"):
            payload_dtype_from_name(" ")
        with self.assertRaisesRegex(ValueError, "whitespace"):
            payload_dtype_from_name(" float32")

    def test_example_checkpoint_restore_logs_malformed_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            model = nn.Sequential(nn.Linear(3, 2, bias=False))
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            event_log = _FakeEventLog()
            learner = DilocoLearner(
                model=model,
                cfg=cfg,
                comm=_FakeComm(),
                intra_pg=None,
                is_pg_root=True,
            )

            start_step = _restore_learner_checkpoint(
                {"model": model.state_dict(), "step": 1},
                model,
                opt,
                learner,
                event_log,
            )

        self.assertEqual(start_step, 0)
        self.assertEqual(event_log.events[-1][0], "learner_checkpoint_restore_failed")

    def test_example_checkpoint_restore_rolls_back_partial_model_load(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            model = nn.Sequential(nn.Linear(3, 2, bias=False))
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            event_log = _FakeEventLog()
            learner = DilocoLearner(
                model=model,
                cfg=cfg,
                comm=_FakeComm(),
                intra_pg=None,
                is_pg_root=True,
            )
            original_weight = model[0].weight.detach().clone()
            bad_model_state = {
                name: tensor.detach().clone()
                for name, tensor in model.state_dict().items()
            }
            bad_model_state["0.weight"].fill_(7.0)

            start_step = _restore_learner_checkpoint(
                {
                    "model": bad_model_state,
                    "optimizer": {"malformed": True},
                    "fragment_state": learner.fragment_state_dict(),
                    "step": 1,
                },
                model,
                opt,
                learner,
                event_log,
            )

        self.assertEqual(start_step, 0)
        self.assertEqual(model[0].weight, original_weight)
        self.assertEqual(event_log.events[-1][0], "learner_checkpoint_restore_failed")

    def test_example_checkpoint_restore_tolerates_log_failure(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            model = nn.Sequential(nn.Linear(3, 2, bias=False))
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            learner = DilocoLearner(
                model=model,
                cfg=cfg,
                comm=_FakeComm(),
                intra_pg=None,
                is_pg_root=True,
            )

            start_step = _restore_learner_checkpoint(
                {"model": model.state_dict(), "step": 1},
                model,
                opt,
                learner,
                _FailingEventLog(),
            )

        self.assertEqual(start_step, 0)

    def test_infer_num_tokens(self) -> None:
        self.assertEqual(infer_num_tokens(_Batch(13)), 13)
        self.assertEqual(infer_num_tokens({"num_tokens": 17}), 17)
        self.assertEqual(infer_num_tokens(torch.zeros(2, 3)), 6)
        self.assertEqual(
            infer_num_tokens((torch.zeros(2), {"num_tokens": 5})),
            7,
        )
        with self.assertRaisesRegex(TypeError, "cannot infer token count"):
            infer_num_tokens(object())
        with self.assertRaisesRegex(ValueError, "num_tokens"):
            infer_num_tokens(_Batch(-1))
        for num_tokens in (True, 1.5, "1"):
            with self.assertRaisesRegex(TypeError, "num_tokens"):
                infer_num_tokens(_Batch(num_tokens))

    def test_handle_step_exception_exits_for_nccl_error(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            comm = _FakeComm()
            learner = DilocoLearner(
                model=nn.Sequential(nn.Linear(3, 2, bias=False)),
                cfg=_make_config(pathlib.Path(d)),
                comm=comm,
                intra_pg=None,
                is_pg_root=True,
            )

            with self.assertRaises(SystemExit) as ctx:
                learner.handle_step_exception(RuntimeError("NCCL timed out"))

        self.assertEqual(ctx.exception.code, LEARNER_FATAL_EXIT_CODE)
        self.assertEqual(comm._evt.events[-1][0], "fatal")


class TestLearnerComm(TestCase):
    def test_constructor_validates_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            for field_name, kwargs in (
                ("cfg", {"cfg": object()}),
                ("learner_id", {"learner_id": True}),
                ("learner_id", {"learner_id": "0"}),
                ("syncer_rank", {"syncer_rank": True}),
                ("syncer_rank", {"syncer_rank": "0"}),
                ("event_log", {"event_log": object()}),
                ("codec", {"codec": _BadCodec()}),
            ):
                fields = {
                    "cfg": cfg,
                    "pg": None,
                    "learner_id": 0,
                    "syncer_rank": 0,
                    "event_log": _FakeEventLog(),
                }
                fields.update(kwargs)
                with self.assertRaisesRegex(TypeError, field_name):
                    LearnerComm(**fields)
            for field_name, kwargs in (
                ("learner_id", {"learner_id": 1}),
                ("syncer_rank", {"syncer_rank": -1}),
            ):
                fields = {
                    "cfg": cfg,
                    "pg": None,
                    "learner_id": 0,
                    "syncer_rank": 0,
                    "event_log": _FakeEventLog(),
                }
                fields.update(kwargs)
                with self.assertRaisesRegex(ValueError, field_name):
                    LearnerComm(**fields)

    def test_update_counters_validates_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            comm = LearnerComm(
                cfg=_make_config(pathlib.Path(d)),
                pg=None,
                learner_id=0,
                syncer_rank=0,
                event_log=_FakeEventLog(),
            )

            with self.assertRaisesRegex(ValueError, "tokens_delta"):
                comm.update_counters(tokens_delta=-1)
            with self.assertRaisesRegex(ValueError, "steps_delta"):
                comm.update_counters(tokens_delta=0, steps_delta=0)
            for field_name, kwargs in (
                ("tokens_delta", {"tokens_delta": True}),
                ("tokens_delta", {"tokens_delta": 1.5}),
                ("steps_delta", {"tokens_delta": 0, "steps_delta": True}),
                ("steps_delta", {"tokens_delta": 0, "steps_delta": 1.5}),
            ):
                with self.assertRaisesRegex(TypeError, field_name):
                    comm.update_counters(**kwargs)

    def test_log_inner_step_validates_counters(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            comm = LearnerComm(
                cfg=_make_config(pathlib.Path(d)),
                pg=None,
                learner_id=0,
                syncer_rank=0,
                event_log=_FakeEventLog(),
            )

            with self.assertRaisesRegex(ValueError, "step_idx"):
                comm.log_inner_step(step_idx=-1, tokens_in_batch=1)
            with self.assertRaisesRegex(ValueError, "tokens_in_batch"):
                comm.log_inner_step(step_idx=1, tokens_in_batch=-1)
            for field_name, kwargs in (
                ("step_idx", {"step_idx": True, "tokens_in_batch": 1}),
                ("step_idx", {"step_idx": "1", "tokens_in_batch": 1}),
                ("tokens_in_batch", {"step_idx": 1, "tokens_in_batch": True}),
                ("tokens_in_batch", {"step_idx": 1, "tokens_in_batch": "1"}),
            ):
                with self.assertRaisesRegex(TypeError, field_name):
                    comm.log_inner_step(**kwargs)

            for loss in (True, "1.0"):
                with self.assertRaisesRegex(TypeError, "loss"):
                    comm.log_inner_step(step_idx=1, tokens_in_batch=1, loss=loss)
            for loss in (math.inf, math.nan):
                with self.assertRaisesRegex(ValueError, "loss"):
                    comm.log_inner_step(step_idx=1, tokens_in_batch=1, loss=loss)

        self.assertEqual(comm._evt.events, [])

    def test_log_oom_validates_resync_flag(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            comm = LearnerComm(
                cfg=_make_config(pathlib.Path(d)),
                pg=None,
                learner_id=0,
                syncer_rank=0,
                event_log=_FakeEventLog(),
            )

            for resync_requested in (0, "false", object()):
                with self.assertRaisesRegex(TypeError, "resync_requested"):
                    comm.log_oom(resync_requested=resync_requested)

    def test_log_fatal_validates_error(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            comm = LearnerComm(
                cfg=_make_config(pathlib.Path(d)),
                pg=None,
                learner_id=0,
                syncer_rank=0,
                event_log=_FakeEventLog(),
            )

            for error in ("nccl timeout", object()):
                with self.assertRaisesRegex(TypeError, "BaseException"):
                    comm.log_fatal(error)

    def test_log_stale_inbound_apply_validates_fields(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            comm = LearnerComm(
                cfg=_make_config(pathlib.Path(d)),
                pg=None,
                learner_id=0,
                syncer_rank=0,
                event_log=_FakeEventLog(),
            )
            base_kwargs = {
                "fragment_id": 0,
                "round_id": 0,
                "current_round_id": 0,
                "adopted_round_id": 0,
                "msg_type": MsgType.FRAGMENT_BCAST,
            }

            for field_name, value in (
                ("fragment_id", -1),
                ("round_id", -1),
                ("current_round_id", -1),
                ("adopted_round_id", -1),
            ):
                with self.assertRaisesRegex(ValueError, field_name):
                    comm.log_stale_inbound_apply(
                        **{**base_kwargs, field_name: value}
                    )
            for field_name, value in (
                ("fragment_id", True),
                ("round_id", True),
                ("current_round_id", True),
                ("adopted_round_id", True),
                ("msg_type", True),
            ):
                with self.assertRaisesRegex(TypeError, field_name):
                    comm.log_stale_inbound_apply(
                        **{**base_kwargs, field_name: value}
                    )
            with self.assertRaisesRegex(ValueError, "msg_type"):
                comm.log_stale_inbound_apply(
                    **{**base_kwargs, "msg_type": MsgType.GOODBYE}
                )

    def test_log_inbound_apply_failed_validates_fields(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            comm = LearnerComm(
                cfg=_make_config(pathlib.Path(d)),
                pg=None,
                learner_id=0,
                syncer_rank=0,
                event_log=_FakeEventLog(),
            )
            base_kwargs = {
                "fragment_id": 0,
                "round_id": 0,
                "adopted_round_id": 0,
                "msg_type": MsgType.FRAGMENT_BCAST,
                "error": RuntimeError("bad payload"),
            }

            for field_name, value in (
                ("fragment_id", -1),
                ("round_id", -1),
                ("adopted_round_id", -1),
            ):
                with self.assertRaisesRegex(ValueError, field_name):
                    comm.log_inbound_apply_failed(
                        **{**base_kwargs, field_name: value}
                    )
            for field_name, value in (
                ("fragment_id", True),
                ("round_id", True),
                ("adopted_round_id", True),
                ("msg_type", True),
                ("error", "bad payload"),
            ):
                with self.assertRaisesRegex(TypeError, field_name):
                    comm.log_inbound_apply_failed(
                        **{**base_kwargs, field_name: value}
                    )
            with self.assertRaisesRegex(ValueError, "msg_type"):
                comm.log_inbound_apply_failed(
                    **{**base_kwargs, "msg_type": MsgType.GOODBYE}
                )

    def test_send_fragment_delta_validates_payload(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            comm = LearnerComm(
                cfg=_make_config(pathlib.Path(d)),
                pg=None,
                learner_id=0,
                syncer_rank=0,
                event_log=_FakeEventLog(),
            )

            with self.assertRaisesRegex(ValueError, "fragment_id"):
                comm.send_fragment_delta(7, 0, torch.ones(6))
            with self.assertRaisesRegex(ValueError, "round_id"):
                comm.send_fragment_delta(0, -1, torch.ones(6))
            with self.assertRaisesRegex(ValueError, "1D"):
                comm.send_fragment_delta(0, 0, torch.ones(2, 3))
            with self.assertRaisesRegex(ValueError, "floating point"):
                comm.send_fragment_delta(0, 0, torch.ones(6, dtype=torch.int64))
            with self.assertRaisesRegex(ValueError, "payload dtype"):
                comm.send_fragment_delta(0, 0, torch.ones(6, dtype=torch.float64))
            with self.assertRaisesRegex(ValueError, "finite"):
                comm.send_fragment_delta(0, 0, torch.full((6,), float("inf")))

            for field_name, kwargs in (
                ("fragment_id", {"fragment_id": True}),
                ("fragment_id", {"fragment_id": "0"}),
                ("round_id", {"round_id": True}),
                ("round_id", {"round_id": "0"}),
                ("delta_flat", {"delta_flat": [1.0] * 6}),
            ):
                fields = {
                    "fragment_id": 0,
                    "round_id": 0,
                    "delta_flat": torch.ones(6),
                }
                fields.update(kwargs)
                with self.assertRaisesRegex(TypeError, field_name):
                    comm.send_fragment_delta(**fields)

    def test_send_fragment_delta_validates_encoded_payload(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            for encoded in (
                "not a tensor",
                torch.ones(2, 3),
                torch.tensor([float("nan")]),
            ):
                comm = LearnerComm(
                    cfg=_make_config(pathlib.Path(d)),
                    pg=None,
                    learner_id=0,
                    syncer_rank=0,
                    event_log=_FakeEventLog(),
                    codec=_EncodeCodec(encoded),
                )

                with self.assertRaisesRegex((TypeError, ValueError), "encoded"):
                    comm.send_fragment_delta(0, 0, torch.ones(6))

    def test_fragment_delta_send_is_reaped_on_next_send(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            event_log = _FakeEventLog()
            comm = LearnerComm(
                cfg=cfg,
                pg=None,
                learner_id=0,
                syncer_rank=0,
                event_log=event_log,
            )
            sent: list[tuple[int, int]] = []
            reaped: list[list[_FakeWork]] = []
            orig_isend_msg = learner_mod.isend_msg
            orig_wait_works = learner_mod.wait_works

            def fake_isend_msg(pg, dst, header, payload):
                sent.append((header.fragment_id, header.round))
                return [_FakeWork()]

            def fake_wait_works(works, timeout_s, description):
                reaped.append(works)

            learner_mod.isend_msg = fake_isend_msg
            learner_mod.wait_works = fake_wait_works
            try:
                comm.send_fragment_delta(0, 0, torch.ones(1))
                self.assertEqual(reaped, [])

                comm.send_fragment_delta(0, 1, torch.ones(1))
            finally:
                learner_mod.isend_msg = orig_isend_msg
                learner_mod.wait_works = orig_wait_works

        self.assertEqual(sent, [(0, 0), (0, 1)])
        self.assertEqual(len(reaped), 1)
        self.assertIn(
            ("fragment_send_reaped", {"fragment_id": 0, "round_id": 0}),
            event_log.events,
        )

    def test_send_goodbye_logs_send_failure(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            comm = LearnerComm(
                cfg=_make_config(pathlib.Path(d)),
                pg=None,
                learner_id=0,
                syncer_rank=0,
                event_log=event_log,
            )
            orig_send_msg = learner_mod.send_msg

            def fake_send_msg(*args, **kwargs) -> None:
                raise RuntimeError("send failed")

            learner_mod.send_msg = fake_send_msg
            try:
                comm.send_goodbye()
            finally:
                learner_mod.send_msg = orig_send_msg

        self.assertEqual(event_log.events[-1][0], "goodbye_send_failed")
        self.assertIn("send failed", event_log.events[-1][1]["error"])

    def test_control_sends_use_configured_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            event_log = _FakeEventLog()
            comm = LearnerComm(
                cfg=cfg,
                pg=None,
                learner_id=0,
                syncer_rank=0,
                event_log=event_log,
            )
            calls: list[tuple[MsgType, float | None]] = []
            orig_send_msg = learner_mod.send_msg

            def fake_send_msg(pg, dst, header, payload, **kwargs) -> None:
                calls.append((header.msg_type, kwargs.get("timeout_s")))

            learner_mod.send_msg = fake_send_msg
            try:
                comm.send_hello()
                comm.send_goodbye()
            finally:
                learner_mod.send_msg = orig_send_msg

        self.assertEqual(
            calls,
            [
                (MsgType.HELLO, cfg.learner_timeout_s),
                (MsgType.GOODBYE, cfg.learner_timeout_s),
            ],
        )

    def test_start_stops_threads_when_initial_hello_fails(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            comm = LearnerComm(
                cfg=_make_config(pathlib.Path(d)),
                pg=None,
                learner_id=0,
                syncer_rank=0,
                event_log=_FakeEventLog(),
            )
            threads: list[object] = []
            orig_thread = learner_mod.threading.Thread
            orig_send_msg = learner_mod.send_msg

            class FakeThread:
                def __init__(self, target, name: str, daemon: bool) -> None:
                    self.name = name
                    self.started = False
                    self.joins: list[float] = []
                    threads.append(self)

                def start(self) -> None:
                    self.started = True

                def join(self, timeout: float) -> None:
                    if not self.started:
                        raise RuntimeError("cannot join thread before it is started")
                    self.joins.append(timeout)

            def fake_send_msg(*args, **kwargs) -> None:
                raise RuntimeError("hello failed")

            learner_mod.threading.Thread = FakeThread
            learner_mod.send_msg = fake_send_msg
            try:
                with self.assertRaisesRegex(RuntimeError, "hello failed"):
                    comm.start()
            finally:
                learner_mod.threading.Thread = orig_thread
                learner_mod.send_msg = orig_send_msg

        self.assertEqual([thread.name for thread in threads], [
            "diloco-learner-rx",
            "diloco-learner-hb",
        ])
        self.assertEqual(threads[0].joins, [10.0])
        self.assertEqual(threads[1].joins, [])
        self.assertTrue(comm._stop.is_set())

    def test_start_sends_hello_before_starting_heartbeat(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            comm = LearnerComm(
                cfg=_make_config(pathlib.Path(d)),
                pg=None,
                learner_id=0,
                syncer_rank=0,
                event_log=_FakeEventLog(),
            )
            order: list[str] = []
            orig_thread = learner_mod.threading.Thread
            orig_send_msg = learner_mod.send_msg

            class FakeThread:
                def __init__(self, target, name: str, daemon: bool) -> None:
                    self.name = name

                def start(self) -> None:
                    order.append(self.name)

            def fake_send_msg(pg, dst, header, payload, **kwargs) -> None:
                order.append(header.msg_type.name)

            learner_mod.threading.Thread = FakeThread
            learner_mod.send_msg = fake_send_msg
            try:
                comm.start()
            finally:
                learner_mod.threading.Thread = orig_thread
                learner_mod.send_msg = orig_send_msg

        self.assertEqual(order, ["diloco-learner-rx", "HELLO", "diloco-learner-hb"])

    def test_stop_joins_background_threads(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = dataclasses.replace(
                _make_config(pathlib.Path(d)),
                learner_timeout_s=2.0,
            )
            comm = LearnerComm(
                cfg=cfg,
                pg=None,
                learner_id=0,
                syncer_rank=0,
                event_log=_FakeEventLog(),
            )
            threads: list[object] = []
            orig_thread = learner_mod.threading.Thread
            orig_send_msg = learner_mod.send_msg

            class FakeThread:
                def __init__(self, target, name: str, daemon: bool) -> None:
                    self.name = name
                    self.started = False
                    self.joins: list[float] = []
                    threads.append(self)

                def start(self) -> None:
                    self.started = True

                def join(self, timeout: float) -> None:
                    if not self.started:
                        raise RuntimeError("cannot join thread before it is started")
                    self.joins.append(timeout)

            def fake_send_msg(*args, **kwargs) -> None:
                pass

            learner_mod.threading.Thread = FakeThread
            learner_mod.send_msg = fake_send_msg
            try:
                comm.start()
                comm.stop()
            finally:
                learner_mod.threading.Thread = orig_thread
                learner_mod.send_msg = orig_send_msg

        self.assertEqual([thread.name for thread in threads], [
            "diloco-learner-rx",
            "diloco-learner-hb",
        ])
        self.assertEqual(threads[0].joins, [2.0])
        self.assertEqual(threads[1].joins, [2.0])

    def test_heartbeat_loop_drops_send_error_after_stop(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            cfg = dataclasses.replace(
                _make_config(pathlib.Path(d)),
                heartbeat_interval_s=0.001,
                learner_timeout_s=1.0,
            )
            comm = LearnerComm(
                cfg=cfg,
                pg=None,
                learner_id=0,
                syncer_rank=0,
                event_log=event_log,
            )
            orig_send_msg = learner_mod.send_msg

            def fake_send_msg(*args, **kwargs) -> None:
                comm._stop.set()
                raise RuntimeError("heartbeat failed after stop")

            learner_mod.send_msg = fake_send_msg
            try:
                comm._heartbeat_loop()
            finally:
                learner_mod.send_msg = orig_send_msg

        self.assertEqual(event_log.events, [])

    def test_receiver_loop_drops_message_after_stop(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            comm = LearnerComm(
                cfg=_make_config(pathlib.Path(d)),
                pg=None,
                learner_id=0,
                syncer_rank=0,
                event_log=event_log,
            )
            header = Header(
                MsgType.FRAGMENT_BCAST,
                learner_id=0,
                round=1,
                fragment_id=0,
                payload_numel=6,
                payload_dtype_code=dtype_code(torch.float32),
            )
            orig_recv_msg = learner_mod.recv_msg

            def fake_recv_msg(pg, src, **kwargs):
                comm._stop.set()
                return header, torch.ones(6), 0

            learner_mod.recv_msg = fake_recv_msg
            try:
                comm._receiver_loop()
            finally:
                learner_mod.recv_msg = orig_recv_msg

        self.assertIsNone(comm.pop_inbound(0))
        self.assertEqual(event_log.events, [])

    def test_receiver_loop_drops_protocol_error_after_stop(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            comm = LearnerComm(
                cfg=_make_config(pathlib.Path(d)),
                pg=None,
                learner_id=0,
                syncer_rank=0,
                event_log=event_log,
            )
            orig_recv_msg = learner_mod.recv_msg

            def fake_recv_msg(pg, src, **kwargs):
                comm._stop.set()
                raise CorruptMessageError("bad header")

            learner_mod.recv_msg = fake_recv_msg
            try:
                comm._receiver_loop()
            finally:
                learner_mod.recv_msg = orig_recv_msg

        self.assertEqual(event_log.events, [])

    def test_receiver_loop_uses_configured_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            cfg = dataclasses.replace(
                _make_config(pathlib.Path(d)),
                learner_timeout_s=2.0,
            )
            comm = LearnerComm(
                cfg=cfg,
                pg=None,
                learner_id=0,
                syncer_rank=0,
                event_log=event_log,
            )
            orig_recv_msg = learner_mod.recv_msg
            calls: list[float | None] = []

            def fake_recv_msg(pg, src, **kwargs):
                calls.append(kwargs.get("timeout_s"))
                if len(calls) == 2:
                    comm._stop.set()
                raise LearnerCommTimeout("poll timeout")

            learner_mod.recv_msg = fake_recv_msg
            try:
                comm._receiver_loop()
            finally:
                learner_mod.recv_msg = orig_recv_msg

        self.assertEqual(calls, [2.0, 2.0])
        self.assertEqual(event_log.events, [])

    def test_inbound_update_rejects_wrong_learner_id(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            comm = LearnerComm(
                cfg=_make_config(pathlib.Path(d)),
                pg=None,
                learner_id=0,
                syncer_rank=0,
                event_log=event_log,
            )
            comm._store_inbound_update(
                Header(
                    MsgType.FRAGMENT_BCAST,
                    learner_id=1,
                    fragment_id=0,
                    payload_numel=6,
                    payload_dtype_code=dtype_code(torch.float32),
                ),
                torch.ones(6),
                MsgType.FRAGMENT_BCAST,
            )

        self.assertIsNone(comm.pop_inbound(0))
        self.assertEqual(event_log.events[-1][0], "corrupt_msg")
        self.assertIn("learner_id mismatch", event_log.events[-1][1]["error"])

    def test_repeated_inbound_protocol_errors_request_exit(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            comm = LearnerComm(
                cfg=_make_config(pathlib.Path(d)),
                pg=None,
                learner_id=0,
                syncer_rank=0,
                event_log=event_log,
            )
            header = Header(
                MsgType.FRAGMENT_BCAST,
                learner_id=1,
                fragment_id=0,
                payload_numel=6,
                payload_dtype_code=dtype_code(torch.float32),
            )

            for _ in range(3):
                comm._store_inbound_update(
                    header,
                    torch.ones(6),
                    MsgType.FRAGMENT_BCAST,
                )

        self.assertTrue(comm.kill_requested())
        self.assertTrue(comm._stop.is_set())
        corrupt_events = [
            fields for event, fields in event_log.events if event == "corrupt_msg"
        ]
        self.assertEqual(
            [fields["protocol_error_count"] for fields in corrupt_events],
            [1, 2, 3],
        )

    def test_inbound_update_counts_unexpected_message_type_as_corrupt(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            comm = LearnerComm(
                cfg=_make_config(pathlib.Path(d)),
                pg=None,
                learner_id=0,
                syncer_rank=0,
                event_log=event_log,
            )
            comm._store_inbound_update(
                Header(
                    MsgType.FRAGMENT_DELTA,
                    learner_id=0,
                    fragment_id=0,
                    payload_numel=6,
                    payload_dtype_code=dtype_code(torch.float32),
                ),
                torch.ones(6),
                MsgType.FRAGMENT_DELTA,
            )

        self.assertIsNone(comm.pop_inbound(0))
        self.assertEqual(event_log.events[-1][0], "corrupt_msg")
        self.assertEqual(
            event_log.events[-1][1]["msg_type"], int(MsgType.FRAGMENT_DELTA)
        )
        self.assertEqual(event_log.events[-1][1]["fragment_id"], 0)
        self.assertIn("unexpected inbound", event_log.events[-1][1]["error"])

    def test_inbound_update_validates_message_type_before_logging(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            comm = LearnerComm(
                cfg=_make_config(pathlib.Path(d)),
                pg=None,
                learner_id=0,
                syncer_rank=0,
                event_log=event_log,
            )
            header = Header(
                MsgType.FRAGMENT_BCAST,
                learner_id=0,
                fragment_id=0,
                payload_numel=6,
                payload_dtype_code=dtype_code(torch.float32),
            )

            for msg_type in (True, "FRAGMENT_BCAST"):
                with self.assertRaisesRegex(TypeError, "msg_type"):
                    comm._store_inbound_update(header, torch.ones(6), msg_type)
            with self.assertRaisesRegex(ValueError, "msg_type"):
                comm._store_inbound_update(header, torch.ones(6), 255)

        self.assertEqual(event_log.events, [])

    def test_inbound_update_rejects_unknown_fragment(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            comm = LearnerComm(
                cfg=_make_config(pathlib.Path(d)),
                pg=None,
                learner_id=0,
                syncer_rank=0,
                event_log=event_log,
            )
            comm._store_inbound_update(
                Header(
                    MsgType.FRAGMENT_BCAST,
                    learner_id=0,
                    fragment_id=7,
                    payload_numel=6,
                    payload_dtype_code=dtype_code(torch.float32),
                ),
                torch.ones(6),
                MsgType.FRAGMENT_BCAST,
            )

        self.assertIsNone(comm.pop_inbound(7))
        self.assertEqual(event_log.events[-1][0], "corrupt_msg")
        self.assertIn("unknown fragment_id", event_log.events[-1][1]["error"])

    def test_inbound_update_counts_missing_payload_as_corrupt(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            comm = LearnerComm(
                cfg=_make_config(pathlib.Path(d)),
                pg=None,
                learner_id=0,
                syncer_rank=0,
                event_log=event_log,
            )
            comm._store_inbound_update(
                Header(
                    MsgType.FRAGMENT_BCAST,
                    learner_id=0,
                    fragment_id=0,
                    payload_numel=6,
                    payload_dtype_code=dtype_code(torch.float32),
                ),
                None,
                MsgType.FRAGMENT_BCAST,
            )

        self.assertIsNone(comm.pop_inbound(0))
        self.assertEqual(event_log.events[-1][0], "corrupt_msg")
        self.assertEqual(event_log.events[-1][1]["fragment_id"], 0)
        self.assertIn("missing payload", event_log.events[-1][1]["error"])

    def test_inbound_update_rejects_non_tensor_decode(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            comm = LearnerComm(
                cfg=_make_config(pathlib.Path(d)),
                pg=None,
                learner_id=0,
                syncer_rank=0,
                event_log=event_log,
                codec=_NonTensorCodec(),
            )
            comm._store_inbound_update(
                Header(
                    MsgType.FRAGMENT_BCAST,
                    learner_id=0,
                    fragment_id=0,
                    payload_numel=6,
                    payload_dtype_code=dtype_code(torch.float32),
                ),
                torch.ones(6),
                MsgType.FRAGMENT_BCAST,
            )

        self.assertIsNone(comm.pop_inbound(0))
        self.assertEqual(event_log.events[-1][0], "corrupt_msg")
        self.assertIn(
            "invalid inbound fragment update",
            event_log.events[-1][1]["error"],
        )

    def test_inbound_update_logs_decode_runtime_error(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            comm = LearnerComm(
                cfg=_make_config(pathlib.Path(d)),
                pg=None,
                learner_id=0,
                syncer_rank=0,
                event_log=event_log,
                codec=_DecodeErrorCodec(),
            )
            comm._store_inbound_update(
                Header(
                    MsgType.FRAGMENT_BCAST,
                    learner_id=0,
                    fragment_id=0,
                    payload_numel=6,
                    payload_dtype_code=dtype_code(torch.float32),
                ),
                torch.ones(6),
                MsgType.FRAGMENT_BCAST,
            )

        self.assertIsNone(comm.pop_inbound(0))
        self.assertEqual(event_log.events[-1][0], "corrupt_msg")
        self.assertIn("decode failed", event_log.events[-1][1]["error"])

    def test_inbound_update_rejects_nonfinite_decode(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            comm = LearnerComm(
                cfg=_make_config(pathlib.Path(d)),
                pg=None,
                learner_id=0,
                syncer_rank=0,
                event_log=event_log,
            )
            comm._store_inbound_update(
                Header(
                    MsgType.FRAGMENT_BCAST,
                    learner_id=0,
                    fragment_id=0,
                    payload_numel=6,
                    payload_dtype_code=dtype_code(torch.float32),
                ),
                torch.full((6,), float("inf")),
                MsgType.FRAGMENT_BCAST,
            )

        self.assertIsNone(comm.pop_inbound(0))
        self.assertEqual(event_log.events[-1][0], "corrupt_msg")
        self.assertIn("finite", event_log.events[-1][1]["error"])

    def test_inbound_update_rejects_wrong_decoded_dtype(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            cfg = dataclasses.replace(
                _make_config(pathlib.Path(d)),
                payload_dtype="float16",
            )
            comm = LearnerComm(
                cfg=cfg,
                pg=None,
                learner_id=0,
                syncer_rank=0,
                event_log=event_log,
            )
            comm._store_inbound_update(
                Header(
                    MsgType.FRAGMENT_BCAST,
                    learner_id=0,
                    fragment_id=0,
                    payload_numel=6,
                    payload_dtype_code=dtype_code(torch.float32),
                ),
                torch.ones(6, dtype=torch.float32),
                MsgType.FRAGMENT_BCAST,
            )

        self.assertIsNone(comm.pop_inbound(0))
        self.assertEqual(event_log.events[-1][0], "corrupt_msg")
        self.assertIn("decoded payload dtype", event_log.events[-1][1]["error"])

    def test_inbound_update_drops_stale_pending_round(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            comm = LearnerComm(
                cfg=_make_config(pathlib.Path(d)),
                pg=None,
                learner_id=0,
                syncer_rank=0,
                event_log=event_log,
            )
            comm._store_inbound_update(
                Header(
                    MsgType.FRAGMENT_BCAST,
                    learner_id=0,
                    round=3,
                    fragment_id=0,
                    payload_numel=6,
                    payload_dtype_code=dtype_code(torch.float32),
                ),
                torch.full((6,), 3.0),
                MsgType.FRAGMENT_BCAST,
            )
            comm._store_inbound_update(
                Header(
                    MsgType.FRAGMENT_BCAST,
                    learner_id=0,
                    round=2,
                    fragment_id=0,
                    payload_numel=6,
                    payload_dtype_code=dtype_code(torch.float32),
                ),
                torch.full((6,), 2.0),
                MsgType.FRAGMENT_BCAST,
            )

        inbound = comm.pop_inbound(0)
        self.assertIsNotNone(inbound)
        assert inbound is not None
        self.assertEqual(inbound[0], 3)
        self.assertEqual(inbound[1].tolist(), [3.0] * 6)
        self.assertIn(
            (
                "stale_fragment_inbound",
                {
                    "fragment_id": 0,
                    "round_id": 2,
                    "current_round_id": 3,
                    "adopted_round_id": 3,
                    "current_adopted_round_id": 4,
                    "msg_type": "FRAGMENT_BCAST",
                },
            ),
            event_log.events,
        )

    def test_inbound_staleness_uses_adopted_round(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            comm = LearnerComm(
                cfg=_make_config(pathlib.Path(d)),
                pg=None,
                learner_id=0,
                syncer_rank=0,
                event_log=event_log,
            )
            comm._store_inbound_update(
                Header(
                    MsgType.FRAGMENT_BCAST,
                    learner_id=0,
                    round=3,
                    fragment_id=0,
                    payload_numel=6,
                    payload_dtype_code=dtype_code(torch.float32),
                ),
                torch.full((6,), 3.0),
                MsgType.FRAGMENT_BCAST,
            )
            comm._store_inbound_update(
                Header(
                    MsgType.RESYNC,
                    learner_id=0,
                    round=3,
                    fragment_id=0,
                    payload_numel=6,
                    payload_dtype_code=dtype_code(torch.float32),
                ),
                torch.full((6,), 4.0),
                MsgType.RESYNC,
            )

        inbound = comm.pop_inbound(0)
        self.assertIsNotNone(inbound)
        assert inbound is not None
        self.assertEqual(inbound[0], 3)
        self.assertEqual(inbound[2], MsgType.FRAGMENT_BCAST)
        self.assertEqual(inbound[1].tolist(), [3.0] * 6)
        self.assertIn(
            (
                "stale_fragment_inbound",
                {
                    "fragment_id": 0,
                    "round_id": 3,
                    "current_round_id": 3,
                    "adopted_round_id": 3,
                    "current_adopted_round_id": 4,
                    "msg_type": "RESYNC",
                },
            ),
            event_log.events,
        )

    def test_inbound_resync_wins_over_equal_adopted_bcast(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            comm = LearnerComm(
                cfg=_make_config(pathlib.Path(d)),
                pg=None,
                learner_id=0,
                syncer_rank=0,
                event_log=event_log,
            )
            comm._store_inbound_update(
                Header(
                    MsgType.RESYNC,
                    learner_id=0,
                    round=3,
                    fragment_id=0,
                    payload_numel=6,
                    payload_dtype_code=dtype_code(torch.float32),
                ),
                torch.full((6,), 4.0),
                MsgType.RESYNC,
            )
            comm._store_inbound_update(
                Header(
                    MsgType.FRAGMENT_BCAST,
                    learner_id=0,
                    round=2,
                    fragment_id=0,
                    payload_numel=6,
                    payload_dtype_code=dtype_code(torch.float32),
                ),
                torch.full((6,), 2.0),
                MsgType.FRAGMENT_BCAST,
            )

        inbound = comm.pop_inbound(0)
        self.assertIsNotNone(inbound)
        assert inbound is not None
        self.assertEqual(inbound[0], 3)
        self.assertEqual(inbound[2], MsgType.RESYNC)
        self.assertEqual(inbound[1].tolist(), [4.0] * 6)
        self.assertIn(
            (
                "stale_fragment_inbound",
                {
                    "fragment_id": 0,
                    "round_id": 2,
                    "current_round_id": 3,
                    "adopted_round_id": 3,
                    "current_adopted_round_id": 3,
                    "msg_type": "FRAGMENT_BCAST",
                },
            ),
            event_log.events,
        )

    def test_duplicate_inbound_bcast_for_adopted_round_is_dropped(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            comm = LearnerComm(
                cfg=_make_config(pathlib.Path(d)),
                pg=None,
                learner_id=0,
                syncer_rank=0,
                event_log=event_log,
            )
            comm._store_inbound_update(
                Header(
                    MsgType.FRAGMENT_BCAST,
                    learner_id=0,
                    round=3,
                    fragment_id=0,
                    payload_numel=6,
                    payload_dtype_code=dtype_code(torch.float32),
                ),
                torch.full((6,), 3.0),
                MsgType.FRAGMENT_BCAST,
            )
            comm._store_inbound_update(
                Header(
                    MsgType.FRAGMENT_BCAST,
                    learner_id=0,
                    round=3,
                    fragment_id=0,
                    payload_numel=6,
                    payload_dtype_code=dtype_code(torch.float32),
                ),
                torch.full((6,), 9.0),
                MsgType.FRAGMENT_BCAST,
            )

        inbound = comm.pop_inbound(0)
        self.assertIsNotNone(inbound)
        assert inbound is not None
        self.assertEqual(inbound[0], 3)
        self.assertEqual(inbound[2], MsgType.FRAGMENT_BCAST)
        self.assertEqual(inbound[1].tolist(), [3.0] * 6)
        self.assertIn(
            (
                "stale_fragment_inbound",
                {
                    "fragment_id": 0,
                    "round_id": 3,
                    "current_round_id": 3,
                    "adopted_round_id": 4,
                    "current_adopted_round_id": 4,
                    "msg_type": "FRAGMENT_BCAST",
                },
            ),
            event_log.events,
        )

    def test_equal_adopted_resync_replaces_bcast(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            comm = LearnerComm(
                cfg=_make_config(pathlib.Path(d)),
                pg=None,
                learner_id=0,
                syncer_rank=0,
                event_log=event_log,
            )
            comm._store_inbound_update(
                Header(
                    MsgType.FRAGMENT_BCAST,
                    learner_id=0,
                    round=2,
                    fragment_id=0,
                    payload_numel=6,
                    payload_dtype_code=dtype_code(torch.float32),
                ),
                torch.full((6,), 2.0),
                MsgType.FRAGMENT_BCAST,
            )
            comm._store_inbound_update(
                Header(
                    MsgType.RESYNC,
                    learner_id=0,
                    round=3,
                    fragment_id=0,
                    payload_numel=6,
                    payload_dtype_code=dtype_code(torch.float32),
                ),
                torch.full((6,), 3.0),
                MsgType.RESYNC,
            )

        inbound = comm.pop_inbound(0)
        self.assertIsNotNone(inbound)
        assert inbound is not None
        self.assertEqual(inbound[0], 3)
        self.assertEqual(inbound[2], MsgType.RESYNC)
        self.assertEqual(inbound[1].tolist(), [3.0] * 6)
        self.assertNotIn(
            "stale_fragment_inbound",
            [event for event, _fields in event_log.events],
        )


if __name__ == "__main__":
    run_tests()
