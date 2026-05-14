"""Tests for syncer checkpoint state."""

from __future__ import annotations

import dataclasses
import os
import pathlib
import tempfile
from concurrent.futures import TimeoutError as FuturesTimeoutError
from unittest import mock

import torch

from torch.distributed._composable.experimental.decoupled_diloco import (
    checkpoint as checkpoint_mod,
)
from torch.distributed._composable.experimental.decoupled_diloco.comm import (
    CorruptMessageError,
    Header,
    LearnerCommTimeout,
    MsgType,
    dtype_code,
)
from torch.distributed._composable.experimental.decoupled_diloco.config import (
    DilocoConfig,
    FragmentConfig,
)
from torch.distributed._composable.experimental.decoupled_diloco import (
    syncer as syncer_mod,
)
from torch.distributed._composable.experimental.decoupled_diloco.faults import (
    LearnerState,
)
from torch.distributed._composable.experimental.decoupled_diloco.syncer import (
    FragmentAggregator,
    FragmentSpec,
    Syncer,
)
from torch.testing._internal.common_utils import TestCase, run_tests


class _FakeEventLog:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, object]]] = []
        self.closed = False

    def log(self, event: str, **kwargs: object) -> None:
        self.events.append((event, kwargs))

    def close(self) -> None:
        self.closed = True


class _FailingEventLog:
    def log(self, event: str, **kwargs: object) -> None:
        raise OSError("event log unavailable")


class _HalvingCodec:
    def encode_delta(self, delta: torch.Tensor) -> torch.Tensor:
        return delta * 2

    def decode_delta(self, encoded: torch.Tensor) -> torch.Tensor:
        return encoded / 2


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


def _make_config(tmpdir: pathlib.Path) -> DilocoConfig:
    return DilocoConfig(
        num_learners_M=1,
        quorum_K=1,
        max_grace_window_s=0.0,
        outer_lr=0.5,
        outer_momentum=0.9,
        use_rda=False,
        use_nesterov=True,
        heartbeat_interval_s=1.0,
        learner_timeout_s=10.0,
        fragments=(
            FragmentConfig(
                fragment_id=0,
                sync_period_H=4,
                stagger_offset_t=0,
                overlap_tau=1,
                param_names=("p",),
            ),
        ),
        syncer_host="127.0.0.1",
        syncer_port=29400,
        checkpoint_dir=tmpdir,
        event_log_dir=tmpdir,
    )


class TestSyncerCheckpoint(TestCase):
    def test_syncer_constructor_validates_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            base_kwargs = {
                "config": cfg,
                "learner_sync_pg": None,
                "syncer_rank": 0,
                "learner_ranks": {0: 1},
                "fragment_specs": {0: FragmentSpec(0, 1, torch.float32, 1)},
                "initial_global_theta": {0: torch.zeros(1)},
            }

            for field_name, kwargs in (
                ("config", {"config": object()}),
                ("fragment_specs", {"fragment_specs": []}),
                ("initial_global_theta", {"initial_global_theta": []}),
                ("event_log", {"event_log": object()}),
                ("codec", {"codec": _BadCodec()}),
                (
                    "fragment_id",
                    {"fragment_specs": {True: base_kwargs["fragment_specs"][0]}},
                ),
                ("fragment_specs", {"fragment_specs": {0: object()}}),
                ("fragment_id", {"initial_global_theta": {True: torch.zeros(1)}}),
                ("initial_global_theta", {"initial_global_theta": {0: object()}}),
            ):
                with self.assertRaisesRegex(TypeError, field_name):
                    Syncer(**{**base_kwargs, **kwargs})

            with self.assertRaisesRegex(ValueError, "does not match"):
                Syncer(
                    **{
                        **base_kwargs,
                        "fragment_specs": {0: FragmentSpec(1, 1, torch.float32, 1)},
                    }
                )

    def test_fragment_spec_validates_dtype(self) -> None:
        with self.assertRaisesRegex(TypeError, "torch.dtype"):
            FragmentSpec(0, 1, "float32", 1)
        with self.assertRaisesRegex(ValueError, "floating point"):
            FragmentSpec(0, 1, torch.int64, 1)

    def test_fragment_aggregator_constructor_validates_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            spec = FragmentSpec(0, 1, torch.float32, 1)
            base_kwargs = {
                "spec": spec,
                "global_theta": torch.zeros(1),
                "config": cfg,
                "device": torch.device("cpu"),
            }

            for field_name, kwargs in (
                ("spec", {"spec": object()}),
                ("global_theta", {"global_theta": [0.0]}),
                ("config", {"config": object()}),
                ("device", {"device": "cpu"}),
                ("event_log", {"event_log": object()}),
            ):
                with self.assertRaisesRegex(TypeError, field_name):
                    FragmentAggregator(**{**base_kwargs, **kwargs})

            with self.assertRaisesRegex(ValueError, "floating point"):
                FragmentAggregator(
                    spec,
                    torch.ones(1, dtype=torch.int64),
                    cfg,
                    torch.device("cpu"),
                )

    def test_fragment_aggregator_rejects_invalid_grace_deadline(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            spec = FragmentSpec(0, 1, torch.float32, 1)
            agg = FragmentAggregator(spec, torch.zeros(1), cfg, torch.device("cpu"))

            for deadline_monotonic in (-1.0, float("inf")):
                with self.assertRaisesRegex(ValueError, "deadline_monotonic"):
                    agg.set_grace_deadline(deadline_monotonic, grace_s=0.0)

    def test_syncer_rejects_invalid_learner_rank_map(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            spec = FragmentSpec(0, 1, torch.float32, 1)
            base_kwargs = {
                "config": cfg,
                "learner_sync_pg": None,
                "syncer_rank": 0,
                "fragment_specs": {0: spec},
                "initial_global_theta": {0: torch.zeros(1)},
            }

            for ranks in ({}, {0: -1}):
                with self.assertRaisesRegex(ValueError, "learner"):
                    Syncer(learner_ranks=ranks, **base_kwargs)

            with self.assertRaisesRegex(ValueError, "syncer_rank"):
                Syncer(learner_ranks={0: 0}, **base_kwargs)
            with self.assertRaisesRegex(ValueError, "syncer_rank"):
                Syncer(learner_ranks={0: 1}, **{**base_kwargs, "syncer_rank": -1})
            with self.assertRaisesRegex(ValueError, "unique"):
                Syncer(
                    learner_ranks={0: 1, 1: 1},
                    **{
                        **base_kwargs,
                        "config": dataclasses.replace(cfg, num_learners_M=2),
                    },
                )
            with self.assertRaisesRegex(ValueError, "ProcessRegistry"):
                Syncer(
                    learner_ranks={0: 2, 1: 1},
                    **{
                        **base_kwargs,
                        "config": dataclasses.replace(cfg, num_learners_M=2),
                    },
                )
            with self.assertRaisesRegex(ValueError, "syncer_rank"):
                Syncer(
                    learner_ranks={0: 1},
                    **{**base_kwargs, "syncer_rank": 2},
                )

            with self.assertRaisesRegex(TypeError, "learner_ranks"):
                Syncer(learner_ranks=[(0, 1)], **base_kwargs)
            for field_name, kwargs in (
                ("syncer_rank", {"syncer_rank": True, "learner_ranks": {0: 1}}),
                ("syncer_rank", {"syncer_rank": "0", "learner_ranks": {0: 1}}),
                ("learner_id", {"learner_ranks": {True: 1}}),
                ("learner_id", {"learner_ranks": {"0": 1}}),
                ("learner rank", {"learner_ranks": {0: True}}),
                ("learner rank", {"learner_ranks": {0: "1"}}),
            ):
                with self.assertRaisesRegex(TypeError, field_name):
                    Syncer(**{**base_kwargs, **kwargs})

    def test_fragment_state_restores_momentum_and_round(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            spec = FragmentSpec(0, 1, torch.float32, 1)
            agg = FragmentAggregator(spec, torch.zeros(1), cfg, torch.device("cpu"))
            agg.on_delta(0, 0, 100, 10, torch.ones(1))
            agg.commit_and_advance()

            restored = FragmentAggregator(
                spec, torch.zeros(1), cfg, torch.device("cpu")
            )
            restored.load_state_dict(agg.state_dict())

            self.assertEqual(restored.round_id, 1)
            self.assertEqual(restored.snapshot_global().item(), -0.95)
            restored.on_delta(0, 1, 100, 10, torch.ones(1))
            new_theta, _, _, _ = restored.commit_and_advance()
            self.assertAlmostEqual(new_theta.item(), -2.305)

    def test_fragment_state_rejects_negative_round(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            spec = FragmentSpec(0, 1, torch.float32, 1)
            agg = FragmentAggregator(spec, torch.zeros(1), cfg, torch.device("cpu"))
            state = agg.state_dict()
            state["round_id"] = -1

            with self.assertRaisesRegex(ValueError, "round_id"):
                agg.load_state_dict(state)

    def test_fragment_state_rejects_missing_fields(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            spec = FragmentSpec(0, 1, torch.float32, 1)
            agg = FragmentAggregator(spec, torch.zeros(1), cfg, torch.device("cpu"))
            state = agg.state_dict()
            del state["momentum"]

            with self.assertRaisesRegex(ValueError, "missing fields"):
                agg.load_state_dict(state)

    def test_fragment_state_rejects_nonfinite_tensors(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            spec = FragmentSpec(0, 1, torch.float32, 1)
            agg = FragmentAggregator(spec, torch.zeros(1), cfg, torch.device("cpu"))
            state = agg.state_dict()
            state["momentum"] = torch.tensor([float("inf")])

            with self.assertRaisesRegex(ValueError, "momentum"):
                agg.load_state_dict(state)

    def test_fragment_delta_rejects_dtype_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            spec = FragmentSpec(0, 1, torch.float32, 1)
            agg = FragmentAggregator(spec, torch.zeros(1), cfg, torch.device("cpu"))

            with self.assertRaisesRegex(ValueError, "floating point"):
                agg.on_delta(0, 0, 100, 10, torch.ones(1, dtype=torch.int64))
            with self.assertRaisesRegex(ValueError, "payload dtype"):
                agg.on_delta(0, 0, 100, 10, torch.ones(1, dtype=torch.float64))

    def test_fragment_state_rejects_integer_tensors(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            spec = FragmentSpec(0, 1, torch.float32, 1)
            agg = FragmentAggregator(spec, torch.zeros(1), cfg, torch.device("cpu"))
            state = agg.state_dict()
            state["global_theta"] = torch.ones(1, dtype=torch.int64)

            with self.assertRaisesRegex(ValueError, "global_theta.*floating point"):
                agg.load_state_dict(state)

            state = agg.state_dict()
            state["momentum"] = torch.ones(1, dtype=torch.int64)

            with self.assertRaisesRegex(ValueError, "momentum.*floating point"):
                agg.load_state_dict(state)

    def test_fragment_state_rejects_dtype_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            spec = FragmentSpec(0, 1, torch.float32, 1)
            agg = FragmentAggregator(spec, torch.zeros(1), cfg, torch.device("cpu"))
            state = agg.state_dict()
            state["global_theta"] = torch.ones(1, dtype=torch.float64)

            with self.assertRaisesRegex(ValueError, "global_theta dtype"):
                agg.load_state_dict(state)

            state = agg.state_dict()
            state["momentum"] = torch.ones(1, dtype=torch.float64)

            with self.assertRaisesRegex(ValueError, "momentum dtype"):
                agg.load_state_dict(state)

    def test_fragment_state_rejects_non_1d_tensors(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            spec = FragmentSpec(0, 4, torch.float32, 1)
            agg = FragmentAggregator(spec, torch.zeros(4), cfg, torch.device("cpu"))
            state = agg.state_dict()
            state["global_theta"] = torch.zeros(2, 2)

            with self.assertRaisesRegex(ValueError, "global_theta.*1D"):
                agg.load_state_dict(state)

            state = agg.state_dict()
            state["momentum"] = torch.zeros(2, 2)

            with self.assertRaisesRegex(ValueError, "momentum.*1D"):
                agg.load_state_dict(state)

    def test_fragment_round_log_fields_are_validated(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            cfg = _make_config(pathlib.Path(d))
            spec = FragmentSpec(0, 1, torch.float32, 1)
            agg = FragmentAggregator(
                spec,
                torch.zeros(1),
                cfg,
                torch.device("cpu"),
                event_log=event_log,
            )

            for field_name, kwargs in (
                (
                    "outcome",
                    {"outcome": 1, "committed_ids": [], "sync_time_s": 0.0},
                ),
                (
                    "committed_ids",
                    {"outcome": "skipped", "committed_ids": (0,), "sync_time_s": 0.0},
                ),
                (
                    "committed learner_id",
                    {
                        "outcome": "skipped",
                        "committed_ids": [True],
                        "sync_time_s": 0.0,
                    },
                ),
                (
                    "sync_time_s",
                    {"outcome": "skipped", "committed_ids": [], "sync_time_s": True},
                ),
            ):
                with self.assertRaisesRegex(TypeError, field_name):
                    agg._log_round(**kwargs)
            for field_name, kwargs in (
                (
                    "outcome",
                    {
                        "outcome": "unknown",
                        "committed_ids": [],
                        "sync_time_s": 0.0,
                    },
                ),
                (
                    "outcome",
                    {
                        "outcome": " skipped",
                        "committed_ids": [],
                        "sync_time_s": 0.0,
                    },
                ),
                (
                    "committed learner_id",
                    {"outcome": "skipped", "committed_ids": [-1], "sync_time_s": 0.0},
                ),
                (
                    "duplicate learner_id",
                    {
                        "outcome": "skipped",
                        "committed_ids": [0, 0],
                        "sync_time_s": 0.0,
                    },
                ),
                (
                    "sync_time_s",
                    {"outcome": "skipped", "committed_ids": [], "sync_time_s": -1.0},
                ),
                (
                    "sync_time_s",
                    {
                        "outcome": "skipped",
                        "committed_ids": [],
                        "sync_time_s": float("inf"),
                    },
                ),
                (
                    "weights",
                    {"outcome": "skipped", "committed_ids": [0], "sync_time_s": 0.0},
                ),
            ):
                with self.assertRaisesRegex(ValueError, field_name):
                    agg._log_round(**kwargs)

        self.assertEqual(event_log.events, [])

    def test_syncer_rejects_negative_periodic_resync_round(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            syncer = Syncer(
                config=cfg,
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
            )
            state = syncer.state_dict()
            state["last_periodic_resync_round"] = -1

            with self.assertRaisesRegex(ValueError, "last_periodic_resync_round"):
                syncer.load_state_dict(state)

    def test_syncer_rejects_duplicate_seen_learners(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            syncer = Syncer(
                config=cfg,
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
            )
            state = syncer.state_dict()
            state["seen_learners"] = [0, 0]

            with self.assertRaisesRegex(ValueError, "duplicate learner_id"):
                syncer.load_state_dict(state)

    def test_syncer_rejects_invalid_checkpoint_without_partial_restore(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            spec = FragmentSpec(0, 1, torch.float32, 1)
            source = Syncer(
                config=cfg,
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: spec},
                initial_global_theta={0: torch.zeros(1)},
            )
            source._aggregators[0].on_delta(0, 0, 100, 10, torch.ones(1))
            source._aggregators[0].commit_and_advance()
            state = source.state_dict()
            state["seen_learners"] = ["0"]

            target = Syncer(
                config=cfg,
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: spec},
                initial_global_theta={0: torch.zeros(1)},
            )

            with self.assertRaisesRegex(TypeError, "seen learner_id"):
                target.load_state_dict(state)

            self.assertEqual(target._aggregators[0].round_id, 0)
            self.assertEqual(target._aggregators[0].snapshot_global().tolist(), [0.0])
            self.assertEqual(target._seen_learners, set())

    def test_syncer_state_rejects_missing_fragments(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            syncer = Syncer(
                config=cfg,
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
            )

            with self.assertRaisesRegex(ValueError, "fragments"):
                syncer.load_state_dict({})

    def test_syncer_state_rejects_non_dict_state(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            syncer = Syncer(
                config=cfg,
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
            )

            with self.assertRaisesRegex(TypeError, "checkpoint syncer state"):
                syncer.load_state_dict(["not", "a", "dict"])

    def test_syncer_save_and_load_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            tmpdir = pathlib.Path(d)
            cfg = _make_config(tmpdir)
            spec = FragmentSpec(0, 1, torch.float32, 1)
            syncer = Syncer(
                config=cfg,
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: spec},
                initial_global_theta={0: torch.zeros(1)},
            )
            syncer._lifecycle.on_hello(0)
            syncer._lifecycle.on_heartbeat(0, 0, 100, 10)
            syncer._aggregators[0].on_delta(0, 0, 100, 10, torch.ones(1))
            syncer._aggregators[0].commit_and_advance()
            syncer.save_checkpoint()

            restored = Syncer(
                config=cfg,
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: spec},
                initial_global_theta={0: torch.zeros(1)},
            )
            self.assertTrue(restored.load_checkpoint())
            self.assertEqual(restored._aggregators[0].round_id, 1)
            self.assertEqual(
                restored._aggregators[0].snapshot_global().tolist(), [-0.95]
            )
            self.assertEqual(restored._lifecycle.state(0), LearnerState.ALIVE)

    def test_syncer_restore_derives_seen_learners_from_live_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            source = Syncer(
                config=cfg,
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1, 1: 2},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
            )
            source._lifecycle.on_hello(0)
            source._lifecycle.on_hello(1)
            source._lifecycle.force_suspect(1)
            state = source.state_dict()
            state.pop("seen_learners")

            restored = Syncer(
                config=cfg,
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1, 1: 2},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
            )

            restored.load_state_dict(state)

            self.assertEqual(restored._seen_learners, {0, 1})

    def test_syncer_checkpoint_rebases_lifecycle_heartbeat_times(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            source = Syncer(
                config=cfg,
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
            )
            source._lifecycle.on_hello(0)
            state = source.state_dict()
            lifecycle = state["lifecycle"]
            lifecycle[0] = dataclasses.replace(lifecycle[0], last_heartbeat=1.0)
            restored = Syncer(
                config=cfg,
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
            )
            orig_monotonic_now = syncer_mod.monotonic_now
            syncer_mod.monotonic_now = lambda: 123.0
            try:
                restored.load_state_dict(state)
            finally:
                syncer_mod.monotonic_now = orig_monotonic_now

        restored_status = restored._lifecycle.snapshot()[0]
        self.assertEqual(restored_status.state, LearnerState.ALIVE)
        self.assertEqual(restored_status.last_heartbeat, 123.0)

    def test_syncer_restore_clears_transient_runtime_state(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            source = Syncer(
                config=cfg,
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
            )
            state = source.state_dict()
            restored = Syncer(
                config=cfg,
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
            )
            restored._resyncing_learners.add(0)
            restored._protocol_errors[0] = 2
            restored._step_ewma.observe(0, 0.0, 1)
            restored._step_ewma.observe(0, 1.0, 2)

            restored.load_state_dict(state)

        self.assertEqual(restored._resyncing_learners, set())
        self.assertEqual(restored._protocol_errors, {})
        self.assertIsNone(restored._step_ewma.median({0}))

    def test_checkpoint_failure_is_logged(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )

            def _raise() -> None:
                raise OSError("disk full")

            syncer.save_checkpoint = _raise
            syncer._save_checkpoint_best_effort(
                fragment_id=0, round_id=7, reason="commit"
            )

        self.assertEqual(event_log.events[-1][0], "syncer_checkpoint_failed")
        self.assertEqual(event_log.events[-1][1]["fragment_id"], 0)
        self.assertEqual(event_log.events[-1][1]["round_id"], 7)

    def test_checkpoint_failure_log_fields_are_validated(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=_FakeEventLog(),
            )

            for field_name, kwargs in (
                ("fragment_id", {"fragment_id": True, "round_id": 0, "reason": "x"}),
                ("round_id", {"fragment_id": 0, "round_id": True, "reason": "x"}),
                ("reason", {"fragment_id": 0, "round_id": 0, "reason": 1}),
            ):
                with self.assertRaisesRegex(TypeError, field_name):
                    syncer._save_checkpoint_best_effort(**kwargs)
            for field_name, kwargs in (
                ("fragment_id", {"fragment_id": 1, "round_id": 0, "reason": "x"}),
                ("round_id", {"fragment_id": 0, "round_id": -1, "reason": "x"}),
                ("reason", {"fragment_id": 0, "round_id": 0, "reason": " "}),
                ("reason", {"fragment_id": 0, "round_id": 0, "reason": " x"}),
            ):
                with self.assertRaisesRegex(ValueError, field_name):
                    syncer._save_checkpoint_best_effort(**kwargs)

    def test_checkpoint_failure_tolerates_event_log_failure(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=_FailingEventLog(),
            )

            def _raise() -> None:
                raise OSError("disk full")

            syncer.save_checkpoint = _raise
            syncer._save_checkpoint_best_effort(
                fragment_id=0, round_id=7, reason="commit"
            )

    def test_learner_checkpoint_load_failure_is_logged(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            tmpdir = pathlib.Path(d)
            event_log = _FakeEventLog()
            ckpt_dir = checkpoint_mod.learner_checkpoint_dir(tmpdir, 0)
            ckpt_dir.mkdir(parents=True)
            (ckpt_dir / "state.pt").write_bytes(b"not a checkpoint")

            state = checkpoint_mod.load_learner(tmpdir, 0, event_log=event_log)

        self.assertIsNone(state)
        self.assertEqual(event_log.events[-1][0], "learner_checkpoint_load_failed")
        self.assertEqual(event_log.events[-1][1]["learner_id"], 0)

    def test_negative_learner_checkpoint_id_raises(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            tmpdir = pathlib.Path(d)

            with self.assertRaisesRegex(ValueError, "learner_id"):
                checkpoint_mod.learner_checkpoint_dir(tmpdir, -1)
            with self.assertRaisesRegex(ValueError, "learner_id"):
                checkpoint_mod.save_learner(tmpdir, -1, {"step": 1})
            with self.assertRaisesRegex(ValueError, "learner_id"):
                checkpoint_mod.load_learner(tmpdir, -1)

    def test_checkpoint_state_must_be_dict(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            tmpdir = pathlib.Path(d)

            with self.assertRaisesRegex(TypeError, "checkpoint state"):
                checkpoint_mod.save_syncer(tmpdir, ["not", "a", "dict"])
            with self.assertRaisesRegex(TypeError, "checkpoint state"):
                checkpoint_mod.save_learner(tmpdir, 0, ["not", "a", "dict"])

    def test_checkpoint_dir_is_validated(self) -> None:
        for checkpoint_dir in (object(), 1):
            with self.assertRaisesRegex(TypeError, "checkpoint_dir"):
                checkpoint_mod.learner_checkpoint_dir(checkpoint_dir, 0)
            with self.assertRaisesRegex(TypeError, "checkpoint_dir"):
                checkpoint_mod.syncer_checkpoint_path(checkpoint_dir)
        for checkpoint_dir in (
            "",
            pathlib.Path(" "),
            " ckpt",
            pathlib.Path(" ckpt"),
        ):
            with self.assertRaisesRegex(ValueError, "checkpoint_dir"):
                checkpoint_mod.learner_checkpoint_dir(checkpoint_dir, 0)
            with self.assertRaisesRegex(ValueError, "checkpoint_dir"):
                checkpoint_mod.syncer_checkpoint_path(checkpoint_dir)

        class BytesPath:
            def __fspath__(self) -> bytes:
                return b"ckpt"

        with self.assertRaisesRegex(TypeError, "checkpoint_dir"):
            checkpoint_mod.learner_checkpoint_dir(BytesPath(), 0)
        with self.assertRaisesRegex(TypeError, "checkpoint_dir"):
            checkpoint_mod.syncer_checkpoint_path(BytesPath())

    def test_syncer_checkpoint_load_state_must_be_dict(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            tmpdir = pathlib.Path(d)
            checkpoint_mod.torch.save(
                ["not", "a", "dict"],
                checkpoint_mod.syncer_checkpoint_path(tmpdir),
            )

            with self.assertRaisesRegex(TypeError, "checkpoint state"):
                checkpoint_mod.load_syncer(tmpdir)

    def test_syncer_checkpoint_load_failure_is_logged(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            tmpdir = pathlib.Path(d)
            event_log = _FakeEventLog()
            checkpoint_mod.torch.save(
                ["not", "a", "dict"],
                checkpoint_mod.syncer_checkpoint_path(tmpdir),
            )

            with self.assertRaisesRegex(TypeError, "checkpoint state"):
                checkpoint_mod.load_syncer(tmpdir, event_log=event_log)

        self.assertEqual(event_log.events[-1][0], "syncer_checkpoint_load_failed")
        self.assertIn("syncer.pt", event_log.events[-1][1]["path"])

    def test_syncer_checkpoint_restore_failure_is_logged(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            tmpdir = pathlib.Path(d)
            event_log = _FakeEventLog()
            cfg = _make_config(tmpdir)
            syncer = Syncer(
                config=cfg,
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            checkpoint_mod.save_syncer(tmpdir, {"fragments": {}})

            with self.assertRaisesRegex(ValueError, "fragments"):
                syncer.load_checkpoint()

        self.assertEqual(event_log.events[-1][0], "syncer_checkpoint_restore_failed")

    def test_learner_checkpoint_load_state_must_be_dict(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            tmpdir = pathlib.Path(d)
            event_log = _FakeEventLog()
            ckpt_dir = checkpoint_mod.learner_checkpoint_dir(tmpdir, 0)
            ckpt_dir.mkdir(parents=True)
            checkpoint_mod.torch.save(["not", "a", "dict"], ckpt_dir / "state.pt")

            state = checkpoint_mod.load_learner(tmpdir, 0, event_log=event_log)

        self.assertIsNone(state)
        self.assertEqual(event_log.events[-1][0], "learner_checkpoint_load_failed")

    def test_learner_checkpoint_id_rejects_bool_and_non_int(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            tmpdir = pathlib.Path(d)

            for learner_id in (True, "0"):
                with self.assertRaisesRegex(TypeError, "learner_id"):
                    checkpoint_mod.learner_checkpoint_dir(tmpdir, learner_id)
                with self.assertRaisesRegex(TypeError, "learner_id"):
                    checkpoint_mod.save_learner(tmpdir, learner_id, {"step": 1})
                with self.assertRaisesRegex(TypeError, "learner_id"):
                    checkpoint_mod.load_learner(tmpdir, learner_id)

    def test_learner_dcp_checkpoint_load_rejects_empty_state(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            tmpdir = pathlib.Path(d)
            event_log = _FakeEventLog()
            ckpt_dir = checkpoint_mod.learner_checkpoint_dir(tmpdir, 0)
            ckpt_dir.mkdir(parents=True)
            (ckpt_dir / ".metadata").write_text("{}", encoding="utf-8")

            with mock.patch("torch.distributed.checkpoint.load") as dcp_load:
                state = checkpoint_mod.load_learner(
                    tmpdir,
                    0,
                    event_log=event_log,
                )

        self.assertIsNone(state)
        dcp_load.assert_called_once()
        self.assertEqual(
            event_log.events[-1][0],
            "learner_checkpoint_dcp_load_empty",
        )
        self.assertEqual(event_log.events[-1][1]["learner_id"], 0)

    def test_learner_dcp_checkpoint_load_preferred_over_fallback_file(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            tmpdir = pathlib.Path(d)
            ckpt_dir = checkpoint_mod.learner_checkpoint_dir(tmpdir, 0)
            ckpt_dir.mkdir(parents=True)
            (ckpt_dir / ".metadata").write_text("{}", encoding="utf-8")
            checkpoint_mod.torch.save({"step": 1}, ckpt_dir / "state.pt")

            def load_dcp_state(state: dict[str, object], checkpoint_id: str) -> None:
                state["step"] = 2

            with mock.patch(
                "torch.distributed.checkpoint.load",
                side_effect=load_dcp_state,
            ) as dcp_load:
                state = checkpoint_mod.load_learner(tmpdir, 0)

        dcp_load.assert_called_once()
        self.assertEqual(state, {"step": 2})

    def test_learner_checkpoint_save_writes_fallback_after_dcp(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            tmpdir = pathlib.Path(d)

            def save_dcp_state(state: dict[str, object], checkpoint_id: str) -> None:
                pathlib.Path(checkpoint_id, ".metadata").write_text(
                    "{}",
                    encoding="utf-8",
                )

            with mock.patch(
                "torch.distributed.checkpoint.save",
                side_effect=save_dcp_state,
            ) as dcp_save:
                checkpoint_mod.save_learner(tmpdir, 0, {"step": 1})

            with mock.patch("torch.distributed.checkpoint.load") as dcp_load:
                state = checkpoint_mod.load_learner(tmpdir, 0)

        dcp_save.assert_called_once()
        dcp_load.assert_called_once()
        self.assertEqual(state, {"step": 1})

    def test_learner_checkpoint_load_falls_back_when_dcp_is_empty(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            tmpdir = pathlib.Path(d)
            event_log = _FakeEventLog()
            ckpt_dir = checkpoint_mod.learner_checkpoint_dir(tmpdir, 0)
            ckpt_dir.mkdir(parents=True)
            (ckpt_dir / ".metadata").write_text("{}", encoding="utf-8")
            checkpoint_mod.torch.save({"step": 1}, ckpt_dir / "state.pt")

            with mock.patch("torch.distributed.checkpoint.load") as dcp_load:
                state = checkpoint_mod.load_learner(
                    tmpdir,
                    0,
                    event_log=event_log,
                )

        dcp_load.assert_called_once()
        self.assertEqual(state, {"step": 1})
        self.assertEqual(
            event_log.events[-1][0],
            "learner_checkpoint_dcp_load_empty",
        )

    def test_learner_checkpoint_load_rejects_stale_fallback_file(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            tmpdir = pathlib.Path(d)
            event_log = _FakeEventLog()
            ckpt_dir = checkpoint_mod.learner_checkpoint_dir(tmpdir, 0)
            ckpt_dir.mkdir(parents=True)
            checkpoint_mod.torch.save({"step": 1}, ckpt_dir / "state.pt")
            (ckpt_dir / ".metadata").write_text("{}", encoding="utf-8")
            os.utime(ckpt_dir / "state.pt", (1.0, 1.0))
            os.utime(ckpt_dir / ".metadata", (2.0, 2.0))

            with mock.patch(
                "torch.distributed.checkpoint.load",
                side_effect=OSError("dcp unavailable"),
            ) as dcp_load:
                state = checkpoint_mod.load_learner(
                    tmpdir,
                    0,
                    event_log=event_log,
                )

        dcp_load.assert_called_once()
        self.assertIsNone(state)
        self.assertEqual(
            [event for event, _fields in event_log.events],
            [
                "learner_checkpoint_dcp_load_failed",
                "learner_checkpoint_fallback_stale",
            ],
        )

    def test_learner_checkpoint_load_tolerates_fallback_stat_failure(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            tmpdir = pathlib.Path(d)
            event_log = _FakeEventLog()
            ckpt_dir = checkpoint_mod.learner_checkpoint_dir(tmpdir, 0)
            ckpt_dir.mkdir(parents=True)
            checkpoint_mod.torch.save({"step": 1}, ckpt_dir / "state.pt")
            (ckpt_dir / ".metadata").write_text("{}", encoding="utf-8")
            original_stat = pathlib.Path.stat

            def stat_or_fail(
                path: pathlib.Path,
                *args: object,
                **kwargs: object,
            ) -> os.stat_result:
                if path == ckpt_dir / "state.pt":
                    raise OSError("stat failed")
                return original_stat(path, *args, **kwargs)

            with (
                mock.patch(
                    "torch.distributed.checkpoint.load",
                    side_effect=OSError("dcp unavailable"),
                ) as dcp_load,
                mock.patch.object(pathlib.Path, "stat", stat_or_fail),
            ):
                state = checkpoint_mod.load_learner(
                    tmpdir,
                    0,
                    event_log=event_log,
                )

        dcp_load.assert_called_once()
        self.assertIsNone(state)
        self.assertEqual(
            [event for event, _fields in event_log.events],
            [
                "learner_checkpoint_dcp_load_failed",
                "learner_checkpoint_fallback_stat_failed",
            ],
        )

    def test_learner_checkpoint_save_failure_is_best_effort(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()

            with (
                mock.patch(
                    "torch.distributed.checkpoint.save",
                    side_effect=OSError("dcp disk full"),
                ),
                mock.patch.object(
                    checkpoint_mod.torch,
                    "save",
                    side_effect=OSError("fallback disk full"),
                ),
            ):
                checkpoint_mod.save_learner(
                    pathlib.Path(d),
                    learner_id=0,
                    state={"step": 1},
                    event_log=event_log,
                )

        self.assertEqual(
            [event for event, _fields in event_log.events],
            [
                "learner_checkpoint_dcp_save_failed",
                "learner_checkpoint_save_failed",
            ],
        )
        self.assertEqual(event_log.events[-1][1]["learner_id"], 0)

    def test_learner_checkpoint_save_mkdir_failure_is_best_effort(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            with mock.patch.object(
                pathlib.Path,
                "mkdir",
                side_effect=OSError("mkdir disk full"),
            ):
                checkpoint_mod.save_learner(
                    pathlib.Path(d),
                    learner_id=0,
                    state={"step": 1},
                    event_log=event_log,
                )

        self.assertEqual(event_log.events[-1][0], "learner_checkpoint_save_failed")
        self.assertEqual(event_log.events[-1][1]["learner_id"], 0)
        self.assertIn("mkdir disk full", event_log.events[-1][1]["error"])

    def test_learner_checkpoint_logging_failure_still_falls_back(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            tmpdir = pathlib.Path(d)
            with mock.patch(
                "torch.distributed.checkpoint.save",
                side_effect=OSError("dcp disk full"),
            ):
                checkpoint_mod.save_learner(
                    tmpdir,
                    learner_id=0,
                    state={"step": 1},
                    event_log=_FailingEventLog(),
                )

            restored = checkpoint_mod.torch.load(
                checkpoint_mod.learner_checkpoint_dir(tmpdir, 0) / "state.pt",
                map_location="cpu",
                weights_only=False,
            )

        self.assertEqual(restored, {"step": 1})

    def test_learner_fallback_checkpoint_failure_preserves_previous_state(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            tmpdir = pathlib.Path(d)
            event_log = _FakeEventLog()
            ckpt_dir = checkpoint_mod.learner_checkpoint_dir(tmpdir, 0)
            ckpt_dir.mkdir(parents=True)
            checkpoint_mod.torch.save({"step": 1}, ckpt_dir / "state.pt")

            def _write_partial_then_raise(
                state: dict[str, object], path: str | pathlib.Path
            ) -> None:
                pathlib.Path(path).write_bytes(b"partial checkpoint")
                raise OSError("fallback disk full")

            with (
                mock.patch(
                    "torch.distributed.checkpoint.save",
                    side_effect=OSError("dcp disk full"),
                ),
                mock.patch.object(
                    checkpoint_mod.torch,
                    "save",
                    side_effect=_write_partial_then_raise,
                ),
            ):
                checkpoint_mod.save_learner(
                    tmpdir,
                    learner_id=0,
                    state={"step": 2},
                    event_log=event_log,
                )

            restored = checkpoint_mod.torch.load(
                ckpt_dir / "state.pt", map_location="cpu", weights_only=False
            )

        self.assertEqual(restored, {"step": 1})
        self.assertEqual(event_log.events[-1][0], "learner_checkpoint_save_failed")

    def test_dead_transition_sends_kill(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=cfg,
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            killed: list[tuple[int, str]] = []
            syncer._send_kill = lambda lid, reason: killed.append((lid, reason))

            syncer._handle_lifecycle_transitions([
                (0, LearnerState.SUSPECT, LearnerState.DEAD)
            ])

        self.assertEqual(killed, [(0, "heartbeat_timeout")])

    def test_dead_transition_sends_kill_after_commit_error(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=cfg,
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            killed: list[tuple[int, str]] = []
            syncer._maybe_commit = lambda fid: (_ for _ in ()).throw(
                RuntimeError("commit failed")
            )
            syncer._send_kill = lambda lid, reason: killed.append((lid, reason))

            syncer._handle_lifecycle_transitions([
                (0, LearnerState.SUSPECT, LearnerState.DEAD)
            ])

        self.assertEqual(killed, [(0, "heartbeat_timeout")])
        self.assertEqual(event_log.events[-1][0], "lifecycle_commit_error")
        self.assertEqual(event_log.events[-1][1]["fragment_id"], 0)

    def test_lifecycle_transition_fields_are_validated(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            base_transition = (0, LearnerState.ALIVE, LearnerState.SUSPECT)

            for field_name, transitions, kwargs in (
                ("transitions", (base_transition,), {}),
                ("transitions", [(0, LearnerState.ALIVE)], {}),
                ("learner_id", [(True, LearnerState.ALIVE, LearnerState.SUSPECT)], {}),
                ("old state", [(0, "ALIVE", LearnerState.SUSPECT)], {}),
                ("new state", [(0, LearnerState.ALIVE, "SUSPECT")], {}),
                ("dead_reason", [base_transition], {"dead_reason": 1}),
            ):
                with self.assertRaisesRegex(TypeError, field_name):
                    syncer._handle_lifecycle_transitions(transitions, **kwargs)
            for field_name, transitions, kwargs in (
                ("learner_id", [(-1, LearnerState.ALIVE, LearnerState.SUSPECT)], {}),
                ("learner_id", [(1, LearnerState.ALIVE, LearnerState.SUSPECT)], {}),
                ("dead_reason", [base_transition], {"dead_reason": ""}),
                ("dead_reason", [base_transition], {"dead_reason": " timeout"}),
            ):
                with self.assertRaisesRegex(ValueError, field_name):
                    syncer._handle_lifecycle_transitions(transitions, **kwargs)

        self.assertEqual(event_log.events, [])

    def test_broadcast_rejects_invalid_encoded_payload(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            for encoded in (
                "not a tensor",
                torch.ones(2, 3),
                torch.tensor([float("nan")]),
            ):
                event_log = _FakeEventLog()
                syncer = Syncer(
                    config=_make_config(pathlib.Path(d)),
                    learner_sync_pg=None,
                    syncer_rank=0,
                    learner_ranks={0: 1},
                    fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                    initial_global_theta={0: torch.zeros(1)},
                    event_log=event_log,
                    codec=_EncodeCodec(encoded),
                )

                with self.assertRaisesRegex((TypeError, ValueError), "encoded"):
                    syncer._send_broadcast(0, 0, 0, torch.ones(1))

                self.assertEqual(event_log.events[-1][0], "broadcast_send_failed")

    def test_broadcast_rejects_unknown_targets(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )

            with self.assertRaisesRegex(ValueError, "learner_id"):
                syncer._send_broadcast(1, 0, 0, torch.ones(1))
            with self.assertRaisesRegex(ValueError, "fragment_id"):
                syncer._send_broadcast(0, 1, 0, torch.ones(1))

        self.assertEqual(
            [event for event, _fields in event_log.events[-2:]],
            ["broadcast_send_failed", "broadcast_send_failed"],
        )

    def test_broadcast_rejects_invalid_payload(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 2, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(2)},
                event_log=event_log,
            )

            for regex, payload in (
                ("payload", [1.0, 1.0]),
                ("1D", torch.ones(1, 2)),
                ("payload numel", torch.ones(1)),
                ("floating point", torch.ones(2, dtype=torch.int64)),
                ("payload dtype", torch.ones(2, dtype=torch.float64)),
                ("finite", torch.tensor([1.0, float("nan")])),
            ):
                with self.assertRaisesRegex((TypeError, ValueError), regex):
                    syncer._send_broadcast(0, 0, 0, payload)

        self.assertEqual(
            [event for event, _fields in event_log.events],
            ["broadcast_send_failed"] * 6,
        )

    def test_broadcast_targets_are_deterministically_ordered(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = dataclasses.replace(
                _make_config(pathlib.Path(d)),
                num_learners_M=3,
            )
            syncer = Syncer(
                config=cfg,
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1, 1: 2, 2: 3},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=_FakeEventLog(),
            )
            for learner_id in (2, 0, 1):
                syncer._lifecycle.on_hello(learner_id)
            syncer._send_broadcast = lambda *args, **kwargs: None

            targets = syncer._broadcast_theta(0, 0, torch.ones(1))

        self.assertEqual(targets, [0, 1, 2])

    def test_broadcast_targets_include_only_successful_sends(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = dataclasses.replace(
                _make_config(pathlib.Path(d)),
                num_learners_M=3,
            )
            syncer = Syncer(
                config=cfg,
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1, 1: 2, 2: 3},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=_FakeEventLog(),
            )
            for learner_id in (0, 1, 2):
                syncer._lifecycle.on_hello(learner_id)

            def send_or_fail(learner_id: int, *args: object, **kwargs: object) -> None:
                if learner_id == 1:
                    raise RuntimeError("send failed")

            syncer._send_broadcast = send_or_fail  # type: ignore[method-assign]

            targets = syncer._broadcast_theta(0, 0, torch.ones(1))

        self.assertEqual(targets, [0, 2])

    def test_broadcast_targets_exclude_resyncing_learners(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = dataclasses.replace(
                _make_config(pathlib.Path(d)),
                num_learners_M=2,
            )
            syncer = Syncer(
                config=cfg,
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1, 1: 2},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=_FakeEventLog(),
            )
            syncer._lifecycle.on_hello(0)
            syncer._lifecycle.on_hello(1)
            syncer._resyncing_learners.add(1)
            syncer._send_broadcast = lambda *args, **kwargs: None

            targets = syncer._broadcast_theta(0, 0, torch.ones(1))

        self.assertEqual(targets, [0])

    def test_broadcast_targets_exclude_suspect_learners(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = dataclasses.replace(
                _make_config(pathlib.Path(d)),
                num_learners_M=2,
            )
            syncer = Syncer(
                config=cfg,
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1, 1: 2},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=_FakeEventLog(),
            )
            syncer._lifecycle.on_hello(0)
            syncer._lifecycle.on_hello(1)
            syncer._lifecycle.force_suspect(1)
            syncer._send_broadcast = lambda *args, **kwargs: None

            targets = syncer._broadcast_theta(0, 0, torch.ones(1))

        self.assertEqual(targets, [0])

    def test_broadcast_future_timeout_marks_learner_suspect(self) -> None:
        class TimeoutFuture:
            def result(self, timeout=None) -> None:
                raise FuturesTimeoutError("fanout timed out")

        class TimeoutPool:
            def submit(self, *args, **kwargs) -> TimeoutFuture:
                return TimeoutFuture()

        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            syncer._lifecycle.on_hello(0)
            syncer._broadcast_pool.shutdown(wait=False, cancel_futures=True)
            syncer._broadcast_pool = TimeoutPool()

            targets = syncer._broadcast_theta(0, 0, torch.ones(1), timeout_s=1.0)

        self.assertEqual(targets, [])
        self.assertEqual(syncer._lifecycle.state(0), LearnerState.SUSPECT)
        self.assertIn(
            (
                "learner_state_change",
                {"learner_id": 0, "old": "ALIVE", "new": "SUSPECT"},
            ),
            event_log.events,
        )
        self.assertEqual(event_log.events[-1][0], "broadcast_send_failed")
        self.assertIn("fanout timed out", event_log.events[-1][1]["error"])

    def test_broadcast_rejects_invalid_fields(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            for field_name, kwargs in (
                (
                    "learner_id",
                    {"learner_id": True, "fragment_id": 0, "round_id": 0},
                ),
                (
                    "fragment_id",
                    {"learner_id": 0, "fragment_id": True, "round_id": 0},
                ),
                (
                    "round_id",
                    {"learner_id": 0, "fragment_id": 0, "round_id": True},
                ),
                (
                    "timeout_s",
                    {
                        "learner_id": 0,
                        "fragment_id": 0,
                        "round_id": 0,
                        "timeout_s": True,
                    },
                ),
            ):
                with self.assertRaisesRegex(TypeError, field_name):
                    syncer._send_broadcast(payload=torch.ones(1), **kwargs)
            for field_name, kwargs in (
                (
                    "learner_id",
                    {"learner_id": -1, "fragment_id": 0, "round_id": 0},
                ),
                ("round_id", {"learner_id": 0, "fragment_id": 0, "round_id": -1}),
                (
                    "timeout_s",
                    {
                        "learner_id": 0,
                        "fragment_id": 0,
                        "round_id": 0,
                        "timeout_s": -1.0,
                    },
                ),
                (
                    "timeout_s",
                    {
                        "learner_id": 0,
                        "fragment_id": 0,
                        "round_id": 0,
                        "timeout_s": float("inf"),
                    },
                ),
            ):
                with self.assertRaisesRegex(ValueError, field_name):
                    syncer._send_broadcast(payload=torch.ones(1), **kwargs)

        self.assertEqual(event_log.events, [])

    def test_broadcast_theta_rejects_invalid_fields(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 2, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(2)},
                event_log=event_log,
            )
            valid_theta = torch.ones(2)
            for field_name, kwargs in (
                ("fragment_id", {"fid": True, "round_id": 0, "theta": valid_theta}),
                ("round_id", {"fid": 0, "round_id": True, "theta": valid_theta}),
                ("theta", {"fid": 0, "round_id": 0, "theta": [1.0, 1.0]}),
                (
                    "timeout_s",
                    {
                        "fid": 0,
                        "round_id": 0,
                        "theta": valid_theta,
                        "timeout_s": True,
                    },
                ),
            ):
                with self.assertRaisesRegex(TypeError, field_name):
                    syncer._broadcast_theta(**kwargs)
            for field_name, kwargs in (
                ("fragment_id", {"fid": 1, "round_id": 0, "theta": valid_theta}),
                ("round_id", {"fid": 0, "round_id": -1, "theta": valid_theta}),
                ("theta", {"fid": 0, "round_id": 0, "theta": torch.ones(1)}),
                ("theta", {"fid": 0, "round_id": 0, "theta": torch.ones(1, 2)}),
                (
                    "theta",
                    {
                        "fid": 0,
                        "round_id": 0,
                        "theta": torch.ones(2, dtype=torch.int64),
                    },
                ),
                (
                    "theta dtype",
                    {
                        "fid": 0,
                        "round_id": 0,
                        "theta": torch.ones(2, dtype=torch.float64),
                    },
                ),
                (
                    "theta",
                    {
                        "fid": 0,
                        "round_id": 0,
                        "theta": torch.tensor([1.0, float("nan")]),
                    },
                ),
                (
                    "timeout_s",
                    {
                        "fid": 0,
                        "round_id": 0,
                        "theta": valid_theta,
                        "timeout_s": -1.0,
                    },
                ),
                (
                    "timeout_s",
                    {
                        "fid": 0,
                        "round_id": 0,
                        "theta": valid_theta,
                        "timeout_s": float("inf"),
                    },
                ),
            ):
                with self.assertRaisesRegex(ValueError, field_name):
                    syncer._broadcast_theta(**kwargs)

        self.assertEqual(event_log.events, [])

    def test_commit_helpers_validate_fragment_id(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )

            for helper in (syncer._maybe_commit, syncer._do_commit):
                for fragment_id in (True, "0"):
                    with self.assertRaisesRegex(TypeError, "fragment_id"):
                        helper(fragment_id)
                for fragment_id in (-1, 1):
                    with self.assertRaisesRegex(ValueError, "fragment_id"):
                        helper(fragment_id)

        self.assertEqual(event_log.events, [])

    def test_repeated_protocol_errors_mark_learner_dead(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            syncer._lifecycle.on_hello(0)
            syncer._lifecycle.on_heartbeat(0, 0, 100, 10)
            killed: list[tuple[int, str]] = []
            syncer._send_kill = lambda lid, reason: killed.append((lid, reason))

            for _ in range(3):
                syncer._on_protocol_error(CorruptMessageError("bad magic", src=1))

            self.assertEqual(syncer._lifecycle.state(0), LearnerState.DEAD)
            self.assertEqual(killed, [(0, "protocol_error")])
            corrupt_events = [
                fields
                for event, fields in event_log.events
                if event == "corrupt_msg"
            ]
            self.assertEqual(
                [fields["protocol_error_count"] for fields in corrupt_events],
                [1, 2, 3],
            )
            self.assertEqual(corrupt_events[-1]["protocol_error_threshold"], 3)

    def test_protocol_error_fields_are_validated_before_logging(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )

            for error in (
                RuntimeError("bad magic"),
                CorruptMessageError("bad magic", src=True),
                CorruptMessageError("bad magic", src="1"),
            ):
                with self.assertRaisesRegex(TypeError, "error|src"):
                    syncer._on_protocol_error(error)
            with self.assertRaisesRegex(ValueError, "src"):
                syncer._on_protocol_error(CorruptMessageError("bad magic", src=-1))

        self.assertEqual(event_log.events, [])

    def test_receiver_loop_dispatches_messages(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            orig_recv_msg = syncer_mod.recv_msg
            calls = 0

            def fake_recv_msg(pg, src=None):
                nonlocal calls
                calls += 1
                if calls == 1:
                    return Header(MsgType.HELLO, learner_id=0), None, 1
                syncer.stop()
                raise RuntimeError("receiver stopping")

            syncer_mod.recv_msg = fake_recv_msg
            syncer._resync_learner = lambda learner_id: True
            try:
                syncer._receiver_loop()
            finally:
                syncer_mod.recv_msg = orig_recv_msg

        self.assertIn(
            ("learner_hello", {"learner_id": 0, "was_dead": True}),
            event_log.events,
        )
        self.assertEqual(syncer._lifecycle.state(0), LearnerState.ALIVE)

    def test_receiver_loop_drops_message_after_stop(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            orig_recv_msg = syncer_mod.recv_msg

            def fake_recv_msg(pg, src=None):
                syncer.stop()
                return Header(MsgType.HELLO, learner_id=0), None, 1

            syncer_mod.recv_msg = fake_recv_msg
            syncer._resync_learner = lambda learner_id: True
            try:
                syncer._receiver_loop()
            finally:
                syncer_mod.recv_msg = orig_recv_msg

        self.assertEqual(syncer._lifecycle.state(0), LearnerState.DEAD)
        self.assertEqual(event_log.events, [])

    def test_receiver_loop_drops_protocol_error_after_stop(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            orig_recv_msg = syncer_mod.recv_msg

            def fake_recv_msg(pg, src=None):
                syncer.stop()
                raise CorruptMessageError("bad magic", src=1)

            syncer_mod.recv_msg = fake_recv_msg
            try:
                syncer._receiver_loop()
            finally:
                syncer_mod.recv_msg = orig_recv_msg

        self.assertEqual(syncer._lifecycle.state(0), LearnerState.DEAD)
        self.assertEqual(event_log.events, [])

    def test_serve_boundedly_joins_receiver_before_closing_event_log(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = _make_config(pathlib.Path(d))
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=cfg,
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            joined: list[tuple[str, float]] = []
            orig_thread = syncer_mod.threading.Thread
            test_case = self

            class FakeThread:
                def __init__(self, target, name: str, daemon: bool) -> None:
                    self.name = name

                def start(self) -> None:
                    pass

                def join(self, timeout: float) -> None:
                    test_case.assertFalse(event_log.closed)
                    joined.append((self.name, timeout))

            syncer_mod.threading.Thread = FakeThread
            syncer.stop()
            try:
                syncer.serve()
            finally:
                syncer_mod.threading.Thread = orig_thread

        join_timeout_s = max(0.1, cfg.heartbeat_interval_s)
        self.assertEqual(
            joined,
            [
                ("diloco-quorum", join_timeout_s),
                ("diloco-lifecycle", join_timeout_s),
                ("diloco-rx", join_timeout_s),
            ],
        )
        self.assertTrue(event_log.closed)

    def test_hello_resync_success_marks_returning_learner_alive(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            syncer._resync_learner = lambda learner_id: True

            syncer._on_hello(0, src=1)

        self.assertEqual(syncer._lifecycle.state(0), LearnerState.ALIVE)
        self.assertIn(
            ("learner_hello", {"learner_id": 0, "was_dead": True}),
            event_log.events,
        )
        self.assertIn(
            (
                "learner_state_change",
                {"learner_id": 0, "old": "DEAD", "new": "ALIVE"},
            ),
            event_log.events,
        )

    def test_initial_hello_does_not_resync(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=_FakeEventLog(),
            )
            resynced: list[int] = []
            syncer._resync_learner = resynced.append

            syncer._on_hello(0, src=1)

        self.assertEqual(resynced, [])
        self.assertEqual(syncer._lifecycle.state(0), LearnerState.ALIVE)

    def test_live_hello_requests_resync(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            syncer._lifecycle.on_hello(0)
            syncer._seen_learners.add(0)
            resynced: list[int] = []

            def resync_learner(learner_id: int) -> bool:
                resynced.append(learner_id)
                return True

            syncer._resync_learner = resync_learner

            syncer._on_hello(0, src=1)

        self.assertEqual(resynced, [0])
        self.assertEqual(syncer._lifecycle.state(0), LearnerState.ALIVE)
        self.assertIn(
            ("learner_hello", {"learner_id": 0, "was_dead": False}),
            event_log.events,
        )

    def test_suspect_hello_logs_alive_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            syncer._lifecycle.on_hello(0)
            syncer._lifecycle.force_suspect(0)
            syncer._seen_learners.add(0)
            resynced: list[int] = []

            def resync_learner(learner_id: int) -> bool:
                resynced.append(learner_id)
                return True

            syncer._resync_learner = resync_learner

            syncer._on_hello(0, src=1)

        self.assertEqual(resynced, [0])
        self.assertEqual(syncer._lifecycle.state(0), LearnerState.ALIVE)
        self.assertIn(
            (
                "learner_state_change",
                {"learner_id": 0, "old": "SUSPECT", "new": "ALIVE"},
            ),
            event_log.events,
        )

    def test_hello_resync_failure_keeps_returning_learner_dead(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            killed: list[tuple[int, str]] = []
            syncer._send_kill = lambda lid, reason: killed.append((lid, reason))
            syncer._seen_learners.add(0)
            syncer._resync_learner = lambda learner_id: False

            syncer._on_hello(0, src=1)

        self.assertEqual(syncer._lifecycle.state(0), LearnerState.DEAD)
        self.assertEqual(killed, [(0, "resync_failed")])

    def test_live_hello_resync_failure_excludes_learner(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            syncer._lifecycle.on_hello(0)
            syncer._seen_learners.add(0)
            syncer._step_ewma.observe(0, 0.0, 1)
            syncer._step_ewma.observe(0, 2.0, 2)
            killed: list[tuple[int, str]] = []
            syncer._send_kill = lambda lid, reason: killed.append((lid, reason))
            syncer._resync_learner = lambda learner_id: False

            syncer._on_hello(0, src=1)

        self.assertEqual(syncer._lifecycle.state(0), LearnerState.DEAD)
        self.assertEqual(killed, [(0, "resync_failed")])
        self.assertIsNone(syncer._step_ewma.median({0}))
        self.assertIn(
            (
                "learner_state_change",
                {"learner_id": 0, "old": "ALIVE", "new": "DEAD"},
            ),
            event_log.events,
        )

    def test_hello_fields_are_validated_before_logging(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )

            for field_name, kwargs in (
                ("learner_id", {"learner_id": True, "src": 1}),
                ("src", {"learner_id": 0, "src": True}),
            ):
                with self.assertRaisesRegex(TypeError, field_name):
                    syncer._on_hello(**kwargs)
            for field_name, kwargs in (
                ("learner_id", {"learner_id": -1, "src": 1}),
                ("learner_id", {"learner_id": 1, "src": 2}),
                ("src", {"learner_id": 0, "src": -1}),
            ):
                with self.assertRaisesRegex(ValueError, field_name):
                    syncer._on_hello(**kwargs)

        self.assertEqual(event_log.events, [])

    def test_successful_hello_clears_protocol_error_count(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            syncer._protocol_errors[0] = 2
            syncer._seen_learners.add(0)
            syncer._resync_learner = lambda learner_id: True
            killed: list[tuple[int, str]] = []
            syncer._send_kill = lambda lid, reason: killed.append((lid, reason))

            syncer._on_hello(0, src=1)
            syncer._on_protocol_error(CorruptMessageError("bad magic", src=1))

        self.assertEqual(syncer._lifecycle.state(0), LearnerState.ALIVE)
        self.assertEqual(killed, [])
        corrupt_events = [
            fields for event, fields in event_log.events if event == "corrupt_msg"
        ]
        self.assertEqual(corrupt_events[-1]["protocol_error_count"], 1)

    def test_successful_hello_clears_step_time_ewma(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=_FakeEventLog(),
            )
            syncer._seen_learners.add(0)
            syncer._resync_learner = lambda learner_id: True
            syncer._step_ewma.observe(0, 0.0, 1)
            syncer._step_ewma.observe(0, 1.0, 2)

            syncer._on_hello(0, src=1)

        self.assertIsNone(syncer._step_ewma.median({0}))

    def test_successful_heartbeat_clears_protocol_error_count(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            syncer._protocol_errors[0] = 2
            syncer._lifecycle.on_hello(0)
            killed: list[tuple[int, str]] = []
            syncer._send_kill = lambda lid, reason: killed.append((lid, reason))

            syncer._on_heartbeat(
                0,
                Header(MsgType.HEARTBEAT, learner_id=0, tokens=100, steps=10),
            )
            syncer._on_protocol_error(CorruptMessageError("bad magic", src=1))

        self.assertEqual(syncer._lifecycle.state(0), LearnerState.ALIVE)
        self.assertEqual(killed, [])
        corrupt_events = [
            fields for event, fields in event_log.events if event == "corrupt_msg"
        ]
        self.assertEqual(corrupt_events[-1]["protocol_error_count"], 1)

    def test_dead_learner_non_hello_does_not_resync_or_revive(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            resynced: list[int] = []
            killed: list[tuple[int, str]] = []
            syncer._resync_learner = lambda learner_id: resynced.append(learner_id)
            syncer._send_kill = lambda lid, reason: killed.append((lid, reason))

            syncer._dispatch(
                Header(MsgType.HEARTBEAT, learner_id=0, tokens=100, steps=10),
                payload=None,
                src=1,
            )

        self.assertEqual(syncer._lifecycle.state(0), LearnerState.DEAD)
        self.assertEqual(resynced, [])
        self.assertEqual(killed, [(0, "dead_learner_msg")])
        self.assertIn(
            (
                "dead_learner_msg",
                {
                    "learner_id": 0,
                    "src": 1,
                    "msg_type": int(MsgType.HEARTBEAT),
                },
            ),
            event_log.events,
        )

    def test_suspect_heartbeat_resyncs_before_rejoining(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=_FakeEventLog(),
            )
            syncer._lifecycle.on_hello(0)
            syncer._lifecycle.force_suspect(0)
            syncer._step_ewma.observe(0, 0.0, 1)
            syncer._step_ewma.observe(0, 1.0, 2)
            resynced: list[int] = []

            def resync_learner(learner_id: int) -> bool:
                resynced.append(learner_id)
                return True

            syncer._resync_learner = resync_learner

            syncer._on_heartbeat(
                0,
                Header(MsgType.HEARTBEAT, learner_id=0, tokens=100, steps=10),
            )

        self.assertEqual(resynced, [0])
        self.assertEqual(syncer._lifecycle.state(0), LearnerState.ALIVE)
        self.assertIsNone(syncer._step_ewma.median({0}))

    def test_suspect_heartbeat_resync_failure_excludes_learner(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            syncer._lifecycle.on_hello(0)
            syncer._lifecycle.force_suspect(0)
            killed: list[tuple[int, str]] = []
            syncer._send_kill = lambda lid, reason: killed.append((lid, reason))
            syncer._resync_learner = lambda learner_id: False

            syncer._on_heartbeat(
                0,
                Header(MsgType.HEARTBEAT, learner_id=0, tokens=100, steps=10),
            )

        self.assertEqual(syncer._lifecycle.state(0), LearnerState.DEAD)
        self.assertEqual(killed, [(0, "resync_failed")])
        self.assertIn(
            (
                "learner_state_change",
                {"learner_id": 0, "old": "SUSPECT", "new": "DEAD"},
            ),
            event_log.events,
        )

    def test_suspect_delta_resyncs_and_drops_current_delta(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            syncer._lifecycle.on_hello(0)
            syncer._lifecycle.force_suspect(0)
            resynced: list[int] = []

            def resync_learner(learner_id: int) -> bool:
                resynced.append(learner_id)
                return True

            syncer._resync_learner = resync_learner

            status = syncer._on_fragment_delta(
                0,
                Header(
                    MsgType.FRAGMENT_DELTA,
                    learner_id=0,
                    fragment_id=0,
                    payload_numel=1,
                    payload_dtype_code=dtype_code(torch.float32),
                    tokens=100,
                    steps=10,
                ),
                torch.ones(1),
            )

        self.assertIsNone(status)
        self.assertEqual(resynced, [0])
        self.assertEqual(syncer._lifecycle.state(0), LearnerState.ALIVE)
        self.assertEqual(syncer._aggregators[0].round_committed_ids(), set())
        self.assertIn(
            (
                "delta_dropped",
                {
                    "learner_id": 0,
                    "fragment_id": 0,
                    "round_id": 0,
                    "current_round_id": 0,
                    "status": "resync_required",
                },
            ),
            event_log.events,
        )

    def test_suspect_delta_resync_failure_excludes_learner(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            syncer._lifecycle.on_hello(0)
            syncer._lifecycle.force_suspect(0)
            killed: list[tuple[int, str]] = []
            syncer._send_kill = lambda lid, reason: killed.append((lid, reason))
            syncer._resync_learner = lambda learner_id: False

            status = syncer._on_fragment_delta(
                0,
                Header(
                    MsgType.FRAGMENT_DELTA,
                    learner_id=0,
                    fragment_id=0,
                    payload_numel=1,
                    payload_dtype_code=dtype_code(torch.float32),
                    tokens=100,
                    steps=10,
                ),
                torch.ones(1),
            )

        self.assertIsNone(status)
        self.assertEqual(syncer._lifecycle.state(0), LearnerState.DEAD)
        self.assertEqual(killed, [(0, "resync_failed")])
        self.assertEqual(syncer._aggregators[0].round_committed_ids(), set())
        self.assertIn(
            (
                "learner_state_change",
                {"learner_id": 0, "old": "SUSPECT", "new": "DEAD"},
            ),
            event_log.events,
        )

    def test_successful_delta_clears_protocol_error_count(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            syncer._protocol_errors[0] = 2
            syncer._lifecycle.on_hello(0)
            killed: list[tuple[int, str]] = []
            syncer._send_kill = lambda lid, reason: killed.append((lid, reason))
            payload = torch.ones(1)

            syncer._on_fragment_delta(
                0,
                Header(
                    MsgType.FRAGMENT_DELTA,
                    learner_id=0,
                    fragment_id=0,
                    payload_numel=payload.numel(),
                    payload_dtype_code=dtype_code(payload.dtype),
                    tokens=100,
                    steps=10,
                ),
                payload,
            )
            syncer._on_protocol_error(CorruptMessageError("bad magic", src=1))

        self.assertEqual(syncer._lifecycle.state(0), LearnerState.ALIVE)
        self.assertEqual(killed, [])
        corrupt_events = [
            fields for event, fields in event_log.events if event == "corrupt_msg"
        ]
        self.assertEqual(corrupt_events[-1]["protocol_error_count"], 1)

    def test_accepted_delta_updates_step_time_ewma(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=_FakeEventLog(),
            )
            orig_monotonic_now = syncer_mod.monotonic_now
            try:
                syncer_mod.monotonic_now = lambda: 0.0
                syncer._on_fragment_delta(
                    0,
                    Header(
                        MsgType.FRAGMENT_DELTA,
                        learner_id=0,
                        fragment_id=0,
                        payload_numel=1,
                        payload_dtype_code=dtype_code(torch.float32),
                        tokens=100,
                        steps=10,
                    ),
                    torch.ones(1),
                )
                syncer._aggregators[0].commit_and_advance()

                syncer_mod.monotonic_now = lambda: 2.0
                syncer._on_fragment_delta(
                    0,
                    Header(
                        MsgType.FRAGMENT_DELTA,
                        learner_id=0,
                        round=1,
                        fragment_id=0,
                        payload_numel=1,
                        payload_dtype_code=dtype_code(torch.float32),
                        tokens=120,
                        steps=12,
                    ),
                    torch.ones(1),
                )
            finally:
                syncer_mod.monotonic_now = orig_monotonic_now

        self.assertEqual(syncer._step_ewma.median({0}), 1.0)

    def test_dispatch_rejects_unknown_source_rank(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )

            syncer._dispatch(Header(MsgType.HELLO, learner_id=0), None, src=99)

        self.assertEqual(event_log.events[-1][0], "corrupt_msg")
        self.assertIsNone(event_log.events[-1][1]["learner_id"])
        self.assertEqual(event_log.events[-1][1]["src"], 99)
        self.assertIn("unknown learner rank 99", event_log.events[-1][1]["error"])
        self.assertEqual(syncer._lifecycle.state(0), LearnerState.DEAD)

    def test_dispatch_rejects_mismatched_header_learner_id(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            resynced: list[int] = []
            syncer._resync_learner = resynced.append

            syncer._dispatch(Header(MsgType.HELLO, learner_id=7), None, src=1)

        self.assertEqual(resynced, [])
        self.assertEqual(syncer._lifecycle.state(0), LearnerState.DEAD)
        self.assertEqual(event_log.events[-1][0], "corrupt_msg")
        self.assertEqual(event_log.events[-1][1]["learner_id"], 0)
        self.assertEqual(event_log.events[-1][1]["src"], 1)
        self.assertIn("learner_id mismatch", event_log.events[-1][1]["error"])

    def test_dispatch_metadata_is_validated_before_logging(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            header = Header(MsgType.HELLO, learner_id=0)

            for field_name, kwargs in (
                ("src", {"src": True}),
                ("recv_wait_s", {"src": 1, "recv_wait_s": True}),
            ):
                with self.assertRaisesRegex(TypeError, field_name):
                    syncer._dispatch(header, None, **kwargs)
            for field_name, kwargs in (
                ("src", {"src": -1}),
                ("recv_wait_s", {"src": 1, "recv_wait_s": -1.0}),
                ("recv_wait_s", {"src": 1, "recv_wait_s": float("inf")}),
            ):
                with self.assertRaisesRegex(ValueError, field_name):
                    syncer._dispatch(header, None, **kwargs)

        self.assertEqual(event_log.events, [])

    def test_dead_learner_heartbeat_requests_resync(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            resynced: list[int] = []

            def resync_learner(learner_id: int) -> bool:
                resynced.append(learner_id)
                return True

            syncer._resync_learner = resync_learner

            syncer._dispatch(
                Header(
                    MsgType.HEARTBEAT,
                    learner_id=0,
                    tokens=100,
                    steps=10,
                ),
                None,
                src=1,
            )

        self.assertEqual(resynced, [0])
        self.assertEqual(syncer._lifecycle.state(0), LearnerState.ALIVE)
        self.assertIn(
            (
                "dead_learner_msg",
                {"learner_id": 0, "src": 1, "msg_type": int(MsgType.HEARTBEAT)},
            ),
            event_log.events,
        )
        self.assertIn(
            (
                "learner_state_change",
                {"learner_id": 0, "old": "DEAD", "new": "ALIVE"},
            ),
            event_log.events,
        )

    def test_dead_learner_resync_failure_sends_kill(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            killed: list[tuple[int, str]] = []
            syncer._send_kill = lambda lid, reason: killed.append((lid, reason))
            syncer._resync_learner = lambda learner_id: False

            syncer._dispatch(
                Header(
                    MsgType.HEARTBEAT,
                    learner_id=0,
                    tokens=100,
                    steps=10,
                ),
                None,
                src=1,
            )

        self.assertEqual(syncer._lifecycle.state(0), LearnerState.DEAD)
        self.assertEqual(killed, [(0, "resync_failed")])
        self.assertIn(
            (
                "dead_learner_msg",
                {"learner_id": 0, "src": 1, "msg_type": int(MsgType.HEARTBEAT)},
            ),
            event_log.events,
        )

    def test_dead_learner_delta_requests_resync_without_participating(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            payload = torch.ones(1)
            resynced: list[int] = []

            def resync_learner(learner_id: int) -> bool:
                resynced.append(learner_id)
                return True

            syncer._resync_learner = resync_learner

            syncer._dispatch(
                Header(
                    MsgType.FRAGMENT_DELTA,
                    learner_id=0,
                    fragment_id=0,
                    payload_numel=payload.numel(),
                    payload_dtype_code=dtype_code(payload.dtype),
                    tokens=100,
                    steps=10,
                ),
                payload,
                src=1,
            )

        self.assertEqual(resynced, [0])
        self.assertEqual(syncer._lifecycle.state(0), LearnerState.ALIVE)
        self.assertEqual(syncer._aggregators[0].round_committed_ids(), set())
        self.assertIn(
            (
                "dead_learner_msg",
                {
                    "learner_id": 0,
                    "src": 1,
                    "msg_type": int(MsgType.FRAGMENT_DELTA),
                },
            ),
            event_log.events,
        )

    def test_dispatch_counts_missing_delta_payload_as_corrupt(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            syncer._lifecycle.on_hello(0)

            syncer._dispatch(
                Header(
                    MsgType.FRAGMENT_DELTA,
                    learner_id=0,
                    fragment_id=0,
                    payload_numel=1,
                    payload_dtype_code=dtype_code(torch.float32),
                    tokens=100,
                    steps=10,
                ),
                None,
                src=1,
            )

        self.assertEqual(event_log.events[-1][0], "corrupt_msg")
        self.assertEqual(event_log.events[-1][1]["learner_id"], 0)
        self.assertIn("missing payload", event_log.events[-1][1]["error"])

    def test_dispatch_counts_unexpected_message_type_as_corrupt(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            syncer._lifecycle.on_hello(0)
            payload = torch.ones(1)

            syncer._dispatch(
                Header(
                    MsgType.FRAGMENT_BCAST,
                    learner_id=0,
                    fragment_id=0,
                    payload_numel=payload.numel(),
                    payload_dtype_code=dtype_code(payload.dtype),
                ),
                payload,
                src=1,
            )

        self.assertEqual(event_log.events[-1][0], "corrupt_msg")
        self.assertEqual(event_log.events[-1][1]["learner_id"], 0)
        self.assertIn("unexpected msg_type", event_log.events[-1][1]["error"])

    def test_suspect_learner_heartbeat_logs_alive_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            syncer._lifecycle.on_hello(0)
            syncer._lifecycle.force_suspect(0)
            resynced: list[int] = []

            def resync_learner(learner_id: int) -> bool:
                resynced.append(learner_id)
                return True

            syncer._resync_learner = resync_learner

            syncer._dispatch(
                Header(
                    MsgType.HEARTBEAT,
                    learner_id=0,
                    tokens=100,
                    steps=10,
                ),
                None,
                src=1,
            )

        self.assertEqual(syncer._lifecycle.state(0), LearnerState.ALIVE)
        self.assertEqual(resynced, [0])
        self.assertIn(
            (
                "learner_state_change",
                {"learner_id": 0, "old": "SUSPECT", "new": "ALIVE"},
            ),
            event_log.events,
        )

    def test_zero_step_heartbeat_does_not_shift_ewma_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
            )
            orig_monotonic_now = syncer_mod.monotonic_now
            syncer_mod.monotonic_now = lambda: 0.0
            try:
                syncer._on_heartbeat(
                    0,
                    Header(MsgType.HEARTBEAT, learner_id=0, steps=0),
                )
            finally:
                syncer_mod.monotonic_now = orig_monotonic_now

            syncer._step_ewma.observe(0, 1.0, 1)

        self.assertEqual(syncer._step_ewma.median({0}), 1.0)

    def test_goodbye_logs_state_change_without_kill(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            syncer._lifecycle.on_hello(0)
            syncer._lifecycle.on_heartbeat(0, 0, 100, 10)
            killed: list[tuple[int, str]] = []
            syncer._send_kill = lambda lid, reason: killed.append((lid, reason))

            syncer._dispatch(Header(MsgType.GOODBYE, learner_id=0), None, src=1)

        self.assertEqual(syncer._lifecycle.state(0), LearnerState.DEAD)
        self.assertEqual(killed, [])
        self.assertIn(
            (
                "learner_state_change",
                {"learner_id": 0, "old": "ALIVE", "new": "DEAD"},
            ),
            event_log.events,
        )

    def test_goodbye_rechecks_grace_round_immediately(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            cfg = dataclasses.replace(
                _make_config(pathlib.Path(d)),
                num_learners_M=2,
                quorum_K=1,
                max_grace_window_s=10.0,
            )
            syncer = Syncer(
                config=cfg,
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1, 1: 2},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            syncer._broadcast_theta = lambda fid, round_id, theta, timeout_s=None: [0]
            syncer._lifecycle.on_hello(0)
            syncer._lifecycle.on_hello(1)
            syncer._step_ewma.observe(0, 0.0, 1)
            syncer._step_ewma.observe(0, 100.0, 2)
            syncer._step_ewma.observe(1, 0.0, 1)
            syncer._step_ewma.observe(1, 100.0, 2)
            payload = torch.ones(1)

            syncer._dispatch(
                Header(
                    MsgType.FRAGMENT_DELTA,
                    learner_id=0,
                    fragment_id=0,
                    payload_numel=payload.numel(),
                    payload_dtype_code=dtype_code(payload.dtype),
                    tokens=100,
                    steps=10,
                ),
                payload,
                src=1,
            )
            self.assertEqual(syncer._aggregators[0].round_id, 0)

            syncer._dispatch(Header(MsgType.GOODBYE, learner_id=1), None, src=2)

        self.assertEqual(syncer._aggregators[0].round_id, 1)
        round_commit = [
            fields for event, fields in event_log.events if event == "round_commit"
        ][0]
        self.assertEqual(round_commit["participants"], [0])
        self.assertEqual(round_commit["targets"], [0])

    def test_dead_transition_rechecks_grace_round_before_kill(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            cfg = dataclasses.replace(
                _make_config(pathlib.Path(d)),
                num_learners_M=2,
                quorum_K=1,
                max_grace_window_s=10.0,
            )
            syncer = Syncer(
                config=cfg,
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1, 1: 2},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            syncer._broadcast_theta = lambda fid, round_id, theta, timeout_s=None: [0]
            killed: list[tuple[int, str, int]] = []
            syncer._send_kill = lambda lid, reason: killed.append(
                (lid, reason, syncer._aggregators[0].round_id)
            )
            syncer._lifecycle.on_hello(0)
            syncer._lifecycle.on_hello(1)
            syncer._step_ewma.observe(0, 0.0, 1)
            syncer._step_ewma.observe(0, 100.0, 2)
            syncer._step_ewma.observe(1, 0.0, 1)
            syncer._step_ewma.observe(1, 100.0, 2)
            payload = torch.ones(1)
            syncer._dispatch(
                Header(
                    MsgType.FRAGMENT_DELTA,
                    learner_id=0,
                    fragment_id=0,
                    payload_numel=payload.numel(),
                    payload_dtype_code=dtype_code(payload.dtype),
                    tokens=100,
                    steps=10,
                ),
                payload,
                src=1,
            )
            self.assertEqual(syncer._aggregators[0].round_id, 0)

            transition = syncer._lifecycle.force_dead(1)
            self.assertIsNotNone(transition)
            syncer._handle_lifecycle_transitions([transition])

        self.assertEqual(syncer._aggregators[0].round_id, 1)
        self.assertEqual(killed, [(1, "heartbeat_timeout", 1)])
        round_commit = [
            fields for event, fields in event_log.events if event == "round_commit"
        ][0]
        self.assertEqual(round_commit["participants"], [0])
        self.assertEqual(round_commit["targets"], [0])

    def test_dispatch_delta_rechecks_quorum_immediately(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            syncer._broadcast_theta = lambda fid, round_id, theta, timeout_s=None: [0]
            syncer._lifecycle.on_hello(0)
            payload = torch.ones(1)

            syncer._dispatch(
                Header(
                    MsgType.FRAGMENT_DELTA,
                    learner_id=0,
                    fragment_id=0,
                    payload_numel=payload.numel(),
                    payload_dtype_code=dtype_code(payload.dtype),
                    tokens=100,
                    steps=10,
                ),
                payload,
                src=1,
            )

        self.assertEqual(syncer._aggregators[0].round_id, 1)
        self.assertTrue(any(event == "round_commit" for event, _ in event_log.events))

    def test_serve_joins_background_threads_before_closing_event_log(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            order: list[str] = []
            orig_thread = syncer_mod.threading.Thread

            class FakeThread:
                def __init__(self, target, name: str, daemon: bool) -> None:
                    self.name = name

                def start(self) -> None:
                    order.append(f"start:{self.name}")

                def join(self, timeout: float) -> None:
                    order.append(f"join:{self.name}:{event_log.closed}")

            def fake_shutdown(wait: bool, cancel_futures: bool) -> None:
                order.append("shutdown")

            syncer_mod.threading.Thread = FakeThread
            syncer._broadcast_pool.shutdown = fake_shutdown
            syncer.stop()
            try:
                syncer.serve()
            finally:
                syncer_mod.threading.Thread = orig_thread

        self.assertTrue(event_log.closed)
        self.assertEqual(
            order,
            [
                "start:diloco-rx",
                "start:diloco-quorum",
                "start:diloco-lifecycle",
                "shutdown",
                "join:diloco-quorum:False",
                "join:diloco-lifecycle:False",
                "join:diloco-rx:False",
            ],
        )
        self.assertEqual(event_log.events[-1][0], "syncer_stopping")

    def test_syncer_decodes_fragment_delta(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                codec=_HalvingCodec(),
            )
            header = Header(
                MsgType.FRAGMENT_DELTA,
                learner_id=0,
                fragment_id=0,
                tokens=100,
                steps=1,
                payload_numel=1,
                payload_dtype_code=dtype_code(torch.float32),
            )

            syncer._on_fragment_delta(0, header, torch.tensor([2.0]))
            new_theta, _, _, _ = syncer._aggregators[0].commit_and_advance()

        self.assertEqual(new_theta.tolist(), [-0.95])

    def test_round_commit_logs_stage_timing(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            syncer._broadcast_theta = lambda fid, round_id, theta, timeout_s=None: [0]
            syncer._aggregators[0].on_delta(0, 0, 100, 10, torch.ones(1))

            syncer._do_commit(0)

        round_commit = [
            fields for event, fields in event_log.events if event == "round_commit"
        ][0]
        for field in (
            "wait_time_s",
            "fold_time_s",
            "aggregate_time_s",
            "outer_update_time_s",
            "commit_time_s",
            "broadcast_time_s",
            "sync_time_s",
        ):
            self.assertIn(field, round_commit)
            self.assertGreaterEqual(round_commit[field], 0.0)

    def test_delta_received_logs_decode_timing(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
                codec=_HalvingCodec(),
            )
            header = Header(
                MsgType.FRAGMENT_DELTA,
                learner_id=0,
                fragment_id=0,
                tokens=100,
                steps=1,
                payload_numel=1,
                payload_dtype_code=dtype_code(torch.float32),
            )

            syncer._on_fragment_delta(0, header, torch.tensor([2.0]))

        delta_received = [
            fields for event, fields in event_log.events if event == "delta_received"
        ][0]
        self.assertIn("decode_time_s", delta_received)
        self.assertIn("recv_wait_s", delta_received)
        self.assertGreaterEqual(delta_received["decode_time_s"], 0.0)
        self.assertGreaterEqual(delta_received["recv_wait_s"], 0.0)

    def test_fragment_delta_fields_are_validated_before_logging(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            header = Header(
                MsgType.FRAGMENT_DELTA,
                learner_id=0,
                fragment_id=0,
                tokens=100,
                steps=1,
                payload_numel=1,
                payload_dtype_code=dtype_code(torch.float32),
            )

            for field_name, kwargs in (
                ("learner_id", {"learner_id": True}),
                ("recv_wait_s", {"learner_id": 0, "recv_wait_s": True}),
            ):
                with self.assertRaisesRegex(TypeError, field_name):
                    syncer._on_fragment_delta(
                        header=header,
                        payload=torch.ones(1),
                        **kwargs,
                    )
            for field_name, kwargs in (
                ("learner_id", {"learner_id": -1}),
                ("learner_id", {"learner_id": 1}),
                ("recv_wait_s", {"learner_id": 0, "recv_wait_s": -1.0}),
                ("recv_wait_s", {"learner_id": 0, "recv_wait_s": float("inf")}),
            ):
                with self.assertRaisesRegex(ValueError, field_name):
                    syncer._on_fragment_delta(
                        header=header,
                        payload=torch.ones(1),
                        **kwargs,
                    )

        self.assertEqual(event_log.events, [])

    def test_stale_fragment_delta_logs_drop(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            syncer._aggregators[0].on_delta(0, 0, 100, 10, torch.ones(1))
            syncer._aggregators[0].commit_and_advance()
            header = Header(
                MsgType.FRAGMENT_DELTA,
                learner_id=0,
                fragment_id=0,
                round=0,
                tokens=100,
                steps=1,
                payload_numel=1,
                payload_dtype_code=dtype_code(torch.float32),
            )

            syncer._on_fragment_delta(0, header, torch.ones(1))

        self.assertEqual(syncer._aggregators[0].round_committed_ids(), set())
        self.assertIn(
            (
                "delta_dropped",
                {
                    "learner_id": 0,
                    "fragment_id": 0,
                    "round_id": 0,
                    "current_round_id": 1,
                    "status": "stale",
                },
            ),
            event_log.events,
        )

    def test_invalid_decoded_fragment_delta_is_protocol_error(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            header = Header(
                MsgType.FRAGMENT_DELTA,
                learner_id=0,
                fragment_id=0,
                tokens=100,
                steps=1,
                payload_numel=2,
                payload_dtype_code=dtype_code(torch.float32),
            )

            syncer._on_fragment_delta(0, header, torch.ones(2))

        self.assertEqual(syncer._aggregators[0].round_committed_ids(), set())
        self.assertEqual(event_log.events[-1][0], "corrupt_msg")
        self.assertEqual(event_log.events[-1][1]["learner_id"], 0)
        self.assertEqual(event_log.events[-1][1]["src"], 1)
        self.assertIn(
            "invalid fragment delta",
            event_log.events[-1][1]["error"],
        )

    def test_decode_error_fragment_delta_is_protocol_error(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
                codec=_DecodeErrorCodec(),
            )
            header = Header(
                MsgType.FRAGMENT_DELTA,
                learner_id=0,
                fragment_id=0,
                tokens=100,
                steps=1,
                payload_numel=1,
                payload_dtype_code=dtype_code(torch.float32),
            )

            syncer._on_fragment_delta(0, header, torch.ones(1))

        self.assertEqual(syncer._aggregators[0].round_committed_ids(), set())
        self.assertEqual(event_log.events[-1][0], "corrupt_msg")
        self.assertEqual(event_log.events[-1][1]["learner_id"], 0)
        self.assertEqual(event_log.events[-1][1]["src"], 1)
        self.assertIn("decode failed", event_log.events[-1][1]["error"])

    def test_unknown_fragment_delta_is_protocol_error(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            header = Header(
                MsgType.FRAGMENT_DELTA,
                learner_id=0,
                fragment_id=7,
                tokens=100,
                steps=1,
                payload_numel=1,
                payload_dtype_code=dtype_code(torch.float32),
            )

            syncer._on_fragment_delta(0, header, torch.ones(1))

        self.assertEqual(syncer._aggregators[0].round_committed_ids(), set())
        self.assertEqual(event_log.events[-1][0], "corrupt_msg")
        self.assertEqual(event_log.events[-1][1]["learner_id"], 0)
        self.assertEqual(event_log.events[-1][1]["src"], 1)
        self.assertIn("unknown fragment_id", event_log.events[-1][1]["error"])

    def test_invalid_zero_weight_fragment_delta_is_protocol_error(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            header = Header(
                MsgType.FRAGMENT_DELTA,
                learner_id=0,
                fragment_id=0,
                tokens=0,
                steps=0,
                payload_numel=2,
                payload_dtype_code=dtype_code(torch.float32),
            )

            syncer._on_fragment_delta(0, header, torch.ones(2))

        self.assertEqual(syncer._aggregators[0].round_committed_ids(), set())
        self.assertEqual(event_log.events[-1][0], "corrupt_msg")
        self.assertIn(
            "invalid fragment delta",
            event_log.events[-1][1]["error"],
        )

    def test_broadcast_timeout_marks_learner_suspect(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            syncer._lifecycle.on_hello(0)
            syncer._lifecycle.on_heartbeat(0, 0, 100, 10)
            orig_send_msg = syncer_mod.send_msg

            def fake_send_msg(*args, **kwargs) -> None:
                raise LearnerCommTimeout("timed out waiting for send")

            syncer_mod.send_msg = fake_send_msg
            try:
                with self.assertRaises(LearnerCommTimeout):
                    syncer._send_broadcast(0, 0, 0, torch.zeros(1))
            finally:
                syncer_mod.send_msg = orig_send_msg

        self.assertEqual(syncer._lifecycle.state(0), LearnerState.SUSPECT)
        self.assertIn(
            (
                "learner_state_change",
                {"learner_id": 0, "old": "ALIVE", "new": "SUSPECT"},
            ),
            event_log.events,
        )

    def test_kill_rejects_unknown_learner(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )

            with self.assertRaisesRegex(ValueError, "unknown learner_id"):
                syncer._send_kill(7, reason="heartbeat_timeout")

        self.assertEqual(event_log.events[-1][0], "learner_kill_failed")
        self.assertEqual(event_log.events[-1][1]["learner_id"], 7)
        self.assertEqual(event_log.events[-1][1]["reason"], "heartbeat_timeout")
        self.assertIn("unknown learner_id", event_log.events[-1][1]["error"])

    def test_kill_rejects_invalid_fields(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )

            for field_name, kwargs in (
                ("learner_id", {"learner_id": True, "reason": "heartbeat_timeout"}),
                ("reason", {"learner_id": 0, "reason": 1}),
            ):
                with self.assertRaisesRegex(TypeError, field_name):
                    syncer._send_kill(**kwargs)
            for field_name, kwargs in (
                ("learner_id", {"learner_id": -1, "reason": "heartbeat_timeout"}),
                ("reason", {"learner_id": 0, "reason": ""}),
                ("reason", {"learner_id": 0, "reason": " heartbeat_timeout"}),
            ):
                with self.assertRaisesRegex(ValueError, field_name):
                    syncer._send_kill(**kwargs)

        self.assertEqual(event_log.events, [])

    def test_broadcast_timeout_uses_step_time_ewma(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
            )
            syncer._lifecycle.on_hello(0)
            syncer._lifecycle.on_heartbeat(0, 0, 0, 1)
            syncer._step_ewma.observe(0, 0.0, 1)
            syncer._step_ewma.observe(0, 3.0, 2)

            self.assertEqual(syncer._broadcast_timeout_s(), 6.0)

    def test_broadcast_timeout_falls_back_to_learner_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
            )

            self.assertEqual(syncer._broadcast_timeout_s(), 10.0)

    def test_round_commit_logs_broadcast_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            syncer._broadcast_theta = lambda fid, round_id, theta, timeout_s=None: [0]
            syncer._aggregators[0].on_delta(0, 0, 100, 10, torch.ones(1))

            syncer._do_commit(0)

        round_commit = [
            fields for event, fields in event_log.events if event == "round_commit"
        ][0]
        self.assertEqual(round_commit["broadcast_timeout_s"], 10.0)

    def test_round_commit_logs_missing_participants(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            cfg = dataclasses.replace(
                _make_config(pathlib.Path(d)),
                num_learners_M=2,
                quorum_K=1,
            )
            syncer = Syncer(
                config=cfg,
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1, 1: 2},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            syncer._lifecycle.on_hello(0)
            syncer._lifecycle.on_hello(1)
            syncer._broadcast_theta = lambda fid, round_id, theta, timeout_s=None: [0]
            syncer._aggregators[0].on_delta(0, 0, 100, 10, torch.ones(1))

            syncer._do_commit(0)

        round_commit = [
            fields for event, fields in event_log.events if event == "round_commit"
        ][0]
        self.assertEqual(round_commit["participants"], [0])
        self.assertEqual(round_commit["missing_participants"], [1])
        self.assertEqual(round_commit["targets"], [0])

    def test_round_commit_missing_uses_round_start_participants(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            cfg = dataclasses.replace(
                _make_config(pathlib.Path(d)),
                num_learners_M=2,
                quorum_K=1,
                max_grace_window_s=10.0,
            )
            syncer = Syncer(
                config=cfg,
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1, 1: 2},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            syncer._broadcast_theta = lambda fid, round_id, theta, timeout_s=None: [0]
            syncer._lifecycle.on_hello(0)
            syncer._lifecycle.on_hello(1)
            syncer._step_ewma.observe(0, 0.0, 1)
            syncer._step_ewma.observe(0, 1.0, 2)
            syncer._on_fragment_delta(
                0,
                Header(
                    MsgType.FRAGMENT_DELTA,
                    learner_id=0,
                    fragment_id=0,
                    payload_numel=1,
                    payload_dtype_code=dtype_code(torch.float32),
                    tokens=100,
                    steps=10,
                ),
                torch.ones(1),
            )
            syncer._maybe_commit(0)

            syncer._lifecycle.force_dead(1)
            syncer._maybe_commit(0)

        round_commit = [
            fields for event, fields in event_log.events if event == "round_commit"
        ][0]
        self.assertEqual(round_commit["participants"], [0])
        self.assertEqual(round_commit["missing_participants"], [1])

    def test_round_skip_logs_missing_participants(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            cfg = dataclasses.replace(
                _make_config(pathlib.Path(d)),
                num_learners_M=2,
                quorum_K=2,
            )
            syncer = Syncer(
                config=cfg,
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1, 1: 2},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            syncer._lifecycle.on_hello(0)
            syncer._lifecycle.on_hello(1)
            syncer._aggregators[0].on_delta(0, 0, 100, 10, torch.ones(1))

            syncer._skip_round(0, "quorum_impossible")

        round_skipped = [
            fields for event, fields in event_log.events if event == "round_skipped"
        ][0]
        self.assertEqual(round_skipped["committed"], [0])
        self.assertEqual(round_skipped["participants"], [0])
        self.assertEqual(round_skipped["K_observed"], 1)
        self.assertEqual(round_skipped["missing_participants"], [1])
        self.assertEqual(round_skipped["weights"], {0: 1000.0})
        self.assertEqual(round_skipped["grace_used_s"], 0.0)
        self.assertGreaterEqual(round_skipped["sync_time_s"], 0.0)
        self.assertGreaterEqual(round_skipped["wait_time_s"], 0.0)
        self.assertGreaterEqual(round_skipped["fold_time_s"], 0.0)
        self.assertEqual(round_skipped["broadcast_time_s"], 0.0)
        self.assertEqual(round_skipped["broadcast_timeout_s"], 0.0)
        self.assertEqual(round_skipped["targets"], [])

    def test_skipped_round_keeps_round_id_for_resubmission(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            cfg = dataclasses.replace(
                _make_config(pathlib.Path(d)),
                num_learners_M=2,
                quorum_K=2,
            )
            syncer = Syncer(
                config=cfg,
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1, 1: 2},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            syncer._lifecycle.on_hello(0)
            syncer._lifecycle.on_hello(1)
            self.assertEqual(
                syncer._aggregators[0].on_delta(
                    0,
                    0,
                    100,
                    10,
                    torch.ones(1),
                ),
                "accepted",
            )

            syncer._skip_round(0, "quorum_impossible")

            self.assertEqual(syncer._aggregators[0].round_id, 0)
            self.assertEqual(
                syncer._aggregators[0].on_delta(
                    0,
                    0,
                    200,
                    20,
                    torch.ones(1),
                ),
                "accepted",
            )

    def test_observed_zero_weight_delta_can_skip_impossible_quorum(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            syncer._lifecycle.on_hello(0)
            payload = torch.ones(1)

            syncer._on_fragment_delta(
                0,
                Header(
                    MsgType.FRAGMENT_DELTA,
                    learner_id=0,
                    fragment_id=0,
                    payload_numel=payload.numel(),
                    payload_dtype_code=dtype_code(payload.dtype),
                    tokens=0,
                    steps=1,
                ),
                payload,
            )
            syncer._maybe_commit(0)

        self.assertEqual(syncer._aggregators[0].round_id, 0)
        self.assertEqual(syncer._aggregators[0].round_committed_ids(), set())
        round_skipped = [
            fields for event, fields in event_log.events if event == "round_skipped"
        ][0]
        self.assertEqual(round_skipped["reason"], "quorum_impossible")
        self.assertEqual(round_skipped["K_observed"], 0)
        self.assertEqual(round_skipped["participants"], [])

    def test_round_deadline_skips_when_quorum_not_reached(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            cfg = dataclasses.replace(
                _make_config(pathlib.Path(d)),
                num_learners_M=2,
                quorum_K=2,
                heartbeat_interval_s=1.0,
                learner_timeout_s=3.0,
            )
            syncer = Syncer(
                config=cfg,
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1, 1: 2},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            syncer._lifecycle.on_hello(0)
            syncer._lifecycle.on_hello(1)
            orig_monotonic_now = syncer_mod.monotonic_now
            now = 0.0
            syncer_mod.monotonic_now = lambda: now
            try:
                syncer._aggregators[0].on_delta(0, 0, 100, 10, torch.ones(1))
                syncer._maybe_commit(0)
                self.assertFalse(
                    any(event == "round_skipped" for event, _ in event_log.events)
                )

                now = cfg.learner_timeout_s
                syncer._maybe_commit(0)
            finally:
                syncer_mod.monotonic_now = orig_monotonic_now

        self.assertEqual(syncer._aggregators[0].round_id, 0)
        round_skipped = [
            fields for event, fields in event_log.events if event == "round_skipped"
        ][0]
        self.assertEqual(round_skipped["reason"], "round_deadline")
        self.assertEqual(round_skipped["participants"], [0])
        self.assertEqual(round_skipped["missing_participants"], [1])

    def test_skip_round_fields_are_validated(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=_FakeEventLog(),
            )

            for field_name, kwargs in (
                ("fragment_id", {"fid": True, "reason": "quorum_impossible"}),
                ("reason", {"fid": 0, "reason": 1}),
            ):
                with self.assertRaisesRegex(TypeError, field_name):
                    syncer._skip_round(**kwargs)
            for field_name, kwargs in (
                ("fragment_id", {"fid": 1, "reason": "quorum_impossible"}),
                ("reason", {"fid": 0, "reason": ""}),
                ("reason", {"fid": 0, "reason": " quorum_impossible"}),
            ):
                with self.assertRaisesRegex(ValueError, field_name):
                    syncer._skip_round(**kwargs)

    def test_zero_grace_quorum_commits_immediately(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            syncer._broadcast_theta = lambda fid, round_id, theta, timeout_s=None: [0]
            syncer._aggregators[0].on_delta(0, 0, 100, 10, torch.ones(1))

            syncer._maybe_commit(0)

        self.assertEqual(syncer._aggregators[0].round_id, 1)
        quorum_reached = [
            fields for event, fields in event_log.events if event == "quorum_reached"
        ][0]
        self.assertEqual(quorum_reached["committed"], [0])
        self.assertEqual(quorum_reached["participants"], [0])
        self.assertEqual(quorum_reached["K_observed"], 1)

    def test_reached_quorum_commits_when_participants_die_during_grace(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = dataclasses.replace(
                _make_config(pathlib.Path(d)),
                num_learners_M=3,
                quorum_K=2,
                max_grace_window_s=10.0,
            )
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=cfg,
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1, 1: 2, 2: 3},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            syncer._broadcast_theta = lambda fid, round_id, theta, timeout_s=None: [0]
            for learner_id in range(3):
                syncer._lifecycle.on_hello(learner_id)
                syncer._lifecycle.on_heartbeat(learner_id, 0, 0, 1)
                syncer._step_ewma.observe(learner_id, 0.0, 1)
                syncer._step_ewma.observe(learner_id, 1.0, 2)
            syncer._aggregators[0].on_delta(0, 0, 100, 10, torch.ones(1))
            syncer._aggregators[0].on_delta(1, 0, 100, 10, torch.ones(1))
            syncer._maybe_commit(0)
            self.assertEqual(syncer._aggregators[0].round_id, 0)

            syncer._lifecycle.force_dead(1)
            syncer._lifecycle.force_dead(2)
            syncer._maybe_commit(0)

        self.assertEqual(syncer._aggregators[0].round_id, 1)
        self.assertFalse(
            any(event == "round_skipped" for event, _fields in event_log.events)
        )
        round_commit = [
            fields for event, fields in event_log.events if event == "round_commit"
        ][0]
        self.assertEqual(round_commit["participants"], [0, 1])

    def test_all_alive_learners_commit_before_grace_deadline(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = dataclasses.replace(
                _make_config(pathlib.Path(d)),
                num_learners_M=2,
                quorum_K=1,
                max_grace_window_s=10.0,
            )
            syncer = Syncer(
                config=cfg,
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1, 1: 2},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
            )
            syncer._broadcast_theta = lambda fid, round_id, theta, timeout_s=None: [
                0,
                1,
            ]
            syncer._lifecycle.on_hello(0)
            syncer._lifecycle.on_hello(1)
            syncer._lifecycle.on_heartbeat(0, 0, 0, 1)
            syncer._lifecycle.on_heartbeat(1, 0, 0, 1)
            syncer._step_ewma.observe(0, 0.0, 1)
            syncer._step_ewma.observe(0, 1.0, 2)
            syncer._step_ewma.observe(1, 0.0, 1)
            syncer._step_ewma.observe(1, 1.0, 2)

            syncer._aggregators[0].on_delta(0, 0, 100, 10, torch.ones(1))
            syncer._maybe_commit(0)
            self.assertEqual(syncer._aggregators[0].round_id, 0)

            syncer._aggregators[0].on_delta(1, 0, 100, 10, torch.ones(1))
            syncer._maybe_commit(0)

        self.assertEqual(syncer._aggregators[0].round_id, 1)

    def test_periodic_resync_runs_on_configured_round(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = dataclasses.replace(
                _make_config(pathlib.Path(d)),
                periodic_resync_interval_rounds=1,
            )
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=cfg,
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            syncer._lifecycle.on_hello(0)
            syncer._lifecycle.on_heartbeat(0, 0, 100, 10)
            syncer._broadcast_theta = lambda fid, round_id, theta, timeout_s=None: [0]
            resynced: list[int] = []

            def resync_learner(learner_id: int) -> bool:
                resynced.append(learner_id)
                return True

            syncer._resync_learner = resync_learner
            syncer._aggregators[0].on_delta(0, 0, 100, 10, torch.ones(1))

            syncer._do_commit(0)

        self.assertEqual(resynced, [0])
        self.assertIn(
            (
                "periodic_resync",
                {
                    "round_id": 1,
                    "targets": [0],
                    "succeeded": [0],
                    "failed": [],
                },
            ),
            event_log.events,
        )

    def test_periodic_resync_rejects_invalid_round_id(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=_FakeEventLog(),
            )

            with self.assertRaisesRegex(TypeError, "next_round_id"):
                syncer._maybe_periodic_resync(True)
            with self.assertRaisesRegex(ValueError, "next_round_id"):
                syncer._maybe_periodic_resync(-1)

    def test_periodic_resync_failure_does_not_advance_marker(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = dataclasses.replace(
                _make_config(pathlib.Path(d)),
                periodic_resync_interval_rounds=1,
            )
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=cfg,
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            syncer._lifecycle.on_hello(0)
            syncer._lifecycle.on_heartbeat(0, 0, 100, 10)
            syncer._step_ewma.observe(0, 0.0, 1)
            syncer._step_ewma.observe(0, 1.0, 2)
            killed: list[tuple[int, str]] = []
            syncer._send_kill = lambda lid, reason: killed.append((lid, reason))
            syncer._resync_learner = lambda learner_id: False

            syncer._maybe_periodic_resync(1)

        self.assertEqual(syncer._last_periodic_resync_round, 0)
        self.assertEqual(syncer._lifecycle.state(0), LearnerState.DEAD)
        self.assertEqual(killed, [(0, "resync_failed")])
        self.assertIsNone(syncer._step_ewma.median({0}))
        self.assertIn(
            (
                "periodic_resync",
                {
                    "round_id": 1,
                    "targets": [0],
                    "succeeded": [],
                    "failed": [0],
                },
            ),
            event_log.events,
        )
        self.assertIn(
            (
                "learner_state_change",
                {"learner_id": 0, "old": "ALIVE", "new": "DEAD"},
            ),
            event_log.events,
        )

    def test_resync_timeout_marks_learner_suspect(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            syncer._lifecycle.on_hello(0)
            syncer._lifecycle.on_heartbeat(0, 0, 100, 10)
            orig_send_msg = syncer_mod.send_msg

            def fake_send_msg(*args, **kwargs) -> None:
                raise LearnerCommTimeout("timed out waiting for resync")

            syncer_mod.send_msg = fake_send_msg
            try:
                syncer._resync_learner(0)
            finally:
                syncer_mod.send_msg = orig_send_msg

        self.assertEqual(syncer._lifecycle.state(0), LearnerState.SUSPECT)
        self.assertIn(
            (
                "learner_state_change",
                {"learner_id": 0, "old": "ALIVE", "new": "SUSPECT"},
            ),
            event_log.events,
        )
        self.assertEqual(event_log.events[-1][0], "resync_failed")

    def test_resync_rejects_invalid_encoded_payload(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
                codec=_EncodeCodec("not a tensor"),
            )

            self.assertFalse(syncer._resync_learner(0))

        self.assertEqual(event_log.events[-1][0], "resync_failed")
        self.assertEqual(event_log.events[-1][1]["learner_id"], 0)
        self.assertEqual(event_log.events[-1][1]["fragment_id"], 0)
        self.assertIn("encoded", event_log.events[-1][1]["error"])

    def test_resync_holds_broadcasts_for_target_learner(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = dataclasses.replace(
                _make_config(pathlib.Path(d)),
                num_learners_M=2,
            )
            syncer = Syncer(
                config=cfg,
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1, 1: 2},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=_FakeEventLog(),
            )
            syncer._lifecycle.on_hello(0)
            syncer._lifecycle.on_hello(1)
            syncer._send_broadcast = lambda *args, **kwargs: None
            broadcast_targets_during_resync: list[list[int]] = []
            orig_send_msg = syncer_mod.send_msg

            def fake_send_msg(_pg, _rank, _header, _payload, **_kwargs) -> None:
                broadcast_targets_during_resync.append(
                    syncer._broadcast_theta(0, 0, torch.ones(1))
                )

            syncer_mod.send_msg = fake_send_msg
            try:
                self.assertTrue(syncer._resync_learner(1))
            finally:
                syncer_mod.send_msg = orig_send_msg

            targets_after_resync = syncer._broadcast_theta(0, 0, torch.ones(1))

        self.assertEqual(broadcast_targets_during_resync, [[0]])
        self.assertEqual(targets_after_resync, [0, 1])

    def test_resync_uses_atomic_theta_round_snapshot(self) -> None:
        class FakeAggregator:
            def snapshot_global(self) -> torch.Tensor:
                raise AssertionError("non-atomic resync snapshot")

            @property
            def round_id(self) -> int:
                raise AssertionError("non-atomic resync round")

            def snapshot_global_with_round(self) -> tuple[torch.Tensor, int]:
                return torch.tensor([3.0]), 7

        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )
            syncer._aggregators[0] = FakeAggregator()
            sent: list[tuple[Header, torch.Tensor | None]] = []
            orig_send_msg = syncer_mod.send_msg

            def fake_send_msg(_pg, _rank, header, payload, **kwargs) -> None:
                sent.append((header, payload))

            syncer_mod.send_msg = fake_send_msg
            try:
                self.assertTrue(syncer._resync_learner(0))
            finally:
                syncer_mod.send_msg = orig_send_msg

        header, payload = sent[0]
        self.assertEqual(header.msg_type, MsgType.RESYNC)
        self.assertEqual(header.round, 7)
        self.assertEqual(header.fragment_id, 0)
        self.assertEqual(payload, torch.tensor([3.0]))
        self.assertIn(
            (
                "resync_sent",
                {
                    "learner_id": 0,
                    "fragment_id": 0,
                    "round_id": 7,
                    "numel": 1,
                    "encoded_numel": 1,
                },
            ),
            event_log.events,
        )

    def test_resync_unknown_learner_is_logged(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )

            self.assertFalse(syncer._resync_learner(7))

        self.assertEqual(event_log.events[-1][0], "resync_failed")
        self.assertEqual(event_log.events[-1][1]["learner_id"], 7)
        self.assertIsNone(event_log.events[-1][1]["fragment_id"])
        self.assertIn("unknown learner_id", event_log.events[-1][1]["error"])

    def test_resync_rejects_invalid_learner_id(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            event_log = _FakeEventLog()
            syncer = Syncer(
                config=_make_config(pathlib.Path(d)),
                learner_sync_pg=None,
                syncer_rank=0,
                learner_ranks={0: 1},
                fragment_specs={0: FragmentSpec(0, 1, torch.float32, 1)},
                initial_global_theta={0: torch.zeros(1)},
                event_log=event_log,
            )

            with self.assertRaisesRegex(TypeError, "learner_id"):
                syncer._resync_learner(True)
            with self.assertRaisesRegex(ValueError, "learner_id"):
                syncer._resync_learner(-1)

        self.assertEqual(event_log.events, [])


if __name__ == "__main__":
    run_tests()
