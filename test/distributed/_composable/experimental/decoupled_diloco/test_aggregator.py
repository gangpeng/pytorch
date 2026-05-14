"""Tests for FragmentAggregator state machine (no real network)."""

from __future__ import annotations

import dataclasses
import math
import pathlib
import tempfile

import torch

from torch.distributed._composable.experimental.decoupled_diloco.config import (
    DilocoConfig,
    FragmentConfig,
)
from torch.distributed._composable.experimental.decoupled_diloco.syncer import (
    AggregatorState,
    FragmentAggregator,
    FragmentSpec,
    Syncer,
)
from torch.testing._internal.common_utils import TestCase, run_tests


def _make_config(use_rda: bool = False, use_nesterov: bool = True) -> DilocoConfig:
    with tempfile.TemporaryDirectory() as d:
        cfg = DilocoConfig(
            num_learners_M=3,
            quorum_K=2,
            max_grace_window_s=1.0,
            outer_lr=0.5,
            outer_momentum=0.9,
            use_rda=use_rda,
            use_nesterov=use_nesterov,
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
            checkpoint_dir=pathlib.Path(d),
            event_log_dir=pathlib.Path(d),
        )
    return cfg


class _FakeEventLog:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, object]]] = []

    def log(self, event: str, **kwargs: object) -> None:
        self.events.append((event, kwargs))

    def close(self) -> None:
        pass


class TestFragmentAggregator(TestCase):
    def _new(self, cfg: DilocoConfig | None = None) -> FragmentAggregator:
        cfg = cfg or _make_config()
        spec = FragmentSpec(
            fragment_id=0,
            numel=4,
            dtype=torch.float32,
            overlap_tau=1,
        )
        theta = torch.zeros(4)
        return FragmentAggregator(spec, theta, cfg, torch.device("cpu"))

    def test_fragment_spec_validation(self) -> None:
        with self.assertRaisesRegex(ValueError, "fragment_id"):
            FragmentSpec(-1, 1, torch.float32, 1)
        with self.assertRaisesRegex(ValueError, "numel"):
            FragmentSpec(0, 0, torch.float32, 1)
        with self.assertRaisesRegex(ValueError, "overlap_tau"):
            FragmentSpec(0, 1, torch.float32, 0)

    def test_fragment_spec_rejects_non_int_fields(self) -> None:
        for field_name, args in (
            ("fragment_id", (True, 1, torch.float32, 1)),
            ("fragment_id", ("0", 1, torch.float32, 1)),
            ("numel", (0, True, torch.float32, 1)),
            ("numel", (0, "1", torch.float32, 1)),
            ("overlap_tau", (0, 1, torch.float32, True)),
            ("overlap_tau", (0, 1, torch.float32, "1")),
        ):
            with self.assertRaisesRegex(TypeError, field_name):
                FragmentSpec(*args)

    def test_initial_state_collecting(self) -> None:
        agg = self._new()
        state, rid, count, deadline = agg.round_state()
        self.assertEqual(state, AggregatorState.COLLECTING)
        self.assertEqual(rid, 0)
        self.assertEqual(count, 0)
        self.assertIsNone(deadline)

    def test_initial_global_must_be_finite(self) -> None:
        cfg = _make_config()
        spec = FragmentSpec(0, 1, torch.float32, 1)
        with self.assertRaisesRegex(ValueError, "global_theta"):
            FragmentAggregator(
                spec,
                torch.tensor([float("nan")]),
                cfg,
                torch.device("cpu"),
            )

    def test_initial_global_dtype_must_match_fragment(self) -> None:
        cfg = _make_config()
        spec = FragmentSpec(0, 1, torch.float32, 1)
        with self.assertRaisesRegex(ValueError, "global_theta dtype"):
            FragmentAggregator(
                spec,
                torch.zeros(1, dtype=torch.float64),
                cfg,
                torch.device("cpu"),
            )

    def test_restore_global_must_be_finite(self) -> None:
        agg = self._new()
        with self.assertRaisesRegex(ValueError, "global_theta"):
            agg.restore_global(torch.full((4,), float("inf")))

    def test_restore_global_validates_payload(self) -> None:
        agg = self._new()
        with self.assertRaisesRegex(TypeError, "global_theta"):
            agg.restore_global("not a tensor")
        with self.assertRaisesRegex(ValueError, "1D"):
            agg.restore_global(torch.ones(2, 2))
        with self.assertRaisesRegex(ValueError, "global_theta dtype"):
            agg.restore_global(torch.ones(4, dtype=torch.float64))

    def test_accept_delta(self) -> None:
        agg = self._new()
        status = agg.on_delta(
            learner_id=0, round_id=0, tokens=100, steps=10,
            payload=torch.ones(4),
        )
        self.assertEqual(status, "accepted")
        self.assertEqual(agg.round_weights(), {0: 1000.0})

    def test_duplicate_rejected(self) -> None:
        agg = self._new()
        agg.on_delta(0, 0, 100, 10, torch.ones(4))
        status = agg.on_delta(0, 0, 100, 10, torch.ones(4))
        self.assertEqual(status, "duplicate")

    def test_stale_and_future_rejected(self) -> None:
        agg = self._new()
        agg.on_delta(0, 0, 100, 10, torch.ones(4))
        agg.commit_and_advance()
        self.assertEqual(
            agg.on_delta(0, 0, 100, 10, torch.ones(4)), "stale"
        )
        self.assertEqual(
            agg.on_delta(0, 5, 100, 10, torch.ones(4)), "future"
        )

    def test_on_delta_rejects_invalid_ids(self) -> None:
        agg = self._new()
        for field_name, kwargs in (
            ("learner_id", {"learner_id": True, "round_id": 0}),
            ("learner_id", {"learner_id": "0", "round_id": 0}),
            ("round_id", {"learner_id": 0, "round_id": True}),
            ("round_id", {"learner_id": 0, "round_id": "0"}),
        ):
            with self.assertRaisesRegex(TypeError, field_name):
                agg.on_delta(tokens=100, steps=10, payload=torch.ones(4), **kwargs)
        with self.assertRaisesRegex(ValueError, "learner_id"):
            agg.on_delta(-1, 0, 100, 10, torch.ones(4))
        with self.assertRaisesRegex(ValueError, "round_id"):
            agg.on_delta(0, -1, 100, 10, torch.ones(4))

    def test_zero_weight_rejected(self) -> None:
        agg = self._new()
        # tokens=0 -> weight 0
        self.assertEqual(
            agg.on_delta(0, 0, 0, 10, torch.ones(4)), "zero_weight"
        )

    def test_quorum_reached(self) -> None:
        agg = self._new()
        agg.on_delta(0, 0, 100, 10, torch.ones(4))
        self.assertFalse(agg.maybe_quorum_reached(2))
        agg.on_delta(1, 0, 100, 10, torch.ones(4))
        self.assertTrue(agg.maybe_quorum_reached(2))
        # Already reached -> next call returns False.
        self.assertFalse(agg.maybe_quorum_reached(2))

    def test_quorum_threshold_must_be_positive_int(self) -> None:
        agg = self._new()
        for quorum_k in (True, 1.5, "1"):
            with self.assertRaisesRegex(TypeError, "quorum_k"):
                agg.maybe_quorum_reached(quorum_k)
        with self.assertRaisesRegex(ValueError, "quorum_k"):
            agg.maybe_quorum_reached(0)

    def test_grace_deadline_fields_must_be_finite_real(self) -> None:
        agg = self._new()
        for field_name, args in (
            ("deadline_monotonic", (True, 0.0)),
            ("deadline_monotonic", ("1.0", 0.0)),
            ("grace_s", (1.0, True)),
            ("grace_s", (1.0, "0.0")),
        ):
            with self.assertRaisesRegex(TypeError, field_name):
                agg.set_grace_deadline(*args)
        with self.assertRaisesRegex(ValueError, "deadline_monotonic"):
            agg.set_grace_deadline(math.inf, 0.0)
        with self.assertRaisesRegex(ValueError, "grace_s"):
            agg.set_grace_deadline(1.0, -1.0)

    def test_commit_applies_outer_step(self) -> None:
        cfg = _make_config(use_rda=False, use_nesterov=False)
        spec = FragmentSpec(0, 4, torch.float32, 1)
        theta = torch.zeros(4)
        agg = FragmentAggregator(spec, theta, cfg, torch.device("cpu"))
        # Two identical deltas of 1.0 with equal weights.
        agg.on_delta(0, 0, 100, 10, torch.ones(4))
        agg.on_delta(1, 0, 100, 10, torch.ones(4))
        new_theta, rid, count, ids = agg.commit_and_advance()
        # With momentum=0.9 starting at 0, no Nesterov:
        # v = 0.9*0 + 1 = 1; step = v = 1; theta -= 0.5 * 1 = -0.5
        self.assertEqual(new_theta.tolist(), [-0.5] * 4)
        self.assertEqual(rid, 0)
        self.assertEqual(count, 2)
        self.assertEqual(ids, [0, 1])
        # State advanced.
        state, new_rid, new_count, _ = agg.round_state()
        self.assertEqual(state, AggregatorState.COLLECTING)
        self.assertEqual(new_rid, 1)
        self.assertEqual(new_count, 0)

    def test_commit_with_nesterov(self) -> None:
        cfg = _make_config(use_rda=False, use_nesterov=True)
        spec = FragmentSpec(0, 2, torch.float32, 1)
        theta = torch.zeros(2)
        agg = FragmentAggregator(spec, theta, cfg, torch.device("cpu"))
        agg.on_delta(0, 0, 100, 10, torch.ones(2))
        agg.on_delta(1, 0, 100, 10, torch.ones(2))
        new_theta, _, _, _ = agg.commit_and_advance()
        # Nesterov: v=1; step = mu*v + grad = 1.9; theta -= 0.5 * 1.9.
        self.assertEqual(new_theta.tolist(), [-0.95, -0.95])

    def test_commit_logs_round_postmortem_fields(self) -> None:
        cfg = _make_config(use_rda=False, use_nesterov=False)
        event_log = _FakeEventLog()
        agg = FragmentAggregator(
            FragmentSpec(0, 2, torch.float32, 1),
            torch.zeros(2),
            cfg,
            torch.device("cpu"),
            event_log=event_log,
        )
        agg.set_grace_deadline(100.0, 0.25)
        agg.on_delta(0, 0, 100, 10, torch.ones(2))
        agg.on_delta(1, 0, 20, 5, torch.ones(2))

        agg.commit_and_advance()

        event, fields = event_log.events[-1]
        self.assertEqual(event, "fragment_round")
        self.assertEqual(fields["outcome"], "committed")
        self.assertEqual(fields["participants"], [0, 1])
        self.assertEqual(fields["K_observed"], 2)
        self.assertEqual(fields["weights"], {0: 1000.0, 1: 80.0})
        self.assertEqual(fields["grace_used_s"], 0.25)
        self.assertGreaterEqual(fields["sync_time_s"], 0.0)

    def test_nesterov_preserves_momentum_buffer(self) -> None:
        cfg = _make_config(use_rda=False, use_nesterov=True)
        spec = FragmentSpec(0, 1, torch.float32, 1)
        theta = torch.zeros(1)
        agg = FragmentAggregator(spec, theta, cfg, torch.device("cpu"))
        agg.on_delta(0, 0, 100, 10, torch.ones(1))
        agg.commit_and_advance()

        agg.on_delta(0, 1, 100, 10, torch.ones(1))
        new_theta, _, _, _ = agg.commit_and_advance()

        # Round 0: v=1, step=1.9, theta=-0.95.
        # Round 1 must use preserved v=1: v=1.9, step=2.71,
        # theta=-0.95 - 0.5*2.71 = -2.305.
        self.assertAlmostEqual(new_theta.item(), -2.305)

    def test_synchronous_weighted_mean_matches_reference_loop(self) -> None:
        cfg = dataclasses.replace(
            _make_config(use_rda=False, use_nesterov=False),
            quorum_K=3,
            outer_lr=0.25,
            outer_momentum=0.0,
        )
        agg = FragmentAggregator(
            FragmentSpec(0, 2, torch.float32, 1),
            torch.zeros(2),
            cfg,
            torch.device("cpu"),
        )
        rounds = (
            (
                (0, 100, 10, torch.tensor([1.0, 2.0])),
                (1, 200, 20, torch.tensor([3.0, 0.0])),
                (2, 50, 10, torch.tensor([-1.0, 4.0])),
            ),
            (
                (0, 120, 12, torch.tensor([0.5, 1.0])),
                (1, 180, 18, torch.tensor([2.0, -1.0])),
                (2, 60, 10, torch.tensor([1.0, 3.0])),
            ),
        )
        expected = torch.zeros(2)

        for round_id, contributions in enumerate(rounds):
            weighted_sum = torch.zeros(2)
            weight_sum = 0.0
            for learner_id, tokens, steps, delta in contributions:
                self.assertEqual(
                    agg.on_delta(learner_id, round_id, tokens, steps, delta),
                    "accepted",
                )
                weight = float(tokens) * (float(tokens) / float(steps))
                weighted_sum.add_(delta, alpha=weight)
                weight_sum += weight
            expected.add_(weighted_sum / weight_sum, alpha=-cfg.outer_lr)
            actual, _, count, ids = agg.commit_and_advance()

            self.assertEqual(count, 3)
            self.assertEqual(ids, [0, 1, 2])
            self.assertTrue(torch.allclose(actual, expected, atol=1e-6))

    def test_commit_with_no_deltas_skips(self) -> None:
        agg = self._new()
        new_theta, rid, count, ids = agg.commit_and_advance()
        self.assertEqual(count, 0)
        self.assertEqual(ids, [])
        # theta unchanged.
        self.assertEqual(new_theta.tolist(), [0.0, 0.0, 0.0, 0.0])

    def test_skip_with_partial_deltas_does_not_apply_step(self) -> None:
        agg = self._new()
        agg.on_delta(0, 0, 100, 10, torch.ones(4))
        new_theta, rid, count, ids = agg.skip_and_advance()
        self.assertEqual(rid, 0)
        self.assertEqual(count, 1)
        self.assertEqual(ids, [0])
        self.assertEqual(new_theta.tolist(), [0.0, 0.0, 0.0, 0.0])
        self.assertEqual(agg.snapshot_global().tolist(), [0.0, 0.0, 0.0, 0.0])
        self.assertEqual(
            agg.on_delta(0, 1, 100, 10, torch.ones(4)), "accepted"
        )

    def test_skip_logs_fragment_round_once(self) -> None:
        event_log = _FakeEventLog()
        agg = FragmentAggregator(
            FragmentSpec(0, 2, torch.float32, 1),
            torch.zeros(2),
            _make_config(use_rda=False, use_nesterov=False),
            torch.device("cpu"),
            event_log=event_log,
        )
        agg.on_delta(0, 0, 100, 10, torch.ones(2))

        agg.skip_and_advance()

        skipped = [
            fields
            for event, fields in event_log.events
            if event == "fragment_round" and fields["outcome"] == "skipped"
        ]
        self.assertEqual(len(skipped), 1)
        self.assertEqual(skipped[0]["participants"], [0])

    def test_after_commit_round_advances(self) -> None:
        agg = self._new()
        agg.on_delta(0, 0, 100, 10, torch.ones(4))
        agg.commit_and_advance()
        # round 1 now accepts.
        self.assertEqual(
            agg.on_delta(0, 1, 100, 10, torch.ones(4)), "accepted"
        )
        self.assertEqual(
            agg.on_delta(0, 0, 100, 10, torch.ones(4)), "stale"
        )

    def test_wrong_numel(self) -> None:
        agg = self._new()
        with self.assertRaises(ValueError):
            agg.on_delta(0, 0, 100, 10, torch.ones(5))

    def test_on_delta_rejects_invalid_payloads(self) -> None:
        agg = self._new()
        with self.assertRaisesRegex(TypeError, "payload"):
            agg.on_delta(0, 0, 100, 10, "not a tensor")
        with self.assertRaisesRegex(ValueError, "1D"):
            agg.on_delta(0, 0, 100, 10, torch.ones(2, 2))
        with self.assertRaisesRegex(ValueError, "finite"):
            agg.on_delta(0, 0, 100, 10, torch.full((4,), math.inf))

    def test_restore_global(self) -> None:
        agg = self._new()
        agg.restore_global(torch.tensor([7.0, 7.0, 7.0, 7.0]))
        self.assertEqual(agg.snapshot_global().tolist(), [7.0] * 4)

    def test_load_state_dict_rejects_non_int_scalars(self) -> None:
        agg = self._new()
        state = agg.state_dict()

        for field_name, value in (
            ("fragment_id", True),
            ("fragment_id", "0"),
            ("round_id", True),
            ("round_id", "0"),
        ):
            bad_state = dict(state)
            bad_state[field_name] = value
            with self.assertRaisesRegex(TypeError, field_name):
                agg.load_state_dict(bad_state)

    def test_load_state_dict_rejects_non_dict_state(self) -> None:
        agg = self._new()

        with self.assertRaisesRegex(TypeError, "checkpoint fragment state"):
            agg.load_state_dict(["not", "a", "dict"])


class TestSyncerCheckpoint(TestCase):
    def _new(self) -> Syncer:
        cfg = _make_config()
        spec = FragmentSpec(0, 4, torch.float32, 1)
        return Syncer(
            config=cfg,
            learner_sync_pg=None,
            syncer_rank=0,
            learner_ranks={0: 1, 1: 2, 2: 3},
            fragment_specs={0: spec},
            initial_global_theta={0: torch.zeros(4)},
            device=torch.device("cpu"),
            event_log=_FakeEventLog(),
        )

    def test_load_state_dict_rejects_non_int_fragment_keys(self) -> None:
        syncer = self._new()
        try:
            state = syncer.state_dict()
            state["fragments"] = {"0": state["fragments"][0]}

            with self.assertRaisesRegex(TypeError, "fragment_id"):
                syncer.load_state_dict(state)
        finally:
            syncer._broadcast_pool.shutdown(wait=False, cancel_futures=True)

    def test_load_state_dict_rejects_non_int_periodic_resync_round(self) -> None:
        syncer = self._new()
        try:
            for value in (True, "0"):
                state = syncer.state_dict()
                state["last_periodic_resync_round"] = value
                with self.assertRaisesRegex(TypeError, "last_periodic"):
                    syncer.load_state_dict(state)
        finally:
            syncer._broadcast_pool.shutdown(wait=False, cancel_futures=True)

    def test_load_state_dict_rejects_non_real_sync_time_ewma(self) -> None:
        syncer = self._new()
        try:
            for value in (True, "0.0"):
                state = syncer.state_dict()
                state["sync_time_ewma"] = value
                with self.assertRaisesRegex(TypeError, "sync_time_ewma"):
                    syncer.load_state_dict(state)
        finally:
            syncer._broadcast_pool.shutdown(wait=False, cancel_futures=True)

    def test_skip_round_does_not_broadcast_unchanged_theta(self) -> None:
        syncer = self._new()

        def fail_broadcast(*args: object, **kwargs: object) -> list[int]:
            raise AssertionError("skipped rounds must not broadcast")

        try:
            syncer._broadcast_theta = fail_broadcast  # type: ignore[method-assign]
            agg = syncer._aggregators[0]
            agg.on_delta(0, 0, 100, 10, torch.ones(4))

            syncer._skip_round(0, "quorum_impossible")

            self.assertEqual(agg.round_id, 1)
            self.assertEqual(agg.snapshot_global().tolist(), [0.0] * 4)
            round_skipped = [
                fields
                for event, fields in syncer._evt.events
                if event == "round_skipped"
            ]
            self.assertEqual(len(round_skipped), 1)
            self.assertEqual(round_skipped[0]["targets"], [])
            self.assertEqual(round_skipped[0]["broadcast_time_s"], 0.0)
        finally:
            syncer._broadcast_pool.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    run_tests()
