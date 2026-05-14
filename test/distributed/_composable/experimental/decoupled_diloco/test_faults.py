"""Tests for the lifecycle FSM."""

from __future__ import annotations

import dataclasses

from torch.distributed._composable.experimental.decoupled_diloco.faults import (
    LearnerStatus,
    LearnerState,
    LifecycleTracker,
)
from torch.testing._internal.common_utils import TestCase, run_tests


class FakeClock:
    def __init__(self, t: float = 0.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


class TestLifecycle(TestCase):
    def _new(
        self,
        clock: FakeClock,
        hb: float = 2.0,
        timeout: float = 6.0,
        num: int = 3,
    ) -> LifecycleTracker:
        return LifecycleTracker(
            num_learners=num,
            heartbeat_interval_s=hb,
            learner_timeout_s=timeout,
            now_fn=clock,
        )

    def test_starts_dead(self) -> None:
        clk = FakeClock()
        lc = self._new(clk)
        for i in range(3):
            self.assertEqual(lc.state(i), LearnerState.DEAD)

    def test_num_learners_must_be_positive(self) -> None:
        with self.assertRaisesRegex(ValueError, "num_learners"):
            self._new(FakeClock(), num=0)

    def test_num_learners_must_be_int(self) -> None:
        for num_learners in (True, 1.5, "1"):
            with self.assertRaisesRegex(TypeError, "num_learners"):
                self._new(FakeClock(), num=num_learners)

    def test_timing_config_validation(self) -> None:
        for field_name, kwargs in (
            ("heartbeat_interval_s", {"hb": True}),
            ("heartbeat_interval_s", {"hb": "1.0"}),
            ("learner_timeout_s", {"timeout": True}),
            ("learner_timeout_s", {"timeout": "6.0"}),
        ):
            with self.assertRaisesRegex(TypeError, field_name):
                self._new(FakeClock(), **kwargs)
        with self.assertRaisesRegex(ValueError, "heartbeat_interval_s"):
            self._new(FakeClock(), hb=0.0)
        with self.assertRaisesRegex(ValueError, "learner_timeout_s"):
            self._new(FakeClock(), hb=1.0, timeout=float("nan"))
        with self.assertRaisesRegex(ValueError, "learner_timeout_s"):
            self._new(FakeClock(), hb=2.0, timeout=2.0)

    def test_clock_validation(self) -> None:
        with self.assertRaisesRegex(TypeError, "now_fn"):
            LifecycleTracker(
                num_learners=1,
                heartbeat_interval_s=1.0,
                learner_timeout_s=2.0,
                now_fn=object(),
            )
        for now_fn in (lambda: True, lambda: "0.0"):
            with self.assertRaisesRegex(TypeError, "now_fn result"):
                LifecycleTracker(
                    num_learners=1,
                    heartbeat_interval_s=1.0,
                    learner_timeout_s=2.0,
                    now_fn=now_fn,
                )
        for now_fn in (lambda: float("inf"), lambda: -1.0):
            with self.assertRaisesRegex(ValueError, "now_fn result"):
                LifecycleTracker(
                    num_learners=1,
                    heartbeat_interval_s=1.0,
                    learner_timeout_s=2.0,
                    now_fn=now_fn,
                )

    def test_unknown_learner_id_raises(self) -> None:
        lc = self._new(FakeClock(), num=1)
        with self.assertRaisesRegex(ValueError, "unknown learner_id"):
            lc.state(1)
        with self.assertRaisesRegex(ValueError, "unknown learner_id"):
            lc.on_hello(-1)

    def test_learner_id_must_be_int(self) -> None:
        lc = self._new(FakeClock(), num=2)
        for learner_id in (True, "0"):
            with self.assertRaisesRegex(TypeError, "learner_id"):
                lc.state(learner_id)
            with self.assertRaisesRegex(TypeError, "learner_id"):
                lc.on_hello(learner_id)
            with self.assertRaisesRegex(TypeError, "learner_id"):
                lc.on_heartbeat(learner_id, round_=0, tokens=0, steps=0)

    def test_hello_revives(self) -> None:
        clk = FakeClock()
        lc = self._new(clk)
        was_dead = lc.on_hello(0)
        self.assertTrue(was_dead)
        self.assertEqual(lc.state(0), LearnerState.ALIVE)
        # Second hello returns False (was already alive).
        self.assertFalse(lc.on_hello(0))

    def test_hello_resets_stale_heartbeat_counters(self) -> None:
        clk = FakeClock()
        lc = self._new(clk)
        lc.on_hello(0)
        lc.on_heartbeat(0, round_=5, tokens=100, steps=10)
        lc.force_dead(0)

        lc.on_hello(0)

        status = lc.snapshot()[0]
        self.assertEqual(status.last_round, 0)
        self.assertEqual(status.last_tokens, 0)
        self.assertEqual(status.last_steps, 0)

    def test_heartbeat_alive(self) -> None:
        clk = FakeClock()
        lc = self._new(clk)
        lc.on_hello(0)
        lc.on_heartbeat(0, round_=5, tokens=100, steps=10)
        self.assertEqual(lc.state(0), LearnerState.ALIVE)

    def test_heartbeat_does_not_revive_dead_learner(self) -> None:
        clk = FakeClock()
        lc = self._new(clk)

        self.assertIsNone(lc.on_heartbeat(0, round_=5, tokens=100, steps=10))

        self.assertEqual(lc.state(0), LearnerState.DEAD)
        status = lc.snapshot()[0]
        self.assertEqual(status.last_round, 0)
        self.assertEqual(status.last_tokens, 0)
        self.assertEqual(status.last_steps, 0)
        self.assertTrue(lc.on_hello(0))
        self.assertEqual(lc.state(0), LearnerState.ALIVE)

    def test_negative_heartbeat_counters_raise(self) -> None:
        lc = self._new(FakeClock())
        with self.assertRaisesRegex(ValueError, "tokens"):
            lc.on_heartbeat(0, round_=0, tokens=-1, steps=0)

    def test_heartbeat_counters_must_be_int(self) -> None:
        lc = self._new(FakeClock())
        for field_name, kwargs in (
            ("round", {"round_": True, "tokens": 0, "steps": 0}),
            ("round", {"round_": 1.5, "tokens": 0, "steps": 0}),
            ("tokens", {"round_": 0, "tokens": True, "steps": 0}),
            ("tokens", {"round_": 0, "tokens": 1.5, "steps": 0}),
            ("steps", {"round_": 0, "tokens": 0, "steps": True}),
            ("steps", {"round_": 0, "tokens": 0, "steps": 1.5}),
        ):
            with self.assertRaisesRegex(TypeError, field_name):
                lc.on_heartbeat(0, **kwargs)

    def test_suspect_then_dead(self) -> None:
        clk = FakeClock()
        lc = self._new(clk, hb=2.0, timeout=6.0)
        lc.on_hello(0)
        lc.on_heartbeat(0, 1, 1, 1)
        clk.advance(7.0)  # > timeout, < timeout+hb
        transitions = lc.tick()
        self.assertEqual(transitions, [(0, LearnerState.ALIVE,
                                        LearnerState.SUSPECT)])
        clk.advance(3.0)  # now > timeout + hb
        transitions = lc.tick()
        self.assertEqual(transitions, [(0, LearnerState.SUSPECT,
                                        LearnerState.DEAD)])
        # Idempotent.
        self.assertEqual(lc.tick(), [])

    def test_alive_ids(self) -> None:
        clk = FakeClock()
        lc = self._new(clk)
        lc.on_hello(0)
        lc.on_hello(1)
        lc.on_heartbeat(0, 1, 1, 1)
        lc.on_heartbeat(1, 1, 1, 1)
        self.assertEqual(lc.alive_ids(), {0, 1})

    def test_participating_ids_includes_suspect(self) -> None:
        clk = FakeClock()
        lc = self._new(clk, hb=2.0, timeout=6.0)
        lc.on_hello(0)
        lc.on_heartbeat(0, 1, 1, 1)
        clk.advance(7.0)
        lc.tick()
        self.assertEqual(lc.state(0), LearnerState.SUSPECT)
        self.assertIn(0, lc.participating_ids())
        self.assertNotIn(0, lc.alive_ids())

    def test_goodbye(self) -> None:
        clk = FakeClock()
        lc = self._new(clk)
        lc.on_hello(0)
        lc.on_heartbeat(0, 1, 1, 1)
        self.assertEqual(
            lc.on_goodbye(0), (LearnerState.ALIVE, LearnerState.DEAD)
        )
        self.assertEqual(lc.state(0), LearnerState.DEAD)
        self.assertIsNone(lc.on_goodbye(0))

    def test_force_dead(self) -> None:
        clk = FakeClock()
        lc = self._new(clk)
        lc.on_hello(0)
        lc.on_heartbeat(0, 1, 1, 1)
        self.assertEqual(
            lc.force_dead(0), (LearnerState.ALIVE, LearnerState.DEAD)
        )
        self.assertEqual(lc.state(0), LearnerState.DEAD)
        self.assertIsNone(lc.force_dead(0))

    def test_force_suspect(self) -> None:
        clk = FakeClock()
        lc = self._new(clk)
        lc.on_hello(0)
        lc.on_heartbeat(0, 1, 1, 1)
        self.assertEqual(
            lc.force_suspect(0), (LearnerState.ALIVE, LearnerState.SUSPECT)
        )
        self.assertEqual(lc.state(0), LearnerState.SUSPECT)
        self.assertIsNone(lc.force_suspect(0))

    def test_suspect_heartbeat_returns_recovery_transition(self) -> None:
        clk = FakeClock()
        lc = self._new(clk)
        lc.on_hello(0)
        lc.on_heartbeat(0, 1, 1, 1)
        lc.force_suspect(0)

        self.assertEqual(
            lc.on_heartbeat(0, 2, 200, 20),
            (LearnerState.SUSPECT, LearnerState.ALIVE),
        )
        self.assertEqual(lc.state(0), LearnerState.ALIVE)

    def test_snapshot_restore(self) -> None:
        clk = FakeClock()
        lc = self._new(clk)
        lc.on_hello(0)
        lc.on_heartbeat(0, 5, 100, 10)
        snapshot = lc.snapshot()

        restored = self._new(clk)
        restored.load_snapshot(snapshot)
        self.assertEqual(restored.state(0), LearnerState.ALIVE)
        self.assertEqual(restored.alive_ids(), {0})

    def test_snapshot_restore_rejects_negative_counters(self) -> None:
        lc = self._new(FakeClock(), num=1)
        snapshot = {
            0: LearnerStatus(
                learner_id=0,
                state=LearnerState.ALIVE,
                last_heartbeat=0.0,
                last_round=-1,
            )
        }

        with self.assertRaisesRegex(ValueError, "round"):
            lc.load_snapshot(snapshot)

    def test_snapshot_restore_rejects_non_int_counters(self) -> None:
        lc = self._new(FakeClock(), num=1)
        snapshot = {
            0: dataclasses.replace(
                lc.snapshot()[0],
                last_tokens=True,
            )
        }

        with self.assertRaisesRegex(TypeError, "last_tokens"):
            lc.load_snapshot(snapshot)

    def test_snapshot_restore_rejects_non_int_learner_ids(self) -> None:
        lc = self._new(FakeClock(), num=2)
        snapshot = lc.snapshot()
        snapshot[True] = snapshot.pop(1)

        with self.assertRaisesRegex(TypeError, "learner_id"):
            lc.load_snapshot(snapshot)

    def test_snapshot_restore_rejects_non_dict_snapshot(self) -> None:
        lc = self._new(FakeClock(), num=1)

        with self.assertRaisesRegex(TypeError, "snapshot"):
            lc.load_snapshot([lc.snapshot()[0]])

    def test_snapshot_restore_rejects_bad_heartbeat_timestamp(self) -> None:
        lc = self._new(FakeClock(), num=1)
        snapshot = {
            0: LearnerStatus(
                learner_id=0,
                state=LearnerState.ALIVE,
                last_heartbeat=float("inf"),
            )
        }

        with self.assertRaisesRegex(ValueError, "last_heartbeat"):
            lc.load_snapshot(snapshot)

    def test_snapshot_restore_rejects_non_real_heartbeat_timestamp(self) -> None:
        lc = self._new(FakeClock(), num=1)
        for last_heartbeat in (True, "0.0"):
            snapshot = {
                0: dataclasses.replace(
                    lc.snapshot()[0],
                    last_heartbeat=last_heartbeat,
                )
            }

            with self.assertRaisesRegex(TypeError, "last_heartbeat"):
                lc.load_snapshot(snapshot)

    def test_snapshot_restore_rejects_bad_state_type(self) -> None:
        lc = self._new(FakeClock(), num=1)
        snapshot = {
            0: dataclasses.replace(
                lc.snapshot()[0],
                state="ALIVE",
            )
        }

        with self.assertRaisesRegex(TypeError, "LearnerState"):
            lc.load_snapshot(snapshot)


if __name__ == "__main__":
    run_tests()
