"""Unit tests for quorum policy."""

from __future__ import annotations

import math

from torch.distributed._composable.experimental.decoupled_diloco.quorum import (
    StepTimeEWMA,
    SyncTimeEWMA,
    compute_grace_s,
)
from torch.testing._internal.common_utils import TestCase, run_tests


class TestStepTimeEWMA(TestCase):
    def test_first_observe_no_ewma(self) -> None:
        ewma = StepTimeEWMA()
        ewma.observe(0, 0.0, 1)
        self.assertIsNone(ewma.median({0}))

    def test_alpha_rejects_bool_and_non_real(self) -> None:
        for alpha in (True, "0.2"):
            with self.assertRaisesRegex(TypeError, "alpha"):
                StepTimeEWMA(alpha=alpha)

    def test_observation_rejects_bad_typed_fields(self) -> None:
        ewma = StepTimeEWMA()
        for field_name, args in (
            ("learner_id", (True, 0.0, 1)),
            ("learner_id", ("0", 0.0, 1)),
            ("monotonic_ts", (0, True, 1)),
            ("monotonic_ts", (0, "0.0", 1)),
            ("steps", (0, 0.0, True)),
            ("steps", (0, 0.0, "1")),
        ):
            with self.assertRaisesRegex(TypeError, field_name):
                ewma.observe(*args)

    def test_learner_ids_must_be_nonnegative(self) -> None:
        ewma = StepTimeEWMA()
        with self.assertRaisesRegex(ValueError, "learner_id"):
            ewma.observe(-1, 0.0, 1)
        with self.assertRaisesRegex(ValueError, "learner_id"):
            ewma.forget(-1)
        with self.assertRaisesRegex(ValueError, "learner_id"):
            ewma.median({-1})

    def test_median_rejects_invalid_alive_ids(self) -> None:
        ewma = StepTimeEWMA()
        with self.assertRaisesRegex(TypeError, "alive_ids"):
            ewma.median([0])
        for alive_ids in ({True}, {"0"}):
            with self.assertRaisesRegex(TypeError, "learner_id"):
                ewma.median(alive_ids)

    def test_observation_rejects_negative_steps(self) -> None:
        ewma = StepTimeEWMA()
        with self.assertRaisesRegex(ValueError, "steps"):
            ewma.observe(0, 0.0, -1)

    def test_observation_rejects_negative_timestamp(self) -> None:
        ewma = StepTimeEWMA()
        with self.assertRaisesRegex(ValueError, "monotonic_ts"):
            ewma.observe(0, -1.0, 1)

    def test_two_observations(self) -> None:
        ewma = StepTimeEWMA(alpha=1.0)  # alpha=1 -> latest only
        ewma.observe(0, 0.0, 1)
        ewma.observe(0, 0.5, 2)  # dt = 0.5 over one new step
        self.assertAlmostEqual(ewma.median({0}), 0.5)

    def test_median_across_learners(self) -> None:
        ewma = StepTimeEWMA(alpha=1.0)
        for lid, t in [(0, 1.0), (1, 2.0), (2, 3.0)]:
            ewma.observe(lid, 0.0, 1)
            ewma.observe(lid, t, 2)
        # Three values: 1.0, 2.0, 3.0; median = 2.0
        self.assertAlmostEqual(ewma.median({0, 1, 2}), 2.0)

    def test_forget(self) -> None:
        ewma = StepTimeEWMA(alpha=1.0)
        ewma.observe(0, 0.0, 1)
        ewma.observe(0, 1.0, 2)
        ewma.forget(0)
        self.assertIsNone(ewma.median({0}))

    def test_invalid_dt(self) -> None:
        ewma = StepTimeEWMA(alpha=1.0)
        ewma.observe(0, 1.0, 1)
        ewma.observe(0, 1.0, 1)  # dt=0 ignored
        self.assertIsNone(ewma.median({0}))

    def test_same_step_count_ignored(self) -> None:
        ewma = StepTimeEWMA(alpha=1.0)
        ewma.observe(0, 0.0, 10)
        ewma.observe(0, 1.0, 10)
        self.assertIsNone(ewma.median({0}))

    def test_cumulative_step_delta(self) -> None:
        ewma = StepTimeEWMA(alpha=1.0)
        ewma.observe(0, 0.0, 10)
        ewma.observe(0, 1.0, 20)
        self.assertAlmostEqual(ewma.median({0}), 0.1)

    def test_nonfinite_timestamp_ignored(self) -> None:
        ewma = StepTimeEWMA(alpha=1.0)
        ewma.observe(0, 0.0, 1)
        ewma.observe(0, math.inf, 2)
        self.assertIsNone(ewma.median({0}))

    def test_non_monotonic_timestamp_does_not_poison_next_estimate(self) -> None:
        ewma = StepTimeEWMA(alpha=1.0)
        ewma.observe(0, 10.0, 10)
        ewma.observe(0, 9.0, 11)
        ewma.observe(0, 11.0, 12)
        self.assertAlmostEqual(ewma.median({0}), 0.5)

    def test_stale_counter_reset_does_not_poison_next_estimate(self) -> None:
        ewma = StepTimeEWMA(alpha=1.0)
        ewma.observe(0, 10.0, 10)
        ewma.observe(0, 9.0, 0)
        ewma.observe(0, 11.0, 12)
        self.assertAlmostEqual(ewma.median({0}), 0.5)


class TestSyncTimeEWMA(TestCase):
    def test_alpha_one(self) -> None:
        ewma = SyncTimeEWMA(alpha=1.0)
        ewma.observe(0.5)
        self.assertAlmostEqual(ewma.value, 0.5)
        ewma.observe(1.0)
        self.assertAlmostEqual(ewma.value, 1.0)

    def test_blending(self) -> None:
        ewma = SyncTimeEWMA(alpha=0.5)
        ewma.observe(2.0)
        # initial=0 was overwritten to 2.0 on first obs (per impl)
        self.assertAlmostEqual(ewma.value, 2.0)
        ewma.observe(4.0)
        # 0.5 * 4 + 0.5 * 2 = 3
        self.assertAlmostEqual(ewma.value, 3.0)

    def test_invalid_initial_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "initial"):
            SyncTimeEWMA(initial=math.inf)

    def test_real_fields_reject_bool_and_non_real(self) -> None:
        for field_name in ("alpha", "initial"):
            for value in (True, "0.2"):
                with self.assertRaisesRegex(TypeError, field_name):
                    SyncTimeEWMA(**{field_name: value})

    def test_nonfinite_observation_ignored(self) -> None:
        ewma = SyncTimeEWMA(alpha=1.0)
        ewma.observe(math.inf)
        self.assertEqual(ewma.value, 0.0)

    def test_observation_rejects_bool_and_non_real(self) -> None:
        ewma = SyncTimeEWMA(alpha=1.0)
        for dt in (True, "0.2"):
            with self.assertRaisesRegex(TypeError, "dt"):
                ewma.observe(dt)


class TestComputeGrace(TestCase):
    def test_no_step_time_yet(self) -> None:
        g = compute_grace_s(
            overlap_tau=2,
            step_time_median=None,
            quorum_elapsed_s=0.0,
            sync_time_estimate_s=0.0,
            max_grace_window_s=5.0,
        )
        self.assertEqual(g, 0.0)

    def test_positive_slack(self) -> None:
        # tau=2, step=1.0 -> budget=2.0; spent 0.5+0.5 -> slack=1.0
        g = compute_grace_s(
            overlap_tau=2,
            step_time_median=1.0,
            quorum_elapsed_s=0.5,
            sync_time_estimate_s=0.5,
            max_grace_window_s=5.0,
        )
        self.assertAlmostEqual(g, 1.0)

    def test_clamped_to_max(self) -> None:
        g = compute_grace_s(
            overlap_tau=10,
            step_time_median=1.0,
            quorum_elapsed_s=0.0,
            sync_time_estimate_s=0.0,
            max_grace_window_s=1.0,
        )
        self.assertAlmostEqual(g, 1.0)

    def test_negative_slack_zero(self) -> None:
        g = compute_grace_s(
            overlap_tau=1,
            step_time_median=1.0,
            quorum_elapsed_s=0.7,
            sync_time_estimate_s=0.7,
            max_grace_window_s=5.0,
        )
        self.assertEqual(g, 0.0)

    def test_nonfinite_inputs_zero(self) -> None:
        g = compute_grace_s(
            overlap_tau=1,
            step_time_median=math.inf,
            quorum_elapsed_s=0.0,
            sync_time_estimate_s=0.0,
            max_grace_window_s=5.0,
        )
        self.assertEqual(g, 0.0)

    def test_rejects_bad_typed_inputs(self) -> None:
        valid_kwargs = {
            "overlap_tau": 2,
            "step_time_median": 1.0,
            "quorum_elapsed_s": 0.0,
            "sync_time_estimate_s": 0.0,
            "max_grace_window_s": 5.0,
        }
        for field_name, value in (
            ("overlap_tau", True),
            ("overlap_tau", 2.0),
            ("step_time_median", True),
            ("step_time_median", "1.0"),
            ("quorum_elapsed_s", True),
            ("quorum_elapsed_s", "0.0"),
            ("sync_time_estimate_s", True),
            ("sync_time_estimate_s", "0.0"),
            ("max_grace_window_s", True),
            ("max_grace_window_s", "5.0"),
        ):
            kwargs = dict(valid_kwargs)
            kwargs[field_name] = value
            with self.assertRaisesRegex(TypeError, field_name):
                compute_grace_s(**kwargs)

    def test_rejects_non_positive_overlap_tau(self) -> None:
        valid_kwargs = {
            "step_time_median": 1.0,
            "quorum_elapsed_s": 0.0,
            "sync_time_estimate_s": 0.0,
            "max_grace_window_s": 5.0,
        }
        for overlap_tau in (0, -1):
            with self.assertRaisesRegex(ValueError, "overlap_tau"):
                compute_grace_s(overlap_tau=overlap_tau, **valid_kwargs)

    def test_negative_timing_inputs_zero(self) -> None:
        for quorum_elapsed_s, sync_time_estimate_s in ((-0.1, 0.0), (0.0, -0.1)):
            with self.subTest(
                quorum_elapsed_s=quorum_elapsed_s,
                sync_time_estimate_s=sync_time_estimate_s,
            ):
                g = compute_grace_s(
                    overlap_tau=2,
                    step_time_median=1.0,
                    quorum_elapsed_s=quorum_elapsed_s,
                    sync_time_estimate_s=sync_time_estimate_s,
                    max_grace_window_s=5.0,
                )
                self.assertEqual(g, 0.0)


if __name__ == "__main__":
    run_tests()
