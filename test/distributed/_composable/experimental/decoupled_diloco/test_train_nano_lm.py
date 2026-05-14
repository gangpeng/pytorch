"""Tests for the Decoupled DiLoCo nano LM example."""

from __future__ import annotations

import os
import tempfile
from unittest import mock

import torch

from torch.distributed._composable.experimental.decoupled_diloco.examples import (
    train_nano_lm,
)
from torch.testing._internal.common_utils import TestCase, run_tests


class _FakeSyncer:
    instances: list["_FakeSyncer"] = []

    def __init__(self, **kwargs: object) -> None:
        self.event_log = kwargs["event_log"]
        self.load_checkpoint_calls = 0
        self.served = False
        _FakeSyncer.instances.append(self)

    def load_checkpoint(self) -> bool:
        self.load_checkpoint_calls += 1
        return True

    def serve(self) -> None:
        self.served = True
        self.event_log.close()


class _FakeLearner:
    def __init__(self) -> None:
        self.fragment_state: dict[str, object] = {"fragments": {}}
        self.require_resync: bool | None = None

    def fragment_state_dict(self) -> dict[str, object]:
        return self.fragment_state

    def load_fragment_state_dict(
        self,
        state: dict[str, object],
        *,
        require_resync: bool = False,
    ) -> None:
        self.fragment_state = state
        self.require_resync = require_resync


class _FakeEventLog:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, object]]] = []

    def log(self, event: str, **kwargs: object) -> None:
        self.events.append((event, kwargs))


class TestTrainNanoLm(TestCase):
    def test_syncer_main_restores_checkpoint_before_serving(self) -> None:
        old_env = os.environ.copy()
        _FakeSyncer.instances = []
        try:
            with tempfile.TemporaryDirectory() as d:
                os.environ["DILOCO_NUM_LEARNERS"] = "1"
                os.environ["DILOCO_SYNCER_HOST"] = "127.0.0.1"
                os.environ["DILOCO_SYNCER_PORT"] = "29400"
                os.environ["DILOCO_RUN_DIR"] = d

                with (
                    mock.patch.object(train_nano_lm, "_init_sync_pg"),
                    mock.patch.object(train_nano_lm, "Syncer", _FakeSyncer),
                    mock.patch.object(train_nano_lm.dist, "destroy_process_group"),
                ):
                    train_nano_lm.syncer_main()
        finally:
            os.environ.clear()
            os.environ.update(old_env)

        self.assertEqual(len(_FakeSyncer.instances), 1)
        self.assertEqual(_FakeSyncer.instances[0].load_checkpoint_calls, 1)
        self.assertTrue(_FakeSyncer.instances[0].served)

    def test_learner_checkpoint_restores_data_iterator_state(self) -> None:
        model = torch.nn.Linear(1, 1)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        learner = _FakeLearner()
        source_iter = train_nano_lm.RandomTokenIterator(seed=123)
        source_iter.next()
        data_iter_state = source_iter.state_dict()
        expected_x, expected_target = source_iter.next()
        restored_iter = train_nano_lm.RandomTokenIterator(seed=999)

        step = train_nano_lm._restore_learner_checkpoint(
            {
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "fragment_state": {"fragments": {}},
                "data_iter_state": data_iter_state,
                "step": 7,
            },
            model,
            opt,
            learner,
            restored_iter,
            _FakeEventLog(),
        )

        actual_x, actual_target = restored_iter.next()
        self.assertEqual(step, 7)
        self.assertTrue(learner.require_resync)
        self.assertEqual(actual_x, expected_x)
        self.assertEqual(actual_target, expected_target)

    def test_failed_learner_checkpoint_restore_rolls_back_data_iterator(self) -> None:
        model = torch.nn.Linear(1, 1)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        learner = _FakeLearner()
        data_iter = train_nano_lm.RandomTokenIterator(seed=123)
        original_state = data_iter.state_dict()
        expected_x, expected_target = data_iter.next()
        data_iter.load_state_dict(original_state)
        event_log = _FakeEventLog()

        step = train_nano_lm._restore_learner_checkpoint(
            {
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "fragment_state": {"fragments": {}},
                "step": 7,
            },
            model,
            opt,
            learner,
            data_iter,
            event_log,
        )

        actual_x, actual_target = data_iter.next()
        self.assertEqual(step, 0)
        self.assertEqual(actual_x, expected_x)
        self.assertEqual(actual_target, expected_target)
        self.assertEqual(event_log.events[-1][0], "learner_checkpoint_restore_failed")


if __name__ == "__main__":
    run_tests()
