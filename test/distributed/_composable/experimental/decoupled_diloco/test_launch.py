"""Tests for Decoupled DiLoCo launcher helpers."""

from __future__ import annotations

import argparse
import os
from unittest import mock

from torch.distributed._composable.experimental.decoupled_diloco.launch import (
    LaunchSpec,
    LEARNER_RESTART_EXIT_CODE,
    _build_launch_spec,
    _is_terminal_learner_exit,
    _launcher_gpu_ids,
    _learner_entry,
    _set_visible_gpus,
    _should_restart_learner,
    _syncer_entry,
    _terminate_processes,
    _terminal_learner_exit_code,
    _terminal_syncer_exit_code,
    _visible_gpu_ids,
    launch,
)
from torch.testing._internal.common_utils import TestCase, run_tests


class TestLaunchEnv(TestCase):
    def _make_spec(self, **kwargs: object) -> LaunchSpec:
        def main() -> None:
            pass

        fields: dict[str, object] = {
            "num_learners": 1,
            "gpus_per_learner": 0,
            "syncer_host": "127.0.0.1",
            "syncer_port": 29400,
            "syncer_main": main,
            "learner_main": main,
        }
        fields.update(kwargs)
        return LaunchSpec(**fields)

    def test_learner_entry_sets_public_env_vars(self) -> None:
        captured: dict[str, str | None] = {}

        def fake_main() -> None:
            captured["LEARNER_ID"] = os.environ.get("LEARNER_ID")
            captured["GPUS_FOR_LEARNER"] = os.environ.get("GPUS_FOR_LEARNER")
            captured["CUDA_VISIBLE_DEVICES"] = os.environ.get(
                "CUDA_VISIBLE_DEVICES"
            )
            captured["DILOCO_LEARNER_ID"] = os.environ.get("DILOCO_LEARNER_ID")
            captured["DILOCO_WORLD_RANK"] = os.environ.get("DILOCO_WORLD_RANK")
            captured["DILOCO_WORLD_SIZE"] = os.environ.get("DILOCO_WORLD_SIZE")
            captured["DILOCO_SYNCER_RANK"] = os.environ.get("DILOCO_SYNCER_RANK")

        _learner_entry(
            learner_id=2,
            gpu_ids=[4, 5],
            syncer_host="127.0.0.1",
            syncer_port=29400,
            num_learners=8,
            user_main=fake_main,
            user_args=(),
        )

        self.assertEqual(captured["LEARNER_ID"], "2")
        self.assertEqual(captured["GPUS_FOR_LEARNER"], "4,5")
        self.assertEqual(captured["CUDA_VISIBLE_DEVICES"], "4,5")
        self.assertEqual(captured["DILOCO_LEARNER_ID"], "2")
        self.assertEqual(captured["DILOCO_WORLD_RANK"], "3")
        self.assertEqual(captured["DILOCO_WORLD_SIZE"], "9")
        self.assertEqual(captured["DILOCO_SYNCER_RANK"], "0")

    def test_learner_entry_restores_env_vars_after_success(self) -> None:
        old_env = os.environ.copy()

        def fake_main() -> None:
            self.assertEqual(os.environ.get("LEARNER_ID"), "0")
            self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "2")
            self.assertEqual(os.environ.get("GPUS_FOR_LEARNER"), "2")

        try:
            os.environ["LEARNER_ID"] = "previous"
            os.environ["CUDA_VISIBLE_DEVICES"] = "9"
            os.environ.pop("GPUS_FOR_LEARNER", None)

            _learner_entry(
                learner_id=0,
                gpu_ids=[2],
                syncer_host="127.0.0.1",
                syncer_port=29400,
                num_learners=1,
                user_main=fake_main,
                user_args=(),
            )

            self.assertEqual(os.environ.get("LEARNER_ID"), "previous")
            self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "9")
            self.assertIsNone(os.environ.get("GPUS_FOR_LEARNER"))
        finally:
            os.environ.clear()
            os.environ.update(old_env)

    def test_learner_entry_unexpected_exception_is_not_restartable(self) -> None:
        def fake_main() -> None:
            raise RuntimeError("bug")

        with self.assertRaises(SystemExit) as ctx:
            _learner_entry(
                learner_id=0,
                gpu_ids=[],
                syncer_host="127.0.0.1",
                syncer_port=29400,
                num_learners=1,
                user_main=fake_main,
                user_args=(),
            )

        self.assertEqual(ctx.exception.code, 1)
        self.assertFalse(
            _should_restart_learner(
                ctx.exception.code,
                restart_count=0,
                max_restarts=1,
            )
        )

    def test_syncer_entry_sets_registry_env_vars(self) -> None:
        captured: dict[str, str | None] = {}

        def fake_main() -> None:
            captured["DILOCO_NUM_LEARNERS"] = os.environ.get("DILOCO_NUM_LEARNERS")
            captured["DILOCO_WORLD_RANK"] = os.environ.get("DILOCO_WORLD_RANK")
            captured["DILOCO_WORLD_SIZE"] = os.environ.get("DILOCO_WORLD_SIZE")
            captured["DILOCO_SYNCER_RANK"] = os.environ.get("DILOCO_SYNCER_RANK")
            captured["DILOCO_ROLE"] = os.environ.get("DILOCO_ROLE")

        _syncer_entry(
            syncer_host="127.0.0.1",
            syncer_port=29400,
            num_learners=3,
            user_main=fake_main,
            user_args=(),
        )

        self.assertEqual(captured["DILOCO_NUM_LEARNERS"], "3")
        self.assertEqual(captured["DILOCO_WORLD_RANK"], "0")
        self.assertEqual(captured["DILOCO_WORLD_SIZE"], "4")
        self.assertEqual(captured["DILOCO_SYNCER_RANK"], "0")
        self.assertEqual(captured["DILOCO_ROLE"], "syncer")

    def test_syncer_entry_restores_env_vars_after_success(self) -> None:
        old_env = os.environ.copy()

        def fake_main() -> None:
            self.assertEqual(os.environ.get("DILOCO_ROLE"), "syncer")
            self.assertEqual(os.environ.get("DILOCO_NUM_LEARNERS"), "2")
            self.assertEqual(os.environ.get("DILOCO_SYNCER_HOST"), "127.0.0.1")

        try:
            os.environ["DILOCO_ROLE"] = "previous"
            os.environ.pop("DILOCO_NUM_LEARNERS", None)
            os.environ.pop("DILOCO_SYNCER_HOST", None)

            _syncer_entry(
                syncer_host="127.0.0.1",
                syncer_port=29400,
                num_learners=2,
                user_main=fake_main,
                user_args=(),
            )

            self.assertEqual(os.environ.get("DILOCO_ROLE"), "previous")
            self.assertIsNone(os.environ.get("DILOCO_NUM_LEARNERS"))
            self.assertIsNone(os.environ.get("DILOCO_SYNCER_HOST"))
        finally:
            os.environ.clear()
            os.environ.update(old_env)

    def test_set_visible_gpus_validates_ids(self) -> None:
        for gpu_ids in ((0,), "0"):
            with self.assertRaisesRegex(TypeError, "gpu_ids"):
                _set_visible_gpus(gpu_ids)
        for gpu_ids in ([True], [object()]):
            with self.assertRaisesRegex(TypeError, "gpu_ids"):
                _set_visible_gpus(gpu_ids)
        with self.assertRaisesRegex(ValueError, "gpu_ids"):
            _set_visible_gpus([" "])
        with self.assertRaisesRegex(ValueError, "whitespace"):
            _set_visible_gpus([" 0"])
        with self.assertRaisesRegex(ValueError, ">= 0"):
            _set_visible_gpus([-1])
        with self.assertRaisesRegex(ValueError, "commas"):
            _set_visible_gpus(["0,1"])
        with self.assertRaisesRegex(ValueError, "unique"):
            _set_visible_gpus([0, "0"])

    def test_learner_entry_validates_inputs(self) -> None:
        def main() -> None:
            pass

        base_kwargs: dict[str, object] = {
            "learner_id": 0,
            "gpu_ids": [],
            "syncer_host": "127.0.0.1",
            "syncer_port": 29400,
            "num_learners": 1,
            "user_main": main,
            "user_args": (),
        }
        for field_name, value in (
            ("learner_id", True),
            ("syncer_host", 127),
            ("syncer_port", True),
            ("num_learners", True),
            ("user_main", None),
            ("user_args", []),
        ):
            with self.assertRaisesRegex(TypeError, field_name):
                _learner_entry(**{**base_kwargs, field_name: value})
        for field_name, value in (
            ("learner_id", -1),
            ("learner_id", 1),
            ("syncer_host", " "),
            ("syncer_host", " 127.0.0.1"),
            ("syncer_port", 0),
            ("num_learners", 0),
        ):
            with self.assertRaisesRegex(ValueError, field_name):
                _learner_entry(**{**base_kwargs, field_name: value})

    def test_syncer_entry_validates_inputs(self) -> None:
        def main() -> None:
            pass

        base_kwargs: dict[str, object] = {
            "syncer_host": "127.0.0.1",
            "syncer_port": 29400,
            "num_learners": 1,
            "user_main": main,
            "user_args": (),
        }
        for field_name, value in (
            ("syncer_host", 127),
            ("syncer_port", True),
            ("num_learners", True),
            ("user_main", None),
            ("user_args", []),
        ):
            with self.assertRaisesRegex(TypeError, field_name):
                _syncer_entry(**{**base_kwargs, field_name: value})
        for field_name, value in (
            ("syncer_host", " "),
            ("syncer_host", "127.0.0.1 "),
            ("syncer_port", 0),
            ("num_learners", 0),
        ):
            with self.assertRaisesRegex(ValueError, field_name):
                _syncer_entry(**{**base_kwargs, field_name: value})

    def test_launch_spec_validation(self) -> None:
        with self.assertRaisesRegex(ValueError, "num_learners"):
            self._make_spec(num_learners=0)
        with self.assertRaisesRegex(ValueError, "gpus_per_learner"):
            self._make_spec(gpus_per_learner=-1)
        with self.assertRaisesRegex(ValueError, "syncer_host"):
            self._make_spec(syncer_host=" ")
        with self.assertRaisesRegex(ValueError, "whitespace"):
            self._make_spec(syncer_host="\t127.0.0.1")
        with self.assertRaisesRegex(ValueError, "syncer_port"):
            self._make_spec(syncer_port=0)
        with self.assertRaisesRegex(ValueError, "max_restarts_per_learner"):
            self._make_spec(max_restarts_per_learner=-1)
        with self.assertRaisesRegex(ValueError, "syncer_main"):
            self._make_spec(syncer_main=None)
        with self.assertRaisesRegex(ValueError, "learner_main"):
            self._make_spec(learner_main=None)
        with self.assertRaisesRegex(ValueError, "syncer_args"):
            self._make_spec(syncer_args=["not", "a", "tuple"])
        with self.assertRaisesRegex(ValueError, "learner_args"):
            self._make_spec(learner_args=["not", "a", "tuple"])

    def test_launch_spec_rejects_bool_integer_fields(self) -> None:
        for field in (
            "num_learners",
            "gpus_per_learner",
            "syncer_port",
            "max_restarts_per_learner",
        ):
            with self.assertRaisesRegex(TypeError, field):
                self._make_spec(**{field: True})

    def test_launch_spec_rejects_invalid_field_types(self) -> None:
        for syncer_host in (None, 127):
            with self.assertRaisesRegex(TypeError, "syncer_host"):
                self._make_spec(syncer_host=syncer_host)
        for use_gpu in (0, "false"):
            with self.assertRaisesRegex(TypeError, "use_gpu"):
                self._make_spec(use_gpu=use_gpu)

    def test_restart_policy_only_restarts_self_exit_code(self) -> None:
        self.assertTrue(
            _should_restart_learner(
                LEARNER_RESTART_EXIT_CODE,
                restart_count=0,
                max_restarts=1,
            )
        )
        self.assertFalse(
            _should_restart_learner(1, restart_count=0, max_restarts=1)
        )
        self.assertFalse(
            _should_restart_learner(
                LEARNER_RESTART_EXIT_CODE,
                restart_count=1,
                max_restarts=1,
            )
        )

    def test_restart_policy_validates_inputs(self) -> None:
        for field_name, kwargs in (
            ("exit_code", {"exit_code": True, "restart_count": 0, "max_restarts": 1}),
            ("exit_code", {"exit_code": "13", "restart_count": 0, "max_restarts": 1}),
            (
                "restart_count",
                {"exit_code": 13, "restart_count": True, "max_restarts": 1},
            ),
            (
                "restart_count",
                {"exit_code": 13, "restart_count": "0", "max_restarts": 1},
            ),
            (
                "max_restarts",
                {"exit_code": 13, "restart_count": 0, "max_restarts": True},
            ),
            (
                "max_restarts",
                {"exit_code": 13, "restart_count": 0, "max_restarts": "1"},
            ),
        ):
            with self.assertRaisesRegex(TypeError, field_name):
                _should_restart_learner(**kwargs)
        for field_name, kwargs in (
            (
                "restart_count",
                {"exit_code": 13, "restart_count": -1, "max_restarts": 1},
            ),
            (
                "max_restarts",
                {"exit_code": 13, "restart_count": 0, "max_restarts": -1},
            ),
        ):
            with self.assertRaisesRegex(ValueError, field_name):
                _should_restart_learner(**kwargs)

    def test_terminal_learner_exit_policy(self) -> None:
        self.assertTrue(
            _is_terminal_learner_exit(
                0,
                restart_count=0,
                max_restarts=1,
            )
        )
        self.assertFalse(
            _is_terminal_learner_exit(
                LEARNER_RESTART_EXIT_CODE,
                restart_count=0,
                max_restarts=1,
            )
        )
        self.assertTrue(
            _is_terminal_learner_exit(
                LEARNER_RESTART_EXIT_CODE,
                restart_count=1,
                max_restarts=1,
            )
        )
        self.assertTrue(
            _is_terminal_learner_exit(2, restart_count=0, max_restarts=1)
        )

    def test_terminal_learner_exit_policy_validates_inputs(self) -> None:
        for field_name, kwargs in (
            ("exit_code", {"exit_code": True, "restart_count": 0, "max_restarts": 1}),
            ("exit_code", {"exit_code": "0", "restart_count": 0, "max_restarts": 1}),
            (
                "restart_count",
                {"exit_code": 0, "restart_count": True, "max_restarts": 1},
            ),
            (
                "restart_count",
                {"exit_code": 0, "restart_count": "0", "max_restarts": 1},
            ),
            (
                "max_restarts",
                {"exit_code": 0, "restart_count": 0, "max_restarts": True},
            ),
            (
                "max_restarts",
                {"exit_code": 0, "restart_count": 0, "max_restarts": "1"},
            ),
        ):
            with self.assertRaisesRegex(TypeError, field_name):
                _is_terminal_learner_exit(**kwargs)
        for field_name, kwargs in (
            (
                "restart_count",
                {"exit_code": 0, "restart_count": -1, "max_restarts": 1},
            ),
            (
                "max_restarts",
                {"exit_code": 0, "restart_count": 0, "max_restarts": -1},
            ),
        ):
            with self.assertRaisesRegex(ValueError, field_name):
                _is_terminal_learner_exit(**kwargs)

    def test_terminal_learner_exit_code_is_nonzero_for_restart_exhaustion(self) -> None:
        self.assertEqual(_terminal_learner_exit_code(0), 0)
        self.assertEqual(
            _terminal_learner_exit_code(LEARNER_RESTART_EXIT_CODE),
            LEARNER_RESTART_EXIT_CODE,
        )
        self.assertEqual(_terminal_learner_exit_code(None), 1)
        self.assertEqual(_terminal_learner_exit_code(-15), -15)

    def test_terminal_syncer_exit_code_preserves_clean_exit(self) -> None:
        self.assertEqual(_terminal_syncer_exit_code(0), 0)
        self.assertEqual(_terminal_syncer_exit_code(None), 1)
        self.assertEqual(_terminal_syncer_exit_code(14), 14)

        for exit_code in (True, "0"):
            with self.assertRaisesRegex(TypeError, "exit_code"):
                _terminal_syncer_exit_code(exit_code)

    def test_visible_gpu_ids_preserves_cuda_visible_devices(self) -> None:
        old_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = "4,5,6"
        try:
            self.assertEqual(_visible_gpu_ids(2), ["4", "5"])
        finally:
            if old_visible is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = old_visible

    def test_visible_gpu_ids_validates_count(self) -> None:
        for n_visible in (True, "2"):
            with self.assertRaisesRegex(TypeError, "n_visible"):
                _visible_gpu_ids(n_visible)
        with self.assertRaisesRegex(ValueError, "n_visible"):
            _visible_gpu_ids(-1)

    def test_visible_gpu_ids_rejects_duplicate_visible_devices(self) -> None:
        old_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,0"
        try:
            with self.assertRaisesRegex(ValueError, "unique"):
                _visible_gpu_ids(2)
        finally:
            if old_visible is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = old_visible

    def test_visible_gpu_ids_rejects_too_few_visible_devices(self) -> None:
        old_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = "4"
        try:
            with self.assertRaisesRegex(ValueError, "fewer entries"):
                _visible_gpu_ids(2)
        finally:
            if old_visible is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = old_visible

    def test_visible_gpu_ids_rejects_padded_visible_devices(self) -> None:
        old_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        try:
            for visible in ("0, 1", "0\t,1"):
                os.environ["CUDA_VISIBLE_DEVICES"] = visible
                with self.assertRaisesRegex(ValueError, "whitespace"):
                    _visible_gpu_ids(2)
        finally:
            if old_visible is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = old_visible

    def test_visible_gpu_ids_rejects_blank_visible_devices(self) -> None:
        old_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        try:
            for visible in ("", "0,,1", "0, "):
                os.environ["CUDA_VISIBLE_DEVICES"] = visible
                with self.assertRaisesRegex(ValueError, "non-empty"):
                    _visible_gpu_ids(2)
        finally:
            if old_visible is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = old_visible

    def test_visible_gpu_ids_allows_zero_requested_with_empty_env(self) -> None:
        old_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        try:
            self.assertEqual(_visible_gpu_ids(0), [])
        finally:
            if old_visible is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = old_visible

    def test_launcher_requires_cuda_unless_no_gpu(self) -> None:
        def main() -> None:
            pass

        spec = LaunchSpec(
            num_learners=1,
            gpus_per_learner=1,
            syncer_host="127.0.0.1",
            syncer_port=29400,
            syncer_main=main,
            learner_main=main,
            use_gpu=True,
        )
        with mock.patch(
            "torch.distributed._composable.experimental.decoupled_diloco."
            "launch.torch.cuda.is_available",
            return_value=False,
        ):
            with self.assertRaisesRegex(RuntimeError, "pass --no-gpu"):
                _launcher_gpu_ids(spec)

    def test_launch_rejects_non_launch_spec(self) -> None:
        with self.assertRaisesRegex(TypeError, "LaunchSpec"):
            launch(object())

    def test_launch_terminates_started_children_when_spawn_fails(self) -> None:
        def main() -> None:
            pass

        created: list[object] = []

        class FakeProcess:
            def __init__(
                self,
                target: object,
                args: tuple[object, ...],
                name: str,
            ) -> None:
                self.name = name
                self.alive = False
                self.terminated = False
                self.killed = False
                self.joins: list[float] = []
                created.append(self)

            def start(self) -> None:
                if self.name == "diloco-learner-1":
                    raise RuntimeError("spawn failed")
                self.alive = True

            def is_alive(self) -> bool:
                return self.alive

            def terminate(self) -> None:
                self.terminated = True
                self.alive = False

            def kill(self) -> None:
                self.killed = True
                self.alive = False

            def join(self, timeout: float) -> None:
                self.joins.append(timeout)

        class FakeContext:
            def Process(
                self,
                target: object,
                args: tuple[object, ...],
                name: str,
            ) -> FakeProcess:
                return FakeProcess(target, args, name)

        spec = LaunchSpec(
            num_learners=2,
            gpus_per_learner=0,
            syncer_host="127.0.0.1",
            syncer_port=29400,
            syncer_main=main,
            learner_main=main,
            use_gpu=False,
        )

        with mock.patch(
            "torch.distributed._composable.experimental.decoupled_diloco."
            "launch.mp.get_context",
            return_value=FakeContext(),
        ):
            with self.assertRaisesRegex(RuntimeError, "spawn failed"):
                launch(spec)

        syncer, learner_0, learner_1 = created
        self.assertEqual(syncer.name, "diloco-syncer")
        self.assertEqual(learner_0.name, "diloco-learner-0")
        self.assertEqual(learner_1.name, "diloco-learner-1")
        self.assertTrue(syncer.terminated)
        self.assertTrue(learner_0.terminated)
        self.assertFalse(learner_1.terminated)

    def test_launch_joins_exited_learner_before_restart(self) -> None:
        def main() -> None:
            pass

        created: list[object] = []

        class FakeProcess:
            def __init__(
                self,
                target: object,
                args: tuple[object, ...],
                name: str,
            ) -> None:
                self.name = name
                self.alive = False
                self.exitcode: int | None = None
                self.terminated = False
                self.killed = False
                self.joins: list[float] = []
                created.append(self)

            def start(self) -> None:
                if self.name == "diloco-syncer":
                    self.alive = True
                    return
                previous_same_name = [
                    p for p in created[:-1] if p.name == self.name
                ]
                if previous_same_name:
                    self.alive = True
                    return
                self.exitcode = LEARNER_RESTART_EXIT_CODE

            def is_alive(self) -> bool:
                return self.alive

            def terminate(self) -> None:
                self.terminated = True
                self.alive = False

            def kill(self) -> None:
                self.killed = True
                self.alive = False

            def join(self, timeout: float) -> None:
                self.joins.append(timeout)

        class FakeContext:
            def Process(
                self,
                target: object,
                args: tuple[object, ...],
                name: str,
            ) -> FakeProcess:
                return FakeProcess(target, args, name)

        def stop_syncer_after_restart(_delay: float) -> None:
            syncer = created[0]
            syncer.alive = False
            syncer.exitcode = 0

        spec = LaunchSpec(
            num_learners=1,
            gpus_per_learner=0,
            syncer_host="127.0.0.1",
            syncer_port=29400,
            syncer_main=main,
            learner_main=main,
            use_gpu=False,
            max_restarts_per_learner=1,
        )

        with (
            mock.patch(
                "torch.distributed._composable.experimental.decoupled_diloco."
                "launch.mp.get_context",
                return_value=FakeContext(),
            ),
            mock.patch(
                "torch.distributed._composable.experimental.decoupled_diloco."
                "launch.time.sleep",
                side_effect=stop_syncer_after_restart,
            ),
        ):
            self.assertEqual(launch(spec), 0)

        syncer, initial_learner, restarted_learner = created
        self.assertEqual(syncer.name, "diloco-syncer")
        self.assertEqual(initial_learner.name, "diloco-learner-0")
        self.assertEqual(restarted_learner.name, "diloco-learner-0")
        self.assertEqual(initial_learner.joins, [0.0])
        self.assertTrue(restarted_learner.terminated)

    def test_launcher_allows_zero_gpus_per_learner(self) -> None:
        def main() -> None:
            pass

        spec = LaunchSpec(
            num_learners=1,
            gpus_per_learner=0,
            syncer_host="127.0.0.1",
            syncer_port=29400,
            syncer_main=main,
            learner_main=main,
            use_gpu=True,
        )

        self.assertEqual(_launcher_gpu_ids(spec), [])

    def test_build_launch_spec_uses_cli_restart_and_gpu_flags(self) -> None:
        def syncer_main() -> None:
            pass

        def learner_main() -> None:
            pass

        args = argparse.Namespace(
            num_learners=4,
            gpus_per_learner=2,
            syncer_host="127.0.0.1",
            syncer_port=29401,
            max_restarts_per_learner=5,
            no_gpu=True,
        )
        mod = argparse.Namespace(
            syncer_main=syncer_main,
            learner_main=learner_main,
        )

        spec = _build_launch_spec(args, mod)

        self.assertEqual(spec.num_learners, 4)
        self.assertEqual(spec.gpus_per_learner, 2)
        self.assertEqual(spec.max_restarts_per_learner, 5)
        self.assertFalse(spec.use_gpu)
        self.assertIs(spec.syncer_main, syncer_main)
        self.assertIs(spec.learner_main, learner_main)

    def test_build_launch_spec_validates_module_entrypoints(self) -> None:
        args = argparse.Namespace(
            num_learners=1,
            gpus_per_learner=0,
            syncer_host="127.0.0.1",
            syncer_port=29400,
            max_restarts_per_learner=0,
            no_gpu=True,
        )

        with self.assertRaisesRegex(TypeError, "syncer_main"):
            _build_launch_spec(args, argparse.Namespace(learner_main=lambda: None))
        with self.assertRaisesRegex(TypeError, "learner_main"):
            _build_launch_spec(args, argparse.Namespace(syncer_main=lambda: None))
        with self.assertRaisesRegex(TypeError, "syncer_main"):
            _build_launch_spec(
                args,
                argparse.Namespace(syncer_main=object(), learner_main=lambda: None),
            )

    def test_build_launch_spec_validates_args_shape(self) -> None:
        mod = argparse.Namespace(syncer_main=lambda: None, learner_main=lambda: None)
        with self.assertRaisesRegex(TypeError, "argparse.Namespace"):
            _build_launch_spec(object(), mod)
        with self.assertRaisesRegex(TypeError, "syncer_port"):
            _build_launch_spec(
                argparse.Namespace(
                    num_learners=1,
                    gpus_per_learner=0,
                    syncer_host="127.0.0.1",
                    max_restarts_per_learner=0,
                    no_gpu=True,
                ),
                mod,
            )
        with self.assertRaisesRegex(TypeError, "no_gpu"):
            _build_launch_spec(
                argparse.Namespace(
                    num_learners=1,
                    gpus_per_learner=0,
                    syncer_host="127.0.0.1",
                    syncer_port=29400,
                    max_restarts_per_learner=0,
                    no_gpu=0,
                ),
                mod,
            )

    def test_terminate_processes_kills_stubborn_children(self) -> None:
        class FakeProcess:
            name = "stubborn"

            def __init__(self) -> None:
                self.terminated = False
                self.killed = False
                self.joins: list[float] = []

            def is_alive(self) -> bool:
                return not self.killed

            def terminate(self) -> None:
                self.terminated = True

            def kill(self) -> None:
                self.killed = True

            def join(self, timeout: float) -> None:
                self.joins.append(timeout)

        process = FakeProcess()

        _terminate_processes([process], join_timeout_s=0.0)

        self.assertTrue(process.terminated)
        self.assertTrue(process.killed)
        self.assertEqual(process.joins, [0.0, 0.0])

    def test_terminate_processes_validates_join_timeout(self) -> None:
        for join_timeout_s in (True, "0.0"):
            with self.assertRaisesRegex(TypeError, "join_timeout_s"):
                _terminate_processes([], join_timeout_s=join_timeout_s)
        for join_timeout_s in (-1.0, float("inf")):
            with self.assertRaisesRegex(ValueError, "join_timeout_s"):
                _terminate_processes([], join_timeout_s=join_timeout_s)

    def test_terminate_processes_validates_process_handles(self) -> None:
        class FakeProcess:
            name = "child"

            def is_alive(self) -> bool:
                return False

            def terminate(self) -> None:
                pass

            def kill(self) -> None:
                pass

            def join(self, timeout: float) -> None:
                pass

        with self.assertRaisesRegex(TypeError, "processes"):
            _terminate_processes((FakeProcess(),))
        process = FakeProcess()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            _terminate_processes([process, process])
        for process in (
            object(),
            type("NoIsAlive", (), {"name": "child"})(),
            type(
                "NoTerminate",
                (),
                {"name": "child", "is_alive": lambda self: False},
            )(),
            type(
                "NoJoin",
                (),
                {
                    "name": "child",
                    "is_alive": lambda self: False,
                    "terminate": lambda self: None,
                },
            )(),
            type(
                "NoKill",
                (),
                {
                    "name": "child",
                    "is_alive": lambda self: False,
                    "terminate": lambda self: None,
                    "join": lambda self, timeout: None,
                },
            )(),
        ):
            with self.assertRaisesRegex(TypeError, "processes\\[0\\]"):
                _terminate_processes([process])


if __name__ == "__main__":
    run_tests()
