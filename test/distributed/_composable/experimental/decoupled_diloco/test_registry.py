"""Tests for Decoupled DiLoCo process registry."""

from __future__ import annotations

from torch.distributed._composable.experimental.decoupled_diloco.registry import (
    ProcessRegistry,
)
from torch.testing._internal.common_utils import TestCase, run_tests


class TestProcessRegistry(TestCase):
    def test_default_mapping_uses_syncer_rank_zero(self) -> None:
        registry = ProcessRegistry(num_learners=3)

        self.assertEqual(registry.world_size, 4)
        self.assertEqual(registry.syncer_rank, 0)
        self.assertEqual(registry.learner_ranks(), {0: 1, 1: 2, 2: 3})
        self.assertIsNone(registry.learner_for_rank(0))
        self.assertEqual(registry.learner_for_rank(3), 2)

    def test_nonzero_syncer_rank_mapping(self) -> None:
        registry = ProcessRegistry(num_learners=3, syncer_rank=2)

        self.assertEqual(registry.world_size, 4)
        self.assertEqual(registry.learner_ranks(), {0: 0, 1: 1, 2: 3})
        self.assertEqual(registry.learner_for_rank(0), 0)
        self.assertIsNone(registry.learner_for_rank(2))

    def test_syncer_env(self) -> None:
        registry = ProcessRegistry(num_learners=2)

        self.assertEqual(
            registry.syncer_env(),
            {
                "DILOCO_NUM_LEARNERS": "2",
                "DILOCO_WORLD_RANK": "0",
                "DILOCO_WORLD_SIZE": "3",
                "DILOCO_SYNCER_RANK": "0",
                "DILOCO_ROLE": "syncer",
            },
        )

    def test_learner_env(self) -> None:
        registry = ProcessRegistry(num_learners=3)

        self.assertEqual(
            registry.learner_env(2),
            {
                "LEARNER_ID": "2",
                "DILOCO_LEARNER_ID": "2",
                "DILOCO_NUM_LEARNERS": "3",
                "DILOCO_WORLD_RANK": "3",
                "DILOCO_WORLD_SIZE": "4",
                "DILOCO_SYNCER_RANK": "0",
                "DILOCO_ROLE": "learner",
            },
        )

    def test_rendezvous_env(self) -> None:
        registry = ProcessRegistry(num_learners=1)

        self.assertEqual(
            registry.rendezvous_env("127.0.0.1", 29400),
            {
                "DILOCO_SYNCER_HOST": "127.0.0.1",
                "DILOCO_SYNCER_PORT": "29400",
            },
        )

    def test_rejects_invalid_rendezvous_inputs(self) -> None:
        registry = ProcessRegistry(num_learners=1)
        for field_name, kwargs in (
            ("syncer_host", {"syncer_host": 127, "syncer_port": 29400}),
            ("syncer_port", {"syncer_host": "127.0.0.1", "syncer_port": True}),
            ("syncer_port", {"syncer_host": "127.0.0.1", "syncer_port": "29400"}),
        ):
            with self.assertRaisesRegex(TypeError, field_name):
                registry.rendezvous_env(**kwargs)
        for field_name, kwargs in (
            ("syncer_host", {"syncer_host": " ", "syncer_port": 29400}),
            ("syncer_host", {"syncer_host": " 127.0.0.1", "syncer_port": 29400}),
            ("syncer_port", {"syncer_host": "127.0.0.1", "syncer_port": 0}),
        ):
            with self.assertRaisesRegex(ValueError, field_name):
                registry.rendezvous_env(**kwargs)

    def test_parse_registry_from_env(self) -> None:
        env = {
            "DILOCO_NUM_LEARNERS": "3",
            "DILOCO_SYNCER_RANK": "0",
            "DILOCO_WORLD_SIZE": "4",
        }

        registry = ProcessRegistry.from_env(env)

        self.assertEqual(registry.num_learners, 3)
        self.assertEqual(registry.syncer_rank, 0)

    def test_parse_bootstrap_fields_from_env(self) -> None:
        registry = ProcessRegistry(num_learners=3)
        env = {
            **registry.learner_env(2),
            **registry.rendezvous_env("127.0.0.1", 29400),
        }

        self.assertEqual(registry.role_from_env(env), "learner")
        self.assertEqual(registry.learner_id_from_env(env), 2)
        self.assertEqual(registry.world_rank_from_env(env), 3)
        self.assertEqual(registry.rendezvous_from_env(env), ("127.0.0.1", 29400))

    def test_parse_bootstrap_context_for_learner(self) -> None:
        registry = ProcessRegistry(num_learners=3)
        env = {
            **registry.learner_env(2),
            **registry.rendezvous_env("127.0.0.1", 29400),
        }

        ctx = ProcessRegistry.parse_bootstrap_env(env)

        self.assertEqual(ctx.registry, registry)
        self.assertEqual(ctx.role, "learner")
        self.assertEqual(ctx.learner_id, 2)
        self.assertEqual(ctx.world_rank, 3)
        self.assertEqual(ctx.syncer_host, "127.0.0.1")
        self.assertEqual(ctx.syncer_port, 29400)

    def test_parse_bootstrap_context_for_syncer(self) -> None:
        registry = ProcessRegistry(num_learners=3)
        env = {
            **registry.syncer_env(),
            **registry.rendezvous_env("127.0.0.1", 29400),
        }

        ctx = ProcessRegistry.parse_bootstrap_env(env)

        self.assertEqual(ctx.registry, registry)
        self.assertEqual(ctx.role, "syncer")
        self.assertIsNone(ctx.learner_id)
        self.assertEqual(ctx.world_rank, 0)
        self.assertEqual(ctx.syncer_host, "127.0.0.1")
        self.assertEqual(ctx.syncer_port, 29400)

    def test_rejects_invalid_env_fields(self) -> None:
        with self.assertRaisesRegex(TypeError, "env"):
            ProcessRegistry.from_env(object())

        with self.assertRaisesRegex(KeyError, "DILOCO_NUM_LEARNERS"):
            ProcessRegistry.from_env({"DILOCO_SYNCER_RANK": "0"})
        with self.assertRaisesRegex(ValueError, "DILOCO_NUM_LEARNERS"):
            ProcessRegistry.from_env(
                {
                    "DILOCO_NUM_LEARNERS": "one",
                    "DILOCO_SYNCER_RANK": "0",
                    "DILOCO_WORLD_SIZE": "3",
                }
            )
        with self.assertRaisesRegex(ValueError, "DILOCO_WORLD_SIZE"):
            ProcessRegistry.from_env(
                {
                    "DILOCO_NUM_LEARNERS": "2",
                    "DILOCO_SYNCER_RANK": "0",
                    "DILOCO_WORLD_SIZE": "4",
                }
            )
        with self.assertRaisesRegex(ValueError, "whitespace"):
            ProcessRegistry.from_env(
                {
                    "DILOCO_NUM_LEARNERS": " 2",
                    "DILOCO_SYNCER_RANK": "0",
                    "DILOCO_WORLD_SIZE": "3",
                }
            )
        with self.assertRaisesRegex(ValueError, "non-empty"):
            ProcessRegistry.from_env(
                {
                    "DILOCO_NUM_LEARNERS": "",
                    "DILOCO_SYNCER_RANK": "0",
                    "DILOCO_WORLD_SIZE": "3",
                }
            )

        registry = ProcessRegistry(num_learners=2)
        with self.assertRaisesRegex(TypeError, "env"):
            registry.role_from_env(object())
        with self.assertRaisesRegex(ValueError, "DILOCO_WORLD_RANK"):
            registry.world_rank_from_env({"DILOCO_WORLD_RANK": "3"})
        with self.assertRaisesRegex(ValueError, "DILOCO_ROLE"):
            registry.role_from_env({"DILOCO_ROLE": "worker"})
        with self.assertRaisesRegex(ValueError, "non-empty"):
            registry.role_from_env({"DILOCO_ROLE": " "})
        with self.assertRaisesRegex(ValueError, "whitespace"):
            registry.role_from_env({"DILOCO_ROLE": " learner"})
        with self.assertRaisesRegex(ValueError, "must match"):
            registry.learner_id_from_env(
                {"LEARNER_ID": "0", "DILOCO_LEARNER_ID": "1"}
            )
        with self.assertRaisesRegex(ValueError, "learner_id"):
            registry.learner_id_from_env(
                {"LEARNER_ID": "2", "DILOCO_LEARNER_ID": "2"}
            )
        with self.assertRaisesRegex(ValueError, "DILOCO_SYNCER_PORT"):
            registry.rendezvous_from_env(
                {"DILOCO_SYNCER_HOST": "127.0.0.1", "DILOCO_SYNCER_PORT": "0"}
            )
        with self.assertRaisesRegex(ValueError, "whitespace"):
            registry.rendezvous_from_env(
                {
                    "DILOCO_SYNCER_HOST": "127.0.0.1 ",
                    "DILOCO_SYNCER_PORT": "29400",
                }
            )

    def test_rejects_inconsistent_bootstrap_context(self) -> None:
        registry = ProcessRegistry(num_learners=2)
        learner_env = {
            **registry.learner_env(1),
            **registry.rendezvous_env("127.0.0.1", 29400),
            "DILOCO_WORLD_RANK": "1",
        }
        with self.assertRaisesRegex(ValueError, "LEARNER_ID mapping"):
            ProcessRegistry.parse_bootstrap_env(learner_env)

        syncer_env = {
            **registry.syncer_env(),
            **registry.rendezvous_env("127.0.0.1", 29400),
            "DILOCO_WORLD_RANK": "1",
        }
        with self.assertRaisesRegex(ValueError, "DILOCO_SYNCER_RANK"):
            ProcessRegistry.parse_bootstrap_env(syncer_env)

    def test_rejects_invalid_constructor_inputs(self) -> None:
        for field_name, kwargs in (
            ("num_learners", {"num_learners": True}),
            ("num_learners", {"num_learners": "1"}),
            ("syncer_rank", {"num_learners": 1, "syncer_rank": True}),
            ("syncer_rank", {"num_learners": 1, "syncer_rank": "0"}),
        ):
            with self.assertRaisesRegex(TypeError, field_name):
                ProcessRegistry(**kwargs)
        with self.assertRaisesRegex(ValueError, "num_learners"):
            ProcessRegistry(num_learners=0)
        with self.assertRaisesRegex(ValueError, "syncer_rank"):
            ProcessRegistry(num_learners=1, syncer_rank=-1)
        with self.assertRaisesRegex(ValueError, "syncer_rank"):
            ProcessRegistry(num_learners=1, syncer_rank=2)

    def test_rejects_invalid_lookup_inputs(self) -> None:
        registry = ProcessRegistry(num_learners=2)

        for learner_id in (True, "0"):
            with self.assertRaisesRegex(TypeError, "learner_id"):
                registry.rank_for_learner(learner_id)
        with self.assertRaisesRegex(ValueError, "learner_id"):
            registry.rank_for_learner(2)
        for rank in (True, "0"):
            with self.assertRaisesRegex(TypeError, "rank"):
                registry.learner_for_rank(rank)
        with self.assertRaisesRegex(ValueError, "rank"):
            registry.learner_for_rank(3)


if __name__ == "__main__":
    run_tests()
