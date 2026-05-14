"""Tests for Decoupled DiLoCo event logs."""

from __future__ import annotations

import dataclasses
import json
import math
import pathlib
import tempfile

from torch.distributed._composable.experimental.decoupled_diloco.config import (
    DilocoConfig,
    FragmentConfig,
    config_fingerprint,
    config_to_log_dict,
)
from torch.distributed._composable.experimental.decoupled_diloco.event_log import (
    EventLog,
)
from torch.testing._internal.common_utils import TestCase, run_tests


class TestEventLog(TestCase):
    def test_records_have_process_local_sequence_numbers(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "events.jsonl"
            with EventLog(path, "learner_0") as log:
                log.log("inner_step", step=1)
                log.log("fragment_sent", fragment_id=0)

            records = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual([record["seq"] for record in records], [0, 1])
        self.assertEqual(records[0]["event"], "inner_step")
        self.assertEqual(records[0]["step"], 1)
        self.assertEqual(records[1]["event"], "fragment_sent")
        self.assertEqual(records[1]["fragment_id"], 0)
        self.assertEqual(records[1]["tag"], "learner_0")

    def test_append_continues_existing_sequence_numbers(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "events.jsonl"
            with EventLog(path, "learner_0") as log:
                log.log("inner_step", step=1)
            with EventLog(path, "learner_0") as log:
                log.log("inner_step", step=2)

            records = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual([record["seq"] for record in records], [0, 1])
        self.assertEqual([record["step"] for record in records], [1, 2])

    def test_append_ignores_corrupt_sequence_numbers(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "events.jsonl"
            path.write_text(
                "\n".join(
                    (
                        json.dumps({"seq": -3, "event": "bad_negative"}),
                        json.dumps({"seq": True, "event": "bad_bool"}),
                        json.dumps(["not", "an", "object"]),
                        json.dumps({"seq": 4, "event": "valid"}),
                    )
                )
                + "\n",
                encoding="utf-8",
            )

            with EventLog(path, "learner_0") as log:
                log.log("inner_step", step=1)

            records = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(records[-1]["seq"], 5)

    def test_reserved_metadata_fields_raise(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "events.jsonl"
            with EventLog(path, "learner_0") as log:
                with self.assertRaisesRegex(ValueError, "reserved event log fields"):
                    log.log("inner_step", seq=7)

    def test_blank_process_tag_raises(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "events.jsonl"
            with self.assertRaisesRegex(ValueError, "process_tag"):
                EventLog(path, " ")

    def test_whitespace_padded_process_tag_raises(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "events.jsonl"
            with self.assertRaisesRegex(ValueError, "whitespace"):
                EventLog(path, " learner_0")

    def test_non_string_process_tag_raises(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "events.jsonl"
            with self.assertRaisesRegex(TypeError, "process_tag"):
                EventLog(path, object())

    def test_event_log_path_is_validated(self) -> None:
        with self.assertRaisesRegex(TypeError, "path"):
            EventLog(object(), "learner_0")
        with self.assertRaisesRegex(ValueError, "path"):
            EventLog("", "learner_0")
        with self.assertRaisesRegex(ValueError, "path"):
            EventLog(pathlib.Path(" "), "learner_0")
        with self.assertRaisesRegex(ValueError, "whitespace"):
            EventLog(" events.jsonl", "learner_0")
        with self.assertRaisesRegex(ValueError, "whitespace"):
            EventLog(pathlib.Path(" events.jsonl"), "learner_0")

    def test_event_log_rejects_pathlike_values_resolving_to_bytes(self) -> None:
        class BytesPath:
            def __fspath__(self) -> bytes:
                return b"events.jsonl"

        with self.assertRaisesRegex(TypeError, "path"):
            EventLog(BytesPath(), "learner_0")

    def test_blank_event_name_raises(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "events.jsonl"
            with EventLog(path, "learner_0") as log:
                with self.assertRaisesRegex(ValueError, "event"):
                    log.log(" ")

    def test_whitespace_padded_event_name_raises(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "events.jsonl"
            with EventLog(path, "learner_0") as log:
                with self.assertRaisesRegex(ValueError, "whitespace"):
                    log.log(" inner_step")

    def test_non_string_event_name_raises(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "events.jsonl"
            with EventLog(path, "learner_0") as log:
                with self.assertRaisesRegex(TypeError, "event"):
                    log.log(object())

    def test_nonfinite_float_fields_are_json_safe(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "events.jsonl"
            with EventLog(path, "learner_0") as log:
                log.log(
                    "inner_step",
                    loss=float("nan"),
                    nested={"values": [float("inf"), float("-inf")]},
                )

            record = json.loads(path.read_text(encoding="utf-8"))

        self.assertEqual(record["loss"], "nan")
        self.assertEqual(record["nested"]["values"], ["inf", "-inf"])

    def test_nonfinite_float_dict_keys_are_json_safe(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "events.jsonl"
            with EventLog(path, "learner_0") as log:
                log.log("fragment_round", weights={float("nan"): 1.0})

            record = json.loads(path.read_text(encoding="utf-8"))

        self.assertEqual(record["weights"], {"nan": 1.0})

    def test_dict_keys_are_normalized_for_json(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "events.jsonl"
            with EventLog(path, "learner_0") as log:
                log.log("fragment_round", weights={1: 0.5})

            record = json.loads(path.read_text(encoding="utf-8"))

        self.assertEqual(record["weights"], {"1": 0.5})

    def test_ambiguous_dict_keys_raise_without_consuming_sequence(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "events.jsonl"
            with EventLog(path, "learner_0") as log:
                with self.assertRaisesRegex(ValueError, "collide"):
                    log.log("fragment_round", weights={1: 0.5, "1": 0.25})
                log.log("inner_step", step=1)

            record = json.loads(path.read_text(encoding="utf-8"))

        self.assertEqual(record["seq"], 0)
        self.assertEqual(record["event"], "inner_step")

    def test_log_after_close_raises_without_consuming_sequence(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "events.jsonl"
            log = EventLog(path, "learner_0")
            log.close()
            with self.assertRaisesRegex(RuntimeError, "closed"):
                log.log("inner_step", step=1)
            log.close()

            with EventLog(path, "learner_0") as reopened:
                reopened.log("inner_step", step=2)

            record = json.loads(path.read_text(encoding="utf-8"))

        self.assertEqual(record["seq"], 0)
        self.assertEqual(record["step"], 2)


class TestConfigLog(TestCase):
    def _make_config(self, tmpdir: pathlib.Path) -> DilocoConfig:
        return DilocoConfig(
            num_learners_M=1,
            quorum_K=1,
            max_grace_window_s=0.0,
            outer_lr=0.1,
            outer_momentum=0.9,
            use_rda=True,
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
            checkpoint_dir=tmpdir / "ckpt",
            event_log_dir=tmpdir / "events",
        )

    def test_config_to_log_dict_is_json_safe(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = self._make_config(pathlib.Path(d))
            logged = config_to_log_dict(cfg)

        json.dumps(logged)
        self.assertEqual(logged["checkpoint_dir"], str(cfg.checkpoint_dir))
        self.assertEqual(logged["fragments"][0]["param_names"], ["p"])

    def test_config_fingerprint_is_stable(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = self._make_config(pathlib.Path(d))

        self.assertEqual(config_fingerprint(cfg), config_fingerprint(cfg))
        self.assertEqual(len(config_fingerprint(cfg)), 64)

    def test_config_log_helpers_reject_non_config(self) -> None:
        for helper in (config_to_log_dict, config_fingerprint):
            with self.assertRaisesRegex(TypeError, "DilocoConfig"):
                helper(object())

    def test_unsupported_learner_sync_backend_raises(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, "learner_sync_backend"):
                DilocoConfig(
                    num_learners_M=1,
                    quorum_K=1,
                    max_grace_window_s=0.0,
                    outer_lr=0.1,
                    outer_momentum=0.9,
                    use_rda=True,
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
                    checkpoint_dir=pathlib.Path(d) / "ckpt",
                    event_log_dir=pathlib.Path(d) / "events",
                    learner_sync_backend="nccl",
                )

    def test_invalid_rendezvous_config_raises(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = self._make_config(pathlib.Path(d))

        with self.assertRaisesRegex(ValueError, "syncer_port"):
            dataclasses.replace(cfg, syncer_port=0)
        with self.assertRaisesRegex(ValueError, "bootstrap_timeout_s"):
            dataclasses.replace(cfg, bootstrap_timeout_s=0.0)

    def test_blank_syncer_host_raises(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = self._make_config(pathlib.Path(d))

        with self.assertRaisesRegex(ValueError, "syncer_host"):
            dataclasses.replace(cfg, syncer_host=" ")

    def test_nonfinite_float_config_raises(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = self._make_config(pathlib.Path(d))

        for field_name in (
            "max_grace_window_s",
            "outer_lr",
            "outer_momentum",
            "heartbeat_interval_s",
            "learner_timeout_s",
            "bootstrap_timeout_s",
        ):
            with self.subTest(field_name=field_name):
                with self.assertRaisesRegex(ValueError, field_name):
                    dataclasses.replace(cfg, **{field_name: math.inf})

    def test_blank_fragment_param_name_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "param_names"):
            FragmentConfig(
                fragment_id=0,
                sync_period_H=4,
                stagger_offset_t=0,
                overlap_tau=1,
                param_names=(" ",),
            )

    def test_fragment_param_names_must_be_tuple(self) -> None:
        with self.assertRaisesRegex(TypeError, "param_names"):
            FragmentConfig(
                fragment_id=0,
                sync_period_H=4,
                stagger_offset_t=0,
                overlap_tau=1,
                param_names=["p"],
            )

    def test_negative_fragment_id_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "fragment_id"):
            FragmentConfig(
                fragment_id=-1,
                sync_period_H=4,
                stagger_offset_t=0,
                overlap_tau=1,
                param_names=("p",),
            )

    def test_duplicate_fragment_param_name_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "param_names"):
            FragmentConfig(
                fragment_id=0,
                sync_period_H=4,
                stagger_offset_t=0,
                overlap_tau=1,
                param_names=("p", "p"),
            )

    def test_fragments_must_be_tuple(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(TypeError, "fragments"):
                DilocoConfig(
                    num_learners_M=1,
                    quorum_K=1,
                    max_grace_window_s=0.0,
                    outer_lr=0.1,
                    outer_momentum=0.9,
                    use_rda=True,
                    use_nesterov=True,
                    heartbeat_interval_s=1.0,
                    learner_timeout_s=10.0,
                    fragments=[
                        FragmentConfig(
                            fragment_id=0,
                            sync_period_H=4,
                            stagger_offset_t=0,
                            overlap_tau=1,
                            param_names=("p",),
                        )
                    ],
                    syncer_host="127.0.0.1",
                    syncer_port=29400,
                    checkpoint_dir=pathlib.Path(d) / "ckpt",
                    event_log_dir=pathlib.Path(d) / "events",
                )


if __name__ == "__main__":
    run_tests()
