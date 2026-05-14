"""Tests for Decoupled DiLoCo config validation."""

from __future__ import annotations

import pathlib

from torch.distributed._composable.experimental.decoupled_diloco.config import (
    DilocoConfig,
    FragmentConfig,
    config_fingerprint,
    config_to_log_dict,
)
from torch.testing._internal.common_utils import TestCase, run_tests


def _fragment(**kwargs: object) -> FragmentConfig:
    fields: dict[str, object] = {
        "fragment_id": 0,
        "sync_period_H": 4,
        "stagger_offset_t": 0,
        "overlap_tau": 1,
        "param_names": ("p",),
    }
    fields.update(kwargs)
    return FragmentConfig(**fields)


def _config(tmpdir: pathlib.Path, **kwargs: object) -> DilocoConfig:
    fields: dict[str, object] = {
        "num_learners_M": 2,
        "quorum_K": 1,
        "max_grace_window_s": 0.0,
        "outer_lr": 1.0,
        "outer_momentum": 0.0,
        "use_rda": False,
        "use_nesterov": False,
        "heartbeat_interval_s": 1.0,
        "learner_timeout_s": 10.0,
        "fragments": (_fragment(),),
        "syncer_host": "127.0.0.1",
        "syncer_port": 29400,
        "checkpoint_dir": tmpdir,
        "event_log_dir": tmpdir,
    }
    fields.update(kwargs)
    return DilocoConfig(**fields)


class TestConfigValidation(TestCase):
    def test_fragment_config_rejects_bool_integer_fields(self) -> None:
        for field in (
            "fragment_id",
            "sync_period_H",
            "stagger_offset_t",
            "overlap_tau",
        ):
            with self.assertRaisesRegex(TypeError, field):
                _fragment(**{field: True})

    def test_fragment_config_rejects_non_string_param_names(self) -> None:
        with self.assertRaisesRegex(TypeError, "param_names"):
            _fragment(param_names=(object(),))

    def test_fragment_config_rejects_surrounding_whitespace_param_names(self) -> None:
        for param_name in (" p", "p ", "\tp"):
            with self.assertRaisesRegex(ValueError, "whitespace"):
                _fragment(param_names=(param_name,))

    def test_fragment_config_is_due_rejects_non_integer_step(self) -> None:
        fragment = _fragment()
        for step in (True, "4"):
            with self.assertRaisesRegex(TypeError, "step"):
                fragment.is_due(step)

    def test_fragment_config_is_due_rejects_negative_step(self) -> None:
        with self.assertRaisesRegex(ValueError, "step"):
            _fragment().is_due(-1)

    def test_diloco_config_rejects_bool_integer_fields(self) -> None:
        tmpdir = pathlib.Path("unused")
        for field in (
            "num_learners_M",
            "quorum_K",
            "syncer_port",
            "max_restarts_per_learner",
            "periodic_resync_interval_rounds",
        ):
            with self.assertRaisesRegex(TypeError, field):
                _config(tmpdir, **{field: True})

    def test_diloco_config_rejects_non_bool_feature_flags(self) -> None:
        tmpdir = pathlib.Path("unused")
        for field in ("use_rda", "use_nesterov"):
            with self.assertRaisesRegex(TypeError, field):
                _config(tmpdir, **{field: 1})

    def test_diloco_config_rejects_non_real_numeric_fields(self) -> None:
        tmpdir = pathlib.Path("unused")
        for field in (
            "max_grace_window_s",
            "outer_lr",
            "outer_momentum",
            "heartbeat_interval_s",
            "learner_timeout_s",
            "bootstrap_timeout_s",
        ):
            with self.assertRaisesRegex(TypeError, field):
                _config(tmpdir, **{field: True})
            with self.assertRaisesRegex(TypeError, field):
                _config(tmpdir, **{field: "1.0"})

    def test_diloco_config_rejects_non_string_fields(self) -> None:
        tmpdir = pathlib.Path("unused")
        for field in ("syncer_host", "learner_sync_backend", "payload_dtype"):
            with self.assertRaisesRegex(TypeError, field):
                _config(tmpdir, **{field: object()})

    def test_diloco_config_rejects_whitespace_padded_syncer_host(self) -> None:
        with self.assertRaisesRegex(ValueError, "whitespace"):
            _config(pathlib.Path("unused"), syncer_host=" 127.0.0.1")

    def test_diloco_config_rejects_whitespace_padded_protocol_strings(self) -> None:
        tmpdir = pathlib.Path("unused")
        for field, value in (
            ("learner_sync_backend", " gloo"),
            ("payload_dtype", "float32 "),
        ):
            with self.assertRaisesRegex(ValueError, "whitespace"):
                _config(tmpdir, **{field: value})

    def test_diloco_config_rejects_blank_protocol_strings(self) -> None:
        tmpdir = pathlib.Path("unused")
        for field in ("learner_sync_backend", "payload_dtype"):
            with self.assertRaisesRegex(ValueError, "non-empty"):
                _config(tmpdir, **{field: ""})

    def test_diloco_config_rejects_non_path_fields(self) -> None:
        tmpdir = pathlib.Path("unused")
        for field in ("checkpoint_dir", "event_log_dir"):
            with self.assertRaisesRegex(TypeError, field):
                _config(tmpdir, **{field: object()})

    def test_diloco_config_rejects_blank_path_strings(self) -> None:
        tmpdir = pathlib.Path("unused")
        for field in ("checkpoint_dir", "event_log_dir"):
            with self.assertRaisesRegex(ValueError, field):
                _config(tmpdir, **{field: " "})
            with self.assertRaisesRegex(ValueError, field):
                _config(tmpdir, **{field: pathlib.Path(" ")})

    def test_diloco_config_rejects_whitespace_padded_path_strings(self) -> None:
        tmpdir = pathlib.Path("unused")
        for field in ("checkpoint_dir", "event_log_dir"):
            with self.assertRaisesRegex(ValueError, "whitespace"):
                _config(tmpdir, **{field: " ./relative"})
            with self.assertRaisesRegex(ValueError, "whitespace"):
                _config(tmpdir, **{field: pathlib.Path(" ./relative")})

    def test_diloco_config_rejects_pathlike_values_resolving_to_bytes(self) -> None:
        class BytesPath:
            def __fspath__(self) -> bytes:
                return b"unused"

        for field in ("checkpoint_dir", "event_log_dir"):
            with self.assertRaisesRegex(TypeError, field):
                _config(pathlib.Path("unused"), **{field: BytesPath()})

    def test_diloco_config_normalizes_pathlike_values_for_logging(self) -> None:
        class CustomPath:
            def __init__(self, path: str) -> None:
                self.path = path

            def __fspath__(self) -> str:
                return self.path

        config = _config(
            pathlib.Path("unused"),
            checkpoint_dir=CustomPath("checkpoint"),
            event_log_dir=CustomPath("events"),
        )

        self.assertEqual(config.checkpoint_dir, pathlib.Path("checkpoint"))
        self.assertEqual(config.event_log_dir, pathlib.Path("events"))
        self.assertEqual(config_to_log_dict(config)["checkpoint_dir"], "checkpoint")
        self.assertEqual(config_to_log_dict(config)["event_log_dir"], "events")
        self.assertIsInstance(config_fingerprint(config), str)

    def test_diloco_config_rejects_non_fragment_entries(self) -> None:
        with self.assertRaisesRegex(TypeError, "FragmentConfig"):
            _config(pathlib.Path("unused"), fragments=(object(),))


if __name__ == "__main__":
    run_tests()
