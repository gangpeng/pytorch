"""Checkpointing for Decoupled DiLoCo.

- Per-learner: standard torch.distributed.checkpoint (DCP) of model +
  inner optimizer + fragment state. FSDP2 DTensor state dicts are
  handled natively by DCP.
- Syncer: plain torch.save of (global_theta, momentum, round_ids).

This module wraps both behind a uniform save/load API but does NOT
attempt to be transactional across all processes. v0.1 callers should
treat checkpoints as a best-effort durability layer.
"""

from __future__ import annotations

import logging
import os
import pathlib
import tempfile
from typing import Any

import torch


_log = logging.getLogger(__name__)


def _log_event(event_log: Any | None, event: str, **fields: Any) -> None:
    if event_log is not None:
        try:
            event_log.log(event, **fields)
        except Exception:  # noqa: BLE001
            _log.warning("failed to write checkpoint event %s", event, exc_info=True)


def syncer_checkpoint_path(checkpoint_dir: object) -> pathlib.Path:
    return _validate_checkpoint_dir(checkpoint_dir) / "syncer.pt"


def _validate_learner_id(learner_id: object) -> int:
    if isinstance(learner_id, bool) or not isinstance(learner_id, int):
        raise TypeError("learner_id must be an int")
    if learner_id < 0:
        raise ValueError(f"learner_id must be >= 0, got {learner_id}")
    return learner_id


def _validate_state(state: object) -> dict[str, Any]:
    if not isinstance(state, dict):
        raise TypeError("checkpoint state must be a dict")
    return state


def _validate_checkpoint_dir(checkpoint_dir: object) -> pathlib.Path:
    if not isinstance(checkpoint_dir, (str, os.PathLike)):
        raise TypeError("checkpoint_dir must be a path-like object")
    path = os.fspath(checkpoint_dir)
    if not isinstance(path, str):
        raise TypeError("checkpoint_dir must resolve to a string path")
    if not path.strip():
        raise ValueError("checkpoint_dir must be non-empty")
    if path != path.strip():
        raise ValueError("checkpoint_dir must not have surrounding whitespace")
    return pathlib.Path(checkpoint_dir)


def _atomic_torch_save(state: dict[str, Any], path: pathlib.Path) -> None:
    path = pathlib.Path(path)
    tmp_fd, tmp_path = tempfile.mkstemp(
        prefix=f"{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    os.close(tmp_fd)
    try:
        torch.save(state, tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _fallback_is_stale(
    pt: pathlib.Path,
    dcp_metadata: pathlib.Path,
    learner_id: int,
    event_log: Any | None,
) -> bool:
    try:
        fallback_mtime = pt.stat().st_mtime
        dcp_metadata_mtime = dcp_metadata.stat().st_mtime
    except OSError as e:
        _log_event(
            event_log,
            "learner_checkpoint_fallback_stat_failed",
            learner_id=learner_id,
            path=str(pt),
            dcp_metadata_path=str(dcp_metadata),
            error=str(e),
        )
        return True
    if fallback_mtime >= dcp_metadata_mtime:
        return False
    _log_event(
        event_log,
        "learner_checkpoint_fallback_stale",
        learner_id=learner_id,
        path=str(pt),
        dcp_metadata_path=str(dcp_metadata),
    )
    return True


def save_syncer(checkpoint_dir: pathlib.Path, state: dict[str, Any]) -> None:
    state = _validate_state(state)
    p = syncer_checkpoint_path(_validate_checkpoint_dir(checkpoint_dir))
    p.parent.mkdir(parents=True, exist_ok=True)
    _atomic_torch_save(state, p)


def load_syncer(
    checkpoint_dir: pathlib.Path,
    event_log: Any | None = None,
) -> dict[str, Any] | None:
    p = syncer_checkpoint_path(_validate_checkpoint_dir(checkpoint_dir))
    if not p.exists():
        return None
    try:
        return _validate_state(torch.load(p, map_location="cpu", weights_only=False))
    except Exception as e:
        _log_event(
            event_log,
            "syncer_checkpoint_load_failed",
            path=str(p),
            error=str(e),
        )
        raise


def learner_checkpoint_dir(
    checkpoint_dir: pathlib.Path, learner_id: int
) -> pathlib.Path:
    learner_id = _validate_learner_id(learner_id)
    return _validate_checkpoint_dir(checkpoint_dir) / f"learner_{learner_id}"


def save_learner(
    checkpoint_dir: pathlib.Path,
    learner_id: int,
    state: dict[str, Any],
    event_log: Any | None = None,
) -> None:
    state = _validate_state(state)
    d = learner_checkpoint_dir(checkpoint_dir, learner_id)
    try:
        d.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        _log_event(
            event_log,
            "learner_checkpoint_save_failed",
            learner_id=learner_id,
            error=str(e),
        )
        return
    # Try DCP first; fall back to torch.save if not available or model
    # state isn't sharded.
    dcp_saved = False
    try:
        import torch.distributed.checkpoint as dcp  # local import

        dcp.save(state, checkpoint_id=str(d))
        dcp_saved = True
    except Exception as e:
        _log_event(
            event_log,
            "learner_checkpoint_dcp_save_failed",
            learner_id=learner_id,
            error=str(e),
        )
    try:
        _atomic_torch_save(state, d / "state.pt")
    except Exception as fallback_error:
        event = (
            "learner_checkpoint_fallback_save_failed"
            if dcp_saved
            else "learner_checkpoint_save_failed"
        )
        _log_event(
            event_log,
            event,
            learner_id=learner_id,
            error=str(fallback_error),
        )


def load_learner(
    checkpoint_dir: pathlib.Path,
    learner_id: int,
    event_log: Any | None = None,
) -> dict[str, Any] | None:
    d = learner_checkpoint_dir(checkpoint_dir, learner_id)
    pt = d / "state.pt"
    dcp_metadata = d / ".metadata"
    if dcp_metadata.exists():
        try:
            import torch.distributed.checkpoint as dcp

            state: dict[str, Any] = {}
            dcp.load(state, checkpoint_id=str(d))
            if not state:
                _log_event(
                    event_log,
                    "learner_checkpoint_dcp_load_empty",
                    learner_id=learner_id,
                    path=str(d),
                )
            else:
                return state
        except Exception as e:
            _log_event(
                event_log,
                "learner_checkpoint_dcp_load_failed",
                learner_id=learner_id,
                path=str(d),
                error=str(e),
            )
    if pt.exists():
        if dcp_metadata.exists() and _fallback_is_stale(
            pt,
            dcp_metadata,
            learner_id,
            event_log,
        ):
            return None
        try:
            return _validate_state(
                torch.load(pt, map_location="cpu", weights_only=False)
            )
        except Exception as e:
            _log_event(
                event_log,
                "learner_checkpoint_load_failed",
                learner_id=learner_id,
                path=str(pt),
                error=str(e),
            )
            return None
    return None
