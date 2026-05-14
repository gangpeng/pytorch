"""Append-only JSONL event log.

Thread-safe via a single lock around fsync-less appends. One file per
process. Sufficient for postmortem; not a full event tape yet.
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import threading
import time
from typing import Any


_RESERVED_FIELDS = frozenset(("seq", "ts", "monotonic", "tag", "event", "pid"))


def _validate_name(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not value.strip():
        raise ValueError(f"{name} must be non-empty")
    if value != value.strip():
        raise ValueError(f"{name} must not have surrounding whitespace")
    return value


def _validate_path(value: object, name: str) -> pathlib.Path:
    if not isinstance(value, (str, os.PathLike)):
        raise TypeError(f"{name} must be a path-like object")
    path = os.fspath(value)
    if not isinstance(path, str):
        raise TypeError(f"{name} must resolve to a string path")
    if not path.strip():
        raise ValueError(f"{name} must be non-empty")
    if path != path.strip():
        raise ValueError(f"{name} must not have surrounding whitespace")
    return pathlib.Path(value)


def _next_seq(path: pathlib.Path) -> int:
    if not path.exists():
        return 0
    seq = -1
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(record, dict):
                continue
            value = record.get("seq")
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                seq = max(seq, value)
    return seq + 1


def _json_safe_key(value: Any) -> str:
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return str(value)


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for k, v in value.items():
            safe_key = _json_safe_key(k)
            if safe_key in result:
                raise ValueError(
                    f"dict keys {k!r} collide after JSON normalization"
                )
            result[safe_key] = _json_safe(v)
        return result
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


class EventLog:
    def __init__(self, path: pathlib.Path, process_tag: str) -> None:
        process_tag = _validate_name(process_tag, "process_tag")
        self._path = _validate_path(path, "path")
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._tag = process_tag
        self._lock = threading.Lock()
        self._seq = _next_seq(self._path)
        # Open in line-buffered append mode.
        self._fh = open(self._path, "a", buffering=1, encoding="utf-8")
        self._closed = False

    def log(self, event: str, **fields: Any) -> None:
        event = _validate_name(event, "event")
        reserved = _RESERVED_FIELDS.intersection(fields)
        if reserved:
            raise ValueError(f"reserved event log fields: {sorted(reserved)}")
        safe_fields = _json_safe(fields)
        with self._lock:
            if self._closed:
                raise RuntimeError("event log is closed")
            seq = self._seq
            self._seq += 1
            record = {
                "seq": seq,
                "ts": time.time(),
                "monotonic": time.monotonic(),
                "tag": self._tag,
                "event": event,
                "pid": os.getpid(),
                **safe_fields,
            }
            line = json.dumps(
                record, default=str, allow_nan=False, separators=(",", ":")
            )
            self._fh.write(line + "\n")

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._fh.close()
            except OSError:
                pass

    def __enter__(self) -> "EventLog":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
