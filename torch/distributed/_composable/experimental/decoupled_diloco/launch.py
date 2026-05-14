"""Single-node launcher for Decoupled DiLoCo.

Spawns one syncer process and `num_learners` learner processes, each
running `gpus_per_learner` GPUs internally via FSDP2.

This is a research convenience; production deployments will use their
own scheduler.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import math
import multiprocessing as mp
import os
import sys
import time
from collections.abc import Callable
from typing import Any

import torch

from torch.distributed._composable.experimental.decoupled_diloco.registry import (
    ProcessRegistry,
)


_log = logging.getLogger(__name__)
LEARNER_RESTART_EXIT_CODE = 13


def _set_visible_gpus(gpu_ids: list[int | str]) -> None:
    if not isinstance(gpu_ids, list):
        raise TypeError("gpu_ids must be a list")
    normalized_gpu_ids = []
    for gpu_id in gpu_ids:
        if isinstance(gpu_id, bool) or not isinstance(gpu_id, (int, str)):
            raise TypeError("gpu_ids must contain only ints or strings")
        if isinstance(gpu_id, int) and gpu_id < 0:
            raise ValueError("gpu_ids integer entries must be >= 0")
        if isinstance(gpu_id, str) and not gpu_id.strip():
            raise ValueError("gpu_ids must not contain blank strings")
        if isinstance(gpu_id, str) and gpu_id != gpu_id.strip():
            raise ValueError("gpu_ids entries must not have surrounding whitespace")
        if isinstance(gpu_id, str) and "," in gpu_id:
            raise ValueError("gpu_ids entries must not contain commas")
        normalized_gpu_ids.append(str(gpu_id).strip())
    if len(set(normalized_gpu_ids)) != len(normalized_gpu_ids):
        raise ValueError("gpu_ids entries must be unique")
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(normalized_gpu_ids)


def _visible_gpu_ids(n_visible: int) -> list[str]:
    n_visible = _validate_int(n_visible, "n_visible")
    if n_visible < 0:
        raise ValueError("n_visible must be >= 0")
    if n_visible == 0:
        return []
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        if not visible.strip():
            raise ValueError("CUDA_VISIBLE_DEVICES entries must be non-empty")
        raw_gpu_ids = visible.split(",")
        if any(not gpu.strip() for gpu in raw_gpu_ids):
            raise ValueError("CUDA_VISIBLE_DEVICES entries must be non-empty")
        if any(gpu != gpu.strip() for gpu in raw_gpu_ids):
            raise ValueError(
                "CUDA_VISIBLE_DEVICES entries must not have surrounding whitespace"
            )
        gpu_ids = [gpu.strip() for gpu in raw_gpu_ids]
        if len(set(gpu_ids)) != len(gpu_ids):
            raise ValueError("CUDA_VISIBLE_DEVICES entries must be unique")
        if len(gpu_ids) < n_visible:
            raise ValueError(
                "CUDA_VISIBLE_DEVICES has fewer entries than requested: "
                f"have {len(gpu_ids)}, need {n_visible}"
            )
        return gpu_ids[:n_visible]
    return [str(i) for i in range(n_visible)]


def _validate_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    return value


def _validate_real(value: object, name: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    return value


def _validate_optional_int(value: object, name: str) -> int | None:
    if value is None:
        return None
    return _validate_int(value, name)


def _validate_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool")
    return value


def _validate_processes(processes: object) -> list[mp.Process]:
    if not isinstance(processes, list):
        raise TypeError("processes must be a list")
    seen_process_ids: set[int] = set()
    for i, process in enumerate(processes):
        process_id = id(process)
        if process_id in seen_process_ids:
            raise ValueError("processes must not contain duplicate handles")
        seen_process_ids.add(process_id)
        if not isinstance(getattr(process, "name", None), str):
            raise TypeError(f"processes[{i}].name must be a string")
        for method_name in ("is_alive", "terminate", "join", "kill"):
            if not callable(getattr(process, method_name, None)):
                raise TypeError(f"processes[{i}].{method_name} must be callable")
    return processes


def _validate_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    return value


def _snapshot_env(keys: set[str]) -> dict[str, str | None]:
    return {key: os.environ.get(key) for key in keys}


def _restore_env(snapshot: dict[str, str | None]) -> None:
    for key, value in snapshot.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


def _validate_entry_inputs(
    syncer_host: str,
    syncer_port: int,
    num_learners: int,
    user_main: Callable[..., None],
    user_args: tuple,
) -> tuple[str, int, int]:
    syncer_host = _validate_str(syncer_host, "syncer_host")
    syncer_port = _validate_int(syncer_port, "syncer_port")
    num_learners = _validate_int(num_learners, "num_learners")
    if not syncer_host.strip():
        raise ValueError("syncer_host must be non-empty")
    if syncer_host != syncer_host.strip():
        raise ValueError("syncer_host must not have surrounding whitespace")
    if not (0 < syncer_port < 65536):
        raise ValueError(f"syncer_port must be in [1, 65535]; got {syncer_port}")
    if num_learners <= 0:
        raise ValueError("num_learners must be > 0")
    if not callable(user_main):
        raise TypeError("user_main must be callable")
    if not isinstance(user_args, tuple):
        raise TypeError("user_args must be a tuple")
    return syncer_host, syncer_port, num_learners


def _launcher_gpu_ids(spec: "LaunchSpec") -> list[str]:
    if not spec.use_gpu:
        return []
    needed = spec.num_learners * spec.gpus_per_learner
    if needed == 0:
        return []
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; pass --no-gpu to run on CPU")
    n_visible = torch.cuda.device_count()
    if n_visible < needed:
        raise RuntimeError(
            f"Not enough GPUs: have {n_visible}, need {needed}"
        )
    return _visible_gpu_ids(n_visible)


def _learner_entry(
    learner_id: int,
    gpu_ids: list[int | str],
    syncer_host: str,
    syncer_port: int,
    num_learners: int,
    user_main: Callable[..., None],
    user_args: tuple,
) -> None:
    learner_id = _validate_int(learner_id, "learner_id")
    if learner_id < 0:
        raise ValueError("learner_id must be >= 0")
    syncer_host, syncer_port, num_learners = _validate_entry_inputs(
        syncer_host,
        syncer_port,
        num_learners,
        user_main,
        user_args,
    )
    registry = ProcessRegistry(num_learners)
    env_updates = {
        **registry.learner_env(learner_id),
        **registry.rendezvous_env(syncer_host, syncer_port),
        "GPUS_FOR_LEARNER": ",".join(str(g) for g in gpu_ids),
    }
    env_snapshot = _snapshot_env(set(env_updates) | {"CUDA_VISIBLE_DEVICES"})
    try:
        _set_visible_gpus(gpu_ids)
        os.environ.update(env_updates)
        user_main(*user_args)
    except SystemExit:
        raise
    except Exception:
        _log.exception("learner %d crashed", learner_id)
        sys.exit(1)
    finally:
        _restore_env(env_snapshot)


def _syncer_entry(
    syncer_host: str,
    syncer_port: int,
    num_learners: int,
    user_main: Callable[..., None],
    user_args: tuple,
) -> None:
    syncer_host, syncer_port, num_learners = _validate_entry_inputs(
        syncer_host,
        syncer_port,
        num_learners,
        user_main,
        user_args,
    )
    registry = ProcessRegistry(num_learners)
    env_updates = {
        **registry.syncer_env(),
        **registry.rendezvous_env(syncer_host, syncer_port),
    }
    env_snapshot = _snapshot_env(set(env_updates))
    try:
        os.environ.update(env_updates)
        user_main(*user_args)
    except SystemExit:
        raise
    except Exception:
        _log.exception("syncer crashed")
        sys.exit(14)
    finally:
        _restore_env(env_snapshot)


@dataclasses.dataclass
class LaunchSpec:
    num_learners: int
    gpus_per_learner: int
    syncer_host: str
    syncer_port: int
    syncer_main: Callable[..., None]
    learner_main: Callable[..., None]
    syncer_args: tuple = ()
    learner_args: tuple = ()
    max_restarts_per_learner: int = 3
    use_gpu: bool = True

    def __post_init__(self) -> None:
        num_learners = _validate_int(self.num_learners, "num_learners")
        gpus_per_learner = _validate_int(
            self.gpus_per_learner, "gpus_per_learner"
        )
        syncer_port = _validate_int(self.syncer_port, "syncer_port")
        max_restarts_per_learner = _validate_int(
            self.max_restarts_per_learner, "max_restarts_per_learner"
        )
        syncer_host = _validate_str(self.syncer_host, "syncer_host")
        _validate_bool(self.use_gpu, "use_gpu")
        if num_learners <= 0:
            raise ValueError("num_learners must be > 0")
        if gpus_per_learner < 0:
            raise ValueError("gpus_per_learner must be >= 0")
        if not syncer_host.strip():
            raise ValueError("syncer_host must be non-empty")
        if syncer_host != syncer_host.strip():
            raise ValueError("syncer_host must not have surrounding whitespace")
        if not (0 < syncer_port < 65536):
            raise ValueError(
                f"syncer_port must be in [1, 65535]; got {self.syncer_port}"
            )
        if not callable(self.syncer_main):
            raise ValueError("syncer_main must be callable")
        if not callable(self.learner_main):
            raise ValueError("learner_main must be callable")
        if not isinstance(self.syncer_args, tuple):
            raise ValueError("syncer_args must be a tuple")
        if not isinstance(self.learner_args, tuple):
            raise ValueError("learner_args must be a tuple")
        if max_restarts_per_learner < 0:
            raise ValueError("max_restarts_per_learner must be >= 0")


def _should_restart_learner(
    exit_code: int | None,
    restart_count: int,
    max_restarts: int,
) -> bool:
    exit_code = _validate_optional_int(exit_code, "exit_code")
    restart_count = _validate_int(restart_count, "restart_count")
    max_restarts = _validate_int(max_restarts, "max_restarts")
    if restart_count < 0:
        raise ValueError("restart_count must be >= 0")
    if max_restarts < 0:
        raise ValueError("max_restarts must be >= 0")
    return (
        exit_code == LEARNER_RESTART_EXIT_CODE
        and restart_count < max_restarts
    )


def _is_terminal_learner_exit(
    exit_code: int | None,
    restart_count: int,
    max_restarts: int,
) -> bool:
    exit_code = _validate_optional_int(exit_code, "exit_code")
    restart_count = _validate_int(restart_count, "restart_count")
    max_restarts = _validate_int(max_restarts, "max_restarts")
    if restart_count < 0:
        raise ValueError("restart_count must be >= 0")
    if max_restarts < 0:
        raise ValueError("max_restarts must be >= 0")
    return exit_code == 0 or not _should_restart_learner(
        exit_code,
        restart_count,
        max_restarts,
    )


def _terminal_learner_exit_code(exit_code: int | None) -> int:
    exit_code = _validate_optional_int(exit_code, "exit_code")
    return 0 if exit_code == 0 else (exit_code or 1)


def _terminal_syncer_exit_code(exit_code: int | None) -> int:
    exit_code = _validate_optional_int(exit_code, "exit_code")
    return 0 if exit_code == 0 else (exit_code or 1)


def _terminate_processes(
    processes: list[mp.Process],
    join_timeout_s: float = 10.0,
) -> None:
    processes = _validate_processes(processes)
    join_timeout_s = _validate_real(join_timeout_s, "join_timeout_s")
    if join_timeout_s < 0 or not math.isfinite(join_timeout_s):
        raise ValueError("join_timeout_s must be finite and >= 0")
    for p in processes:
        if p.is_alive():
            try:
                p.terminate()
            except Exception:  # noqa: BLE001
                _log.warning("failed to terminate process %s", p.name, exc_info=True)
    for p in processes:
        try:
            p.join(timeout=join_timeout_s)
        except Exception:  # noqa: BLE001
            _log.warning("failed to join process %s", p.name, exc_info=True)
    for p in processes:
        if not p.is_alive():
            continue
        try:
            p.kill()
        except Exception:  # noqa: BLE001
            _log.warning("failed to kill process %s", p.name, exc_info=True)
            continue
        try:
            p.join(timeout=join_timeout_s)
        except Exception:  # noqa: BLE001
            _log.warning("failed to join killed process %s", p.name, exc_info=True)


def _join_exited_process(process: mp.Process) -> None:
    try:
        process.join(timeout=0.0)
    except Exception:  # noqa: BLE001
        _log.warning("failed to join exited process %s", process.name, exc_info=True)


def launch(spec: LaunchSpec) -> int:
    """Spawn syncer + learners; return process exit code."""
    if not isinstance(spec, LaunchSpec):
        raise TypeError("spec must be a LaunchSpec")
    all_gpus = _launcher_gpu_ids(spec)

    ctx = mp.get_context("spawn")
    syncer_proc = ctx.Process(
        target=_syncer_entry,
        args=(
            spec.syncer_host,
            spec.syncer_port,
            spec.num_learners,
            spec.syncer_main,
            spec.syncer_args,
        ),
        name="diloco-syncer",
    )

    learner_procs: list[mp.Process] = []
    learner_gpus: dict[int, list[str]] = {}
    learner_restart_counts: dict[int, int] = {}
    inactive_learners: set[int] = set()
    syncer_started = False
    try:
        syncer_proc.start()
        syncer_started = True
        for i in range(spec.num_learners):
            if spec.use_gpu and all_gpus:
                gpus = all_gpus[
                    i * spec.gpus_per_learner:(i + 1) * spec.gpus_per_learner
                ]
            else:
                gpus = []
            learner_gpus[i] = gpus
            learner_restart_counts[i] = 0
            p = ctx.Process(
                target=_learner_entry,
                args=(
                    i,
                    gpus,
                    spec.syncer_host,
                    spec.syncer_port,
                    spec.num_learners,
                    spec.learner_main,
                    spec.learner_args,
                ),
                name=f"diloco-learner-{i}",
            )
            p.start()
            learner_procs.append(p)
    except Exception:
        if syncer_started:
            _terminate_processes(learner_procs + [syncer_proc])
        raise

    # Supervise.
    exit_code = 0
    try:
        while True:
            if not syncer_proc.is_alive():
                _log.error("Syncer exited with code %d; tearing down learners",
                           syncer_proc.exitcode)
                exit_code = _terminal_syncer_exit_code(syncer_proc.exitcode)
                break
            all_dead = True
            for i, p in enumerate(list(learner_procs)):
                if i in inactive_learners:
                    continue
                if p.is_alive():
                    all_dead = False
                    continue
                # Learner exited.
                code = p.exitcode
                _log.warning("Learner %d exited with code %s", i, code)
                _join_exited_process(p)
                if code == 0:
                    inactive_learners.add(i)
                    continue  # clean exit, fine
                if not _should_restart_learner(
                    code,
                    learner_restart_counts[i],
                    spec.max_restarts_per_learner,
                ):
                    if code == LEARNER_RESTART_EXIT_CODE:
                        _log.error(
                            "Learner %d exceeded max_restarts (%d); leaving dead",
                            i,
                            spec.max_restarts_per_learner,
                        )
                        if exit_code == 0:
                            exit_code = _terminal_learner_exit_code(code)
                        inactive_learners.add(i)
                    else:
                        _log.error(
                            "Learner %d exited with non-restartable code %s",
                            i,
                            code,
                        )
                        exit_code = _terminal_learner_exit_code(code)
                        all_dead = True
                        break
                    continue
                learner_restart_counts[i] += 1
                _log.warning(
                    "Restarting learner %d (attempt %d)",
                    i, learner_restart_counts[i],
                )
                new_p = ctx.Process(
                    target=_learner_entry,
                    args=(
                        i,
                        learner_gpus[i],
                        spec.syncer_host,
                        spec.syncer_port,
                        spec.num_learners,
                        spec.learner_main,
                        spec.learner_args,
                    ),
                    name=f"diloco-learner-{i}",
                )
                new_p.start()
                learner_procs[i] = new_p
                all_dead = False
            if all_dead:
                _log.info("All learners exited; shutting down")
                break
            time.sleep(1.0)
    except KeyboardInterrupt:
        _log.info("KeyboardInterrupt; shutting down")
        exit_code = 130
    finally:
        _terminate_processes(learner_procs + [syncer_proc])
    return exit_code


def _build_launch_spec(args: argparse.Namespace, mod: Any) -> LaunchSpec:
    if not isinstance(args, argparse.Namespace):
        raise TypeError("args must be an argparse.Namespace")
    required_args = (
        "num_learners",
        "gpus_per_learner",
        "syncer_host",
        "syncer_port",
        "max_restarts_per_learner",
        "no_gpu",
    )
    for name in required_args:
        if not hasattr(args, name):
            raise TypeError(f"args must provide {name}")
    syncer_main = getattr(mod, "syncer_main", None)
    learner_main = getattr(mod, "learner_main", None)
    if not callable(syncer_main):
        raise TypeError("module must expose callable syncer_main")
    if not callable(learner_main):
        raise TypeError("module must expose callable learner_main")
    no_gpu = _validate_bool(getattr(args, "no_gpu"), "no_gpu")
    return LaunchSpec(
        num_learners=getattr(args, "num_learners"),
        gpus_per_learner=getattr(args, "gpus_per_learner"),
        syncer_host=getattr(args, "syncer_host"),
        syncer_port=getattr(args, "syncer_port"),
        syncer_main=syncer_main,
        learner_main=learner_main,
        max_restarts_per_learner=getattr(args, "max_restarts_per_learner"),
        use_gpu=not no_gpu,
    )


def main() -> None:  # pragma: no cover - convenience CLI
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-learners", type=int, required=True)
    parser.add_argument("--gpus-per-learner", type=int, default=1)
    parser.add_argument("--syncer-host", default="127.0.0.1")
    parser.add_argument("--syncer-port", type=int, default=29400)
    parser.add_argument("--max-restarts-per-learner", type=int, default=3)
    parser.add_argument("--no-gpu", action="store_true")
    parser.add_argument("--module", required=True,
                        help="Python module exposing syncer_main and learner_main")
    args = parser.parse_args()

    import importlib

    mod = importlib.import_module(args.module)
    rc = launch(_build_launch_spec(args, mod))
    sys.exit(rc)


if __name__ == "__main__":  # pragma: no cover
    main()
