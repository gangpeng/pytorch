"""End-to-end example: train a tiny LM with Decoupled DiLoCo + FSDP2.

Run with:
    python -m torch.distributed._composable.experimental.\
        decoupled_diloco.examples.train_nano_lm

The script is launched once; depending on the DILOCO_ROLE env var
(set by launch.py) it dispatches to syncer_main() or learner_main().

This is a research example: small model, small data, just enough to
exercise the moving parts on a single host.
"""

from __future__ import annotations

import contextlib
import copy
import logging
import os
import pathlib
import sys
import tempfile
from collections.abc import Iterator

import torch
import torch.distributed as dist
import torch.nn as nn

from torch.distributed._composable.experimental.decoupled_diloco import (
    DilocoConfig,
)
from torch.distributed._composable.experimental.decoupled_diloco.checkpoint import (
    load_learner,
    save_learner,
)
from torch.distributed._composable.experimental.decoupled_diloco.event_log import (
    EventLog,
)
from torch.distributed._composable.experimental.decoupled_diloco.fragments import (
    plan_fragments,
)
from torch.distributed._composable.experimental.decoupled_diloco.launch import (
    LaunchSpec,
    launch,
)
from torch.distributed._composable.experimental.decoupled_diloco.learner import (
    DilocoLearner,
    LearnerComm,
    infer_num_tokens,
)
from torch.distributed._composable.experimental.decoupled_diloco.syncer import (
    FragmentSpec,
    Syncer,
)


_log = logging.getLogger(__name__)


class TinyLM(nn.Module):
    def __init__(self, vocab_size: int = 64, hidden: int = 32) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden)
        self.linear1 = nn.Linear(hidden, hidden)
        self.linear2 = nn.Linear(hidden, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x)
        h = torch.relu(self.linear1(h))
        return self.linear2(h)


class RandomTokenIterator:
    def __init__(
        self,
        vocab_size: int = 64,
        batch_size: int = 8,
        seed: int = 0,
    ) -> None:
        self._vocab_size = _positive_int(vocab_size, "vocab_size")
        self._batch_size = _positive_int(batch_size, "batch_size")
        seed = _nonnegative_int(seed, "seed")
        self._generator = torch.Generator()
        self._generator.manual_seed(seed)
        self._batches_yielded = 0

    def next(self) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.randint(
            0,
            self._vocab_size,
            (self._batch_size,),
            generator=self._generator,
        )
        target = torch.randint(
            0,
            self._vocab_size,
            (self._batch_size,),
            generator=self._generator,
        )
        self._batches_yielded += 1
        return x, target

    def state_dict(self) -> dict[str, object]:
        return {
            "vocab_size": self._vocab_size,
            "batch_size": self._batch_size,
            "batches_yielded": self._batches_yielded,
            "generator_state": self._generator.get_state(),
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        if not isinstance(state, dict):
            raise TypeError("data_iter_state must be a dict")
        required = {"vocab_size", "batch_size", "batches_yielded", "generator_state"}
        missing = required.difference(state)
        if missing:
            raise ValueError(
                f"data_iter_state missing fields: {sorted(missing)}"
            )
        vocab_size = _positive_int(state["vocab_size"], "data_iter_state vocab_size")
        batch_size = _positive_int(state["batch_size"], "data_iter_state batch_size")
        if vocab_size != self._vocab_size:
            raise ValueError(
                f"data_iter_state vocab_size {vocab_size} != {self._vocab_size}"
            )
        if batch_size != self._batch_size:
            raise ValueError(
                f"data_iter_state batch_size {batch_size} != {self._batch_size}"
            )
        batches_yielded = _nonnegative_int(
            state["batches_yielded"],
            "data_iter_state batches_yielded",
        )
        generator_state = state["generator_state"]
        if not isinstance(generator_state, torch.Tensor):
            raise TypeError("data_iter_state generator_state must be a Tensor")
        if generator_state.dtype != torch.uint8 or generator_state.dim() != 1:
            raise ValueError("data_iter_state generator_state must be 1D uint8")
        self._generator.set_state(generator_state)
        self._batches_yielded = batches_yielded


def _positive_int(value: object, name: str) -> int:
    value = _nonnegative_int(value, name)
    if value <= 0:
        raise ValueError(f"{name} must be > 0, got {value}")
    return value


def _nonnegative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _build_model() -> nn.Module:
    return TinyLM()


def _build_config(tmpdir: pathlib.Path, num_learners: int) -> DilocoConfig:
    model = _build_model()
    fragments = plan_fragments(
        named_numel=[(n, p.numel()) for n, p in model.named_parameters()],
        num_fragments=2,
        sync_period_H=10,
        overlap_tau=2,
    )
    return DilocoConfig(
        num_learners_M=num_learners,
        quorum_K=num_learners,
        max_grace_window_s=1.0,
        outer_lr=0.3,
        outer_momentum=0.9,
        use_rda=True,
        use_nesterov=True,
        heartbeat_interval_s=1.0,
        learner_timeout_s=10.0,
        fragments=fragments,
        syncer_host=os.environ.get("DILOCO_SYNCER_HOST", "127.0.0.1"),
        syncer_port=int(os.environ.get("DILOCO_SYNCER_PORT", "29400")),
        checkpoint_dir=tmpdir / "ckpts",
        event_log_dir=tmpdir / "events",
    )


@contextlib.contextmanager
def _example_run_dir() -> Iterator[pathlib.Path]:
    run_dir = os.environ.get("DILOCO_RUN_DIR")
    if run_dir is not None:
        path = pathlib.Path(run_dir)
        path.mkdir(parents=True, exist_ok=True)
        yield path
        return
    with tempfile.TemporaryDirectory() as d:
        yield pathlib.Path(d)


def _init_sync_pg(rank: int, world_size: int, host: str, port: int) -> None:
    os.environ["MASTER_ADDR"] = host
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(
        backend="gloo", rank=rank, world_size=world_size
    )


def _restore_learner_checkpoint(
    checkpoint: dict[str, object] | None,
    model: nn.Module,
    opt: torch.optim.Optimizer,
    learner: DilocoLearner,
    data_iter: RandomTokenIterator,
    event_log: EventLog,
) -> int:
    if checkpoint is None:
        return 0
    previous_model_state = copy.deepcopy(model.state_dict())
    previous_optimizer_state = copy.deepcopy(opt.state_dict())
    previous_fragment_state = copy.deepcopy(learner.fragment_state_dict())
    previous_data_iter_state = copy.deepcopy(data_iter.state_dict())
    try:
        model_state = checkpoint["model"]
        optimizer_state = checkpoint["optimizer"]
        fragment_state = checkpoint["fragment_state"]
        data_iter_state = checkpoint["data_iter_state"]
        step = checkpoint.get("step", 0)
        if isinstance(step, bool) or not isinstance(step, int):
            raise TypeError("checkpoint step must be an int")
        if step < 0:
            raise ValueError(f"checkpoint step must be >= 0, got {step}")
        model.load_state_dict(model_state)
        opt.load_state_dict(optimizer_state)
        learner.load_fragment_state_dict(fragment_state, require_resync=True)
        data_iter.load_state_dict(data_iter_state)
        return step
    except (KeyError, TypeError, ValueError, RuntimeError) as e:
        try:
            model.load_state_dict(previous_model_state)
            opt.load_state_dict(previous_optimizer_state)
            learner.load_fragment_state_dict(previous_fragment_state)
            data_iter.load_state_dict(previous_data_iter_state)
        except Exception:  # noqa: BLE001
            _log.warning(
                "failed to roll back learner checkpoint restore",
                exc_info=True,
            )
        try:
            event_log.log("learner_checkpoint_restore_failed", error=str(e))
        except Exception:  # noqa: BLE001
            _log.warning(
                "failed to write learner checkpoint restore event",
                exc_info=True,
            )
        return 0


def syncer_main() -> None:
    num_learners = int(os.environ["DILOCO_NUM_LEARNERS"])
    host = os.environ["DILOCO_SYNCER_HOST"]
    port = int(os.environ["DILOCO_SYNCER_PORT"])
    world_size = num_learners + 1
    _init_sync_pg(rank=0, world_size=world_size, host=host, port=port)

    with _example_run_dir() as tmpdir:
        cfg = _build_config(tmpdir, num_learners)
        # Build fragment specs and initial global theta from a fresh model.
        ref = _build_model()
        param_dict = dict(ref.named_parameters())
        specs: dict[int, FragmentSpec] = {}
        initial: dict[int, torch.Tensor] = {}
        for frag in cfg.fragments:
            numel = sum(int(param_dict[n].numel()) for n in frag.param_names)
            specs[frag.fragment_id] = FragmentSpec(
                fragment_id=frag.fragment_id,
                numel=numel,
                dtype=torch.float32,
                overlap_tau=frag.overlap_tau,
            )
            flat = torch.cat([
                param_dict[n].detach().reshape(-1).to(torch.float32)
                for n in frag.param_names
            ])
            initial[frag.fragment_id] = flat
        evt = EventLog(tmpdir / "syncer.jsonl", "syncer")
        syncer = Syncer(
            config=cfg,
            learner_sync_pg=dist.group.WORLD,
            syncer_rank=0,
            learner_ranks={i: i + 1 for i in range(num_learners)},
            fragment_specs=specs,
            initial_global_theta=initial,
            event_log=evt,
        )
        syncer.load_checkpoint()
        syncer.serve()
    dist.destroy_process_group()


def learner_main() -> None:
    num_learners = int(os.environ["DILOCO_NUM_LEARNERS"])
    learner_id = int(os.environ["DILOCO_LEARNER_ID"])
    host = os.environ["DILOCO_SYNCER_HOST"]
    port = int(os.environ["DILOCO_SYNCER_PORT"])
    world_size = num_learners + 1
    rank = learner_id + 1
    _init_sync_pg(rank=rank, world_size=world_size, host=host, port=port)

    with _example_run_dir() as tmpdir:
        cfg = _build_config(tmpdir, num_learners)
        model = _build_model()
        # NOTE: This example does *not* wrap in fully_shard. To exercise
        # FSDP2, do this on a real CUDA setup; the DilocoLearner falls
        # back gracefully to unwrapped modules for development.
        evt = EventLog(
            tmpdir / f"learner_{learner_id}.jsonl",
            f"learner_{learner_id}",
        )
        comm = LearnerComm(
            cfg=cfg,
            pg=dist.group.WORLD,
            learner_id=learner_id,
            syncer_rank=0,
            event_log=evt,
        )
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        data_iter = RandomTokenIterator()
        learner = DilocoLearner(
            model=model,
            cfg=cfg,
            comm=comm,
            intra_pg=None,
            is_pg_root=True,
        )
        start_step = 0
        checkpoint = load_learner(cfg.checkpoint_dir, learner_id, event_log=evt)
        start_step = _restore_learner_checkpoint(
            checkpoint,
            model,
            opt,
            learner,
            data_iter,
            evt,
        )
        learner.start()

        for step in range(start_step + 1, 101):
            try:
                x, target = data_iter.next()
                logits = model(x)
                loss = nn.functional.cross_entropy(logits, target)
                opt.zero_grad()
                loss.backward()
                opt.step()
                learner.on_inner_step(
                    step,
                    tokens_in_batch=infer_num_tokens(x),
                    loss=float(loss.detach().cpu()),
                )
                if step % 10 == 0:
                    save_learner(
                        cfg.checkpoint_dir,
                        learner_id,
                        {
                            "model": model.state_dict(),
                            "optimizer": opt.state_dict(),
                            "fragment_state": learner.fragment_state_dict(),
                            "data_iter_state": data_iter.state_dict(),
                            "step": step,
                        },
                        event_log=evt,
                    )
            except Exception as e:
                learner.handle_step_exception(e)

        learner.stop()
    dist.destroy_process_group()


def main() -> None:  # pragma: no cover - convenience
    logging.basicConfig(level=logging.INFO)
    role = os.environ.get("DILOCO_ROLE")
    if role == "syncer":
        syncer_main()
    elif role == "learner":
        learner_main()
    else:
        # Top-level: spawn 4 processes (1 syncer + 3 learners).
        with _example_run_dir() as tmpdir:
            os.environ["DILOCO_RUN_DIR"] = str(tmpdir)
            rc = launch(
                LaunchSpec(
                    num_learners=3,
                    gpus_per_learner=0,
                    syncer_host="127.0.0.1",
                    syncer_port=29400,
                    syncer_main=syncer_main,
                    learner_main=learner_main,
                    use_gpu=False,
                )
            )
        sys.exit(rc)


if __name__ == "__main__":  # pragma: no cover
    main()
