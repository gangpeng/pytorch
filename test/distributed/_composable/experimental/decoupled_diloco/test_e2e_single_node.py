"""End-to-end integration test for Decoupled DiLoCo over Gloo.

Spawns 1 syncer + 3 learners as a 4-rank Gloo process group. Each
learner sends a small fragment delta; the syncer commits an outer
round and broadcasts back. Verifies that the global theta converges
to the expected value when K=M and no faults occur.

Uses MultiProcessTestCase so it runs without requiring real GPUs.
"""

from __future__ import annotations

import pathlib
import tempfile
import time

import torch
import torch.distributed as dist

from torch.distributed._composable.experimental.decoupled_diloco.comm import (
    Header,
    MsgType,
    dtype_code,
    recv_msg,
    send_msg,
)
from torch.distributed._composable.experimental.decoupled_diloco.config import (
    DilocoConfig,
    FragmentConfig,
)
from torch.distributed._composable.experimental.decoupled_diloco.event_log import (
    EventLog,
)
from torch.distributed._composable.experimental.decoupled_diloco.syncer import (
    FragmentSpec,
    Syncer,
)
from torch.testing._internal.common_distributed import MultiProcessTestCase
from torch.testing._internal.common_utils import run_tests


SYNCER_RANK = 0


def _make_cfg(tmpdir: pathlib.Path, M: int = 3, K: int = 3) -> DilocoConfig:
    return DilocoConfig(
        num_learners_M=M,
        quorum_K=K,
        max_grace_window_s=0.5,
        outer_lr=1.0,
        outer_momentum=0.0,
        use_rda=False,
        use_nesterov=False,
        heartbeat_interval_s=0.5,
        learner_timeout_s=10.0,
        fragments=(
            FragmentConfig(
                fragment_id=0,
                sync_period_H=2,
                stagger_offset_t=0,
                overlap_tau=1,
                param_names=("p",),
            ),
        ),
        syncer_host="127.0.0.1",
        syncer_port=29400,
        checkpoint_dir=tmpdir,
        event_log_dir=tmpdir,
    )


class TestDecoupledDilocoE2E(MultiProcessTestCase):

    @property
    def world_size(self) -> int:
        return 4  # syncer + 3 learners

    def setUp(self) -> None:
        super().setUp()
        self._spawn_processes()

    def tearDown(self) -> None:
        super().tearDown()

    def _init_pg(self) -> None:
        # Use Gloo backend with file-based store (cross-platform).
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            backend="gloo",
            store=store,
            rank=self.rank,
            world_size=self.world_size,
        )

    def _run_syncer(self, tmpdir: pathlib.Path) -> torch.Tensor:
        cfg = _make_cfg(tmpdir)
        spec = FragmentSpec(
            fragment_id=0, numel=2, dtype=torch.float32, overlap_tau=1
        )
        learner_ranks = {i: i + 1 for i in range(cfg.num_learners_M)}
        syncer = Syncer(
            config=cfg,
            learner_sync_pg=dist.group.WORLD,
            syncer_rank=SYNCER_RANK,
            learner_ranks=learner_ranks,
            fragment_specs={0: spec},
            initial_global_theta={0: torch.zeros(2)},
            event_log=EventLog(tmpdir / "syncer.jsonl", "syncer"),
        )
        # Run in background so we can observe state.
        import threading
        t = threading.Thread(target=syncer.serve, name="syncer", daemon=True)
        t.start()

        # Wait until one round is committed (we'll check via snapshot).
        deadline = time.time() + 20.0
        last = syncer._aggregators[0].snapshot_global()
        while time.time() < deadline:
            cur = syncer._aggregators[0].snapshot_global()
            if syncer._aggregators[0].round_id >= 1:
                last = cur
                break
            time.sleep(0.1)

        syncer.stop()
        t.join(timeout=5.0)
        return last

    def _run_learner(self, learner_id: int, tmpdir: pathlib.Path) -> None:
        # 1) HELLO
        send_msg(
            dist.group.WORLD,
            SYNCER_RANK,
            Header(msg_type=MsgType.HELLO, learner_id=learner_id),
            payload=None,
        )
        # 2) Heartbeat once with tokens/steps so the weight is well-defined.
        send_msg(
            dist.group.WORLD,
            SYNCER_RANK,
            Header(
                msg_type=MsgType.HEARTBEAT,
                learner_id=learner_id,
                tokens=100,
                steps=10,
            ),
            payload=None,
        )
        # 3) FRAGMENT_DELTA: deltas are [learner_id, learner_id] so
        #    the mean delta is [1.0, 1.0] when learners 0,1,2 participate.
        delta = torch.tensor(
            [float(learner_id), float(learner_id)], dtype=torch.float32
        )
        send_msg(
            dist.group.WORLD,
            SYNCER_RANK,
            Header(
                msg_type=MsgType.FRAGMENT_DELTA,
                learner_id=learner_id,
                round=0,
                tokens=100,
                steps=10,
                fragment_id=0,
                payload_numel=delta.numel(),
                payload_dtype_code=dtype_code(delta.dtype),
            ),
            delta,
        )
        # 4) Receive the broadcast back.
        header, payload, _src = recv_msg(dist.group.WORLD, src=SYNCER_RANK)
        # Allow benign trailing messages (RESYNC etc.); we only assert
        # we got *something* with our fragment_id.
        assert header.fragment_id == 0
        # 5) GOODBYE
        send_msg(
            dist.group.WORLD,
            SYNCER_RANK,
            Header(msg_type=MsgType.GOODBYE, learner_id=learner_id),
            payload=None,
        )

    def test_one_round_converges(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            tmpdir = pathlib.Path(d)
            self._init_pg()
            try:
                if self.rank == SYNCER_RANK:
                    final = self._run_syncer(tmpdir)
                    # Equal-weight mean of [0,0], [1,1], [2,2] is [1,1].
                    # outer_lr=1, momentum=0, no Nesterov:
                    #   v = 0*0 + 1 = 1; theta -= 1 * 1 = -1.
                    self.assertTrue(torch.allclose(
                        final, torch.tensor([-1.0, -1.0]), atol=1e-5
                    ))
                else:
                    learner_id = self.rank - 1
                    self._run_learner(learner_id, tmpdir)
            finally:
                if dist.is_initialized():
                    dist.destroy_process_group()


if __name__ == "__main__":
    run_tests()
