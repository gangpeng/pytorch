"""Decoupled DiLoCo prototype on top of FSDP2.

Research prototype implementing asynchronous, quorum-based cross-learner
synchronization. Each learner is internally a synchronous FSDP2 replica;
asynchrony lives between learners via a central Syncer.

Not a stable API. See the design doc in agent_space/.
"""

from torch.distributed._composable.experimental.decoupled_diloco.config import (
    DilocoConfig,
    FragmentConfig,
)
from torch.distributed._composable.experimental.decoupled_diloco.fragments import (
    plan_fragments,
)
from torch.distributed._composable.experimental.decoupled_diloco.registry import (
    BootstrapContext,
    ProcessRegistry,
)


__all__ = [
    "BootstrapContext",
    "DilocoConfig",
    "FragmentConfig",
    "ProcessRegistry",
    "plan_fragments",
]
