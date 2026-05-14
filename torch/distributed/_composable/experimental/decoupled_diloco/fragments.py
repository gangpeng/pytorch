"""Fragment planning via greedy bin-packing.

Partitions a model's named parameters into P fragments of roughly equal
total numel. Each fragment is assigned an evenly-staggered sync offset.

Fragments are *logical* partitions independent of FSDP2's
FSDPParamGroups; the learner maps fragment ownership at runtime.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable

from torch.distributed._composable.experimental.decoupled_diloco.config import (
    FragmentConfig,
)


def _validate_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    return value


def plan_fragments(
    named_numel: Iterable[tuple[str, int]],
    num_fragments: int,
    sync_period_H: int,
    overlap_tau: int,
) -> tuple[FragmentConfig, ...]:
    """Greedy longest-processing-time bin-packing.

    Sort parameters by descending numel, assign each to the currently
    lightest fragment. Stagger offsets are floor(p * H / P).
    """
    num_fragments = _validate_int(num_fragments, "num_fragments")
    sync_period_H = _validate_int(sync_period_H, "sync_period_H")
    overlap_tau = _validate_int(overlap_tau, "overlap_tau")
    if num_fragments <= 0:
        raise ValueError("num_fragments must be > 0")
    if sync_period_H <= 0:
        raise ValueError("sync_period_H must be > 0")
    if num_fragments > sync_period_H:
        raise ValueError(
            "num_fragments must be <= sync_period_H so stagger offsets are unique"
        )
    if not (0 < overlap_tau <= sync_period_H):
        raise ValueError("overlap_tau must be in (0, sync_period_H]")

    try:
        raw_items = list(named_numel)
    except TypeError as e:
        raise TypeError("named_numel must be iterable") from e
    items: list[tuple[str, int]] = []
    for item in raw_items:
        if not isinstance(item, tuple) or len(item) != 2:
            raise TypeError("named_numel entries must be (name, numel) tuples")
        items.append(item)
    if not items:
        raise ValueError("named_numel is empty")
    names = [name for name, _ in items]
    numels = [numel for _, numel in items]
    if not all(isinstance(name, str) for name in names):
        raise TypeError("parameter names must be strings")
    for numel in numels:
        _validate_int(numel, "numel")
    if any(numel <= 0 for numel in numels):
        raise ValueError("all numel values must be > 0")
    if any(not name.strip() for name in names):
        raise ValueError("parameter names must be non-empty")
    if any(name != name.strip() for name in names):
        raise ValueError("parameter names must not have surrounding whitespace")
    if len(set(names)) != len(names):
        raise ValueError("parameter names must be unique")
    if num_fragments > len(items):
        raise ValueError(
            f"num_fragments ({num_fragments}) exceeds number of parameters "
            f"({len(items)}); each fragment must own at least one param"
        )

    items.sort(key=lambda kv: (-kv[1], kv[0]))

    # Min-heap of (current_total_numel, fragment_id, params_list).
    heap: list[tuple[int, int, list[str]]] = [(0, p, []) for p in range(num_fragments)]
    heapq.heapify(heap)

    for name, numel in items:
        total, frag_id, params = heapq.heappop(heap)
        params.append(name)
        heapq.heappush(heap, (total + numel, frag_id, params))

    # Restore order by fragment_id and emit configs.
    by_id = sorted(((p, names) for _, p, names in heap), key=lambda kv: kv[0])
    fragments: list[FragmentConfig] = []
    for frag_id, names in by_id:
        if not names:
            # Shouldn't happen given the guard above, but be defensive.
            raise RuntimeError(f"fragment {frag_id} ended up empty")
        offset = (frag_id * sync_period_H) // num_fragments
        fragments.append(
            FragmentConfig(
                fragment_id=frag_id,
                sync_period_H=sync_period_H,
                stagger_offset_t=offset,
                overlap_tau=overlap_tau,
                param_names=tuple(sorted(names)),
            )
        )
    return tuple(fragments)
