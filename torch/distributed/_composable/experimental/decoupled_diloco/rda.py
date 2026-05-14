"""Streaming aggregation: weighted mean and Radial-Directional Averaging.

The syncer's hot path. Both aggregators are designed to accept deltas
one-at-a-time and fold them into running accumulators of size
O(|fragment|), never holding all M deltas simultaneously.
"""

from __future__ import annotations

import math

import torch


_EPS = 1e-12


def _validate_accumulator_dtype(dtype: torch.dtype) -> None:
    if not isinstance(dtype, torch.dtype):
        raise TypeError("aggregator dtype must be a torch.dtype")
    if not dtype.is_floating_point:
        raise ValueError(f"aggregator dtype must be floating point, got {dtype}")


def _validate_device(device: object) -> torch.device:
    if not isinstance(device, torch.device):
        raise TypeError("aggregator device must be a torch.device")
    return device


def _validate_real(value: object, name: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    return value


def _validate_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    return value


def _validate_delta_and_weight(delta: torch.Tensor, weight: float) -> bool:
    if not isinstance(delta, torch.Tensor):
        raise TypeError("delta must be a Tensor")
    if not delta.dtype.is_floating_point:
        raise ValueError(f"delta dtype must be floating point, got {delta.dtype}")
    weight = _validate_real(weight, "weight")
    if not math.isfinite(weight):
        raise ValueError(f"weight must be finite; got {weight}")
    if weight < 0:
        raise ValueError(f"weight must be >= 0; got {weight}")
    if weight == 0.0:
        return False
    if not torch.isfinite(delta).all().item():
        raise ValueError("delta must contain only finite values")
    return True


def _validate_delta_layout(delta: torch.Tensor, accum: torch.Tensor) -> None:
    if delta.shape != accum.shape:
        raise ValueError(
            f"delta shape {tuple(delta.shape)} != accum shape {tuple(accum.shape)}"
        )
    if delta.dtype != accum.dtype:
        raise ValueError(f"delta dtype {delta.dtype} != accum dtype {accum.dtype}")
    if delta.device != accum.device:
        raise ValueError(f"delta device {delta.device} != accum device {accum.device}")


class StreamingMeanAggregator:
    """Token-weighted streaming mean."""

    def __init__(self, numel: int, dtype: torch.dtype, device: torch.device) -> None:
        numel = _validate_int(numel, "numel")
        if numel <= 0:
            raise ValueError(f"numel must be > 0, got {numel}")
        _validate_accumulator_dtype(dtype)
        device = _validate_device(device)
        self._accum = torch.zeros(numel, dtype=dtype, device=device)
        self._weight_sum = 0.0
        self._count = 0

    def add(self, delta: torch.Tensor, weight: float) -> None:
        if not _validate_delta_and_weight(delta, weight):
            return
        _validate_delta_layout(delta, self._accum)
        self._accum.add_(delta, alpha=weight)
        self._weight_sum += weight
        self._count += 1

    def finalize(self) -> torch.Tensor:
        if self._weight_sum <= 0:
            raise RuntimeError("no deltas were added")
        return self._accum / self._weight_sum

    @property
    def count(self) -> int:
        return self._count


class StreamingRDAAggregator:
    """Radial-Directional Averaging.

    Decomposes each delta into magnitude (||delta||) and direction
    (delta / ||delta||). Token-weighted streaming averages of both are
    recomposed at finalize().

    A zero-norm delta contributes nothing to the direction accumulator
    but still contributes its zero norm (so a fully-idle learner pulls
    the aggregated magnitude toward zero).
    """

    def __init__(self, numel: int, dtype: torch.dtype, device: torch.device) -> None:
        numel = _validate_int(numel, "numel")
        if numel <= 0:
            raise ValueError(f"numel must be > 0, got {numel}")
        _validate_accumulator_dtype(dtype)
        device = _validate_device(device)
        self._direction_sum = torch.zeros(numel, dtype=dtype, device=device)
        self._weighted_norm_sum = 0.0
        self._weight_sum = 0.0
        self._count = 0

    def add(self, delta: torch.Tensor, weight: float) -> None:
        if not _validate_delta_and_weight(delta, weight):
            return
        _validate_delta_layout(delta, self._direction_sum)
        norm = float(delta.norm().item())
        self._weight_sum += weight
        self._weighted_norm_sum += weight * norm
        self._count += 1
        if norm > _EPS:
            # direction_sum += weight * (delta / norm) without allocating.
            self._direction_sum.add_(delta, alpha=weight / norm)

    def finalize(self) -> torch.Tensor:
        if self._weight_sum <= 0:
            raise RuntimeError("no deltas were added")
        mean_norm = self._weighted_norm_sum / self._weight_sum
        dir_norm = float(self._direction_sum.norm().item())
        if dir_norm <= _EPS:
            # All deltas cancelled to zero direction; return a zero tensor
            # of the right shape rather than risking 0/0.
            return torch.zeros_like(self._direction_sum)
        return self._direction_sum * (mean_norm / dir_norm)

    @property
    def count(self) -> int:
        return self._count


def token_weight(tokens: int, steps: int) -> float:
    """w = tokens * (tokens / steps).

    Quantity (tokens) times quality (tokens per step). If steps == 0
    we treat the contribution as having weight 0 (cannot evaluate
    quality) — the learner is effectively skipped for this round.
    """
    tokens = _validate_int(tokens, "tokens")
    steps = _validate_int(steps, "steps")
    if tokens < 0 or steps < 0:
        raise ValueError("tokens and steps must be >= 0")
    if steps == 0 or tokens == 0:
        return 0.0
    try:
        tokens_f = float(tokens)
        weight = tokens_f * (tokens_f / float(steps))
    except OverflowError as e:
        raise ValueError("token weight must be finite") from e
    if not math.isfinite(weight):
        raise ValueError("token weight must be finite")
    return weight
