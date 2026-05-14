"""Unit tests for the rda module."""

from __future__ import annotations

import math

import torch

from torch.distributed._composable.experimental.decoupled_diloco.rda import (
    StreamingMeanAggregator,
    StreamingRDAAggregator,
    token_weight,
)
from torch.testing._internal.common_utils import TestCase, run_tests


class TestTokenWeight(TestCase):
    def test_basic(self) -> None:
        # 1000 tokens over 10 steps -> tokens=1000, quality=100 -> w=100_000.
        self.assertEqual(token_weight(1000, 10), 100_000.0)

    def test_zero_steps(self) -> None:
        self.assertEqual(token_weight(100, 0), 0.0)

    def test_zero_tokens(self) -> None:
        self.assertEqual(token_weight(0, 10), 0.0)

    def test_negative_raises(self) -> None:
        with self.assertRaises(ValueError):
            token_weight(-1, 10)
        with self.assertRaises(ValueError):
            token_weight(10, -1)

    def test_rejects_bool_and_non_int(self) -> None:
        for field_name, args in (
            ("tokens", (True, 1)),
            ("tokens", ("1", 1)),
            ("steps", (1, True)),
            ("steps", (1, "1")),
        ):
            with self.assertRaisesRegex(TypeError, field_name):
                token_weight(*args)

    def test_nonfinite_result_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "finite"):
            token_weight(10**309, 1)


class TestStreamingMean(TestCase):
    def test_numel_must_be_positive(self) -> None:
        with self.assertRaisesRegex(ValueError, "numel"):
            StreamingMeanAggregator(0, torch.float32, torch.device("cpu"))

    def test_numel_rejects_bool_and_non_int(self) -> None:
        for numel in (True, "1"):
            with self.assertRaisesRegex(TypeError, "numel"):
                StreamingMeanAggregator(numel, torch.float32, torch.device("cpu"))

    def test_dtype_must_be_floating_point(self) -> None:
        with self.assertRaisesRegex(ValueError, "floating point"):
            StreamingMeanAggregator(1, torch.int64, torch.device("cpu"))
        with self.assertRaisesRegex(TypeError, "torch.dtype"):
            StreamingMeanAggregator(1, "float32", torch.device("cpu"))

    def test_device_must_be_torch_device(self) -> None:
        with self.assertRaisesRegex(TypeError, "device"):
            StreamingMeanAggregator(1, torch.float32, "cpu")

    def test_uniform_weights(self) -> None:
        agg = StreamingMeanAggregator(3, torch.float32, torch.device("cpu"))
        agg.add(torch.tensor([1.0, 2.0, 3.0]), 1.0)
        agg.add(torch.tensor([4.0, 5.0, 6.0]), 1.0)
        result = agg.finalize()
        self.assertEqual(result.tolist(), [2.5, 3.5, 4.5])

    def test_weighted(self) -> None:
        agg = StreamingMeanAggregator(2, torch.float32, torch.device("cpu"))
        agg.add(torch.tensor([1.0, 1.0]), 1.0)
        agg.add(torch.tensor([3.0, 3.0]), 3.0)
        result = agg.finalize()
        # (1*1 + 3*3) / (1+3) = 10/4 = 2.5
        self.assertEqual(result.tolist(), [2.5, 2.5])

    def test_finalize_is_idempotent(self) -> None:
        agg = StreamingMeanAggregator(1, torch.float32, torch.device("cpu"))
        agg.add(torch.tensor([1.0]), 1.0)
        agg.add(torch.tensor([3.0]), 1.0)

        self.assertEqual(agg.finalize().item(), 2.0)
        self.assertEqual(agg.finalize().item(), 2.0)

    def test_zero_weight_skipped(self) -> None:
        agg = StreamingMeanAggregator(1, torch.float32, torch.device("cpu"))
        agg.add(torch.tensor([1.0]), 1.0)
        agg.add(torch.tensor([100.0]), 0.0)
        self.assertEqual(agg.count, 1)
        result = agg.finalize()
        self.assertEqual(result.item(), 1.0)

    def test_empty_raises(self) -> None:
        agg = StreamingMeanAggregator(1, torch.float32, torch.device("cpu"))
        with self.assertRaises(RuntimeError):
            agg.finalize()

    def test_shape_mismatch(self) -> None:
        agg = StreamingMeanAggregator(3, torch.float32, torch.device("cpu"))
        with self.assertRaises(ValueError):
            agg.add(torch.zeros(4), 1.0)

    def test_delta_dtype_must_match_accumulator(self) -> None:
        agg = StreamingMeanAggregator(1, torch.float32, torch.device("cpu"))
        with self.assertRaisesRegex(ValueError, "floating point"):
            agg.add(torch.ones(1, dtype=torch.int64), 1.0)
        with self.assertRaisesRegex(ValueError, "delta dtype"):
            agg.add(torch.ones(1, dtype=torch.float64), 1.0)

    def test_nonfinite_inputs_raise(self) -> None:
        agg = StreamingMeanAggregator(1, torch.float32, torch.device("cpu"))
        with self.assertRaisesRegex(ValueError, "weight"):
            agg.add(torch.ones(1), math.inf)
        with self.assertRaisesRegex(ValueError, "delta"):
            agg.add(torch.tensor([math.nan]), 1.0)

    def test_add_rejects_non_tensor_delta_and_non_real_weight(self) -> None:
        agg = StreamingMeanAggregator(1, torch.float32, torch.device("cpu"))
        with self.assertRaisesRegex(TypeError, "delta"):
            agg.add("not a tensor", 1.0)
        for weight in (True, "1.0"):
            with self.assertRaisesRegex(TypeError, "weight"):
                agg.add(torch.ones(1), weight)


class TestStreamingRDA(TestCase):
    def test_numel_must_be_positive(self) -> None:
        with self.assertRaisesRegex(ValueError, "numel"):
            StreamingRDAAggregator(0, torch.float32, torch.device("cpu"))

    def test_numel_rejects_bool_and_non_int(self) -> None:
        for numel in (True, "1"):
            with self.assertRaisesRegex(TypeError, "numel"):
                StreamingRDAAggregator(numel, torch.float32, torch.device("cpu"))

    def test_dtype_must_be_floating_point(self) -> None:
        with self.assertRaisesRegex(ValueError, "floating point"):
            StreamingRDAAggregator(1, torch.int64, torch.device("cpu"))
        with self.assertRaisesRegex(TypeError, "torch.dtype"):
            StreamingRDAAggregator(1, "float32", torch.device("cpu"))

    def test_device_must_be_torch_device(self) -> None:
        with self.assertRaisesRegex(TypeError, "device"):
            StreamingRDAAggregator(1, torch.float32, "cpu")

    def test_colinear_matches_mean(self) -> None:
        # If all deltas are scalar multiples of the same unit direction,
        # RDA should match weighted-mean exactly.
        u = torch.tensor([3.0, 4.0])  # norm=5
        deltas = [u * 1.0, u * 2.0, u * 3.0]
        weights = [1.0, 1.0, 1.0]

        agg_rda = StreamingRDAAggregator(2, torch.float32, torch.device("cpu"))
        agg_mean = StreamingMeanAggregator(2, torch.float32, torch.device("cpu"))
        for d, w in zip(deltas, weights):
            agg_rda.add(d.clone(), w)
            agg_mean.add(d.clone(), w)
        rda = agg_rda.finalize()
        mean = agg_mean.finalize()
        self.assertEqual(rda.tolist(), mean.tolist())

    def test_opposing_directions(self) -> None:
        # Two unit-norm deltas in opposite directions -> dir sum is zero
        # -> aggregator returns a zero tensor.
        agg = StreamingRDAAggregator(2, torch.float32, torch.device("cpu"))
        agg.add(torch.tensor([1.0, 0.0]), 1.0)
        agg.add(torch.tensor([-1.0, 0.0]), 1.0)
        result = agg.finalize()
        self.assertEqual(result.tolist(), [0.0, 0.0])

    def test_zero_norm_contribution(self) -> None:
        # A zero delta should reduce the mean magnitude but not the direction.
        agg = StreamingRDAAggregator(2, torch.float32, torch.device("cpu"))
        agg.add(torch.tensor([2.0, 0.0]), 1.0)
        agg.add(torch.zeros(2), 1.0)
        result = agg.finalize()
        # mean_norm = 1.0, direction is unit-x -> result = [1, 0]
        self.assertEqual(result.tolist(), [1.0, 0.0])

    def test_weighted(self) -> None:
        agg = StreamingRDAAggregator(1, torch.float32, torch.device("cpu"))
        agg.add(torch.tensor([4.0]), 1.0)
        agg.add(torch.tensor([2.0]), 3.0)
        # weighted norms: (1*4 + 3*2)/(1+3) = 10/4 = 2.5
        # directions all +1 -> result = 2.5
        result = agg.finalize()
        self.assertEqual(result.item(), 2.5)

    def test_finalize_is_idempotent(self) -> None:
        agg = StreamingRDAAggregator(1, torch.float32, torch.device("cpu"))
        agg.add(torch.tensor([4.0]), 1.0)
        agg.add(torch.tensor([2.0]), 3.0)

        self.assertEqual(agg.finalize().item(), 2.5)
        self.assertEqual(agg.finalize().item(), 2.5)

    def test_delta_dtype_must_match_accumulator(self) -> None:
        agg = StreamingRDAAggregator(1, torch.float32, torch.device("cpu"))
        with self.assertRaisesRegex(ValueError, "floating point"):
            agg.add(torch.ones(1, dtype=torch.int64), 1.0)
        with self.assertRaisesRegex(ValueError, "delta dtype"):
            agg.add(torch.ones(1, dtype=torch.float64), 1.0)

    def test_nonfinite_inputs_raise(self) -> None:
        agg = StreamingRDAAggregator(1, torch.float32, torch.device("cpu"))
        with self.assertRaisesRegex(ValueError, "weight"):
            agg.add(torch.ones(1), math.inf)
        with self.assertRaisesRegex(ValueError, "delta"):
            agg.add(torch.tensor([math.inf]), 1.0)

    def test_add_rejects_non_tensor_delta_and_non_real_weight(self) -> None:
        agg = StreamingRDAAggregator(1, torch.float32, torch.device("cpu"))
        with self.assertRaisesRegex(TypeError, "delta"):
            agg.add("not a tensor", 1.0)
        for weight in (True, "1.0"):
            with self.assertRaisesRegex(TypeError, "weight"):
                agg.add(torch.ones(1), weight)


if __name__ == "__main__":
    run_tests()
