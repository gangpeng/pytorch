"""Unit tests for fragments.plan_fragments."""

from __future__ import annotations

from torch.distributed._composable.experimental.decoupled_diloco.fragments import (
    plan_fragments,
)
from torch.testing._internal.common_utils import TestCase, run_tests


class TestFragments(TestCase):
    def test_basic_packing(self) -> None:
        items = [("a", 100), ("b", 90), ("c", 80), ("d", 70), ("e", 10)]
        fragments = plan_fragments(
            named_numel=items,
            num_fragments=2,
            sync_period_H=10,
            overlap_tau=2,
        )
        self.assertEqual(len(fragments), 2)
        # Verify every param is assigned exactly once.
        all_params: set[str] = set()
        for f in fragments:
            for name in f.param_names:
                self.assertNotIn(name, all_params)
                all_params.add(name)
        self.assertEqual(all_params, {n for n, _ in items})

    def test_balanced_packing(self) -> None:
        # Largest items should be split across fragments first.
        items = [("a", 100), ("b", 100), ("c", 100), ("d", 100)]
        fragments = plan_fragments(items, 2, 10, 2)
        totals = []
        for f in fragments:
            totals.append(sum(dict(items)[n] for n in f.param_names))
        self.assertEqual(totals, [200, 200])

    def test_stagger_offsets(self) -> None:
        items = [(f"p{i}", 10) for i in range(8)]
        fragments = plan_fragments(items, 4, 16, 4)
        # offsets should be 0, 4, 8, 12 for P=4, H=16.
        offsets = sorted(f.stagger_offset_t for f in fragments)
        self.assertEqual(offsets, [0, 4, 8, 12])

    def test_too_many_fragments_raises(self) -> None:
        items = [("a", 10), ("b", 20)]
        with self.assertRaises(ValueError):
            plan_fragments(items, 3, 10, 2)

    def test_more_fragments_than_sync_period_raises(self) -> None:
        items = [(f"p{i}", 10) for i in range(4)]
        with self.assertRaisesRegex(ValueError, "sync_period_H"):
            plan_fragments(items, 4, 3, 1)

    def test_integer_inputs_reject_bool_and_non_int(self) -> None:
        items = [("a", 10), ("b", 20)]
        for arg_index in range(3):
            args = [2, 10, 2]
            args[arg_index] = True
            with self.assertRaisesRegex(TypeError, "int"):
                plan_fragments(items, *args)
            args[arg_index] = "2"
            with self.assertRaisesRegex(TypeError, "int"):
                plan_fragments(items, *args)

    def test_zero_numel_rejected(self) -> None:
        items = [("a", 0), ("b", 10)]
        with self.assertRaises(ValueError):
            plan_fragments(items, 1, 10, 2)

    def test_numel_rejects_bool_and_non_int(self) -> None:
        with self.assertRaisesRegex(TypeError, "numel"):
            plan_fragments([("a", True)], 1, 10, 2)
        with self.assertRaisesRegex(TypeError, "numel"):
            plan_fragments([("a", "10")], 1, 10, 2)

    def test_duplicate_names_rejected(self) -> None:
        items = [("a", 10), ("a", 20)]
        with self.assertRaisesRegex(ValueError, "unique"):
            plan_fragments(items, 1, 10, 2)

    def test_non_string_names_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "names"):
            plan_fragments([(object(), 10)], 1, 10, 2)

    def test_malformed_named_numel_entries_rejected(self) -> None:
        for named_numel in (
            object(),
            [["a", 10]],
            [("a",)],
            [("a", 10, 20)],
        ):
            with self.assertRaisesRegex(TypeError, "named_numel"):
                plan_fragments(named_numel, 1, 10, 2)

    def test_blank_names_rejected(self) -> None:
        items = [(" ", 10), ("b", 20)]
        with self.assertRaisesRegex(ValueError, "non-empty"):
            plan_fragments(items, 1, 10, 2)

    def test_whitespace_padded_names_rejected(self) -> None:
        for name in (" a", "a ", "\ta"):
            with self.assertRaisesRegex(ValueError, "whitespace"):
                plan_fragments([(name, 10)], 1, 10, 2)

    def test_deterministic(self) -> None:
        items = [(f"p{i}", (i * 37) % 1000 + 1) for i in range(20)]
        f1 = plan_fragments(items, 4, 10, 2)
        f2 = plan_fragments(items, 4, 10, 2)
        for a, b in zip(f1, f2):
            self.assertEqual(a.param_names, b.param_names)
            self.assertEqual(a.stagger_offset_t, b.stagger_offset_t)

    def test_deterministic_for_equal_numel_with_different_input_order(self) -> None:
        items = [("d", 10), ("b", 10), ("a", 10), ("c", 10)]
        shuffled = list(reversed(items))

        f1 = plan_fragments(items, 2, 10, 2)
        f2 = plan_fragments(shuffled, 2, 10, 2)

        self.assertEqual(
            [fragment.param_names for fragment in f1],
            [fragment.param_names for fragment in f2],
        )

    def test_is_due(self) -> None:
        items = [(f"p{i}", 10) for i in range(2)]
        fragments = plan_fragments(items, 2, 10, 2)
        # fragment 0 at offset 0, fragment 1 at offset 5
        f0, f1 = fragments
        self.assertEqual(f0.stagger_offset_t, 0)
        self.assertEqual(f1.stagger_offset_t, 5)
        self.assertTrue(f0.is_due(10))
        self.assertFalse(f0.is_due(11))
        self.assertTrue(f1.is_due(15))
        self.assertFalse(f0.is_due(0))  # step 0 is excluded


if __name__ == "__main__":
    run_tests()
