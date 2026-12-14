"""Fixture-free checks for the #48 decision rule and provenance guard."""
import unittest

from scripts.bench.sequence_centre_eval import EDGES, REPS, checked, shift


class WaterComparison(unittest.TestCase):
    def test_strict_three_se_threshold(self):
        old = [-2, -1, 0, 1, 2]  # sample variance 2.5 in both arms: combined SE = 1
        for delta in (-4, -3, 0, 3, 4):
            new = [x + delta for x in old]
            self.assertEqual(shift(old, new), (delta, 1, abs(delta) == 4))

    def test_full_matching_arms_only(self):
        rows = [dict(leg="1.water", edge=edge, replicate=str(rep), source="old",
                     seed=str(rep), inputs_sha256=edge, module_sha256="a" * 64,
                     dg_kcal="1", windows="101", eq_steps="70000", production_steps="505000",
                     production_gpu_steps="505000", windows_not_resident="",
                     poor_windows="1", eq_rollbacks="0", production_rollbacks="0")
                for edge in EDGES for rep in REPS]
        old = checked(rows, "old")
        new = [dict(r, source="new", module_sha256="b" * 64) for r in rows]
        new[0]["production_rollbacks"] = "1"  # report, don't exclude
        self.assertEqual(len(checked(reversed(new), "new", old)), 10)
        for incomplete in (new[:-1], new + new[:1], new[:-1] + new[:1]):
            with self.assertRaises(ValueError):
                checked(incomplete, "new", old)
        for field, value in (("source", "new-dirty"), ("module_sha256", "c" * 64),
                             ("seed", "99"), ("inputs_sha256", "other"), ("dg_kcal", "nan"),
                             ("production_gpu_steps", "504999"), ("windows", "100"),
                             ("windows_not_resident", "md_0500_0500:4999/5000")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                checked([dict(new[0], **{field: value}), *new[1:]], "new", old)
