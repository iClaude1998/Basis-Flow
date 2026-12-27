"""Ranks: exact where the printed numbers decide them, a range where they do not."""
import json
import unittest

from metrics import tables

PAPER = json.loads(tables.PAPER.read_text(encoding="utf-8"))


def mean(ranks, i):
    return sum(r[i] for r in ranks) / len(ranks)


class Teacher(unittest.TestCase):
    def test_another_teacher_is_reported(self):
        printed = PAPER["table5"]["coco"]["Teacher"]
        cells = {k: {"value": v + 0.0004, "status": "computed"} for k, v in printed.items()}
        self.assertEqual(tables.other_teacher(printed, cells), [])
        cells["unified_reward"]["value"] = 3.9
        cells["terravis"]["value"] = None
        self.assertEqual(tables.other_teacher(printed, cells), ["UnifiedReward (3.90, paper 2.93)"])


class Ranks(unittest.TestCase):
    def test_rank(self):
        self.assertEqual(tables.rank(2.504, [1.00, 2.50, 3.00], 2), (2, 3))              # 2.50 may have been 2.5049
        self.assertEqual(tables.rank(2.506, [1.00, 2.50, 3.00], 2), (3, 3))
        self.assertEqual(tables.rank(2.506, [1.00, 2.50, 3.00], 2, higher=True), (2, 2))
        self.assertEqual(tables.gap_rank(0.2, [0.1, 0.2, 0.3]), (2.5, 2.5))
        self.assertEqual(tables.show_rank([(1, 1), (2, 2)]), "1.50")
        self.assertEqual(tables.show_rank([(1, 1), (2, 4)]), "≈2.00 [1.50–2.50]")
        self.assertEqual(tables.show_rank([(1, 1), None]), "–")

    def test_table_1_of_the_paper(self):
        """Every method's printed numbers, ranked as if they were a new run: the paper's rank is in the range."""
        for dataset in ("heldout", "coco"):
            for method, row in PAPER["table1"].items():
                others = [other[dataset] for m, other in PAPER["table1"].items() if m != method]
                ranks = [tables.rank(row[dataset][k], [o[k] for o in others], decimals)
                         for k, (_, decimals) in tables.DISTANCES.items() if k in row[dataset]]
                with self.subTest(dataset=dataset, method=method):
                    self.assertLessEqual(mean(ranks, 0) - 0.005, row[dataset]["rank"])
                    self.assertGreaterEqual(mean(ranks, 1) + 0.005, row[dataset]["rank"])

    def test_table_5_of_the_paper(self):
        """The same for the image scores; the ranks of the gaps are reproduced exactly."""
        for dataset in ("heldout", "coco"):
            rows = {m: row for m, row in PAPER["table5"][dataset].items() if m != "Teacher"}
            for method, row in rows.items():
                others = [other for m, other in rows.items() if m != method]
                for dimension, metrics in tables.SCORES.items():
                    printed, printed_gap = row["ranks"][dimension]
                    ranks = [tables.rank(row[k][0], [o[k][0] for o in others], decimals, higher=True)
                             for k, (_, decimals) in metrics.items()]
                    gaps = [tables.gap_rank(row[k][1], [o[k][1] for o in others]) for k in metrics]
                    with self.subTest(dataset=dataset, method=method, dimension=dimension):
                        self.assertLessEqual(mean(ranks, 0) - 0.005, printed)
                        self.assertGreaterEqual(mean(ranks, 1) + 0.005, printed)
                        self.assertAlmostEqual(mean(gaps, 0), printed_gap, delta=0.0051)


if __name__ == "__main__":
    unittest.main()
