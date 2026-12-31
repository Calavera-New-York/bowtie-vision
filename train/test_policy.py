"""Tests for the evaluation code. All values are made up: they check the
arithmetic and say nothing about how good the model is.

  python3 -m unittest discover -s train
"""
import json, os, subprocess, sys, tempfile, unittest

import policy
from policy import consensus, eligible, leave_one_out, metrics, nearest, production, report

BENCHMARK = os.path.join(os.path.dirname(__file__), "benchmark.py")
FIXTURE = os.path.join(os.path.dirname(__file__), "..", "internal", "bowtie", "testdata", "grade_cuts.json")

class Policies(unittest.TestCase):
    def test_production_matches_go_fixture(self):
        with open(FIXTURE) as f:
            fixture = json.load(f)
        self.assertEqual(list(policy.PRODUCTION_CUTS), fixture["cuts"])
        for value, grade in fixture["cases"]:
            self.assertEqual(production(value), grade, value)
        self.assertEqual(production(float("nan")), 0)   # as in Go, where no cut matches NaN

    def test_nearest_rounds_half_up_and_clips(self):
        for value, grade in ((-1, 0), (0.499999, 0), (0.5, 1), (1.499999, 1), (1.5, 2),
                             (2.499999, 2), (2.5, 3), (4.2, 3)):
            self.assertEqual(nearest(value), grade, value)

    def test_policies_disagree_between_the_cuts_and_the_halves(self):
        for value, base, prod in ((1.4, 1, 2), (1.45, 1, 2), (2.3, 2, 3), (2.45, 2, 3), (0.5, 1, 1), (1.5, 2, 2)):
            self.assertEqual((nearest(value), production(value)), (base, prod), value)

class Metrics(unittest.TestCase):
    def test_hand_computed(self):
        # reference, predicted
        m = metrics([(0, 0), (0, 1), (1, 1), (2, 3), (3, 3), (3, 1)])
        self.assertEqual(m["confusion"], [[1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 1, 0, 1]])
        self.assertAlmostEqual(m["exact"], 3 / 6)
        self.assertAlmostEqual(m["within_one"], 5 / 6)
        self.assertEqual((m["severe_fp"], m["severe_fn"]), (1, 1))
        self.assertEqual([c["support"] for c in m["classes"]], [2, 1, 1, 2])
        self.assertAlmostEqual(m["classes"][1]["precision"], 1 / 3)
        self.assertAlmostEqual(m["classes"][1]["recall"], 1)
        self.assertAlmostEqual(m["macro_f1"], (2 / 3 + 1 / 2 + 0 + 1 / 2) / 4)

    def test_zero_predictions(self):
        c = metrics([(3, 2), (2, 2)])["classes"][3]
        self.assertEqual((c["support"], c["precision"], c["recall"], c["f1"]), (1, None, 0, 0))

    def test_zero_support_is_left_out_of_macro_f1(self):
        m = metrics([(0, 0), (0, 3)])
        self.assertEqual((m["classes"][3]["support"], m["classes"][3]["recall"]), (0, None))
        self.assertIsNone(m["classes"][1]["f1"])
        self.assertAlmostEqual(m["macro_f1"], 2 / 3)
        self.assertEqual((m["severe_fp"], m["severe_fn"]), (1, 0))

    def test_nothing_to_compare(self):
        m = metrics([])
        self.assertEqual((m["n"], m["exact"], m["within_one"], m["macro_f1"]), (0, None, None, None))

def passes(*grades):
    return {f"g{k}": g for k, g in enumerate(grades)}

class Populations(unittest.TestCase):
    labels = {
        "five": passes("1", "1:1:1:1", "1", "2", "2:2:2:1"),   # mean 1.4
        "with_x": passes("3", "3", "3", "2", "X"),
        "two": passes("2", "2"),
        "ungradable": passes("X", "X", "X", "X"),
        "no_pred": passes("0", "0", "0", "0"),
    }
    pred = {"five": [1.4, 0.9], "with_x": [2.3, 0.1], "two": [0.0, 1.0], "ungradable": [1.0, 0.0]}

    def test_missing_predictions_and_ungradable_passes(self):
        stones, missing = eligible(self.labels, self.pred, 4)
        self.assertEqual(stones, [([1, 1, 1, 2, 2], 1.4), ([3, 3, 3, 2], 2.3)])
        self.assertEqual(missing, 1)
        stones, missing = eligible(self.labels, self.pred, 2)
        self.assertEqual((len(stones), missing), (3, 1))

    def test_consensus_uses_rounding_not_production_cuts(self):
        self.assertEqual(consensus([1, 1, 1, 2, 2]), 1)

    def test_leave_one_out_has_one_comparison_per_grade(self):
        loo = leave_one_out([([3, 3, 3, 2], 2.3)])
        self.assertEqual(loo, [(3, 3, 2.3), (3, 3, 2.3), (3, 3, 2.3), (3, 2, 2.3)])

    def test_report_states_denominators(self):
        text = report(self.labels, self.pred)
        self.assertIn("2 evaluated, 1 without a prediction (excluded); comparisons: 9", text)
        self.assertIn("stones: 3 evaluated, 1 without a prediction (excluded)", text)

class CommandLine(unittest.TestCase):
    labels = {"four": passes("1", "1", "2", "2"), "two": passes("3", "3")}
    stones = [{"id": "four", "shape": "OVAL", "labGrown": True}, {"id": "two", "shape": "PEAR", "labGrown": False}]

    def run_benchmark(self, pred, *flags):
        with tempfile.TemporaryDirectory() as d:
            paths = [os.path.join(d, n) for n in ("labels.json", "pred.json", "stones.jsonl")]
            texts = (json.dumps(self.labels), json.dumps(pred), "\n".join(map(json.dumps, self.stones)))
            for path, text in zip(paths, texts):
                with open(path, "w") as f:
                    f.write(text)
            run = subprocess.run([sys.executable, BENCHMARK, "--labels", paths[0], "--pred", paths[1],
                                  "--stones", paths[2], *flags], capture_output=True, text=True)
        self.assertEqual((run.returncode, run.stderr), (0, ""))
        return run.stdout

    def sections(self, text):
        leave_one_out, rest = text.split("LEAVE-ONE-GRADER-OUT")[1].split("at least 4 numeric grades\nunit")
        return (leave_one_out, *rest.split("at least 2 numeric grades\nunit"))

    def test_output_without_the_flag_is_unchanged(self):
        row = "stones     1 | a grader vs the panel: same 0.000 within one 1.000 | model vs the panel: same 0.500 within one 1.000\n"
        self.assertEqual(self.run_benchmark({"four": [1.4, 1.0]}),
                         f"{'all':22s} {row}"
                         "rows = panel consensus, columns = model\n"
                         "    [0, 0, 0, 0]\n    [0, 0, 0, 0]\n    [0, 1, 0, 0]\n    [0, 0, 0, 0]\n"
                         "   panel grade 2: model agrees on 0.000 of 1\n"
                         f"{'OVAL':22s} {row}{'lab-grown':22s} {row}")

    def test_no_predictions_for_the_four_grade_cohort(self):
        text = self.run_benchmark({"two": [2.4, 1.0]}, "--detailed")
        self.assertIn("insufficient data: no stone with at least four numeric grades", text)
        leave_one_out, four, two = self.sections(text)
        for section, tables in ((leave_one_out, 3), (four, 2)):
            self.assertEqual(section.count("insufficient data: nothing to compare"), tables)
            self.assertNotIn("exact", section)
        self.assertNotIn("insufficient data", two)
        self.assertIn("stones: 1 evaluated, 1 without a prediction", two)
        self.assertEqual(two.count("exact 0.000"), 1)   # nearest says moderate
        self.assertEqual(two.count("exact 1.000"), 1)   # production says severe

    def test_no_matching_predictions_at_all(self):
        for pred in ({}, {"some other stone": [1.0, 1.0]}):
            text = self.run_benchmark(pred, "--detailed")
            self.assertEqual(text.count("insufficient data: nothing to compare"), 7)
            for metric in ("exact", "macro F1  ", "severe false", "precision", "n/a"):
                self.assertNotIn(metric, text)
            self.assertIn("insufficient data", self.run_benchmark(pred))

if __name__ == "__main__":
    unittest.main()
