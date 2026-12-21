"""Reconcile published summaries with per-scene and per-replay counts, using only Python."""

import csv
import json
import unittest
from collections import Counter, defaultdict
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"


def read(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def rows(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class ArchivedResults(unittest.TestCase):
    def test_matched_tracking(self):
        tables = read("mac_initialized_lk/metrics.json")
        self.assertEqual(len(tables), 3)
        for table in tables:
            counts = table["changes"]
            for field, value in counts.items():
                self.assertEqual(sum(r[field] for r in table["by_scene"]), value)
            methods = table["methods"]
            self.assertEqual(counts["n"], 9643 if table["label"] == "KITTI 2015" else 258149)
            self.assertEqual(
                counts["fixed"] - counts["spoiled"],
                methods["hybrid"]["within"] - methods["mac"]["within"],
            )
            for m in methods.values():
                self.assertLessEqual(m["within"], m["returned"])
                self.assertAlmostEqual(m["within"] / counts["n"], m["within_rate"])

    def test_selectors(self):
        directory = "kitti_2015/selector_crossover/"
        counts = rows(directory + "by_scene.csv")
        totals = read(directory + "scores.json")["totals"]
        self.assertEqual(len(counts), 400)
        for selector, t in totals.items():
            group = [r for r in counts if r["selector"] == selector]
            self.assertEqual(len({r["scene"] for r in group}), 200)
            for key in ["selected", "scored", "lk_hits", "mac_hits", "lk_missing"]:
                self.assertEqual(sum(int(r[key]) for r in group), t[key])
            for method in ["lk", "mac"]:
                self.assertAlmostEqual(t[method + "_pct"], 100 * t[method + "_hits"] / t["scored"])
        for scene in {r["scene"] for r in counts}:
            self.assertEqual(len({r["selected"] for r in counts if r["scene"] == scene}), 1)

    def test_training_split_and_operating_point(self):
        directory = "sintel_stationarity/"
        manifest = read(directory + "training.json")
        groups = [set(manifest[k]["families"]) for k in ["train", "calibration", "test"]]
        self.assertEqual([len(g) for g in groups], [6, 2, 2])
        self.assertEqual(len(set.union(*groups)), 10)
        self.assertEqual(groups[-1], {"market", "temple"})
        block = read(directory + "last_block/sintel.json")["correct_lk"]
        control = read(directory + "last_block/head_only_control/sintel.json")["correct_lk"]
        results = [block["frozen"], control["tuned"], block["tuned"]]
        for net, expected in zip(results, [1619, 1628, 1857]):
            m = net["matched_95"]
            self.assertEqual((m["static_n"], m["static_kept"], m["moving_n"]), (23088, 21934, 3197))
            self.assertEqual(m["moving_caught"], expected)
            self.assertAlmostEqual(m["recall"], expected / m["moving_n"])

    def test_grandtour_gate(self):
        frozen = rows("grandtour/frozen.csv")
        full = [r for r in frozen if r["normal_complete"] == r["frozen_complete"] == "True"]
        self.assertEqual((len(frozen), len(full)), (16, 14))
        self.assertEqual(sum(float(r["stationarity"]) < float(r["normal"]) for r in full), 7)
        for row in rows("grandtour/fine_tuned.csv"):
            baseline = next(r for r in frozen if r["mission"] == row["mission"])
            self.assertLessEqual(int(row["fixes"]), int(baseline["fixes"]))

    def test_live_sweep(self):
        data = rows("grandtour/live.csv")
        coverage = read("grandtour/live_coverage.json")
        self.assertEqual(len(data), coverage["completed_replays"])
        outcomes = defaultdict(set)
        for row in data:
            normal = float(row["normal_rmse_m"])
            current = float(row["current_rmse_m"])
            self.assertAlmostEqual(
                100 * (normal - current) / normal, float(row["gain_pct"]), places=6
            )
            outcome = "lower" if current < normal else "higher" if current > normal else "unchanged"
            self.assertEqual(outcome, row["outcome"])
            outcomes[row["mission"]].add(outcome)
        summary = Counter(
            next(iter(values)) if len(values) == 1 else "mixed" for values in outcomes.values()
        )
        self.assertEqual(len(outcomes), coverage["completed_missions"])
        self.assertEqual(dict(summary), coverage["outcome_counts"])
        self.assertEqual(
            {r["mission"] for r in data if r["presented"] == "True"},
            {"ARC-6", "CON-2", "ETH-1", "SPX-1", "EIG-2"},
        )


if __name__ == "__main__":
    unittest.main()
