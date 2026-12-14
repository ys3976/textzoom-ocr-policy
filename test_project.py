"""Offline checks. Run with Python 3.11 using python -m unittest -v test_project."""
from fractions import Fraction
import json
from pathlib import Path
import unittest

from fetch_assets import sha256
from pilot_summary import edit_distance, SEQUENCES
from textzoom_targets import _decision_rows
from reproduce import steps

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_bytes())


class ExperimentChecks(unittest.TestCase):
    def test_strict_edits(self):
        self.assertEqual(edit_distance("Word!", "word"), 2)
        self.assertEqual(edit_distance("", "a"), 1)
        self.assertEqual(edit_distance("ord", "word"), 1)
        self.assertEqual(edit_distance("book", "book"), 0)

    def test_action_costs(self):
        self.assertEqual(len(set(SEQUENCES)), 10)
        self.assertEqual(SEQUENCES[0], "direct")
        # A synthetic example has one exact two-step route. The first operation
        # costs 0.05 at the initial state and nothing once that operation is done.
        edits = dict.fromkeys(SEQUENCES, 2)
        edits["contrast+deskew"] = 0
        table = {(r[2], r[4]): r for r in _decision_rows("train", 1, 4, edits, Fraction(1, 20))}
        self.assertEqual(len(table), 13)
        self.assertFalse(any(a == b for a, b in table))
        self.assertEqual(float(table["direct", "contrast"][5]), 0.1)
        self.assertEqual(float(table["contrast", "deskew"][5]), 0.05)
        self.assertEqual(float(table["contrast", "stop"][5]), 0.5)
        self.assertEqual(table["direct", "contrast"][8], 1)

    def test_assets(self):
        assets = read("assets.json")
        paths = {r["path"]: r["sha256"] for r in assets}
        self.assertEqual(len(paths), 8)
        self.assertTrue(all(len(h) == 64 and int(h, 16) > 0 for h in paths.values()))
        self.assertEqual(paths["data/textzoom/train2/data.mdb"], read("deep_study/locked_check.json")["train2_sha256"])
        official = read("data/textzoom/test/sources.json")["shards"]
        self.assertEqual(sum(r["samples"] for r in official), 4373)
        for r in official:
            self.assertEqual(paths["data/textzoom/test/" + r["split"] + "/data.mdb"], r["sha256"])

    def test_frozen_models(self):
        plan = read("deep_study/locked_check.json")
        for field, name in (("crnn", "policy_results/freeze.json"), ("parseq", "deep_study/results/freeze.json")):
            self.assertEqual(sha256(ROOT / name), plan[field + "_freeze_sha256"])
            frozen = read(name)
            self.assertEqual(frozen["primary_seed"], 17)
            self.assertEqual({(c["variant"], c["seed"]) for c in frozen["checkpoints"]},
                             {(v, s) for v in ("visual", "context") for s in (17, 29, 43)})
            for item in frozen["checkpoints"]:
                self.assertEqual(sha256(ROOT / item["path"]), item["sha256"], item["path"])
            for name, expected in frozen.get("training_files_sha256", {}).items():
                if not name.endswith((".npz", ".csv")):
                    self.assertEqual(sha256(ROOT / name), expected, name)

    def test_baseline_rebuild(self):
        replay = list(steps("replay"))
        before = replay.index(("-m", "deep_study.measure"))
        prepare = replay.index(("-m", "deep_study.replay_baselines"))
        after = replay.index(("-m", "deep_study.evaluate"))
        self.assertTrue(before < prepare < after)
        self.assertNotIn(("-m", "deep_study.replay_baselines"), list(steps("train")))

    def test_workflows(self):
        replay, training = list(steps("replay")), list(steps("train"))
        self.assertIn(("-m", "deep_study.unseen"), replay)
        self.assertNotIn(("-m", "deep_study.unseen"), training)
        self.assertIn(("-m", "deep_study.fit"), training)
        self.assertNotIn(("-m", "deep_study.fit"), replay)
        self.assertLess(training.index(("train_policy.py",)), training.index(("evaluate_policy.py",)))
        for command in replay + training:
            name = command[1].replace(".", "/") + ".py" if command[0] == "-m" else command[0]
            self.assertTrue((ROOT / name).is_file(), name)


if __name__ == "__main__":
    unittest.main()
