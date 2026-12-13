"""scripts/save_results.py: the evaluation results under references/, one file per model."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from pathlib import Path
from unittest import mock

from scripts import evaluate as ev
from scripts import save_results as sr


def rows():
    same = ev.compare_packages({"torch": "2.3.1"}, {"torch": "2.3.1"})
    return [ev.Result("protopnet", "template", built=True, smoke_passed=True, packages=same),
            ev.Result("protopnet", "agent", built=True, smoke_passed=True, model="gpt-oss:120b", packages=same),
            ev.Result("protopnet", "agent", built=True, smoke_passed=False, model="sol", packages=same),
            ev.Result("deeplift", "template", built=True, smoke_passed=True),
            ev.Result("deeplift", "agent", built=True, smoke_passed=True, model="gpt-oss:120b")]


class TestSave(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dest = Path(self._tmp.name) / "references"
        self.dest.mkdir()
        self.archive = Path(self._tmp.name) / "archive"
        for run in ("template", "gpt-oss_120b", "sol"):
            (self.archive / run / "protopnet").mkdir(parents=True)
            (self.archive / run / "protopnet" / "Dockerfile").write_text(f"FROM {run}\n")

    def save(self, models):
        return sr.save(rows(), models, "2026-12-13", dest=self.dest, archive=self.archive)

    def test_one_file_per_model_with_the_template_rows(self):
        self.save(["gpt-oss:120b", "sol"])
        names = sorted(p.name for p in self.dest.iterdir())
        self.assertEqual(names, ["results-2026-12-13", "results-2026-12-13-gpt-oss_120b-packages.csv",
                                 "results-2026-12-13-gpt-oss_120b.md", "results-2026-12-13-sol-packages.csv",
                                 "results-2026-12-13-sol.md"])
        gpt = (self.dest / "results-2026-12-13-gpt-oss_120b.md").read_text()
        self.assertTrue(gpt.startswith("# Pipeline vs reference: agent (gpt-oss:120b) and template (saved 2026-12-13)"))
        self.assertIn("| protopnet | template |", gpt)
        self.assertIn("| deeplift | agent (gpt-oss:120b) |", gpt)
        self.assertNotIn("(sol)", gpt)
        sol = (self.dest / "results-2026-12-13-sol.md").read_text()
        self.assertIn("| protopnet | agent (sol) |", sol)
        self.assertNotIn("gpt-oss", sol)
        self.assertIn("**2 of 3**", sol)   # two template rows pass, sol's protopnet fails
        csv = (self.dest / "results-2026-12-13-sol-packages.csv").read_text()
        self.assertIn("protopnet,agent,sol,torch,2.3.1,2.3.1,same", csv)
        self.assertNotIn("gpt-oss", csv)

    def test_logs_of_the_saved_runs_only(self):
        self.save(["sol"])
        logs = self.dest / "results-2026-12-13"
        self.assertEqual(sorted(p.name for p in logs.iterdir()), ["sol", "template"])
        self.assertEqual((logs / "sol" / "protopnet" / "Dockerfile").read_text(), "FROM sol\n")
        self.save(["sol"])   # again: the copies are updated in place, not nested
        self.assertFalse((logs / "sol" / "sol").exists())

    def test_template_only(self):
        only = [r for r in rows() if r.mode == "template"]
        sr.save(only, sr.models_in(only), "2026-12-13", dest=self.dest, archive=self.archive)
        text = (self.dest / "results-2026-12-13-template.md").read_text()
        self.assertTrue(text.startswith("# Pipeline vs reference: template (saved 2026-12-13)"))
        self.assertEqual(sorted(p.name for p in (self.dest / "results-2026-12-13").iterdir()), ["template"])

    def test_models_in_row_order(self):
        self.assertEqual(sr.models_in(rows()), ["gpt-oss:120b", "sol"])


class TestMain(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        t = Path(self._tmp.name)
        self.results = t / "results.json"
        self.dest = t / "references"
        self.dest.mkdir()
        for p in (mock.patch.object(sr, "RESULTS", self.results), mock.patch.object(sr, "DEST", self.dest),
                  mock.patch.object(sr, "ARCHIVE", t / "archive")):
            p.start()
            self.addCleanup(p.stop)

    def test_every_model_by_default(self):
        self.results.write_text(json.dumps([asdict(r) for r in rows()]))
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(sr.main(["--date", "2026-12-13"]), 0)
        self.assertIn("results-2026-12-13-gpt-oss_120b.md", out.getvalue())
        self.assertTrue((self.dest / "results-2026-12-13-sol.md").is_file())

    def test_unknown_model(self):
        self.results.write_text(json.dumps([asdict(r) for r in rows()]))
        with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            sr.main(["qwen3.6:27b"])
        self.assertIn("gpt-oss:120b", err.getvalue())

    def test_no_results_yet(self):
        with redirect_stderr(io.StringIO()) as err:
            self.assertEqual(sr.main([]), 1)
        self.assertIn("run scripts.evaluate first", err.getvalue())


if __name__ == "__main__":
    unittest.main()
