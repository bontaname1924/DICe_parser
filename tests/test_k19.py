"""Regression checks using synthetic data only."""

import json
from pathlib import Path
import runpy
import tempfile
import unittest

import k19_tools as tools


class SuiteTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name) / "run"

    def test_round_trip(self):
        tools.unpack(self.work)
        output = self.work / "copy.py"
        tools.rebuild(self.work, output)
        self.assertEqual(output.read_text(encoding="utf-8"), tools.SOURCE.read_text(encoding="utf-8"))
        with self.assertRaises(FileExistsError):
            tools.rebuild(self.work, output)

    def test_rebuild_checks_syntax(self):
        tools.unpack(self.work)
        target = self.work / "merge.py"
        with target.open("a", encoding="utf-8") as handle:
            handle.write("\n# test change\n")
        tools.rebuild(self.work, self.work / "new.py")
        scripts = tools.embedded((self.work / "new.py").read_text(encoding="utf-8"))
        self.assertEqual(scripts["merge.py"][2], target.read_text(encoding="utf-8"))
        target.write_text("def broken(", encoding="utf-8")
        with self.assertRaises(SyntaxError):
            tools.rebuild(self.work, self.work / "invalid.py")
        self.assertFalse((self.work / "invalid.py").exists())

    def test_merge_uses_state_and_original_image_number(self):
        rows = tools.demo(self.work)
        self.assertEqual([r["Image_Number"] for r in rows], ["41", "43"])
        self.assertEqual([r["True_Elapsed_Time_s"] for r in rows], ["0", "0.2"])
        self.assertEqual([r["avg(VSG_STRAIN (0))_Global"] for r in rows], ["0", "0.0015"])
        self.assertFalse(any("std(" in key for key in rows[0]))
        audit = json.loads((self.work / "metrics/merge_report.json").read_text(encoding="utf-8"))
        self.assertEqual(audit["status"], "PASS")
        self.assertEqual(audit["output"]["rows"], 2)

    def test_missing_or_duplicate_state_fails_without_replacing_output(self):
        tools.demo(self.work)
        output = self.work / "results/final_products/strain_time.csv"
        original = output.read_bytes()
        merge = runpy.run_path(str(self.work / "merge.py"))["merge"]
        export = self.work / "results/para_exports/data_index.csv"
        for data, error in [("1,0\n", "state set"), ("1,0\n1,0\n", "Duplicate")]:
            export.write_text("Time,avg(VSG_STRAIN (0))\n" + data, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, error):
                merge(self.work)
            self.assertEqual(output.read_bytes(), original)
