"""Wave 10 regression tests for plan_save offline path contract clarity and strict CSP (v0.3.1)."""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import main  # noqa: E402


class Wave10LoraFixesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="rocko_lora_w10_")
        self.addCleanup(self.tmp.cleanup)
        self.app_dir = Path(self.tmp.name) / "app"
        (self.app_dir / "data").mkdir(parents=True)
        self.ctx = {"db_path": str(self.app_dir / "data" / "app.sqlite3"), "read_only": False}

    def test_plan_save_manifest_clarifies_offline_local_data_models_contract(self):
        manifest = json.loads((ROOT / "rocko-app.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["version"], "0.3.1")
        plan_tool = next(t for t in manifest["tools"] if t["name"] == "plan_save")
        desc = plan_tool["description"]
        self.assertLessEqual(len(desc), 300)
        self.assertIn("data/models/", desc)
        self.assertIn("Offline-only", desc)

        # Verify backend enforces offline local data/models/... path contract
        ds = main.invoke(
            "dataset_save",
            {
                "name": "ds1",
                "trigger_word": "tr1",
                "folder": "portraits",
                "items": [{"filename": "01.png", "caption": "tr1 portrait"}],
            },
            self.ctx,
        )
        self.assertTrue(ds["ok"], ds)

        ok_plan = main.invoke(
            "plan_save",
            {
                "name": "Offline Plan",
                "dataset_id": ds["dataset_id"],
                "arch": "flux2",
                "base_model": "data/models/flux2-dev",
                "rank": 16,
                "steps": 500,
                "learning_rate": 0.0001,
                "resolution": 1024,
            },
            self.ctx,
        )
        self.assertTrue(ok_plan["ok"], ok_plan)

        for bad_model in ("black-forest-labs/FLUX.1-dev", "C:\\models\\flux", "../escape/model"):
            with self.subTest(base_model=bad_model):
                bad_plan = main.invoke(
                    "plan_save",
                    {
                        "name": "Bad Plan",
                        "dataset_id": ds["dataset_id"],
                        "arch": "flux2",
                        "base_model": bad_model,
                        "rank": 16,
                        "steps": 500,
                        "learning_rate": 0.0001,
                        "resolution": 1024,
                    },
                    self.ctx,
                )
                self.assertFalse(bad_plan["ok"])
                self.assertEqual(bad_plan["error"]["code"], "runtime.unsafe_path")

    def test_strict_csp_meta_and_version_badge_031(self):
        html = (ROOT / "ui" / "index.html").read_text(encoding="utf-8")
        self.assertIn('http-equiv="Content-Security-Policy"', html)
        self.assertIn("default-src 'none'", html)
        self.assertIn("script-src 'self'", html)
        self.assertIn("style-src 'self'", html)
        self.assertNotIn("unsafe-inline", html)
        self.assertNotIn("<style", html.lower())
        self.assertNotRegex(html, r"\bstyle\s*=")
        self.assertNotRegex(html, r"\bon[a-z]+\s*=")
        self.assertIn(">v0.3.1<", html)


if __name__ == "__main__":
    unittest.main()
