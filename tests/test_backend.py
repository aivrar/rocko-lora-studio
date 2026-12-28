"""Core backend unit tests for Rocko LoRA Studio (stdlib unittest, zero external test deps)."""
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
import runner  # noqa: E402

MODERN_ARCHS = (
    ("flux2", "data/models/flux2-dev"),
    ("wan22", "data/models/wan22-t2v-14b"),
    ("qwen_image", "data/models/qwen-image"),
    ("ltx_video", "data/models/ltx-video"),
    ("hunyuan_video", "data/models/hunyuan-video"),
    ("z_image", "data/models/z-image-turbo"),
)
LEGACY_ARCHS = (
    ("flux", "data/models/flux-dev"),
    ("wan21", "data/models/wan21-t2v"),
    ("sdxl", "data/models/sdxl-base-1.0"),
)


class TestLoraStudioBackend(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        (self.tmp_path / "data").mkdir(parents=True, exist_ok=True)
        self.ctx = {
            "app_id": "rocko-lora-studio",
            "db_path": str(self.tmp_path / "data" / "app.sqlite3"),
            "read_only": False,
            "job_id": "j1",
            "gpu_lease_id": "lease-1",
            "gpu_device": "cuda:0",
            "report_progress": lambda *a: None,
        }

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_dataset_plan_preflight_and_conflict(self) -> None:
        ds = main.invoke(
            "dataset_save",
            {
                "name": "Cyberpunk Style",
                "trigger_word": "cybrstyle",
                "folder": "cyberpunk",
                "items": [{"filename": "01.png", "caption": "cybrstyle neon skyline"}],
            },
            self.ctx,
        )
        self.assertTrue(ds["ok"])
        self.assertEqual(ds["revision"], 1)

        bad = main.invoke(
            "dataset_save",
            {
                "dataset_id": ds["dataset_id"],
                "name": "Conflict",
                "trigger_word": "cybrstyle",
                "folder": "cyberpunk",
                "items": [],
                "expected_revision": 99,
            },
            self.ctx,
        )
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["error"]["code"], "lora.revision_conflict")

        plan = main.invoke(
            "plan_save",
            {
                "name": "Flux Dev v1",
                "dataset_id": ds["dataset_id"],
                "arch": "flux",
                "base_model": "data/models/flux-dev",
                "rank": 16,
                "steps": 1000,
                "learning_rate": 0.0001,
                "resolution": 1024,
            },
            self.ctx,
        )
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["revision"], 1)

        pre = main.invoke("preflight", {"plan_id": plan["plan_id"]}, self.ctx)
        self.assertTrue(pre["ok"])
        self.assertIs(pre["ready"], False)
        self.assertIn("install_status", pre)
        self.assertEqual(pre["install_status"]["state"], "not_installed")

        rt = main.invoke("runtime_status", {}, self.ctx)
        self.assertTrue(rt["ok"])
        self.assertIs(rt["ready"], False)
        self.assertEqual(len(rt["missing"]), 2)
        self.assertEqual(rt["install_status"]["state"], "not_installed")

        tr = main.invoke("train_lora", {"plan_id": plan["plan_id"]}, self.ctx)
        self.assertFalse(tr["ok"])
        self.assertEqual(tr["error"]["code"], "runtime.missing")

    def _assert_arch_save_and_build_config(self, arch: str, base_model: str) -> None:
        ds = main.invoke(
            "dataset_save",
            {
                "name": f"Dataset {arch}",
                "trigger_word": f"trg_{arch}",
                "folder": f"ds_{arch}",
                "items": [{"filename": "01.png", "caption": f"trg_{arch} sample frame"}],
            },
            self.ctx,
        )
        self.assertTrue(ds["ok"])

        saved = main.invoke(
            "plan_save",
            {
                "name": f"Plan {arch}",
                "dataset_id": ds["dataset_id"],
                "arch": arch,
                "base_model": base_model,
                "rank": 16,
                "steps": 800,
                "learning_rate": 0.0001,
                "resolution": 1024,
            },
            self.ctx,
        )
        self.assertTrue(saved["ok"])
        self.assertEqual(saved["revision"], 1)

        plans = main.invoke("plan_list", {}, self.ctx)
        plan = next(p for p in plans["plans"] if p["id"] == saved["plan_id"])
        self.assertEqual(plan["arch"], arch)

        cfg = runner.build_config(plan, {"trigger_word": f"trg_{arch}"}, self.tmp_path / "ds", self.tmp_path / "out")
        model_cfg = cfg["config"]["process"][0]["model"]
        self.assertEqual(model_cfg["name_or_path"], base_model)
        self.assertIs(model_cfg["quantize"], True)
        if arch == "flux":
            self.assertIs(model_cfg.get("is_flux"), True)
        elif arch == "sdxl":
            self.assertIs(model_cfg.get("is_xl"), True)
        else:
            self.assertEqual(model_cfg.get("arch"), arch)

    def test_invalid_arch_rejected(self) -> None:
        ds = main.invoke(
            "dataset_save",
            {
                "name": "Invalid Arch Test",
                "trigger_word": "invtrg",
                "folder": "inv",
                "items": [{"filename": "01.png", "caption": "invtrg shot"}],
            },
            self.ctx,
        )
        self.assertTrue(ds["ok"])
        bad = main.invoke(
            "plan_save",
            {
                "name": "Bad Arch",
                "dataset_id": ds["dataset_id"],
                "arch": "nonexistent_arch",
                "base_model": "data/models/nope",
                "rank": 16,
                "steps": 100,
                "learning_rate": 0.0001,
                "resolution": 512,
            },
            self.ctx,
        )
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["error"]["code"], "lora.invalid")

    def test_manifest_and_ui_arch_parity(self) -> None:
        manifest = json.loads((ROOT / "rocko-app.json").read_text(encoding="utf-8"))
        plan_save_tool = next(t for t in manifest["tools"] if t["name"] == "plan_save")
        manifest_archs = set(plan_save_tool["input_schema"]["properties"]["arch"]["enum"])
        self.assertEqual(manifest_archs, set(runner.SUPPORTED_ARCHS))

        html = (ROOT / "ui" / "index.html").read_text(encoding="utf-8")
        select_match = re.search(r'<select id="pl-arch"[^>]*>(.*?)</select>', html, re.S)
        self.assertIsNotNone(select_match)
        assert select_match is not None
        ui_archs = set(re.findall(r'<option value="([^"]+)"', select_match.group(1)))
        self.assertEqual(ui_archs, set(runner.SUPPORTED_ARCHS))


def _make_arch_test(arch: str, base_model: str):
    def _test(self: TestLoraStudioBackend) -> None:
        self._assert_arch_save_and_build_config(arch, base_model)

    _test.__name__ = f"test_arch_{arch}_save_and_build_config"
    return _test


for _arch, _model in MODERN_ARCHS + LEGACY_ARCHS:
    setattr(TestLoraStudioBackend, f"test_arch_{_arch}_save_and_build_config", _make_arch_test(_arch, _model))


if __name__ == "__main__":
    unittest.main()
