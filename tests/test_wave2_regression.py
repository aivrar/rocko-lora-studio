import sqlite3
import sys
from pathlib import Path

import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import main
import runner


def ctx(tmp_path):
    folder = tmp_path / "data/datasets/cats"
    folder.mkdir(parents=True)
    (folder / "cat.png").write_bytes(b"sample")
    return {"db_path": str(tmp_path / "data/app.db"), "gpu_lease_id": "test"}


def save(ctx, folder, filename="cat.png"):
    return main.invoke("dataset_save", {
        "name": "Cats", "folder": folder, "trigger_word": "cat",
        "items": [{"filename": filename, "caption": "cat"}],
    }, ctx)


class Wave2Regression(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.ctx = ctx(self.root)

    def test_dataset_and_launch(self):
        ctx, tmp_path = self.ctx, self.root
        for folder in ("cats", "data/datasets/cats", r"data\datasets\cats"):
            did = save(ctx, folder)["dataset_id"]
            assert main.invoke("dataset_list", {}, ctx)["datasets"][0]["id"] == did
            with sqlite3.connect(ctx["db_path"]) as db:
                assert db.execute("SELECT folder FROM lora_datasets WHERE id=?", (did,)).fetchone() == ("cats",)
                db.execute("UPDATE lora_datasets SET folder='data/datasets/cats'")
            db.close()
        assert main.invoke("dataset_get", {"dataset_id": did}, ctx)["dataset"]["folder"] == "cats"
        plan = main.invoke("plan_save", {
            "dataset_id": did, "name": "Test", "arch": "flux", "rank": 16,
            "resolution": 1024, "steps": 10, "learning_rate": 0.001,
            "base_model": "data/models/flux",
        }, ctx)
        args = {"plan_id": plan["plan_id"]}
        self.enterContext(patch.object(runner, "check_runtime", return_value=(None, None, [])))
        launches = []

        def train(app, plan, dataset, directory, *args):
            launches.append((dataset["folder"], directory))
            output = app / "test.safetensors"
            output.write_bytes(b"test")
            return output

        self.enterContext(patch.object(runner, "run_training", train))
        ctx["available_vram_mb"] = 18431
        result = main.invoke("preflight", args, ctx)
        assert not result["ready"]
        assert any("18432 MiB" in i["message"] and i["level"] == "error" for i in result["issues"])
        assert main.invoke("train_lora", args, ctx)["error"]["code"] == "lora.not_ready"
        assert not launches
        assert main.invoke("run_list", {}, ctx)["runs"] == []
        ctx["available_vram_mb"] += 1
        assert main.invoke("preflight", args, ctx)["ready"]
        # A legacy record can bypass save-time validation.
        with sqlite3.connect(ctx["db_path"]) as db:
            db.execute("UPDATE lora_datasets SET folder='C:cats' WHERE id=?", (did,))
        self.assertFalse(main.invoke("preflight", args, ctx)["ready"])
        self.assertEqual(main.invoke("train_lora", args, ctx)["error"]["code"], "lora.not_ready")
        self.assertEqual(launches, [])
        self.assertEqual(main.invoke("run_list", {}, ctx)["runs"], [])
        with db:
            db.execute("UPDATE lora_datasets SET folder='data/datasets/cats' WHERE id=?", (did,))
        db.close()
        assert main.invoke("train_lora", args, ctx)["ok"]
        assert launches == [("cats", tmp_path / "data/datasets/cats")]


    def test_reject_paths(self):
        ctx = self.ctx
        for path in ["C:", "C:cats", "D:/cats", "/cats", r"\\host\cats",
                                  "data/datasets/C:cats", "a/../cats", r"a\..\cats", "."]:
            for result in (save(ctx, path), save(ctx, "cats", path)):
                assert result["error"]["code"] == "runtime.unsafe_path"


    def test_root_and_symlink(self):
        ctx, tmp_path = self.ctx, self.root
        assert not save(ctx, "data/datasets/")["ok"]
        link = tmp_path / "data/datasets/cats/link"
        try:
            link.symlink_to(tmp_path, target_is_directory=True)
        except OSError as exc:
            if getattr(exc, "winerror", None) == 1314:
                self.skipTest("symlinks unavailable on Windows without developer mode")
            raise
        assert not save(ctx, "data/datasets/cats/link/sub")["ok"]
        assert not save(ctx, "cats", "link/sub/image.png")["ok"]


    def test_estimate(self):
        for arch, expected in [("flux", 18432), ("wan21", 24576), ("sdxl", 8192)]:
            assert runner.estimate_vram_mb(arch, 1024, 16) == expected
            assert runner.estimate_vram_mb(arch, 512, 16) < expected
            assert runner.estimate_vram_mb(arch, 1024, 32) > expected


if __name__ == "__main__":
    unittest.main()
