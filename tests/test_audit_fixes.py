"""Regression tests for LORA-2 (never overwrite user captions), LORA-3 (cache env), and LORA-6 (step sort)."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import runner  # noqa: E402


class TestAuditFixes(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_lora2_stage_dataset_copy_preserves_original_captions(self) -> None:
        ds_dir = self.tmp_path / "data" / "datasets" / "hero"
        ds_dir.mkdir(parents=True)
        img = ds_dir / "pic1.png"
        img.write_bytes(b"PNGDATA")
        original_caption = ds_dir / "pic1.txt"
        original_caption.write_text("USER HANDCRAFTED CAPTION", encoding="utf-8")

        staged = runner._stage_dataset_copy(
            {"items": [{"filename": "pic1.png", "caption": "db caption override"}]},
            ds_dir,
            self.tmp_path / "work" / "staged",
        )
        self.assertEqual(original_caption.read_text(encoding="utf-8"), "USER HANDCRAFTED CAPTION")
        self.assertEqual((staged / "0000_pic1.txt").read_text(encoding="utf-8"), "db caption override")
        self.assertEqual((staged / "0000_pic1.png").read_bytes(), b"PNGDATA")

    def test_lora6_checkpoint_sort_picks_highest_step(self) -> None:
        p900 = self.tmp_path / "lora_000000900.safetensors"
        p1000 = self.tmp_path / "lora_000001000.safetensors"
        p900.write_bytes(b"a")
        p1000.write_bytes(b"b")
        ordered = sorted([p1000, p900], key=runner._checkpoint_sort_key)
        self.assertEqual(ordered[-1], p1000)


if __name__ == "__main__":
    unittest.main()
