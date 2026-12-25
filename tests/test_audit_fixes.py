"""Regression tests for LORA-2 (never overwrite user captions), LORA-3 (cache env), and LORA-6 (step sort)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import runner


def test_lora2_stage_dataset_copy_preserves_original_captions(tmp_path: Path) -> None:
    ds_dir = tmp_path / "data" / "datasets" / "hero"
    ds_dir.mkdir(parents=True)
    img = ds_dir / "pic1.png"
    img.write_bytes(b"PNGDATA")
    original_caption = ds_dir / "pic1.txt"
    original_caption.write_text("USER HANDCRAFTED CAPTION", encoding="utf-8")

    staged = runner._stage_dataset_copy(
        {"items": [{"filename": "pic1.png", "caption": "db caption override"}]},
        ds_dir,
        tmp_path / "work" / "staged",
    )
    assert original_caption.read_text(encoding="utf-8") == "USER HANDCRAFTED CAPTION"
    assert (staged / "0000_pic1.txt").read_text(encoding="utf-8") == "db caption override"
    assert (staged / "0000_pic1.png").read_bytes() == b"PNGDATA"


def test_lora6_checkpoint_sort_picks_highest_step(tmp_path: Path) -> None:
    p900 = tmp_path / "lora_000000900.safetensors"
    p1000 = tmp_path / "lora_000001000.safetensors"
    p900.write_bytes(b"a")
    p1000.write_bytes(b"b")
    ordered = sorted([p1000, p900], key=runner._checkpoint_sort_key)
    assert ordered[-1] == p1000
