"""Unit tests for Rocko LoRA Studio v0.3.0 dataset_audit, binary header parsing, path safety, CSP UI, and manifest contract."""
from __future__ import annotations

import binascii
import json
import os
from pathlib import Path
import re
import sqlite3
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import audit  # noqa: E402
import main  # noqa: E402


def _make_png(w: int, h: int, extra: bytes = b"") -> bytes:
    ihdr_data = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    crc = struct.pack(">I", binascii.crc32(b"IHDR" + ihdr_data))
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + ihdr_data + crc + extra


def _make_jpeg(w: int, h: int, extra: bytes = b"") -> bytes:
    # SOI + APP0(16B) + SOF0(11B) + EOI
    app0 = b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    sof0 = b"\xff\xc0" + struct.pack(">HBHHB", 11, 8, h, w, 1) + b"\x01\x11\x00"
    return b"\xff\xd8" + app0 + sof0 + extra + b"\xff\xd9"


def _make_webp_vp8x(w: int, h: int) -> bytes:
    wm1 = w - 1
    hm1 = h - 1
    payload = b"\x00\x00\x00\x00" + bytes([
        wm1 & 0xFF, (wm1 >> 8) & 0xFF, (wm1 >> 16) & 0xFF,
        hm1 & 0xFF, (hm1 >> 8) & 0xFF, (hm1 >> 16) & 0xFF,
    ])
    return b"RIFF" + struct.pack("<I", 4 + 8 + len(payload)) + b"WEBP" + b"VP8X" + struct.pack("<I", len(payload)) + payload


def _make_webp_vp8l(w: int, h: int) -> bytes:
    bits = ((w - 1) & 0x3FFF) | (((h - 1) & 0x3FFF) << 14)
    payload = b"\x2f" + struct.pack("<I", bits)
    return b"RIFF" + struct.pack("<I", 13 + len(payload)) + b"WEBP" + b"VP8L" + struct.pack("<I", len(payload)) + payload + b"\0"


def _make_webp_vp8(w: int, h: int) -> bytes:
    payload = b"\x10\x00\x00\x9d\x01\x2a" + struct.pack("<HH", w, h)
    return b"RIFF" + struct.pack("<I", 4 + 8 + len(payload)) + b"WEBP" + b"VP8 " + struct.pack("<I", len(payload)) + payload


def _make_bmp(w: int, h: int, top_down: bool = False) -> bytes:
    signed_h = -h if top_down else h
    header = b"BM" + struct.pack("<IHHI", 54, 0, 0, 54)
    dib = struct.pack("<IiiHHIIiiII", 40, w, signed_h, 1, 24, 0, 0, 0, 0, 0, 0)
    return header + dib


class TestDatasetAudit(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        (self.tmp_path / "data").mkdir(parents=True, exist_ok=True)
        self.ctx = {
            "app_id": "rocko-lora-studio",
            "db_path": str(self.tmp_path / "data" / "app.sqlite3"),
            "read_only": False,
        }

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_binary_header_parsers_png_jpeg_webp_bmp(self) -> None:
        cases = [
            ("square.png", _make_png(1024, 1024), ("png", 1024, 1024), "1:1"),
            ("wide.jpg", _make_jpeg(1920, 1080), ("jpeg", 1920, 1080), "16:9"),
            ("vp8x.webp", _make_webp_vp8x(1200, 800), ("webp", 1200, 800), "3:2"),
            ("vp8l.webp", _make_webp_vp8l(768, 1024), ("webp", 768, 1024), "3:4"),
            ("vp8.webp", _make_webp_vp8(512, 912), ("webp", 512, 912), "9:16"),
            ("classic.bmp", _make_bmp(800, 600, top_down=False), ("bmp", 800, 600), "4:3"),
            ("topdown.bmp", _make_bmp(600, 900, top_down=True), ("bmp", 600, 900), "2:3"),
        ]
        for fname, raw, expected_hdr, expected_bucket in cases:
            with self.subTest(fname=fname):
                p = self.tmp_path / fname
                p.write_bytes(raw)
                parsed = audit.inspect_image_header(p)
                self.assertEqual(parsed, expected_hdr)
                assert parsed is not None
                self.assertEqual(audit.classify_aspect_bucket(parsed[1], parsed[2]), expected_bucket)

        corrupt = self.tmp_path / "corrupt.png"
        corrupt.write_bytes(b"NOT_AN_IMAGE_AT_ALL")
        self.assertIsNone(audit.inspect_image_header(corrupt))

    def test_truncated_and_malformed_headers(self):
        path = self.tmp_path / "image"
        png, jpg, bmp = _make_png(32, 16), _make_jpeg(32, 16), _make_bmp(32, 16)
        webp = _make_webp_vp8x(32, 16)
        for header in (png, jpg[:-2], bmp, webp, _make_webp_vp8(32, 16), _make_webp_vp8l(32, 16)):
            for length in range(len(header)):
                path.write_bytes(header[:length])
                self.assertIsNone(audit.inspect_image_header(path), (header[:16], length))
        for raw in (png[:-4] + bytes(4), png[:11] + b"\x0c" + png[12:],
                    jpg[:29] + b"\x03" + jpg[30:], jpg[:2] + b"junk" + jpg[2:],
                    bmp[:14] + struct.pack("<I", 124) + bmp[18:],
                    webp[:16] + bytes(4) + webp[20:], webp[:4] + bytes(4) + webp[8:],
                    _make_webp_vp8l(32, 16)[:-2] + b"\xe0\0"):
            path.write_bytes(raw)
            self.assertIsNone(audit.inspect_image_header(path), raw)

    def test_installed_app_model_paths(self):
        app = self.tmp_path / "AgentRocko_apps" / "rocko-lora-studio"
        model = app / "data/models/flux"
        for path in ("data/models/flux", str(model)):
            self.assertEqual(main._resolve_base_model(app, path), (str(model.resolve()), None))
        self.assertTrue(main._resolve_base_model(app, "data/models/AgentRocko_apps/other")[1])
        sibling = app.parent / "other/models"
        self.assertNotIn(sibling, main._allowed_model_dirs(app, {"models_dir": str(sibling)}))

    def test_status_poll_sharing_violation(self):
        path = self.tmp_path / "state.json"
        error = PermissionError()
        error.winerror = 5
        replace = os.replace
        def busy_once(src, dst):
            if mocked.call_count == 1:
                raise error
            replace(src, dst)

        with patch("os.replace", side_effect=busy_once) as mocked:
            audit.runner._atomic_write_json(path, {"state": "ready"})
            self.assertEqual(mocked.call_count, 2)
        self.assertEqual(json.loads(path.read_text()), {"state": "ready"})
        self.assertFalse(list(self.tmp_path.glob("*.tmp")))

    def test_gpu_fallback_costs_match_recommended_settings(self):
        for resolution in (512, 768, 1024):
            rows = audit.build_gpu_budget_matrix(image_count=20, resolution=resolution, rank=128)
            for row in rows:
                arch, gpu = row["arch"], row["gpu_vram_gb"]
                res, rank = row["recommended_resolution"], row["recommended_rank"]
                cost = audit.runner.estimate_vram_mb(arch, res, rank)
                self.assertEqual(row["estimated_vram_mb"], cost)
                self.assertEqual(row["status"] == "oom", cost > gpu * 1024)
                if row["status"] == "oom":
                    self.assertEqual(row["eta_minutes"], 0)
                if arch == "sdxl" and gpu == 8:
                    self.assertEqual((row["status"], res, rank), ("rank_only", resolution, 8))
                    direct = audit.build_gpu_budget_matrix(image_count=20, resolution=res, rank=rank)
                    expected = next(r for r in direct if r["arch"] == arch and r["gpu_vram_gb"] == gpu)
                    self.assertEqual(row["eta_minutes"], expected["eta_minutes"])

    def test_unreadable_files_do_not_inflate_training_steps(self):
        folder = self.tmp_path / "data/datasets/test"
        folder.mkdir(parents=True)
        for i in range(12):
            (folder / f"{i}.png").touch()
        dataset = dict(id="test", name="test", folder="test")
        report = audit.audit_dataset(self.tmp_path, dataset)
        self.assertEqual(len(report["unreadable_images"]), 12)
        self.assertEqual(report["gpu_budget_matrix"], audit.build_gpu_budget_matrix(image_count=0))
        (folder / "0.png").write_bytes(_make_png(32, 16))
        with patch.object(audit.store, "sha256_file", side_effect=PermissionError):
            report = audit.audit_dataset(self.tmp_path, dataset)
        self.assertEqual(len(report["unreadable_images"]), 12)
        self.assertEqual(report["valid_images"], 0)

    def test_long_filename_samples_fit_response_budget(self):
        dataset = dict(id="test", name="test", folder="test", trigger_word="sample",
                       items=[{"filename": f"{i}-{'猫' * 100}.png"} for i in range(20)])
        report = audit.audit_dataset(self.tmp_path, dataset)
        self.assertEqual(report["caption_audit"]["missing_captions"], 20)
        self.assertLess(len(json.dumps({"ok": True, **report})), 36_000)

    def test_read_only_path_guards(self):
        ctx = {**self.ctx, "read_only": True}
        for db in ("/mnt/c/app/data/app.sqlite3", "x/../app.sqlite3"):
            result = main.invoke("dataset_audit", {"dataset_id": "test"}, {**ctx, "db_path": db})
            self.assertEqual(result["error"]["code"], "runtime.unsafe_path")
        missing = main.invoke("dataset_audit", {"dataset_id": "test"}, ctx)
        self.assertEqual(missing["error"]["code"], "lora.not_found")
        self.assertFalse(Path(ctx["db_path"]).exists())
        folder = self.tmp_path / "data/datasets/test"
        folder.mkdir(parents=True)
        (folder / "alias").mkdir()
        with patch.object(Path, "is_junction", create=True, new=lambda p: p.name == "alias"):
            with self.assertRaises(audit.runner.RuntimeSecurityError):
                audit._discover_folder_images(folder)
        with patch.object(Path, "is_symlink", new=lambda p: p.name == "image.txt"):
            with self.assertRaises(audit.runner.RuntimeSecurityError):
                audit._read_sidecar_caption(folder / "image.png", folder)

    def test_dataset_audit_full_report_captions_triggers_dups_and_gpu_matrix(self) -> None:
        ds_dir = self.tmp_path / "data" / "datasets" / "portraits"
        ds_dir.mkdir(parents=True, exist_ok=True)
        dup_bytes = _make_png(1024, 1024, b"IDENTICAL_PIXEL_STREAM")
        (ds_dir / "01.png").write_bytes(dup_bytes)
        (ds_dir / "02_dup.png").write_bytes(dup_bytes)  # exact SHA-256 duplicate
        (ds_dir / "03.jpg").write_bytes(_make_jpeg(1920, 1080))
        (ds_dir / "04.webp").write_bytes(_make_webp_vp8x(768, 1024))
        (ds_dir / "05.bmp").write_bytes(_make_bmp(512, 512, top_down=True))  # low-res vs 1024
        (ds_dir / "06_corrupt.png").write_bytes(b"CORRUPT_PNG_BYTES")
        # Empty sidecar .txt test on disk-only image
        (ds_dir / "07_empty_txt.png").write_bytes(_make_png(1024, 1024, b"EMPTYTXT"))
        (ds_dir / "07_empty_txt.txt").write_text("   \n", encoding="utf-8")
        (ds_dir / "07_disk_only.png").write_bytes(_make_png(1024, 1024, b"EXTRA"))  # unregistered on disk, no .txt

        saved = main.invoke(
            "dataset_save",
            {
                "name": "Neon Portraits",
                "trigger_word": "nprt",
                "folder": "portraits",
                "items": [
                    {"filename": "01.png", "caption": "nprt studio portrait, soft key light on slate backdrop"},
                    {"filename": "02_dup.png", "caption": "nprt close up portrait with warm rim lighting"},
                    {"filename": "03.jpg", "caption": "studio shot without trigger word, wide framing"},
                    {"filename": "04.webp", "caption": "nprt short"},  # over-short (<20 chars)
                    {"filename": "05.bmp", "caption": ""},  # missing caption
                    {"filename": "06_corrupt.png", "caption": "nprt corrupt test image description long enough"},
                    {"filename": "08_missing.png", "caption": "nprt missing image file description long enough"},
                ],
            },
            self.ctx,
        )
        self.assertTrue(saved["ok"], saved)

        # Also verify dataset_audit works in read_only=True mode!
        ro_ctx = {**self.ctx, "read_only": True}
        res = main.invoke(
            "dataset_audit",
            {"dataset_id": saved["dataset_id"], "resolution": 1024, "rank": 16, "min_caption_chars": 20},
            ro_ctx,
        )
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["dataset_id"], saved["dataset_id"])
        self.assertEqual(res["status"], "issues")
        self.assertEqual(res["total_images"], 9)
        self.assertEqual(res["valid_images"], 7)
        self.assertEqual(res["unregistered_images_count"], 2)
        self.assertEqual(res["missing_images"], ["08_missing.png"])
        self.assertEqual(res["unreadable_images"], ["06_corrupt.png"])

        # Resolution & aspect buckets
        rs = res["resolution_summary"]
        self.assertEqual((rs["min_width"], rs["max_width"]), (512, 1920))
        self.assertEqual((rs["min_height"], rs["max_height"]), (512, 1080))
        self.assertEqual(rs["low_res_count"], 2)  # 768x1024 and 512x512 both have min(w,h) < 1024
        buckets = {b["bucket"]: b["count"] for b in res["aspect_buckets"]}
        self.assertEqual(buckets["1:1"], 5)  # 01, 02_dup, 05, 07_empty_txt, 07_disk_only
        self.assertEqual(buckets["16:9"], 1)
        self.assertEqual(buckets["3:4"], 1)

        # Captions & trigger coverage
        ca = res["caption_audit"]
        self.assertEqual(ca["missing_captions"], 2)  # 05.bmp and 07_disk_only.png
        self.assertEqual(ca["empty_captions"], 1)  # 07_empty_txt.png with whitespace-only .txt
        self.assertEqual(ca["short_captions"], 1)  # 04.webp ("nprt short")
        self.assertEqual(ca["trigger_hits"], 5)  # 01, 02_dup, 04, 06, 08
        self.assertAlmostEqual(ca["trigger_coverage_pct"], 55.6, delta=0.1)
        self.assertIn("03.jpg", ca["missing_trigger_files"])
        self.assertIn("07_empty_txt.png", ca["empty_caption_files"])

        # Exact SHA-256 duplicates
        ds_dup = res["duplicate_summary"]
        self.assertEqual(ds_dup["duplicate_groups_count"], 1)
        self.assertEqual(ds_dup["duplicate_file_count"], 1)
        self.assertEqual(sorted(res["duplicate_groups"][0]["files"]), ["01.png", "02_dup.png"])

        # Deterministic VRAM + step/ETA budget matrix across 8/12/24/48GB for FLUX.2, Wan 2.2, Qwen-Image, SDXL
        matrix = res["gpu_budget_matrix"]
        self.assertEqual(len(matrix), 16)  # 4 presets x 4 GPU tiers
        arches_seen = {m["arch"] for m in matrix}
        self.assertEqual(arches_seen, {"flux2", "wan22", "qwen_image", "sdxl"})
        tiers_seen = {m["gpu_vram_gb"] for m in matrix}
        self.assertEqual(tiers_seen, {8, 12, 24, 48})

        flux2_8 = next(m for m in matrix if m["arch"] == "flux2" and m["gpu_vram_gb"] == 8)
        flux2_24 = next(m for m in matrix if m["arch"] == "flux2" and m["gpu_vram_gb"] == 24)
        sdxl_24 = next(m for m in matrix if m["arch"] == "sdxl" and m["gpu_vram_gb"] == 24)
        self.assertFalse(flux2_8["fits"])
        self.assertEqual(flux2_8["status"], "oom")
        self.assertTrue(flux2_24["fits"])
        self.assertEqual(flux2_24["status"], "fit")
        self.assertTrue(sdxl_24["fits"])
        self.assertGreater(flux2_24["eta_minutes"], sdxl_24["eta_minutes"])

        # Output stays well within 36,000 B sync stdout budget
        self.assertLess(len(json.dumps(res).encode("utf-8")), 36_000)

        # Clean ready dataset check (10 unique images, >=20 char captions, 100% trigger coverage)
        clean_dir = self.tmp_path / "data" / "datasets" / "clean_set"
        clean_dir.mkdir(parents=True, exist_ok=True)
        clean_items = []
        for idx in range(10):
            fn = f"img_{idx:02d}.png"
            (clean_dir / fn).write_bytes(_make_png(1024, 1024, f"unique-{idx}".encode()))
            clean_items.append({"filename": fn, "caption": f"zqvessel ceramic vase angle {idx}, soft studio lighting"})
        clean_ds = main.invoke(
            "dataset_save",
            {"name": "Clean Set", "trigger_word": "zqvessel", "folder": "clean_set", "items": clean_items},
            self.ctx,
        )
        self.assertTrue(clean_ds["ok"])
        clean_audit = main.invoke("dataset_audit", {"dataset_id": clean_ds["dataset_id"], "arch": "flux"}, ro_ctx)
        self.assertTrue(clean_audit["ok"], clean_audit)
        self.assertEqual(clean_audit["status"], "ready")
        self.assertEqual(clean_audit["caption_audit"]["trigger_coverage_pct"], 100.0)
        self.assertEqual(clean_audit["duplicate_summary"]["duplicate_file_count"], 0)
        self.assertEqual(len(clean_audit["gpu_budget_matrix"]), 20)  # focus arch 'flux' + 4 presets x 4 tiers

        # Deterministic: second call returns identical result
        res2 = main.invoke(
            "dataset_audit",
            {"dataset_id": saved["dataset_id"], "resolution": 1024, "rank": 16, "min_caption_chars": 20},
            ro_ctx,
        )
        self.assertEqual(res, res2)

    def test_dataset_audit_blocks_c_drive_traversal_and_symlinks(self) -> None:
        # 1. C: drive db_path blocked
        bad_ctx = {**self.ctx, "db_path": "C:\\Users\\test\\data\\app.sqlite3"}
        r_c = main.invoke("dataset_audit", {"dataset_id": "ds-any"}, bad_ctx)
        self.assertFalse(r_c["ok"])
        self.assertEqual(r_c["error"]["code"], "runtime.unsafe_path")

        # 2. Tampered DB folder with C: or '..' traversal blocked
        ds_dir = self.tmp_path / "data" / "datasets" / "okds"
        ds_dir.mkdir(parents=True, exist_ok=True)
        (ds_dir / "a.png").write_bytes(_make_png(1024, 1024))
        saved = main.invoke(
            "dataset_save",
            {
                "name": "SafeDS",
                "trigger_word": "trg",
                "folder": "okds",
                "items": [{"filename": "a.png", "caption": "trg clean long enough caption text"}],
            },
            self.ctx,
        )
        self.assertTrue(saved["ok"])
        did = saved["dataset_id"]

        for bad_folder in ("C:\\Windows", "/mnt/c/Users", "../outside", "okds/../../escape"):
            with sqlite3.connect(self.ctx["db_path"]) as db:
                db.execute("UPDATE lora_datasets SET folder=? WHERE id=?", (bad_folder, did))
            db.close()
            res = main.invoke("dataset_audit", {"dataset_id": did}, self.ctx)
            self.assertFalse(res["ok"], f"Expected rejection for folder={bad_folder}: {res}")
            self.assertEqual(res["error"]["code"], "runtime.unsafe_path")

        # Restore folder and test symlink inside dataset folder
        with sqlite3.connect(self.ctx["db_path"]) as db:
            db.execute("UPDATE lora_datasets SET folder='okds' WHERE id=?", (did,))
        db.close()
        outside_img = self.tmp_path / "secret.png"
        outside_img.write_bytes(_make_png(512, 512))
        link_img = ds_dir / "leak.png"
        try:
            os.symlink(outside_img, link_img)
        except OSError as exc:
            if getattr(exc, "winerror", None) == 1314:
                return
            raise
        res_sym = main.invoke("dataset_audit", {"dataset_id": did}, self.ctx)
        self.assertFalse(res_sym["ok"])
        self.assertEqual(res_sym["error"]["code"], "runtime.unsafe_path")

    def test_manifest_contract_and_strict_csp_ui(self) -> None:
        manifest_path = ROOT / "rocko-app.json"
        raw_manifest = manifest_path.read_bytes()
        self.assertLess(len(raw_manifest), 65_536)
        manifest = json.loads(raw_manifest.decode("utf-8"))
        self.assertEqual(manifest["version"], "0.3.1")
        self.assertIn("workspace.read", manifest["permissions"])

        audit_tool = next(t for t in manifest["tools"] if t["name"] == "dataset_audit")
        self.assertEqual(audit_tool["permissions"], ["data.read", "workspace.read"])
        self.assertLessEqual(len(json.dumps(audit_tool["input_schema"], separators=(",", ":")).encode()), 8192)
        self.assertLessEqual(len(json.dumps(audit_tool["output_schema"], separators=(",", ":")).encode()), 8192)

        # Strict CSP UI check: zero inline <style>, zero inline style="...", zero inline event handlers, zero innerHTML
        html = (ROOT / "ui" / "index.html").read_text(encoding="utf-8")
        js = (ROOT / "ui" / "app.js").read_text(encoding="utf-8")
        self.assertNotIn("<style", html.lower())
        self.assertNotRegex(html, r"\bstyle\s*=")
        self.assertNotRegex(html, r"\bon[a-z]+\s*=")
        self.assertNotIn("innerHTML", js)
        css = (ROOT / "ui" / "shell.css").read_text(encoding="utf-8")
        self.assertRegex(css, r"#audit-panel,\s*\.audit-subcard\s*\{[^}]*overflow-wrap:\s*anywhere")
        self.assertIn("cell.status === 'oom' ? cell.note", js)
        for script in (ROOT / "ui").glob("*.js"):
            self.assertNotRegex(script.read_text(encoding="utf-8"), r"\.style\b|innerHTML|setAttribute\(['\"]style")
        main._check_schema({"ok": True, "gpu_budget_matrix": audit.build_gpu_budget_matrix(
            image_count=10, rank=128)}, audit_tool["output_schema"])
        self.assertIn("audit-panel", html)
        self.assertIn("dataset_audit", js)

        # Platform contracts check when importable
        try:
            from agent_rocko.rocko_apps_contracts import (
                collect_distributable_files,
                load_manifest_file,
                scan_distributable_files_for_secrets,
            )
        except ImportError:
            return
        loaded = load_manifest_file(manifest_path, expected_app_id="rocko-lora-studio")
        self.assertEqual(loaded.version, "0.3.1")
        files = collect_distributable_files(ROOT)
        self.assertEqual(scan_distributable_files_for_secrets(files), [])


if __name__ == "__main__":
    unittest.main()
