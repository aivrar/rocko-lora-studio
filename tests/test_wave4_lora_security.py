"""Wave 4 security & reliability regression tests for Rocko LoRA Studio v0.2.3."""
from __future__ import annotations

from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import main  # noqa: E402
import runner  # noqa: E402
import store  # noqa: E402


class Wave4LoraSecurityTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        (self.tmp_path / "data").mkdir(parents=True, exist_ok=True)
        self.ctx = {
            "app_id": "rocko-lora-studio",
            "db_path": str(self.tmp_path / "data" / "app.sqlite3"),
            "read_only": False,
            "job_id": "j-w4",
            "gpu_lease_id": "lease-1",
            "gpu_device": "cuda:0",
            "report_progress": lambda *a: None,
        }

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _create_dataset(self) -> tuple[str, int]:
        ds_dir = self.tmp_path / "data" / "datasets" / "ds1"
        ds_dir.mkdir(parents=True, exist_ok=True)
        (ds_dir / "01.png").write_bytes(b"PNG")
        res = main.invoke(
            "dataset_save",
            {
                "name": "DS1",
                "trigger_word": "trg1",
                "folder": "ds1",
                "items": [{"filename": "01.png", "caption": "trg1 sample"}],
            },
            self.ctx,
        )
        self.assertTrue(res["ok"], res)
        return res["dataset_id"], res["revision"]

    def _make_mock_runners(self, *, fail_phase: str | None = None, commit_sha: str = "1" * 40):
        recorded: dict = {"run_cmds": [], "capture_cmds": []}

        def run_cmd(cmd: list[str], cwd: Path, env: dict[str, str], timeout_s: float) -> tuple[int, list[str]]:
            recorded["run_cmds"].append(list(cmd))
            if len(cmd) >= 2 and Path(cmd[0]).name.lower().startswith("git") and cmd[1] == "clone":
                if fail_phase == "clone":
                    return 128, ["fatal: simulated clone error"]
                target = Path(cmd[-1])
                (target / "toolkit").mkdir(parents=True, exist_ok=True)
                (target / "toolkit" / "__init__.py").write_text(f"COMMIT = {commit_sha!r}\n", encoding="utf-8")
                (target / "run.py").write_text(f"print({commit_sha!r})\n", encoding="utf-8")
                (target / "requirements.txt").write_text("# empty\n", encoding="utf-8")
                return 0, ["cloned"]
            if len(cmd) >= 3 and cmd[1] == "-m" and cmd[2] == "venv":
                if fail_phase == "venv":
                    return 1, ["venv failed"]
                venv_dir = Path(cmd[-1])
                py_path = venv_dir / runner._venv_python_rel()
                py_path.parent.mkdir(parents=True, exist_ok=True)
                py_path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
                return 0, ["venv ok"]
            if len(cmd) >= 4 and cmd[1] == "-m" and cmd[2] == "pip" and cmd[3] == "install":
                if fail_phase == "pip":
                    return 1, ["pip failed"]
                return 0, ["pip ok"]
            return 0, ["ok"]

        def capture_cmd(cmd: list[str], cwd: Path, env: dict[str, str], timeout_s: float) -> tuple[int, str, str]:
            recorded["capture_cmds"].append(list(cmd))
            if "rev-parse" in cmd:
                return 0, commit_sha + "\n", ""
            if len(cmd) >= 4 and cmd[1] == "-m" and cmd[2] == "pip" and cmd[3] == "--version":
                return 0, "pip 25.0\n", ""
            if len(cmd) >= 3 and cmd[1] == "-c" and "torch" in cmd[2]:
                return 0, json.dumps({"importable": True, "version": "2.6", "cuda_available": True, "cuda_version": "12.4"}) + "\n", ""
            if len(cmd) >= 3 and cmd[1] == "-c" and "import toolkit" in cmd[2]:
                if fail_phase == "verify":
                    return 1, "", "ImportError: broken toolkit"
                return 0, "TOOLKIT_OK\n", ""
            return 0, "", ""

        return run_cmd, capture_cmd, recorded

    # ------------------------------------------------------------------ 1. Schema validation, base_model confinement, revision conflict
    def test_1_invoke_enforces_input_schema_and_numeric_bounds(self) -> None:
        did, _ = self._create_dataset()
        base_plan = {
            "name": "Valid",
            "dataset_id": did,
            "arch": "flux2",
            "base_model": "data/models/flux2",
            "rank": 16,
            "steps": 100,
            "learning_rate": 0.0001,
            "resolution": 1024,
        }
        bad_cases = [
            {**base_plan, "rank": 0},
            {**base_plan, "rank": 256},
            {**base_plan, "rank": True},
            {**base_plan, "steps": 0},
            {**base_plan, "steps": -5},
            {**base_plan, "steps": 999999},
            {**base_plan, "steps": "100"},
            {**base_plan, "learning_rate": 0.0},
            {**base_plan, "learning_rate": 5.0},
            {**base_plan, "learning_rate": float("nan")},
            {**base_plan, "learning_rate": float("inf")},
            {**base_plan, "resolution": 999},
            {**base_plan, "unexpected_field": 1},
            {**base_plan, "name": "   "},
            {**base_plan, "name": "bad\x07name"},
        ]
        for payload in bad_cases:
            with self.subTest(payload=payload):
                res = main.invoke("plan_save", payload, self.ctx)
                self.assertFalse(res["ok"], res)
                self.assertEqual(res["error"]["code"], "lora.invalid")

        # Unknown field on no-arg tools rejected
        bad_list = main.invoke("dataset_list", {"extra": True}, self.ctx)
        self.assertFalse(bad_list["ok"])
        self.assertEqual(bad_list["error"]["code"], "lora.invalid")

        # Dataset item count / type validation
        bad_items = main.invoke(
            "dataset_save",
            {"name": "TooMany", "trigger_word": "x", "folder": "ds1", "items": [{"filename": "a.png", "caption": "c"}] * 201},
            self.ctx,
        )
        self.assertFalse(bad_items["ok"])
        self.assertEqual(bad_items["error"]["code"], "lora.invalid")

    def test_1_absolute_base_model_confined_and_parent_symlinks_blocked(self) -> None:
        did, _ = self._create_dataset()
        plan_base = {
            "name": "PathTest",
            "dataset_id": did,
            "arch": "flux2",
            "rank": 16,
            "steps": 100,
            "learning_rate": 0.0001,
            "resolution": 1024,
        }

        # Disallowed absolute & relative paths outside allowed model dirs
        for bad_model in (
            "/etc/passwd",
            "/var/lib/agent-rocko/secrets/keys",
            "E:\\AgentRocko\\guardian-state\\cli-sign-in.json",
            "C:\\Windows\\System32",
            "/mnt/c/models/flux2",
            str(self.tmp_path / "data" / "app.sqlite3"),
            "data/app.sqlite3",
            "src/main.py",
        ):
            with self.subTest(base_model=bad_model):
                res = main.invoke("plan_save", {**plan_base, "base_model": bad_model}, self.ctx)
                self.assertFalse(res["ok"], f"Expected rejection for {bad_model}: {res}")
                self.assertEqual(res["error"]["code"], "runtime.unsafe_path")

        # Allowed absolute path under app_dir/data/models
        local_model = self.tmp_path / "data" / "models" / "flux2-dev"
        local_model.mkdir(parents=True, exist_ok=True)
        ok_local = main.invoke("plan_save", {**plan_base, "base_model": str(local_model)}, self.ctx)
        self.assertTrue(ok_local["ok"], ok_local)

        # Allowed absolute path under configured models_dir (context or env)
        ext_models = self.tmp_path / "shared_models"
        (ext_models / "flux2-ext").mkdir(parents=True, exist_ok=True)
        ctx_ext = {**self.ctx, "models_dir": str(ext_models)}
        ok_ext = main.invoke("plan_save", {**plan_base, "base_model": str(ext_models / "flux2-ext")}, ctx_ext)
        self.assertTrue(ok_ext["ok"], ok_ext)

        # Parent symlink segment inside allowed models_dir must be rejected (cross-platform via mock)
        sym_dir = ext_models / "sym_parent_mock"
        sym_dir.mkdir(parents=True, exist_ok=True)
        orig_is_symlink = Path.is_symlink

        def fake_is_symlink(p: Path) -> bool:
            if main._norm_cmp(p) == main._norm_cmp(sym_dir):
                return True
            return orig_is_symlink(p)

        with mock.patch.object(Path, "is_symlink", autospec=True, side_effect=fake_is_symlink):
            bad_sym_mock = main.invoke("plan_save", {**plan_base, "base_model": str(sym_dir / "weights.safetensors")}, ctx_ext)
        self.assertFalse(bad_sym_mock["ok"], bad_sym_mock)
        self.assertEqual(bad_sym_mock["error"]["code"], "runtime.unsafe_path")

        # Also test real OS symlink when permitted
        sym_parent = ext_models / "sym_parent"
        try:
            sym_parent.symlink_to(ext_models / "flux2-ext", target_is_directory=True)
        except OSError as exc:
            if getattr(exc, "winerror", None) == 1314:
                return
            raise
        bad_sym = main.invoke("plan_save", {**plan_base, "base_model": str(sym_parent / "weights.safetensors")}, ctx_ext)
        self.assertFalse(bad_sym["ok"], bad_sym)
        self.assertEqual(bad_sym["error"]["code"], "runtime.unsafe_path")

    def test_1_revision_check_required_on_dataset_and_plan_updates(self) -> None:
        did, rev = self._create_dataset()
        # Omitting expected_revision when updating an existing dataset MUST fail with lora.revision_conflict
        no_rev_ds = main.invoke(
            "dataset_save",
            {
                "dataset_id": did,
                "name": "Overwrite Attempt",
                "trigger_word": "trg1",
                "folder": "ds1",
                "items": [{"filename": "01.png", "caption": "hijacked"}],
            },
            self.ctx,
        )
        self.assertFalse(no_rev_ds["ok"], no_rev_ds)
        self.assertEqual(no_rev_ds["error"]["code"], "lora.revision_conflict")
        self.assertEqual(no_rev_ds["error"]["current_revision"], rev)

        # Providing matching expected_revision succeeds and bumps revision
        ok_ds = main.invoke(
            "dataset_save",
            {
                "dataset_id": did,
                "name": "Updated DS1",
                "trigger_word": "trg1",
                "folder": "ds1",
                "items": [{"filename": "01.png", "caption": "updated"}],
                "expected_revision": rev,
            },
            self.ctx,
        )
        self.assertTrue(ok_ds["ok"], ok_ds)
        self.assertEqual(ok_ds["revision"], rev + 1)

        # Same strict check for plan_save
        pl = main.invoke(
            "plan_save",
            {
                "name": "Plan1",
                "dataset_id": did,
                "arch": "flux2",
                "base_model": "data/models/flux2",
                "rank": 16,
                "steps": 100,
                "learning_rate": 0.0001,
                "resolution": 1024,
            },
            self.ctx,
        )
        self.assertTrue(pl["ok"], pl)
        no_rev_pl = main.invoke(
            "plan_save",
            {
                "plan_id": pl["plan_id"],
                "name": "Plan1 Overwrite",
                "dataset_id": did,
                "arch": "flux2",
                "base_model": "data/models/flux2",
                "rank": 32,
                "steps": 200,
                "learning_rate": 0.0001,
                "resolution": 1024,
            },
            self.ctx,
        )
        self.assertFalse(no_rev_pl["ok"], no_rev_pl)
        self.assertEqual(no_rev_pl["error"]["code"], "lora.revision_conflict")
        self.assertEqual(no_rev_pl["error"]["current_revision"], 1)

    # ------------------------------------------------------------------ 2. store.connect(read_only=True) never mutates disk
    def test_2_readonly_connect_never_creates_or_mutates_disk_and_handles_missing_tables(self) -> None:
        fresh_db = self.tmp_path / "data" / "nonexistent.sqlite3"
        ro_ctx = {**self.ctx, "db_path": str(fresh_db), "read_only": True}

        # Non-existent DB: must NOT create file on disk
        self.assertEqual(main.invoke("dataset_list", {}, ro_ctx), {"ok": True, "datasets": []})
        self.assertEqual(main.invoke("plan_list", {}, ro_ctx), {"ok": True, "plans": []})
        self.assertEqual(main.invoke("run_list", {}, ro_ctx), {"ok": True, "runs": []})
        self.assertFalse(fresh_db.exists(), "read_only=True must not create DB file on disk")

        # Existing empty SQLite file (e.g., host app_state only, no lora_* tables): must NOT mutate schema
        empty_db = self.tmp_path / "data" / "host_only.sqlite3"
        with closing(sqlite3.connect(str(empty_db))) as c:
            c.execute("CREATE TABLE app_state (id INTEGER PRIMARY KEY, state_revision INTEGER)")
            c.execute("INSERT INTO app_state VALUES (1, 1)")
            c.commit()
        before_bytes = empty_db.read_bytes()
        ro_empty_ctx = {**self.ctx, "db_path": str(empty_db), "read_only": True}
        self.assertEqual(main.invoke("dataset_list", {}, ro_empty_ctx), {"ok": True, "datasets": []})
        self.assertEqual(main.invoke("plan_list", {}, ro_empty_ctx), {"ok": True, "plans": []})
        self.assertEqual(main.invoke("run_list", {}, ro_empty_ctx), {"ok": True, "runs": []})
        not_found = main.invoke("dataset_get", {"dataset_id": "ds-missing"}, ro_empty_ctx)
        self.assertFalse(not_found["ok"])
        self.assertEqual(not_found["error"]["code"], "lora.not_found")
        self.assertEqual(empty_db.read_bytes(), before_bytes, "read_only=True must not mutate existing DB")

        # Direct query_only check
        with closing(store.connect(str(empty_db), read_only=True)) as ro_con:
            with self.assertRaises(sqlite3.OperationalError):
                ro_con.execute("CREATE TABLE should_fail (x INT)")

    # ------------------------------------------------------------------ 3. External lockfile & per-run train_active markers
    def test_3_external_runtime_lock_and_per_run_train_active_markers(self) -> None:
        rt = self.tmp_path / "data" / "runtime"
        rt.mkdir(parents=True, exist_ok=True)
        lock_file = self.tmp_path / "data" / runner.RUNTIME_LOCK_FILE

        # Two concurrent runs create separate train_active.<run_id>.json markers; finishing run-1 leaves run-2 protected!
        m1 = runner._train_active_marker(rt, "run-alpha")
        m2 = runner._train_active_marker(rt, "run-beta")
        self.assertNotEqual(m1, m2)
        self.assertEqual(m1.name, "train_active.run-alpha.json")
        self.assertEqual(m2.name, "train_active.run-beta.json")
        runner._atomic_write_json(m1, {"run_id": "run-alpha", "pid": os.getpid(), "started_at": int(time.time())})
        runner._atomic_write_json(m2, {"run_id": "run-beta", "pid": os.getpid(), "started_at": int(time.time())})
        self.assertTrue(runner.is_training_active(self.tmp_path))

        # Run 1 finishes and removes ONLY its own marker
        m1.unlink()
        self.assertTrue(runner.is_training_active(self.tmp_path), "run-beta marker must still protect runtime")
        busy = main.invoke("runtime_remove", {}, self.ctx)
        self.assertFalse(busy["ok"])
        self.assertEqual(busy["error"]["code"], "runtime.busy")
        self.assertEqual(busy["error"]["status"], 409)

        # Run 2 finishes -> now runtime_remove succeeds and lockfile lives OUTSIDE data/runtime/
        m2.unlink()
        self.assertFalse(runner.is_training_active(self.tmp_path))
        ok_rm = main.invoke("runtime_remove", {}, self.ctx)
        self.assertTrue(ok_rm["ok"], ok_rm)
        self.assertTrue(ok_rm["removed"])
        self.assertFalse(rt.exists())
        self.assertTrue(lock_file.is_file(), "External data/.runtime.lock must remain outside data/runtime/")

        # Verify _runtime_lock actually serializes concurrent remove_runtime vs start_runtime_install
        entered = threading.Event()
        release = threading.Event()
        second_acquired = threading.Event()

        def holder():
            with runner._runtime_lock(self.tmp_path):
                entered.set()
                release.wait(timeout=5)

        def waiter():
            entered.wait(timeout=5)
            with runner._runtime_lock(self.tmp_path):
                second_acquired.set()

        t1 = threading.Thread(target=holder)
        t2 = threading.Thread(target=waiter)
        t1.start()
        t2.start()
        self.assertTrue(entered.wait(timeout=5))
        time.sleep(0.1)
        self.assertFalse(second_acquired.is_set(), "_runtime_lock must block concurrent lifecycle callers")
        release.set()
        t1.join(timeout=5)
        t2.join(timeout=5)
        self.assertTrue(second_acquired.is_set())

    # ------------------------------------------------------------------ 4. Staged install preserves working runtime on failure
    def test_4_staged_install_preserves_working_runtime_and_cleans_staging_on_failure(self) -> None:
        # 1. Install working runtime v1
        commit_v1 = "a" * 40
        run1, cap1, _ = self._make_mock_runners(commit_sha=commit_v1)
        st1 = runner.execute_runtime_install(self.tmp_path, reuse_system_torch=True, run_cmd=run1, capture_cmd=cap1)
        self.assertEqual(st1["state"], "ready")
        self.assertEqual(st1["installed_commit"], commit_v1)
        rt = self.tmp_path / "data" / "runtime"
        self.assertEqual(list(rt.glob(".staging_*")), [])

        # 2. Reinstall fails during verify phase -> working v1 MUST remain intact & ready, and staging dir cleaned up!
        commit_v2 = "b" * 40
        run2, cap2, rec2 = self._make_mock_runners(fail_phase="verify", commit_sha=commit_v2)
        with self.assertRaises(RuntimeError):
            runner.execute_runtime_install(self.tmp_path, reuse_system_torch=True, run_cmd=run2, capture_cmd=cap2)

        # Verify staging was cleaned in finally
        self.assertEqual(list(rt.glob(".staging_*")), [])
        self.assertEqual(list(rt.glob(".backup_*")), [])
        # Verify working v1 files and receipt were NOT destroyed
        self.assertIn(commit_v1, (rt / "ai-toolkit" / "run.py").read_text(encoding="utf-8"))
        receipt = json.loads((rt / runner.INSTALL_RECEIPT_FILE).read_text(encoding="utf-8"))
        self.assertEqual(receipt["commit"], commit_v1)
        rt_status = main.invoke("runtime_status", {}, self.ctx)
        self.assertTrue(rt_status["ok"] and rt_status["ready"], rt_status)
        self.assertEqual(rt_status["install_status"]["installed_commit"], commit_v1)

        # Verify git clone included '--' before repo URL
        clone_cmd = rec2["run_cmds"][0]
        dash_idx = clone_cmd.index("--")
        self.assertEqual(clone_cmd[dash_idx + 1], runner.AI_TOOLKIT_REPO_URL)

        # 3. Successful reinstall swaps atomically to v2 and cleans backup/staging
        run3, cap3, _ = self._make_mock_runners(commit_sha=commit_v2)
        st3 = runner.execute_runtime_install(self.tmp_path, reuse_system_torch=True, run_cmd=run3, capture_cmd=cap3)
        self.assertEqual(st3["state"], "ready")
        self.assertEqual(st3["installed_commit"], commit_v2)
        self.assertIn(commit_v2, (rt / "ai-toolkit" / "run.py").read_text(encoding="utf-8"))
        self.assertEqual(list(rt.glob(".staging_*")), [])
        self.assertEqual(list(rt.glob(".backup_*")), [])

    # ------------------------------------------------------------------ 5. VRAM for all 9 arches, Windows taskkill, -r=, git --
    def test_5_vram_presets_cover_all_9_supported_arches(self) -> None:
        self.assertEqual(len(runner.SUPPORTED_ARCHS), 9)
        for arch in runner.SUPPORTED_ARCHS:
            with self.subTest(arch=arch):
                v512 = runner.estimate_vram_mb(arch, 512, 16)
                v1024 = runner.estimate_vram_mb(arch, 1024, 16)
                v1024_r32 = runner.estimate_vram_mb(arch, 1024, 32)
                self.assertIsInstance(v512, int)
                self.assertIsInstance(v1024, int)
                self.assertIsInstance(v1024_r32, int)
                assert v512 is not None and v1024 is not None and v1024_r32 is not None
                self.assertGreater(v512, 0)
                self.assertLess(v512, v1024)
                self.assertGreater(v1024_r32, v1024)

    def test_5_filter_requirements_handles_equals_and_whitespace_includes(self) -> None:
        repo = self.tmp_path / "repo"
        req = "\n".join([
            "torch==2.5.1",
            "-r=extra/base.txt",
            "--requirement=extra/video.txt",
            "-r   extra/spaced.txt",
            "--requirement\textra/tabbed.txt",
        ])
        filtered, skipped, has_rem = runner.filter_requirements_text(req, skip_torch=True, repo_dir=repo)
        self.assertEqual(skipped, ["torch"])
        self.assertTrue(has_rem)
        for rel in ("extra/base.txt", "extra/video.txt", "extra/spaced.txt", "extra/tabbed.txt"):
            expected = str((repo / rel).resolve(strict=False))
            self.assertIn(expected, filtered, f"Expected rewritten path for {rel} in:\n{filtered}")

        # Even if ONLY -r=foo.txt remains after skipping torch, has_remaining must be True
        only_inc, skipped2, has_rem2 = runner.filter_requirements_text("torch==2.5.1\n-r=sub.txt\n", skip_torch=True, repo_dir=repo)
        self.assertEqual(skipped2, ["torch"])
        self.assertTrue(has_rem2)
        self.assertIn(str((repo / "sub.txt").resolve(strict=False)), only_inc)

    def test_5_git_clone_rejects_option_injection_and_windows_terminate_uses_taskkill(self) -> None:
        with self.assertRaises(runner.RuntimeSecurityError):
            runner.execute_runtime_install(self.tmp_path, repo_url="--upload-pack=evil")
        with self.assertRaises(runner.RuntimeSecurityError):
            runner.start_runtime_install(self.tmp_path, accept_license=True, repo_url="-oEvil=1")

        fake_proc = mock.Mock()
        fake_proc.pid = 42424
        fake_proc.poll.return_value = None
        fake_proc.wait.return_value = 0
        calls: list[list[str]] = []

        def fake_run(cmd, **_kw):
            calls.append(list(cmd))
            return mock.Mock(returncode=0)

        with (
            mock.patch.object(runner.os, "name", "nt"),
            mock.patch.object(runner.subprocess, "run", side_effect=fake_run),
        ):
            runner._terminate_group(fake_proc)

        self.assertIn(["taskkill", "/F", "/T", "/PID", "42424"], calls)


if __name__ == "__main__":
    unittest.main()
