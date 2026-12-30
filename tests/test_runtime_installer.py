"""Comprehensive offline tests for Rocko LoRA Studio v0.2.0 1-click ostris/ai-toolkit installer."""
from __future__ import annotations

from contextlib import closing
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import main  # noqa: E402
import runner  # noqa: E402
import store  # noqa: E402


class TestRuntimeInstaller(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        (self.tmp_path / "data").mkdir(parents=True, exist_ok=True)
        self.ctx = {
            "app_id": "rocko-lora-studio",
            "db_path": str(self.tmp_path / "data" / "app.sqlite3"),
            "read_only": False,
            "job_id": "j-inst",
            "gpu_lease_id": "lease-1",
            "gpu_device": "cuda:0",
            "report_progress": lambda *a: None,
        }

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _create_ready_plan(self) -> str:
        ds_dir = self.tmp_path / "data" / "datasets" / "portraits"
        ds_dir.mkdir(parents=True, exist_ok=True)
        (ds_dir / "01.png").write_bytes(b"PNG")
        ds = main.invoke(
            "dataset_save",
            {
                "name": "Portraits",
                "trigger_word": "nprt",
                "folder": "portraits",
                "items": [{"filename": "01.png", "caption": "nprt studio portrait"}],
            },
            self.ctx,
        )
        self.assertTrue(ds["ok"])
        plan = main.invoke(
            "plan_save",
            {
                "name": "FLUX.2 Pilot",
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
        self.assertTrue(plan["ok"])
        return plan["plan_id"]

    def _make_mock_runners(
        self,
        *,
        cuda_torch: bool = True,
        fail_phase: str | None = None,
        commit_sha: str = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678",
    ):
        recorded: dict = {"run_cmds": [], "capture_cmds": [], "envs": [], "filtered_reqs": ""}

        def run_cmd(cmd: list[str], cwd: Path, env: dict[str, str], timeout_s: float) -> tuple[int, list[str]]:
            recorded["run_cmds"].append(list(cmd))
            recorded["envs"].append(dict(env))
            # 1. git clone
            if len(cmd) >= 2 and Path(cmd[0]).name.lower().startswith("git") and cmd[1] == "clone":
                if fail_phase == "clone":
                    return 128, ["fatal: simulated network error"]
                target = Path(cmd[-1])
                (target / "toolkit").mkdir(parents=True, exist_ok=True)
                (target / "toolkit" / "__init__.py").write_text("__version__ = '0.1'\n", encoding="utf-8")
                (target / "run.py").write_text("print('ok')\n", encoding="utf-8")
                (target / "requirements.txt").write_text(
                    "torch==2.5.1\ntorchvision>=0.20.0\ntorchaudio\ndiffusers==0.31.0\nsafetensors>=0.4.0\n",
                    encoding="utf-8",
                )
                return 0, ["Cloning into ai-toolkit... done."]
            # 2. venv creation
            if len(cmd) >= 3 and cmd[1] == "-m" and cmd[2] == "venv":
                if fail_phase == "venv":
                    return 1, ["venv creation failed"]
                venv_dir = Path(cmd[-1])
                py_path = venv_dir / runner._venv_python_rel()
                py_path.parent.mkdir(parents=True, exist_ok=True)
                py_path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
                return 0, ["Created virtual environment."]
            # 3. pip install
            if len(cmd) >= 4 and cmd[1] == "-m" and cmd[2] == "pip" and cmd[3] == "install":
                if fail_phase == "pip":
                    return 1, ["ERROR: Could not find a version"]
                req_idx = cmd.index("-r") + 1
                recorded["filtered_reqs"] = Path(cmd[req_idx]).read_text(encoding="utf-8")
                return 0, ["Successfully installed diffusers safetensors"]
            return 0, ["ok"]

        def capture_cmd(cmd: list[str], cwd: Path, env: dict[str, str], timeout_s: float) -> tuple[int, str, str]:
            recorded["capture_cmds"].append(list(cmd))
            if "rev-parse" in cmd:
                return 0, commit_sha + "\n", ""
            if len(cmd) >= 4 and cmd[1] == "-m" and cmd[2] == "pip" and cmd[3] == "--version":
                return 0, "pip 25.0 from venv\n", ""
            if len(cmd) >= 3 and cmd[1] == "-c" and "torch" in cmd[2]:
                if cuda_torch:
                    return 0, json.dumps({"importable": True, "version": "2.6.0+cu124", "cuda_available": True, "cuda_version": "12.4"}) + "\n", ""
                return 0, json.dumps({"importable": False, "cuda_available": False, "cuda_version": ""}) + "\n", ""
            if len(cmd) >= 3 and cmd[1] == "-c" and "import toolkit" in cmd[2]:
                if fail_phase == "verify":
                    return 1, "", "ModuleNotFoundError: No module named 'toolkit'"
                return 0, "TOOLKIT_OK /fake/toolkit/__init__.py\n", ""
            return 0, "", ""

        return run_cmd, capture_cmd, recorded

    def test_license_gate_rejects_false_and_missing(self) -> None:
        for payload in ({}, {"accept_license": False}):
            res = main.invoke("runtime_install", payload, self.ctx)
            self.assertFalse(res["ok"])
            err = res["error"]
            self.assertEqual(err["code"], "license_required")
            self.assertEqual(err["repository"], "https://github.com/ostris/ai-toolkit")
            self.assertEqual(err["license"], "MIT")
            self.assertIn("MIT", err["notice"])
            self.assertIn("https://github.com/ostris/ai-toolkit", err["notice"])
        self.assertFalse((self.tmp_path / "data" / "runtime" / "ai-toolkit").exists())

    def test_c_drive_and_traversal_paths_rejected(self) -> None:
        for bad_path in (
            "/mnt/c/Users/test/data/app.sqlite3",
            "/mnt/c",
            "C:\\AgentRocko\\data\\app.sqlite3",
            "c:/temp/data/app.sqlite3",
            str(self.tmp_path / ".." / "escape" / "data" / "app.sqlite3"),
        ):
            bad_ctx = {**self.ctx, "db_path": bad_path}
            for tool, args in (
                ("runtime_install", {"accept_license": True}),
                ("runtime_install_status", {}),
                ("runtime_remove", {}),
                ("runtime_status", {}),
            ):
                res = main.invoke(tool, args, bad_ctx)
                self.assertFalse(res["ok"], f"Expected rejection for {tool} with {bad_path}")
                self.assertEqual(res["error"]["code"], "runtime.unsafe_path")

        # Also reject C: and '..' in dataset folder/filenames and plan base_model
        bad_ds = main.invoke(
            "dataset_save",
            {"name": "Bad", "trigger_word": "x", "folder": "../outside", "items": []},
            self.ctx,
        )
        self.assertFalse(bad_ds["ok"])
        self.assertEqual(bad_ds["error"]["code"], "runtime.unsafe_path")

        bad_ds_c = main.invoke(
            "dataset_save",
            {"name": "BadC", "trigger_word": "x", "folder": "C:\\datasets\\bad", "items": []},
            self.ctx,
        )
        self.assertFalse(bad_ds_c["ok"])
        self.assertEqual(bad_ds_c["error"]["code"], "runtime.unsafe_path")

        good_ds = main.invoke(
            "dataset_save",
            {"name": "Good", "trigger_word": "x", "folder": "ok", "items": [{"filename": "a.png", "caption": "x"}]},
            self.ctx,
        )
        self.assertTrue(good_ds["ok"])
        bad_plan = main.invoke(
            "plan_save",
            {
                "name": "BadModel",
                "dataset_id": good_ds["dataset_id"],
                "arch": "flux2",
                "base_model": "/mnt/c/models/flux2",
                "rank": 16,
                "steps": 100,
                "learning_rate": 0.0001,
                "resolution": 512,
            },
            self.ctx,
        )
        self.assertFalse(bad_plan["ok"])
        self.assertEqual(bad_plan["error"]["code"], "runtime.unsafe_path")

    def test_symlinks_rejected_for_runtime_paths(self) -> None:
        outside = self.tmp_path / "outside_dir"
        outside.mkdir()
        rt_link = self.tmp_path / "data" / "runtime"
        try:
            os.symlink(outside, rt_link)
        except OSError as exc:
            if getattr(exc, "winerror", None) == 1314:
                self.skipTest("symlinks unavailable on Windows without developer mode")
            raise
        for tool, args in (
            ("runtime_install_status", {}),
            ("runtime_install", {"accept_license": True}),
            ("runtime_remove", {}),
            ("runtime_status", {}),
        ):
            res = main.invoke(tool, args, self.ctx)
            self.assertFalse(res["ok"])
            self.assertEqual(res["error"]["code"], "runtime.unsafe_path")

    def test_filter_requirements_skips_torch_family_when_requested(self) -> None:
        req = "\n".join(
            [
                "# core",
                "--extra-index-url https://download.pytorch.org/whl/cu124",
                "torch==2.5.1",
                "torchvision>=0.20.0",
                "torchaudio",
                "diffusers==0.31.0",
                "accelerate>=1.0",
            ]
        )
        filtered, skipped, has_rem = runner.filter_requirements_text(req, skip_torch=True)
        self.assertEqual(skipped, ["torch", "torchvision", "torchaudio"])
        self.assertTrue(has_rem)
        self.assertIn("diffusers==0.31.0", filtered)
        self.assertIn("accelerate>=1.0", filtered)
        self.assertNotIn("\ntorch==2.5.1", filtered)

        unfiltered, skipped2, has_rem2 = runner.filter_requirements_text(req, skip_torch=False)
        self.assertEqual(skipped2, [])
        self.assertTrue(has_rem2)
        self.assertIn("torch==2.5.1", unfiltered)

    def test_execute_install_with_cuda_torch_reuse_makes_runtime_and_preflight_ready(self) -> None:
        plan_id = self._create_ready_plan()
        pre_before = main.invoke("preflight", {"plan_id": plan_id}, self.ctx)
        self.assertTrue(pre_before["ok"])
        self.assertFalse(pre_before["ready"])

        run_cmd, capture_cmd, recorded = self._make_mock_runners(cuda_torch=True)
        status = runner.execute_runtime_install(
            self.tmp_path,
            reuse_system_torch=True,
            run_cmd=run_cmd,
            capture_cmd=capture_cmd,
        )
        self.assertEqual(status["state"], "ready")
        self.assertEqual(status["phase"], "complete")
        self.assertEqual(status["progress_pct"], 100)
        self.assertEqual(status["installed_path"], "data/runtime/ai-toolkit")
        self.assertEqual(len(status["installed_commit"]), 40)

        # Verify git clone --depth 1 into staged data/runtime/.staging_<id>/ai-toolkit and swapped into place
        clone_cmd = recorded["run_cmds"][0]
        self.assertIn("--depth", clone_cmd)
        self.assertIn("1", clone_cmd)
        self.assertIn("--", clone_cmd)
        self.assertIn(runner.AI_TOOLKIT_REPO_URL, clone_cmd)
        clone_target = Path(clone_cmd[-1])
        self.assertEqual(clone_target.name, "ai-toolkit")
        self.assertTrue(clone_target.parent.name.startswith(".staging_"))
        self.assertEqual(clone_target.parent.parent, (self.tmp_path / "data" / "runtime").resolve())
        self.assertTrue((self.tmp_path / "data" / "runtime" / "ai-toolkit" / "run.py").is_file())

        # Verify venv created with --system-site-packages
        venv_cmd = recorded["run_cmds"][1]
        self.assertIn("--system-site-packages", venv_cmd)

        # Verify pip install --no-cache-dir skipped torch/torchvision/torchaudio and kept PIP_CACHE_DIR & TMPDIR in data/runtime/.tmp
        pip_cmd = recorded["run_cmds"][2]
        self.assertIn("--no-cache-dir", pip_cmd)
        self.assertNotIn("\ntorch==2.5.1", recorded["filtered_reqs"])
        self.assertIn("diffusers==0.31.0", recorded["filtered_reqs"])
        pip_env = recorded["envs"][2]
        tmp_root = str((self.tmp_path / "data" / "runtime" / ".tmp").resolve())
        self.assertTrue(pip_env["PIP_CACHE_DIR"].startswith(tmp_root))
        self.assertTrue(pip_env["TMPDIR"].startswith(tmp_root))

        # Verify atomic receipt install.json
        receipt = json.loads((self.tmp_path / "data" / "runtime" / "install.json").read_text(encoding="utf-8"))
        self.assertEqual(receipt["license"], "MIT")
        self.assertTrue(receipt["reused_cuda_torch"])
        self.assertEqual(receipt["skipped_packages"], ["torch", "torchvision", "torchaudio"])

        # Verify runtime_status, runtime_install_status, and preflight immediately report ready=True
        rt = main.invoke("runtime_status", {}, self.ctx)
        self.assertTrue(rt["ok"])
        self.assertTrue(rt["ready"])
        self.assertEqual(rt["missing"], [])
        self.assertEqual(rt["install_status"]["state"], "ready")

        ist = main.invoke("runtime_install_status", {}, self.ctx)
        self.assertTrue(ist["ok"])
        self.assertEqual(ist["state"], "ready")
        self.assertTrue(len(ist["log_tail"]) > 0)

        pre_after = main.invoke("preflight", {"plan_id": plan_id}, self.ctx)
        self.assertTrue(pre_after["ok"])
        self.assertTrue(pre_after["ready"])
        self.assertEqual(pre_after["install_status"]["state"], "ready")

    def test_execute_install_without_torch_reuse_keeps_torch_and_no_system_site_packages(self) -> None:
        run_cmd, capture_cmd, recorded = self._make_mock_runners(cuda_torch=True)
        status = runner.execute_runtime_install(
            self.tmp_path,
            reuse_system_torch=False,
            run_cmd=run_cmd,
            capture_cmd=capture_cmd,
        )
        self.assertEqual(status["state"], "ready")
        venv_cmd = recorded["run_cmds"][1]
        self.assertNotIn("--system-site-packages", venv_cmd)
        self.assertIn("torch==2.5.1", recorded["filtered_reqs"])
        receipt = json.loads((self.tmp_path / "data" / "runtime" / "install.json").read_text(encoding="utf-8"))
        self.assertFalse(receipt["reuse_system_torch"])
        self.assertFalse(receipt["reused_cuda_torch"])
        self.assertEqual(receipt["skipped_packages"], [])

    def test_execute_install_failure_sets_failed_state_and_blocks_ready(self) -> None:
        run_cmd, capture_cmd, _ = self._make_mock_runners(fail_phase="verify")
        with self.assertRaises(RuntimeError):
            runner.execute_runtime_install(
                self.tmp_path,
                reuse_system_torch=True,
                run_cmd=run_cmd,
                capture_cmd=capture_cmd,
            )
        # Even though run.py and venv python were created before verify failed, status MUST be failed and ready=False.
        ist = main.invoke("runtime_install_status", {}, self.ctx)
        self.assertTrue(ist["ok"])
        self.assertEqual(ist["state"], "failed")
        self.assertEqual(ist["phase"], "verifying")
        self.assertIn("toolkit", ist["error_message"])
        self.assertFalse((self.tmp_path / "data" / "runtime" / "install.json").exists())

        rt = main.invoke("runtime_status", {}, self.ctx)
        self.assertTrue(rt["ok"])
        self.assertFalse(rt["ready"])
        self.assertEqual(rt["install_status"]["state"], "failed")

    def test_install_status_detects_dead_pid_and_reports_failed(self) -> None:
        rt = self.tmp_path / "data" / "runtime"
        rt.mkdir(parents=True, exist_ok=True)
        (rt / runner.INSTALL_STATE_FILE).write_text(
            json.dumps(
                {
                    "state": "installing",
                    "phase": "installing_dependencies",
                    "progress_pct": 55,
                    "pid": 99999999,
                    "started_at": int(time.time()) - 30,
                    "updated_at": int(time.time()) - 30,
                }
            ),
            encoding="utf-8",
        )
        ist = main.invoke("runtime_install_status", {}, self.ctx)
        self.assertTrue(ist["ok"])
        self.assertEqual(ist["state"], "failed")
        self.assertFalse(ist["pid_alive"])
        self.assertIn("exited unexpectedly", ist["error_message"])

    def test_background_runtime_install_live_status_and_completion(self) -> None:
        """Spawn the REAL detached --install-worker against a local git repo (100% offline)."""
        plan_id = self._create_ready_plan()

        # Build a local upstream git repo mimicking ostris/ai-toolkit with zero PyPI requirements
        upstream = self.tmp_path / "local_upstream_repo"
        (upstream / "toolkit").mkdir(parents=True)
        (upstream / "toolkit" / "__init__.py").write_text("TOOLKIT_VERSION = 'offline-test'\n", encoding="utf-8")
        (upstream / "run.py").write_text("print('run')\n", encoding="utf-8")
        (upstream / "requirements.txt").write_text("# offline test: zero external wheels\n", encoding="utf-8")
        git_env = {
            **os.environ,
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "test@example.com",
        }
        subprocess.run(["git", "init"], cwd=str(upstream), env=git_env, check=True, capture_output=True)
        subprocess.run(["git", "add", "."], cwd=str(upstream), env=git_env, check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=str(upstream), env=git_env, check=True, capture_output=True)
        expected_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(upstream), env=git_env, check=True, capture_output=True, text=True
        ).stdout.strip()

        orig_url = runner.AI_TOOLKIT_REPO_URL
        try:
            runner.AI_TOOLKIT_REPO_URL = str(upstream)
            # Launch via start_runtime_install with local upstream repo
            started = runner.start_runtime_install(
                self.tmp_path,
                accept_license=True,
                reuse_system_torch=True,
                timeout_seconds=120.0,
                repo_url=str(upstream),
            )
            self.assertEqual(started["state"], "installing")
            self.assertGreater(started["pid"], 0)
            self.assertEqual(started["log_path"], "data/runtime/install.log")

            # Poll runtime_install_status until terminal state
            deadline = time.monotonic() + 60.0
            final_status = None
            while time.monotonic() < deadline:
                st = main.invoke("runtime_install_status", {}, self.ctx)
                self.assertTrue(st["ok"])
                if st["state"] in ("ready", "failed"):
                    final_status = st
                    break
                time.sleep(0.15)
            self.assertIsNotNone(final_status, "Background installer did not complete in time")
            assert final_status is not None
            self.assertEqual(final_status["state"], "ready", f"Failed: {final_status}")
            self.assertEqual(final_status["installed_commit"], expected_commit)
            self.assertEqual(final_status["installed_path"], "data/runtime/ai-toolkit")
            self.assertTrue(len(final_status["log_tail"]) > 0)

            rt = main.invoke("runtime_status", {}, self.ctx)
            self.assertTrue(rt["ok"])
            self.assertTrue(rt["ready"])
            pre = main.invoke("preflight", {"plan_id": plan_id}, self.ctx)
            self.assertTrue(pre["ok"])
            self.assertTrue(pre["ready"])
        finally:
            runner.AI_TOOLKIT_REPO_URL = orig_url

    def test_runtime_install_subprocess_does_not_hold_parent_pipes_open(self) -> None:
        """Verify runtime_install detaches cleanly so host.invoke communicate() returns immediately."""
        upstream = self.tmp_path / "local_upstream_pipe"
        (upstream / "toolkit").mkdir(parents=True)
        (upstream / "toolkit" / "__init__.py").write_text("OK = True\n", encoding="utf-8")
        (upstream / "run.py").write_text("print('ok')\n", encoding="utf-8")
        (upstream / "requirements.txt").write_text("# empty\n", encoding="utf-8")
        git_env = {
            **os.environ,
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "test@example.com",
        }
        subprocess.run(["git", "init"], cwd=str(upstream), env=git_env, check=True, capture_output=True)
        subprocess.run(["git", "add", "."], cwd=str(upstream), env=git_env, check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=str(upstream), env=git_env, check=True, capture_output=True)

        snippet = (
            "import json, sys\n"
            f"sys.path.insert(0, {str(ROOT / 'src')!r})\n"
            "import main, runner\n"
            f"runner.AI_TOOLKIT_REPO_URL = {str(upstream)!r}\n"
            f"ctx = {{'app_id': 'rocko-lora-studio', 'db_path': {self.ctx['db_path']!r}, 'read_only': False}}\n"
            "res = main.invoke('runtime_install', {'accept_license': True, 'reuse_system_torch': True}, ctx)\n"
            "print(json.dumps(res))\n"
        )
        t0 = time.monotonic()
        proc = subprocess.run(
            [sys.executable, "-B", "-c", snippet],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=15.0,
            check=True,
        )
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 10.0, f"Parent invoke waited too long ({elapsed:.2f}s)")
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["state"], "installing")

        # Wait for the detached background worker to finish so tempdir cleanup is clean.
        deadline = time.monotonic() + 60.0
        final = None
        while time.monotonic() < deadline:
            st = main.invoke("runtime_install_status", {}, self.ctx)
            if st["state"] in ("ready", "failed"):
                final = st
                break
            time.sleep(0.15)
        self.assertIsNotNone(final)
        assert final is not None
        self.assertEqual(final["state"], "ready", f"Worker failed: {final}")

    def test_runtime_remove_refuses_with_409_when_install_active(self) -> None:
        rt = self.tmp_path / "data" / "runtime"
        rt.mkdir(parents=True, exist_ok=True)
        (rt / runner.INSTALL_STATE_FILE).write_text(
            json.dumps(
                {
                    "state": "installing",
                    "phase": "cloning",
                    "progress_pct": 15,
                    "pid": os.getpid(),  # guaranteed alive
                    "started_at": int(time.time()),
                }
            ),
            encoding="utf-8",
        )
        res = main.invoke("runtime_remove", {}, self.ctx)
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"]["code"], "runtime.busy")
        self.assertEqual(res["error"]["status"], 409)
        self.assertTrue(rt.is_dir())

        # Also ensure concurrent runtime_install refuses with 409
        res2 = main.invoke("runtime_install", {"accept_license": True}, self.ctx)
        self.assertFalse(res2["ok"])
        self.assertEqual(res2["error"]["code"], "runtime.busy")
        self.assertEqual(res2["error"]["status"], 409)

    def test_runtime_remove_refuses_with_409_when_training_run_active_in_db(self) -> None:
        plan_id = self._create_ready_plan()
        rt = self.tmp_path / "data" / "runtime"
        rt.mkdir(parents=True, exist_ok=True)
        with closing(store.connect(self.ctx["db_path"], False)) as c:
            rid = store.new_run(c, plan_id)
        res = main.invoke("runtime_remove", {}, self.ctx)
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"]["code"], "runtime.busy")
        self.assertEqual(res["error"]["status"], 409)
        self.assertTrue(rt.is_dir())

        # Finish the run, then removal must succeed
        with closing(store.connect(self.ctx["db_path"], False)) as c:
            store.finish_run(c, rid, True, "data/outputs/x.safetensors", "0" * 64)
        res_ok = main.invoke("runtime_remove", {}, self.ctx)
        self.assertTrue(res_ok["ok"])
        self.assertTrue(res_ok["removed"])
        self.assertFalse(rt.exists())

    def test_runtime_remove_refuses_with_409_when_training_marker_alive(self) -> None:
        rt = self.tmp_path / "data" / "runtime"
        rt.mkdir(parents=True, exist_ok=True)
        (rt / runner.TRAIN_ACTIVE_FILE).write_text(
            json.dumps({"run_id": "run-live", "pid": os.getpid(), "started_at": int(time.time())}),
            encoding="utf-8",
        )
        res = main.invoke("runtime_remove", {}, self.ctx)
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"]["code"], "runtime.busy")
        self.assertEqual(res["error"]["status"], 409)

    def test_runtime_remove_cleans_up_readonly_git_objects_and_is_idempotent(self) -> None:
        run_cmd, capture_cmd, _ = self._make_mock_runners(cuda_torch=True)
        runner.execute_runtime_install(self.tmp_path, reuse_system_torch=True, run_cmd=run_cmd, capture_cmd=capture_cmd)
        # Simulate read-only .git pack object
        ro_file = self.tmp_path / "data" / "runtime" / "ai-toolkit" / ".git" / "objects" / "pack.idx"
        ro_file.parent.mkdir(parents=True, exist_ok=True)
        ro_file.write_bytes(b"pack")
        os.chmod(ro_file, stat.S_IREAD)

        res1 = main.invoke("runtime_remove", {}, self.ctx)
        self.assertTrue(res1["ok"])
        self.assertTrue(res1["removed"])
        self.assertEqual(res1["state"], "not_installed")
        self.assertFalse((self.tmp_path / "data" / "runtime").exists())

        # Second remove is a clean no-op
        res2 = main.invoke("runtime_remove", {}, self.ctx)
        self.assertTrue(res2["ok"])
        self.assertFalse(res2["removed"])
        self.assertEqual(res2["state"], "not_installed")

        rt = main.invoke("runtime_status", {}, self.ctx)
        self.assertTrue(rt["ok"])
        self.assertFalse(rt["ready"])
        self.assertEqual(rt["install_status"]["state"], "not_installed")

    def test_read_only_mode_blocks_install_and_remove(self) -> None:
        ro_ctx = {**self.ctx, "read_only": True}
        r1 = main.invoke("runtime_install", {"accept_license": True}, ro_ctx)
        self.assertFalse(r1["ok"])
        self.assertEqual(r1["error"]["code"], "lora.read_only")
        r2 = main.invoke("runtime_remove", {}, ro_ctx)
        self.assertFalse(r2["ok"])
        self.assertEqual(r2["error"]["code"], "lora.read_only")

    def test_manifest_v020_schema_and_ui_installer_parity(self) -> None:
        manifest = json.loads((ROOT / "rocko-app.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["version"], "0.2.3")
        self.assertTrue(manifest["resources"]["gpu"])
        tool_names = {t["name"] for t in manifest["tools"]}
        self.assertTrue({"runtime_install", "runtime_install_status", "runtime_remove"}.issubset(tool_names))
        self.assertEqual(tool_names, set(main.TOOLS.keys()))

        def _check_schema(schema: dict, path: str) -> None:
            if schema.get("type") == "object":
                self.assertIs(schema.get("additionalProperties"), False, f"{path} must set additionalProperties: false")
                props = schema.get("properties", {})
                self.assertLessEqual(len(props), 32, f"{path} exceeds 32 properties")
                for k, v in props.items():
                    _check_schema(v, f"{path}.{k}")
            elif schema.get("type") == "array" and "items" in schema:
                _check_schema(schema["items"], f"{path}[]")

        for tool in manifest["tools"]:
            _check_schema(tool["input_schema"], f"{tool['name']}.input")
            _check_schema(tool["output_schema"], f"{tool['name']}.output")

        html = (ROOT / "ui" / "index.html").read_text(encoding="utf-8")
        js = (ROOT / "ui" / "app.js").read_text(encoding="utf-8")
        self.assertIn("ai-toolkit Runtime (1-Click Install)", html)
        self.assertIn("rt-accept-license", html)
        self.assertIn("btn-install-rt", html)
        self.assertIn("btn-remove-rt", html)
        self.assertIn("rt-log", html)
        self.assertIn("runtime_install", js)
        self.assertIn("runtime_install_status", js)
        self.assertIn("runtime_remove", js)
        self.assertIn("btn-train-plan", html)
        self.assertIn("train_lora", js)

    def test_dead_pid_run_reconciles_and_unblocks_runtime_remove(self) -> None:
        plan_id = self._create_ready_plan()
        rt = self.tmp_path / "data" / "runtime"
        rt.mkdir(parents=True, exist_ok=True)
        with closing(store.connect(self.ctx["db_path"], False)) as c:
            rid = store.new_run(c, plan_id, pid=99999999)
        res = main.invoke("runtime_remove", {}, self.ctx)
        self.assertTrue(res["ok"], f"Dead PID run should reconcile cleanly: {res}")
        self.assertTrue(res["removed"])
        runs = main.invoke("run_list", {}, self.ctx)["runs"]
        self.assertEqual(next(r["status"] for r in runs if r["id"] == rid), "failed")


if __name__ == "__main__":
    unittest.main()
