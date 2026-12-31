"""Isolated subprocess runner and 1-click runtime installer for ostris/ai-toolkit."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
import json
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
import uuid

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]
try:
    import msvcrt
except ImportError:
    msvcrt = None  # type: ignore[assignment]

AI_TOOLKIT_REPO_URL = "https://github.com/ostris/ai-toolkit.git"
AI_TOOLKIT_HOMEPAGE = "https://github.com/ostris/ai-toolkit"
AI_TOOLKIT_LICENSE = "MIT"
AI_TOOLKIT_LICENSE_NOTICE = (
    "ostris/ai-toolkit is licensed under the MIT License "
    "(https://github.com/ostris/ai-toolkit). By installing, you acknowledge "
    "cloning and running third-party MIT-licensed code inside data/runtime/."
)

STEPS = [
    "Click 'Install ai-toolkit' (or invoke runtime_install with accept_license=true) to install ostris/ai-toolkit into data/runtime/.",
    "Stage local base model weights under data/models/ (never auto-downloaded during training).",
    "Run preflight on your plan, then launch train_lora as a GPU job.",
]

INSTALL_STATE_FILE = "install_state.json"
INSTALL_RECEIPT_FILE = "install.json"
INSTALL_LOG_FILE = "install.log"
INSTALL_LOCK_FILE = ".install.lock"
RUNTIME_LOCK_FILE = ".runtime.lock"
TRAIN_ACTIVE_FILE = "train_active.json"
INSTALL_TMP_DIR = ".tmp"
DEFAULT_INSTALL_TIMEOUT_S = 3600.0
MAX_LOG_TAIL_LINES = 40
MAX_LOG_LINE_CHARS = 240

STEP_RE = re.compile(r"(\d+)\s*/\s*(\d+)")
CHECKPOINT_STEP_RE = re.compile(r"(\d+)(?=\.safetensors$)")
_C_DRIVE_RE = re.compile(r"^(?:(?://[?.]/)?c:(?:/|$)|/mnt/c(?:/|$)|/cygdrive/c(?:/|$))", re.IGNORECASE)
_REQ_NAME_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)")
_REQ_INCLUDE_RE = re.compile(r"^(-r|--requirement)(?:\s+|=)(.+)$")
_SKIP_TORCH_DISTS = frozenset({"torch", "torchvision", "torchaudio"})
_LOCK_THREADS: dict[str, threading.Lock] = {}
_LOCK_THREADS_GUARD = threading.Lock()

SUPPORTED_ARCHS = (
    "flux2",
    "flux",
    "wan22",
    "wan21",
    "qwen_image",
    "ltx_video",
    "hunyuan_video",
    "z_image",
    "sdxl",
)

_QUANTIZE_TE_ARCHS = frozenset({"flux2", "qwen_image"})
_LOW_VRAM_ARCHS = frozenset({"flux2", "wan22", "qwen_image", "ltx_video", "hunyuan_video", "z_image"})
_DETACHED_PROCS: list[subprocess.Popen] = []


def _reap_detached_procs() -> None:
    """Reap any detached installer child processes spawned in this process that have exited."""
    alive: list[subprocess.Popen] = []
    for proc in _DETACHED_PROCS:
        try:
            if proc.poll() is None:
                alive.append(proc)
        except Exception:
            pass
    _DETACHED_PROCS[:] = alive

_TORCH_PROBE_CODE = (
    "import json\n"
    "try:\n"
    "    import torch\n"
    "    cuda_avail = bool(getattr(torch, 'cuda', None) and torch.cuda.is_available())\n"
    "    cuda_ver = getattr(getattr(torch, 'version', None), 'cuda', None)\n"
    "    print(json.dumps({'importable': True, 'version': str(getattr(torch, '__version__', '')), "
    "'cuda_available': cuda_avail, 'cuda_version': str(cuda_ver or '')}))\n"
    "except Exception as exc:\n"
    "    print(json.dumps({'importable': False, 'error': str(exc)[:160], 'cuda_available': False, 'cuda_version': ''}))\n"
)

_TOOLKIT_VERIFY_CODE = (
    "import sys\n"
    "sys.path.insert(0, '.')\n"
    "import toolkit\n"
    "print('TOOLKIT_OK', getattr(toolkit, '__file__', 'namespace'))\n"
)


class RuntimeSecurityError(ValueError):
    """Raised when a path violates C: drive, symlink, or traversal restrictions."""


class RuntimeBusyError(RuntimeError):
    """Raised when a mutating runtime action conflicts with an active install or training run."""

    status = 409


def is_c_drive_path(path_or_str: str | Path) -> bool:
    """Return True if path targets Windows C: drive or WSL /mnt/c."""
    raw = str(path_or_str or "").strip()
    if not raw:
        return False
    norm = raw.replace("\\", "/")
    if _C_DRIVE_RE.match(norm):
        return True
    try:
        if Path(raw).drive.lower() == "c:":
            return True
    except Exception:
        pass
    return False


def has_parent_traversal(path_or_str: str | Path) -> bool:
    """Return True if raw path contains '..' segments or NUL bytes."""
    raw = str(path_or_str or "")
    if "\x00" in raw:
        return True
    norm = raw.replace("\\", "/")
    return any(part == ".." for part in norm.split("/"))


def validate_safe_path(path_or_str: str | Path, *, label: str = "path") -> Path:
    """Reject C: drive paths, NUL bytes, and '..' traversal."""
    raw = str(path_or_str or "").strip()
    if not raw:
        raise RuntimeSecurityError(f"{label} must not be empty")
    if has_parent_traversal(raw):
        raise RuntimeSecurityError(f"{label} must not contain '..' traversal or NUL bytes")
    if is_c_drive_path(raw):
        raise RuntimeSecurityError(f"{label} on C: drive (/mnt/c or C:\\) is prohibited")
    p = Path(raw)
    try:
        resolved = p.resolve(strict=False)
    except OSError as exc:
        raise RuntimeSecurityError(f"{label} could not be resolved: {exc}") from exc
    if is_c_drive_path(resolved):
        raise RuntimeSecurityError(f"{label} resolves to C: drive (/mnt/c or C:\\), which is prohibited")
    return p


def _reject_symlink(path: Path, *, label: str) -> None:
    try:
        if path.is_symlink():
            raise RuntimeSecurityError(f"{label} must not be a symlink: {path}")
    except OSError as exc:
        raise RuntimeSecurityError(f"Unable to inspect {label}: {exc}") from exc


def validate_runtime_dir(app_dir: Path) -> Path:
    """Validate app_dir and data/runtime against C: drive, traversal, and symlinks."""
    raw_app = validate_safe_path(app_dir, label="app_dir")
    _reject_symlink(raw_app, label="app_dir")
    data_dir = raw_app / "data"
    _reject_symlink(data_dir, label="data directory")
    rt = data_dir / "runtime"
    _reject_symlink(rt, label="data/runtime")

    app_resolved = raw_app.resolve(strict=False)
    rt_resolved = rt.resolve(strict=False)
    if is_c_drive_path(app_resolved) or is_c_drive_path(rt_resolved):
        raise RuntimeSecurityError("Runtime path on C: drive (/mnt/c or C:\\) is prohibited")
    expected_rt = app_resolved / "data" / "runtime"
    if rt_resolved != expected_rt:
        raise RuntimeSecurityError("data/runtime escapes app directory")

    _reject_symlink(data_dir / RUNTIME_LOCK_FILE, label=f"data/{RUNTIME_LOCK_FILE}")
    for child_name in (
        "ai-toolkit",
        "venv",
        INSTALL_TMP_DIR,
        INSTALL_STATE_FILE,
        INSTALL_RECEIPT_FILE,
        INSTALL_LOG_FILE,
        INSTALL_LOCK_FILE,
        TRAIN_ACTIVE_FILE,
    ):
        child = rt_resolved / child_name
        _reject_symlink(child, label=f"data/runtime/{child_name}")
    if rt_resolved.is_dir():
        for marker in rt_resolved.glob("train_active.*.json"):
            _reject_symlink(marker, label=f"data/runtime/{marker.name}")
    repo_run = rt_resolved / "ai-toolkit" / "run.py"
    _reject_symlink(repo_run, label="data/runtime/ai-toolkit/run.py")
    return rt_resolved


def _train_active_marker(rt: Path, run_id: str) -> Path:
    safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(run_id or "run")).strip("._")[:80] or "run"
    return rt / f"train_active.{safe_id}.json"


def _venv_python_rel() -> str:
    return "Scripts/python.exe" if os.name == "nt" else "bin/python"


def _venv_python_path(rt: Path) -> Path:
    return rt / "venv" / _venv_python_rel()


def _is_pid_alive(pid: int | None) -> bool:
    """Return True if process with pid is alive and not a zombie."""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        try:
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong()
                if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return False
                return int(exit_code.value) == STILL_ACTIVE
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return False

    proc_stat = Path(f"/proc/{pid}/stat")
    if proc_stat.is_file():
        try:
            text = proc_stat.read_text(encoding="utf-8", errors="replace")
            rparen = text.rfind(")")
            if rparen != -1:
                after = text[rparen + 1 :].strip().split()
                if after and after[0] == "Z":
                    return False
        except OSError:
            pass
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _atomic_write_json(path: Path, payload: dict) -> None:
    _reject_symlink(path, label=path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    with tmp_path.open("w", encoding="utf-8") as fh:
        fh.write(encoded)
        fh.flush()
        try:
            os.fsync(fh.fileno())
        except OSError:
            pass
    # Windows can deny replacement while a status poll has the old file open.
    try:
        for attempt in range(5):
            try:
                os.replace(tmp_path, path)
                return
            except PermissionError as exc:
                if getattr(exc, "winerror", None) not in (5, 32) or attempt == 4:
                    raise
                time.sleep(0.02 * (attempt + 1))
    finally:
        tmp_path.unlink(missing_ok=True)


def _read_json_dict(path: Path) -> dict | None:
    if not path.is_file() or path.is_symlink():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else None
    except Exception:
        return None


def _read_log_tail(log_path: Path, max_lines: int = MAX_LOG_TAIL_LINES, max_bytes: int = 12_288) -> list[str]:
    if not log_path.is_file() or log_path.is_symlink():
        return []
    try:
        size = log_path.stat().st_size
        with log_path.open("rb") as fh:
            if size > max_bytes:
                fh.seek(size - max_bytes)
            chunk = fh.read().decode("utf-8", errors="replace")
        lines = [ln.rstrip()[:MAX_LOG_LINE_CHARS] for ln in chunk.splitlines() if ln.strip()]
        return lines[-max_lines:]
    except OSError:
        return []


def _append_log(log_path: Path, message: str) -> None:
    _reject_symlink(log_path, label=INSTALL_LOG_FILE)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    clean = str(message).replace("\r", " ").strip()
    with log_path.open("a", encoding="utf-8", errors="replace") as fh:
        fh.write(f"[{ts}] {clean}\n")
        fh.flush()


@contextmanager
def _file_lock(lock_path: Path, *, label: str):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    _reject_symlink(lock_path, label=label)
    key = str(lock_path.resolve(strict=False))
    if os.name == "nt":
        key = key.lower()
    with _LOCK_THREADS_GUARD:
        tlock = _LOCK_THREADS.setdefault(key, threading.Lock())
    with tlock:
        if fcntl is not None:
            with lock_path.open("a+", encoding="utf-8") as fh:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            return
        if msvcrt is not None:
            with lock_path.open("a+b") as fh:
                fh.seek(0)
                if fh.tell() == 0:
                    fh.write(b"0")
                    fh.flush()
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
                try:
                    yield
                finally:
                    fh.seek(0)
                    try:
                        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                    except OSError:
                        pass
            return
        yield


@contextmanager
def _runtime_lock(app_dir: Path):
    """External lockfile at data/.runtime.lock (outside data/runtime/) guarding lifecycle operations."""
    rt = validate_runtime_dir(app_dir)
    lock_path = rt.parent / RUNTIME_LOCK_FILE
    with _file_lock(lock_path, label=f"data/{RUNTIME_LOCK_FILE}"):
        yield


@contextmanager
def _state_lock(rt: Path):
    with _file_lock(rt / INSTALL_LOCK_FILE, label=INSTALL_LOCK_FILE):
        yield


def _write_install_state(rt: Path, updates: dict) -> dict:
    log_path = rt / INSTALL_LOG_FILE
    state_path = rt / INSTALL_STATE_FILE
    with _state_lock(rt):
        cur = _read_json_dict(state_path) or {}
        cur.update(updates)
        cur["updated_at"] = int(time.time())
        cur["log_tail"] = _read_log_tail(log_path)
        _atomic_write_json(state_path, cur)
        return cur


def _rmtree_safe(target: Path) -> None:
    """Remove a directory tree, handling read-only git object files safely."""
    _reject_symlink(target, label=str(target))
    if not target.exists():
        return

    def _handle_readonly(func, path, _exc_info):
        try:
            os.chmod(path, stat.S_IWRITE | stat.S_IREAD | stat.S_IEXEC)
        except OSError:
            pass
        func(path)

    if sys.version_info >= (3, 12):
        shutil.rmtree(target, onexc=_handle_readonly)
    else:
        shutil.rmtree(target, onerror=_handle_readonly)


def _terminate_group(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(int(proc.pid))],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )
        except Exception:
            pass
        try:
            proc.wait(timeout=5)
            return
        except Exception:
            pass
        try:
            proc.kill()
            proc.wait(timeout=5)
        except Exception:
            pass
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    try:
        proc.wait(timeout=5)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    try:
        proc.wait(timeout=5)
    except Exception:
        pass


def filter_requirements_text(
    req_text: str, *, skip_torch: bool, repo_dir: Path | None = None
) -> tuple[str, list[str], bool]:
    """Filter requirements.txt lines, optionally skipping torch/torchvision/torchaudio pins.

    Rewrites relative ``-r`` / ``--requirement`` paths against ``repo_dir`` so filtered files
    under ``data/runtime/.tmp/`` resolve nested includes cleanly.
    Returns (filtered_text, skipped_package_names, has_remaining_requirements).
    """
    out_lines: list[str] = []
    skipped: list[str] = []
    has_remaining = False
    for raw_line in req_text.splitlines():
        stripped = raw_line.strip()
        code_part = stripped.split("#", 1)[0].strip()
        if not code_part:
            out_lines.append(raw_line)
            continue
        if code_part.startswith("-"):
            rewritten = raw_line
            inc = _REQ_INCLUDE_RE.match(code_part)
            if inc:
                flag, rel_clean = inc.group(1), inc.group(2).strip()
                if repo_dir is not None and rel_clean and not Path(rel_clean).is_absolute():
                    rewritten = f"{flag} {(repo_dir / rel_clean).resolve(strict=False)}"
                has_remaining = True
            elif code_part.startswith(("-e ", "-e=", "--editable")):
                has_remaining = True
            out_lines.append(rewritten)
            continue
        m = _REQ_NAME_RE.match(code_part)
        if m:
            norm_name = re.sub(r"[-_.]+", "-", m.group(1)).lower()
            if skip_torch and norm_name in _SKIP_TORCH_DISTS:
                skipped.append(norm_name)
                out_lines.append(f"# [rocko-lora-studio] skipped (CUDA torch already in venv): {raw_line}")
                continue
        has_remaining = True
        out_lines.append(raw_line)
    return "\n".join(out_lines) + ("\n" if out_lines else ""), skipped, has_remaining


def _build_installer_env(rt: Path) -> dict[str, str]:
    tmp_root = rt / INSTALL_TMP_DIR
    tmp_sub = tmp_root / "tmp"
    pip_cache = tmp_root / "pip"
    home_sub = tmp_root / "home"
    xdg_cache = tmp_root / "xdg_cache"
    local_app = tmp_root / "localappdata"
    triton_cache = tmp_root / "triton"
    for d in (tmp_root, tmp_sub, pip_cache, home_sub, xdg_cache, local_app, triton_cache):
        d.mkdir(parents=True, exist_ok=True)
    env: dict[str, str] = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": str(home_sub),
        "USERPROFILE": str(home_sub),
        "LOCALAPPDATA": str(local_app),
        "APPDATA": str(local_app),
        "XDG_CACHE_HOME": str(xdg_cache),
        "TRITON_CACHE_DIR": str(triton_cache),
        "HF_HOME": str(xdg_cache / "hf"),
        "TORCH_HOME": str(xdg_cache / "torch"),
        "TMPDIR": str(tmp_sub),
        "TEMP": str(tmp_sub),
        "TMP": str(tmp_sub),
        "PIP_CACHE_DIR": str(pip_cache),
        "PIP_NO_CACHE_DIR": "1",
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "GIT_TERMINAL_PROMPT": "0",
        "LANG": os.environ.get("LANG", "C.UTF-8"),
    }
    for key in ("SYSTEMROOT", "WINDIR", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy"):
        val = os.environ.get(key)
        if val:
            env[key] = val
    return env


def _run_logged_cmd(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    log_path: Path,
    rt: Path,
    timeout_s: float,
) -> tuple[int, list[str]]:
    popen_kwargs: dict = {
        "cwd": str(cwd),
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "text": True,
        "errors": "replace",
        "env": env,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        popen_kwargs["start_new_session"] = True

    proc = subprocess.Popen(cmd, **popen_kwargs)
    assert proc.stdout is not None
    tail: list[str] = []
    timed_out = threading.Event()
    deadline = time.monotonic() + max(1.0, float(timeout_s))

    def _watchdog() -> None:
        while proc.poll() is None:
            if time.monotonic() >= deadline:
                timed_out.set()
                _terminate_group(proc)
                return
            time.sleep(0.25)

    watcher = threading.Thread(target=_watchdog, daemon=True)
    watcher.start()
    last_flush = time.monotonic()
    try:
        for line in proc.stdout:
            s = line.strip()
            if s:
                _append_log(log_path, s)
                tail = (tail + [s[:MAX_LOG_LINE_CHARS]])[-20:]
                now = time.monotonic()
                if now - last_flush >= 1.0:
                    _write_install_state(rt, {})
                    last_flush = now
        rc = proc.wait()
    finally:
        _terminate_group(proc)
        watcher.join(timeout=1.0)

    if timed_out.is_set():
        raise TimeoutError(f"Command timed out after {int(timeout_s)}s: {' '.join(cmd[:4])}")
    return rc, tail


def _default_capture_cmd(cmd: list[str], *, cwd: Path, env: dict[str, str], timeout_s: float) -> tuple[int, str, str]:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=max(5.0, float(timeout_s)),
        check=False,
    )
    return proc.returncode, proc.stdout or "", proc.stderr or ""


def is_install_active(app_dir: Path) -> bool:
    rt = validate_runtime_dir(app_dir)
    state_doc = _read_json_dict(rt / INSTALL_STATE_FILE)
    if not state_doc or state_doc.get("state") != "installing":
        return False
    return _is_pid_alive(state_doc.get("pid"))


def is_training_active(app_dir: Path) -> bool:
    rt = validate_runtime_dir(app_dir)
    if not rt.is_dir():
        return False
    candidates: list[Path] = [rt / TRAIN_ACTIVE_FILE]
    candidates.extend(sorted(rt.glob("train_active.*.json")))
    for marker in candidates:
        active = _read_json_dict(marker)
        if active and _is_pid_alive(active.get("pid")):
            return True
    return False


def get_install_status(app_dir: Path) -> dict:
    """Return live state, phase, PID liveness, log tail, and installed commit/path."""
    _reap_detached_procs()
    rt = validate_runtime_dir(app_dir)
    repo_run = rt / "ai-toolkit" / "run.py"
    venv_py = _venv_python_path(rt)
    files_present = repo_run.is_file() and venv_py.is_file()

    state_doc = _read_json_dict(rt / INSTALL_STATE_FILE) or {}
    receipt = _read_json_dict(rt / INSTALL_RECEIPT_FILE) or {}
    log_tail = _read_log_tail(rt / INSTALL_LOG_FILE)

    raw_state = str(state_doc.get("state") or "")
    phase = str(state_doc.get("phase") or "idle")
    pid = state_doc.get("pid")
    pid_int = int(pid) if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0 else 0
    pid_alive = _is_pid_alive(pid_int) if pid_int else False
    started_at = int(state_doc.get("started_at") or 0)
    updated_at = int(state_doc.get("updated_at") or 0)
    finished_at = int(state_doc.get("finished_at") or receipt.get("installed_at") or 0)
    reuse_system_torch = bool(state_doc.get("reuse_system_torch", receipt.get("reuse_system_torch", True)))
    commit = str(receipt.get("commit") or state_doc.get("installed_commit") or "")
    error_message = str(state_doc.get("error_message") or "")
    progress_pct = int(state_doc.get("progress_pct") or 0)

    if raw_state == "installing":
        if pid_alive:
            state = "installing"
        else:
            # Re-read once in case the worker exited immediately after committing its final state.
            state_doc2 = _read_json_dict(rt / INSTALL_STATE_FILE) or {}
            receipt2 = _read_json_dict(rt / INSTALL_RECEIPT_FILE) or {}
            log_tail = _read_log_tail(rt / INSTALL_LOG_FILE)
            raw_state2 = str(state_doc2.get("state") or "")
            if raw_state2 == "ready" or (receipt2 and files_present):
                state = "ready"
                phase = "complete"
                progress_pct = 100
                commit = str(receipt2.get("commit") or state_doc2.get("installed_commit") or commit)
                finished_at = int(state_doc2.get("finished_at") or receipt2.get("installed_at") or finished_at)
                error_message = ""
            elif raw_state2 == "failed":
                state = "failed"
                phase = str(state_doc2.get("phase") or phase)
                error_message = str(state_doc2.get("error_message") or "Runtime installation failed.")
                finished_at = int(state_doc2.get("finished_at") or finished_at)
            else:
                state = "failed"
                error_message = error_message or "Installer process exited unexpectedly before completing."
    elif raw_state == "failed":
        if receipt and files_present and int(receipt.get("installed_at") or 0) > int(state_doc.get("finished_at") or 0):
            state = "ready"
            phase = "complete"
            progress_pct = 100
            error_message = ""
        else:
            state = "failed"
    elif files_present:
        state = "ready"
        phase = "complete"
        progress_pct = 100
        error_message = ""
    else:
        state = "not_installed"
        phase = "idle"
        progress_pct = 0
        error_message = ""

    installed_path = "data/runtime/ai-toolkit" if state == "ready" else ""
    if not log_tail and isinstance(state_doc.get("log_tail"), list):
        log_tail = [str(x)[:MAX_LOG_LINE_CHARS] for x in state_doc["log_tail"][-MAX_LOG_TAIL_LINES:]]

    return {
        "state": state,
        "phase": phase,
        "progress_pct": max(0, min(100, progress_pct)),
        "pid": pid_int,
        "pid_alive": pid_alive,
        "started_at": started_at,
        "updated_at": updated_at,
        "finished_at": finished_at,
        "installed_commit": commit if state == "ready" else "",
        "installed_path": installed_path,
        "reuse_system_torch": reuse_system_torch,
        "log_tail": log_tail,
        "error_message": error_message,
    }


def check_runtime(app_dir: Path) -> tuple[Path | None, Path | None, list[str]]:
    rt = validate_runtime_dir(app_dir)
    repo = rt / "ai-toolkit" / "run.py"
    py = _venv_python_path(rt)
    missing: list[str] = []
    if not repo.is_file():
        missing.append("data/runtime/ai-toolkit/run.py")
    if not py.is_file():
        missing.append("data/runtime/venv python interpreter")
    elif is_c_drive_path(py.resolve(strict=False)):
        raise RuntimeSecurityError("venv python interpreter resolves to prohibited C: drive path")
    if not missing:
        status = get_install_status(app_dir)
        if status["state"] == "installing":
            missing.append("ai-toolkit runtime installation in progress")
        elif status["state"] == "failed":
            missing.append("ai-toolkit runtime install failed (reinstall required)")
    if missing:
        return None, None, missing
    return py, repo, []


def execute_runtime_install(
    app_dir: Path,
    *,
    reuse_system_torch: bool = True,
    timeout_seconds: float = DEFAULT_INSTALL_TIMEOUT_S,
    repo_url: str | None = None,
    python_executable: str | None = None,
    install_id: str | None = None,
    run_cmd=None,
    capture_cmd=None,
) -> dict:
    """Execute the 4-phase ostris/ai-toolkit install inside a staging dir, atomically swapping only after verify."""
    rt = validate_runtime_dir(app_dir)
    rt.mkdir(parents=True, exist_ok=True)
    log_path = rt / INSTALL_LOG_FILE
    repo_dir = rt / "ai-toolkit"
    venv_dir = rt / "venv"
    venv_py = _venv_python_path(rt)
    receipt_path = rt / INSTALL_RECEIPT_FILE
    env = _build_installer_env(rt)
    effective_repo_url = str(repo_url or AI_TOOLKIT_REPO_URL).strip()
    if not effective_repo_url or effective_repo_url.startswith("-"):
        raise RuntimeSecurityError(f"Unsafe repository URL rejected: {effective_repo_url!r}")
    base_py = str(python_executable or sys.executable)
    deadline = time.monotonic() + max(10.0, float(timeout_seconds))
    started_at = int(time.time())
    eff_install_id = re.sub(r"[^A-Za-z0-9_-]+", "_", str(install_id or uuid.uuid4().hex[:12]))[:32] or uuid.uuid4().hex[:12]
    staging_dir = rt / f".staging_{eff_install_id}"
    staging_repo = staging_dir / "ai-toolkit"
    staging_venv = staging_dir / "venv"
    staging_venv_py = staging_venv / _venv_python_rel()
    backup_dir = rt / f".backup_{eff_install_id}"
    phase = "starting"

    # Snapshot whether a valid working install already exists so transient failures preserve it.
    prev_receipt = _read_json_dict(receipt_path)
    had_working_install = bool(prev_receipt and (repo_dir / "run.py").is_file() and venv_py.is_file())

    def _remaining() -> float:
        rem = deadline - time.monotonic()
        if rem <= 1.0:
            raise TimeoutError(f"Runtime installation exceeded {int(timeout_seconds)}s timeout")
        return rem

    cmd_runner = run_cmd or (
        lambda cmd, cwd, e, t: _run_logged_cmd(cmd, cwd=cwd, env=e, log_path=log_path, rt=rt, timeout_s=t)
    )
    cap_runner = capture_cmd or (
        lambda cmd, cwd, e, t: _default_capture_cmd(cmd, cwd=cwd, env=e, timeout_s=t)
    )

    _write_install_state(
        rt,
        {
            "install_id": eff_install_id,
            "state": "installing",
            "phase": "starting",
            "progress_pct": 5,
            "pid": os.getpid(),
            "started_at": started_at,
            "finished_at": 0,
            "reuse_system_torch": bool(reuse_system_torch),
            "license_accepted": True,
            "repository": AI_TOOLKIT_HOMEPAGE,
            "license": AI_TOOLKIT_LICENSE,
            "installed_commit": "",
            "error_message": "",
        },
    )
    _append_log(
        log_path,
        f"Starting staged ostris/ai-toolkit install (id={eff_install_id}, reuse_system_torch={bool(reuse_system_torch)}, pid={os.getpid()})",
    )

    try:
        if staging_dir.exists() or staging_dir.is_symlink():
            _rmtree_safe(staging_dir)
        staging_dir.mkdir(parents=True, exist_ok=True)

        # Phase 1: Clone ostris/ai-toolkit (depth 1) into data/runtime/.staging_<id>/ai-toolkit/
        phase = "cloning"
        _write_install_state(rt, {"state": "installing", "phase": phase, "progress_pct": 15})
        git_bin = shutil.which("git", path=env.get("PATH"))
        if not git_bin:
            raise RuntimeError("git executable not found on PATH")
        _append_log(log_path, f"Cloning {effective_repo_url} (depth 1) into staging directory...")
        rc, tail = cmd_runner(
            [git_bin, "clone", "--depth", "1", "--single-branch", "--", effective_repo_url, str(staging_repo)],
            staging_dir,
            env,
            _remaining(),
        )
        if rc != 0:
            raise RuntimeError(f"git clone failed (exit {rc}): {' | '.join(tail[-3:])[:240]}")
        _reject_symlink(staging_repo, label="staging ai-toolkit")
        commit = ""
        rc_rev, out_rev, _ = cap_runner([git_bin, "-C", str(staging_repo), "rev-parse", "HEAD"], staging_dir, env, min(30.0, _remaining()))
        if rc_rev == 0:
            commit = out_rev.strip().splitlines()[0].strip() if out_rev.strip() else ""
        _append_log(log_path, f"Clone complete (commit: {commit or 'unknown'}).")

        # Phase 2: Create isolated venv at data/runtime/.staging_<id>/venv/
        phase = "creating_venv"
        _write_install_state(
            rt,
            {"state": "installing", "phase": phase, "progress_pct": 35, "installed_commit": commit},
        )
        venv_cmd = [base_py, "-m", "venv"]
        if reuse_system_torch:
            venv_cmd.append("--system-site-packages")
        venv_cmd.extend(["--without-pip", str(staging_venv)])
        _append_log(log_path, f"Creating staged virtual environment ({'with' if reuse_system_torch else 'without'} --system-site-packages)...")
        rc, tail = cmd_runner(venv_cmd, staging_dir, env, _remaining())
        if rc != 0:
            raise RuntimeError(f"venv creation failed (exit {rc}): {' | '.join(tail[-3:])[:240]}")
        _reject_symlink(staging_venv, label="staging venv")
        if not staging_venv_py.is_file():
            raise RuntimeError(f"venv python not found at {staging_venv_py}")

        # Phase 3: Install requirements.txt with --no-cache-dir (skipping redundant torch pins if CUDA torch is available)
        phase = "installing_dependencies"
        _write_install_state(rt, {"state": "installing", "phase": phase, "progress_pct": 55})
        reused_cuda_torch = False
        skipped_packages: list[str] = []
        if reuse_system_torch:
            rc_probe, out_probe, _ = cap_runner(
                [str(staging_venv_py), "-c", _TORCH_PROBE_CODE],
                staging_repo,
                env,
                min(60.0, _remaining()),
            )
            if rc_probe == 0 and out_probe.strip():
                try:
                    probe_info = json.loads(out_probe.strip().splitlines()[-1])
                except Exception:
                    probe_info = {}
                if probe_info.get("importable") and (
                    probe_info.get("cuda_available") or probe_info.get("cuda_version")
                ):
                    reused_cuda_torch = True
                    _append_log(
                        log_path,
                        f"CUDA PyTorch detected in venv (torch {probe_info.get('version', '?')}, "
                        f"cuda={probe_info.get('cuda_version') or 'available'}); "
                        "skipping redundant torch/torchvision/torchaudio pins.",
                    )
                else:
                    _append_log(log_path, "CUDA PyTorch not detected in system site-packages; installing full requirements.")

        req_path = staging_repo / "requirements.txt"
        _reject_symlink(req_path, label="requirements.txt")
        if not req_path.is_file():
            raise RuntimeError("Cloned ai-toolkit repository is missing requirements.txt")
        raw_reqs = req_path.read_text(encoding="utf-8", errors="replace")
        filtered_reqs, skipped_packages, has_remaining = filter_requirements_text(
            raw_reqs, skip_torch=reused_cuda_torch, repo_dir=staging_repo
        )
        filtered_path = rt / INSTALL_TMP_DIR / f"requirements.{eff_install_id}.filtered.txt"
        filtered_path.write_text(filtered_reqs, encoding="utf-8")
        if has_remaining:
            # Ensure pip is available in the staged venv only when packages need installation.
            rc_pip_chk, _, _ = cap_runner([str(staging_venv_py), "-m", "pip", "--version"], staging_dir, env, min(30.0, _remaining()))
            if rc_pip_chk != 0:
                _append_log(log_path, "Bootstrapping pip via ensurepip...")
                rc_ep, tail_ep = cmd_runner([str(staging_venv_py), "-m", "ensurepip", "--upgrade"], staging_dir, env, min(180.0, _remaining()))
                if rc_ep != 0:
                    raise RuntimeError(f"ensurepip failed (exit {rc_ep}): {' | '.join(tail_ep[-3:])[:240]}")
            _append_log(
                log_path,
                f"Installing ai-toolkit dependencies via pip --no-cache-dir (skipped: {', '.join(skipped_packages) or 'none'})...",
            )
            pip_cmd = [
                str(staging_venv_py),
                "-m",
                "pip",
                "install",
                "--no-cache-dir",
                "--disable-pip-version-check",
                "--no-input",
                "-r",
                str(filtered_path),
            ]
            rc, tail = cmd_runner(pip_cmd, staging_repo, env, _remaining())
            if rc != 0:
                raise RuntimeError(f"pip install failed (exit {rc}): {' | '.join(tail[-3:])[:240]}")
        else:
            _append_log(log_path, "All requirements satisfied by reused CUDA PyTorch; skipping pip install.")

        # Phase 4: Verify staged run.py + toolkit import, then atomically swap staged dirs into place
        phase = "verifying"
        _write_install_state(rt, {"state": "installing", "phase": phase, "progress_pct": 90})
        run_py = staging_repo / "run.py"
        _reject_symlink(run_py, label="staging ai-toolkit/run.py")
        if not run_py.is_file():
            raise RuntimeError("Verification failed: staged ai-toolkit/run.py not found")
        _append_log(log_path, "Verifying staged run.py and importing toolkit inside isolated venv...")
        rc_ver, out_ver, err_ver = cap_runner(
            [str(staging_venv_py), "-c", _TOOLKIT_VERIFY_CODE],
            staging_repo,
            env,
            min(90.0, _remaining()),
        )
        if rc_ver != 0 or "TOOLKIT_OK" not in out_ver:
            detail = (err_ver or out_ver).strip().splitlines()
            snippet = detail[-1][:220] if detail else f"exit {rc_ver}"
            raise RuntimeError(f"Verification failed importing toolkit: {snippet}")

        phase = "swapping"
        _append_log(log_path, "Verification succeeded; atomically swapping staged runtime into place...")
        with _runtime_lock(app_dir):
            if is_training_active(app_dir):
                raise RuntimeBusyError("Cannot swap runtime while a training run is currently active.")
            if backup_dir.exists() or backup_dir.is_symlink():
                _rmtree_safe(backup_dir)
            moved_old_repo = False
            moved_old_venv = False
            moved_new_repo = False
            moved_new_venv = False
            try:
                if repo_dir.exists() or venv_dir.exists():
                    backup_dir.mkdir(parents=True, exist_ok=True)
                if repo_dir.exists():
                    _reject_symlink(repo_dir, label="data/runtime/ai-toolkit")
                    os.replace(repo_dir, backup_dir / "ai-toolkit")
                    moved_old_repo = True
                if venv_dir.exists():
                    _reject_symlink(venv_dir, label="data/runtime/venv")
                    os.replace(venv_dir, backup_dir / "venv")
                    moved_old_venv = True
                os.replace(staging_repo, repo_dir)
                moved_new_repo = True
                os.replace(staging_venv, venv_dir)
                moved_new_venv = True
            except Exception:
                # Roll back any partially swapped directories so an existing working runtime stays intact.
                if moved_new_venv and venv_dir.exists():
                    _rmtree_safe(venv_dir)
                if moved_new_repo and repo_dir.exists():
                    _rmtree_safe(repo_dir)
                if moved_old_repo and (backup_dir / "ai-toolkit").exists() and not repo_dir.exists():
                    try:
                        os.replace(backup_dir / "ai-toolkit", repo_dir)
                    except OSError:
                        pass
                if moved_old_venv and (backup_dir / "venv").exists() and not venv_dir.exists():
                    try:
                        os.replace(backup_dir / "venv", venv_dir)
                    except OSError:
                        pass
                raise

            installed_at = int(time.time())
            receipt = {
                "schema_version": 1,
                "runtime": "ostris/ai-toolkit",
                "repository": AI_TOOLKIT_HOMEPAGE,
                "repo_url": effective_repo_url,
                "license": AI_TOOLKIT_LICENSE,
                "license_accepted": True,
                "commit": commit,
                "repo_path": "data/runtime/ai-toolkit",
                "venv_path": "data/runtime/venv",
                "python_path": f"data/runtime/venv/{_venv_python_rel()}",
                "reuse_system_torch": bool(reuse_system_torch),
                "reused_cuda_torch": reused_cuda_torch,
                "skipped_packages": skipped_packages,
                "installed_at": installed_at,
            }
            _atomic_write_json(receipt_path, receipt)
            _append_log(log_path, f"Swap complete. ostris/ai-toolkit ready (commit {commit or 'unknown'}).")
            _write_install_state(
                rt,
                {
                    "state": "ready",
                    "phase": "complete",
                    "progress_pct": 100,
                    "pid": os.getpid(),
                    "finished_at": installed_at,
                    "installed_commit": commit,
                    "installed_path": "data/runtime/ai-toolkit",
                    "error_message": "",
                },
            )
            if backup_dir.exists():
                _rmtree_safe(backup_dir)
        return get_install_status(app_dir)
    except Exception as exc:
        msg = f"{type(exc).__name__}: {str(exc)[:300]}"
        _append_log(log_path, f"INSTALL FAILED during phase '{phase}': {msg}")
        still_intact = bool(
            had_working_install
            and prev_receipt
            and receipt_path.is_file()
            and (repo_dir / "run.py").is_file()
            and venv_py.is_file()
        )
        if still_intact:
            _append_log(log_path, "Existing working runtime preserved after failed staged reinstall.")
            _write_install_state(
                rt,
                {
                    "state": "ready",
                    "phase": "complete",
                    "progress_pct": 100,
                    "pid": os.getpid(),
                    "finished_at": int(prev_receipt.get("installed_at") or time.time()),
                    "installed_commit": str(prev_receipt.get("commit") or ""),
                    "installed_path": "data/runtime/ai-toolkit",
                    "error_message": f"Reinstall failed during {phase} (previous runtime preserved): {msg}",
                },
            )
        else:
            _write_install_state(
                rt,
                {
                    "state": "failed",
                    "phase": phase,
                    "pid": os.getpid(),
                    "finished_at": int(time.time()),
                    "error_message": msg,
                },
            )
        raise
    finally:
        if staging_dir.exists() or staging_dir.is_symlink():
            try:
                _rmtree_safe(staging_dir)
            except Exception:
                pass
        if backup_dir.exists() and (repo_dir / "run.py").is_file() and venv_py.is_file():
            try:
                _rmtree_safe(backup_dir)
            except Exception:
                pass


def start_runtime_install(
    app_dir: Path,
    *,
    accept_license: bool,
    reuse_system_torch: bool = True,
    timeout_seconds: float = DEFAULT_INSTALL_TIMEOUT_S,
    repo_url: str | None = None,
    active_runs: list[str] | None = None,
) -> dict:
    """Spawn a detached, bounded background installer process under external data/.runtime.lock."""
    if accept_license is not True:
        raise PermissionError("license_required")
    effective_repo_url = str(repo_url or AI_TOOLKIT_REPO_URL).strip()
    if not effective_repo_url or effective_repo_url.startswith("-"):
        raise RuntimeSecurityError(f"Unsafe repository URL rejected: {effective_repo_url!r}")
    rt = validate_runtime_dir(app_dir)

    with _runtime_lock(app_dir):
        if active_runs or is_training_active(app_dir):
            raise RuntimeBusyError("Cannot install runtime while a training run is currently active.")
        if is_install_active(app_dir):
            raise RuntimeBusyError("Runtime installation is already in progress.")

        rt.mkdir(parents=True, exist_ok=True)
        env = _build_installer_env(rt)
        log_path = rt / INSTALL_LOG_FILE
        _reject_symlink(log_path, label=INSTALL_LOG_FILE)
        install_id = uuid.uuid4().hex[:12]
        started_at = int(time.time())

        # Start a clean install log for this installation run.
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        log_path.write_text(
            f"[{ts}] Queued ostris/ai-toolkit installation (id={install_id}, reuse_system_torch={bool(reuse_system_torch)}).\n",
            encoding="utf-8",
        )

        _write_install_state(
            rt,
            {
                "install_id": install_id,
                "state": "installing",
                "phase": "starting",
                "progress_pct": 2,
                "pid": 0,
                "started_at": started_at,
                "finished_at": 0,
                "reuse_system_torch": bool(reuse_system_torch),
                "license_accepted": True,
                "repository": AI_TOOLKIT_HOMEPAGE,
                "license": AI_TOOLKIT_LICENSE,
                "installed_commit": "",
                "error_message": "",
            },
        )

        worker_cmd = [
            sys.executable,
            "-B",
            str(Path(__file__).resolve()),
            "--install-worker",
            "--app-dir",
            str(app_dir.resolve()),
            "--install-id",
            install_id,
            "--timeout-seconds",
            str(float(timeout_seconds)),
            "--repo-url",
            effective_repo_url,
        ]
        worker_cmd.append("--reuse-system-torch" if reuse_system_torch else "--no-reuse-system-torch")

        popen_kwargs: dict = {
            "cwd": str(rt),
            "stdin": subprocess.DEVNULL,
            "env": env,
            "close_fds": True,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = (
                getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                | getattr(subprocess, "DETACHED_PROCESS", 0)
            )
        else:
            popen_kwargs["start_new_session"] = True

        with log_path.open("ab") as log_fh:
            popen_kwargs["stdout"] = log_fh
            popen_kwargs["stderr"] = subprocess.STDOUT
            proc = subprocess.Popen(worker_cmd, **popen_kwargs)
        _reap_detached_procs()
        _DETACHED_PROCS.append(proc)

        # Record spawned PID while still holding data/.runtime.lock so concurrent callers see it atomically.
        with _state_lock(rt):
            cur = _read_json_dict(rt / INSTALL_STATE_FILE) or {}
            if cur.get("install_id") == install_id and cur.get("state") == "installing" and not cur.get("pid"):
                cur["pid"] = proc.pid
                cur["updated_at"] = int(time.time())
                cur["log_tail"] = _read_log_tail(log_path)
                _atomic_write_json(rt / INSTALL_STATE_FILE, cur)

        return {
            "state": "installing",
            "phase": "starting",
            "pid": int(proc.pid),
            "pid_alive": _is_pid_alive(proc.pid),
            "started_at": started_at,
            "reuse_system_torch": bool(reuse_system_torch),
            "installed_path": "data/runtime/ai-toolkit",
            "log_path": "data/runtime/install.log",
            "repository": AI_TOOLKIT_HOMEPAGE,
            "license": AI_TOOLKIT_LICENSE,
        }


def remove_runtime(app_dir: Path, *, active_runs: list[str] | None = None) -> dict:
    """Safely remove data/runtime/ under external data/.runtime.lock unless an install or training run is active."""
    rt = validate_runtime_dir(app_dir)
    with _runtime_lock(app_dir):
        if is_install_active(app_dir):
            raise RuntimeBusyError("Cannot remove runtime while an installation is currently in progress.")
        if active_runs or is_training_active(app_dir):
            raise RuntimeBusyError("Cannot remove runtime while a training run is currently active.")
        if not rt.exists():
            return {
                "removed": False,
                "state": "not_installed",
                "message": "Runtime directory data/runtime/ is already absent.",
            }
        _rmtree_safe(rt)
        return {
            "removed": True,
            "state": "not_installed",
            "message": "Removed isolated ostris/ai-toolkit runtime under data/runtime/.",
        }


def estimate_vram_mb(arch: str, resolution: int, rank: int) -> int | None:
    """Approximate MiB for quantized batch-one training, not a device probe."""
    # Fixed model footprint plus activations at 1024px and adapters at rank 16.
    preset = {
        "flux2": (14336, 5120, 1024),
        "flux": (12288, 5120, 1024),
        "wan22": (16384, 7168, 1024),
        "wan21": (16384, 7168, 1024),
        "qwen_image": (14336, 5120, 1024),
        "ltx_video": (10240, 5120, 1024),
        "hunyuan_video": (15360, 6144, 1024),
        "z_image": (10240, 4096, 1024),
        "sdxl": (5120, 2560, 512),
    }.get(arch)
    if preset is None:
        return None
    if resolution <= 0 or rank <= 0:
        raise ValueError("Resolution and rank must be positive")
    fixed, pixels, adapters = preset
    return fixed + (pixels * resolution**2 + 1024**2 - 1) // 1024**2 + adapters * rank // 16


def dataset_relative(value: str, *, folder: bool = False) -> str:
    raw = value.strip().replace("\\", "/")
    parts = raw.rstrip("/").split("/")
    if raw.startswith("/") or ":" in raw or "\x00" in raw or any(
        not part or part != part.strip() or part.endswith(".") for part in parts
    ):
        raise RuntimeSecurityError(f"Unsafe dataset path: {value}")
    if folder and parts[:2] == ["data", "datasets"]:
        parts = parts[2:]
        if not parts or parts[:2] == ["data", "datasets"]:
            raise RuntimeSecurityError("Expected a folder beneath data/datasets")
    return "/".join(parts)


def dataset_child(root: Path, relative: str) -> Path:
    """Check each existing component even when the final file isn't staged yet."""
    _reject_symlink(root, label="dataset root")
    current = root.resolve()
    for part in dataset_relative(relative).split("/"):
        current = current / part
        _reject_symlink(current, label="dataset path")
        if current.resolve() != current:
            raise RuntimeSecurityError("Dataset path escaped its root")
    return current


def _stage_dataset_copy(dataset: dict, dataset_dir: Path, staged_dir: Path) -> Path:
    """Stage dataset images and captions inside work_dir so user files in dataset_dir are never overwritten."""
    staged_dir.mkdir(parents=True, exist_ok=True)
    base = dataset_dir.resolve()
    for idx, item in enumerate(dataset["items"]):
        raw_img = dataset_child(dataset_dir, str(item["filename"]))
        src_img = raw_img.resolve()
        if not src_img.is_relative_to(base) or not src_img.is_file():
            raise RuntimeError(f"Dataset image missing or outside dataset folder: {item['filename']}")
        flat_stem = f"{idx:04d}_{src_img.stem}"
        dst_img = staged_dir / f"{flat_stem}{src_img.suffix}"
        try:
            os.link(src_img, dst_img)
        except OSError:
            shutil.copy2(src_img, dst_img)
        (staged_dir / f"{flat_stem}.txt").write_text(str(item["caption"]), encoding="utf-8")
    return staged_dir


def _checkpoint_sort_key(path: Path) -> tuple[int, int, str]:
    m = CHECKPOINT_STEP_RE.search(path.name)
    step = int(m.group(1)) if m else -1
    try:
        mtime = path.stat().st_mtime_ns
    except OSError:
        mtime = 0
    return (step, mtime, path.name)


def build_config(plan: dict, dataset: dict, dataset_dir: Path, out_dir: Path) -> dict:
    arch = plan["arch"]
    if arch not in SUPPORTED_ARCHS:
        raise ValueError(f"Unsupported architecture: {arch}")
    model_cfg: dict = {
        "name_or_path": plan["base_model"],
        "quantize": True,
    }
    if arch == "flux":
        model_cfg["is_flux"] = True
    elif arch == "sdxl":
        model_cfg["is_xl"] = True
    else:
        model_cfg["arch"] = arch
        if arch in _LOW_VRAM_ARCHS:
            model_cfg["low_vram"] = True
        if arch in _QUANTIZE_TE_ARCHS:
            model_cfg["quantize_te"] = True

    return {
        "job": "extension",
        "config": {
            "name": f"lora_{plan['id']}",
            "process": [
                {
                    "type": "sd_trainer",
                    "training_folder": str(out_dir),
                    "device": "cuda:0",
                    "trigger_word": dataset["trigger_word"],
                    "network": {"type": "lora", "linear": int(plan["rank"]), "linear_alpha": int(plan["rank"])},
                    "datasets": [{"folder_path": str(dataset_dir), "caption_ext": "txt", "resolution": [int(plan["resolution"])]}],
                    "train": {
                        "batch_size": 1,
                        "steps": int(plan["steps"]),
                        "lr": float(plan["learning_rate"]),
                        "optimizer": "adamw8bit",
                        "dtype": "bf16",
                    },
                    "model": model_cfg,
                }
            ],
        },
    }


def run_training(
    app_dir: Path,
    plan: dict,
    dataset: dict,
    dataset_dir: Path,
    run_id: str,
    gpu_device: str | None,
    report,
    timeout_seconds: float = 14000.0,
) -> Path:
    with _runtime_lock(app_dir):
        py, script, missing = check_runtime(app_dir)
        if missing or py is None or script is None:
            raise RuntimeError("ai-toolkit runtime missing: " + ", ".join(missing))
        rt = validate_runtime_dir(app_dir)
        active_marker = _train_active_marker(rt, run_id)
        _atomic_write_json(active_marker, {"run_id": run_id, "pid": os.getpid(), "started_at": int(time.time())})

    work_dir = app_dir / "data" / "outputs" / run_id
    work_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = rt / "cache"
    for sub in (cache_dir, cache_dir / "tmp", cache_dir / "hf", cache_dir / "torch", cache_dir / "pip"):
        sub.mkdir(parents=True, exist_ok=True)

    try:
        # Stage images + captions on an isolated copy inside work_dir so user .txt
        # caption files in data/datasets/ are never overwritten.
        staged_dir = _stage_dataset_copy(dataset, dataset_dir, work_dir / "dataset_staged")

        cfg_path = work_dir / "config.json"
        raw_base = str(plan.get("base_model") or "").strip()
        if raw_base and not Path(raw_base).is_absolute():
            resolved_base = str((app_dir / raw_base).resolve(strict=False))
            plan = {**plan, "base_model": resolved_base}
        cfg = build_config(plan, dataset, staged_dir, work_dir)
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        cache_str = str(cache_dir)
        tmp_str = str(cache_dir / "tmp")
        (cache_dir / "triton").mkdir(parents=True, exist_ok=True)
        (cache_dir / "xdg").mkdir(parents=True, exist_ok=True)
        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": cache_str,
            "USERPROFILE": cache_str,
            "LOCALAPPDATA": cache_str,
            "APPDATA": cache_str,
            "XDG_CACHE_HOME": str(cache_dir / "xdg"),
            "TRITON_CACHE_DIR": str(cache_dir / "triton"),
            "TEMP": tmp_str,
            "TMP": tmp_str,
            "TMPDIR": tmp_str,
            "HF_HOME": str(cache_dir / "hf"),
            "TORCH_HOME": str(cache_dir / "torch"),
            "PIP_CACHE_DIR": str(cache_dir / "pip"),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        if os.environ.get("SYSTEMROOT"):
            env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
        if gpu_device not in (None, ""):
            raw_dev = str(gpu_device).strip()
            cleaned = raw_dev[5:] if raw_dev.lower().startswith("cuda:") else raw_dev
            if cleaned:
                env["CUDA_VISIBLE_DEVICES"] = cleaned

        popen_kwargs: dict = {
            "cwd": str(script.parent),
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "env": env,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            popen_kwargs["start_new_session"] = True

        proc = subprocess.Popen([str(py), str(script), str(cfg_path)], **popen_kwargs)
        assert proc.stdout is not None
        tail: list[str] = []
        timed_out = threading.Event()
        deadline = time.monotonic() + max(1.0, float(timeout_seconds))

        def _watchdog() -> None:
            while proc.poll() is None:
                if time.monotonic() >= deadline:
                    timed_out.set()
                    _terminate_group(proc)
                    return
                time.sleep(0.5)

        watcher = threading.Thread(target=_watchdog, daemon=True)
        watcher.start()
        try:
            for line in proc.stdout:
                s = line.strip()
                if s:
                    tail = (tail + [s])[-10:]
                    m = STEP_RE.search(s)
                    if m:
                        cur, tot = int(m.group(1)), max(1, int(m.group(2)))
                        if tot == int(plan["steps"]):
                            report(min(98.0, (cur / tot) * 95.0), f"Step {cur}/{tot}")
            rc = proc.wait()
        finally:
            _terminate_group(proc)
            watcher.join(timeout=1.0)

        if timed_out.is_set():
            raise RuntimeError(f"ai-toolkit training exceeded {int(timeout_seconds)}s timeout and was stopped")
        if rc != 0:
            raise RuntimeError(f"ai-toolkit exited {rc}: {' | '.join(tail[-3:])[:260]}")

        weights = sorted(work_dir.rglob("*.safetensors"), key=_checkpoint_sort_key)
        if not weights:
            raise RuntimeError("Training completed without producing a .safetensors LoRA file")
        return weights[-1]
    finally:
        try:
            if active_marker.exists() and not active_marker.is_symlink():
                active_marker.unlink()
        except OSError:
            pass


def _worker_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rocko LoRA Studio runtime install worker")
    parser.add_argument("--install-worker", action="store_true", required=True)
    parser.add_argument("--app-dir", required=True)
    parser.add_argument("--install-id", default="")
    parser.add_argument("--timeout-seconds", type=float, default=DEFAULT_INSTALL_TIMEOUT_S)
    parser.add_argument("--repo-url", default=AI_TOOLKIT_REPO_URL)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--reuse-system-torch", dest="reuse_system_torch", action="store_true")
    group.add_argument("--no-reuse-system-torch", dest="reuse_system_torch", action="store_false")
    parser.set_defaults(reuse_system_torch=True)
    args = parser.parse_args(argv)
    try:
        execute_runtime_install(
            Path(args.app_dir),
            reuse_system_torch=bool(args.reuse_system_torch),
            timeout_seconds=float(args.timeout_seconds),
            repo_url=str(args.repo_url),
            install_id=str(args.install_id) or None,
        )
        return 0
    except Exception:
        return 1


if __name__ == "__main__":
    raise SystemExit(_worker_cli())
