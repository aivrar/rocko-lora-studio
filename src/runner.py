"""Isolated subprocess runner for ostris/ai-toolkit LoRA training."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import threading
import time

STEPS = [
    "Clone https://github.com/ostris/ai-toolkit into data/runtime/ai-toolkit/ (strictly on E:).",
    "Create an isolated Python 3.12 venv at data/runtime/venv/ and install PyTorch + ai-toolkit requirements.",
    "Stage local base model weights under data/models/ (never auto-downloaded during training).",
    "Run preflight on your plan, then launch train_lora as a GPU job.",
]

STEP_RE = re.compile(r"(\d+)\s*/\s*(\d+)")
CHECKPOINT_STEP_RE = re.compile(r"(\d+)(?=\.safetensors$)")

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


def _terminate_group(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:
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


def _stage_dataset_copy(dataset: dict, dataset_dir: Path, staged_dir: Path) -> Path:
    """Stage dataset images and captions inside work_dir so user files in dataset_dir are never overwritten."""
    staged_dir.mkdir(parents=True, exist_ok=True)
    base = dataset_dir.resolve()
    for idx, item in enumerate(dataset["items"]):
        rel_name = str(item["filename"]).replace("\\", "/").lstrip("/")
        src_img = (dataset_dir / rel_name).resolve()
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


def check_runtime(app_dir: Path) -> tuple[Path | None, Path | None, list[str]]:
    rt = app_dir / "data" / "runtime"
    repo = rt / "ai-toolkit" / "run.py"
    py = rt / "venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    missing = []
    if not repo.is_file():
        missing.append("data/runtime/ai-toolkit/run.py")
    if not py.is_file():
        missing.append("data/runtime/venv python interpreter")
    return (py if py.is_file() else None), (repo if repo.is_file() else None), missing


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
    py, script, missing = check_runtime(app_dir)
    if missing or py is None or script is None:
        raise RuntimeError("ai-toolkit runtime missing: " + ", ".join(missing))

    work_dir = app_dir / "data" / "outputs" / run_id
    work_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = app_dir / "data" / "runtime" / "cache"
    for sub in (cache_dir, cache_dir / "tmp", cache_dir / "hf", cache_dir / "torch", cache_dir / "pip"):
        sub.mkdir(parents=True, exist_ok=True)

    # Stage images + captions on an isolated copy inside work_dir so user .txt
    # caption files in data/datasets/ are never overwritten.
    staged_dir = _stage_dataset_copy(dataset, dataset_dir, work_dir / "dataset_staged")

    cfg_path = work_dir / "config.json"
    cfg = build_config(plan, dataset, staged_dir, work_dir)
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    cache_str = str(cache_dir)
    tmp_str = str(cache_dir / "tmp")
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": cache_str,
        "USERPROFILE": cache_str,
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
