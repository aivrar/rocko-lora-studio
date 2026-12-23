"""Isolated subprocess runner for ostris/ai-toolkit LoRA training."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess

STEPS = [
    "Clone https://github.com/ostris/ai-toolkit into data/runtime/ai-toolkit/ (strictly on E:).",
    "Create an isolated Python 3.12 venv at data/runtime/venv/ and install PyTorch + ai-toolkit requirements.",
    "Stage local base model weights under data/models/ (never auto-downloaded during training).",
    "Run preflight on your plan, then launch train_lora as a GPU job.",
]

STEP_RE = re.compile(r"(\d+)\s*/\s*(\d+)")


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
    model_cfg = {
        "name_or_path": plan["base_model"],
        "quantize": True,
    }
    if arch == "flux":
        model_cfg["is_flux"] = True
    elif arch == "sdxl":
        model_cfg["is_xl"] = True
    elif arch == "wan21":
        model_cfg["arch"] = "wan21"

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


def run_training(app_dir: Path, plan: dict, dataset: dict, dataset_dir: Path, run_id: str, gpu_device: str | None, report) -> Path:
    py, script, missing = check_runtime(app_dir)
    if missing or py is None or script is None:
        raise RuntimeError("ai-toolkit runtime missing: " + ", ".join(missing))

    work_dir = app_dir / "data" / "outputs" / run_id
    work_dir.mkdir(parents=True, exist_ok=True)
    # Materialize caption .txt sidecars safely inside dataset_dir
    for item in dataset["items"]:
        stem = Path(item["filename"]).stem
        (dataset_dir / f"{stem}.txt").write_text(item["caption"], encoding="utf-8")

    cfg_path = work_dir / "config.json"
    cfg = build_config(plan, dataset, dataset_dir, work_dir)
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    env = {
        "PATH": os.environ.get("PATH", ""),
        "TEMP": str(work_dir),
        "TMP": str(work_dir),
        "TMPDIR": str(work_dir),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if gpu_device:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_device).removeprefix("cuda:")

    proc = subprocess.Popen(
        [str(py), str(script), str(cfg_path)],
        cwd=str(script.parent),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
    )
    assert proc.stdout is not None
    tail: list[str] = []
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
    if rc != 0:
        raise RuntimeError(f"ai-toolkit exited {rc}: {' | '.join(tail[-3:])[:260]}")

    weights = sorted(work_dir.rglob("*.safetensors"))
    if not weights:
        raise RuntimeError("Training completed without producing a .safetensors LoRA file")
    return weights[-1]
