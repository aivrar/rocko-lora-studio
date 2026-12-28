import json
import re
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import main  # noqa: E402
import runner  # noqa: E402


@pytest.fixture
def ctx(tmp_path):
    (tmp_path / "data").mkdir()
    return {
        "app_id": "rocko-lora-studio",
        "db_path": str(tmp_path / "data" / "app.sqlite3"),
        "read_only": False,
        "job_id": "j1",
        "gpu_lease_id": "lease-1",
        "gpu_device": "cuda:0",
        "report_progress": lambda *a: None,
    }


def test_dataset_plan_preflight_and_conflict(ctx):
    ds = main.invoke(
        "dataset_save",
        {
            "name": "Cyberpunk Style",
            "trigger_word": "cybrstyle",
            "folder": "cyberpunk",
            "items": [{"filename": "01.png", "caption": "cybrstyle neon skyline"}],
        },
        ctx,
    )
    assert ds["ok"] and ds["revision"] == 1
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
        ctx,
    )
    assert not bad["ok"] and bad["error"]["code"] == "lora.revision_conflict"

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
        ctx,
    )
    assert plan["ok"] and plan["revision"] == 1

    pre = main.invoke("preflight", {"plan_id": plan["plan_id"]}, ctx)
    assert pre["ok"] and pre["ready"] is False
    rt = main.invoke("runtime_status", {}, ctx)
    assert rt["ok"] and rt["ready"] is False and len(rt["missing"]) == 2

    tr = main.invoke("train_lora", {"plan_id": plan["plan_id"]}, ctx)
    assert not tr["ok"] and tr["error"]["code"] == "runtime.missing"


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


@pytest.mark.parametrize("arch,base_model", MODERN_ARCHS + LEGACY_ARCHS)
def test_all_supported_archs_save_and_build_config(ctx, tmp_path, arch, base_model):
    ds = main.invoke(
        "dataset_save",
        {
            "name": f"Dataset {arch}",
            "trigger_word": f"trg_{arch}",
            "folder": f"ds_{arch}",
            "items": [{"filename": "01.png", "caption": f"trg_{arch} sample frame"}],
        },
        ctx,
    )
    assert ds["ok"]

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
        ctx,
    )
    assert saved["ok"] and saved["revision"] == 1

    plans = main.invoke("plan_list", {}, ctx)
    plan = next(p for p in plans["plans"] if p["id"] == saved["plan_id"])
    assert plan["arch"] == arch

    cfg = runner.build_config(plan, {"trigger_word": f"trg_{arch}"}, tmp_path / "ds", tmp_path / "out")
    model_cfg = cfg["config"]["process"][0]["model"]
    assert model_cfg["name_or_path"] == base_model
    assert model_cfg["quantize"] is True
    if arch == "flux":
        assert model_cfg.get("is_flux") is True
    elif arch == "sdxl":
        assert model_cfg.get("is_xl") is True
    else:
        assert model_cfg.get("arch") == arch


def test_invalid_arch_rejected(ctx):
    ds = main.invoke(
        "dataset_save",
        {
            "name": "Invalid Arch Test",
            "trigger_word": "invtrg",
            "folder": "inv",
            "items": [{"filename": "01.png", "caption": "invtrg shot"}],
        },
        ctx,
    )
    assert ds["ok"]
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
        ctx,
    )
    assert not bad["ok"] and bad["error"]["code"] == "lora.invalid"


def test_manifest_and_ui_arch_parity():
    manifest = json.loads((ROOT / "rocko-app.json").read_text(encoding="utf-8"))
    plan_save_tool = next(t for t in manifest["tools"] if t["name"] == "plan_save")
    manifest_archs = set(plan_save_tool["input_schema"]["properties"]["arch"]["enum"])
    assert manifest_archs == set(runner.SUPPORTED_ARCHS)

    html = (ROOT / "ui" / "index.html").read_text(encoding="utf-8")
    select_match = re.search(r'<select id="pl-arch"[^>]*>(.*?)</select>', html, re.S)
    assert select_match is not None
    ui_archs = set(re.findall(r'<option value="([^"]+)"', select_match.group(1)))
    assert ui_archs == set(runner.SUPPORTED_ARCHS)
