import json
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import main  # noqa: E402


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
