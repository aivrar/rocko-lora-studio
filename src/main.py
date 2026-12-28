"""Rocko LoRA Studio backend entrypoint. Wraps ostris/ai-toolkit."""
from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runner  # noqa: E402
import store  # noqa: E402
from store import Fail  # noqa: E402


def _app_dir(ctx: dict) -> Path:
    return Path(ctx["db_path"]).resolve().parent.parent


def _writable(ctx: dict) -> None:
    if ctx.get("read_only"):
        raise Fail("lora.read_only", "App is in read-only mode")


def _safe_dataset_dir(app_dir: Path, folder: str) -> Path | None:
    clean = (folder or "").strip().replace("\\", "/").lstrip("/")
    if not clean or ".." in Path(clean).parts:
        return None
    root = (app_dir / "data" / "datasets").resolve()
    target = (root / clean).resolve()
    if target != root and root not in target.parents:
        return None
    return target


def _check_plan(app_dir: Path, plan: dict, dataset: dict) -> tuple[list[dict], Path | None, list[str]]:
    issues: list[dict] = []
    ds_dir = _safe_dataset_dir(app_dir, dataset["folder"])
    if ds_dir is None or not ds_dir.is_dir():
        issues.append({"level": "error", "message": f"Dataset folder data/datasets/{dataset['folder']} not found"})
    if not dataset["items"]:
        issues.append({"level": "error", "message": "Dataset has no image/caption items"})
    stems: set[str] = set()
    for item in dataset["items"]:
        st = Path(item["filename"]).stem.lower()
        if st in stems:
            issues.append({"level": "warning", "message": f"Duplicate filename stem '{st}' will share one .txt caption"})
        stems.add(st)
        if ds_dir and ds_dir.is_dir() and not (ds_dir / item["filename"]).is_file():
            issues.append({"level": "error", "message": f"Missing dataset image: {item['filename']}"})
    _, _, missing = runner.check_runtime(app_dir)
    for m in missing:
        issues.append({"level": "error", "message": f"Runtime missing: {m}"})
    issues.append({"level": "info", "message": f"Target {plan['arch']} @ {plan['resolution']}px, rank {plan['rank']}, {plan['steps']} steps (offline-only)."})
    return issues, ds_dir, missing


def dataset_list(_a: dict, ctx: dict) -> dict:
    with closing(store.connect(ctx["db_path"], True)) as c:
        return {"ok": True, "datasets": store.list_datasets(c)}


def dataset_get(a: dict, ctx: dict) -> dict:
    with closing(store.connect(ctx["db_path"], True)) as c:
        return {"ok": True, "dataset": store.get_dataset(c, str(a.get("dataset_id") or ""))}


def dataset_save(a: dict, ctx: dict) -> dict:
    _writable(ctx)
    if not str(a.get("name") or "").strip():
        raise Fail("lora.invalid", "Dataset name is required")
    with closing(store.connect(ctx["db_path"], False)) as c:
        did, rev = store.save_dataset(c, a)
    return {"ok": True, "dataset_id": did, "revision": rev}


def plan_list(_a: dict, ctx: dict) -> dict:
    with closing(store.connect(ctx["db_path"], True)) as c:
        return {"ok": True, "plans": store.list_plans(c)}


def plan_save(a: dict, ctx: dict) -> dict:
    _writable(ctx)
    if a.get("arch") not in runner.SUPPORTED_ARCHS:
        raise Fail("lora.invalid", f"arch must be one of: {', '.join(runner.SUPPORTED_ARCHS)}")
    with closing(store.connect(ctx["db_path"], False)) as c:
        pid, rev = store.save_plan(c, a)
    return {"ok": True, "plan_id": pid, "revision": rev}


def preflight(a: dict, ctx: dict) -> dict:
    app = _app_dir(ctx)
    with closing(store.connect(ctx["db_path"], True)) as c:
        plan = store.get_plan(c, str(a.get("plan_id") or ""))
        ds = store.get_dataset(c, plan["dataset_id"])
    issues, _, _ = _check_plan(app, plan, ds)
    return {"ok": True, "ready": not any(i["level"] == "error" for i in issues), "issues": issues}


def train_lora(a: dict, ctx: dict) -> dict:
    _writable(ctx)
    if not ctx.get("gpu_lease_id"):
        raise Fail("lora.gpu_required", "Run train_lora as a GPU job with a GPU lease")
    app = _app_dir(ctx)
    with closing(store.connect(ctx["db_path"], False)) as c:
        plan = store.get_plan(c, str(a.get("plan_id") or ""))
        ds = store.get_dataset(c, plan["dataset_id"])
        issues, ds_dir, missing = _check_plan(app, plan, ds)
        if missing:
            raise Fail("runtime.missing", "ai-toolkit runtime missing: " + ", ".join(missing))
        errs = [i["message"] for i in issues if i["level"] == "error"]
        if errs or ds_dir is None:
            raise Fail("lora.not_ready", errs[0] if errs else "Dataset folder invalid")
        rid = store.new_run(c, plan["id"])
        prog = ctx.get("report_progress") or (lambda _p, _m: None)
        try:
            out_file = runner.run_training(app, plan, ds, ds_dir, rid, ctx.get("gpu_device"), prog)
            sha = store.sha256_file(out_file)
            rel = out_file.relative_to(app).as_posix()
            size = out_file.stat().st_size
        except BaseException:
            store.finish_run(c, rid, False)
            raise
        store.finish_run(c, rid, True, rel, sha)
        prog(100.0, "Training complete")
    return {"ok": True, "run_id": rid, "relative_path": rel, "sha256": sha, "bytes": size}


def run_list(_a: dict, ctx: dict) -> dict:
    with closing(store.connect(ctx["db_path"], True)) as c:
        return {"ok": True, "runs": store.list_runs(c)}


def runtime_status(_a: dict, ctx: dict) -> dict:
    _, _, missing = runner.check_runtime(_app_dir(ctx))
    return {"ok": True, "ready": not missing, "missing": missing, "steps": runner.STEPS}


TOOLS = {
    fn.__name__: fn
    for fn in (dataset_list, dataset_get, dataset_save, plan_list, plan_save, preflight, train_lora, run_list, runtime_status)
}


def invoke(tool: str, arguments: dict, context: dict) -> dict:
    try:
        fn = TOOLS.get(tool)
        if fn is None:
            raise Fail("lora.unknown_tool", f"Unknown tool: {tool}")
        return fn(arguments or {}, context)
    except Fail as exc:
        return {"ok": False, "error": {"code": exc.code, "message": exc.message, **exc.extra}}
    except Exception as exc:
        return {"ok": False, "error": {"code": "lora.internal", "message": f"{type(exc).__name__}: {str(exc)[:260]}"}}
