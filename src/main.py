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
    raw_db = str(ctx.get("db_path") or "").strip()
    db_path = runner.validate_safe_path(raw_db, label="db_path")
    if db_path.is_symlink():
        raise runner.RuntimeSecurityError("Database path must not be a symlink")
    raw_data = db_path.parent
    raw_app = raw_data.parent
    if raw_data.is_symlink():
        raise runner.RuntimeSecurityError("Data directory must not be a symlink")
    if raw_app.is_symlink():
        raise runner.RuntimeSecurityError("App directory must not be a symlink")
    runner.validate_safe_path(raw_app, label="app_dir")
    return raw_app


def _writable(ctx: dict) -> None:
    if ctx.get("read_only"):
        raise Fail("lora.read_only", "App is in read-only mode")


def _safe_dataset_dir(app_dir: Path, folder: str) -> Path | None:
    raw = (folder or "").strip()
    if not raw or runner.is_c_drive_path(raw) or runner.has_parent_traversal(raw):
        return None
    if raw.startswith(("/", "\\")):
        return None
    clean = raw.replace("\\", "/").lstrip("/")
    if not clean or ".." in Path(clean).parts:
        return None
    root_raw = app_dir / "data" / "datasets"
    if root_raw.is_symlink():
        return None
    root = root_raw.resolve(strict=False)
    cur = root
    for part in Path(clean).parts:
        cur = cur / part
        if cur.is_symlink():
            return None
    target = (root / clean).resolve(strict=False)
    if runner.is_c_drive_path(target):
        return None
    if target != root and root not in target.parents:
        return None
    return target


def _validate_user_rel_path(value: str, *, label: str) -> None:
    raw = (value or "").strip()
    if not raw:
        raise Fail("lora.invalid", f"{label} is required")
    if runner.is_c_drive_path(raw):
        raise Fail("runtime.unsafe_path", f"{label} on C: drive (/mnt/c or C:\\) is prohibited")
    if runner.has_parent_traversal(raw):
        raise Fail("runtime.unsafe_path", f"{label} must not contain '..' traversal")


def _resolve_base_model(app_dir: Path, raw_base: str) -> tuple[str, str | None]:
    """Validate and resolve relative base_model paths against app_dir (never C: or escaping symlinks)."""
    raw = (raw_base or "").strip()
    if not raw:
        return "", "base_model is required"
    if runner.is_c_drive_path(raw):
        return "", "base_model on C: drive (/mnt/c or C:\\) is prohibited"
    if runner.has_parent_traversal(raw):
        return "", "base_model must not contain '..' traversal"
    p = Path(raw)
    if not p.is_absolute():
        candidate = app_dir / p
        cur = app_dir
        for part in p.parts:
            cur = cur / part
            if cur.is_symlink():
                return "", f"Symlinked base_model path rejected: {raw}"
        resolved = candidate.resolve(strict=False)
        if runner.is_c_drive_path(resolved):
            return "", "base_model resolves to prohibited C: drive path"
        app_res = app_dir.resolve(strict=False)
        if resolved != app_res and app_res not in resolved.parents:
            return "", "Relative base_model path escapes app directory"
        return str(resolved), None
    if p.is_symlink():
        return "", f"Symlinked base_model path rejected: {raw}"
    resolved = p.resolve(strict=False)
    if runner.is_c_drive_path(resolved):
        return "", "base_model resolves to prohibited C: drive path"
    return str(resolved), None


def _check_plan(app_dir: Path, plan: dict, dataset: dict) -> tuple[list[dict], Path | None, list[str], dict]:
    issues: list[dict] = []
    ds_dir = _safe_dataset_dir(app_dir, dataset["folder"])
    if ds_dir is None or not ds_dir.is_dir():
        issues.append({"level": "error", "message": f"Dataset folder data/datasets/{dataset['folder']} not found"})
    resolved_model, model_err = _resolve_base_model(app_dir, str(plan.get("base_model") or ""))
    if model_err:
        issues.append({"level": "error", "message": model_err})
    elif resolved_model and not Path(resolved_model).exists():
        issues.append({"level": "warning", "message": f"Local base model not staged yet at {plan.get('base_model')}"})
    if not dataset["items"]:
        issues.append({"level": "error", "message": "Dataset has no image/caption items"})
    stems: set[str] = set()
    for item in dataset["items"]:
        fn = str(item["filename"])
        if runner.has_parent_traversal(fn) or runner.is_c_drive_path(fn):
            issues.append({"level": "error", "message": f"Unsafe dataset image path: {fn}"})
            continue
        st = Path(fn).stem.lower()
        if st in stems:
            issues.append({"level": "warning", "message": f"Duplicate filename stem '{st}' will share one .txt caption"})
        stems.add(st)
        if ds_dir and ds_dir.is_dir():
            img_path = ds_dir / fn
            if img_path.is_symlink():
                issues.append({"level": "error", "message": f"Symlinked dataset image rejected: {fn}"})
            elif not img_path.is_file():
                issues.append({"level": "error", "message": f"Missing dataset image: {fn}"})
    install_status = runner.get_install_status(app_dir)
    _, _, missing = runner.check_runtime(app_dir)
    if install_status["state"] == "installing":
        issues.append({
            "level": "error",
            "message": f"ai-toolkit runtime installation in progress (phase: {install_status['phase']}).",
        })
    elif install_status["state"] == "failed":
        issues.append({
            "level": "error",
            "message": f"ai-toolkit runtime install failed: {install_status['error_message'] or 'reinstall required'}",
        })
    else:
        for m in missing:
            issues.append({"level": "error", "message": f"Runtime missing: {m}"})
    issues.append({
        "level": "info",
        "message": f"Target {plan['arch']} @ {plan['resolution']}px, rank {plan['rank']}, {plan['steps']} steps (offline-only).",
    })
    return issues, ds_dir, missing, install_status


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
    _validate_user_rel_path(str(a.get("folder") or ""), label="Dataset folder")
    if str(a.get("folder") or "").strip().startswith(("/", "\\")):
        raise Fail("runtime.unsafe_path", "Dataset folder must be relative to data/datasets/")
    for item in a.get("items") or []:
        fn = str(item.get("filename") or "")
        _validate_user_rel_path(fn, label="Dataset image filename")
        if fn.strip().startswith(("/", "\\")):
            raise Fail("runtime.unsafe_path", "Dataset image filename must be relative")
    with closing(store.connect(ctx["db_path"], False)) as c:
        did, rev = store.save_dataset(c, a)
    return {"ok": True, "dataset_id": did, "revision": rev}


def plan_list(_a: dict, ctx: dict) -> dict:
    with closing(store.connect(ctx["db_path"], True)) as c:
        return {"ok": True, "plans": store.list_plans(c)}


def plan_save(a: dict, ctx: dict) -> dict:
    _writable(ctx)
    app = _app_dir(ctx)
    if a.get("arch") not in runner.SUPPORTED_ARCHS:
        raise Fail("lora.invalid", f"arch must be one of: {', '.join(runner.SUPPORTED_ARCHS)}")
    _validate_user_rel_path(str(a.get("base_model") or ""), label="base_model")
    _, model_err = _resolve_base_model(app, str(a.get("base_model") or ""))
    if model_err:
        raise Fail("runtime.unsafe_path", model_err)
    with closing(store.connect(ctx["db_path"], False)) as c:
        pid, rev = store.save_plan(c, a)
    return {"ok": True, "plan_id": pid, "revision": rev}


def preflight(a: dict, ctx: dict) -> dict:
    app = _app_dir(ctx)
    with closing(store.connect(ctx["db_path"], True)) as c:
        plan = store.get_plan(c, str(a.get("plan_id") or ""))
        ds = store.get_dataset(c, plan["dataset_id"])
    issues, _, _, install_status = _check_plan(app, plan, ds)
    return {
        "ok": True,
        "ready": not any(i["level"] == "error" for i in issues),
        "issues": issues,
        "install_status": install_status,
    }


def train_lora(a: dict, ctx: dict) -> dict:
    _writable(ctx)
    if not ctx.get("gpu_lease_id"):
        raise Fail("lora.gpu_required", "Run train_lora as a GPU job with a GPU lease")
    app = _app_dir(ctx)
    with closing(store.connect(ctx["db_path"], False)) as c:
        plan = store.get_plan(c, str(a.get("plan_id") or ""))
        ds = store.get_dataset(c, plan["dataset_id"])
        issues, ds_dir, missing, _ = _check_plan(app, plan, ds)
        if missing:
            raise Fail("runtime.missing", "ai-toolkit runtime missing: " + ", ".join(missing))
        errs = [i["message"] for i in issues if i["level"] == "error"]
        if errs or ds_dir is None:
            raise Fail("lora.not_ready", errs[0] if errs else "Dataset folder invalid")
        rid = store.new_run(c, plan["id"], pid=runner.os.getpid())
        prog = ctx.get("report_progress") or (lambda _p, _m: None)
        resolved_model, model_err = _resolve_base_model(app, str(plan.get("base_model") or ""))
        if model_err:
            store.finish_run(c, rid, False)
            raise Fail("runtime.unsafe_path", model_err)
        resolved_plan = {**plan, "base_model": resolved_model}
        try:
            out_file = runner.run_training(app, resolved_plan, ds, ds_dir, rid, ctx.get("gpu_device"), prog)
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
    ro = bool(ctx.get("read_only"))
    with closing(store.connect(ctx["db_path"], ro)) as c:
        if not ro:
            store.reconcile_stale_runs(c, runner._is_pid_alive)
        return {"ok": True, "runs": store.list_runs(c)}


def runtime_status(_a: dict, ctx: dict) -> dict:
    app = _app_dir(ctx)
    _, _, missing = runner.check_runtime(app)
    install_status = runner.get_install_status(app)
    ready = (not missing) and (install_status["state"] == "ready")
    return {
        "ok": True,
        "ready": ready,
        "missing": missing,
        "steps": runner.STEPS,
        "install_status": install_status,
    }


def runtime_install(a: dict, ctx: dict) -> dict:
    _writable(ctx)
    app = _app_dir(ctx)
    accept_license = a.get("accept_license")
    if accept_license is not True:
        raise Fail(
            "license_required",
            (
                f"You must set accept_license=true to install ostris/ai-toolkit "
                f"({runner.AI_TOOLKIT_LICENSE} License: {runner.AI_TOOLKIT_HOMEPAGE})."
            ),
            status=400,
            repository=runner.AI_TOOLKIT_HOMEPAGE,
            license=runner.AI_TOOLKIT_LICENSE,
            notice=runner.AI_TOOLKIT_LICENSE_NOTICE,
        )
    reuse_raw = a.get("reuse_system_torch", True)
    if not isinstance(reuse_raw, bool):
        raise Fail("lora.invalid", "reuse_system_torch must be a boolean")
    with closing(store.connect(ctx["db_path"], False)) as c:
        store.reconcile_stale_runs(c, runner._is_pid_alive)
        active_runs = store.active_run_ids(c)
    info = runner.start_runtime_install(
        app,
        accept_license=True,
        reuse_system_torch=reuse_raw,
        active_runs=active_runs,
    )
    return {"ok": True, **info}


def runtime_install_status(_a: dict, ctx: dict) -> dict:
    app = _app_dir(ctx)
    status = runner.get_install_status(app)
    return {
        "ok": True,
        **status,
        "repository": runner.AI_TOOLKIT_HOMEPAGE,
        "license": runner.AI_TOOLKIT_LICENSE,
    }


def runtime_remove(_a: dict, ctx: dict) -> dict:
    _writable(ctx)
    app = _app_dir(ctx)
    with closing(store.connect(ctx["db_path"], False)) as c:
        store.reconcile_stale_runs(c, runner._is_pid_alive)
        active_runs = store.active_run_ids(c)
    res = runner.remove_runtime(app, active_runs=active_runs)
    return {"ok": True, **res}


TOOLS = {
    fn.__name__: fn
    for fn in (
        dataset_list,
        dataset_get,
        dataset_save,
        plan_list,
        plan_save,
        preflight,
        train_lora,
        run_list,
        runtime_status,
        runtime_install,
        runtime_install_status,
        runtime_remove,
    )
}


def invoke(tool: str, arguments: dict, context: dict) -> dict:
    try:
        fn = TOOLS.get(tool)
        if fn is None:
            raise Fail("lora.unknown_tool", f"Unknown tool: {tool}")
        return fn(arguments or {}, context)
    except Fail as exc:
        return {"ok": False, "error": {"code": exc.code, "message": exc.message, **exc.extra}}
    except runner.RuntimeBusyError as exc:
        return {"ok": False, "error": {"code": "runtime.busy", "message": str(exc), "status": 409}}
    except runner.RuntimeSecurityError as exc:
        return {"ok": False, "error": {"code": "runtime.unsafe_path", "message": str(exc), "status": 400}}
    except Exception as exc:
        return {"ok": False, "error": {"code": "lora.internal", "message": f"{type(exc).__name__}: {str(exc)[:260]}"}}
