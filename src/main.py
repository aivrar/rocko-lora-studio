"""Rocko LoRA Studio backend entrypoint. Wraps ostris/ai-toolkit."""
from __future__ import annotations

from contextlib import closing
import functools
import json
import math
import os
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit  # noqa: E402
import runner  # noqa: E402
import store  # noqa: E402
from store import Fail  # noqa: E402

_DENIED_MODEL_SEGMENTS = frozenset({
    "cli-sign-in.json",
    "secrets",
    "auth",
    "tokens",
    "guardian-state",
    ".ssh",
    ".git",
})


@functools.lru_cache(maxsize=1)
def _input_schemas() -> dict[str, dict]:
    manifest = json.loads((Path(__file__).resolve().parents[1] / "rocko-app.json").read_text(encoding="utf-8"))
    return {t["name"]: t["input_schema"] for t in manifest["tools"]}


def _check_schema(value: object, schema: dict, where: str = "arguments") -> None:
    kind = schema["type"]
    types = {"object": dict, "array": list, "string": str, "boolean": bool, "integer": int, "number": (int, float)}
    if not isinstance(value, types[kind]) or (isinstance(value, bool) and kind != "boolean"):
        raise Fail("lora.invalid", f"{where} must be of type {kind}", status=400)
    if isinstance(value, float) and not math.isfinite(value):
        raise Fail("lora.invalid", f"{where} must be a finite number", status=400)
    if "enum" in schema and value not in schema["enum"]:
        raise Fail("lora.invalid", f"{where} must be one of {schema['enum']}", status=400)
    if kind == "string":
        if "\x00" in value:
            raise Fail("lora.invalid", f"{where} must not contain NUL bytes", status=400)
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            raise Fail("lora.invalid", f"{where} exceeds maxLength {schema['maxLength']}", status=400)
        if "minLength" in schema and len(value) < schema["minLength"]:
            raise Fail("lora.invalid", f"{where} is shorter than minLength {schema['minLength']}", status=400)
    if kind == "array" and "maxItems" in schema and len(value) > schema["maxItems"]:
        raise Fail("lora.invalid", f"{where} exceeds maxItems {schema['maxItems']}", status=400)
    if kind in ("integer", "number"):
        if "minimum" in schema and value < schema["minimum"]:
            raise Fail("lora.invalid", f"{where} must be >= {schema['minimum']}", status=400)
        if "maximum" in schema and value > schema["maximum"]:
            raise Fail("lora.invalid", f"{where} must be <= {schema['maximum']}", status=400)
    if kind == "object":
        props = schema.get("properties", {})
        for req_key in schema.get("required", []):
            if req_key not in value:
                raise Fail("lora.invalid", f"{where}.{req_key} is required", status=400)
        allow_extra = schema.get("additionalProperties", True)
        for key, item in value.items():
            if key not in props:
                if allow_extra is False:
                    raise Fail("lora.invalid", f"Unknown field {where}.{key}", status=400)
                continue
            _check_schema(item, props[key], f"{where}.{key}")
    elif kind == "array" and "items" in schema:
        for idx, item in enumerate(value):
            _check_schema(item, schema["items"], f"{where}[{idx}]")


def _reject_control_chars(value: str, label: str) -> None:
    if any(ord(c) < 32 or 127 <= ord(c) <= 159 for c in value):
        raise Fail("lora.invalid", f"{label} must not contain control characters", status=400)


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
    try:
        relative = runner.dataset_relative(folder, folder=True)
        root = runner.dataset_child(app_dir, "data/datasets")
        target = runner.dataset_child(root, relative).resolve()
        if target != root.resolve() and not runner.is_c_drive_path(target):
            return target
    except (OSError, RuntimeError, runner.RuntimeSecurityError):
        pass
    return None


def _validated_dataset(app: Path, dataset: dict) -> dict:
    folder = runner.dataset_relative(str(dataset.get("folder") or ""), folder=True)
    directory = _safe_dataset_dir(app, folder)
    if directory is None:
        raise Fail("runtime.unsafe_path", "Unsafe dataset folder")
    items = []
    for item in dataset.get("items") or []:
        filename = runner.dataset_relative(str(item.get("filename") or ""))
        runner.dataset_child(directory, filename)
        items.append({**item, "filename": filename})
    return {**dataset, "folder": folder, "items": items}


def _validate_user_rel_path(value: str, *, label: str) -> None:
    raw = (value or "").strip()
    if not raw:
        raise Fail("lora.invalid", f"{label} is required")
    if runner.is_c_drive_path(raw):
        raise Fail("runtime.unsafe_path", f"{label} on C: drive (/mnt/c or C:\\) is prohibited")
    if runner.has_parent_traversal(raw):
        raise Fail("runtime.unsafe_path", f"{label} must not contain '..' traversal")


def _path_segments(path: str | Path) -> list[str]:
    s = str(path).replace("\\", "/")
    s = re.sub(r"^[A-Za-z]:/?", "", s)
    return [seg for seg in s.split("/") if seg]


def _norm_cmp(path: str | Path) -> str:
    s = str(path).replace("\\", "/")
    if len(s) > 1 and not re.match(r"^[A-Za-z]:/$", s):
        s = s.rstrip("/")
    return s.lower() if os.name == "nt" else s


def _within(path: str | Path, base: str | Path) -> bool:
    p = _norm_cmp(path)
    b = _norm_cmp(base)
    if p == b:
        return True
    prefix = b if b.endswith("/") else b + "/"
    return p.startswith(prefix)


def _is_bare_or_broad_dir(p: Path) -> bool:
    norm = _norm_cmp(p)
    if norm in ("", "/", "/var/lib/agent-rocko"):
        return True
    if re.match(r"^[a-z]:/?$", norm, re.IGNORECASE) or re.match(r"^/mnt/[a-z]/?$", norm, re.IGNORECASE):
        return True
    segs = [s.lower() for s in _path_segments(p)]
    if segs and segs[-1] in ("agentrocko", "agentrocko_apps"):
        return True
    return False


def _has_denied_model_segment(path: str | Path, base: str | Path | None = None) -> bool:
    segs = _path_segments(path)
    for seg in segs:
        low = seg.lower()
        if low in _DENIED_MODEL_SEGMENTS or low.startswith(".env"):
            return True
    if base is not None and _within(path, base):
        rel_segs = [s.lower() for s in segs[len(_path_segments(base)):]]
        if "agentrocko" in rel_segs or "agentrocko_apps" in rel_segs:
            return True
    elif any(s.lower() in ("agentrocko", "agentrocko_apps") for s in segs):
        return True
    return False


def _has_symlink_in_chain(target: Path, stop_at: Path | None = None) -> bool:
    cur = target
    stop_key = _norm_cmp(stop_at) if stop_at is not None else ""
    visited: set[str] = set()
    while True:
        key = _norm_cmp(cur)
        if key in visited:
            break
        visited.add(key)
        try:
            if cur.is_symlink():
                return True
        except OSError:
            return True
        if stop_key and key == stop_key:
            break
        if cur.parent == cur:
            break
        cur = cur.parent
    return False


def _allowed_model_dirs(app_dir: Path, ctx: dict | None = None) -> list[Path]:
    candidates: list[Path] = [app_dir / "data" / "models"]
    raw_extras: list[str] = []
    if isinstance(ctx, dict):
        ctx_models = ctx.get("models_dir")
        if isinstance(ctx_models, str) and ctx_models.strip():
            raw_extras.append(ctx_models.strip())
    for env_key in ("ROCKO_LORA_MODELS_DIR", "AR_MODEL_ROOT"):
        val = os.environ.get(env_key, "").strip()
        if val:
            raw_extras.append(val)

    for raw in raw_extras:
        if any(ord(c) < 32 or 127 <= ord(c) <= 159 for c in raw):
            continue
        if runner.has_parent_traversal(raw) or runner.is_c_drive_path(raw):
            continue
        slash = raw.replace("\\", "/")
        if slash.startswith("//"):
            continue
        p = Path(os.path.normpath(slash))
        if not p.is_absolute() or _is_bare_or_broad_dir(p):
            continue
        if _has_symlink_in_chain(p, p):
            continue
        resolved = p.resolve(strict=False)
        if runner.is_c_drive_path(resolved) or _is_bare_or_broad_dir(resolved):
            continue
        # An installed app can itself live below AgentRocko_apps.
        segs = [s.lower() for s in _path_segments(resolved)]
        if any(s in _DENIED_MODEL_SEGMENTS or s.startswith(".env") for s in segs):
            continue
        if "agentrocko_apps" in segs and (
            not _within(resolved, app_dir.resolve()) or _has_denied_model_segment(resolved, app_dir.resolve())
        ):
            continue
        candidates.append(p)

    unique: list[Path] = []
    seen: set[str] = set()
    for c in candidates:
        k = _norm_cmp(c)
        if k not in seen:
            seen.add(k)
            unique.append(c)
    return unique


def _resolve_base_model(app_dir: Path, raw_base: str, ctx: dict | None = None) -> tuple[str, str | None]:
    """Validate and confine base_model paths to allowed model dirs while walking all parent segments for symlinks."""
    raw = (raw_base or "").strip()
    if not raw:
        return "", "base_model is required"
    if any(ord(c) < 32 or 127 <= ord(c) <= 159 for c in raw):
        return "", "base_model must not contain control characters"
    slash = raw.replace("\\", "/")
    if slash.startswith("//") or re.match(r"^/cygdrive/[A-Za-z](/|$)", slash, re.IGNORECASE):
        return "", f"Unsafe base_model path rejected: {raw}"
    if runner.is_c_drive_path(raw):
        return "", "base_model on C: drive (/mnt/c or C:\\) is prohibited"
    if runner.has_parent_traversal(raw):
        return "", "base_model must not contain '..' traversal"
    if re.match(r"^[A-Za-z]:(?![/\\])", raw):
        return "", "Drive-relative base_model paths are prohibited"

    allowed_dirs = _allowed_model_dirs(app_dir, ctx)
    app_models = app_dir / "data" / "models"
    p = Path(raw)

    if not p.is_absolute():
        candidate = app_dir / p
        if _has_symlink_in_chain(candidate, app_dir):
            return "", f"Symlinked base_model path rejected: {raw}"
        norm = Path(os.path.normpath(str(candidate)))
        if not _within(norm, app_models):
            return "", "Relative base_model path must reside under data/models/"
        if _has_denied_model_segment(norm, app_models):
            return "", f"Protected path segment rejected in base_model: {raw}"
        resolved = candidate.resolve(strict=False)
        if runner.is_c_drive_path(resolved):
            return "", "base_model resolves to prohibited C: drive path"
        models_res = app_models.resolve(strict=False)
        if not _within(resolved, models_res):
            return "", "Relative base_model path escapes data/models/"
        if _has_denied_model_segment(resolved, models_res):
            return "", f"Protected path segment rejected in base_model: {raw}"
        return str(resolved), None

    norm_abs = Path(os.path.normpath(slash))
    matched_base = None
    for base in allowed_dirs:
        if _within(norm_abs, base):
            matched_base = base
            break
    if matched_base is None:
        return "", f"Absolute base_model path must reside under an allowed models directory: {raw}"
    if _has_denied_model_segment(norm_abs, matched_base):
        return "", f"Protected path segment rejected in base_model: {raw}"
    # Walk every segment from leaf up through the matched base (and above it up to filesystem root)
    # checking parent symlinks; stop above matched_base if matched_base itself is resolved.
    if _has_symlink_in_chain(norm_abs, matched_base):
        return "", f"Symlinked base_model path rejected: {raw}"
    # Also check ancestors of norm_abs between matched_base and filesystem root only when no system link
    resolved = norm_abs.resolve(strict=False)
    base_res = matched_base.resolve(strict=False)
    if runner.is_c_drive_path(resolved):
        return "", "base_model resolves to prohibited C: drive path"
    if not _within(resolved, base_res):
        return "", f"Absolute base_model path escapes allowed models directory: {raw}"
    if _has_denied_model_segment(resolved, base_res):
        return "", f"Protected path segment rejected in base_model: {raw}"
    return str(resolved), None


def _check_plan(app_dir: Path, plan: dict, dataset: dict, available_vram_mb=None, ctx: dict | None = None) -> tuple[list[dict], Path | None, list[str], dict]:
    issues: list[dict] = []
    try:
        estimate = runner.estimate_vram_mb(plan["arch"], plan["resolution"], plan["rank"])
    except ValueError as exc:
        issues.append({"level": "error", "message": str(exc)})
    else:
        if estimate is not None:
            message = f"Estimated VRAM for {plan['arch']}: {estimate} MiB"
            level = "info"
            if available_vram_mb is not None:
                if type(available_vram_mb) is not int or available_vram_mb < 0:
                    raise Fail("lora.invalid", "Invalid available_vram_mb")
                message += f", available: {available_vram_mb} MiB"
                if estimate > available_vram_mb:
                    level = "error"
            issues.append({"level": level, "message": message})
    ds_dir = _safe_dataset_dir(app_dir, dataset["folder"])
    if ds_dir is None or not ds_dir.is_dir():
        issues.append({"level": "error", "message": f"Dataset folder data/datasets/{dataset['folder']} not found"})
    resolved_model, model_err = _resolve_base_model(app_dir, str(plan.get("base_model") or ""), ctx)
    if model_err:
        issues.append({"level": "error", "message": model_err})
    elif resolved_model and not Path(resolved_model).exists():
        issues.append({"level": "warning", "message": f"Local base model not staged yet at {plan.get('base_model')}"})
    if not dataset["items"]:
        issues.append({"level": "error", "message": "Dataset has no image/caption items"})
    stems: set[str] = set()
    for item in dataset["items"]:
        try:
            fn = runner.dataset_relative(str(item["filename"]))
            if ds_dir:
                img_path = runner.dataset_child(ds_dir, fn)
        except runner.RuntimeSecurityError as exc:
            issues.append({"level": "error", "message": str(exc)})
            continue
        st = Path(fn).stem.lower()
        if st in stems:
            issues.append({"level": "warning", "message": f"Duplicate filename stem '{st}' will share one .txt caption"})
        stems.add(st)
        if ds_dir and ds_dir.is_dir() and not img_path.is_file():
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
    _app_dir(ctx)
    with closing(store.connect(ctx["db_path"], True)) as c:
        return {"ok": True, "datasets": store.list_datasets(c)}


def dataset_get(a: dict, ctx: dict) -> dict:
    app = _app_dir(ctx)
    with closing(store.connect(ctx["db_path"], True)) as c:
        dataset = store.get_dataset(c, str(a.get("dataset_id") or ""))
        return {"ok": True, "dataset": _validated_dataset(app, dataset)}


def dataset_save(a: dict, ctx: dict) -> dict:
    _writable(ctx)
    name = str(a.get("name") or "")
    trigger = str(a.get("trigger_word") or "")
    _reject_control_chars(name, "name")
    _reject_control_chars(trigger, "trigger_word")
    if not name.strip():
        raise Fail("lora.invalid", "Dataset name is required")
    _validate_user_rel_path(str(a.get("folder") or ""), label="Dataset folder")
    a = _validated_dataset(_app_dir(ctx), a)
    with closing(store.connect(ctx["db_path"], False)) as c:
        did, rev = store.save_dataset(c, a)
    return {"ok": True, "dataset_id": did, "revision": rev}


def dataset_audit(a: dict, ctx: dict) -> dict:
    app = _app_dir(ctx)
    did = str(a.get("dataset_id") or "")
    _reject_control_chars(did, "dataset_id")
    if not did.strip():
        raise Fail("lora.invalid", "dataset_id is required")
    with closing(store.connect(ctx["db_path"], True)) as c:
        dataset = store.get_dataset(c, did)
    report = audit.audit_dataset(
        app,
        dataset,
        arch=a.get("arch"),
        rank=int(a.get("rank", 16)),
        resolution=int(a.get("resolution", 1024)),
        min_caption_chars=int(a.get("min_caption_chars", audit.DEFAULT_MIN_CAPTION_CHARS)),
    )
    return {"ok": True, **report}


def plan_list(_a: dict, ctx: dict) -> dict:
    _app_dir(ctx)
    with closing(store.connect(ctx["db_path"], True)) as c:
        return {"ok": True, "plans": store.list_plans(c)}


def plan_save(a: dict, ctx: dict) -> dict:
    _writable(ctx)
    app = _app_dir(ctx)
    name = str(a.get("name") or "")
    _reject_control_chars(name, "name")
    if not name.strip():
        raise Fail("lora.invalid", "Plan name is required")
    if a.get("arch") not in runner.SUPPORTED_ARCHS:
        raise Fail("lora.invalid", f"arch must be one of: {', '.join(runner.SUPPORTED_ARCHS)}")
    _validate_user_rel_path(str(a.get("base_model") or ""), label="base_model")
    _, model_err = _resolve_base_model(app, str(a.get("base_model") or ""), ctx)
    if model_err:
        raise Fail("runtime.unsafe_path", model_err)
    with closing(store.connect(ctx["db_path"], False)) as c:
        _validated_dataset(app, store.get_dataset(c, a["dataset_id"]))
        pid, rev = store.save_plan(c, a)
    return {"ok": True, "plan_id": pid, "revision": rev}


def preflight(a: dict, ctx: dict) -> dict:
    app = _app_dir(ctx)
    with closing(store.connect(ctx["db_path"], True)) as c:
        plan = store.get_plan(c, str(a.get("plan_id") or ""))
        ds = store.get_dataset(c, plan["dataset_id"])
    issues, _, _, install_status = _check_plan(app, plan, ds, ctx.get("available_vram_mb"), ctx)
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
        issues, ds_dir, missing, _ = _check_plan(app, plan, ds, ctx.get("available_vram_mb"), ctx)
        if missing:
            raise Fail("runtime.missing", "ai-toolkit runtime missing: " + ", ".join(missing))
        errs = [i["message"] for i in issues if i["level"] == "error"]
        if errs or ds_dir is None:
            raise Fail("lora.not_ready", errs[0] if errs else "Dataset folder invalid")
        ds = _validated_dataset(app, ds)
        rid = store.new_run(c, plan["id"], pid=runner.os.getpid())
        prog = ctx.get("report_progress") or (lambda _p, _m: None)
        resolved_model, model_err = _resolve_base_model(app, str(plan.get("base_model") or ""), ctx)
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
    _app_dir(ctx)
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
        dataset_audit,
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
        payload = {} if arguments is None else arguments
        _check_schema(payload, _input_schemas()[tool])
        return fn(payload, context)
    except Fail as exc:
        return {"ok": False, "error": {"code": exc.code, "message": exc.message, **exc.extra}}
    except runner.RuntimeBusyError as exc:
        return {"ok": False, "error": {"code": "runtime.busy", "message": str(exc), "status": 409}}
    except runner.RuntimeSecurityError as exc:
        return {"ok": False, "error": {"code": "runtime.unsafe_path", "message": str(exc), "status": 400}}
    except Exception as exc:
        return {"ok": False, "error": {"code": "lora.internal", "message": f"{type(exc).__name__}: {str(exc)[:260]}"}}
