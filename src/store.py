"""SQLite store for rocko-lora-studio datasets, training plans, and run history."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time
import uuid

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS lora_datasets (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    trigger_word TEXT NOT NULL,
    folder TEXT NOT NULL,
    items_json TEXT NOT NULL,
    revision INTEGER NOT NULL DEFAULT 1,
    updated_at_ns INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS lora_plans (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    arch TEXT NOT NULL,
    base_model TEXT NOT NULL,
    rank INTEGER NOT NULL,
    steps INTEGER NOT NULL,
    learning_rate REAL NOT NULL,
    resolution INTEGER NOT NULL,
    revision INTEGER NOT NULL DEFAULT 1,
    updated_at_ns INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS lora_runs (
    id TEXT PRIMARY KEY,
    plan_id TEXT NOT NULL,
    status TEXT NOT NULL,
    relative_path TEXT NOT NULL DEFAULT '',
    sha256 TEXT NOT NULL DEFAULT '',
    created_at INTEGER NOT NULL,
    pid INTEGER NOT NULL DEFAULT 0
);
"""


class Fail(RuntimeError):
    def __init__(self, code: str, message: str, **extra):
        super().__init__(message)
        self.code = code
        self.message = message
        self.extra = extra


def connect(db_path: str, read_only: bool = False) -> sqlite3.Connection:
    path = Path(str(db_path))
    if read_only:
        if not path.is_file():
            con = sqlite3.connect(":memory:")
            con.row_factory = sqlite3.Row
            con.executescript(SCHEMA_SQL)
            con.execute("PRAGMA query_only=ON")
            return con
        uri = path.resolve().as_uri() + "?mode=ro"
        con = sqlite3.connect(uri, uri=True, timeout=30.0)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA busy_timeout=30000")
        con.execute("PRAGMA query_only=ON")
        return con
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path), timeout=30.0)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA busy_timeout=30000")
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(SCHEMA_SQL)
    cols = {r[1] for r in con.execute("PRAGMA table_info(lora_runs)").fetchall()}
    if "pid" not in cols:
        con.execute("ALTER TABLE lora_runs ADD COLUMN pid INTEGER NOT NULL DEFAULT 0")
    return con


def _is_missing_table(exc: sqlite3.OperationalError) -> bool:
    return "no such table" in str(exc).lower()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
        fadvise = getattr(os, "posix_fadvise", None)
        dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
        if fadvise is not None and dontneed is not None:
            try:
                if os.fstat(fh.fileno()).st_size >= (4 << 20):
                    fadvise(fh.fileno(), 0, 0, dontneed)
            except (OSError, ValueError):
                pass
    return h.hexdigest()


def list_datasets(con: sqlite3.Connection) -> list[dict]:
    try:
        rows = con.execute(
            "SELECT id, name, trigger_word, items_json, revision FROM lora_datasets ORDER BY updated_at_ns DESC LIMIT 100"
        ).fetchall()
    except sqlite3.OperationalError as exc:
        if _is_missing_table(exc):
            return []
        raise
    return [
        {
            "id": r["id"],
            "name": r["name"],
            "trigger_word": r["trigger_word"],
            "item_count": len(json.loads(r["items_json"])),
            "revision": int(r["revision"]),
        }
        for r in rows
    ]


def get_dataset(con: sqlite3.Connection, did: str) -> dict:
    try:
        r = con.execute("SELECT * FROM lora_datasets WHERE id=?", (did,)).fetchone()
    except sqlite3.OperationalError as exc:
        if _is_missing_table(exc):
            raise Fail("lora.not_found", f"Dataset {did!r} not found") from exc
        raise
    if r is None:
        raise Fail("lora.not_found", f"Dataset {did!r} not found")
    return {
        "id": r["id"],
        "name": r["name"],
        "trigger_word": r["trigger_word"],
        "folder": r["folder"],
        "revision": int(r["revision"]),
        "items": json.loads(r["items_json"]),
    }


def _touch_app_state(con: sqlite3.Connection) -> None:
    """Bump host app_state state_revision/updated_at_ns if present so the Canvas refreshes cleanly."""
    try:
        has_table = con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='app_state'"
        ).fetchone()
        if has_table:
            cols = {r[1] for r in con.execute("PRAGMA table_info(app_state)").fetchall()}
            now_ns = time.time_ns()
            now_s = int(now_ns // 1_000_000_000)
            if "state_revision" in cols and "updated_at_ns" in cols:
                con.execute("UPDATE app_state SET state_revision = state_revision + 1, updated_at_ns = ?", (now_ns,))
            elif "state_revision" in cols:
                con.execute("UPDATE app_state SET state_revision = state_revision + 1")
            elif "revision" in cols and "updated_at" in cols:
                con.execute("UPDATE app_state SET revision = revision + 1, updated_at = ?", (now_s,))
            elif "revision" in cols:
                con.execute("UPDATE app_state SET revision = revision + 1")
    except sqlite3.Error:
        pass


def save_dataset(con: sqlite3.Connection, a: dict) -> tuple[str, int]:
    did = a.get("dataset_id")
    exp = a.get("expected_revision")
    encoded = json.dumps(a["items"], separators=(",", ":"))
    if len(encoded.encode("utf-8")) > 28_000:
        raise Fail("lora.too_large", "Serialized dataset items exceed 28 KB limit")
    now = time.time_ns()
    con.execute("BEGIN IMMEDIATE")
    try:
        if did:
            row = con.execute("SELECT revision FROM lora_datasets WHERE id=?", (did,)).fetchone()
            if row is None:
                raise Fail("lora.not_found", f"Dataset {did!r} not found")
            cur = int(row["revision"])
            if exp is None or cur != exp:
                raise Fail(
                    "lora.revision_conflict",
                    f"Expected rev {exp!r}, current is {cur}",
                    status=409,
                    current_revision=cur,
                )
            rev = cur + 1
            con.execute(
                "UPDATE lora_datasets SET name=?, trigger_word=?, folder=?, items_json=?, revision=?, updated_at_ns=? WHERE id=?",
                (a["name"].strip(), a["trigger_word"].strip(), a["folder"].strip(), encoded, rev, now, did),
            )
        else:
            if exp not in (None, 0):
                raise Fail("lora.revision_conflict", f"Expected rev {exp!r} on new dataset", status=409, current_revision=0)
            did = "ds-" + uuid.uuid4().hex[:10]
            rev = 1
            con.execute(
                "INSERT INTO lora_datasets VALUES (?,?,?,?,?,?,?)",
                (did, a["name"].strip(), a["trigger_word"].strip(), a["folder"].strip(), encoded, rev, now),
            )
        _touch_app_state(con)
        con.commit()
    except BaseException:
        if con.in_transaction:
            con.rollback()
        raise
    return did, rev


def list_plans(con: sqlite3.Connection) -> list[dict]:
    try:
        rows = con.execute("SELECT * FROM lora_plans ORDER BY updated_at_ns DESC LIMIT 100").fetchall()
    except sqlite3.OperationalError as exc:
        if _is_missing_table(exc):
            return []
        raise
    return [
        {
            "id": r["id"],
            "name": r["name"],
            "dataset_id": r["dataset_id"],
            "arch": r["arch"],
            "base_model": r["base_model"],
            "rank": int(r["rank"]),
            "steps": int(r["steps"]),
            "learning_rate": float(r["learning_rate"]),
            "resolution": int(r["resolution"]),
            "revision": int(r["revision"]),
        }
        for r in rows
    ]


def get_plan(con: sqlite3.Connection, pid: str) -> dict:
    try:
        r = con.execute("SELECT * FROM lora_plans WHERE id=?", (pid,)).fetchone()
    except sqlite3.OperationalError as exc:
        if _is_missing_table(exc):
            raise Fail("lora.not_found", f"Plan {pid!r} not found") from exc
        raise
    if r is None:
        raise Fail("lora.not_found", f"Plan {pid!r} not found")
    return dict(r)


def save_plan(con: sqlite3.Connection, a: dict) -> tuple[str, int]:
    pid = a.get("plan_id")
    exp = a.get("expected_revision")
    now = time.time_ns()
    con.execute("BEGIN IMMEDIATE")
    try:
        get_dataset(con, a["dataset_id"])
        if pid:
            row = con.execute("SELECT revision FROM lora_plans WHERE id=?", (pid,)).fetchone()
            if row is None:
                raise Fail("lora.not_found", f"Plan {pid!r} not found")
            cur = int(row["revision"])
            if exp is None or cur != exp:
                raise Fail(
                    "lora.revision_conflict",
                    f"Expected rev {exp!r}, current is {cur}",
                    status=409,
                    current_revision=cur,
                )
            rev = cur + 1
            con.execute(
                "UPDATE lora_plans SET name=?, dataset_id=?, arch=?, base_model=?, rank=?, steps=?, learning_rate=?, resolution=?, revision=?, updated_at_ns=? WHERE id=?",
                (a["name"].strip(), a["dataset_id"], a["arch"], a["base_model"].strip(), a["rank"], a["steps"], a["learning_rate"], a["resolution"], rev, now, pid),
            )
        else:
            if exp not in (None, 0):
                raise Fail("lora.revision_conflict", f"Expected rev {exp!r} on new plan", status=409, current_revision=0)
            pid = "plan-" + uuid.uuid4().hex[:10]
            rev = 1
            con.execute(
                "INSERT INTO lora_plans VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (pid, a["name"].strip(), a["dataset_id"], a["arch"], a["base_model"].strip(), a["rank"], a["steps"], a["learning_rate"], a["resolution"], rev, now),
            )
        _touch_app_state(con)
        con.commit()
    except BaseException:
        if con.in_transaction:
            con.rollback()
        raise
    return pid, rev


def new_run(con: sqlite3.Connection, plan_id: str, *, pid: int = 0) -> str:
    rid = "run-" + uuid.uuid4().hex[:10]
    cols = {r[1] for r in con.execute("PRAGMA table_info(lora_runs)").fetchall()}
    if "pid" in cols:
        con.execute(
            "INSERT INTO lora_runs (id, plan_id, status, relative_path, sha256, created_at, pid) VALUES (?,?,?,?,?,?,?)",
            (rid, plan_id, "running", "", "", int(time.time()), int(pid)),
        )
    else:
        con.execute(
            "INSERT INTO lora_runs (id, plan_id, status, relative_path, sha256, created_at) VALUES (?,?,?,?,?,?)",
            (rid, plan_id, "running", "", "", int(time.time())),
        )
    _touch_app_state(con)
    con.commit()
    return rid


def finish_run(con: sqlite3.Connection, rid: str, ok: bool, rel: str = "", sha: str = "") -> None:
    con.execute(
        "UPDATE lora_runs SET status=?, relative_path=?, sha256=? WHERE id=?",
        ("completed" if ok else "failed", rel, sha, rid),
    )
    _touch_app_state(con)
    con.commit()


def reconcile_stale_runs(con: sqlite3.Connection, is_pid_alive_fn, *, stale_after_s: int = 86400) -> list[str]:
    """Mark orphaned 'running' runs with dead recorded PIDs (or >24h untracked rows) as 'failed'."""
    cols = {r[1] for r in con.execute("PRAGMA table_info(lora_runs)").fetchall()}
    has_pid = "pid" in cols
    sel = "SELECT id, created_at, pid FROM lora_runs WHERE status = 'running'" if has_pid else "SELECT id, created_at, 0 AS pid FROM lora_runs WHERE status = 'running'"
    rows = con.execute(sel).fetchall()
    now = int(time.time())
    reaped: list[str] = []
    for r in rows:
        pid = int(r["pid"] or 0)
        created = int(r["created_at"] or 0)
        if (pid > 0 and not is_pid_alive_fn(pid)) or (pid == 0 and created > 0 and (now - created) > stale_after_s):
            reaped.append(str(r["id"]))
    if reaped:
        for rid in reaped:
            con.execute("UPDATE lora_runs SET status = 'failed' WHERE id = ? AND status = 'running'", (rid,))
        _touch_app_state(con)
        con.commit()
    return reaped


def list_runs(con: sqlite3.Connection) -> list[dict]:
    try:
        rows = con.execute("SELECT id, plan_id, status, relative_path, sha256, created_at FROM lora_runs ORDER BY created_at DESC LIMIT 80").fetchall()
    except sqlite3.OperationalError as exc:
        if _is_missing_table(exc):
            return []
        raise
    return [dict(r) for r in rows]


def active_run_ids(con: sqlite3.Connection) -> list[str]:
    try:
        rows = con.execute("SELECT id FROM lora_runs WHERE status = 'running' ORDER BY created_at DESC LIMIT 20").fetchall()
    except sqlite3.OperationalError as exc:
        if _is_missing_table(exc):
            return []
        raise
    return [str(r["id"]) for r in rows]
