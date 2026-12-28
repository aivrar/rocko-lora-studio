"""SQLite store for rocko-lora-studio datasets, training plans, and run history."""
from __future__ import annotations

import hashlib
import json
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
    created_at INTEGER NOT NULL
);
"""


class Fail(RuntimeError):
    def __init__(self, code: str, message: str, **extra):
        super().__init__(message)
        self.code = code
        self.message = message
        self.extra = extra


def connect(db_path: str, read_only: bool = False) -> sqlite3.Connection:
    con = sqlite3.connect(str(db_path), timeout=5.0)
    con.row_factory = sqlite3.Row
    if not read_only:
        con.execute("PRAGMA journal_mode=WAL")
        con.executescript(SCHEMA_SQL)
    else:
        if not con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='lora_datasets'").fetchone():
            con.executescript(SCHEMA_SQL)
    return con


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def list_datasets(con: sqlite3.Connection) -> list[dict]:
    rows = con.execute(
        "SELECT id, name, trigger_word, items_json, revision FROM lora_datasets ORDER BY updated_at_ns DESC LIMIT 100"
    ).fetchall()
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
    r = con.execute("SELECT * FROM lora_datasets WHERE id=?", (did,)).fetchone()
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
    """Bump host app_state revision/timestamp if present so the Canvas refreshes cleanly."""
    try:
        has_table = con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='app_state'"
        ).fetchone()
        if has_table:
            cols = {r[1] for r in con.execute("PRAGMA table_info(app_state)").fetchall()}
            now_s = int(time.time())
            if "revision" in cols and "updated_at" in cols:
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
            if exp is not None and cur != exp:
                raise Fail("lora.revision_conflict", f"Expected rev {exp}, current is {cur}", current_revision=cur)
            rev = cur + 1
            con.execute(
                "UPDATE lora_datasets SET name=?, trigger_word=?, folder=?, items_json=?, revision=?, updated_at_ns=? WHERE id=?",
                (a["name"].strip(), a["trigger_word"].strip(), a["folder"].strip(), encoded, rev, now, did),
            )
        else:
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
    rows = con.execute("SELECT * FROM lora_plans ORDER BY updated_at_ns DESC LIMIT 100").fetchall()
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
    r = con.execute("SELECT * FROM lora_plans WHERE id=?", (pid,)).fetchone()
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
            if exp is not None and cur != exp:
                raise Fail("lora.revision_conflict", f"Expected rev {exp}, current is {cur}", current_revision=cur)
            rev = cur + 1
            con.execute(
                "UPDATE lora_plans SET name=?, dataset_id=?, arch=?, base_model=?, rank=?, steps=?, learning_rate=?, resolution=?, revision=?, updated_at_ns=? WHERE id=?",
                (a["name"].strip(), a["dataset_id"], a["arch"], a["base_model"].strip(), a["rank"], a["steps"], a["learning_rate"], a["resolution"], rev, now, pid),
            )
        else:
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


def new_run(con: sqlite3.Connection, plan_id: str) -> str:
    rid = "run-" + uuid.uuid4().hex[:10]
    con.execute(
        "INSERT INTO lora_runs (id, plan_id, status, relative_path, sha256, created_at) VALUES (?,?,?,?,?,?)",
        (rid, plan_id, "running", "", "", int(time.time())),
    )
    con.commit()
    return rid


def finish_run(con: sqlite3.Connection, rid: str, ok: bool, rel: str = "", sha: str = "") -> None:
    con.execute(
        "UPDATE lora_runs SET status=?, relative_path=?, sha256=? WHERE id=?",
        ("completed" if ok else "failed", rel, sha, rid),
    )
    con.commit()


def list_runs(con: sqlite3.Connection) -> list[dict]:
    rows = con.execute("SELECT * FROM lora_runs ORDER BY created_at DESC LIMIT 80").fetchall()
    return [dict(r) for r in rows]


def active_run_ids(con: sqlite3.Connection) -> list[str]:
    rows = con.execute("SELECT id FROM lora_runs WHERE status = 'running' ORDER BY created_at DESC LIMIT 20").fetchall()
    return [str(r["id"]) for r in rows]
