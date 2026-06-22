"""SQLite data layer for the consultant brain — user-scoped (production-oriented).

Every record belongs to a user (uid). Conversations, messages, generated
documents and email drafts are all scoped to the uid so that different accounts
have isolated data and a returning user's history can be restored on login.

Swap SQLite for Postgres later by reimplementing this module's functions; callers
only depend on these helpers, not on the storage engine.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

_DB_PATH = Path(__file__).parent / "data" / "brain.db"
_lock = threading.Lock()
_conn: sqlite3.Connection | None = None

ANON_UID = "anon"


def init() -> None:
    global _conn
    if _conn is not None:
        return
    _DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    _conn = sqlite3.connect(str(_DB_PATH), check_same_thread=False)
    _conn.row_factory = sqlite3.Row
    _conn.execute("PRAGMA journal_mode=WAL")
    _conn.execute("PRAGMA foreign_keys=ON")
    _conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS users (
            uid TEXT PRIMARY KEY,
            name TEXT,
            created REAL
        );
        CREATE TABLE IF NOT EXISTS conversations (
            conv_id TEXT PRIMARY KEY,
            uid TEXT,
            role TEXT,
            introduced TEXT,
            title TEXT,
            created REAL,
            updated REAL
        );
        CREATE INDEX IF NOT EXISTS idx_conv_uid ON conversations(uid, updated DESC);
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conv_id TEXT,
            uid TEXT,
            role TEXT,
            content TEXT,
            theme_id TEXT,
            ts REAL
        );
        CREATE INDEX IF NOT EXISTS idx_msg_conv ON messages(conv_id, id);
        CREATE TABLE IF NOT EXISTS themes (
            theme_id TEXT PRIMARY KEY,
            conv_id TEXT,
            uid TEXT,
            domain TEXT,
            label TEXT,
            kind TEXT,
            keywords TEXT,
            msg_count INTEGER,
            created REAL,
            updated REAL
        );
        CREATE INDEX IF NOT EXISTS idx_theme_conv ON themes(conv_id, updated DESC);
        CREATE TABLE IF NOT EXISTS documents (
            job_id TEXT PRIMARY KEY,
            uid TEXT,
            conv_id TEXT,
            doc_type TEXT,
            status TEXT,
            pdf TEXT,
            error TEXT,
            created REAL
        );
        CREATE INDEX IF NOT EXISTS idx_doc_uid ON documents(uid, created DESC);
        CREATE TABLE IF NOT EXISTS emails (
            job_id TEXT PRIMARY KEY,
            uid TEXT,
            conv_id TEXT,
            status TEXT,
            to_addr TEXT,
            subject TEXT,
            body TEXT,
            error TEXT,
            created REAL
        );
        CREATE INDEX IF NOT EXISTS idx_email_uid ON emails(uid, created DESC);
        """
    )
    # Migrate older DBs that predate per-message theme tagging / the theme domain.
    msg_cols = {r["name"] for r in _conn.execute("PRAGMA table_info(messages)")}
    if "theme_id" not in msg_cols:
        _conn.execute("ALTER TABLE messages ADD COLUMN theme_id TEXT")
    theme_cols = {r["name"] for r in _conn.execute("PRAGMA table_info(themes)")}
    if "domain" not in theme_cols:
        _conn.execute("ALTER TABLE themes ADD COLUMN domain TEXT")
    _conn.commit()


def _c() -> sqlite3.Connection:
    init()
    assert _conn is not None
    return _conn


# ---------------------------------------------------------------- users / convos

def ensure_user(uid: str, name: str | None = None) -> None:
    with _lock:
        _c().execute(
            "INSERT INTO users(uid, name, created) VALUES(?,?,?) "
            "ON CONFLICT(uid) DO UPDATE SET name=COALESCE(excluded.name, users.name)",
            (uid, name, time.time()),
        )
        _c().commit()


def save_conv(conv_id: str, uid: str, role: str | None, introduced_roles: list[str],
              title: str | None = None) -> None:
    with _lock:
        _c().execute(
            "INSERT INTO conversations(conv_id, uid, role, introduced, title, created, updated) "
            "VALUES(?,?,?,?,?,?,?) "
            "ON CONFLICT(conv_id) DO UPDATE SET uid=excluded.uid, role=excluded.role, "
            "introduced=excluded.introduced, "
            "title=COALESCE(conversations.title, excluded.title), updated=excluded.updated",
            (conv_id, uid, role, json.dumps(introduced_roles), title, time.time(), time.time()),
        )
        _c().commit()


def set_conv_title(conv_id: str, title: str) -> None:
    with _lock:
        _c().execute(
            "UPDATE conversations SET title=? WHERE conv_id=? AND (title IS NULL OR title='')",
            (title[:80], conv_id),
        )
        _c().commit()


def update_conv_title(conv_id: str, title: str) -> None:
    """Override the title unconditionally (used by the LLM auto-titler, which replaces
    the raw first-message placeholder with a concise generated title)."""
    with _lock:
        _c().execute(
            "UPDATE conversations SET title=? WHERE conv_id=?",
            (title[:80], conv_id),
        )
        _c().commit()


def add_message(conv_id: str, uid: str, role: str, content: str,
                theme_id: str | None = None) -> None:
    with _lock:
        _c().execute(
            "INSERT INTO messages(conv_id, uid, role, content, theme_id, ts) VALUES(?,?,?,?,?,?)",
            (conv_id, uid, role, content, theme_id, time.time()),
        )
        _c().commit()


def list_conversations(uid: str, limit: int = 50) -> list[dict]:
    rows = _c().execute(
        "SELECT conv_id, role, title, updated FROM conversations WHERE uid=? "
        "ORDER BY updated DESC LIMIT ?",
        (uid, limit),
    ).fetchall()
    return [dict(r) for r in rows]


def get_messages(conv_id: str, limit: int = 500) -> list[dict]:
    rows = _c().execute(
        "SELECT role, content, theme_id, ts FROM messages WHERE conv_id=? ORDER BY id LIMIT ?",
        (conv_id, limit),
    ).fetchall()
    return [dict(r) for r in rows]


def conv_uid(conv_id: str) -> str | None:
    row = _c().execute("SELECT uid FROM conversations WHERE conv_id=?", (conv_id,)).fetchone()
    return row["uid"] if row else None


# ----------------------------------------------------------------------- themes

def save_theme(theme_id: str, conv_id: str, uid: str, domain: str, label: str, kind: str,
               keywords: list[str], msg_count: int) -> None:
    """Insert a new theme or bump an existing one's domain/label/keywords/count."""
    now = time.time()
    with _lock:
        _c().execute(
            "INSERT INTO themes(theme_id, conv_id, uid, domain, label, kind, keywords, msg_count, "
            "created, updated) VALUES(?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(theme_id) DO UPDATE SET domain=excluded.domain, label=excluded.label, "
            "kind=excluded.kind, keywords=excluded.keywords, msg_count=excluded.msg_count, "
            "updated=excluded.updated",
            (theme_id, conv_id, uid, domain, label, kind,
             json.dumps(keywords, ensure_ascii=False), msg_count, now, now),
        )
        _c().commit()


def list_themes(conv_id: str) -> list[dict]:
    rows = _c().execute(
        "SELECT theme_id, domain, label, kind, keywords, msg_count, updated FROM themes "
        "WHERE conv_id=? ORDER BY updated DESC",
        (conv_id,),
    ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["keywords"] = json.loads(d["keywords"]) if d.get("keywords") else []
        out.append(d)
    return out


# ----------------------------------------------------------------- docs / emails

def save_doc_job(job_id: str, uid: str, conv_id: str, doc_type: str, data: dict) -> None:
    with _lock:
        _c().execute(
            "INSERT INTO documents(job_id, uid, conv_id, doc_type, status, pdf, error, created) "
            "VALUES(?,?,?,?,?,?,?,?) "
            "ON CONFLICT(job_id) DO UPDATE SET status=excluded.status, pdf=excluded.pdf, "
            "error=excluded.error",
            (job_id, uid, conv_id, doc_type, data.get("status"), data.get("pdf"),
             data.get("error"), time.time()),
        )
        _c().commit()


def save_email_job(job_id: str, uid: str, conv_id: str, data: dict) -> None:
    with _lock:
        _c().execute(
            "INSERT INTO emails(job_id, uid, conv_id, status, to_addr, subject, body, error, created) "
            "VALUES(?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(job_id) DO UPDATE SET status=excluded.status, to_addr=excluded.to_addr, "
            "subject=excluded.subject, body=excluded.body, error=excluded.error",
            (job_id, uid, conv_id, data.get("status"), data.get("to"), data.get("subject"),
             data.get("body"), data.get("error"), time.time()),
        )
        _c().commit()


def doc_owner(job_id: str) -> str | None:
    row = _c().execute("SELECT uid FROM documents WHERE job_id=?", (job_id,)).fetchone()
    return row["uid"] if row else None


def email_owner(job_id: str) -> str | None:
    row = _c().execute("SELECT uid FROM emails WHERE job_id=?", (job_id,)).fetchone()
    return row["uid"] if row else None


def list_documents(uid: str, limit: int = 50) -> list[dict]:
    rows = _c().execute(
        "SELECT job_id, conv_id, doc_type, status, created FROM documents "
        "WHERE uid=? AND status='done' ORDER BY created DESC LIMIT ?",
        (uid, limit),
    ).fetchall()
    return [dict(r) for r in rows]


# ----------------------------------------------------------------- startup cache

def load_all(with_messages: bool = True) -> tuple[dict[str, str], dict[str, str],
                        set[tuple[str, str]], dict[str, list[dict]], dict[str, dict],
                        dict[str, list[dict]]]:
    """Restore in-memory caches:
    (conv_role, conv_uid, introduced, memory, doc_jobs, themes).

    Pass with_messages=False to skip loading every message into RAM at startup; the
    caller then hydrates a conversation's recent messages lazily on first access. The
    per-message scan is the one query that does not scale to a large production DB."""
    conv_role: dict[str, str] = {}
    conv_uid_map: dict[str, str] = {}
    introduced: set[tuple[str, str]] = set()
    memory: dict[str, list[dict]] = {}
    doc_jobs: dict[str, dict] = {}
    themes: dict[str, list[dict]] = {}
    with _lock:
        for r in _c().execute("SELECT conv_id, uid, role, introduced FROM conversations"):
            if r["role"]:
                conv_role[r["conv_id"]] = r["role"]
            if r["uid"]:
                conv_uid_map[r["conv_id"]] = r["uid"]
            for role in (json.loads(r["introduced"]) if r["introduced"] else []):
                introduced.add((r["conv_id"], role))
        if with_messages:
            for r in _c().execute("SELECT conv_id, role, content, theme_id FROM messages ORDER BY id"):
                memory.setdefault(r["conv_id"], []).append(
                    {"role": r["role"], "content": r["content"], "theme_id": r["theme_id"]})
        for r in _c().execute("SELECT job_id, status, pdf, error FROM documents"):
            doc_jobs[r["job_id"]] = {"status": r["status"], "pdf": r["pdf"], "error": r["error"]}
        for r in _c().execute(
            "SELECT theme_id, conv_id, domain, label, kind, keywords, msg_count FROM themes "
            "ORDER BY updated"
        ):
            themes.setdefault(r["conv_id"], []).append({
                "theme_id": r["theme_id"], "domain": r["domain"] or "",
                "label": r["label"], "kind": r["kind"],
                "keywords": json.loads(r["keywords"]) if r["keywords"] else [],
                "msg_count": r["msg_count"] or 0,
            })
    return conv_role, conv_uid_map, introduced, memory, doc_jobs, themes
