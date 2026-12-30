"""The approval queue. The agent can only add to it; a person approves or rejects. Nothing is sent anywhere."""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from contextvars import ContextVar
from datetime import datetime, timezone

from . import sources


OWNER = ContextVar("owner", default="local")  # on the website, each visitor has a private queue


def _db():
    sources.DATA.mkdir(exist_ok=True)
    c = sqlite3.connect(sources.DATA / "queue.db")
    c.row_factory = sqlite3.Row
    c.execute("""CREATE TABLE IF NOT EXISTS queue (
        n INTEGER PRIMARY KEY, created TEXT, kind TEXT, brand TEXT, title TEXT, body TEXT,
        review_ids TEXT, severity TEXT, status TEXT DEFAULT 'pending', decided TEXT, owner TEXT)""")
    c.execute("CREATE TABLE IF NOT EXISTS agent_runs (day TEXT, owner TEXT)")
    return c


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def add(kind: str, brand: str, title: str, body: str, review_ids: list[str], severity: str = "") -> int:
    with closing(_db()) as c, c:
        return c.execute(
            "INSERT INTO queue (created, kind, brand, title, body, review_ids, severity, owner) VALUES (?,?,?,?,?,?,?,?)",
            (_now(), kind, brand, title, body, json.dumps(review_ids), severity, OWNER.get())).lastrowid


def items(status: str | None = None) -> list[dict]:
    q = "SELECT * FROM queue WHERE owner = ?" + (" AND status = ?" if status else "") + " ORDER BY n DESC"
    with closing(_db()) as c:
        rows = [dict(r) for r in c.execute(q, (OWNER.get(), status) if status else (OWNER.get(),))]
    for r in rows:
        r["review_ids"] = json.loads(r["review_ids"])
    return rows


def decide(n: int, status: str, body: str | None = None) -> None:
    if status not in ("approved", "rejected"):
        raise ValueError(status)
    with closing(_db()) as c, c:
        c.execute("UPDATE queue SET status = ?, decided = ?, body = COALESCE(?, body) "
                  "WHERE n = ? AND owner = ?",
                  (status, _now(), body, n, OWNER.get()))


def claim_run(per_visitor: int = 3, per_day: int = 25) -> str | None:
    """Count one agent run. Returns a reason if the website's shared model key has been used enough today."""
    day = _now()[:10]
    with closing(_db()) as c, c:
        total = c.execute("SELECT COUNT(*) FROM agent_runs WHERE day = ?", (day,)).fetchone()[0]
        mine = c.execute("SELECT COUNT(*) FROM agent_runs WHERE day = ? AND owner = ?", (day, OWNER.get())).fetchone()[0]
        if mine >= per_visitor:
            return f"You have used your {per_visitor} agent runs for today."
        if total >= per_day:
            return "The agent has reached its limit for today. Please try tomorrow."
        c.execute("INSERT INTO agent_runs VALUES (?, ?)", (day, OWNER.get()))
    return None
