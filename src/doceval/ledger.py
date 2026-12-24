"""SQLite outbox and a separately committed, idempotent ERP simulator."""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from .review import canonical, corpus, route

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
 id TEXT PRIMARY KEY, payload TEXT NOT NULL, reasons TEXT NOT NULL,
 state TEXT NOT NULL CHECK(state IN ('review','ready','sending','posted','rejected','dead')),
 version INTEGER NOT NULL DEFAULT 1, tries INTEGER NOT NULL DEFAULT 0,
 token TEXT, expires REAL, ref TEXT
);
CREATE TABLE IF NOT EXISTS history (
 seq INTEGER PRIMARY KEY, id TEXT NOT NULL REFERENCES jobs(id), action TEXT NOT NULL,
 ts REAL NOT NULL, version INTEGER NOT NULL, UNIQUE(id,version)
);
"""
SINK = """CREATE TABLE IF NOT EXISTS receipts (
 id TEXT PRIMARY KEY, payload TEXT NOT NULL, ref TEXT UNIQUE NOT NULL
);"""


class Conflict(Exception):
    """The request cannot safely change this state."""


@contextmanager
def tx(path):
    conn = sqlite3.connect(path, timeout=8, isolation_level=None)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("BEGIN IMMEDIATE")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def log(conn, key, action, now):
    conn.execute("INSERT INTO history(id,action,ts,version) SELECT id,?,?,version FROM jobs WHERE id=?",
                 (action, now, key))


class Ledger:
    MAX_TRIES = 3

    def __init__(self, directory, clock=time.time):
        base = Path(directory)
        base.mkdir(parents=True, exist_ok=True)
        self.db = base / "outbox.sqlite3"
        self.sink = base / "simulator.sqlite3"
        self.clock = clock
        for path, schema in [(self.db, SCHEMA), (self.sink, SINK)]:
            with tx(path) as conn:
                conn.executescript(schema)

    def import_archive(self):
        docs, lookup = corpus()
        rows = []
        for doc in docs:
            key = doc["doc_id"]
            decision = route(doc["text"], lambda m: lookup[key, m], "selective")
            # No tax or banking identifiers are stored in the mock receipt.
            rec = decision.record
            fields = ("doc_type", "doc_number", "issue_date", "due_date", "currency",
                      "base_imponible", "iva_eur", "irpf_eur", "total_eur", "po_number")
            packet = {f: canonical(f, rec.get(f)) for f in fields}
            rows.append((key, packet, decision.reasons))
        return self.enqueue(rows)

    def enqueue(self, rows):
        added = 0
        with tx(self.db) as c:
            for key, packet, reasons in rows:
                payload = json.dumps(packet, sort_keys=True, allow_nan=False)
                flags = json.dumps(reasons)
                prev = c.execute("SELECT payload,reasons FROM jobs WHERE id=?", (key,)).fetchone()
                if prev:
                    if (payload, flags) != tuple(prev):
                        raise Conflict("Source ID reused with different content")
                    continue
                status = "review" if reasons else "ready"
                c.execute("INSERT INTO jobs(id,payload,reasons,state) VALUES (?,?,?,?)",
                          (key, payload, flags, status))
                log(c, key, status, self.clock())
                added += 1
        return added

    def review(self, key, version, approve):
        with tx(self.db) as c:
            row = c.execute("SELECT * FROM jobs WHERE id=?", (key,)).fetchone()
            if not row or row["state"] != "review" or row["version"] != version:
                raise Conflict("Stale review or unknown job")
            if approve and json.loads(row["reasons"]) != ["source:supplier_name"]:
                raise Conflict("Hard failures require a corrected source")
            state = "ready" if approve else "rejected"
            c.execute("UPDATE jobs SET state=?,version=version+1 WHERE id=?", (state, key))
            log(c, key, "approved" if approve else "rejected", self.clock())

    def claim(self, lease=20):
        if lease <= 0:
            raise ValueError("Lease must be positive")
        with tx(self.db) as c:
            now = self.clock()
            # Exhausted leases may have an external receipt. Never assume a rollback.
            while True:
                row = c.execute("""SELECT * FROM jobs WHERE state='ready'
                        OR (state='sending' AND expires<=?) ORDER BY id LIMIT 1""", (now,)).fetchone()
                if not row:
                    return None
                if row["tries"] < self.MAX_TRIES:
                    break
                self._finish(c, row["id"], "dead", "needs_reconciliation")
            key, token = row["id"], uuid.uuid4().hex
            c.execute("""UPDATE jobs SET state='sending',token=?,expires=?,tries=tries+1,
                         version=version+1 WHERE id=?""", (token, now + lease, key))
            log(c, key, "claimed", now)
            return key, row["payload"], token

    def send(self, key, payload):
        # Independent transaction. A lost acknowledgement must not cause another side effect.
        with tx(self.sink) as c:
            c.execute("INSERT OR IGNORE INTO receipts VALUES (?,?,?)", (key, payload, "SIM-" + key))
            row = c.execute("SELECT * FROM receipts WHERE id=?", (key,)).fetchone()
            if row["payload"] != payload:
                raise Conflict("Different payload for ERP key")
            return row["ref"]

    def _finish(self, c, key, state, action, ref=None):
        c.execute("""UPDATE jobs SET state=?,ref=?,token=NULL,expires=NULL,version=version+1
                     WHERE id=?""", (state, ref, key))
        log(c, key, action, self.clock())

    def finish(self, key, token, ref=None):
        with tx(self.db) as c:
            row = c.execute("SELECT * FROM jobs WHERE id=?", (key,)).fetchone()
            if not row or row["state"] != "sending" or row["token"] != token or row["expires"] <= self.clock():
                raise Conflict("Stale lease")
            if ref:
                self._finish(c, key, "posted", "acknowledged", ref)
            else:
                state = "dead" if row["tries"] >= self.MAX_TRIES else "ready"
                self._finish(c, key, state, "no_ack")

    def dispatch(self, fault="none"):
        if fault not in ("none", "offline", "lost_ack"):
            raise ValueError("Unknown fault")
        claim = self.claim()
        if not claim:
            return None
        key, payload, token = claim
        ref = None if fault == "offline" else self.send(key, payload)
        self.finish(key, token, None if fault == "lost_ack" else ref)
        return key

    def reconcile(self, key):
        with tx(self.db) as c:
            job = c.execute("SELECT * FROM jobs WHERE id=? AND state='dead'", (key,)).fetchone()
            if not job:
                raise Conflict("Reconcile dead jobs only")
            with tx(self.sink) as other:
                row = other.execute("SELECT * FROM receipts WHERE id=?", (key,)).fetchone()
            if not row or row["payload"] != job["payload"]:
                raise Conflict("No matching receipt, investigate manually")
            self._finish(c, key, "posted", "reconciled", row["ref"])

    def snapshot(self):
        with tx(self.db) as c:
            jobs = [dict(r) for r in c.execute(
                "SELECT id,state,tries,version,ref,reasons FROM jobs ORDER BY id")]
            events = [dict(r) for r in c.execute("SELECT * FROM history ORDER BY seq")]
        with tx(self.sink) as c:
            receipts = [row[0] for row in c.execute("SELECT id FROM receipts ORDER BY id")]
        for job in jobs:
            job["reasons"] = json.loads(job["reasons"])
        return dict(jobs=jobs, events=events, receipts=receipts)
