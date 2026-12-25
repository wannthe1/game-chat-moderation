"""SQLite storage for decisions and the review queue.

Text is kept only for messages that were flagged, and is wiped after RETENTION_DAYS.
Allowed messages keep a time and scores, never their words.
"""
import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

RETENTION_DAYS = 30
DAY = 86400
VERDICTS = {"allow": (0, 0), "toxic": (1, 0), "scam": (0, 1)}
SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY, created REAL NOT NULL, action TEXT NOT NULL, reasons TEXT NOT NULL,
    toxic REAL NOT NULL, scam REAL NOT NULL, text TEXT, read_as TEXT, verdict TEXT, reviewed REAL);
CREATE INDEX IF NOT EXISTS by_time ON messages(created);
CREATE INDEX IF NOT EXISTS by_queue ON messages(action, verdict, created);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self._purged = path, 0.0
        with self._db() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)
        self.purge()

    @contextmanager
    def _db(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA synchronous=NORMAL")
        db.execute("PRAGMA secure_delete=ON")  # overwrite wiped text on disk
        try:
            with db:  # commit, or roll back on error
                yield db
        finally:
            db.close()

    def purge(self, now: float | None = None):
        now = now or time.time()
        self._purged = now
        with self._db() as db:
            db.execute("UPDATE messages SET text = NULL, read_as = NULL WHERE text IS NOT NULL AND created < ?",
                       (now - RETENTION_DAYS * DAY,))
            db.execute("DELETE FROM messages WHERE created < ?", (now - 365 * DAY,))

    def add(self, rows: list[dict]):
        """Each row: text, read_as, action, reasons, scores and optionally created."""
        now = time.time()
        if now - self._purged > 3600:
            self.purge(now)
        with self._db() as db:
            db.executemany(
                "INSERT INTO messages (created, action, reasons, toxic, scam, text, read_as) VALUES (?,?,?,?,?,?,?)",
                [(r.get("created", now), r["action"], json.dumps(r["reasons"]), r["scores"]["toxic"], r["scores"]["scam"],
                  *((r["text"], r["read_as"]) if r["action"] != "allow" else (None, None))) for r in rows])

    def queue(self, view: str, limit: int = 50) -> list[dict]:
        where = {"review": "action = 'review' AND verdict IS NULL", "blocked": "action = 'block' AND verdict IS NULL",
                 "done": "verdict IS NOT NULL"}[view]
        order = "reviewed DESC" if view == "done" else "created DESC"
        with self._db() as db:
            rows = db.execute(f"SELECT * FROM messages WHERE {where} AND text IS NOT NULL AND created >= ? ORDER BY {order} LIMIT ?",
                              (time.time() - RETENTION_DAYS * DAY, limit)).fetchall()
        return [dict(r) | {"reasons": json.loads(r["reasons"])} for r in rows]

    def judge(self, message_id: int, verdict: str | None) -> bool:
        """Record a moderator's decision; None undoes it. False if the message is gone."""
        with self._db() as db:
            done = db.execute("UPDATE messages SET verdict = ?, reviewed = ? WHERE id = ? AND text IS NOT NULL",
                              (verdict, time.time() if verdict else None, message_id))
            return done.rowcount == 1

    def stats(self, days: int) -> dict:
        midnight = time.mktime((*time.localtime()[:3], 0, 0, 0, 0, 0, -1))
        since = midnight - (days - 1) * DAY
        with self._db() as db:
            total = db.execute("""SELECT COUNT(*) checked, COALESCE(SUM(action = 'review'), 0) review,
                COALESCE(SUM(action = 'block'), 0) blocked,
                COALESCE(SUM(action = 'block' AND verdict IS NOT NULL), 0) blocks_checked,
                COALESCE(SUM(action = 'block' AND verdict = 'allow'), 0) blocks_wrong
                FROM messages WHERE created >= ?""", (since,)).fetchone()
            waiting = db.execute("""SELECT COALESCE(SUM(action = 'review'), 0) review, COALESCE(SUM(action = 'block'), 0) blocked
                FROM messages WHERE verdict IS NULL AND action != 'allow' AND text IS NOT NULL AND created >= ?""",
                                 (time.time() - RETENTION_DAYS * DAY,)).fetchone()
            by_day = {r["day"]: dict(r) for r in db.execute("""SELECT date(created, 'unixepoch', 'localtime') day,
                COUNT(*) checked, SUM(action = 'review') review, SUM(action = 'block') blocked
                FROM messages WHERE created >= ? GROUP BY day""", (since,))}
            demo = db.execute("SELECT 1 FROM meta WHERE key = 'demo'").fetchone() is not None
        # Noon avoids skipping or repeating a date when clocks change.
        names = [time.strftime("%Y-%m-%d", time.localtime(midnight + DAY / 2 - i * DAY)) for i in reversed(range(days))]
        empty = {"checked": 0, "review": 0, "blocked": 0}
        return {"demo": demo, "retention_days": RETENTION_DAYS, "totals": dict(total), "waiting": dict(waiting),
                "daily": [by_day.get(d, {"day": d, **empty}) for d in names]}

    def reviewed(self) -> list[dict]:
        """Judged messages in the same shape as the training data."""
        with self._db() as db:
            rows = db.execute("SELECT read_as, verdict FROM messages WHERE verdict IS NOT NULL AND text IS NOT NULL ORDER BY id").fetchall()
        return [{"text": r["read_as"], **dict(zip(("toxic", "scam"), VERDICTS[r["verdict"]]))} for r in rows]
