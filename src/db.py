"""SQLite storage: every scored payment is saved, so history survives an app restart.
No personal data (names, emails, phones) is stored - only booking reference, amounts and scores."""
import sqlite3
from contextlib import contextmanager
from datetime import datetime

from config import DB_PATH
from log_setup import get_logger

log = get_logger("db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    booking_ref TEXT,
    service_id TEXT NOT NULL,
    amount_pkr REAL NOT NULL,
    quoted_price_pkr REAL NOT NULL,
    method TEXT NOT NULL,
    channel TEXT NOT NULL,
    paid_hour INTEGER NOT NULL,
    lead_hours REAL NOT NULL,
    fraud_probability REAL NOT NULL,
    risk TEXT NOT NULL,
    decision TEXT NOT NULL,
    analyst_label TEXT            -- human-in-the-loop: 'fraud' / 'legit' / NULL
);
"""


@contextmanager
def _conn():
    DB_PATH.parent.mkdir(exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init_db():
    with _conn() as c:
        c.executescript(SCHEMA)


def save_prediction(clean: dict, result: dict) -> int:
    with _conn() as c:
        cur = c.execute(
            """INSERT INTO predictions (created_at, booking_ref, service_id, amount_pkr, quoted_price_pkr,
               method, channel, paid_hour, lead_hours, fraud_probability, risk, decision)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (datetime.now().isoformat(timespec="seconds"), clean["booking_ref"], clean["service_id"],
             clean["amount_pkr"], clean["quoted_price_pkr"], clean["method"], clean["channel"],
             clean["paid_hour"], clean["lead_hours"], result["fraud_probability"], result["risk"],
             result["decision"]))
        log.info("saved prediction id=%s", cur.lastrowid)
        return cur.lastrowid


def recent(limit=50):
    with _conn() as c:
        return [dict(r) for r in c.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,))]


def count():
    with _conn() as c:
        return c.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]


def set_label(pred_id: int, label: str) -> bool:
    if label not in ("fraud", "legit"):
        return False
    with _conn() as c:
        cur = c.execute("UPDATE predictions SET analyst_label=? WHERE id=?", (label, pred_id))
        log.info("analyst label id=%s -> %s", pred_id, label)
        return cur.rowcount == 1
