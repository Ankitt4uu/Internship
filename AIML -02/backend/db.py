import sqlite3, os
from . import audit

DB = os.getenv("DB_PATH", "/data/app.db")


def conn():
    os.makedirs(os.path.dirname(DB), exist_ok=True)
    c = sqlite3.connect(DB, check_same_thread=False)
    c.execute("""CREATE TABLE IF NOT EXISTS studies(
        study_id TEXT PRIMARY KEY, instance_id TEXT, created REAL, status TEXT, result TEXT,
        decision TEXT, decided_by TEXT, comment TEXT)""")
    c.execute("CREATE TABLE IF NOT EXISTS cursor(id INTEGER PRIMARY KEY CHECK(id=1), since INTEGER)")
    audit.init(c)
    return c
