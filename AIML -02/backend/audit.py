"""Tamper-evident audit log: each row hashes the previous row's hash (hash chain)."""
import hashlib, sqlite3, time, threading

_lock = threading.Lock()
GENESIS = "0" * 64


def init(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS audit(
        id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, user TEXT, study_id TEXT,
        action TEXT, detail TEXT, model_version TEXT, prev_hash TEXT, hash TEXT)""")
    conn.commit()


def _h(prev, ts, user, study_id, action, detail, mv):
    return hashlib.sha256(f"{prev}|{ts}|{user}|{study_id}|{action}|{detail}|{mv}".encode()).hexdigest()


def append(conn, user, study_id, action, detail="", model_version=""):
    with _lock:
        row = conn.execute("SELECT hash FROM audit ORDER BY id DESC LIMIT 1").fetchone()
        prev = row[0] if row else GENESIS
        ts = round(time.time(), 3)
        h = _h(prev, ts, user, study_id, action, detail, model_version)
        conn.execute("INSERT INTO audit(ts,user,study_id,action,detail,model_version,prev_hash,hash) VALUES(?,?,?,?,?,?,?,?)",
                     (ts, user, study_id, action, detail, model_version, prev, h))
        conn.commit()
        return h


def verify(conn):
    prev = GENESIS
    for r in conn.execute("SELECT id,ts,user,study_id,action,detail,model_version,prev_hash,hash FROM audit ORDER BY id"):
        id_, ts, user, sid, act, det, mv, ph, h = r
        if ph != prev or _h(prev, ts, user, sid, act, det, mv) != h:
            return {"valid": False, "broken_at_id": id_}
        prev = h
    return {"valid": True}


def rows(conn, limit=200):
    cur = conn.execute("SELECT id,ts,user,study_id,action,detail,model_version,hash FROM audit ORDER BY id DESC LIMIT ?", (limit,))
    cols = ["id", "ts", "user", "study_id", "action", "detail", "model_version", "hash"]
    return [dict(zip(cols, r)) for r in cur]
