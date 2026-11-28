"""Polls Orthanc's /changes feed; for every StableStudy runs inference and stores the result."""
import json, os, time, threading, requests
from . import audit
from .db import conn
from ml.inference import Engine

ORTHANC = os.getenv("ORTHANC_URL", "http://orthanc:8042")
AUTH = (os.getenv("ORTHANC_USER", "orthanc"), os.getenv("ORTHANC_PASS", "orthanc"))
_engine = None


def engine():
    global _engine
    if _engine is None:
        _engine = Engine()
    return _engine


def process_study(db, study_id, force=False):
    existing = db.execute("SELECT status FROM studies WHERE study_id=?", (study_id,)).fetchone()
    if existing and not force and existing[0] not in ("ERROR",):
        return
    inst = requests.get(f"{ORTHANC}/studies/{study_id}/instances", auth=AUTH, timeout=30).json()[0]["ID"]
    raw = requests.get(f"{ORTHANC}/instances/{inst}/file", auth=AUTH, timeout=60).content
    try:
        res = engine().predict(raw)
    except Exception as e:  # never crash the worker on a bad file
        res = {"status": "ERROR", "reason": str(e)}
    status = "PENDING" if res["status"] == "OK" else res["status"]
    db.execute("""INSERT INTO studies(study_id, instance_id, created, status, result, decision, decided_by, comment)
                  VALUES(?,?,?,?,?,?,?,?)
                  ON CONFLICT(study_id) DO UPDATE SET
                  instance_id=excluded.instance_id,
                  created=excluded.created,
                  status=excluded.status,
                  result=excluded.result""",
               (study_id, inst, time.time(), status, json.dumps(res), None, None, None))
    db.commit()
    audit.append(db, "system", study_id, "AI_INFERENCE", res.get("status", ""), res.get("model_version", ""))


def retry_failed(db):
    try:
        rows = db.execute("SELECT study_id FROM studies WHERE status='ERROR'").fetchall()
        for r in rows:
            process_study(db, r[0], force=True)
    except Exception as e:
        print("retry_failed error:", e)


def loop():
    db = conn()
    retry_failed(db)
    row = db.execute("SELECT since FROM cursor WHERE id=1").fetchone()

    since = row[0] if row else 0
    while True:
        try:
            r = requests.get(f"{ORTHANC}/changes", params={"since": since, "limit": 50}, auth=AUTH, timeout=30).json()
            for ch in r["Changes"]:
                if ch["ChangeType"] == "StableStudy":
                    process_study(db, ch["ID"])
            since = r["Last"]
            db.execute("INSERT INTO cursor(id,since) VALUES(1,?) ON CONFLICT(id) DO UPDATE SET since=?", (since, since)); db.commit()
            if r.get("Done"):
                time.sleep(3)
        except Exception as e:
            print("worker error:", e); time.sleep(5)


def start():
    threading.Thread(target=loop, daemon=True).start()
