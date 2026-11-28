import sqlite3
from backend import audit


def mk():
    c = sqlite3.connect(":memory:"); audit.init(c); return c


def test_chain_valid():
    c = mk()
    for i in range(5):
        audit.append(c, "u", f"s{i}", "VIEWED")
    assert audit.verify(c)["valid"]


def test_tamper_detected():
    c = mk()
    for i in range(5):
        audit.append(c, "u", f"s{i}", "APPROVED")
    c.execute("UPDATE audit SET action='REJECTED' WHERE id=3"); c.commit()
    r = audit.verify(c)
    assert not r["valid"] and r["broken_at_id"] == 3
