"""MedImg-AI Unit Test Runner.

Executes tests across the codebase with detailed reporting.
Can run under pytest or directly via standard library.
"""
import os
import sys

# Ensure repository root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest
import numpy as np

# Test 1: Audit Log Hash Chain & Tamper Detection
from backend import audit
def run_audit_tests():
    import sqlite3
    c = sqlite3.connect(":memory:")
    audit.init(c)
    
    # Check valid chain
    for i in range(5):
        audit.append(c, "radiologist", f"study_{i}", "VIEWED")
    res = audit.verify(c)
    assert res["valid"], "Valid chain failed verification"
    
    # Check tampering detection
    c.execute("UPDATE audit SET action='REJECTED' WHERE id=3")
    c.commit()
    res2 = audit.verify(c)
    assert not res2["valid"] and res2["broken_at_id"] == 3, "Tampering not detected at row 3"
    print("  [PASS] backend.audit: Hash-chain & tamper detection verified.")

# Test 2: Out of Distribution (OOD) filter
from ml.ood import looks_like_xray
def run_ood_tests():
    assert not looks_like_xray(np.zeros((64, 64))), "Blank image was not rejected"
    rng = np.random.default_rng(1)
    plausible = np.clip(rng.normal(0.4, 0.15, (64, 64)), 0, 1)
    assert looks_like_xray(plausible), "Plausible normal distribution rejected"
    print("  [PASS] ml.ood: looks_like_xray sanity checks verified.")

# Test 3: Calibration Expected Calibration Error
from ml.calibrate import ece
def run_calibration_tests():
    p = np.array([0.0] * 50 + [1.0] * 50)
    y = p.copy()
    assert ece(p, y) < 1e-6, "ECE for perfect predictions must be ~0"
    print("  [PASS] ml.calibrate: ECE metric verified.")


def main():
    print("=" * 60)
    print("Running MedImg-AI System Unit Tests...")
    print("=" * 60)
    try:
        run_audit_tests()
        run_ood_tests()
        run_calibration_tests()
        print("\nAll core unit tests PASSED successfully!")
        print("=" * 60)
        return 0
    except AssertionError as e:
        print(f"\n[FAIL] Test assertion failed: {e}")
        return 1
    except Exception as e:
        print(f"\n[ERROR] Test error: {e}")
        return 1

if __name__ == "__main__":
    sys.exit(main())
