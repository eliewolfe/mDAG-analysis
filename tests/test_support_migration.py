"""Compare support API observations to mDAG main at the migration boundary."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
BASE = "361c9f900542a40f33d78ec4175ab203c6059b5b"
FIXTURE = ROOT / "tests" / "fixtures" / "supports-361c9f9.json"


def read_snapshot(checkout):
    process = subprocess.run(
        [sys.executable, str(ROOT / "tests" / "support_snapshot.py"), str(checkout)],
        cwd=checkout, capture_output=True, text=True, check=True,
    )
    return json.loads(process.stdout)


def test_support_migration_matches_frozen_main():
    assert read_snapshot(ROOT) == json.loads(FIXTURE.read_text())


def test_frozen_snapshot_reproduces_from_reference_checkout():
    path = os.environ.get("MDAG_SUPPORTS_REFERENCE")
    if not path:
        pytest.skip("set MDAG_SUPPORTS_REFERENCE to a checkout of the pinned upstream revision")
    reference = Path(path)
    head = subprocess.check_output(["git", "-C", str(reference), "rev-parse", "HEAD"], text=True).strip()
    assert head == BASE
    assert read_snapshot(reference) == json.loads(FIXTURE.read_text())
