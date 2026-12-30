"""The shipped examples must actually run, end to end, with no network."""

import subprocess
import sys
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def run_example(name):
    proc = subprocess.run(
        [sys.executable, str(EXAMPLES / name)],
        capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, f"{name} failed:\n{proc.stderr}"
    return proc.stdout


def test_cross_session_example():
    out = run_example("cross_session_agent.py")
    assert "Session 2" in out
    assert "dark themes" in out
    assert "total=3" in out  # dedupe: re-remembering did not duplicate


def test_multi_agent_example():
    out = run_example("multi_agent_shared.py")
    assert "idempotent" in out
    assert "ns:shop-api -> 2" in out
    assert "ns:blog     -> 1" in out


def test_persian_example():
    out = run_example("persian_memory.py")
    assert "می خواهم کتاب" in out
    assert "recall(" in out
