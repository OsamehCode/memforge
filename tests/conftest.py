"""Shared fixtures: every test gets a throwaway database under tmp_path."""

import pytest

from memforge import MemoryStore


@pytest.fixture()
def store(tmp_path):
    """A file-backed MemoryStore in a temporary directory (no network)."""
    with MemoryStore(tmp_path / "memory.db") as s:
        yield s
