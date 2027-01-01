"""Pytest configuration and shared fixtures for portable vs local_data tests."""
from __future__ import annotations

import os
from pathlib import Path

import pytest


def _has_local_dataset() -> bool:
    root = os.environ.get("EVOCHAP_ROOT")
    if not root:
        return False
    p = Path(root) / "data" / "processed"
    return p.exists() and any(p.iterdir())


def pytest_collection_modifyitems(config, items):
    has_data = _has_local_dataset()
    for item in items:
        if "local_data" in item.keywords and not has_data:
            item.add_marker(pytest.mark.skip(reason="EVOCHAP_ROOT full dataset not configured"))
