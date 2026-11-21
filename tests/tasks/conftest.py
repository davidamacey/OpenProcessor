"""Shared fixtures for the Celery app tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest


sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / 'db')
)  # the shared database-tier seeds


@pytest.fixture(autouse=True)
def _no_gpu_inventory(monkeypatch: pytest.MonkeyPatch) -> None:
    """A test that builds a GPU app must not leave the inventory armed for the next one."""
    from src.tasks.runtime import gpu_app

    monkeypatch.setattr(gpu_app, '_gpu_worker_device', None)
