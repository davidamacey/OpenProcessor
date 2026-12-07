"""Fixtures for the training-job service tests: a GPU allowlist."""

from __future__ import annotations

import pytest

from src.config import GpuArbiterConfig
from tests._gpu_arbiter_config import use_gpu_arbiter_config


@pytest.fixture
def restricted_gpu_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    """Configure an allowlist of {0, 2} -- this deployment's
    two A6000s -- for tests that exercise the *restrictive* path. The
    generic default (no fixture) is permissive: any GPU id validates."""

    use_gpu_arbiter_config(monkeypatch, GpuArbiterConfig(allowed_gpu_ids=frozenset({0, 2})))
