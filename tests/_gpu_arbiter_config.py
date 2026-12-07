"""Seed the process-wide GPU arbiter config of a test (``get_gpu_arbiter_config`` is a ``functools.cache``)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.gpu_arbiter import GpuArbiterConfig, get_gpu_arbiter_config


if TYPE_CHECKING:
    import pytest


def use_gpu_arbiter_config(monkeypatch: pytest.MonkeyPatch, cfg: GpuArbiterConfig) -> None:
    """Every caller of ``get_gpu_arbiter_config()`` sees ``cfg`` for the rest of the test, whichever
    module imported the function; the autouse fixture in ``tests/conftest.py`` clears the cache after."""
    get_gpu_arbiter_config.cache_clear()
    monkeypatch.setattr(GpuArbiterConfig, 'from_env', classmethod(lambda _cls: cfg))
