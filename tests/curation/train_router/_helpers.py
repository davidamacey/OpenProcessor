"""Helpers shared by the curation train router tests."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tests._gpu_arbiter_config import use_gpu_arbiter_config


if TYPE_CHECKING:
    import pytest


def _set_arbiter_config(monkeypatch: pytest.MonkeyPatch, cfg: Any) -> None:

    use_gpu_arbiter_config(monkeypatch, cfg)
