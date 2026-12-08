"""Fixtures of the bench tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from scripts.bench import select_baseline_set as sel


if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def manifest(tmp_path: Path) -> Path:
    from PIL import Image

    cands = []
    for i in range(10):
        p = tmp_path / f'{i}.jpg'
        Image.new('RGB', (400, 400)).save(p, 'JPEG')
        cands.append(sel.Candidate(p, p.stat().st_size, 'unit'))
    out = tmp_path / 'm.txt'
    sel.write_manifest(out, cands, seed=1, today='2026-10-03')
    return out


@pytest.fixture(autouse=True)
def _person_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """The scripts under test send the person's key (`OP_API_KEY`); their fake APIs ignore it."""
    monkeypatch.setenv('OP_API_KEY', 'op_abcdefgh_' + 'c3' * 32)
