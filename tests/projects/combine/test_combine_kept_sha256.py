"""A combine copy records the SHA-256 of a kept original (its file name) and nothing else."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from src.services.projects.combine import image_copy


if TYPE_CHECKING:
    from pathlib import Path


def _ctx(dedup: str) -> image_copy.CopyContext:
    return SimpleNamespace(request=SimpleNamespace(dedup=dedup), sources=[object()])  # type: ignore[return-value]


@pytest.fixture
def originals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / 'projects' / '9' / 'originals'
    monkeypatch.setattr(image_copy, 'project_originals', lambda _record: folder)
    return folder


def test_a_kept_original_gives_its_sha256_when_copies_are_deduplicated(originals: Path) -> None:
    sha = 'ab' * 32
    kept = originals / 'ab' / sha
    assert image_copy._kept_sha256(_ctx('content_hash'), 0, kept) == sha


def test_nothing_is_recorded_without_dedup_or_for_a_plain_file(
    originals: Path, tmp_path: Path
) -> None:
    kept = originals / 'ab' / ('ab' * 32)
    assert image_copy._kept_sha256(_ctx('none'), 0, kept) is None
    assert image_copy._kept_sha256(_ctx('content_hash'), 0, tmp_path / 'photo.jpg') is None
    assert image_copy._kept_sha256(_ctx('content_hash'), 0, None) is None
