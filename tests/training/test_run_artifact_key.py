"""``read_artifact`` answers the store key of a whitelisted run artifact, never a path.

The route names the key to the Rust front, which sends the object from a folder or a bucket
(``tests/curation/train_router`` covers the route; the run rows are in ``test_run_reads``).
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.domain.stored_file import StoredFile
from src.services.training import job_manifest


JOB = str(uuid.uuid4())
PREFIX = f'store/projects/5/derived/training/{JOB}'


class _Store:
    def __init__(self, *present: str) -> None:
        self.present = set(present)
        self.asked: list[str] = []

    def exists(self, key: str) -> bool:
        self.asked.append(key)
        return key in self.present


def _world(monkeypatch: pytest.MonkeyPatch, store: _Store, prefix: str = PREFIX) -> list[str]:
    runs: list[str] = []

    async def run(job_id: str) -> Any:
        runs.append(job_id)
        return SimpleNamespace(artifact_prefix=prefix)

    monkeypatch.setattr(job_manifest, '_run', run)
    monkeypatch.setattr(job_manifest, 'run_store', lambda: store)
    return runs


@pytest.mark.asyncio
async def test_a_written_artifact_is_its_store_key_and_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key = f'{PREFIX}/confusion_matrix.png'
    _world(monkeypatch, _Store(key))
    assert await job_manifest.read_artifact(JOB, 'confusion_matrix.png') == StoredFile(
        key, 'image/png'
    )


@pytest.mark.asyncio
async def test_an_artifact_not_written_yet_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    _world(monkeypatch, _Store())
    assert await job_manifest.read_artifact(JOB, 'results.csv') is None


@pytest.mark.asyncio
async def test_a_name_off_the_whitelist_asks_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    store = _Store(f'{PREFIX}/best.pt')
    runs = _world(monkeypatch, store)
    assert await job_manifest.read_artifact(JOB, 'best.pt') is None
    assert (runs, store.asked) == ([], [])


@pytest.mark.asyncio
async def test_a_run_kept_under_the_projects_root_is_not_named(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only ``store/...`` keys go to the front; a prefix from before the store kind is a plain 404."""
    legacy = f'projects/slug/training/{JOB}'
    store = _Store(f'{legacy}/results.png')
    _world(monkeypatch, store, prefix=legacy)
    assert await job_manifest.read_artifact(JOB, 'results.png') is None
    assert store.asked == []
