"""A training run's registry snapshot with the store on a bucket: written by key, read back by the
promote gate. (The preflight and the trainer have their own files next to the code they test.)"""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Any

import pytest
from fixtures.fake_bucket import FakeBucketClient, use_bucket_store

from src.domain.training_keys import run_prefix
from src.services.training import job_manifest, promote_gate
from src.services.training.jobs import store_registry_snapshot


if TYPE_CHECKING:
    from pathlib import Path

JOB = '3f2b8e6a-0000-4000-8000-000000000001'
REGISTRY = json.dumps(
    {'classes': [{'class_id': 5, 'class_name': 'suv', 'deprecated': False}]}, indent=2
)


@pytest.fixture
def bucket(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeBucketClient:
    client, _scratch = use_bucket_store(monkeypatch, tmp_path)
    return client


def test_the_snapshot_is_written_by_key_and_the_key_is_what_the_spec_keeps(
    bucket: FakeBucketClient,
) -> None:
    key = store_registry_snapshot(run_prefix(1, JOB), REGISTRY)

    assert key == f'store/projects/1/derived/training/{JOB}/registry_snapshot.json'
    assert bucket.objects[f'projects/1/derived/training/{JOB}/registry_snapshot.json'] == (
        REGISTRY.encode()
    )


def test_the_promote_gate_reads_the_pinned_registry_from_the_bucket(
    bucket: FakeBucketClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = store_registry_snapshot(run_prefix(1, JOB), REGISTRY)

    async def read_job_spec(_job_id: str) -> dict[str, Any]:
        return {'registry_snapshot_path': key}

    monkeypatch.setattr(job_manifest, 'read_job_spec', read_job_spec)

    assert asyncio.run(promote_gate.resolve_full_registry_for_promote(JOB)) == {5: 'suv'}
    assert bucket.names('download_file') == []  # one small object read, no scratch copy


def test_a_snapshot_the_bucket_no_longer_holds_is_not_read_as_a_pin(
    bucket: FakeBucketClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = store_registry_snapshot(run_prefix(1, JOB), REGISTRY)
    bucket.objects.clear()

    async def read_job_spec(_job_id: str) -> dict[str, Any]:
        return {'registry_snapshot_path': key}

    async def live_registry() -> Any:
        from types import SimpleNamespace

        return SimpleNamespace(
            classes=[SimpleNamespace(class_id=5, class_name='renamed', deprecated=False)]
        )

    monkeypatch.setattr(job_manifest, 'read_job_spec', read_job_spec)
    monkeypatch.setattr('src.services.curation.registry_access.current_registry', live_registry)

    # The documented fallback: the live registry, with the loud warning, never an error.
    assert asyncio.run(promote_gate.resolve_full_registry_for_promote(JOB)) == {5: 'renamed'}
