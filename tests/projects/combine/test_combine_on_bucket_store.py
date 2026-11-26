"""A combine with the store on a bucket: the front copies each stored original, Python touches no
store object, and only a dataset-import file (a plain upload folder) is linked or copied here."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import pytest
from fixtures.fake_bucket import FakeBucketClient, use_bucket_store

from src.clients.photo_path import KeptFile
from src.config.curation_accessors import base_curation_config
from src.config.projects import ProjectRecord, new_project_record
from src.services.projects.combine import storage
from src.services.projects.combine.storage import place_files, target_key


if TYPE_CHECKING:
    from pathlib import Path

SHAS = ('aa' * 32, 'bb' * 32, 'cc' * 32)
ORIGINALS = [f'store/projects/7/originals/{sha[:2]}/{sha}' for sha in SHAS]
IMPORTED = 'source/project_state/src/uploads/datasets/d1/a.jpg'


class RecordingFront:
    def __init__(self) -> None:
        self.calls: list[tuple[int, list[str]]] = []

    async def keep(self, project_key: int, keys: list[str]) -> list[KeptFile]:
        self.calls.append((project_key, list(keys)))
        return [
            KeptFile(key.replace('projects/7/', f'projects/{project_key}/'), 5, True)
            for key in keys
        ]


@pytest.fixture
def bucket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[FakeBucketClient, RecordingFront]:
    import src.config.curation_accessors as accessors

    client, _scratch = use_bucket_store(monkeypatch, tmp_path)
    monkeypatch.setenv('OP_STATE_DIR', str(tmp_path / 'state'))
    monkeypatch.setattr(accessors, '_default_curation_config', None)
    front = RecordingFront()
    monkeypatch.setattr(storage, 'get_photo_path_client', lambda: front)
    return client, front


def _record(slug: str, lock_key: int) -> ProjectRecord:
    record = new_project_record(slug, base_curation_config())
    return dataclasses.replace(record, lock_key=lock_key)


@pytest.mark.asyncio
async def test_each_stored_original_is_kept_by_the_front_and_python_makes_no_store_call(
    bucket: tuple[FakeBucketClient, RecordingFront],
) -> None:
    client, front = bucket
    for key in ORIGINALS:
        client.put(key.removeprefix('store/'), b'jpeg')  # the originals are in the bucket
    source, target = _record('src', 7), _record('tgt', 9)
    plans = [target_key(key, source=source, target=target) for key in ORIGINALS]

    placed, counts = await place_files(target, plans)

    assert front.calls == [(9, ORIGINALS)]  # one keep call for the three originals
    assert all(plan.kind == 'kept' for plan in plans)
    assert placed == {key: key.replace('projects/7/', 'projects/9/') for key in ORIGINALS}
    assert dict(counts) == {'files_kept': 3}
    assert client.calls == []  # no head, get, put or copy of a stored object from Python
    assert len(client.objects) == 3  # the bucket was not touched either


@pytest.mark.asyncio
async def test_only_a_dataset_import_file_is_linked_or_copied_here(
    bucket: tuple[FakeBucketClient, RecordingFront],
) -> None:
    client, front = bucket
    source, target = _record('src', 7), _record('tgt', 9)
    upload = source.resources.upload_root / 'datasets' / 'd1' / 'a.jpg'
    upload.parent.mkdir(parents=True)
    upload.write_bytes(b'imported')
    keys = [ORIGINALS[0], IMPORTED]
    plans = [target_key(key, source=source, target=target) for key in keys]

    placed, counts = await place_files(target, plans)

    assert front.calls == [(9, [ORIGINALS[0]])]  # the import file never goes to the front
    assert dict(counts) == {'files_kept': 1, 'files_linked': 1}
    assert plans[1].dest is not None
    assert plans[1].dest.read_bytes() == b'imported'
    assert placed[IMPORTED] == plans[1].target_key
    assert client.calls == []
