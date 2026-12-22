"""A manifest line may name the stages its photo skips (plan 13, section 4.4): the reader keeps the set, the queue key
carries it, a batch never mixes sets, and the sender posts each batch with its own set on top of the run's."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from src.services.curation.bulk_ingest import runner
from src.services.curation.bulk_ingest.folder_scan import scan_manifest
from src.services.curation.bulk_ingest.runner import ClaimedPath
from src.services.curation.bulk_ingest.sender import HttpBatchSender, ObjectBatchSender
from src.services.curation.bulk_ingest.source import (
    ManifestEntry,
    iter_manifest_entries,
    iter_manifest_paths,
)
from src.services.curation.bulk_ingest.source_queue import (
    SourceQueue,
    manifest_key,
    path_of,
    stages_of,
    version_of,
)
from tests._fake_args import fake_as
from tests.curation.test_bulk_ingest_runner import FakeSender, MemoryLedger


if TYPE_CHECKING:
    from pathlib import Path


def _manifest(tmp_path: Path, *lines: str) -> Path:
    path = tmp_path / 'list.jsonl'
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return path


def test_a_line_keeps_the_stages_its_photo_skips(tmp_path: Path) -> None:
    manifest = _manifest(
        tmp_path,
        '/served/a.jpg',
        '{"path": "/served/b.jpg"}',
        '{"path": "/served/c.jpg", "stages": {"ocr": false, "faces": false}}',
        '{"path": "/served/d.jpg", "stages": {}}',
        '# a comment',
    )
    assert list(iter_manifest_entries(manifest)) == [
        ManifestEntry('/served/a.jpg'),
        ManifestEntry('/served/b.jpg'),
        ManifestEntry('/served/c.jpg', {'ocr': False, 'faces': False}),
        ManifestEntry('/served/d.jpg'),
    ]
    assert list(iter_manifest_paths(manifest))[2] == '/served/c.jpg'


@pytest.mark.parametrize(
    ('stages', 'why'),
    [
        ('{"sharpen": false}', 'known stages'),
        ('{"ocr": true}', 'set to false'),
        ('[]', 'known stages'),
        ('"ocr"', 'known stages'),
    ],
)
def test_a_stage_set_the_run_cannot_honour_refuses_the_entry_and_names_why(
    tmp_path: Path, stages: str, why: str
) -> None:
    [entry] = iter_manifest_entries(
        _manifest(tmp_path, f'{{"path": "/a.jpg", "stages": {stages}}}')
    )
    assert entry.path == '/a.jpg'
    assert entry.refused is not None
    assert why in entry.refused


def test_a_video_choice_is_refused_in_a_bulk_manifest(tmp_path: Path) -> None:
    [entry] = iter_manifest_entries(
        _manifest(tmp_path, '{"path": "/a.mov", "video": {"preset": "full"}}')
    )
    assert entry.refused is not None
    assert 'upload' in entry.refused


def test_the_queue_key_carries_the_set_and_keeps_the_path_and_the_version() -> None:
    key = manifest_key('/served/c.jpg', {'ocr': False, 'faces': False})
    assert path_of(key) == '/served/c.jpg'
    assert stages_of(key) == {'faces': False, 'ocr': False}
    assert version_of(key) == ''
    assert manifest_key('/served/c.jpg', {}) == '/served/c.jpg'
    assert stages_of('/served/c.jpg') == {}
    assert manifest_key('/a.jpg', {'ocr': False}) != manifest_key('/a.jpg', {'faces': False})
    assert manifest_key('/a.jpg', {'ocr': False, 'faces': False}) == manifest_key(
        '/a.jpg', {'faces': False, 'ocr': False}
    )
    folder = '/served/c.jpg\x1f123:45'
    assert (path_of(folder), version_of(folder), stages_of(folder)) == (
        '/served/c.jpg',
        '123:45',
        {},
    )


def test_the_scan_queues_each_line_under_its_own_set_and_reports_the_refused_ones(
    tmp_path: Path,
) -> None:
    manifest = _manifest(
        tmp_path,
        '/served/a.jpg',
        '{"path": "/served/b.jpg", "stages": {"ocr": false}}',
        '{"path": "/served/c.jpg", "stages": {"ocr": true}}',
        '{"path": "/served/d.mov", "video": {}}',
    )
    queued: list[str] = []

    class Queue:
        def enqueue_keys(self, keys: list[str]) -> tuple[int, int]:
            queued.extend(keys)
            return len(keys), 0

    result = scan_manifest(fake_as(SourceQueue, Queue()), manifest)
    assert queued == ['/served/a.jpg', manifest_key('/served/b.jpg', {'ocr': False})]
    assert (result.listed, result.queued, result.unreadable) == (4, 2, 2)
    assert [s.split(':')[0] for s in result.unreadable_samples] == [
        '/served/c.jpg',
        '/served/d.mov',
    ]


class StagedLedger(MemoryLedger):
    """A ledger whose rows are manifest keys: the claim hands out the path and the set of each."""

    async def claim(self, limit: int) -> list[ClaimedPath]:
        return [
            ClaimedPath(c.file_key, path_of(c.file_key), stages_of(c.file_key))
            for c in await super().claim(limit)
        ]


class RecordingSender(FakeSender):
    def __init__(self) -> None:
        super().__init__()
        self.stage_sets: list[Any] = []

    async def post_batch(
        self, paths: list[str], *, source: str, run_id: str, stages: Any = None
    ) -> dict[str, Any]:
        self.stage_sets.append(dict(stages or {}))
        return await super().post_batch(paths, source=source, run_id=run_id, stages=stages)


def test_a_batch_never_mixes_sets_and_every_row_settles_under_its_own_key() -> None:
    ocr_off, faces_off = {'ocr': False}, {'faces': False}
    keys = [
        *(manifest_key(f'/served/imgs/{i:03d}.jpg', {}) for i in range(5)),
        *(manifest_key(f'/served/imgs/{i:03d}.jpg', ocr_off) for i in range(5, 10)),
        *(manifest_key(f'/served/imgs/{i:03d}.jpg', faces_off) for i in range(10, 13)),
    ]
    # interleave the sets in the claim order so only the grouping can keep them apart
    keys = [k for group in zip(keys[:5], keys[5:10], strict=True) for k in group] + keys[10:]
    ledger = StagedLedger(keys)
    sender = RecordingSender()
    run = runner.BulkIngestRun(
        sender=sender,
        ledger=ledger,
        reporter=_Reporter(),
        options=runner.BulkOptions('tag', 4, 1),
        run_id='run-1',
        servers=['engine-a'],
    )
    result = asyncio.run(run.run())

    assert (result['ingested'], result['failed']) == (13, 0)
    assert ledger.count('done') == 13
    by_set: dict[str, set[tuple[str, ...]]] = {}
    for paths, stages in zip(sender.calls, sender.stage_sets, strict=True):
        by_set.setdefault(str(sorted(stages)), set()).add(tuple(sorted(paths)))
        assert all(stages_of(k) == stages for k in keys if path_of(k) in paths)
    assert sorted(by_set) == ["['faces']", "['ocr']", '[]']
    assert sum(len(p) for group in by_set.values() for p in group) == 13


class _Reporter:
    def cancelled(self) -> bool:
        return False

    async def progress(self, *_a: Any, **_k: Any) -> None:
        return None


def _body(sender: HttpBatchSender, stages: Any) -> dict[str, Any]:
    return sender._request_body(['/served/a.jpg'], 'tag', 'run-1', stages)


def test_the_sender_posts_the_batch_set_on_top_of_the_runs() -> None:
    client = httpx.AsyncClient()
    plain = HttpBatchSender(client, api_prefix='/p', project='x')
    assert 'stages' not in _body(plain, None)
    assert 'stages' not in _body(plain, {})
    assert _body(plain, {'ocr': False})['stages'] == {'ocr': False}
    run_wide = HttpBatchSender(
        client, api_prefix='/p', project='x', stages={'near_duplicates': False}
    )
    assert _body(run_wide, None)['stages'] == {'near_duplicates': False}
    assert _body(run_wide, {'ocr': False})['stages'] == {'ocr': False, 'near_duplicates': False}


def test_the_object_sender_carries_the_set_too() -> None:
    sender = ObjectBatchSender(httpx.AsyncClient(), api_prefix='/p', project='x')
    body = sender._request_body(['s3://bucket/key#etag=abc'], 'tag', 'run-1', {'ocr': False})
    assert body['stages'] == {'ocr': False}
