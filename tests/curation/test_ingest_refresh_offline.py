"""A source-folder file edited in place is the same photo (``docs/design/changed_file_same_photo_plan.md`` sections 3, 6).

Offline: the record is ``tests/_record_fake.Record``, the engine the fake one and the files real ones under the front's
root. What each file is to the photo at its key (``resolve_files``), the early answers ``identify`` gives (a touch, a
refusal, a conflict), and the refresh itself. The statements are ``tests/db/test_photo_refresh_plans.py`` and the
whole scenario ``tests/library/test_changed_file_same_photo.py``.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import pytest

from curation.engine_fakes import Engine, engine_service, register
from curation.ingest_fakes import _jpeg_bytes
from src.clients.photo_path_keys import file_key
from src.domain.content_ref import ContentRef, PhotoFile
from src.domain.photo_refresh import PathIdentity, file_version
from src.services.curation.ingest_finish import PhotoJob
from src.services.curation.ingest_models import (
    ERROR_KIND_CHANGED_MEANWHILE,
    ERROR_KIND_CONTENT_CHANGED_IN_PLACE,
    ERROR_KIND_PATH_HELD_TWICE,
)


if TYPE_CHECKING:
    from pathlib import Path

    from _content_fake import PhotoFront
    from _record_fake import Record

    from src.services.curation.ingest import CurationIngestService

NOW_NS = 1_700_000_000_000_000_000
"""A modification time far after any photo this test stores (a photo's ``created_at`` is when the test runs, which is
later: bit rot is the older mtime)."""
OLD_NS = 1_000_000_000_000_000_000


def _service(tmp_path: Path, *datas: bytes) -> tuple[CurationIngestService, Engine]:
    svc, _os, _triton, engine, sizes = engine_service(tmp_path)
    for data in datas:
        register(sizes, data, (64, 48))
    return svc, engine


def _file(front: PhotoFront, name: str, data: bytes, mtime_ns: int) -> PhotoFile:
    """The file ``name`` holds ``data`` now, as the front hashed it at ``mtime_ns``."""
    path = front.put(name, data)
    content = dataclasses.replace(ContentRef.of_bytes(data), mtime_ns=mtime_ns)
    return PhotoFile(file_key(path), content)


A, B = _jpeg_bytes((64, 48), seed=1), _jpeg_bytes((64, 48), seed=2)


@pytest.mark.asyncio
async def test_a_new_folder_photo_records_the_version_of_its_file(
    tmp_path: Path, photo_front: PhotoFront, record_rows: Record
) -> None:
    svc, _engine = _service(tmp_path, A)
    file = _file(photo_front, 'a.jpg', A, OLD_NS)

    result = await svc.ingest_one(file, '/lib/a.jpg')

    assert result.status == 'success'
    assert record_rows.photos[result.image_id].source_version == file_version(OLD_NS, len(A))


@pytest.mark.asyncio
async def test_the_same_bytes_with_a_new_mtime_is_a_touch_that_only_updates_the_version(
    tmp_path: Path, photo_front: PhotoFront, record_rows: Record
) -> None:
    svc, engine = _service(tmp_path, A)
    first = await svc.ingest_one(_file(photo_front, 'a.jpg', A, OLD_NS), '/lib/a.jpg')
    engine_calls = len(engine.calls)

    again = _file(photo_front, 'a.jpg', A, NOW_NS)
    [resolved] = await svc.resolve_files([again])
    record_rows.versions_set.clear()
    result = await svc.ingest_one(again, '/lib/a.jpg')

    assert resolved.identity is PathIdentity.TOUCHED
    assert (result.status, result.image_id) == ('duplicate', first.image_id)
    assert record_rows.versions_set == [
        (record_rows.photo_keys[first.image_id], file_version(NOW_NS, len(A)))
    ]
    assert len(engine.calls) == engine_calls  # the engine was not called


@pytest.mark.asyncio
async def test_new_bytes_with_the_old_mtime_and_size_are_bit_rot_and_are_refused(
    tmp_path: Path, photo_front: PhotoFront, record_rows: Record
) -> None:
    rotted = bytes([A[0] ^ 1]) + A[1:]
    svc, _engine = _service(tmp_path, A, rotted)
    first = await svc.ingest_one(_file(photo_front, 'a.jpg', A, OLD_NS), '/lib/a.jpg')

    result = await svc.ingest_one(_file(photo_front, 'a.jpg', rotted, OLD_NS), '/lib/a.jpg')

    assert (result.status, result.error_kind) == ('failed', ERROR_KIND_CONTENT_CHANGED_IN_PLACE)
    assert list(record_rows.photos) == [first.image_id]  # nothing was added, nothing changed
    assert record_rows.versions_set == []


@pytest.mark.asyncio
async def test_bytes_another_photo_holds_are_a_conflict_answered_as_that_duplicate(
    tmp_path: Path, photo_front: PhotoFront, record_rows: Record
) -> None:
    svc, _engine = _service(tmp_path, A, B)
    held = await svc.ingest_one(_file(photo_front, 'a.jpg', A, OLD_NS), '/lib/a.jpg')
    other = await svc.ingest_one(_file(photo_front, 'b.jpg', B, OLD_NS), '/lib/b.jpg')

    edited = _file(photo_front, 'b.jpg', A, NOW_NS)  # b.jpg now holds a.jpg's bytes
    [resolved] = await svc.resolve_files([edited])
    result = await svc.ingest_one(edited, '/lib/b.jpg')

    assert resolved.identity is PathIdentity.CONFLICT
    assert (result.status, result.image_id) == ('duplicate', held.image_id)
    assert other.image_id in record_rows.photos  # the photo at the key is untouched


@pytest.mark.asyncio
async def test_two_present_photos_at_a_key_refuse_a_third_content(
    tmp_path: Path, photo_front: PhotoFront, record_rows: Record
) -> None:
    other = _jpeg_bytes((64, 48), seed=3)
    svc, _engine = _service(tmp_path, A, B, other)
    file = _file(photo_front, 'a.jpg', A, OLD_NS)
    await svc.ingest_one(file, '/lib/a.jpg')
    twin = record_rows.hold(B)  # a second present photo at the same key (legacy duplicates)
    record_rows.photos[twin] = dataclasses.replace(record_rows.photos[twin], storage_key=file.key)

    result = await svc.ingest_one(_file(photo_front, 'a.jpg', other, NOW_NS), '/lib/a.jpg')

    assert (result.status, result.error_kind) == ('failed', ERROR_KIND_PATH_HELD_TWICE)


@pytest.mark.asyncio
async def test_a_second_version_of_a_never_seen_path_waits_for_the_first_and_is_told_to_retry(
    tmp_path: Path, photo_front: PhotoFront, record_rows: Record
) -> None:
    svc, _engine = _service(tmp_path, A, B)
    first_file = _file(photo_front, 'a.jpg', A, OLD_NS)
    second_file = _file(photo_front, 'a.jpg', B, NOW_NS)
    [stale] = await svc.resolve_files([second_file])  # read while nothing was stored at the key
    first = await svc.ingest_one(first_file, '/lib/a.jpg')

    [late] = await svc.ingest_photos([PhotoJob(second_file, '/lib/a.jpg', resolved=stale)])

    assert stale.identity is PathIdentity.NEW
    assert (late.status, late.error_kind) == ('failed', ERROR_KIND_CHANGED_MEANWHILE)
    assert list(record_rows.photos) == [first.image_id]  # one photo at the key
    assert ('lock_storage_keys', [first_file.key]) in record_rows.calls
    order = [name for name, _ in record_rows.calls]
    assert order.index('lock_imohashes') < order.index('lock_storage_keys')
    assert order.index('lock_storage_keys') < order.index('lock_original_hashes')


C = _jpeg_bytes((64, 48), seed=4)
LATER_NS = NOW_NS + 5_000_000_000


@pytest.mark.asyncio
async def test_an_edit_in_place_refreshes_the_same_photo_and_forgets_its_derived_files_after_the_engine(
    tmp_path: Path, photo_front: PhotoFront, record_rows: Record
) -> None:
    svc, engine = _service(tmp_path, A, B)
    first = await svc.ingest_one(_file(photo_front, 'a.jpg', A, OLD_NS), '/lib/a.jpg')
    photo_key = record_rows.photo_keys[first.image_id]
    seen_by_engine: list[int] = []
    real_forget = photo_front.forget_derived

    async def forget(project_key: int, *args: object, **kwargs: object) -> int:
        seen_by_engine.append(len(engine.calls))  # how many engine calls had answered
        return await real_forget(project_key, *args, **kwargs)

    photo_front.forget_derived = forget
    record_rows.calls.clear()
    edited = _file(photo_front, 'a.jpg', B, NOW_NS)

    result = await svc.ingest_one(edited, '/lib/a.jpg')

    assert (result.status, result.refreshed, result.image_id) == ('success', True, first.image_id)
    assert list(record_rows.photos) == [first.image_id]  # still one photo at the key
    assert record_rows.photo_keys[first.image_id] == photo_key
    stored = record_rows.photos[first.image_id]
    assert stored.content_sha256 == bytes.fromhex(edited.content.sha256)
    assert stored.source_version == file_version(NOW_NS, len(B))
    assert seen_by_engine == [
        2
    ]  # the first photo's call and the edit's: forgotten after the answer
    assert [args for _key, args, _kw in photo_front.forgotten] == [([first.image_id],)]
    names = [name for name, _ in record_rows.calls]
    order = [
        'lock_storage_keys',
        'lock_photos',
        'reread_for_refresh',
        'clear_refreshed',
        'update_photo_contents',
        'resolve_for_photos',
        'mark_checked',
        'attach',
    ]
    assert [n for n in names if n in order] == order
    assert dict(record_rows.calls)['resolve_for_photos'] == (
        ['missing_original', 'checksum_mismatch'],
        [photo_key],
    )
    assert dict(record_rows.calls)['clear_refreshed'] == ([photo_key], ['meanings'])
    assert photo_key in record_rows.vectors_of(
        'frame_space'
    )  # written again after the old one went


@pytest.mark.asyncio
async def test_a_failed_engine_call_forgets_nothing_and_changes_nothing(
    tmp_path: Path, photo_front: PhotoFront, record_rows: Record
) -> None:
    svc, engine = _service(tmp_path, A, B)
    first = await svc.ingest_one(_file(photo_front, 'a.jpg', A, OLD_NS), '/lib/a.jpg')
    engine.status = 'corrupt'
    before = record_rows.photos[first.image_id]

    result = await svc.ingest_one(_file(photo_front, 'a.jpg', B, NOW_NS), '/lib/a.jpg')

    assert result.status == 'failed'
    assert photo_front.forgotten == []
    assert record_rows.photos[first.image_id] == before


@pytest.mark.asyncio
async def test_a_refresh_whose_photo_changed_meanwhile_fails_transient_and_writes_nothing(
    tmp_path: Path, photo_front: PhotoFront, record_rows: Record
) -> None:
    svc, _engine = _service(tmp_path, A, B, C)
    first = await svc.ingest_one(_file(photo_front, 'a.jpg', A, OLD_NS), '/lib/a.jpg')
    stale_file = _file(photo_front, 'a.jpg', B, NOW_NS)
    [stale] = await svc.resolve_files([stale_file])
    newer = _file(photo_front, 'a.jpg', C, LATER_NS)
    refreshed = await svc.ingest_one(newer, '/lib/a.jpg')  # another run got there first

    [late] = await svc.ingest_photos([PhotoJob(stale_file, '/lib/a.jpg', resolved=stale)])

    assert stale.identity is PathIdentity.REFRESH
    assert refreshed.refreshed is True
    assert (late.status, late.error_kind) == ('failed', ERROR_KIND_CHANGED_MEANWHILE)
    assert record_rows.photos[first.image_id].content_sha256 == bytes.fromhex(newer.content.sha256)


@pytest.mark.asyncio
async def test_new_bytes_another_photo_stored_meanwhile_are_a_duplicate_of_it(
    tmp_path: Path, photo_front: PhotoFront, record_rows: Record
) -> None:
    svc, _engine = _service(tmp_path, A, B)
    first = await svc.ingest_one(_file(photo_front, 'a.jpg', A, OLD_NS), '/lib/a.jpg')
    edited = _file(photo_front, 'a.jpg', B, NOW_NS)
    [stale] = await svc.resolve_files([edited])
    other = await svc.ingest_one(_file(photo_front, 'b.jpg', B, OLD_NS), '/lib/b.jpg')

    [late] = await svc.ingest_photos([PhotoJob(edited, '/lib/a.jpg', resolved=stale)])

    assert (late.status, late.image_id) == ('duplicate', other.image_id)
    assert record_rows.photos[first.image_id].content_sha256 == bytes.fromhex(
        ContentRef.of_bytes(A).sha256
    )
