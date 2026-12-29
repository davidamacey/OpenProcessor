"""A source-folder file edited in place is the same photo (``docs/design/changed_file_same_photo_plan.md`` sections 3, 6).

Offline: the record is ``tests/_record_fake.Record``, the engine the fake one and the files real ones under the front's
root. What each file is to the photo at its key (``resolve_files``), the early answers ``identify`` gives (a touch, a
refusal, a conflict), and the refresh itself. The statements are ``tests/db/test_photo_refresh_plans.py`` and the
whole scenario ``tests/library/test_changed_file_same_photo.py``.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from curation.engine_fakes import Engine, engine_service, register
from curation.ingest_fakes import _jpeg_bytes
from src.clients.photo_path_keys import file_key
from src.db.repos.library_files import StoredAtKey
from src.db.repos.photo_refresh import PhotoContent, PhotoFace
from src.domain.capture_metadata import CaptureMetadata
from src.domain.claim_builders_library_meta import text_set
from src.domain.claims import commit
from src.domain.content_ref import ContentRef, PhotoFile
from src.domain.embedding_spaces import Role, Target
from src.domain.photo_refresh import Geometry, PathIdentity, file_version, refreshed_face_id
from src.services.curation.ingest_finish import PhotoJob
from src.services.curation.ingest_group_rows import face_rule, replaced_photos
from src.services.curation.ingest_index import _Group
from src.services.curation.ingest_library import FaceStatus, LibraryAnswer
from src.services.curation.ingest_models import (
    ERROR_KIND_CHANGED_MEANWHILE,
    ERROR_KIND_CONTENT_CHANGED_IN_PLACE,
    ERROR_KIND_PATH_HELD_TWICE,
)
from src.services.curation.ingest_refresh import FaceRefresh, Refresh, forget_old_faces, plan_faces
from src.services.curation.ingest_rerun import Replaces
from src.services.record import person_capture
from tests._fake_args import fake_as


if TYPE_CHECKING:
    from pathlib import Path

    from _content_fake import PhotoFront
    from _record_fake import Record

    from src.services.curation.ingest import CurationIngestService

NOW_NS = 1_700_000_000_000_000_000
"""A modification time far after any photo this test stores (a photo's ``created_at`` is when the test runs, which is
later: bit rot is the older mtime)."""
OLD_NS = 1_000_000_000_000_000_000


def _service(
    tmp_path: Path, *datas: bytes, sized: dict[bytes, tuple[int, int]] | None = None
) -> tuple[CurationIngestService, Engine]:
    svc, _frame_engine, engine, sizes = engine_service(tmp_path)
    for data in datas:
        register(sizes, data, (64, 48))
    for data, size in (sized or {}).items():
        register(sizes, data, size)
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
    key = record_rows.photo_keys[first.image_id]
    assert record_rows.versions_set == [(key, file_version(NOW_NS, len(A)))]
    assert record_rows.guards[-1] == {key: bytes.fromhex(again.content.sha256)}, (
        'a refresh that commits first is not stamped with this file version'
    )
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
    assert result.error is not None
    assert 'the file changed' in result.error
    assert 'read again' in result.error
    assert 'version' not in result.error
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
    assert result.error is not None
    assert 'scripts/curation/repair_same_path_photos.py' in result.error
    assert 'bytes' not in result.error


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
    assert late.error is not None
    assert 'will be tried again' in late.error
    assert 'retry' not in late.error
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
    assert dict(record_rows.calls)['clear_refreshed'] == (
        [photo_key],
        ['meanings'],
        {'text_written': [], 'geometry_changed': []},
    ), 'no OCR answer and the same geometry: the text and the boxes of the old pixels stay'
    assert photo_key in record_rows.vectors_of(
        'frame_space'
    )  # written again after the old one went
    assert dict(record_rows.calls)['clear_derived_motion'] == {photo_key: first.image_id}, (
        'a photo that is no motion photo after the edit must not keep serving its old clip'
    )
    assert names.index('clear_derived_motion') > names.index('clear_refreshed')


@pytest.mark.asyncio
async def test_an_edit_in_place_keeps_the_values_a_person_set_on_the_photo(
    tmp_path: Path,
    photo_front: PhotoFront,
    record_rows: Record,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    svc, _engine = _service(tmp_path, A, B)
    original = _file(photo_front, 'a.jpg', A, OLD_NS)
    photo_front.captures[original.key] = CaptureMetadata(exif_status='ok', camera_make='Acme')
    await svc.ingest_one(original, '/lib/a.jpg')
    [first_read] = record_rows.captures
    photo_key = first_read['photo_key']
    said = text_set(photo_key, title='set by a person', op_id=None)
    held = {**first_read, 'title': 'set by a person'}

    async def claims(_s: Any, _keys: Any) -> dict[int, list[Any]]:
        return {photo_key: [commit(said, claim_id=1, at=dt.datetime.now(dt.UTC))]}

    async def captures(_s: Any, _keys: Any) -> list[dict[str, Any]]:
        return [held]

    monkeypatch.setattr(person_capture, 'load_photo_claims', claims)
    monkeypatch.setattr(person_capture, 'captures_for_update', captures)

    edited = _file(photo_front, 'a.jpg', B, NOW_NS)
    photo_front.captures[edited.key] = CaptureMetadata(exif_status='ok', camera_make='Acme')

    result = await svc.ingest_one(edited, '/lib/a.jpg')

    assert result.refreshed
    assert [r['title'] for r in record_rows.captures[1:]] == ['set by a person']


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
    assert late.error is not None
    assert 'will be tried again' in late.error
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


KEY_OF_FILE = 'source/lib/a.jpg'
OLD_GEOMETRY = Geometry(frame=1, width=400, height=300)
FACE_BOX = (0.1, 0.1, 0.3, 0.4)


def _old_face(key: int, kind: str, box: tuple[float, float, float, float] = FACE_BOX) -> PhotoFace:
    return PhotoFace(7, key, uuid.UUID(int=key), box, kind)


def test_a_new_box_over_an_old_machine_face_keeps_its_id_and_the_rest_get_refresh_ids() -> None:
    old = [_old_face(3, 'face_detector')]
    moved = (0.11, 0.11, 0.31, 0.41)  # the same face, a little moved
    elsewhere = (0.6, 0.6, 0.9, 0.9)

    plan = plan_faces(old, [moved, elsewhere], 'a' * 32, 'f' * 64, OLD_GEOMETRY, OLD_GEOMETRY)

    assert plan.face_ids[0] == uuid.UUID(int=3)  # the upsert then keeps its row, state and claims
    assert plan.face_ids[1] == refreshed_face_id('a' * 32, 'f' * 64, 1)
    assert (plan.delete_keys, plan.drop_vector_keys, plan.geometry_changed) == ((), (), False)
    assert plan.kept_keys == (3,), 'the old face the upsert rewrites'


def test_an_old_machine_face_with_no_new_box_is_deleted_and_a_drawn_one_never() -> None:
    old = [
        _old_face(3, 'face_detector'),
        _old_face(4, 'face_drawn'),
        _old_face(5, 'face_region_import'),
    ]

    plan = plan_faces(old, [], 'a' * 32, 'f' * 64, OLD_GEOMETRY, OLD_GEOMETRY)

    assert plan.delete_keys == (3,)
    assert plan.drop_vector_keys == ()  # the geometry is kept: their vectors still fit


def test_a_crop_deletes_every_machine_face_and_drops_the_vectors_of_a_persons_faces() -> None:
    old = [_old_face(3, 'face_detector'), _old_face(4, 'face_drawn')]
    cropped = Geometry(frame=1, width=200, height=300)

    plan = plan_faces(old, [FACE_BOX], 'a' * 32, 'f' * 64, OLD_GEOMETRY, cropped)

    assert plan.face_ids == (refreshed_face_id('a' * 32, 'f' * 64, 0),)  # nothing is matched by box
    assert (plan.delete_keys, plan.drop_vector_keys, plan.geometry_changed) == ((3,), (4,), True)
    assert plan.drawn_kept == 1


@pytest.mark.asyncio
async def test_the_old_faces_go_with_their_vectors_and_a_persons_faces_keep_their_rows_and_get_a_gap(
    record_rows: Record,
) -> None:
    space = SimpleNamespace(
        id=uuid.uuid4(), space_key='face_space', target=Target.FACE, role=Role.PRIMARY
    )
    record_rows.spaces.append(space)
    record_rows.vectors['face_space'] = {3: [1.0], 4: [1.0], 5: [1.0]}
    record_rows.faces = [_old_face(3, 'face_detector'), _old_face(5, 'face_drawn')]
    plan = FaceRefresh((), (3,), (5,), True, kept_keys=(4,))

    await forget_old_faces(
        fake_as(AsyncSession, None), uuid.uuid4(), 1, {7: plan}
    )  # the fake takes no session

    assert record_rows.vectors['face_space'] == {
        4: [1.0]
    }  # 3 and 5 lost their vectors, 4 is no photo face
    assert [f.face_key for f in record_rows.faces] == [
        5
    ]  # the deleted face is gone, the drawn one stays
    assert record_rows.gaps[space.id] == {5: 'not_selected'}
    assert ('delete_faces', [3]) in record_rows.calls
    names = [name for name, _ in record_rows.calls]
    assert record_rows.calls[0] == ('lock_faces', [3, 4]), (
        'the deleted and the rewritten faces, together, ascending'
    )
    assert names.index('lock_faces') < names.index('delete_faces')


@pytest.mark.asyncio
async def test_nothing_is_asked_when_the_rule_deletes_nothing(record_rows: Record) -> None:
    plans = {7: FaceRefresh((), (), (), geometry_changed=False)}

    await forget_old_faces(
        fake_as(AsyncSession, None), uuid.uuid4(), 1, plans
    )  # the fake takes no session

    assert record_rows.calls == []


def _stored(width: int = 400, height: int = 300) -> StoredAtKey:
    return StoredAtKey(
        7,
        'a' * 32,
        b'\x01' * 32,
        '1:2',
        'present',
        'photo',
        width,
        height,
        1,
        dt.datetime.now(dt.UTC),
    )


def _refresh_with_size(width: int, height: int) -> Refresh:
    stored = _stored()
    content = PhotoContent(b'\x02' * 16, b'\x03' * 32, 5, width, height, 1, 'gpu', '3:5')
    return Refresh('a' * 32, KEY_OF_FILE, stored, content)


def _refresh_of_stored(stored: StoredAtKey) -> Refresh:
    content = PhotoContent(b'\x02' * 16, b'\x03' * 32, 5, 400, 300, 1, 'gpu', '3:5')
    return Refresh('a' * 32, KEY_OF_FILE, stored, content)


def _ctx(library: LibraryAnswer | None) -> Any:
    frame = SimpleNamespace(library=library)
    return SimpleNamespace(
        image_id='a' * 32,
        content=SimpleNamespace(sha256='f' * 64),
        require_frame=lambda: frame,
    )


@pytest.mark.parametrize('status', ['failed', 'skipped'])
def test_a_face_branch_that_failed_or_did_not_run_leaves_the_old_faces_alone(
    status: FaceStatus,
) -> None:
    answer = LibraryAnswer(None, None, status, 'engine said so')

    plan = face_rule(_ctx(answer), _refresh_of_stored(_stored()), [_old_face(3, 'face_detector')])

    assert plan is None, 'no answer is not an answer of no faces: nothing is deleted on it'


def test_no_library_answer_at_all_leaves_the_old_faces_alone() -> None:
    plan = face_rule(_ctx(None), _refresh_of_stored(_stored()), [_old_face(3, 'face_detector')])

    assert plan is None


def test_a_face_branch_that_ran_and_found_none_deletes_the_old_machine_faces() -> None:
    answer = LibraryAnswer({'face_boxes': []}, None, 'done')

    plan = face_rule(_ctx(answer), _refresh_of_stored(_stored()), [_old_face(3, 'face_detector')])

    assert plan is not None
    assert plan.delete_keys == (3,)


@pytest.mark.asyncio
async def test_a_photo_repointed_to_another_key_meanwhile_is_not_given_the_new_pixels(
    tmp_path: Path, photo_front: PhotoFront, record_rows: Record
) -> None:
    svc, _engine = _service(tmp_path, A, B)
    first = await svc.ingest_one(_file(photo_front, 'a.jpg', A, OLD_NS), '/lib/a.jpg')
    edited = _file(photo_front, 'a.jpg', B, NOW_NS)
    [resolved] = await svc.resolve_files([edited])
    # the source scan moved the photo to b.jpg (its file was renamed) before this group's lock
    record_rows.photos[first.image_id] = dataclasses.replace(
        record_rows.photos[first.image_id], storage_key='source/lib/b.jpg'
    )

    [late] = await svc.ingest_photos([PhotoJob(edited, '/lib/a.jpg', resolved=resolved)])

    assert resolved.identity is PathIdentity.REFRESH
    assert (late.status, late.error_kind) == ('failed', ERROR_KIND_CHANGED_MEANWHILE)
    assert record_rows.photos[first.image_id].content_sha256 == bytes.fromhex(
        ContentRef.of_bytes(A).sha256
    ), 'the photo that moved keeps its own pixels'


@pytest.mark.asyncio
async def test_a_crop_clears_the_machine_boxes_and_an_edit_that_keeps_the_geometry_does_not(
    tmp_path: Path, photo_front: PhotoFront, record_rows: Record
) -> None:
    cropped = _jpeg_bytes((32, 48), seed=9)
    svc, _engine = _service(tmp_path, A, B, sized={cropped: (32, 48)})
    first = await svc.ingest_one(_file(photo_front, 'a.jpg', A, OLD_NS), '/lib/a.jpg')
    key = record_rows.photo_keys[first.image_id]

    record_rows.calls.clear()
    await svc.ingest_one(_file(photo_front, 'a.jpg', B, NOW_NS), '/lib/a.jpg')
    kept = dict(record_rows.calls)['clear_refreshed']
    record_rows.calls.clear()
    await svc.ingest_one(_file(photo_front, 'a.jpg', cropped, LATER_NS), '/lib/a.jpg')
    moved = dict(record_rows.calls)['clear_refreshed']

    assert kept[2]['geometry_changed'] == []
    assert moved[2]['geometry_changed'] == [key]


def test_a_refreshed_photo_with_the_same_geometry_loses_only_the_boxes_of_the_detectors_that_run_again() -> (
    None
):
    kept, moved = _refresh_with_size(400, 300), _refresh_with_size(200, 300)
    # a prepared photo with no re-run
    bare = cast('Any', SimpleNamespace(replaces=None, box_models=()))
    group = _Group([bare, bare])
    group.photo_keys = {0: 7, 1: 8}
    group.inserted = {0, 1}
    group.refreshed = {0: kept, 1: moved}

    assert replaced_photos(group) == {Replaces(detectors=True): [7]}


def test_an_edit_that_keeps_the_geometry_also_loses_the_boxes_of_the_box_models_that_run_again() -> (
    None
):
    """A moved box has a new object id, so the earlier row of the same object would stay beside it."""
    ran = (SimpleNamespace(model='pose_model'), SimpleNamespace(model='obb_model'))
    group = _Group([cast('Any', SimpleNamespace(replaces=None, box_models=ran))])
    group.photo_keys, group.inserted = {0: 7}, {0}
    group.refreshed = {0: _refresh_with_size(400, 300)}

    [(replaces, keys)] = replaced_photos(group).items()
    assert keys == [7]
    assert replaces == Replaces(detectors=True, box_models=('pose_model', 'obb_model'))


def test_after_a_crop_the_faces_are_matched_by_embedding_and_keep_their_ids() -> None:
    old = [_old_face(3, 'face_detector'), _old_face(4, 'face_detector')]
    cropped = Geometry(frame=1, width=200, height=300)
    elsewhere = (0.6, 0.6, 0.9, 0.9)

    plan = plan_faces(
        old,
        [elsewhere, FACE_BOX],
        'a' * 32,
        'f' * 64,
        OLD_GEOMETRY,
        cropped,
        old_vectors={3: [1.0, 0.0], 4: [0.0, 1.0]},
        new_vectors=[[0.0, 1.0], [1.0, 0.0]],
    )

    assert plan.face_ids == (uuid.UUID(int=4), uuid.UUID(int=3)), (
        'each new face took the id of the face it is'
    )
    assert (plan.delete_keys, plan.kept_keys) == ((), (3, 4))


@pytest.mark.asyncio
async def test_the_embeddings_of_the_old_faces_are_read_only_when_the_geometry_changed(
    tmp_path: Path, photo_front: PhotoFront, record_rows: Record
) -> None:
    cropped = _jpeg_bytes((32, 48), seed=9)
    svc, _engine = _service(tmp_path, A, B, sized={cropped: (32, 48)})
    first = await svc.ingest_one(_file(photo_front, 'a.jpg', A, OLD_NS), '/lib/a.jpg')
    photo = record_rows.photo_keys[first.image_id]
    record_rows.faces = [
        PhotoFace(photo, 3, uuid.UUID(int=3), FACE_BOX, 'face_detector'),
        PhotoFace(photo, 4, uuid.UUID(int=4), FACE_BOX, 'face_drawn'),
    ]
    record_rows.face_vector_rows = {3: [1.0, 0.0], 4: [0.0, 1.0]}

    record_rows.calls.clear()
    await svc.ingest_one(_file(photo_front, 'a.jpg', B, NOW_NS), '/lib/a.jpg')
    kept_geometry = [c for c in record_rows.calls if c[0] == 'face_vectors']
    record_rows.calls.clear()
    await svc.ingest_one(_file(photo_front, 'a.jpg', cropped, LATER_NS), '/lib/a.jpg')
    cropped_calls = [c for c in record_rows.calls if c[0] == 'face_vectors']

    assert kept_geometry == [], 'the boxes still fit: no embedding is read'
    assert cropped_calls == [('face_vectors', [3])], (
        'the machine face only: a drawn face is never matched'
    )


@pytest.mark.asyncio
async def test_the_items_an_edited_photo_keeps_go_back_to_the_region_stage_with_the_new_ones(
    tmp_path: Path, photo_front: PhotoFront, record_rows: Record, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.curation import ingest_index

    seeded: list[list[int]] = []

    async def seed(_session: Any, _project: Any, created: Any, _context: Any) -> int:
        seeded.append(sorted(key for key, _item in created))
        return len(created)

    monkeypatch.setattr(ingest_index, 'seed_region_stage', seed)
    svc, _engine = _service(tmp_path, A, B)
    first = await svc.ingest_one(_file(photo_front, 'a.jpg', A, OLD_NS), '/lib/a.jpg')
    [item_key] = [
        key
        for key, photo in record_rows.items.values()
        if photo == record_rows.photo_keys[first.image_id]
    ]

    await svc.ingest_one(_file(photo_front, 'a.jpg', B, NOW_NS), '/lib/a.jpg')

    assert seeded[0] == [item_key], 'a new photo: its new item'
    assert seeded[1] == [item_key], (
        'the edit: the item attach kept is read again by the region stage'
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('cropped', [False, True], ids=['colour_edit', 'crop'])
async def test_a_refresh_deletes_the_box_vectors_of_the_items_a_claim_holds_that_the_run_did_not_find(
    tmp_path: Path,
    photo_front: PhotoFront,
    record_rows: Record,
    monkeypatch: pytest.MonkeyPatch,
    cropped: bool,
) -> None:
    from src.services.curation import ingest_refresh

    box_space = SimpleNamespace(
        id=uuid.uuid5(uuid.NAMESPACE_OID, 'box_space'),
        space_key='box_space',
        target=Target.BOX,
        role=Role.OPTIONAL,
    )
    record_rows.spaces.append(box_space)
    deleted: list[tuple[list[str], list[int]]] = []

    async def drop(_session: Any, _lock: int, spaces: Any, item_keys: Any) -> int:
        deleted.append(([s.space_key for s in spaces], sorted(item_keys)))
        return 0

    monkeypatch.setattr(ingest_refresh, 'delete_box_vectors_of_items', drop)
    forgotten: list[tuple[list[uuid.UUID], list[int]]] = []

    async def forget(_session: Any, space_ids: Any, item_keys: Any) -> None:
        forgotten.append((list(space_ids), sorted(item_keys)))

    monkeypatch.setattr(ingest_refresh, 'forget_box_gaps', forget)
    svc, _engine = _service(tmp_path, A, B, sized={B: (32, 48)} if cropped else None)
    first = await svc.ingest_one(_file(photo_front, 'a.jpg', A, OLD_NS), '/lib/a.jpg')
    photo_key = record_rows.photo_keys[first.image_id]
    found = [key for key, photo in record_rows.items.values() if photo == photo_key]
    held = max(found) + 100  # an item only a person's claim keeps: the run finds no object for it
    record_rows.items['held'] = (held, photo_key)

    await svc.ingest_one(_file(photo_front, 'a.jpg', B, NOW_NS), '/lib/a.jpg')

    [(spaces, item_keys)] = deleted
    assert spaces == ['box_space']
    assert forgotten == [([box_space.id], item_keys)], (
        'a box that failed on the old pixels is tried again'
    )
    assert held in item_keys
    if not cropped:
        assert item_keys == [held], 'the items the run found are read again by the region stage'
