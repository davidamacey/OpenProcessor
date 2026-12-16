"""``commit_group`` stores a group of photos on the record in one transaction (15c S1a-ii, 15a 7).

The repositories are the in-memory record of ``_record_fake`` (the ``record_rows`` fixture); each
test reads what the group asked of it: the photo rows, the items attach made, the analysers the
rows name, the vectors and gaps, the ledger, the pending marks, the ``crop.created`` events and the
order of the locks. The statements are ``tests/db/test_ingest_record.py``.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest
from sqlalchemy.exc import OperationalError, TimeoutError as PoolTimeoutError

from curation.ingest_fakes import bound_recipe
from src.config import DetectionProfile
from src.core.exceptions import RequestRejectedError
from src.db.repos.analysers import config_sha256
from src.db.repos.photos import NewPhoto
from src.domain import frame_engine_outputs as engine_out
from src.domain.content_ref import ContentRef
from src.domain.embedding_state import EMBEDDED, FAILED
from src.services.curation import ingest_index, ingest_objects
from src.services.curation.ingest_gpu_decode import answered_frame
from src.services.curation.ingest_index import (
    ImageContext,
    OpenVocabOrigin,
    PreparedImage,
    commit_group,
)
from src.services.curation.ingest_policy import EmbeddingPolicy, IngestPolicy
from src.services.curation.item_doc import DetectedItem
from src.services.near_duplicates.content_key import content_image_id


if TYPE_CHECKING:
    from _record_fake import Record

A = ('det-a', '1')
B = ('det-b', '2')
PREDATES = 'this project predates the record store: create a new project and ingest again'


def _profile(origin: tuple[str, str], name: str) -> DetectionProfile:
    return DetectionProfile(
        name=name,
        detector_model=origin[0],
        detector_version=origin[1],
        assigns_class=True,
        input_size=640,
        confidence_floor=0.25,
    )


#: The placeholder the engine's answer carries in these tests.
PLACEHOLDER = b'\x01\x02\x03th'


def _service(*, later: tuple[DetectionProfile, ...] = (), mode: str = 'all') -> Any:
    async def location_policy() -> str:
        return 'drop'

    return SimpleNamespace(
        profile=_profile(A, 'primary'),
        later_profiles=later,
        suppression={},
        policy=IngestPolicy(embedding=EmbeddingPolicy(mode=mode)),
        recipe=bound_recipe(),
        location_policy=location_policy,
    )


def _item(n: int, origin: tuple[str, str] | None = A, *, vector: bool = True) -> DetectedItem:
    name, version = origin or (None, None)
    item = DetectedItem(
        bbox_pixel=(10.0 * n, 10.0, 10.0 * n + 40.0, 60.0),
        score=0.9,
        class_id=1,
        class_name='car',
        box_detector=name,
        box_detector_version=version,
    )
    item.pe_embedding = np.full(3, 0.5, np.float32) if vector else None
    item.embedding_state = EMBEDDED if vector else 'not_selected'
    return item


def _photo(
    seed: str,
    items: list[DetectedItem] | None = None,
    *,
    created: bool = True,
    frame: int | None = 6,
    image_id: str | None = None,
    thumbhash: bytes | None = PLACEHOLDER,
) -> PreparedImage:
    """One decoded photo as ``prepare_image`` hands it over: the file, the engine's answer (size
    400 x 300, ``frame``, the stored key, the grid thumbnail) and its objects."""
    content = ContentRef.of_bytes(f'photo-{seed}'.encode())
    found = [_item(1), _item(2)] if items is None else items
    ctx = ImageContext(
        image_id=image_id or content_image_id(content.imohash),
        image_path=f'/p/{seed}.jpg',
        created=created,
        width=400,
        height=300,
        imohash=content.imohash,
        content=content,
        source='upload',
        gpu_frame=cast(
            'Any',
            SimpleNamespace(
                frame=frame,
                storage_key=f'up/{seed}.jpg',
                photo_size=(400, 300),
                grid_key='grid.jpg',
                thumbhash=thumbhash,
            ),
        ),
        decode_route='gpu',
    )
    bnorms = [[0.1 * (n + 1), 0.1, 0.1 * (n + 1) + 0.1, 0.2] for n in range(len(found))]
    return PreparedImage(
        ctx,
        found,
        [f'{seed}-{n}' for n in range(len(found))],
        bnorms,
        100.0,
        [50.0] * len(found),
        np.ones(3, np.float32),
        [],
    )


async def _commit(*photos: PreparedImage, service: Any = None) -> list[ingest_index.IndexOutcome]:
    return await commit_group(service or _service(), list(photos))


@pytest.mark.asyncio
async def test_a_new_photo_is_one_row_of_the_file_and_the_answer_with_one_item_per_object(
    record_rows: Record,
) -> None:
    photo = _photo('one')
    [outcome] = await _commit(photo)

    ctx = photo.ctx
    assert outcome.result.status == 'success'
    assert outcome.result.image_id == ctx.image_id
    assert record_rows.photos == {
        ctx.image_id: NewPhoto(
            image_id=ctx.image_id,
            imohash=bytes.fromhex(ctx.content.imohash),
            content_sha256=bytes.fromhex(ctx.content.sha256),
            storage_key='up/one.jpg',
            size_bytes=ctx.content.size,
            width=400,
            height=300,
            frame=6,
            decode_route='gpu',
            source='upload',
            source_identifier=None,
            ingest_run_tag=None,
        )
    }
    assert record_rows.item_ids_of(ctx.image_id) == ['one-0', 'one-1']
    assert outcome.crop_ids == outcome.created_ids == ['one-0', 'one-1']
    assert sorted(record_rows.events) == [('one-0', ctx.image_id), ('one-1', ctx.image_id)]
    assert record_rows.pending == [
        ('item', ['one-0', 'one-1'], 'added'),
        ('image', [ctx.image_id], 'added'),
    ]
    item_keys = {record_rows.items[c][0] for c in ('one-0', 'one-1')}
    assert set(record_rows.vectors['item_space']) == item_keys
    assert list(record_rows.vectors['frame_space']) == [record_rows.photo_keys[ctx.image_id]]


@pytest.mark.asyncio
async def test_the_same_bytes_again_answer_duplicate_and_write_nothing(
    record_rows: Record,
) -> None:
    [first] = await _commit(_photo('same'))
    written = (dict(record_rows.items), list(record_rows.events), list(record_rows.pending))

    [again] = await _commit(_photo('same'))

    assert again.result.status == 'duplicate'
    assert again.result.image_id == first.result.image_id
    assert (record_rows.items, record_rows.events, record_rows.pending) == written
    assert len(record_rows.photos) == 1


@pytest.mark.asyncio
async def test_an_id_another_photo_holds_fails_that_photo_only(record_rows: Record) -> None:
    taken = _photo('other')
    await _commit(taken)
    clash = _photo('clash', image_id=taken.ctx.image_id)  # other bytes under the same id

    clashed, stored = await _commit(clash, _photo('fresh'))

    assert (clashed.result.status, clashed.result.error_kind) == ('failed', 'bulk_index')
    assert 'retry' in (clashed.result.error or '')
    assert stored.result.status == 'success'
    assert record_rows.photos[taken.ctx.image_id].storage_key == 'up/other.jpg'


@pytest.mark.asyncio
async def test_two_photos_of_one_id_in_a_group_store_the_first_and_fail_the_second(
    record_rows: Record,
) -> None:
    first = _photo('first')
    second = _photo('second', image_id=first.ctx.image_id)

    one, two = await _commit(first, second)

    assert one.result.status == 'success'
    assert (two.result.status, two.result.error_kind) == ('failed', 'bulk_index')
    assert record_rows.photos[first.ctx.image_id].storage_key == 'up/first.jpg'


@pytest.mark.asyncio
async def test_an_object_without_a_vector_gets_the_gap_of_its_state(record_rows: Record) -> None:
    failed = _item(2, vector=False)
    failed.embedding_state = FAILED
    photo = _photo('gaps', [_item(1, vector=False), failed, _item(3)])

    await _commit(photo)

    [item_space] = [s for s in record_rows.spaces if s.target == 'item']
    key = {cid: record_rows.items[cid][0] for cid in photo.cids}
    assert record_rows.gaps[item_space.id] == {
        key['gaps-0']: 'not_selected',
        key['gaps-1']: 'failed',
    }
    assert list(record_rows.vectors['item_space']) == [key['gaps-2']]


@pytest.mark.asyncio
async def test_two_detectors_name_two_analysers_and_one_detector_twice_names_one(
    record_rows: Record,
) -> None:
    service = _service(later=(_profile(B, 'later'),))
    photo = _photo('ab', [_item(1, A), _item(2, B), _item(3, A)])

    await _commit(photo, _photo('a', [_item(1, A)]), service=service)

    by_crop = {row['crop_id']: row['analyser_id'] for row in record_rows.detections}
    a_id = record_rows.analysers[('detector', *A)]
    b_id = record_rows.analysers[('detector', *B)]
    assert a_id != b_id
    assert by_crop == {'ab-0': a_id, 'ab-1': b_id, 'ab-2': a_id, 'a-0': a_id}
    assert record_rows.analyser_params[b_id]['detector_model'] == 'det-b'
    assert record_rows.item_ids_of(photo.ctx.image_id) == ['ab-0', 'ab-1', 'ab-2']


@pytest.mark.asyncio
async def test_an_object_of_no_detector_of_the_project_fails_its_photo(
    record_rows: Record,
) -> None:
    stray, kept = await _commit(_photo('stray', [_item(1, ('elsewhere', '9'))]), _photo('kept'))

    assert (stray.result.status, stray.result.error_kind) == ('failed', 'detector_infer')
    assert kept.result.status == 'success'
    assert len(record_rows.photos) == 1


OV = OpenVocabOrigin('street', '3', {'segmenter': 'sam3'})


@pytest.mark.asyncio
async def test_a_photo_the_engine_gave_no_placeholder_for_is_stored_with_a_null_one(
    record_rows: Record,
) -> None:
    await _commit(_photo('none', thumbhash=None))

    [(_, row)] = [r for r in record_rows.results if r[0] == 'photo_derivatives']
    assert row['thumbhash'] is None
    assert row['grid_key'] == 'grid.jpg'


def _hit(n: int, origin: tuple[str, str] = OV.pair) -> DetectedItem:
    item = _item(n, origin)
    item.extra_fields = {'source_prompt': 'cone', 'mask_polygon': [[0.1, 0.2], [0.3, 0.4]]}
    return item


@pytest.mark.asyncio
async def test_an_open_vocab_run_stores_its_objects_under_its_analyser_with_prompt_and_mask(
    record_rows: Record,
) -> None:
    run = _photo('ov', [_hit(1)], created=False)
    run.open_vocab = OV
    await _commit(_photo('ov', []))

    [outcome] = await _commit(run)

    assert outcome.result.status == 'success'
    row = record_rows.detection_of('ov-0')
    assert row['analyser_id'] == record_rows.analysers[('open_vocab', 'street', '3')]
    assert (row['prompt'], row['mask_polygon']) == ('cone', [0.1, 0.2, 0.3, 0.4])


@pytest.mark.asyncio
async def test_an_open_vocab_run_still_refuses_an_object_of_another_origin(
    record_rows: Record,
) -> None:
    mixed = _photo('mixed', [_hit(1), _hit(2, ('elsewhere', '9'))])
    mixed.open_vocab = OV
    unclaimed = _photo('unclaimed', [_hit(1)])  # names the set, but no run passed it

    refused, also_refused = await _commit(mixed, unclaimed)

    assert (refused.result.status, refused.result.error_kind) == ('failed', 'detector_infer')
    assert (also_refused.result.status, also_refused.result.error_kind) == (
        'failed',
        'detector_infer',
    )
    assert record_rows.photos == {}
    assert record_rows.detections == []


@pytest.mark.asyncio
async def test_a_detector_row_names_no_prompt_and_no_mask(record_rows: Record) -> None:
    await _commit(_photo('plain', [_item(1)]))

    row = record_rows.detection_of('plain-0')
    assert (row['prompt'], row['mask_polygon']) == (None, None)


@pytest.mark.asyncio
async def test_each_new_photo_gets_a_derivatives_row_of_the_renditions_analyser(
    record_rows: Record,
) -> None:
    one, two = _photo('r1'), _photo('r2')
    await _commit(one, two)

    renditions = record_rows.analysers[('renditions', 'engine', '1')]
    rows = [row for table, row in record_rows.results if table == 'photo_derivatives']
    assert rows == [
        {
            'photo_key': record_rows.photo_keys[p.ctx.image_id],
            'analyser_id': renditions,
            'thumbhash': PLACEHOLDER,
            'aspect': 400 / 300,
            'grid_key': 'grid.jpg',
        }
        for p in (one, two)
    ]
    done = {(e.photo_key, e.kind, e.state) for e in record_rows.ledger}
    assert {(r['photo_key'], 'renditions', 'done') for r in rows} <= done


@pytest.mark.parametrize('missing', ['no item space', 'no vector table'])
@pytest.mark.asyncio
async def test_a_project_without_vector_tables_is_refused_with_the_sentence(
    record_rows: Record, missing: str
) -> None:
    if missing == 'no item space':
        record_rows.spaces = [s for s in record_rows.spaces if s.target != 'item']
    else:
        record_rows.missing_tables = {'item_space'}

    with pytest.raises(RequestRejectedError) as refused:
        await _commit(_photo('old'))

    assert refused.value.status_code == 409
    assert refused.value.detail['error'] == 'project_predates_record'
    assert "project 'default'" in refused.value.detail['message']
    assert PREDATES in refused.value.detail['message']
    assert record_rows.photos == {}
    assert record_rows.calls == []  # refused before any lock


@pytest.mark.asyncio
async def test_original_hashes_are_locked_after_the_imohash_locks_and_before_the_insert(
    record_rows: Record,
) -> None:
    held = _photo('held')
    await _commit(held)
    record_rows.calls.clear()
    photos = [_photo('z'), _photo('held'), _photo('m')]

    await _commit(*photos)

    names = [name for name, _ in record_rows.calls]
    assert (
        names
        == [
            'lock_imohashes',
            'lock_storage_keys',  # the folder keys of the photos, between the two (one present photo per key)
            'lock_original_hashes',
            'insert_photos',
            'attach',
        ]
    )
    imohashes, originals = record_rows.calls[0][1], record_rows.calls[2][1]
    assert imohashes == sorted(p.ctx.imohash for p in photos)
    # only the photos inserted now: the held bytes are a duplicate and lock nothing
    assert sorted(originals) == sorted(p.ctx.content.sha256 for p in (photos[0], photos[2]))


@pytest.mark.asyncio
async def test_an_answer_without_a_frame_is_refused_and_stores_nothing(
    record_rows: Record,
) -> None:
    [outcome] = await _commit(_photo('flat', frame=None))

    assert (outcome.result.status, outcome.result.error_kind) == ('failed', 'bulk_index')
    assert record_rows.photos == {}
    assert record_rows.calls[-1] == ('attach', [])


@pytest.mark.asyncio
async def test_an_unframed_photo_the_project_holds_is_reported_duplicate_not_unframed(
    record_rows: Record,
) -> None:
    [first] = await _commit(_photo('held'))

    [again] = await _commit(_photo('held', frame=None))

    assert again.result.status == 'duplicate'
    assert again.result.image_id == first.result.image_id


@pytest.mark.asyncio
async def test_an_unframed_photo_whose_id_is_taken_is_reported_taken_not_unframed(
    record_rows: Record,
) -> None:
    taken = _photo('holder')
    await _commit(taken)

    [clash] = await _commit(_photo('clash', frame=None, image_id=taken.ctx.image_id))

    assert (clash.result.status, clash.result.error_kind) == ('failed', 'bulk_index')
    assert 'retry' in (clash.result.error or '')


@pytest.mark.parametrize(
    ('value', 'frame'),
    [(np.array([6], np.int32), 6), (np.array([0], np.int32), None), (np.array([9]), None),
     (np.array([1, 2], np.int32), None), (None, None)],
)  # fmt: skip
def test_only_one_frame_from_1_to_8_is_an_answered_frame(value: Any, frame: int | None) -> None:
    out = {} if value is None else {engine_out.FRAME: value}
    assert answered_frame(out) == frame


@pytest.mark.asyncio
async def test_a_re_detect_attaches_to_the_stored_photo_without_a_photo_row(
    record_rows: Record,
) -> None:
    stored = _photo('kept', [_item(1)])
    await _commit(stored)
    record_rows.calls.clear()
    again = _photo('kept', [_item(1), _item(4)], created=False)
    again.cids = ['kept-0', 'kept-new']

    [outcome] = await _commit(again)

    assert outcome.result.status == 'success'
    assert (outcome.result.crops_created, outcome.result.crops_updated) == (1, 1)
    assert outcome.created_ids == ['kept-new']
    assert ('insert_photos', []) in record_rows.calls
    assert ('lock_original_hashes', []) in record_rows.calls
    assert record_rows.item_ids_of(stored.ctx.image_id) == ['kept-0', 'kept-new']


@pytest.mark.asyncio
async def test_a_re_detect_of_a_photo_erased_meanwhile_fails(record_rows: Record) -> None:
    [outcome] = await _commit(_photo('gone', created=False))

    assert (outcome.result.status, outcome.result.error_kind) == ('failed', 'bulk_index')
    assert 'no longer stored' in (outcome.result.error or '')


@pytest.mark.asyncio
async def test_an_empty_group_opens_nothing(record_rows: Record) -> None:
    assert await commit_group(_service(), []) == []
    assert record_rows.calls == []


@pytest.mark.asyncio
async def test_a_group_that_fails_as_a_whole_runs_again_photo_by_photo(
    record_rows: Record, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sqlalchemy.exc import IntegrityError

    real = record_rows.insert_photos
    counted: list[str] = []

    async def refuse_groups(session: Any, project: Any, rows: Any) -> dict[str, int]:
        if len(rows) > 1:
            raise IntegrityError('INSERT INTO photos', {}, Exception('a row of the group'))
        return await real(session, project, rows)

    monkeypatch.setattr(ingest_index, 'insert_photos', refuse_groups)
    monkeypatch.setattr(
        ingest_index, 'count_batch_fallback', lambda stage, _e: counted.append(stage)
    )

    outcomes = await _commit(_photo('f1'), _photo('f2'))

    assert [o.result.status for o in outcomes] == ['success', 'success']
    assert counted == ['claim']
    assert len(record_rows.photos) == 2


@pytest.mark.parametrize('error', ['pool', 'connection'])
@pytest.mark.asyncio
async def test_a_lost_database_reaches_the_caller_and_is_not_retried_per_photo(
    record_rows: Record, monkeypatch: pytest.MonkeyPatch, error: str
) -> None:
    calls: list[int] = []

    async def down(*_a: Any) -> None:
        calls.append(1)
        if error == 'pool':
            raise PoolTimeoutError('QueuePool limit reached')
        raise OperationalError('SELECT 1', {}, Exception('server closed the connection'))

    monkeypatch.setattr(ingest_index, 'lock_imohashes', down)

    with pytest.raises((PoolTimeoutError, OperationalError)):
        await _commit(_photo('d1'), _photo('d2'))
    assert calls == [1]


def test_a_detectors_settings_are_json_for_the_analysers_hash() -> None:
    profile = DetectionProfile(
        name='primary',
        detector_model=A[0],
        detector_version=A[1],
        parent_classes=frozenset({'truck', 'car'}),
    )
    service = SimpleNamespace(profile=profile, later_profiles=(), suppression={})

    settings = ingest_objects.profile_settings(cast('Any', service))[A]

    assert settings['parent_classes'] == ['car', 'truck']
    assert config_sha256(settings)
