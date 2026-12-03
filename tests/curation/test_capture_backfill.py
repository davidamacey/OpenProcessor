"""The capture step of source_backfill: photos with no capture data get it on the record (CM-3)."""

from __future__ import annotations

from typing import Any, cast

import pytest

from curation.capture_backfill_fakes import READER, BackfillCtx, CaptureRecord, bind_backfill
from src.clients.photo_path_errors import PhotoPathError
from src.clients.photo_path_keys import file_key
from src.db.repos.analysers import LedgerEntry
from src.domain.capture_metadata import CaptureLocation, CaptureMetadata
from src.services.source_backfill import capture, job
from src.services.source_backfill.capture import CaptureOutageError
from src.tasks.runtime.context import JobResult


def _doc(**fields: Any) -> CaptureMetadata:
    return CaptureMetadata(exif_status='absent', **fields)


def _gps_doc() -> CaptureMetadata:
    return CaptureMetadata(
        exif_status='ok',
        taken_local='2024-03-05T14:22:11',
        taken_utc='2024-03-05T13:22:11',
        offset_minutes=60,
        time_source='exif_original',
        offset_source='exif_offset',
        location=CaptureLocation(47.5, 8.25),
        has_location=True,
    )


def _photo(front: Any, record: CaptureRecord, photo_key: int) -> str:
    key = file_key(front.put(f'p{photo_key}', b'x'))
    record.photos[photo_key] = key
    return key


def _entry(photo_key: int, state: str = 'done', reason: str | None = None) -> LedgerEntry:
    return LedgerEntry(photo_key, 'capture_parser', READER, state, reason)


@pytest.mark.asyncio
async def test_photos_without_capture_get_their_row_and_a_rerun_writes_nothing(
    photo_front: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = bind_backfill(monkeypatch, 'store')
    photo_front.captures[_photo(photo_front, record, 1)] = _gps_doc()
    photo_front.captures[_photo(photo_front, record, 2)] = _doc()
    key_c = _photo(photo_front, record, 3)
    photo_front.captures[key_c] = PhotoPathError(key_c, 'not_found', 'no such file')

    first = await job.run(BackfillCtx(['capture']))

    assert isinstance(first, JobResult)
    assert first.result is not None
    assert (first.result['capture_recorded'], first.result['capture_missing']) == (2, 1)
    a = record.captures[1]
    assert (a['lat'], a['lon'], a['location_precision']) == (47.5, 8.25, 'exact')
    assert a['taken_utc'].isoformat() == '2024-03-05T13:22:11'
    assert a['analyser_id'] == READER
    assert record.captures[2]['exif_status'] == 'absent'
    assert 3 not in record.captures
    assert record.ledger == {1: _entry(1), 2: _entry(2), 3: _entry(3, 'failed', 'not_found')}

    writes = record.capture_writes
    second = await job.run(BackfillCtx(['capture']))
    assert isinstance(second, JobResult)
    assert second.result is not None
    assert (second.result['capture_recorded'], second.result['capture_missing']) == (0, 1)
    assert record.capture_writes == writes
    assert [keys for call, keys in photo_front.calls][-1] == [key_c]


@pytest.mark.asyncio
async def test_a_drop_project_backfills_capture_without_any_coordinate(
    photo_front: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = bind_backfill(monkeypatch, 'drop')
    photo_front.captures[_photo(photo_front, record, 1)] = CaptureMetadata(
        exif_status='ok',
        camera_make='Acme',
        location=CaptureLocation(47.5, 8.25),
        has_location=True,
    )
    await job.run(BackfillCtx(['capture']))

    row = record.captures[1]
    assert row['camera_make'] == 'Acme'
    assert row['has_location'] is True
    assert (row['lat'], row['lon'], row['altitude_m'], row['location_precision']) == (
        None, None, None, None,
    )  # fmt: skip


@pytest.mark.asyncio
async def test_a_photo_whose_ingest_read_met_an_outage_is_read_again(
    photo_front: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = bind_backfill(monkeypatch, 'store')
    photo_front.captures[_photo(photo_front, record, 1)] = _doc(camera_make='Acme')
    record.ledger[1] = _entry(1, 'failed', 'unavailable')
    await job.run(BackfillCtx(['capture']))
    assert record.captures[1]['camera_make'] == 'Acme'
    assert record.ledger[1] == _entry(1)


@pytest.mark.asyncio
async def test_a_list_of_600_photos_is_one_capture_call_for_the_client_to_split(
    photo_front: Any,
) -> None:
    keys = [(n, file_key(photo_front.put(f'i{n:03}', b'x'))) for n in range(600)]
    for _n, key in keys:
        photo_front.captures[key] = _doc(camera_make='Acme')

    answers = await capture.read_captures(keys)

    assert [(call, len(asked)) for call, asked in photo_front.calls] == [('capture', 600)]
    assert len(answers) == 600


@pytest.mark.asyncio
async def test_the_walk_asks_the_front_once_a_page_between_two_transactions(
    photo_front: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = bind_backfill(monkeypatch, 'store')
    for n in range(1, capture.PAGE + 2):
        photo_front.captures[_photo(photo_front, record, n)] = _doc()
    ctx = BackfillCtx(['capture'])
    open_at_call: list[int] = []

    async def read(photos: Any) -> Any:
        open_at_call.append(ctx.open)
        return await capture.read_captures(photos)

    monkeypatch.setattr(job, 'read_captures', read)
    await job.run(ctx)
    assert open_at_call == [0, 0]
    assert [len(asked) for _call, asked in photo_front.calls] == [capture.PAGE, 1]
    assert ctx.checkpoints[0]['after'] == capture.PAGE
    assert len(record.captures) == capture.PAGE + 1


@pytest.mark.asyncio
async def test_consecutive_outage_items_stop_the_step_and_write_nothing_of_the_page(
    photo_front: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = bind_backfill(monkeypatch, 'store')
    for n in range(5):
        key = _photo(photo_front, record, n + 1)
        photo_front.captures[key] = PhotoPathError(
            key, 'failed', 'unavailable' if n % 2 else 'busy'
        )
    with pytest.raises(CaptureOutageError):
        await job.run(BackfillCtx(['capture']))
    assert record.captures == {}
    assert record.ledger == {}


@pytest.mark.asyncio
async def test_an_outage_item_between_good_ones_is_counted_and_does_not_stop_the_step(
    photo_front: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = bind_backfill(monkeypatch, 'store')
    for n in range(4):
        key = _photo(photo_front, record, n + 1)
        photo_front.captures[key] = (
            PhotoPathError(key, 'failed', 'busy') if n % 2 else _doc(camera_make='Acme')
        )
    result = await job.run(BackfillCtx(['capture']))
    assert isinstance(result, JobResult)
    assert result.result is not None
    assert (result.result['capture_recorded'], result.result['capture_unreadable']) == (2, 2)
    assert record.ledger[2] == _entry(2, 'failed', 'unavailable')


@pytest.mark.asyncio
async def test_the_start_route_passes_the_chosen_steps_as_job_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import uuid
    from types import SimpleNamespace

    from src.routers.curation import source_backfill as route
    from src.schemas.curation.source_backfill import SourceBackfillRequest

    seen: list[dict[str, Any]] = []

    async def start_job(
        _session: Any, _kind: str, _project: Any, *, params: dict[str, Any], **_kw: Any
    ) -> Any:
        seen.append(params)
        return SimpleNamespace(job=SimpleNamespace(id=uuid.uuid4()))

    monkeypatch.setattr(route, 'start_job', start_job)
    monkeypatch.setattr(route, 'current_project_id', uuid.uuid4)
    await route.start_source_backfill(cast('Any', None), None)
    await route.start_source_backfill(
        cast('Any', None), SourceBackfillRequest(steps=['location_purge'])
    )
    assert seen == [{}, {'steps': ['location_purge']}]
    for gone in ('frobnicate', 'content'):
        with pytest.raises(ValueError, match='steps'):
            SourceBackfillRequest(steps=[gone])


def _v2_doc() -> CaptureMetadata:
    return CaptureMetadata(
        exif_status='ok',
        has_location=True,
        location=CaptureLocation(
            47.5, 8.25, speed_mps=3.5, direction_ref='T', datum='WGS-84', heading_deg=10.0
        ),
        camera_serial='SN-0042',
        software='Editor 2',
        title='A title',
        caption='Two\nlines',
        keywords_read=('cat', 'dog'),
    )


def test_capture_row_carries_the_eight_version_two_columns() -> None:
    row = capture.capture_row(_v2_doc(), 'store', photo_key=1, analyser_id=9)
    assert (row['camera_serial'], row['software'], row['title'], row['caption']) == (
        'SN-0042',
        'Editor 2',
        'A title',
        'Two\nlines',
    )
    assert row['keywords_read'] == ['cat', 'dog']
    assert (row['gps_speed_mps'], row['gps_direction_ref'], row['gps_datum']) == (
        3.5,
        'T',
        'WGS-84',
    )


def test_capture_row_carries_the_content_identifier_of_a_live_photo() -> None:
    meta = CaptureMetadata(exif_status='ok', content_identifier='A-1')
    assert (
        capture.capture_row(meta, 'drop', photo_key=1, analyser_id=9)['content_identifier'] == 'A-1'
    )


def test_capture_row_carries_the_projection_of_a_360_photo() -> None:
    meta = CaptureMetadata(exif_status='ok', projection='equirectangular')
    assert (
        capture.capture_row(meta, 'drop', photo_key=1, analyser_id=9)['projection']
        == 'equirectangular'
    )
    plain = capture.capture_row(
        CaptureMetadata(exif_status='ok'), 'store', photo_key=1, analyser_id=9
    )
    assert plain['projection'] is None


def test_a_file_without_keywords_stores_null_not_an_empty_array() -> None:
    row = capture.capture_row(
        CaptureMetadata(exif_status='absent'), 'store', photo_key=1, analyser_id=9
    )
    assert row['keywords_read'] is None
    assert (row['gps_speed_mps'], row['gps_direction_ref'], row['gps_datum']) == (None,) * 3


@pytest.mark.parametrize('policy', ['drop', 'store_coarse'])
def test_the_policy_keeps_no_speed_direction_reference_or_datum(policy: str) -> None:
    row = capture.capture_row(_v2_doc(), policy, photo_key=1, analyser_id=9)
    assert (row['gps_speed_mps'], row['gps_direction_ref'], row['gps_datum']) == (None,) * 3
    assert row['camera_serial'] == 'SN-0042'
    assert row['has_location'] is True


def test_the_stamp_is_version_five_and_a_new_version_is_a_new_analyser() -> None:
    assert (capture.CAPTURE_PARSER_NAME, capture.CAPTURE_PARSER_VERSION) == ('capture', '5')


@pytest.mark.asyncio
async def test_the_reader_is_registered_under_its_version(monkeypatch: pytest.MonkeyPatch) -> None:
    bind_backfill(monkeypatch, 'store')
    asked: list[dict[str, Any]] = []

    async def register(_s: Any, **kw: Any) -> int:
        asked.append(kw)
        return READER

    monkeypatch.setattr(capture, 'get_or_create_analyser', register)
    await capture.capture_analyser(cast('Any', object()))
    assert asked == [{'kind': 'capture_parser', 'name': 'capture', 'version': '5', 'params': {}}]


@pytest.mark.asyncio
async def test_a_photo_with_the_current_stamp_is_not_read_again_and_an_older_stamp_is(
    photo_front: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = bind_backfill(monkeypatch, 'store')
    old_reader = READER - 1
    for photo_key in (1, 2):
        photo_front.captures[_photo(photo_front, record, photo_key)] = _gps_doc()
    record.ledger[1] = LedgerEntry(1, 'capture_parser', READER, 'done', None)
    record.ledger[2] = LedgerEntry(2, 'capture_parser', old_reader, 'done', None)

    await job.run(BackfillCtx(['capture']))

    assert sorted(record.captures) == [2]
    assert record.ledger[2] == _entry(2)


@pytest.mark.asyncio
async def test_adding_a_thousand_files_reads_only_those(
    photo_front: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = bind_backfill(monkeypatch, 'store')
    for photo_key in range(1, 1001):
        photo_front.captures[_photo(photo_front, record, photo_key)] = _doc()
    first = await job.run(BackfillCtx(['capture']))
    assert isinstance(first, JobResult)
    assert first.result is not None
    assert first.result['capture_recorded'] == 1000

    for photo_key in range(1001, 2001):
        photo_front.captures[_photo(photo_front, record, photo_key)] = _doc()
    calls_before = len(photo_front.calls)
    second = await job.run(BackfillCtx(['capture']))
    assert isinstance(second, JobResult)
    assert second.result is not None
    assert second.result['capture_recorded'] == 1000
    read = [key for _call, keys in photo_front.calls[calls_before:] for key in keys]
    assert sorted(read) == sorted(record.photos[k] for k in range(1001, 2001))
