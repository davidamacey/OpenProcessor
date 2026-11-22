"""The location-purge step: every stored position is brought within the policy, counts only (CM-4)."""

from __future__ import annotations

from typing import Any

import pytest

from curation.capture_backfill_fakes import BackfillCtx, CaptureRecord, bind_backfill
from src.services.source_backfill import job, location_purge
from src.tasks.runtime.context import JobResult


def _row(photo_key: int, lat: float | None, lon: float | None, **extra: Any) -> dict[str, Any]:
    located = lat is not None
    return {
        'photo_key': photo_key,
        'analyser_id': 5,
        'exif_status': 'ok',
        'has_location': True,
        'lat': lat,
        'lon': lon,
        'altitude_m': 410.0 if located else None,
        'location_accuracy_m': 4.0 if located else None,
        'heading_deg': 90.0 if located else None,
        'location_precision': 'exact' if located else None,
        'gps_speed_mps': 3.5 if located else None,
        'gps_direction_ref': 'T' if located else None,
        'gps_datum': 'WGS-84' if located else None,
        'camera_make': 'Acme',
        **extra,
    }


def _seed(record: CaptureRecord, *rows: dict[str, Any]) -> None:
    for row in rows:
        record.photos[row['photo_key']] = f'k{row["photo_key"]}'
        record.captures[row['photo_key']] = row


_POSITION = (
    'lat', 'lon', 'altitude_m', 'location_accuracy_m', 'heading_deg', 'location_precision',
    'gps_speed_mps', 'gps_direction_ref', 'gps_datum',
)  # fmt: skip


@pytest.mark.asyncio
async def test_a_switch_to_drop_removes_every_position_field_and_a_rerun_writes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = bind_backfill(monkeypatch, 'drop')
    _seed(record, _row(1, 47.123456, 8.987654), _row(2, -33.9, 151.2), _row(3, None, None))
    record.photos[4] = 'k4'  # a photo with no capture row at all

    first = await job.run(BackfillCtx(['location_purge']))

    assert isinstance(first, JobResult)
    assert first.result is not None
    assert first.result['location_purged'] == 2
    for key in (1, 2):
        row = record.captures[key]
        assert {f: row[f] for f in _POSITION} == dict.fromkeys(_POSITION)
        assert row['has_location'] is True
        assert row['camera_make'] == 'Acme'
    assert '47.12' not in str(first.result)

    writes = record.capture_writes
    second = await job.run(BackfillCtx(['location_purge']))
    assert isinstance(second, JobResult)
    assert second.result is not None
    assert second.result['location_purged'] == 0
    assert record.capture_writes == writes


@pytest.mark.asyncio
async def test_a_switch_to_store_coarse_rounds_exact_positions_and_leaves_coarse_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = bind_backfill(monkeypatch, 'store_coarse')
    coarse = _row(
        2, 10.0, 20.0, location_precision='coarse', altitude_m=None, location_accuracy_m=None,
        heading_deg=None, gps_speed_mps=None, gps_direction_ref=None, gps_datum=None,
    )  # fmt: skip
    _seed(record, _row(1, 47.123456, 8.987654), coarse)

    first = await job.run(BackfillCtx(['location_purge']))

    assert isinstance(first, JobResult)
    assert first.result is not None
    assert first.result['location_purged'] == 1
    row = record.captures[1]
    assert (row['lat'], row['lon'], row['location_precision']) == (47.12, 8.99, 'coarse')
    assert (row['altitude_m'], row['location_accuracy_m'], row['heading_deg']) == (None,) * 3
    assert (row['gps_speed_mps'], row['gps_direction_ref'], row['gps_datum']) == (None,) * 3
    assert record.captures[2] == coarse


@pytest.mark.asyncio
async def test_store_leaves_everything_and_reads_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    record = bind_backfill(monkeypatch, 'store')
    _seed(record, _row(1, 47.1, 8.9))
    await job.run(BackfillCtx(['location_purge']))
    assert record.pages == []
    assert (record.captures[1]['lat'], record.captures[1]['lon']) == (47.1, 8.9)


@pytest.mark.asyncio
async def test_the_walk_is_paged_and_the_first_page_waits_for_every_cached_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = bind_backfill(monkeypatch, 'drop')
    waits: list[int] = []

    async def settle() -> None:
        waits.append(1)

    monkeypatch.setattr(job, 'settle', settle)
    monkeypatch.setattr(location_purge, 'PURGE_BATCH', 2)
    _seed(record, _row(1, 1.5, 2.5), _row(2, 1.5, 2.5), _row(3, 1.5, 2.5))
    ctx = BackfillCtx(['location_purge'])
    result = await job.run(ctx)
    assert isinstance(result, JobResult)
    assert result.result is not None
    assert result.result['location_purged'] == 3
    assert waits == [1]
    assert record.pages == [2, 2, 2]
    assert [c['purge_after'] for c in ctx.checkpoints] == [2, 3]

    resumed = BackfillCtx(['location_purge'], resume_from=ctx.checkpoints[0])
    await job.run(resumed)
    assert waits == [1]


@pytest.mark.asyncio
async def test_the_purge_reads_the_stored_policy_not_this_workers_cached_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An earlier job in the same worker cached `store`; the switch to `drop` was stored after."""
    record = bind_backfill(monkeypatch, 'store')

    async def read(*, fresh: bool = False) -> tuple[str, int]:
        return ('drop', 2) if fresh else ('store', 1)

    monkeypatch.setattr(job, 'read_location_policy', read)
    _seed(record, _row(1, 1.5, 2.5))
    await job.run(BackfillCtx(['location_purge']))
    assert record.captures[1]['lat'] is None, 'the purge ran under the stale cached policy'


@pytest.mark.asyncio
async def test_an_unknown_step_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    bind_backfill(monkeypatch, 'drop')
    for step in ('frobnicate', 'content'):
        with pytest.raises(job.UnknownStepError):
            await job.run(BackfillCtx([step]))


def test_a_purged_row_is_what_ingest_stores_under_the_policy() -> None:
    from src.domain.capture_metadata import CaptureLocation, CaptureMetadata
    from src.services.source_backfill.capture import capture_row

    meta = CaptureMetadata(
        exif_status='ok',
        has_location=True,
        location=CaptureLocation(
            47.123456, 8.987654, 410.0, 4.0, 90.0, speed_mps=3.5, direction_ref='T', datum='WGS-84'
        ),
    )
    stored = capture_row(meta, 'store', photo_key=1, analyser_id=5)
    for policy in ('drop', 'store_coarse'):
        assert location_purge.within_policy(stored, policy) == capture_row(
            meta, policy, photo_key=1, analyser_id=5
        )
