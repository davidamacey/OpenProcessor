"""The routes of the re-read and the vote refuse what the jobs do not do, before any job starts, and
the runs list pages by a cursor that holds a time and an id."""

from __future__ import annotations

import datetime as dt
import uuid
from types import SimpleNamespace

import pytest

from src.domain.item_filter import ItemFilter
from src.services.curation import region_text_jobs as jobs
from src.services.curation.list_cursor import CursorError, encode_cursor


PROJECT = uuid.UUID('00000000-0000-4000-8000-000000000001')
STARTED = dt.datetime(2026, 1, 1, 12, 0, 0, 123456, tzinfo=dt.UTC)


@pytest.mark.asyncio
async def test_a_reader_for_one_pass_is_refused_before_a_job_starts() -> None:
    with pytest.raises(jobs.RereadRefusedError) as refused:
        await jobs.start_reread(None, PROJECT, None, 'ocr', None)  # type: ignore[arg-type]
    assert refused.value.code == 'reader_override_unsupported'


@pytest.mark.asyncio
@pytest.mark.parametrize('field', ['region_text', 'item_text'])
async def test_a_filter_that_names_a_text_is_refused_before_a_job_starts(field: str) -> None:
    item_filter = ItemFilter(**{field: 'CANARYAAAA01'})
    with pytest.raises(jobs.RereadRefusedError) as refused:
        await jobs.start_reread(None, PROJECT, item_filter, None, None)  # type: ignore[arg-type]
    assert refused.value.code == 'identity_text_filter_refused'
    assert 'CANARY' not in str(refused.value)


@pytest.mark.asyncio
async def test_the_vote_runs_over_every_group_so_a_filter_is_refused() -> None:
    with pytest.raises(jobs.RereadRefusedError) as refused:
        await jobs.start_vote(None, PROJECT, ItemFilter(), None)  # type: ignore[arg-type]
    assert refused.value.code == 'vote_filter_unsupported'


def test_a_cursor_of_this_list_gives_back_its_time_and_id() -> None:
    run = uuid.UUID(int=5)
    cursor = encode_cursor(
        jobs.SORT_ID, [STARTED.isoformat(timespec='microseconds'), str(run)], {'total': 3}
    )
    assert jobs._after(cursor) == (STARTED, run)
    assert jobs._after(None) is None


def test_a_cursor_of_another_list_or_with_other_values_is_refused() -> None:
    with pytest.raises(CursorError):
        jobs._after(encode_cursor('crops', [STARTED.isoformat(), str(uuid.UUID(int=5))]))
    with pytest.raises(CursorError):
        jobs._after(encode_cursor(jobs.SORT_ID, ['not a time', 'not an id']))
    with pytest.raises(CursorError):
        jobs._after(encode_cursor(jobs.SORT_ID, []))


def test_a_run_is_served_with_codes_and_counts_only() -> None:
    row = SimpleNamespace(
        id=uuid.UUID(int=1),
        trigger='reread',
        reader='reader',
        reader_version='1',
        profile_config_id=None,
        profile_revision=None,
        job_id=uuid.UUID(int=2),
        started_at=STARTED,
        finished_at=None,
        created_by='job',
        counts={'queued': 4, 'skipped': 1},
    )
    wire = jobs._wire(row)
    assert (wire.trigger, wire.finished_at, wire.counts) == (
        'reread',
        None,
        {'queued': 4, 'skipped': 1},
    )
    assert wire.run_id == str(uuid.UUID(int=1))
