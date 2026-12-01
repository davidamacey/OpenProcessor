"""The re-read and the vote share one exclusive group, so no two writers touch the same readings.

A re-read while a vote is live is ``409 job_busy``, and the other way round. Docs:
https://www.postgresql.org/docs/current/indexes-partial.html (the ``uq_jobs_one_active`` partial
unique index that enforces the group).
"""

from __future__ import annotations

import pytest
from fixtures.job_rows import make_project

from src.config.job_kinds import KINDS
from src.config.queue import TaskQueues
from src.config.task_routes import ROUTES
from src.core.exceptions import RequestRejectedError
from src.db.session import async_session_factory
from src.domain.item_filter import ItemFilter
from src.services.curation.region_text_reread import TEXT_FIELDS, filter_has_text
from src.services.jobs.service import start_job


REREAD = 'region_text_reread'
VOTE = 'region_text_vote'
PURGE = 'identity_text_purge'


async def _start(kind: str, project):
    async with async_session_factory()() as session:
        return await start_job(session, kind, project, requested_by='test')


def test_both_kinds_share_one_group_over_the_whole_project() -> None:
    assert {KINDS[REREAD].exclusive_group, KINDS[VOTE].exclusive_group} == {'region_text_write'}
    assert KINDS[REREAD].exclusive_scope == KINDS[VOTE].exclusive_scope == ''


def test_the_purge_is_in_the_same_group_over_the_whole_project() -> None:
    assert KINDS[PURGE].exclusive_group == KINDS[REREAD].exclusive_group
    assert KINDS[PURGE].exclusive_scope == ''


def test_both_kinds_run_on_the_library_queue_and_are_routed_there() -> None:
    for kind in (REREAD, VOTE, PURGE):
        assert KINDS[kind].queue == TaskQueues.LIBRARY
        assert ROUTES[KINDS[kind].task_name] == TaskQueues.LIBRARY


def test_the_reread_is_pausable_and_runs_in_slices_the_others_are_not() -> None:
    """The re-read reads through the engine for as long as the library is big, so it yields the
    single library worker after a slice; the vote and the purge keep one delivery."""
    assert KINDS[REREAD].pausable is True
    assert KINDS[REREAD].slice_s == 600
    assert KINDS[REREAD].soft_limit_s > 600
    assert KINDS[VOTE].slice_s is None
    assert KINDS[PURGE].slice_s is None


def test_a_filter_with_text_would_put_a_reading_in_the_job_row() -> None:
    assert set(TEXT_FIELDS) <= set(ItemFilter.model_fields)
    assert filter_has_text(ItemFilter(region_text='CANARYAAAA01')) is True
    assert filter_has_text(ItemFilter(item_text='CANARYAAAA01')) is True
    assert filter_has_text(ItemFilter(class_names=['car'])) is False


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('first', 'second'), [(VOTE, REREAD), (REREAD, VOTE), (REREAD, PURGE), (PURGE, VOTE)]
)
async def test_a_start_while_the_other_kind_is_live_is_job_busy(
    pg, job_env, producer, wakes, first: str, second: str
) -> None:
    project = make_project(pg)
    await _start(first, project)
    with pytest.raises(RequestRejectedError) as busy:
        await _start(second, project)
    assert (busy.value.status_code, busy.value.detail['error']) == (409, 'job_busy')
