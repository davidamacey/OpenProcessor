"""Marks on photos: one photo, a selection, the 200-photo inline bound and the job above it, undo."""

from __future__ import annotations

import asyncio
import datetime as dt
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest

from src.db.repos.library_annotations import PhotoMarks
from src.schemas.curation.library_organise import AnnotationSet, LibrarySelection
from src.services.library import annotations as photo_acts, operations
from src.services.library.annotations import (
    INLINE_MAX_PHOTOS,
    annotate_act,
    continue_bulk_op,
    restore_act,
    run_photo_act,
    trash_act,
)


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))
from _library_organise_seed import OrganiseWorld, organise_world


def _plan(act: photo_acts.PhotoAct, marks: PhotoMarks) -> list[str]:
    return sorted(d.kind.value for d in act.plan(marks, 1, None).values())


def test_a_photo_already_at_the_value_gets_no_claim() -> None:
    act = annotate_act(AnnotationSet(favourite=True, pick='pick'))
    assert _plan(act, PhotoMarks()) == ['favourite_set', 'pick_set']
    assert _plan(act, PhotoMarks(favourite=True)) == ['pick_set']
    assert _plan(act, PhotoMarks(favourite=True, pick='pick')) == []


def test_a_null_field_is_not_asked_and_an_empty_set_is_refused() -> None:
    assert annotate_act(AnnotationSet(favourite=None, hidden=True)).asked == {'hidden': True}
    with pytest.raises(ValueError, match='at least one field'):
        annotate_act(AnnotationSet(favourite=None))


def test_trash_and_restore_move_only_what_is_on_the_other_side() -> None:
    gone = PhotoMarks(trashed_at=dt.datetime(2026, 1, 1, tzinfo=dt.UTC))
    assert _plan(trash_act(), PhotoMarks()) == ['trashed']
    assert _plan(trash_act(), gone) == []
    assert _plan(restore_act(), gone) == ['untrashed']
    assert _plan(restore_act(), PhotoMarks()) == []


pytestmark_db = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


@pytest.fixture
def world(pg: Any, bound_async_engine: Any, monkeypatch: pytest.MonkeyPatch) -> OrganiseWorld:
    from src.services.jobs import dispatch as dispatching

    monkeypatch.setattr(dispatching, 'dispatch', lambda _kind, _job_id: None)
    return organise_world(pg, 'annotate', INLINE_MAX_PHOTOS + 61)


def _sel(world: OrganiseWorld, *indexes: int) -> LibrarySelection:
    return LibrarySelection(image_ids=world.image_ids(*indexes))


def _act(
    world: OrganiseWorld, act: photo_acts.PhotoAct, sel: LibrarySelection, *, dry: bool = False
):
    return asyncio.run(run_photo_act(world.project, act, sel, dry=dry))


@pytest.mark.db
def test_each_mark_of_one_photo_is_one_operation_and_undo_restores_it(world: OrganiseWorld) -> None:
    key = world.keys[0]
    wanted = {'favourite': True, 'pick': 'reject', 'archived': True, 'hidden': True}
    ops = [
        _act(world, annotate_act(AnnotationSet(**{field: value})), _sel(world, 0))
        for field, value in wanted.items()
    ]
    assert [o.n_photos for o in ops] == [1, 1, 1, 1]
    assert world.state(key)[:4] == (True, 'reject', True, True)
    for op in reversed(ops):
        undone = asyncio.run(operations.undo_operation(world.project, op.op_id))
        assert undone.n_media == 1
    assert world.state(key)[:4] == (False, 'none', False, False)


@pytest.mark.db
def test_a_selection_of_ids_and_a_filter_is_one_operation(world: OrganiseWorld) -> None:
    out = _act(world, trash_act(), LibrarySelection(image_ids=world.image_ids(*range(70))))
    assert out.n_photos == 70
    both = LibrarySelection(
        image_ids=world.image_ids(0, 1),
        filter={'visibility': 'default'},
    )
    done = _act(world, annotate_act(AnnotationSet(favourite=True)), both)
    assert done.op_id is not None
    assert done.job_id is None
    assert done.n_photos == len(world.keys) - 70 + 2
    assert world.live_claims(done.op_id) == done.n_photos


@pytest.mark.db
def test_nothing_to_change_records_no_operation_and_a_dry_run_writes_nothing(
    world: OrganiseWorld,
) -> None:
    act = annotate_act(AnnotationSet(favourite=True))
    assert _act(world, act, _sel(world, 0, 1), dry=True).n_photos == 2
    assert world.state(world.keys[0])[0] is False
    first = _act(world, act, _sel(world, 0))
    again = _act(world, act, _sel(world, 0, 1))
    assert (first.n_photos, again.n_photos) == (1, 1), 'the photo already at the value is skipped'
    none = _act(world, act, _sel(world, 0, 1))
    assert (none.n_photos, none.op_id, none.changes) == (0, None, {})


@pytest.mark.db
def test_undo_keeps_a_later_edit(world: OrganiseWorld) -> None:
    first = _act(world, annotate_act(AnnotationSet(favourite=True)), _sel(world, 0, 1))
    _act(world, annotate_act(AnnotationSet(favourite=False)), _sel(world, 1))
    asyncio.run(operations.undo_operation(world.project, first.op_id))
    assert world.state(world.keys[0])[0] is False
    assert world.state(world.keys[1])[0] is False, (
        'a later edit is kept, not reverted to the old value'
    )


@pytest.mark.db
def test_more_than_the_inline_bound_starts_a_job_that_resumes_after_a_kill(
    world: OrganiseWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.library import query

    monkeypatch.setattr(query, 'SELECTION_CHUNK', 100)
    everything = LibrarySelection(filter={'visibility': 'default'})
    started = _act(world, annotate_act(AnnotationSet(favourite=True)), everything)
    assert started.job_id is not None
    assert started.changes == {}
    assert started.n_photos == len(world.keys)
    assert world.state(world.keys[0])[0] is False, 'the request wrote nothing: the job does'
    op = uuid.UUID(started.op_id)
    chunks = iter([False, True])
    killed = asyncio.run(continue_bulk_op(world.project, op, cancelled=lambda: next(chunks)))
    assert killed.complete is False
    assert killed.n_photos == 100
    asyncio.run(continue_bulk_op(world.project, op, cancelled=lambda: False))
    assert all(world.state(k)[0] for k in world.keys)
    assert world.live_claims(started.op_id) == len(world.keys), 'a replay appended nothing twice'


@pytest.mark.db
def test_the_month_counts_equal_a_group_by_after_1000_random_acts_and_an_undo(
    pg: Any, bound_async_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import random

    import psycopg
    from _library_gf_seed import TIMELINE_NOW, timeline_of_rows
    from _storage_seed import analyser

    from src.db.repos.state import store_states
    from src.db.session import async_session_factory, project_tx
    from src.services.jobs import dispatch as dispatching

    monkeypatch.setattr(dispatching, 'dispatch', lambda _kind, _job_id: None)
    small = organise_world(pg, 'months', 40)
    start = dt.datetime(2018, 1, 1, tzinfo=dt.UTC).replace(tzinfo=None)
    with psycopg.connect(small.conninfo, autocommit=True) as conn:
        parser = analyser(conn, kind='capture_parser', name='capture', version='2')
    capture = [
        {
            'photo_key': k,
            'analyser_id': parser,
            'taken_local': start + dt.timedelta(days=40 * n),
            'exif_status': 'ok',
        }
        for n, k in enumerate(small.keys[::2])
    ]

    async def seed_dates() -> None:
        async with async_session_factory()() as session, project_tx(session, small.project):
            await store_states(session, small.project, capture=capture)

    asyncio.run(seed_dates())
    rng = random.Random(11)
    acts = [
        lambda: annotate_act(AnnotationSet(favourite=rng.random() < 0.6)),
        lambda: annotate_act(AnnotationSet(hidden=rng.random() < 0.5)),
        lambda: annotate_act(AnnotationSet(archived=rng.random() < 0.5)),
        trash_act,
        restore_act,
    ]
    last = None
    for _ in range(1000):
        picked = rng.sample(range(len(small.keys)), rng.randint(1, 5))
        out = _act(small, rng.choice(acts)(), _sel(small, *picked))
        last = out.op_id or last
    assert last is not None
    asyncio.run(operations.undo_operation(small.project, last))
    with psycopg.connect(small.conninfo, autocommit=True) as conn:
        assert conn.execute(TIMELINE_NOW, (small.project,)).fetchall() == timeline_of_rows(
            conn, small.project
        )
