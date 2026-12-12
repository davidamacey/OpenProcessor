"""The library's operations: the list and the undo of any of them."""

from __future__ import annotations

import asyncio
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest

from src.db.repos.records import create_label_operation
from src.db.session import async_session_factory, project_tx
from src.schemas.curation.library_organise import AnnotationSet, LibrarySelection
from src.services.curation.list_cursor import CursorError
from src.services.library import operations
from src.services.library.annotations import annotate_act, run_photo_act, trash_act


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))
from _library_organise_seed import OrganiseWorld, organise_world


pytestmark = [pytest.mark.db]


@pytest.fixture
def world(pg: Any, bound_async_engine: Any) -> OrganiseWorld:
    return organise_world(pg, 'ops', 4)


def _do(world: OrganiseWorld, act: Any, *indexes: int) -> Any:
    sel = LibrarySelection(image_ids=world.image_ids(*indexes))
    return asyncio.run(run_photo_act(world.project, act, sel, dry=False))


def _page(world: OrganiseWorld, **kw: Any) -> Any:
    async def go() -> Any:
        async with async_session_factory()() as session:
            return await operations.list_operations(session, world.project, **kw)

    return asyncio.run(go())


def _label_op(project: uuid.UUID) -> None:
    async def go() -> None:
        async with async_session_factory()() as session, project_tx(session, project):
            await create_label_operation(session, project, kind='label', created_by='a', params={})

    asyncio.run(go())


def test_the_list_is_newest_first_library_kinds_only_with_the_served_sentence(
    world: OrganiseWorld,
) -> None:
    older = _do(world, annotate_act(AnnotationSet(favourite=True)), 0, 1, 2)
    _label_op(world.project)
    newer = _do(world, trash_act(), 3)
    page = _page(world, cursor=None, limit=10)
    assert [o.op_id for o in page.operations] == [newer.op_id, older.op_id]
    assert [o.label for o in page.operations] == [
        'Moved 1 photo to the trash',
        'Added 3 photos to Favorites',
    ]
    assert next((o.kind, o.n_media, o.undone) for o in page.operations) == ('trash', 1, False)
    assert page.total == 2
    assert page.next_cursor is None


def test_the_list_pages_by_a_cursor(world: OrganiseWorld) -> None:
    ids = [_do(world, annotate_act(AnnotationSet(favourite=True)), i).op_id for i in range(3)]
    first = _page(world, cursor=None, limit=2)
    assert [o.op_id for o in first.operations] == [ids[2], ids[1]]
    assert first.next_cursor
    rest = _page(world, cursor=first.next_cursor, limit=2)
    assert [o.op_id for o in rest.operations] == [ids[0]]
    assert rest.next_cursor is None
    with pytest.raises(CursorError):
        _page(world, cursor='garbage', limit=2)


def test_undo_withdraws_only_its_own_claims_and_a_second_undo_changes_nothing(
    world: OrganiseWorld,
) -> None:
    keep = _do(world, annotate_act(AnnotationSet(favourite=True)), 0)
    gone = _do(world, trash_act(), 0, 1)
    undone = asyncio.run(operations.undo_operation(world.project, gone.op_id))
    assert (undone.dry_run, undone.n_media, undone.op_id, undone.job_id) == (
        False,
        2,
        gone.op_id,
        None,
    )
    assert world.state(world.keys[0])[0] is True
    assert world.state(world.keys[0])[4] is False
    assert world.live_claims(keep.op_id) == 1
    again = asyncio.run(operations.undo_operation(world.project, gone.op_id))
    assert again.n_media == 0
    assert _page(world, cursor=None, limit=10).operations[0].undone is True


def test_an_unknown_other_project_or_labelling_operation_is_not_found(
    pg: Any, world: OrganiseWorld
) -> None:
    other = organise_world(pg, 'ops-other', 2)
    foreign = _do(other, trash_act(), 0)
    _label_op(world.project)
    label_id = str(_page_labels(world))
    for op_id in (foreign.op_id, label_id, 'not-a-uuid', str(uuid.uuid4())):
        with pytest.raises(operations.OperationNotFoundError):
            asyncio.run(operations.undo_operation(world.project, op_id))


def _page_labels(world: OrganiseWorld) -> uuid.UUID:
    import psycopg

    with psycopg.connect(world.conninfo, autocommit=True) as conn:
        row = conn.execute(
            "SELECT id FROM label_operations WHERE project_id = %s AND kind = 'label'",
            (world.project,),
        ).fetchone()
    assert row is not None
    return row[0]


def _detail(world: OrganiseWorld, op_id: str, **kw: Any) -> Any:
    async def go() -> Any:
        async with async_session_factory()() as session:
            return await operations.operation_detail(session, world.project, op_id, **kw)

    return asyncio.run(go())


def test_the_list_keeps_only_the_kinds_asked(world: OrganiseWorld) -> None:
    fav = _do(world, annotate_act(AnnotationSet(favourite=True)), 0, 1)
    _do(world, trash_act(), 2)
    page = _page(world, cursor=None, limit=10, kinds=['annotate'])
    assert [o.op_id for o in page.operations] == [fav.op_id]
    assert page.total == 1
    assert page.undo_note == 'Undoing an older step keeps later changes to the same photos.'


def test_mine_keeps_the_operations_a_person_wrote_a_claim_for(
    pg: Any, world: OrganiseWorld
) -> None:
    import psycopg

    mine = _do(world, annotate_act(AnnotationSet(favourite=True)), 0)
    _do(world, trash_act(), 1)
    with psycopg.connect(world.conninfo, autocommit=True) as conn:
        conn.execute('SET session_replication_role = replica')
        conn.execute(
            'UPDATE claims SET actor_user_key = 7 WHERE op_id = %s', (uuid.UUID(mine.op_id),)
        )

    async def go() -> list[Any]:
        from src.db.repos.library_operations import list_library_operations

        async with async_session_factory()() as session, project_tx(session, world.project):
            return await list_library_operations(
                session, world.project, after=None, limit=10, user_key=7
            )

    assert [str(r.id) for r in asyncio.run(go())] == [mine.op_id]


def test_the_detail_pages_the_photos_the_operation_touched(world: OrganiseWorld) -> None:
    op = _do(world, annotate_act(AnnotationSet(favourite=True)), 0, 1, 2)
    first = _detail(world, op.op_id, cursor=None, limit=2)
    assert (first.label, first.n_media, first.undone) == ('Added 3 photos to Favorites', 3, False)
    assert len(first.photos) == 2
    assert first.next_cursor
    rest = _detail(world, op.op_id, cursor=first.next_cursor, limit=2)
    assert len(rest.photos) == 1
    assert rest.next_cursor is None
    shown = {t.image_id for t in [*first.photos, *rest.photos]}
    assert shown == set(world.image_ids(0, 1, 2))
    asyncio.run(operations.undo_operation(world.project, op.op_id))
    assert _detail(world, op.op_id, cursor=None, limit=5).undone is True
    assert len(_detail(world, op.op_id, cursor=None, limit=5).photos) == 3


def test_the_detail_of_another_library_or_a_labelling_operation_is_not_found(
    pg: Any, world: OrganiseWorld
) -> None:
    other = organise_world(pg, 'ops-detail-other', 2)
    foreign = _do(other, trash_act(), 0)
    _label_op(world.project)
    label_id = str(_page_labels(world))
    for op_id in (foreign.op_id, label_id, 'not-a-uuid', str(uuid.uuid4())):
        with pytest.raises(operations.OperationNotFoundError):
            _detail(world, op_id, cursor=None, limit=5)
