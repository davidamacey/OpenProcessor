"""Draw an object against a real PostgreSQL (pending the wave run).

A project with a class registry (car) and one photo with one detected item is written through
``create_drawn_item``: the item, its operation row and its claims are one transaction, a retry of the
same request id meets the item that exists, and the whole photo is folded again because a new item
changes the ranks. The plan tests (rule 9 of the lane rules) check the two reads the draw runs inside
the photo lock to find the freeze the photo's items are held out by; the gate runs them at the
chapter's size (``ANALYZE`` first).
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING, Any

import numpy as np
import psycopg
import pytest
from _app_plan import app_explain
from _plan_seed import claims, library, neighbour
from _research_seed import make_project
from _storage_seed import analyser, detection, item, photo, wire
from fixtures.seed_cache import Seed, seed_handle

from src.config.project_context import current_project
from src.core.exceptions import RequestRejectedError
from src.db import vector_ddl
from src.db.repos import claims as claims_repo, reindex_reads
from src.db.session import async_session_factory, project_tx
from src.domain import claim_builders
from src.domain.claim_builders import ItemView
from src.domain.embedding_spaces import Target
from src.domain.item_geometry import crop_revision
from src.services.classes import registry as registry_module
from src.services.curation import item_embed_inline
from src.services.curation.image_item_write import create_drawn_item
from src.services.curation.item_geometry import edit_geometry
from src.services.curation.label_undo import item_by_id
from src.services.curation.reprocess_gpu_embed import StoredBoxVectors
from src.services.projects.lifecycle import create_vector_tables
from src.services.record.apply import apply
from src.services.record.context import fold_context


if TYPE_CHECKING:
    from collections.abc import Sequence

pytest_plugins = ['_records_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

BOX = [0.2, 0.2, 0.6, 0.6]


class Seeded:
    def __init__(self, pg: Any, project: uuid.UUID, photo_key: int, item_key: int) -> None:
        self.pg = pg
        self.project = project
        self.photo_key = photo_key
        self.item_key = item_key
        self.image_id = wire(project, 'p0').hex
        self.detected_crop = wire(project, 'i0').hex

    def rows(self, sql: str, params: Sequence[Any] = ()) -> list[tuple[Any, ...]]:
        with psycopg.connect(self.pg.conninfo('super'), autocommit=True) as conn:
            return conn.execute(sql, tuple(params)).fetchall()

    def state_of(self, crop_id: str) -> dict[str, Any]:
        [row] = self.rows(
            'SELECT s.class_id, s.class_validated, s.class_source, s.holdout, s.rank, s.bbox '
            'FROM item_state s JOIN items i ON i.item_key = s.item_key WHERE i.crop_id = %s',
            [uuid.UUID(crop_id)],
        )
        keys = ('class_id', 'class_validated', 'class_source', 'holdout', 'rank', 'bbox')
        return dict(zip(keys, row, strict=True))

    def claim_kinds(self, crop_id: str) -> list[str]:
        return [
            r[0]
            for r in self.rows(
                'SELECT kind FROM claims WHERE subject_crop_id = %s ORDER BY claim_id',
                [uuid.UUID(crop_id)],
            )
        ]

    def operations(self, kind: str) -> list[tuple[Any, ...]]:
        return self.rows(
            'SELECT status, params FROM label_operations WHERE project_id = %s AND kind = %s',
            [self.project, kind],
        )

    def item_count(self) -> int:
        return self.rows('SELECT count(*) FROM items WHERE photo_key = %s', [self.photo_key])[0][0]


@pytest.fixture
def seeded(pg_env: Any, world: uuid.UUID, monkeypatch: pytest.MonkeyPatch) -> Seeded:
    """The bound project, with a registry of one class and one photo with one detected item, folded."""
    # the draw reads the project's class registry; the autouse in-memory stand-in is replaced by the real one
    monkeypatch.setattr(registry_module, '_registries', {})
    project = world
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'INSERT INTO class_registries (project_id, next_class_id) VALUES (%s, 1)', (project,)
        )
        conn.execute(
            'INSERT INTO project_classes (project_id, class_id, name, name_key) '
            "VALUES (%s, 0, 'car', 'car')",
            (project,),
        )
        det = analyser(conn, name='primary')
        photo_key = photo(conn, project, 'p0')
        item_key = item(conn, project, photo_key, 'i0')
        detection(conn, project, photo_key, item_key, det)

    async def fold() -> None:
        async with async_session_factory()() as session, project_tx(session, project):
            await apply(
                session,
                project,
                item_keys=[item_key],
                context=await fold_context(session, project),
            )

    asyncio.run(fold())
    return Seeded(pg_env, project, photo_key, item_key)


def _draw(seeded: Seeded, request_id: uuid.UUID, **kw: Any) -> Any:
    args: dict[str, Any] = {
        'image_id': seeded.image_id,
        'bbox': BOX,
        'class_name': 'car',
        'request_id': request_id,
    }
    return asyncio.run(create_drawn_item(**{**args, **kw}))


def _refusal(seeded: Seeded, request_id: uuid.UUID, **kw: Any) -> RequestRejectedError:
    with pytest.raises(RequestRejectedError) as refused:
        _draw(seeded, request_id, **kw)
    return refused.value


def test_a_drawn_item_is_stored_with_its_claims_its_class_and_one_operation(
    seeded: Seeded,
) -> None:
    drawn = _draw(seeded, uuid.uuid4())

    assert drawn.created is True
    crop_id = str(drawn.item['crop_id'])
    assert seeded.claim_kinds(crop_id)[0] == 'item_drawn'
    assert 'class_set' in seeded.claim_kinds(crop_id)
    state = seeded.state_of(crop_id)
    assert (state['class_id'], state['class_validated']) == (0, True)
    assert [round(v, 6) for v in state['bbox']] == BOX
    [(status, params)] = seeded.operations('draw')
    assert status == 'written'
    assert params['count'] == 1
    assert seeded.item_count() == 2


def test_a_retry_of_the_same_request_meets_the_item_and_writes_nothing_more(
    seeded: Seeded,
) -> None:
    request_id = uuid.uuid4()
    first = _draw(seeded, request_id)
    claims_before = seeded.claim_kinds(str(first.item['crop_id']))
    again = _draw(seeded, request_id)

    assert again.created is False
    assert again.item['crop_id'] == first.item['crop_id']
    assert seeded.claim_kinds(str(first.item['crop_id'])) == claims_before
    assert len(seeded.operations('draw')) == 1
    assert seeded.item_count() == 2


def test_the_same_request_with_another_box_is_refused_with_the_stored_item(
    seeded: Seeded,
) -> None:
    request_id = uuid.uuid4()
    first = _draw(seeded, request_id)
    refused = _refusal(seeded, request_id, bbox=[0.1, 0.1, 0.3, 0.3])

    assert refused.status_code == 409
    assert refused.detail['error'] == 'request_id_reused'
    assert refused.detail['item']['crop_id'] == first.item['crop_id']
    assert seeded.item_count() == 2


def test_an_unknown_class_and_an_unknown_image_are_refused_and_leave_no_operation_behind(
    seeded: Seeded,
) -> None:
    unknown_class = _refusal(seeded, uuid.uuid4(), class_name='unicorn')
    assert (unknown_class.status_code, unknown_class.detail['error']) == (422, 'unknown_class')
    unknown_image = _refusal(seeded, uuid.uuid4(), image_id=uuid.uuid4().hex)
    assert (unknown_image.status_code, unknown_image.detail['error']) == (404, 'image_not_found')

    assert seeded.operations('draw') == []
    assert seeded.item_count() == 1


def test_a_new_item_ranks_the_whole_photo_again(seeded: Seeded) -> None:
    drawn = _draw(seeded, uuid.uuid4())

    ranks = sorted(
        seeded.state_of(c)['rank'] for c in (seeded.detected_crop, str(drawn.item['crop_id']))
    )
    assert ranks == [1, 2], 'one rank each, with no gap and no tie'


def test_an_item_drawn_on_a_photo_whose_items_are_held_out_is_held_out_too(
    seeded: Seeded,
) -> None:
    async def freeze() -> None:
        view = ItemView(
            crop_id=seeded.detected_crop,
            photo_key=seeded.photo_key,
            frame=1,
            bbox=tuple(BOX),  # type: ignore[arg-type]
        )
        async with async_session_factory()() as session, project_tx(session, seeded.project):
            await apply(
                session,
                seeded.project,
                claims=claim_builders.holdout_freeze(
                    view, freeze_id='freeze-1', machine_class=None, op_id=str(uuid.uuid4())
                ),
                item_keys=[seeded.item_key],
                context=await fold_context(session, seeded.project),
            )

    asyncio.run(freeze())
    drawn = _draw(seeded, uuid.uuid4())

    assert seeded.state_of(str(drawn.item['crop_id']))['holdout'] is True
    assert 'holdout_frozen' in seeded.claim_kinds(str(drawn.item['crop_id']))


# --- plan tests: the reads the draw runs inside the photo lock ---------------------------------


def _plan(conn: Any, sql: str) -> str:
    return '\n'.join(r[0] for r in app_explain(conn, 'EXPLAIN ' + sql))


def _seed_plan(conn: psycopg.Connection) -> dict[str, Any]:
    project = make_project(conn, f'drw-{uuid.uuid4().hex[:8]}')
    library(conn, project)
    claims(conn, project)
    claims(conn, neighbour(conn))
    conn.execute('ANALYZE')
    found = conn.execute(
        'SELECT item_key, photo_key FROM items WHERE project_id = %s '
        'ORDER BY item_key OFFSET 50000 LIMIT 1',
        (project,),
    ).fetchone()
    assert found is not None
    return {'item_key': found[0], 'photo_key': found[1]}


PG_SEED = Seed(_seed_plan, defer_foreign_keys=('photos', 'items', 'item_state', 'claims'))


@pytest.fixture(scope='module')
def planner(pg: Any) -> Any:
    """``(connection, item key, photo key)`` of a project at the size a library holds with a claim on
    every photo, another project's rows beside it; analysed, no planner option set."""
    handle = seed_handle(pg, PG_SEED)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        yield conn, handle['item_key'], handle['photo_key']


def test_the_siblings_of_a_photo_are_read_through_the_photo_key_index(planner: Any) -> None:
    conn, _item_key, photo_key = planner
    plan = _plan(
        conn, f'SELECT item_key FROM items WHERE photo_key = ANY(ARRAY[{photo_key}]::bigint[])'
    )
    assert 'Index' in plan, plan
    assert 'Seq Scan' not in plan, plan


def test_the_claims_of_the_siblings_are_read_through_the_photo_claim_index(planner: Any) -> None:
    conn, item_key, _photo_key = planner
    plan = _plan(conn, str(claims_repo._FOR_ITEMS).replace(':keys', f'ARRAY[{item_key}]::bigint[]'))
    assert 'ix_claims_photo' in plan, plan
    assert 'Seq Scan on claims' not in plan, plan


class Engine:
    """The frame engine as the inline embed meets it: one vector per call, the boxes it was asked for
    kept; ``during`` runs once inside the first call (a person editing while the engine works)."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.boxes: list[list[float]] = []
        self.during: Any = None

    async def embed(self, _route: Any, _file: Any, boxes: Any, *, frame: bool) -> StoredBoxVectors:
        assert frame is False
        self.boxes.append([float(v) for v in boxes[0]])
        if self.during is not None:
            during, self.during = self.during, None
            await during()
        return StoredBoxVectors(None, np.full((1, self.dim), 0.5, np.float32))


class VectorWorld:
    def __init__(self, seeded: Seeded, engine: Engine, table: str) -> None:
        self.seeded = seeded
        self.engine = engine
        self.table = table

    def vectors(self) -> list[tuple[Any, ...]]:
        return self.seeded.rows(f'SELECT subject_key, input_rev FROM {self.table}')  # nosec B608


@pytest.fixture
def vector_world(seeded: Seeded, monkeypatch: pytest.MonkeyPatch) -> VectorWorld:
    """The project with its vector tables and a stand-in engine; the photo has the hash and the key the
    engine reads it by."""
    record = current_project().record
    assert record.lock_key is not None
    asyncio.run(create_vector_tables(record))
    [(dim, space_key)] = seeded.rows(
        'SELECT dim, space_key FROM embedding_spaces '
        "WHERE project_id = %s AND target = 'item' AND role = 'primary'",
        [seeded.project],
    )
    with psycopg.connect(seeded.pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'UPDATE photos SET content_sha256 = %s, storage_key = %s WHERE photo_key = %s',
            (bytes(32), 'source/tests/p0.jpg', seeded.photo_key),
        )
    engine = Engine(dim)

    async def _guard(*_targets: Any) -> None:
        return None

    monkeypatch.setattr(item_embed_inline, 'app_embed_route', lambda: object())
    monkeypatch.setattr(item_embed_inline, 'embed_on_gpu', engine.embed)
    monkeypatch.setattr(item_embed_inline, 'require_encoder_for', _guard)
    table = vector_ddl.qualified(record.lock_key, 'item', space_key)
    return VectorWorld(seeded, engine, table)


def _item_key(seeded: Seeded, crop_id: str) -> int:
    [(key,)] = seeded.rows('SELECT item_key FROM items WHERE crop_id = %s', [uuid.UUID(crop_id)])
    return int(key)


def test_a_drawn_item_is_embedded_in_the_request_against_the_token_of_its_box(
    vector_world: VectorWorld,
) -> None:
    seeded = vector_world.seeded
    drawn = _draw(seeded, uuid.uuid4())

    assert (drawn.embed.state, drawn.embed.message) == ('embedded', None)
    assert vector_world.vectors() == [
        (_item_key(seeded, str(drawn.item['crop_id'])), crop_revision(BOX))
    ]
    assert [round(v, 6) for v in vector_world.engine.boxes[0]] == BOX


def test_a_moved_box_replaces_its_vector_with_one_of_the_new_revision(
    vector_world: VectorWorld,
) -> None:
    seeded = vector_world.seeded
    drawn = _draw(seeded, uuid.uuid4())
    crop_id = str(drawn.item['crop_id'])
    drawn_revision = drawn.item['geometry_revision']

    moved = asyncio.run(
        edit_geometry(
            crop_id,
            bbox=[0.1, 0.1, 0.5, 0.5],
            expected_revision=drawn_revision,
            drop_region_box_ids=[],
        )
    )

    assert moved.embed.state == 'embedded'
    assert vector_world.vectors() == [
        (_item_key(seeded, crop_id), crop_revision([0.1, 0.1, 0.5, 0.5]))
    ]


def test_a_box_moved_again_while_the_engine_ran_keeps_only_the_newer_vector(
    vector_world: VectorWorld,
) -> None:
    seeded = vector_world.seeded
    drawn = _draw(seeded, uuid.uuid4())
    crop_id = str(drawn.item['crop_id'])
    drawn_revision = drawn.item['geometry_revision']

    async def second_edit() -> None:
        await edit_geometry(
            crop_id,
            bbox=[0.3, 0.3, 0.7, 0.7],
            expected_revision=drawn_revision + 1,
            drop_region_box_ids=[],
        )

    async def first_edit() -> Any:
        vector_world.engine.during = second_edit
        return await edit_geometry(
            crop_id,
            bbox=[0.1, 0.1, 0.5, 0.5],
            expected_revision=drawn_revision,
            drop_region_box_ids=[],
        )

    # the first edit writes the next revision; its engine call lets a second write the one after
    moved = asyncio.run(first_edit())

    assert moved.embed.state == 'deferred'
    assert moved.embed.message == item_embed_inline.MOVED_AGAIN_MESSAGE
    assert vector_world.vectors() == [
        (_item_key(seeded, crop_id), crop_revision([0.3, 0.3, 0.7, 0.7]))
    ]


def _fold_claims(seeded: Seeded, item_key: int, drafts: Any) -> None:
    async def write() -> None:
        async with async_session_factory()() as session, project_tx(session, seeded.project):
            await apply(
                session,
                seeded.project,
                claims=drafts,
                item_keys=[item_key],
                context=await fold_context(session, seeded.project),
            )

    asyncio.run(write())


def _view(seeded: Seeded, crop_id: str) -> ItemView:
    x1, y1, x2, y2 = seeded.state_of(crop_id)['bbox']
    return ItemView(crop_id=crop_id, photo_key=seeded.photo_key, frame=1, bbox=(x1, y1, x2, y2))


def _revision_now(seeded: Seeded, item_key: int) -> int:
    """What the reindex guard and the combine copy compare a stored item vector's ``input_rev`` with."""

    async def read() -> int:
        async with async_session_factory()() as session, project_tx(session, seeded.project):
            now = await reindex_reads.current_revisions(
                session, seeded.project, Target.ITEM, [item_key]
            )
        return now[item_key]

    return asyncio.run(read())


def test_a_label_or_a_freeze_leaves_the_vector_current(vector_world: VectorWorld) -> None:
    seeded = vector_world.seeded
    drawn = _draw(seeded, uuid.uuid4())
    crop_id = str(drawn.item['crop_id'])
    key = _item_key(seeded, crop_id)
    [(_, stored)] = vector_world.vectors()
    assert _revision_now(seeded, key) == stored

    view = _view(seeded, crop_id)
    _fold_claims(
        seeded,
        key,
        claim_builders.label(view, class_name='car', class_id_hint=0, op_id=str(uuid.uuid4())),
    )
    _fold_claims(
        seeded,
        key,
        claim_builders.holdout_freeze(
            view, freeze_id='f-1', machine_class=None, op_id=str(uuid.uuid4())
        ),
    )

    assert _revision_now(seeded, key) == stored, 'the crop is the same pixels'


def test_a_moved_box_makes_the_stored_vector_stale_until_it_is_replaced(
    vector_world: VectorWorld,
) -> None:
    seeded = vector_world.seeded
    drawn = _draw(seeded, uuid.uuid4())
    crop_id = str(drawn.item['crop_id'])
    key = _item_key(seeded, crop_id)
    [(_, stored)] = vector_world.vectors()
    seen: list[int] = []

    async def read_now() -> None:
        async with async_session_factory()() as session, project_tx(session, seeded.project):
            now = await reindex_reads.current_revisions(session, seeded.project, Target.ITEM, [key])
        seen.append(now[key])

    vector_world.engine.during = read_now
    asyncio.run(
        edit_geometry(
            crop_id,
            bbox=[0.1, 0.1, 0.5, 0.5],
            expected_revision=drawn.item['geometry_revision'],
            drop_region_box_ids=[],
        )
    )

    assert len(seen) == 1
    assert seen[0] != stored, 'the box moved while the old vector was still stored'
    assert vector_world.vectors() == [(key, seen[0])]


def test_a_redetect_that_moves_the_box_makes_the_vector_stale_and_changes_the_thumbnail_key(
    vector_world: VectorWorld,
) -> None:
    """A label pins the box; a re-detect then finds another one; clearing the class unpins the item,
    so the box becomes the re-detected one with no claim of the pinning kinds to count."""
    seeded = vector_world.seeded
    crop_id, key = seeded.detected_crop, seeded.item_key
    view = _view(seeded, crop_id)
    _fold_claims(
        seeded,
        key,
        claim_builders.label(view, class_name='car', class_id_hint=0, op_id=str(uuid.uuid4())),
    )
    with psycopg.connect(seeded.pg.conninfo('super'), autocommit=True) as conn:
        newer = analyser(conn, name='primary', version='2')
        detection(conn, seeded.project, seeded.photo_key, key, newer, box='{0.12,0.1,0.52,0.5}')
    _fold_claims(seeded, key, [])
    assert [round(v, 2) for v in seeded.state_of(crop_id)['bbox']] == [0.1, 0.1, 0.5, 0.5]

    assert asyncio.run(item_embed_inline.embed_item_inline(crop_id)).state == 'embedded'
    [(_, stored)] = vector_world.vectors()
    before = asyncio.run(item_by_id(crop_id))['thumbnail_url']
    assert _revision_now(seeded, key) == stored

    _fold_claims(seeded, key, claim_builders.clear_class(view, hidden=(), op_id=str(uuid.uuid4())))

    assert [round(v, 2) for v in seeded.state_of(crop_id)['bbox']] == [0.12, 0.1, 0.52, 0.5]
    assert _revision_now(seeded, key) != stored, 'the crop moved: its vector is not its vector'
    assert asyncio.run(item_by_id(crop_id))['thumbnail_url'] != before


def test_a_retried_draw_finds_the_current_vector_and_does_not_call_the_engine_again(
    vector_world: VectorWorld,
) -> None:
    request_id = uuid.uuid4()
    first = _draw(vector_world.seeded, request_id)
    assert len(vector_world.engine.boxes) == 1

    retried = _draw(vector_world.seeded, request_id)

    assert retried.created is False
    assert (retried.embed.state, retried.embed.message) == ('embedded', None)
    assert len(vector_world.engine.boxes) == 1
    assert vector_world.vectors() == [
        (
            _item_key(vector_world.seeded, str(first.item['crop_id'])),
            crop_revision(BOX),
        )
    ]
