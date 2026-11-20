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

import psycopg
import pytest
from _storage_seed import analyser, detection, item, photo, wire

from src.core.exceptions import RequestRejectedError
from src.db.repos import claims as claims_repo
from src.db.session import async_session_factory, project_tx
from src.domain import claim_builders
from src.domain.claim_builders import ItemView
from src.services.classes import registry as registry_module
from src.services.curation.image_item_write import create_drawn_item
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
    assert ranks == [0, 1], 'one rank each, with no gap and no tie'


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
    return '\n'.join(r[0] for r in conn.execute('EXPLAIN ' + sql))


def test_the_siblings_of_a_photo_are_read_through_the_photo_key_index(seeded: Seeded) -> None:
    sql = f'SELECT item_key FROM items WHERE photo_key = ANY(ARRAY[{seeded.photo_key}]::bigint[])'
    with psycopg.connect(seeded.pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('ANALYZE items')
        conn.execute('SET enable_seqscan = off')
        plan = _plan(conn, sql)
    assert 'Index' in plan, plan
    assert 'Seq Scan' not in plan, plan


def test_the_claims_of_the_siblings_are_read_through_the_photo_claim_index(
    seeded: Seeded,
) -> None:
    sql = str(claims_repo._FOR_ITEMS).replace(':keys', f'ARRAY[{seeded.item_key}]::bigint[]')
    with psycopg.connect(seeded.pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('ANALYZE claims')
        conn.execute('SET enable_seqscan = off')
        plan = _plan(conn, sql)
    assert 'ix_claims_photo' in plan, plan
    assert 'Seq Scan on claims' not in plan, plan
