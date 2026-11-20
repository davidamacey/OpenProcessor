"""The freeze pulls the near-duplicates of a held-out item into the holdout with it."""

from __future__ import annotations

import uuid
from typing import Any, cast

import psycopg
import pytest

from src.core.exceptions import RequestRejectedError
from src.services.near_duplicates import holdout
from src.services.near_duplicates.build import full_build

from .engine import Library, basis, make_env, make_library, near
from .fake_opensearch import FakeNearDupOpenSearch


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound')]

ITEMS = 'op_prj_nd__items'
GROUPS = {'i1': 0, 'i2': 0, 'i3': 0, 'i4': 1, 'i5': 1, 'i6': 2}
"""Which direction each item (and its photo) stands in: i1, i2, i3 are crops of one vehicle seen in
three frames, i4 and i5 are near-duplicates of each other, i6 is alone."""


def _vectors(dim: int) -> dict[str, list[float]]:
    d = basis(3, dim)
    return {
        name: d[g].tolist() if name == 'i6' else near(d[g], seed)
        for seed, (name, g) in enumerate(GROUPS.items(), 1)
    }


class _SeqNoOpenSearch(FakeNearDupOpenSearch):
    """The stand-in with the ``_seq_no`` an OCC write reads, and a conflict switch."""

    conflict: set[str] = set()

    async def mget(
        self, *, body: dict[str, Any], index: str | None = None, **kw: Any
    ) -> dict[str, Any]:
        if 'ids' in body:
            return await super().mget(index=index or '', body=body, **kw)
        out = []
        for ref in body['docs']:
            source = self.docs[ref['_index']].get(ref['_id'])
            out.append(
                {'_id': ref['_id'], 'found': source is not None, '_source': source,
                 '_seq_no': 1, '_primary_term': 1}
            )  # fmt: skip
        return {'docs': out}

    async def bulk(self, *, body: list[dict[str, Any]], **kw: Any) -> dict[str, Any]:
        keep, items = [], []
        for action, payload in zip(body[::2], body[1::2], strict=True):
            if action['update']['_id'] in self.conflict:
                items.append({'update': {'status': 409}})
            else:
                keep += [action, payload]
        done = await super().bulk(body=keep, **kw)
        return {'items': items + done['items']}


async def _built(pg, project) -> tuple[Any, Library, _SeqNoOpenSearch]:
    """Photos p1..p6 and one item i1..i6 on each; the image level is built first (the item level
    groups inside its leak groups). The client holds the flags the freeze writes, by crop id."""
    lib = await make_library(pg, project)
    lib.add_photos({f'p{n}': v for n, v in enumerate(_vectors(lib.frame.dim).values(), 1)})
    items = _vectors(lib.item.dim)
    lib.add_items({name: (f'p{n}', v, 'car') for n, (name, v) in enumerate(items.items(), 1)})
    await full_build(await make_env(pg, lib))
    client = _SeqNoOpenSearch({ITEMS: {lib.crop_wire(n): {} for n in items}})
    env = await make_env(pg, lib, level='item', holdout=client, holdout_index=ITEMS)
    await full_build(env)
    return env, lib, client


async def test_a_near_duplicate_of_a_selected_item_is_held_out_and_counted(pg, project) -> None:
    env, lib, _ = await _built(pg, project)
    async with env.scope() as session:
        closure = await holdout.leak_closure(session, project, {lib.crop_wire('i1')})

    assert closure.moved_ids == tuple(sorted(lib.crop_wire(n) for n in ('i2', 'i3')))
    assert {m.anchor_item_id for m in closure.moves} == {lib.items['i1']}
    # the other pair has no selected member: unchanged
    assert not {lib.crop_wire(n) for n in ('i4', 'i5', 'i6')} & set(closure.moved_ids)


async def test_the_moves_and_the_freeze_record_are_written(pg, project) -> None:
    env, lib, _ = await _built(pg, project)
    async with env.scope() as session:
        closure = await holdout.leak_closure(session, project, {lib.crop_wire('i1')})
        freeze_id = _make_freeze(pg, project)
        await holdout.record_closure(session, project, freeze_id, closure)

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        rows = conn.execute(
            'SELECT item_id, anchor_item_id, freeze_id, run_id FROM holdout_near_dup_moves '
            'WHERE project_id = %s ORDER BY item_id',
            (project,),
        ).fetchall()
        freeze = conn.execute(
            'SELECT moved_by_near_dup, near_dup_item_run_id, near_dup_image_run_id '
            'FROM holdout_freezes WHERE id = %s',
            (freeze_id,),
        ).fetchone()
    assert [(r[0], r[1]) for r in rows] == [
        (lib.items['i2'], lib.items['i1']),
        (lib.items['i3'], lib.items['i1']),
    ]
    assert {r[2] for r in rows} == {freeze_id}
    assert freeze is not None
    assert freeze[0] == 2
    assert freeze[1] == closure.item_run_id


async def test_an_item_without_a_near_duplicate_moves_nothing(pg, project) -> None:
    env, lib, _ = await _built(pg, project)
    async with env.scope() as session:
        closure = await holdout.leak_closure(session, project, {lib.crop_wire('i6')})
    assert closure.moves == ()


async def test_a_project_without_an_item_run_moves_nothing(project, pg_registry) -> None:
    from .conftest import scope_for

    async with scope_for(project)() as session:
        closure = await holdout.leak_closure(session, project, {uuid.uuid4().hex})
    assert closure.moves == ()
    assert closure.item_run_id is None


async def test_the_flag_goes_through_the_occ_writer(pg, project) -> None:
    client = _SeqNoOpenSearch({ITEMS: {n: {} for n in ('i1', 'i2', 'i3')}})
    await holdout.flag_held_out(cast('Any', client), ITEMS, ['i1', 'i2'])
    assert client.docs[ITEMS]['i1']['test_holdout'] is True
    assert client.docs[ITEMS]['i2']['test_holdout'] is True
    assert 'test_holdout' not in client.docs[ITEMS]['i3']


async def test_a_conflicting_write_refuses_the_freeze() -> None:
    client = _SeqNoOpenSearch({ITEMS: {n: {} for n in ('i1', 'i2', 'i3')}})
    client.conflict = {'i2'}
    with pytest.raises(RequestRejectedError) as raised:
        await holdout.flag_held_out(cast('Any', client), ITEMS, ['i1', 'i2'])
    assert raised.value.status_code == 502


def _make_freeze(pg, project):
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return conn.execute(  # type: ignore[index]
            'INSERT INTO holdout_freezes (project_id, is_current, source, item_count, frozen_by) '
            "VALUES (%s, true, 'manual', 3, 'test') RETURNING id",
            (project,),
        ).fetchone()[0]
