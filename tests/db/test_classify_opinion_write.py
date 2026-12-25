"""The classifier's writer on the real tables (pending the wave run: needs PostgreSQL 18).

A new answer replaces the earlier one, a name that is no class of the project included; a frozen test holdout item a
person moved keeps its class through a later run; and an opinion row without a class, which a combine merge copies,
does not blank one that has a class. The writer's own rules run with no database in
``tests/curation/test_classify_opinion_write.py``.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import psycopg
import pytest
import test_label_writes as labels
from _storage_seed import analyser, box4
from test_label_writes import Seeded

from src.db.repos.results import ResultWrite
from src.db.session import async_session_factory, project_tx
from src.domain import claim_builders
from src.domain.claim_builders import ItemView
from src.services.curation.ingest_classify_write import replace_opinions
from src.services.record.apply import apply
from src.services.record.context import fold_context


pytest_plugins = ['_records_world']
seeded = (
    labels.seeded
)  # the fixture of the labelling tests: a project, a registry, four folded items
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


def _classifier(seeded: Seeded) -> int:
    with psycopg.connect(seeded.pg.conninfo('super'), autocommit=True) as conn:
        return analyser(conn, kind='classifier', name='cls')


def _row(analyser_id: int, class_name: str | None, raw: str) -> dict[str, Any]:
    return {
        'analyser_id': analyser_id,
        'source': 'classifier',
        'class_name': class_name,
        'class_id_hint': None if class_name is None else 1,
        'outcome': 'model',
        'confidence': 0.9,
        'raw_class': raw,
        'op_id': None,
    }


def _replace(seeded: Seeded, answers: dict[int, dict[str, Any]]) -> None:
    async def write() -> None:
        async with async_session_factory()() as session, project_tx(session, seeded.project):
            await replace_opinions(
                session,
                seeded.project,
                stale=set(answers),
                answers=answers,
                context=await fold_context(session, seeded.project),
            )

    asyncio.run(write())


def _stored(seeded: Seeded, n: int) -> tuple[Any, ...] | None:
    with psycopg.connect(seeded.pg.conninfo('super'), autocommit=True) as conn:
        return conn.execute(
            'SELECT class_name, raw_class FROM class_opinions '
            "WHERE item_key = %s AND source = 'classifier'",
            (seeded.items[n],),
        ).fetchone()


def _move(seeded: Seeded, n: int) -> None:
    """A person's ``POST /crops/move`` after the freeze: the class is the machine's again, read up to the freeze."""
    with psycopg.connect(seeded.pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            'SELECT i.photo_key, s.bbox FROM items i JOIN item_state s USING (item_key) '
            'WHERE i.item_key = %s',
            (seeded.items[n],),
        ).fetchone()
    assert row is not None
    view = ItemView(crop_id=seeded.crops[n], photo_key=row[0], frame=1, bbox=box4(row[1]))

    async def write() -> None:
        async with async_session_factory()() as session, project_tx(session, seeded.project):
            await apply(
                session,
                seeded.project,
                claims=claim_builders.move_to_cluster(
                    view,
                    partition_id=str(uuid.uuid4()),
                    cluster_uid=str(uuid.uuid4()),
                    op_id=str(uuid.uuid4()),
                ),
                item_keys=[seeded.items[n]],
                context=await fold_context(session, seeded.project),
            )

    asyncio.run(write())


def test_a_known_name_then_an_unknown_one_leaves_only_the_unknown_one(seeded: Seeded) -> None:
    cls, item = _classifier(seeded), seeded.items[0]
    _replace(seeded, {item: _row(cls, 'truck', 'truck')})
    assert seeded.state(0)['class_source'] == 'cls_model'

    _replace(seeded, {item: _row(cls, None, 'sports car')})

    assert _stored(seeded, 0) == (None, 'sports car')
    assert seeded.state(0)['class_source'] != 'cls_model'


def test_a_later_run_leaves_a_frozen_item_a_person_moved_as_it_was(seeded: Seeded) -> None:
    cls, item = _classifier(seeded), seeded.items[0]
    _replace(seeded, {item: _row(cls, 'truck', 'truck')})
    seeded.set_holdout(0)
    _move(seeded, 0)
    before = seeded.state(0)
    assert before['class_source'] == 'cls_model'  # the answer of before the freeze

    _replace(seeded, {item: _row(cls, 'car', 'car')})

    assert seeded.state(0) == before
    assert _stored(seeded, 0) == ('truck', 'truck')


def test_an_opinion_row_without_a_class_does_not_blank_the_classifiers_row_in_an_upsert(
    seeded: Seeded,
) -> None:
    """What ``combine``'s merge writes for the incoming item's opinions: an upsert of its rows onto the target."""
    cls, item = _classifier(seeded), seeded.items[0]
    _replace(seeded, {item: _row(cls, 'truck', 'truck')})

    async def merge() -> None:
        async with async_session_factory()() as session, project_tx(session, seeded.project):
            await apply(
                session,
                seeded.project,
                results=[
                    ResultWrite(
                        'class_opinions', [{'item_key': item, **_row(cls, None, 'sports car')}]
                    )
                ],
                item_keys=[item],
                context=await fold_context(session, seeded.project),
            )

    asyncio.run(merge())

    assert _stored(seeded, 0) == ('truck', 'truck')
