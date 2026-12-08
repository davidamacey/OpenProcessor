"""The training-set choice applied to the export, its counts and the lists, on a real database
(pending the wave run).

A small hand-built project: two versions of one detector (``primary@1``, ``primary@2``, the first
under two configurations), a person's box (no detector), an excluded object and a held-out one.
Each test states its rows from the objects below; the cohort, the written manifest and the counts
are read over the same rows and must agree.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import _storage_seed as seed
import psycopg
import pytest
from _item_read_support import fill_item_summary, new_project
from sqlalchemy import text

from src.db.queries.item_filter import item_filter_sql
from src.db.repos import export_counts as counts, export_reads as reads, item_reads
from src.db.repos.analysers import detector_analyser_ids
from src.db.session import async_session_factory, project_tx
from src.domain.item_filter import ItemFilter
from src.domain.training_choice import choice_document, detector_ref


if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

P1, P2 = 'primary@1', 'primary@2'


class World:
    """The project, the analyser ids and each object's ``item_key`` by name."""

    def __init__(self, pg: Any) -> None:
        self.pg = pg
        self.keys: dict[str, int] = {}
        with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
            self.project = new_project(conn)
            conn.execute(
                'INSERT INTO class_registries (project_id, next_class_id) VALUES (%s, 2)',
                (self.project,),
            )
            conn.execute(
                'INSERT INTO project_classes (project_id, class_id, name, name_key) '
                "SELECT %s, g, 'class ' || g, 'class_' || g FROM generate_series(0, 1) g",
                (self.project,),
            )
            self.a1 = seed.analyser(conn, name='primary', version='1')
            self.a2 = seed.analyser(conn, name='primary', version='2')
            conn.execute(
                'INSERT INTO analysers (kind, name, version, config_sha256) '
                "VALUES ('detector', 'primary', '1', %s)",
                ('d' * 64,),
            )
            self.a1_other_config = conn.execute(
                "SELECT analyser_id FROM analysers WHERE kind = 'detector' AND name = 'primary' "
                "AND version = '1' AND config_sha256 = %s",
                ('d' * 64,),
            ).fetchone()[0]  # type: ignore[index]
            self._objects(conn)
            fill_item_summary(conn, self.project)
            conn.execute('ANALYZE item_state')

    def _photo(self, conn: Any, name: str) -> int:
        return seed.photo(conn, self.project, name)

    def _object(
        self,
        conn: Any,
        name: str,
        photo_key: int,
        detector: int | None,
        *,
        class_id: int | None = 0,
        validated: bool = True,
        excluded: bool = False,
        reason: str | None = None,
        holdout: bool = False,
    ) -> None:
        key = seed.item(conn, self.project, photo_key, name)
        conn.execute(
            'INSERT INTO item_state (item_key, project_id, photo_key, crop_id, bbox, area, rank, '
            'geometry_source, geometry_revision, class_id, class_validated, excluded, '
            'excluded_reason, holdout, detector_analyser_id, region_revision, created_at, '
            'updated_at) SELECT i.item_key, i.project_id, i.photo_key, i.crop_id, %s, 0.2, 1, '
            "'detector', 0, %s, %s, %s, %s, %s, %s, 0, now(), now() FROM items i "
            'WHERE i.item_key = %s',
            (seed.BOX, class_id, validated, excluded, reason, holdout, detector, key),
        )
        self.keys[name] = key

    def _objects(self, conn: Any) -> None:
        # the same object boxed by two versions of one model: two objects, one per detector
        p1 = self._photo(conn, 'p1')
        self._object(conn, 'p1_v1', p1, self.a1)
        self._object(conn, 'p1_v2', p1, self.a2)
        # only version 2 found this one; under another configuration of version 1 the same
        p2 = self._photo(conn, 'p2')
        self._object(conn, 'p2_v2', p2, self.a2, class_id=1)
        p3 = self._photo(conn, 'p3')
        self._object(conn, 'p3_v1_config2', p3, self.a1_other_config, class_id=1)
        # a labelled object of version 1 and an unlabelled one of version 2 on one photo
        p4 = self._photo(conn, 'p4')
        self._object(conn, 'p4_v1', p4, self.a1)
        self._object(conn, 'p4_v2_unlabelled', p4, self.a2, class_id=None, validated=False)
        # a person's box has no detector: always in
        p5 = self._photo(conn, 'p5')
        self._object(conn, 'p5_person', p5, None)
        # held out under version 2
        p6 = self._photo(conn, 'p6')
        self._object(conn, 'p6_v2_holdout', p6, self.a2, holdout=True)
        # taken out by a person (an excluded object keeps its class and is never validated)
        p7 = self._photo(conn, 'p7')
        self._object(
            conn,
            'p7_left_out',
            p7,
            self.a1,
            validated=False,
            excluded=True,
            reason='left_out_of_training',
        )
        p8 = self._photo(conn, 'p8')
        self._object(
            conn, 'p8_blurry', p8, self.a2, validated=False, excluded=True, reason='blurry'
        )
        # not yet labelled by a person: in neither list
        p9 = self._photo(conn, 'p9')
        self._object(conn, 'p9_unlabelled', p9, self.a1, class_id=None, validated=False)

    def names(self, item_keys: Any) -> set[str]:
        by_key = {v: k for k, v in self.keys.items()}
        return {by_key[k] for k in item_keys}


@pytest.fixture(scope='module')
def world(pg: Any) -> World:
    return World(pg)


@pytest.mark.asyncio
async def test_a_detector_means_every_configuration_of_its_name_and_version(world: World) -> None:
    async with async_session_factory()() as session, project_tx(session, world.project):
        found = await detector_analyser_ids(
            session, [detector_ref(P1), detector_ref(P2), detector_ref('ghost@9')]
        )
        assert await detector_analyser_ids(session, []) == {}
    assert found == {P1: tuple(sorted((world.a1, world.a1_other_config))), P2: (world.a2,)}


async def _cohort(
    world: World, off: tuple[int, ...], item_filter: ItemFilter | None = None
) -> set[str]:
    async with async_session_factory()() as session, project_tx(session, world.project):
        cohort = await reads.export_cohort(
            session, world.project, item_filter, excluded_detector_ids=off
        )
        rows = (await session.execute(cohort)).all()
    return world.names(r.item_key for r in rows)


ALL_EXPORTABLE = {'p1_v1', 'p1_v2', 'p2_v2', 'p3_v1_config2', 'p4_v1', 'p5_person', 'p6_v2_holdout'}


@pytest.mark.asyncio
async def test_two_detectors_boxes_of_one_object_are_two_objects_each_following_its_detector(
    world: World,
) -> None:
    assert await _cohort(world, ()) == ALL_EXPORTABLE
    off_v2 = await _cohort(world, (world.a2,))
    assert off_v2 == {'p1_v1', 'p3_v1_config2', 'p4_v1', 'p5_person'}  # version 1 stays
    off_v1 = await _cohort(world, (world.a1, world.a1_other_config))
    assert off_v1 == {'p1_v2', 'p2_v2', 'p5_person', 'p6_v2_holdout'}


@pytest.mark.asyncio
async def test_a_re_detected_item_follows_its_current_detector(world: World) -> None:
    key = world.keys['p1_v1']
    with psycopg.connect(world.pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'UPDATE item_state SET detector_analyser_id = %s WHERE item_key = %s', (world.a2, key)
        )
        try:
            assert 'p1_v1' not in await _cohort(world, (world.a2,))
        finally:
            conn.execute(
                'UPDATE item_state SET detector_analyser_id = %s WHERE item_key = %s',
                (world.a1, key),
            )
    assert 'p1_v1' in await _cohort(world, (world.a2,))


async def _manifest(world: World, off: tuple[int, ...], path: Path) -> list[dict[str, Any]]:
    async with async_session_factory()() as session:
        async with project_tx(session, world.project):
            cohort = await reads.export_cohort(
                session, world.project, None, excluded_detector_ids=off
            )
        async with project_tx(session, world.project):
            await reads.write_export_manifest(session, cohort, path, excluded_detector_ids=off)
    return list(reads.read_manifest_rows(path))


@pytest.mark.asyncio
async def test_the_cohort_the_manifest_and_the_counts_agree_for_one_choice(
    world: World, tmp_path: Path
) -> None:
    for off in ((), (world.a2,)):
        rows = await _manifest(world, off, tmp_path / f'm{len(off)}.jsonl')
        cohort = await _cohort(world, off)
        async with async_session_factory()() as session, project_tx(session, world.project):
            total = await counts.count_exportable(session, world.project, excluded_detector_ids=off)
            validated, held = await counts.validated_counts_per_class(
                session, world.project, [0, 1], excluded_detector_ids=off
            )
        assert world.names(r['item_key'] for r in rows) == cohort
        assert (total.n, total.capped) == (len(cohort), False)
        by_class: dict[int, int] = {}
        for r in rows:
            by_class[r['class_id']] = by_class.get(r['class_id'], 0) + 1
        assert validated == {0: by_class.get(0, 0), 1: by_class.get(1, 0)}
        assert held == {0: sum(1 for r in rows if r['holdout'] and r['class_id'] == 0), 1: 0}


@pytest.mark.asyncio
async def test_a_switched_off_object_is_ignored_by_its_photos_accounting(
    world: World, tmp_path: Path
) -> None:
    def photo_items(rows: list[dict[str, Any]]) -> int:
        return next(r['photo_items'] for r in rows if r['item_key'] == world.keys['p4_v1'])

    # both of the photo's objects count while every detector is in; the version 2 one is ignored
    # (like an excluded one) when version 2 is off, so the photo is never partly labelled by it
    assert photo_items(await _manifest(world, (), tmp_path / 'a.jsonl')) == 2
    assert photo_items(await _manifest(world, (world.a2,), tmp_path / 'b.jsonl')) == 1
    for off, expected in (((), 1), ((world.a2,), 0)):
        async with async_session_factory()() as session, project_tx(session, world.project):
            unlabeled = await counts.unlabeled_on_exportable(
                session, world.project, excluded_detector_ids=off
            )
        assert unlabeled.n == expected


@pytest.mark.asyncio
async def test_a_held_out_object_of_a_switched_off_detector_leaves_the_test_split(
    world: World, tmp_path: Path
) -> None:
    on = await _manifest(world, (), tmp_path / 'on.jsonl')
    off = await _manifest(world, (world.a2,), tmp_path / 'off.jsonl')
    key = world.keys['p6_v2_holdout']
    assert any(r['item_key'] == key and r['holdout'] for r in on)
    assert not any(r['item_key'] == key for r in off)


@pytest.mark.asyncio
async def test_a_capped_count_says_so(world: World) -> None:
    async with async_session_factory()() as session, project_tx(session, world.project):
        total = await counts.count_exportable(
            session, world.project, cap=2, excluded_detector_ids=(world.a2,)
        )
    assert (total.n, total.capped) == (2, True)


async def _filtered(
    world: World,
    f: ItemFilter,
    *,
    excluded: tuple[int, ...] | None = None,
    include_excluded: bool = True,
) -> set[str]:
    """The objects the filter selects over ``item_state s`` (the list's own statement shape)."""
    async with async_session_factory()() as session, project_tx(session, world.project):
        scope = await item_reads.resolve_scope(
            session, world.project, f, excluded_detector_ids=excluded
        )
        where = item_filter_sql(f, scope, extra=[] if include_excluded else ['NOT s.excluded'])
        sql = 'SELECT s.item_key FROM item_state s WHERE s.project_id = :project'
        if where.where:
            sql += f' AND {where.where}'
        rows = await session.execute(text(sql), {'project': world.project, **where.params})
        return world.names(r[0] for r in rows)


def _set_choice(world: World, *ids: str) -> None:
    refs = [detector_ref(i) for i in ids]
    with psycopg.connect(world.pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'INSERT INTO project_settings (project_id, updated_by, training_set) '
            "VALUES (%s, 'test', %s::jsonb) ON CONFLICT (project_id) DO UPDATE SET training_set = EXCLUDED.training_set",
            (world.project, json.dumps(choice_document(refs))),
        )


@pytest.mark.asyncio
async def test_the_filters_give_the_sets_of_the_card(world: World) -> None:
    _set_choice(world, P2)
    try:
        in_set = await _filtered(world, ItemFilter(in_training_set=True))
        assert in_set == {'p1_v1', 'p3_v1_config2', 'p4_v1', 'p5_person'}
        out = await _filtered(world, ItemFilter(in_training_set=False))
        # an excluded object, and a validated object of the switched-off version; an object with no
        # class (p4_v2_unlabelled, p9) is in neither list
        assert out == {'p1_v2', 'p2_v2', 'p6_v2_holdout', 'p7_left_out', 'p8_blurry'}
        assert not out & in_set
        assert await _filtered(world, ItemFilter(detectors=[P2])) == {
            'p1_v2',
            'p2_v2',
            'p4_v2_unlabelled',
            'p6_v2_holdout',
            'p8_blurry',
        }
        assert await _filtered(world, ItemFilter(detectors=[P1])) == {
            'p1_v1',
            'p3_v1_config2',
            'p4_v1',
            'p7_left_out',
            'p9_unlabelled',
        }
        assert await _filtered(world, ItemFilter(detectors=['ghost@9'])) == set()
        assert await _filtered(world, ItemFilter(excluded_reason=['left_out_of_training'])) == {
            'p7_left_out'
        }
        assert await _filtered(
            world, ItemFilter(excluded_reason=['left_out_of_training', 'blurry'])
        ) == {'p7_left_out', 'p8_blurry'}
        assert (
            await _filtered(world, ItemFilter(excluded_reason=['blurry']), include_excluded=False)
            == set()
        )  # the browse hides excluded objects unless asked
    finally:
        _set_choice(world)


@pytest.mark.asyncio
async def test_an_in_training_set_filter_inside_an_export_uses_the_exports_own_ids(
    world: World,
) -> None:
    _set_choice(world, P2)  # the saved choice switches version 2 off ...
    try:
        f = ItemFilter(in_training_set=True)
        # ... but the export overrides it with version 1: the filter and the export agree
        selected = await _cohort(world, (world.a1, world.a1_other_config), f)
        assert selected == {'p1_v2', 'p2_v2', 'p6_v2_holdout', 'p5_person'}
    finally:
        _set_choice(world)


@pytest.mark.asyncio
async def test_a_person_puts_a_left_out_object_back_and_nothing_is_deleted(world: World) -> None:
    key = world.keys['p7_left_out']
    with psycopg.connect(world.pg.conninfo('super'), autocommit=True) as conn:
        before = conn.execute(
            'SELECT count(*) FROM item_state WHERE project_id = %s', (world.project,)
        ).fetchone()[0]  # type: ignore[index]
        assert 'p7_left_out' not in await _cohort(world, ())
        # what the restore claim and the fold leave: the decision the person made before stands again
        conn.execute(
            'UPDATE item_state SET excluded = false, excluded_reason = NULL, class_validated = true '
            'WHERE item_key = %s',
            (key,),
        )
        try:
            assert 'p7_left_out' in await _cohort(world, ())
        finally:
            conn.execute(
                "UPDATE item_state SET excluded = true, excluded_reason = 'left_out_of_training', "
                'class_validated = false WHERE item_key = %s',
                (key,),
            )
        after = conn.execute(
            'SELECT count(*) FROM item_state WHERE project_id = %s', (world.project,)
        ).fetchone()[0]  # type: ignore[index]
    assert before == after == len(world.keys)
