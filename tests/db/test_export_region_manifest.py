"""The single-class export's region manifest on a real database (pending the wave run).

One project of 20,000 photos with one item each, cut four ways by item key: ``detected`` with an
accepted box, ``false_positive`` with its box, ``no_region_visible`` (5,000 empty frames, more than
the 3,000-item pool floor, so the sample is a real cut) and ``verify_rejected`` (not exported).
The group reads the file back against the table: the cohort and its holdout and class narrowing,
the empty-frame sample (same seed, same sample; another seed, another sample) and the transaction.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _item_read_support import new_project, seed_items

from src.db.repos import export_reads as repo
from src.db.session import async_session_factory, project_tx


if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

PHOTOS = 20_000
POSITIVE = ('detected',)
HARD = ('false_positive',)
EMPTY = ('no_region_visible',)


@pytest.fixture(scope='module')
def world(pg: Any) -> tuple[Any, uuid.UUID]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = new_project(conn)
        seed_items(conn, project, PHOTOS)
        conn.execute(
            'INSERT INTO class_registries (project_id, next_class_id) VALUES (%s, 5)', (project,)
        )
        conn.execute(
            'INSERT INTO project_classes (project_id, class_id, name, name_key) '
            "SELECT %s, g, 'class ' || g, 'class_' || g FROM generate_series(0, 4) g",
            (project,),
        )
        # a region verdict is independent of the class verdict: the cut is by item key alone
        conn.execute(
            'UPDATE item_state SET region_status = CASE item_key %% 4 WHEN 0 THEN %s WHEN 1 THEN %s '
            'WHEN 2 THEN %s ELSE %s END, holdout = (item_key %% 40 = 0) WHERE project_id = %s',
            ('detected', 'false_positive', 'no_region_visible', 'verify_rejected', project),
        )
        conn.execute(
            'INSERT INTO box_state (project_id, item_key, box_id, bbox, state, ordinal) '
            "SELECT project_id, item_key, 'b1', '{0.1,0.1,0.5,0.5}', "
            "CASE region_status WHEN 'detected' THEN 'accepted' ELSE 'false_positive' END, 0 "
            "FROM item_state WHERE project_id = %s AND region_status IN ('detected', 'false_positive')",
            (project,),
        )
        conn.execute('ANALYZE item_state')
        conn.execute('ANALYZE box_state')
    return pg, project


def _scalar(pg: Any, sql: str, *params: Any) -> Any:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return conn.execute(sql, params).fetchone()[0]  # type: ignore[index]


def _keys(pg: Any, sql: str, *params: Any) -> list[int]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return [r[0] for r in conn.execute(sql, params)]


async def _write(
    project: uuid.UUID,
    path: Path,
    *,
    seed: int = 42,
    ratio: float = 0.1,
    class_ids: tuple[int, ...] = (),
    negatives: bool = False,
    with_identity_text: bool = False,
) -> int:
    async with async_session_factory()() as session, project_tx(session, project):
        return await repo.write_region_manifest(
            session,
            project,
            path,
            statuses=(*POSITIVE, *HARD),
            empty_statuses=EMPTY,
            class_ids=class_ids,
            excluded_detector_ids=(),
            empty_bg_ratio=ratio,
            sample_seed=seed,
            negatives_project=project if negatives else None,
            with_identity_text=with_identity_text,
        )


def _by_status(path: Path) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for row in repo.read_manifest_rows(path):
        out.setdefault(row['region_status'], []).append(row)
    return out


@pytest.mark.asyncio
async def test_the_region_manifest_holds_the_positive_and_false_positive_items_with_their_boxes(
    world: Any, tmp_path: Path
) -> None:
    pg, project = world
    await _write(project, tmp_path / 'm.jsonl', ratio=0.0)
    rows = list(repo.read_manifest_rows(tmp_path / 'm.jsonl'))
    expected = _scalar(
        pg,
        'SELECT count(*) FROM item_state WHERE project_id = %s '
        "AND region_status IN ('detected', 'false_positive')",
        project,
    )
    assert len(rows) == expected == PHOTOS // 2
    keys = [r['item_key'] for r in rows]
    assert keys == sorted(keys)
    assert {r['region_status'] for r in rows} == {'detected', 'false_positive'}
    for r in rows:
        want = 'accepted' if r['region_status'] == 'detected' else 'false_positive'
        assert [(b['state'], b['bbox']) for b in r['boxes']] == [(want, [0.1, 0.1, 0.5, 0.5])]
        assert r['photo_key'], r
        assert r['storage_key'], r
        assert {'stratum', 'hard_negative'} <= set(r), r


@pytest.mark.asyncio
async def test_the_held_out_items_travel_in_the_region_rows(world: Any, tmp_path: Path) -> None:
    pg, project = world
    await _write(project, tmp_path / 'm.jsonl', ratio=0.0)
    held = {r['item_key'] for r in repo.read_manifest_rows(tmp_path / 'm.jsonl') if r['holdout']}
    expected = set(
        _keys(
            pg,
            'SELECT item_key FROM item_state WHERE project_id = %s AND holdout '
            "AND region_status IN ('detected', 'false_positive')",
            project,
        )
    )
    assert held == expected
    assert held


@pytest.mark.asyncio
async def test_the_region_manifest_is_narrowed_to_the_parent_classes(
    world: Any, tmp_path: Path
) -> None:
    pg, project = world
    await _write(project, tmp_path / 'm.jsonl', ratio=0.0, class_ids=(1, 3))
    rows = list(repo.read_manifest_rows(tmp_path / 'm.jsonl'))
    expected = _scalar(
        pg,
        'SELECT count(*) FROM item_state WHERE project_id = %s AND class_id IN (1, 3) '
        "AND region_status IN ('detected', 'false_positive')",
        project,
    )
    assert len(rows) == expected > 0
    assert {r['class_id'] for r in rows} == {1, 3}


@pytest.mark.asyncio
async def test_the_empty_sample_is_the_baseline_pool_cut_by_the_hash_of_the_item_key(
    world: Any, tmp_path: Path
) -> None:
    pg, project = world
    await _write(project, tmp_path / 'm.jsonl', ratio=0.1)
    groups = _by_status(tmp_path / 'm.jsonl')
    boxed = len(groups['detected'])  # 5,000 items with an accepted box: 500 wanted, pool 3,000
    pool = [r['item_key'] for r in groups['no_region_visible']]
    assert len(pool) == max(round(boxed * 0.1) * 6, 3000) == 3000
    expected = _keys(
        pg,
        'SELECT item_key FROM item_state WHERE project_id = %s '
        "AND region_status = 'no_region_visible' "
        'ORDER BY hashint8extended(item_key, 42), item_key LIMIT 3000',
        project,
    )
    assert pool == expected


@pytest.mark.asyncio
async def test_the_same_seed_gives_the_same_empty_sample_and_another_seed_another(
    world: Any, tmp_path: Path
) -> None:
    _, project = world
    await _write(project, tmp_path / 'a.jsonl', seed=7)
    await _write(project, tmp_path / 'b.jsonl', seed=7)
    await _write(project, tmp_path / 'c.jsonl', seed=8)
    a, b, c = (
        [r['item_key'] for r in _by_status(tmp_path / f'{n}.jsonl')['no_region_visible']]
        for n in 'abc'
    )
    assert a == b
    assert set(a) != set(c)
    assert len(a) == len(c) == 3000


@pytest.mark.asyncio
async def test_no_empty_sample_is_read_when_the_ratio_is_zero(world: Any, tmp_path: Path) -> None:
    _, project = world
    await _write(project, tmp_path / 'm.jsonl', ratio=0.0)
    assert 'no_region_visible' not in _by_status(tmp_path / 'm.jsonl')


@pytest.mark.asyncio
async def test_the_region_manifest_carries_the_negative_frames_and_leaves_no_transaction_open(
    world: Any, tmp_path: Path
) -> None:
    pg, project = world
    await _write(project, tmp_path / 'm.jsonl', ratio=0.0, negatives=True)
    assert repo.read_negative_rows(tmp_path / 'm.jsonl') == []
    assert (
        _scalar(
            pg,
            'SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() '
            "AND state LIKE 'idle in transaction%%' AND pid <> pg_backend_pid()",
        )
        == 0
    )


@pytest.mark.asyncio
async def test_a_box_carries_its_reading_only_when_the_export_asks_for_it(
    world: Any, tmp_path: Path
) -> None:
    """The reading is the box's stored text, tier, reader and the readers' agreement, from the same
    records read the boxes come from; off, the manifest holds no reading and not the text."""
    pg, project = world
    marker = 'ZZ99QQ8LEAK'
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'UPDATE box_state SET text = %s, text_tier = %s, text_reader = %s, text_choice = %s '
            "WHERE project_id = %s AND state = 'accepted'",
            (marker, 'confident', 'identity_text_reader', 'readers_agree', project),
        )
    try:
        await _write(project, tmp_path / 'off.jsonl', ratio=0.0)
        await _write(project, tmp_path / 'on.jsonl', ratio=0.0, with_identity_text=True)
        assert marker not in (tmp_path / 'off.jsonl').read_text(encoding='utf-8')
        detected = _by_status(tmp_path / 'on.jsonl')['detected']
        assert detected
        for row in detected:
            assert [b['reading'] for b in row['boxes']] == [
                {
                    'text': marker,
                    'tier': 'confident',
                    'reader': 'identity_text_reader',
                    'agreement': 'agree',
                }
            ]
    finally:
        with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
            conn.execute(
                'UPDATE box_state SET text = NULL, text_tier = NULL, text_reader = NULL, '
                'text_choice = NULL WHERE project_id = %s',
                (project,),
            )
