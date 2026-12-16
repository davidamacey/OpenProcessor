"""The purge subjects ``faces_all`` and ``text_all`` of the erasure runner (ruling M9).

Database tests (``-m db``) on the library of ``test_erasure_person``: every face, person entity and
person operation of a project goes (the photos, their smart albums' other rules and the other
project stay), every text line goes with the words it left in the photos' search copy, both in
chunks, resumable after a kill, and the audit row holds counts only.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import psycopg
import pytest
from test_erasure_person import TIMEOUT_S, World, _job, _rows, _world

from src.services.erasure import files, purges, runner


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine', 'front')]
WORD = 'zebracrossing'


@pytest.fixture
def front(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    client = MagicMock()
    client.forget_derived = AsyncMock(return_value=1)
    client.forget_originals = AsyncMock(return_value=1)
    monkeypatch.setattr(files, 'get_photo_path_client', lambda: client)
    return client


def _run(coro: Any) -> Any:
    async def bounded() -> Any:
        async with asyncio.timeout(TIMEOUT_S):
            return await coro

    return asyncio.run(bounded())


def _counts(pg: Any, project: uuid.UUID) -> dict[str, int]:
    (row,) = _rows(
        pg,
        'SELECT (SELECT count(*) FROM faces WHERE project_id = %s), '
        "(SELECT count(*) FROM entities WHERE project_id = %s AND kind = 'person'), "
        "(SELECT count(*) FROM entity_state WHERE project_id = %s AND kind = 'person'), "
        '(SELECT count(*) FROM label_operations WHERE project_id = %s), '
        '(SELECT count(*) FROM photos WHERE project_id = %s)',
        *([project] * 5),
    )
    faces, persons, states, operations, photos = row
    return {
        'faces': faces,
        'persons': persons,
        'states': states,
        'operations': operations,
        'photos': photos,
    }


def _audit(pg: Any, kind: str) -> list[dict[str, int]]:
    rows = _rows(pg, 'SELECT counts FROM privacy_purges WHERE kind = %s ORDER BY id', kind)
    return [r[0] for r in rows]


@pytest.mark.parametrize('chunk', [1000, 1])
def test_faces_all_removes_every_face_person_and_operation_and_keeps_the_photos(
    pg: Any,
    monkeypatch: pytest.MonkeyPatch,
    chunk: int,
) -> None:
    monkeypatch.setattr(runner, 'CHUNK', chunk)
    world: World = _world(pg, f'purge-faces-{chunk}')
    other: World = _world(pg, f'purge-faces-other-{chunk}')
    before = _audit(pg, 'faces')
    job = _job(pg, world.project)

    first = _run(purges.erase_all_faces(job, world.project))
    again = _run(purges.erase_all_faces(job, world.project))

    assert again == first
    assert _counts(pg, world.project) == {
        'faces': 0, 'persons': 0, 'states': 0, 'operations': 0, 'photos': 3
    }  # fmt: skip
    assert _counts(pg, other.project)['faces'] == 4
    assert _counts(pg, other.project)['operations'] == 3
    ((rule,),) = _rows(pg, 'SELECT rule FROM smart_albums WHERE smart_album_key = %s', world.album)
    assert [r['value'] for r in rule['rules']] == [[runner.repo.FORGOTTEN]] * 2
    (audit,) = _audit(pg, 'faces')[len(before) :]
    assert (audit['faces'], audit['persons'], audit['operations']) == (4, 3, 3)
    assert all(isinstance(v, int) for v in audit.values())
    assert first['faces'] == 4


def test_faces_all_resumes_after_a_kill_between_its_two_phases(
    pg: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world: World = _world(pg, 'purge-faces-resume')
    job = _job(pg, world.project)
    real = purges._person_chunk

    async def killed(*_args: Any) -> Any:
        raise RuntimeError('killed')

    monkeypatch.setattr(purges, '_person_chunk', killed)
    with pytest.raises(RuntimeError, match='killed'):
        _run(purges.erase_all_faces(job, world.project))
    assert _counts(pg, world.project)['faces'] == 0
    assert _counts(pg, world.project)['persons'] == 3

    monkeypatch.setattr(purges, '_person_chunk', real)
    done = _run(purges.erase_all_faces(job, world.project))

    assert (done['faces'], done['persons']) == (4, 3)
    assert _counts(pg, world.project)['persons'] == 0
    (audit,) = _audit(pg, 'faces')[-1:]
    assert (audit['faces'], audit['persons']) == (4, 3)


def _seed_text(pg: Any, world: World) -> int:
    from _storage_seed import analyser

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        reader = analyser(conn, 'text_reader', 'purge-test')
        for seq, photo in enumerate(world.photos):
            conn.execute(
                'INSERT INTO text_lines (project_id, photo_key, analyser_id, seq, text, box_norm) '
                "VALUES (%s, %s, %s, 0, %s, '{0.1,0.1,0.5,0.2}')",
                (world.project, photo, reader, f'{WORD} {seq}'),
            )
            conn.execute(
                'INSERT INTO text_lines (project_id, photo_key, analyser_id, seq, text, box_norm) '
                "VALUES (%s, %s, %s, 1, 'second', '{0.1,0.3,0.5,0.4}')",
                (world.project, photo, reader),
            )
            conn.execute(
                'INSERT INTO photo_search (photo_key, project_id, doc) '
                "VALUES (%s, %s, to_tsvector('simple', %s)) ON CONFLICT (photo_key) DO UPDATE "
                'SET doc = EXCLUDED.doc',
                (photo, world.project, f'{WORD} {seq} second'),
            )
    return len(world.photos) * 2


def _word_hits(pg: Any, project: uuid.UUID) -> int:
    ((n,),) = _rows(
        pg,
        "SELECT count(*) FROM photo_search WHERE project_id = %s AND doc @@ to_tsquery('simple', %s)",
        project,
        WORD,
    )
    return n


@pytest.mark.parametrize('chunk', [1000, 2])
def test_text_all_removes_every_line_and_the_words_in_the_search_copy(
    pg: Any,
    monkeypatch: pytest.MonkeyPatch,
    chunk: int,
) -> None:
    monkeypatch.setattr(runner, 'CHUNK', chunk)
    world: World = _world(pg, f'purge-text-{chunk}')
    other: World = _world(pg, f'purge-text-other-{chunk}')
    lines = _seed_text(pg, world)
    _seed_text(pg, other)
    assert _word_hits(pg, world.project) == 3
    job = _job(pg, world.project)

    first = _run(purges.erase_all_text(job, world.project))
    again = _run(purges.erase_all_text(job, world.project))

    assert first == again == {'text_lines': lines, 'phone_hints': 0}
    ((left,),) = _rows(pg, 'SELECT count(*) FROM text_lines WHERE project_id = %s', world.project)
    assert left == 0
    assert _word_hits(pg, world.project) == 0
    ((kept,),) = _rows(pg, 'SELECT count(*) FROM text_lines WHERE project_id = %s', other.project)
    assert kept == lines
    assert _word_hits(pg, other.project) == 3
    assert _audit(pg, 'ocr')[-1] == {'text_lines': lines, 'phone_hints': 0}
    assert _counts(pg, world.project)['photos'] == 3


def _seed_text_read(pg: Any, world: World) -> None:
    from _storage_seed import analyser

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        reader = analyser(conn, 'text_reader', 'purge-test')
        for photo in world.photos:
            conn.execute(
                'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
                "VALUES (%s, %s, 'text_reader', %s, 'done')",
                (photo, world.project, reader),
            )


def test_text_all_marks_the_text_read_row_skipped_so_the_keep_out_band_fails_closed(
    pg: Any,
) -> None:
    """The row stays (``skipped``, ``text_erased``): a missing row would hold a ``text_read`` rule."""
    world: World = _world(pg, 'purge-text-read')
    other: World = _world(pg, 'purge-text-read-other')
    for w in (world, other):
        _seed_text(pg, w)
        _seed_text_read(pg, w)
    _run(purges.erase_all_text(_job(pg, world.project), world.project))

    states = (
        'SELECT state, reason, count(*) FROM analysis_ledger WHERE project_id = %s '
        "AND kind = 'text_reader' GROUP BY state, reason"
    )
    assert _rows(pg, states, world.project) == [('skipped', 'text_erased', len(world.photos))]
    assert _rows(pg, states, other.project) == [('done', None, len(other.photos))]


_HINT_PAYLOADS = {
    'labels': '{"labels": []}',
    'aesthetics': '{"name": "overallScore", "value": 0.2}',
    'quality': '{"name": "faceCaptureQuality", "value": 0.5}',
    'text': '{"lines": []}',
}


def _seed_hints(pg: Any, world: World) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        for photo in world.photos:
            for kind, payload in _HINT_PAYLOADS.items():
                conn.execute(
                    'INSERT INTO phone_hints (photo_key, kind, project_id, model, payload) '
                    "VALUES (%s, %s, %s, 'Vision, iOS 26.1', %s::jsonb)",
                    (photo, kind, world.project, payload),
                )


def _hint_kinds(pg: Any, project: uuid.UUID) -> list[tuple[str, int]]:
    return _rows(
        pg,
        'SELECT kind, count(*) FROM phone_hints WHERE project_id = %s GROUP BY kind ORDER BY kind',
        project,
    )


@pytest.mark.parametrize('chunk', [1000, 2])
def test_faces_all_removes_the_face_quality_hints_a_phone_read_and_no_other_kind(
    pg: Any, monkeypatch: pytest.MonkeyPatch, chunk: int
) -> None:
    monkeypatch.setattr(runner, 'CHUNK', chunk)
    world: World = _world(pg, f'purge-hints-{chunk}')
    other: World = _world(pg, f'purge-hints-other-{chunk}')
    for w in (world, other):
        _seed_hints(pg, w)
    n = len(world.photos)

    done = _run(purges.erase_all_faces(_job(pg, world.project), world.project))

    assert done['phone_hints'] == n
    assert _hint_kinds(pg, world.project) == [('aesthetics', n), ('labels', n), ('text', n)]
    assert [k for k, _ in _hint_kinds(pg, other.project)] == [
        'aesthetics', 'labels', 'quality', 'text'
    ]  # fmt: skip
    assert _audit(pg, 'faces')[-1]['phone_hints'] == n


def test_text_all_removes_the_text_hints_a_phone_read_and_no_other_kind(pg: Any) -> None:
    world: World = _world(pg, 'purge-text-hints')
    other: World = _world(pg, 'purge-text-hints-other')
    for w in (world, other):
        _seed_hints(pg, w)
    n = len(world.photos)

    done = _run(purges.erase_all_text(_job(pg, world.project), world.project))

    assert done == {'text_lines': 0, 'phone_hints': n}
    assert _hint_kinds(pg, world.project) == [('aesthetics', n), ('labels', n), ('quality', n)]
    assert len(_hint_kinds(pg, other.project)) == 4


def test_the_purges_find_a_project_that_holds_only_a_hint(pg: Any) -> None:
    from src.db.repos import erasure_purges
    from src.db.session import async_session_factory, deployment_tx

    world: World = _world(pg, 'purge-hint-only')
    _seed_hints(pg, world)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('DELETE FROM text_lines WHERE project_id = %s', (world.project,))

    async def listed() -> tuple[list[uuid.UUID], list[uuid.UUID]]:
        async with (
            async_session_factory()() as session,
            deployment_tx(session, 'test: the projects a purge must visit'),
        ):
            return (
                await erasure_purges.projects_with_faces(session),
                await erasure_purges.projects_with_text(session),
            )

    faces, text = _run(listed())
    assert world.project in faces
    assert world.project in text


def test_a_workspace_that_holds_faces_is_listed_and_its_faces_are_purged(pg: Any) -> None:
    """Workspace faces (the stage ``face_traits``, plan 17 section 3.6) are in the same ``faces`` table, so the faces
    purge visits and empties a workspace like a library (card F7a)."""
    from src.db.repos import erasure_purges
    from src.db.session import async_session_factory, deployment_tx

    world: World = _world(pg, 'purge-faces-workspace')
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute("UPDATE projects SET kind = 'workspace' WHERE id = %s", (world.project,))

    async def listed() -> list[uuid.UUID]:
        async with (
            async_session_factory()() as session,
            deployment_tx(session, 'test: the projects a purge must visit'),
        ):
            return await erasure_purges.projects_with_faces(session)

    assert world.project in _run(listed())
    _run(purges.erase_all_faces(_job(pg, world.project), world.project))
    assert _counts(pg, world.project)['faces'] == 0


def _seed_expressions(pg: Any, world: World) -> None:
    """Scores on the faces, a counts row and a ``face_expressions`` ledger row for each photo (plan 17 section 3.7)."""
    from _storage_seed import analyser

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        judge = analyser(conn, 'face_expressions', 'purge-test')
        conn.execute(
            'UPDATE faces SET eyes_closed = 0.9, smile = 0.1 WHERE project_id = %s',
            (world.project,),
        )
        for photo in world.photos:
            conn.execute(
                'INSERT INTO photo_face_traits (photo_key, project_id, analyser_id, judged_faces, '
                'closed_faces, smiling_faces) VALUES (%s, %s, %s, 1, 1, 0)',
                (photo, world.project, judge),
            )
            conn.execute(
                'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
                "VALUES (%s, %s, 'face_expressions', %s, 'done')",
                (photo, world.project, judge),
            )


@pytest.mark.parametrize('chunk', [1000, 1])
def test_faces_all_removes_the_scores_the_counts_and_the_ledger_rows_of_the_expressions(
    pg: Any, monkeypatch: pytest.MonkeyPatch, chunk: int
) -> None:
    monkeypatch.setattr(runner, 'CHUNK', chunk)
    world: World = _world(pg, f'purge-expr-{chunk}')
    other: World = _world(pg, f'purge-expr-other-{chunk}')
    _seed_expressions(pg, world)
    _seed_expressions(pg, other)
    job = _job(pg, world.project)

    done = _run(purges.erase_all_faces(job, world.project))

    assert done['face_traits'] == len(world.photos)
    for table, kind in (('photo_face_traits', None), ('analysis_ledger', 'face_expressions')):
        where = 'project_id = %s' + ('' if kind is None else f" AND kind = '{kind}'")
        ((left,),) = _rows(pg, f'SELECT count(*) FROM {table} WHERE {where}', world.project)
        assert left == 0, table
        ((kept,),) = _rows(pg, f'SELECT count(*) FROM {table} WHERE {where}', other.project)
        assert kept == len(other.photos), table
    assert _audit(pg, 'faces')[-1]['face_traits'] == len(world.photos)
    assert _counts(pg, world.project)['photos'] == 3
