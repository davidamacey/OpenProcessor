"""The writers of the text-search copies against a real PostgreSQL (pending the wave run).

A box text the region stage stores reaches ``txt.item_box_text`` through ``store_states`` and is found
by fragment; an item-crop OCR line written by ``replace_item_lines`` reaches ``txt.item_line_text`` and
is found by word prefix. A later write with no text removes the copy (15b section 8).
"""

from __future__ import annotations

import asyncio
import random
import uuid
from typing import Any

import psycopg
import pytest
from _storage_seed import analyser, detection, item, photo
from sqlalchemy import event, text
from sqlalchemy.engine import Engine

from src.db.repos.region_results import NewBox, RegionItemResult, prepare_region_write
from src.db.repos.text_search import fuzzy_candidate_folds, put_photo_text, replace_item_lines
from src.db.session import async_session_factory, project_tx
from src.domain.region_text import (
    TRIGRAM_MIN_KEY,
    distance1_variants,
    kept_folds,
    lookalike_key,
    trigram_threshold,
    word_similarity,
)
from src.services.record.apply import apply
from src.services.record.context import fold_context


pytest_plugins = ['_records_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine', 'active_profile')]

BOX = (0.2, 0.2, 0.4, 0.4)
LINE = {'text': 'Smith Motors', 'box_norm': [0.1, 0.1, 0.5, 0.2], 'confidence': 0.9}


@pytest.fixture
def active_profile(world: uuid.UUID) -> None:
    """An active region profile: the fold refuses a stored reading under a project without one."""
    from src.db.repos import config as repo

    async def activate() -> None:
        async with async_session_factory()() as session, project_tx(session, world):
            doc = await repo.save_config(
                session,
                project_id=world,
                kind='region_profile',
                name='plates',
                body={
                    'text_reader': 'ocr',
                    'text_uppercase': True,
                    'text_charset': '[A-Z0-9]',
                    'text_len_min': 2,
                    'text_len_max': 10,
                },
                expected_revision=None,
            )
            await repo.activate(
                session,
                project_id=world,
                axis='detection_profile',
                config_id=doc.id,
                revision=doc.revision,
                expected_active=None,
            )

    asyncio.run(activate())


@pytest.fixture
def seeded(pg_env: Any, world: uuid.UUID) -> tuple[uuid.UUID, int, int, int]:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        det = analyser(conn, name='primary')
        reader = analyser(conn, kind='text_reader', name='ocr')
        photo_key = photo(conn, world, 'p0')
        item_key = item(conn, world, photo_key, 'i0')
        detection(conn, world, photo_key, item_key, det)
    return world, item_key, det, reader


async def _write_box(
    project: uuid.UUID, item_key: int, det: int, reader: int, read: str | None
) -> None:
    # a box keeps the readings stored for it until its reader stores another: "no text" is the
    # reader's new reading of nothing, not an absent one
    texts = [{'reader': 'ocr', 'analyser_id': reader, 'text': read}]
    async with async_session_factory()() as session, project_tx(session, project):
        prepared = await prepare_region_write(
            session,
            [RegionItemResult(item_key, det, [NewBox(BOX, 'accepted', texts=texts)])],
        )
        await apply(
            session,
            project,
            results=prepared.writes,
            item_keys=prepared.item_keys,
            context=await fold_context(session, project),
        )


async def _found(project: uuid.UUID, sql: str, arg: Any) -> list[int]:
    async with async_session_factory()() as session, project_tx(session, project):
        return list((await session.execute(text(sql), {'q': arg})).scalars())


@pytest.mark.asyncio
async def test_a_stored_box_text_is_found_by_fragment_and_leaves_with_the_text(
    seeded: Any,
) -> None:
    project, item_key, det, reader = seeded
    await _write_box(project, item_key, det, reader, 'ab-12 cd')
    found = await _found(project, 'SELECT * FROM txt.fragment_items(:q, 10)', '12C')
    assert found == [item_key]

    await _write_box(project, item_key, det, reader, None)
    assert await _found(project, 'SELECT * FROM txt.fragment_items(:q, 10)', '12C') == []


def test_pg_trgm_computes_the_transcribed_word_similarity_and_passes_the_threshold(
    pg_env: Any,
) -> None:
    """The offline proof (tests/domain/test_fuzzy_threshold.py) runs on a transcription of
    pg_trgm; this checks the transcription against the server's own ``word_similarity``."""
    rng = random.Random(9)
    pairs: list[tuple[str, str]] = []
    for _ in range(60):
        key = ''.join(rng.choice('AB01C') for _ in range(rng.randint(TRIGRAM_MIN_KEY, 12)))
        variants = rng.sample(distance1_variants(key, frozenset('AB01CZ')) or [], 8)
        pairs.extend((key, rng.choice([v, f'QQ7 {v}', f'{v} Q7Q'])) for v in variants)
    with psycopg.connect(pg_env.conninfo('super')) as conn:
        for key, target in pairs:
            row = conn.execute('SELECT public.word_similarity(%s, %s)', (key, target)).fetchone()
            assert row is not None
            assert row[0] == pytest.approx(word_similarity(key, target), abs=1e-6), (key, target)
            assert row[0] >= trigram_threshold(key), (key, target)


def test_pg_trgm_best_extent_agrees_when_the_target_is_longer_than_the_key(pg_env: Any) -> None:
    """The server's ``word_similarity`` takes the best extent of a longer target; the copy must
    pick the same one (the target holds the variant inside a longer word and among other words)."""
    rng = random.Random(21)
    pairs: list[tuple[str, str]] = []
    for _ in range(60):
        key = ''.join(rng.choice('AB01C') for _ in range(rng.randint(TRIGRAM_MIN_KEY, 12)))
        for v in rng.sample(distance1_variants(key, frozenset('AB01CZ')) or [], 6):
            pre, post = ''.join(rng.choices('AB01CQ', k=rng.randint(1, 8))), 'Q7'
            pairs.extend([(key, f'{pre}{v}{post}'), (key, f'{pre} {v}{post} {pre[::-1]}')])
    assert all(len(t) > len(k) for k, t in pairs)
    with psycopg.connect(pg_env.conninfo('super')) as conn:
        for key, target in pairs:
            row = conn.execute('SELECT public.word_similarity(%s, %s)', (key, target)).fetchone()
            assert row is not None
            assert row[0] == pytest.approx(word_similarity(key, target), abs=1e-6), (key, target)


@pytest.mark.asyncio
async def test_the_trigram_form_finds_every_stored_text_at_distance_one(
    pg_env: Any, world: uuid.UUID
) -> None:
    # the trigram form searches the look-alike key of the typed text (the copy holds keys), and keeps by key
    key = lookalike_key('AB12CD')
    near = {'AB12QD', 'AB12CXD', 'AB2CD', 'BA12CD', 'AB12CD'}
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        det = analyser(conn, name='primary')
        reader = analyser(conn, kind='text_reader', name='ocr')
        keys = []
        for n, _ in enumerate([*sorted(near), 'ZZ99QQ']):
            photo_key = photo(conn, world, f'fz{n}')
            keys.append(item(conn, world, photo_key, f'fz{n}'))
            detection(conn, world, photo_key, keys[-1], det)
    for k, read in zip(keys, [*sorted(near), 'ZZ99QQ'], strict=True):
        await _write_box(world, k, det, reader, read)

    async with async_session_factory()() as session, project_tx(session, world):
        folds, capped = await fuzzy_candidate_folds(session, world, key, trigram_threshold(key))
    assert not capped
    assert set(kept_folds(key, folds)) == near


@pytest.mark.asyncio
async def test_an_item_crop_line_is_found_by_word_and_a_new_read_replaces_it(seeded: Any) -> None:
    project, item_key, _det, reader = seeded
    async with async_session_factory()() as session, project_tx(session, project):
        await replace_item_lines(session, project, reader, {item_key: [LINE]})
    assert await _found(project, 'SELECT * FROM txt.word_items(:q, 10)', ['SMI', 'MOT']) == [
        item_key
    ]

    async with async_session_factory()() as session, project_tx(session, project):
        await replace_item_lines(session, project, reader, {item_key: []})
    assert await _found(project, 'SELECT * FROM txt.word_items(:q, 10)', ['SMI']) == []
    async with async_session_factory()() as session, project_tx(session, project):
        lines = await session.execute(
            text('SELECT count(*) FROM text_lines WHERE item_key = :k'), {'k': item_key}
        )
        assert lines.scalar_one() == 0


def _insert_statements() -> tuple[list[tuple[str, bool]], Any]:
    """Every ``INSERT INTO text_lines`` the engine runs while the returned listener is attached, with whether
    the driver ran it as an ``executemany`` (one statement per parameter set on the server)."""
    seen: list[tuple[str, bool]] = []

    def capture(
        _conn: Any, _cursor: Any, statement: str, _parameters: Any, _context: Any, many: bool
    ) -> None:
        if statement.lstrip().upper().startswith('INSERT INTO TEXT_LINES'):
            seen.append((statement, many))

    return seen, capture


@pytest.mark.asyncio
async def test_a_page_of_crop_lines_is_one_multi_row_insert_not_a_statement_per_line(
    seeded: Any,
) -> None:
    project, item_key, _det, reader = seeded
    page = [{**LINE, 'text': f'Line {n}'} for n in range(100)]
    seen, capture = _insert_statements()
    event.listen(Engine, 'before_cursor_execute', capture)
    try:
        async with async_session_factory()() as session, project_tx(session, project):
            await replace_item_lines(session, project, reader, {item_key: page})
    finally:
        event.remove(Engine, 'before_cursor_execute', capture)
    assert [many for _, many in seen] == [False]
    async with async_session_factory()() as session, project_tx(session, project):
        stored = await session.execute(
            text('SELECT count(*) FROM text_lines WHERE item_key = :k'), {'k': item_key}
        )
        assert stored.scalar_one() == 100


@pytest.mark.asyncio
async def test_the_whole_photo_lines_of_several_photos_are_one_multi_row_insert(
    seeded: Any,
) -> None:
    project, item_key, _det, reader = seeded
    async with async_session_factory()() as session, project_tx(session, project):
        photo_key = (
            await session.execute(
                text('SELECT photo_key FROM items WHERE item_key = :k'), {'k': item_key}
            )
        ).scalar_one()
    lines = {photo_key: [{**LINE, 'det_score': 0.9, 'rec_score': 0.8} for _ in range(50)]}
    seen, capture = _insert_statements()
    event.listen(Engine, 'before_cursor_execute', capture)
    try:
        async with async_session_factory()() as session, project_tx(session, project):
            await put_photo_text(session, project, reader, lines)
    finally:
        event.remove(Engine, 'before_cursor_execute', capture)
    assert [many for _, many in seen] == [False]


@pytest.mark.asyncio
async def test_thirty_crop_lines_reach_the_server_as_one_insert(seeded: Any) -> None:
    """The server sees one ``INSERT INTO text_lines`` for the page, not one per line (audit
    2026-12-05, 513k single-row statements)."""
    from sqlalchemy import event

    project, item_key, _det, reader = seeded
    seen: list[str] = []

    def record(_conn: Any, _cursor: Any, statement: str, *_rest: Any) -> None:
        seen.append(statement)

    async with async_session_factory()() as session, project_tx(session, project):
        engine = session.get_bind()
        event.listen(engine, 'before_cursor_execute', record)
        try:
            await replace_item_lines(session, project, reader, {item_key: [LINE] * 30})
        finally:
            event.remove(engine, 'before_cursor_execute', record)
    assert len([s for s in seen if s.lstrip().upper().startswith('INSERT INTO TEXT_LINES')]) == 1
    async with async_session_factory()() as session, project_tx(session, project):
        stored = await session.execute(
            text('SELECT count(*) FROM text_lines WHERE item_key = :k'), {'k': item_key}
        )
        assert stored.scalar_one() == 30
