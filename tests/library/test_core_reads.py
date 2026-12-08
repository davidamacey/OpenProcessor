"""The SQL behind the core routes, run on a real library project (PostgreSQL 18, the test
database): the wire id lookup, the set reads, the counts and sizes, the face search through the
face space, and the ranked word search with its best line.

Pending the wave run (``-m db``): they need the test database.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from db._library_people_seed import FACE_DIM, PeopleWorld, look, new_people_world, put_faces

from src.db.queries.item_filter.registry import FilterSql
from src.db.repos import core_reads as reads, project_sizes
from src.domain.embedding_spaces import Target
from src.services.embedding_spaces.resolve import embedding_space
from src.services.vector_index.search import search_space


pytestmark = pytest.mark.db


@pytest.fixture
def world(pg, bound_async_engine) -> PeopleWorld:
    return new_people_world(pg)


def _visible(world: PeopleWorld, photo_key: int, *, text_doc: str | None = None) -> None:
    world.sql(
        'INSERT INTO photo_state (photo_key, project_id, revision, updated_at) '
        'VALUES (%s, %s, 1, now()) ON CONFLICT DO NOTHING',
        photo_key,
        world.project,
    )
    if text_doc is not None:
        world.sql(
            "INSERT INTO photo_search (photo_key, project_id, doc) VALUES (%s, %s, to_tsvector('simple', %s)) "
            'ON CONFLICT (photo_key) DO UPDATE SET doc = EXCLUDED.doc',
            photo_key,
            world.project,
            text_doc,
        )


def _line(world: PeopleWorld, photo_key: int, seq: int, words: str) -> None:
    analyser = world.sql(
        "INSERT INTO analysers (kind, name, version, config_sha256) VALUES ('text_reader', "
        "'core-reads', '1', %s) ON CONFLICT DO NOTHING RETURNING analyser_id",
        'd' * 64,
    ) or world.sql("SELECT analyser_id FROM analysers WHERE name = 'core-reads'")
    world.sql(
        'INSERT INTO text_lines (project_id, photo_key, analyser_id, seq, text, box_norm) '
        "VALUES (%s, %s, %s, %s, %s, '{0.1,0.2,0.3,0.4}')",
        world.project,
        photo_key,
        analyser[0][0],
        seq,
        words,
    )


def test_a_client_identifier_wins_over_a_content_id_and_both_find_the_photo(
    world: PeopleWorld,
) -> None:
    first, second = world.photo(1), world.photo(2)
    first_content = world.sql('SELECT image_id FROM photos WHERE photo_key = %s', first)[0][0].hex
    second_content = world.sql('SELECT image_id FROM photos WHERE photo_key = %s', second)[0][0].hex
    world.sql("UPDATE photos SET source_identifier = 'client-7' WHERE photo_key = %s", second)
    # a client string that equals another photo's content id
    world.sql(
        'UPDATE photos SET source_identifier = %s WHERE photo_key = %s', second_content, first
    )

    async def look_up(session: Any) -> list[int | None]:
        return [
            await reads.photo_key_of(session, world.project, wire)
            for wire in ('client-7', second_content, first_content, 'unknown', uuid.uuid4().hex)
        ]

    # the client's string beats the content id of the other photo; the content id still finds its own
    assert world.run(look_up) == [second, first, first, None, None]


def test_the_face_space_search_answers_the_nearest_faces_with_their_photos(
    world: PeopleWorld,
) -> None:
    axis = [look(i) for i in range(3)]
    keys = put_faces(world, [(axis[0], 1), (axis[1], 2), (axis[2], 3)])
    for n in (1, 2, 3):
        _visible(world, world.photo(n))

    async def search(session: Any) -> tuple[list[int], dict[int, reads.FaceRow], dict[int, Any]]:
        space = await embedding_space(Target.FACE)
        literal = '[' + ','.join(repr(float(x)) for x in axis[1]) + ']'
        found = await search_space(
            session, world.project, space, literal, FilterSql('', {}), depth=2, count_missing=False
        )
        order = [h.item_key for h in found.hits]
        faces = await reads.faces_by_keys(session, world.project, order)
        photos = await reads.photos_by_keys(
            session, world.project, [f.photo_key for f in faces.values()]
        )
        return order, faces, photos

    with world.bound():
        order, faces, photos = world.run(search)
    assert order[0] == keys[1]
    assert faces[keys[1]].photo_key == world.photo(2)
    assert world.photo(2) in photos
    assert faces[keys[1]].person_id is None


def test_the_counts_of_a_photo_and_of_the_library(world: PeopleWorld) -> None:
    photo = world.photo(1)
    put_faces(world, [(look(0), 1), (look(1), 1)])
    _line(world, photo, 0, 'first line')

    async def counts(session: Any) -> Any:
        return (
            await reads.image_counts(session, photo),
            await reads.stats_counts(session, world.project),
            await reads.item_counts_by_class(session, world.project),
            await reads.items_by_keys(session, world.project, [999_999]),
            await reads.class_ids_of(session, world.project, ['car']),
            await reads.faces_by_keys(session, world.project, []),
        )

    per_photo, totals, by_class, items, classes, no_faces = world.run(counts)
    assert (per_photo.faces, per_photo.text_lines, per_photo.item_classes) == (2, 1, [])
    assert (totals.faces, totals.ocr_images) == (2, 1)
    assert (by_class, items, classes, no_faces) == ({}, {}, [], {})


def test_the_sizes_come_from_the_kept_counters(world: PeopleWorld) -> None:
    put_faces(world, [(look(0), 1), (look(1), 1)])
    _line(world, world.photo(1), 0, 'first line')

    async def sizes(session: Any) -> tuple[dict[str, project_sizes.Size], dict[str, int], str]:
        face = (await embedding_space(Target.FACE)).vector_table
        kind = face.removeprefix('vec.')
        kept = await project_sizes.sizes_of(session, world.project, [kind, 'text_lines', 'items'])
        return kept, await project_sizes.index_bytes(session, [face, 'no_such_relation']), kind

    with world.bound():
        kept, index, kind = world.run(sizes)
    assert kept[kind] == project_sizes.Size(2 * (8 + 16 + 4 + 2 * FACE_DIM), 2)
    assert kept['text_lines'].rows == 1
    assert kept['items'] == project_sizes.Size(0, 0)
    assert index['no_such_relation'] == 0
    assert index[next(k for k in index if k != 'no_such_relation')] > 0


def test_the_word_search_ranks_photos_and_reads_each_best_line(world: PeopleWorld) -> None:
    stop, other, trashed = world.photo(1), world.photo(2), world.photo(3)
    for key, doc in (
        (stop, 'stop stop sign'),
        (other, 'a long text about stopping nothing'),
        (trashed, 'stop'),
    ):
        _visible(world, key, text_doc=doc)
    world.sql('UPDATE photo_state SET trashed_at = now() WHERE photo_key = %s', trashed)
    _line(world, stop, 0, 'main street')
    _line(world, stop, 1, 'STOP sign ahead')

    async def search(session: Any, *, exact: bool, query: str) -> Any:
        kwargs: dict[str, Any] = {'exact': exact}
        hits = await reads.ocr_hits(
            session, world.project, query, min_score=0.0, limit=10, plates=True, **kwargs
        )
        total = await reads.ocr_total(
            session, world.project, query, min_score=0.0, cap=100, plates=True, **kwargs
        )
        lines = await reads.ocr_best_lines(
            session, world.project, query, photo_keys=[k for k, _s in hits], **kwargs
        )
        return hits, total, lines

    async def fuzzy(session: Any) -> Any:
        return await search(session, exact=False, query='stop:*')

    async def exact(session: Any) -> Any:
        return await search(session, exact=True, query='stop sign')

    hits, total, lines = world.run(fuzzy)
    assert next(k for k, _s in hits) == stop
    assert trashed not in [k for k, _s in hits]
    assert total == len(hits) == 2
    assert lines[stop].text == 'STOP sign ahead'
    assert lines[stop].box_norm == pytest.approx([0.1, 0.2, 0.3, 0.4])
    assert other not in lines
    hits, total, lines = world.run(exact)
    assert [k for k, _s in hits] == [stop]
    assert total == 1
    assert hits[0][1] > 0
