"""Shared people (chapter 15, lane L-SP): ``linked_names`` and the links behind it.

Two libraries, the owner's and the recipient's. A recipient's person is linked to a person of the owner's library
(``person_links``, only in the recipient's library); in a photo shared with the recipient the owner's person
carries the recipient's own name. These are database tests (``-m db``, pending the wave run).
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import psycopg
import pytest
from _accounts_rows import person
from _library_gf_seed import library_project
from _sharing_rows import Library, album_share, entity, grant
from db._library_people_seed import PeopleWorld, blend, look, new_people_world, put_faces

from src.services.sharing.people import SKIP_FACE_SPACE, MatchResult, linked_names, match_person


pytestmark = pytest.mark.db


def _one(conn: Any, statement: str, *args: Any) -> Any:
    return conn.execute(statement, args).fetchone()[0]


def _entity_person(conn: Any, project: uuid.UUID, name: str | None) -> tuple[int, uuid.UUID]:
    key, entity_id = conn.execute(
        "INSERT INTO entities (project_id, kind) VALUES (%s, 'person') RETURNING entity_key, entity_id",
        (project,),
    ).fetchone()
    conn.execute(
        'INSERT INTO entity_state (entity_key, project_id, kind, name, state, revision, updated_at) '
        "VALUES (%s, %s, 'person', %s, 'active', 1, now())",
        (key, project, name),
    )
    return key, entity_id


def _link(
    conn: Any, world: dict[str, Any], mine: int, theirs: uuid.UUID, state: str = 'accepted'
) -> int:
    return _one(
        conn,
        'INSERT INTO person_links (project_id, person_entity_key, other_project_id, '
        'other_person_entity_id, state) VALUES (%s, %s, %s, %s, %s) RETURNING link_key',
        world['recipient'], mine, world['owner'], theirs, state,
    )  # fmt: skip


@pytest.fixture
def world(pg: Any, bound_async_engine: Any) -> Any:
    """The owner's library holds "Mum's Anna"; the recipient's holds "Anna". Neither is linked yet."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        owner = library_project(pg, 'sp-owner')
        recipient = library_project(pg, 'sp-recipient')
        theirs, theirs_id = _entity_person(conn, owner, "Mum's Anna")
        mine, _ = _entity_person(conn, recipient, 'Anna')
        yield {
            'pg': pg,
            'conn': conn,
            'owner': owner,
            'recipient': recipient,
            'theirs': theirs,
            'theirs_id': theirs_id,
            'mine': mine,
        }


async def _names(world: dict[str, Any], *keys: int) -> dict[int, str]:
    return await linked_names(world['recipient'], world['owner'], keys or [world['theirs']])


@pytest.mark.asyncio
async def test_an_accepted_link_serves_the_recipients_own_name_never_the_owners(
    world: dict[str, Any],
) -> None:
    _link(world['conn'], world, world['mine'], world['theirs_id'])
    assert await _names(world) == {world['theirs']: 'Anna'}


@pytest.mark.asyncio
@pytest.mark.parametrize('state', ['proposed', 'refused'])
async def test_a_link_the_recipient_has_not_accepted_serves_no_name(
    world: dict[str, Any], state: str
) -> None:
    _link(world['conn'], world, world['mine'], world['theirs_id'], state)
    assert await _names(world) == {}


@pytest.mark.asyncio
async def test_a_never_share_person_serves_no_name_even_when_accepted(
    world: dict[str, Any],
) -> None:
    _link(world['conn'], world, world['mine'], world['theirs_id'])
    world['conn'].execute(
        'INSERT INTO person_share_optouts (project_id, person_entity_key) VALUES (%s, %s)',
        (world['owner'], world['theirs']),
    )
    assert await _names(world) == {}


@pytest.mark.asyncio
async def test_a_person_an_exclusion_rule_names_serves_no_name_even_when_accepted(
    world: dict[str, Any],
) -> None:
    _link(world['conn'], world, world['mine'], world['theirs_id'])
    world['conn'].execute(
        'INSERT INTO exclusion_rules (project_id, subject_kind, subject, level, enabled, revision) '
        "VALUES (%s, 'person', %s::jsonb, 'block', false, 1)",
        (world['owner'], f'{{"entity_key": {world["theirs"]}}}'),
    )
    assert await _names(world) == {}


@pytest.mark.asyncio
async def test_an_unnamed_person_of_the_recipient_serves_no_name(world: dict[str, Any]) -> None:
    unnamed, _ = _entity_person(world['conn'], world['recipient'], None)
    _link(world['conn'], world, unnamed, world['theirs_id'])
    assert await _names(world) == {}


@pytest.mark.asyncio
async def test_a_link_of_another_library_names_nothing_for_a_stranger(
    world: dict[str, Any],
) -> None:
    _link(world['conn'], world, world['mine'], world['theirs_id'])
    stranger = library_project(world['pg'], 'sp-stranger')
    assert await linked_names(stranger, world['owner'], [world['theirs']]) == {}


@pytest.mark.asyncio
async def test_the_answer_holds_only_the_asked_persons_and_an_empty_ask_reads_nothing(
    world: dict[str, Any],
) -> None:
    other_key, other_id = _entity_person(world['conn'], world['owner'], 'Bob')
    mine_bob, _ = _entity_person(world['conn'], world['recipient'], 'Bobby')
    _link(world['conn'], world, world['mine'], world['theirs_id'])
    _link(world['conn'], world, mine_bob, other_id)
    assert await _names(world, world['theirs']) == {world['theirs']: 'Anna'}
    assert await _names(world, world['theirs'], other_key) == {
        world['theirs']: 'Anna',
        other_key: 'Bobby',
    }
    assert await linked_names(world['recipient'], world['owner'], []) == {}


@pytest.mark.asyncio
async def test_no_face_moves_and_no_person_changes(world: dict[str, Any]) -> None:
    tables = 'SELECT count(*), coalesce(sum(entity_key), 0) FROM entities WHERE project_id = %s'
    before = [
        world['conn'].execute(tables, (p,)).fetchone() for p in (world['owner'], world['recipient'])
    ]
    state = (
        "SELECT string_agg(name, ',' ORDER BY entity_key) FROM entity_state WHERE project_id = %s"
    )
    names = [
        world['conn'].execute(state, (p,)).fetchone() for p in (world['owner'], world['recipient'])
    ]
    _link(world['conn'], world, world['mine'], world['theirs_id'])
    await _names(world)
    assert before == [
        world['conn'].execute(tables, (p,)).fetchone() for p in (world['owner'], world['recipient'])
    ]
    assert names == [
        world['conn'].execute(state, (p,)).fetchone() for p in (world['owner'], world['recipient'])
    ]


# --- the proposals job ---------------------------------------------------------------------------------------


def _owner(conn: Any, w: PeopleWorld) -> int:
    """A new active person who owns the library (the one a new library starts with is the deployment's)."""
    owner = person(conn)
    conn.execute(
        "UPDATE project_members SET user_key = %s WHERE project_id = %s AND role = 'owner'",
        (owner, w.project),
    )
    return owner


def _share_library(w: PeopleWorld, recipient: int | None = None) -> dict[str, Any]:
    """A person owns the library; their album holds the library's photos 1..n and is shared with ``recipient``."""
    with psycopg.connect(w.pg.conninfo('super'), autocommit=True) as conn:
        owner = _owner(conn, w)
        album = entity(conn, w.project)
        share = album_share(conn, w.project, album)
        if recipient is not None:
            grant(conn, Library(w.project, owner, album, share), user=recipient)
    return {'owner': owner, 'album': album, 'share': share}


def _in_album(w: PeopleWorld, album: int, photo: int) -> None:
    w.sql(
        'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, source, position) '
        "VALUES (%s, %s, 'photo', %s, 'human', 1)",
        album, w.project, photo,
    )  # fmt: skip


def _processed(w: PeopleWorld, photos: list[int]) -> None:
    """Both face checks of the photos are done: the share rule leaves out a photo that is not processed."""
    w.pending(photos)
    w.sql(
        "UPDATE analysis_ledger SET state = 'done' WHERE photo_key = ANY(%s) AND kind = 'face_grouping'",
        photos,
    )
    w.sql(
        'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
        "SELECT p, %s, 'face_detector', (SELECT analyser_id FROM analysers WHERE name = 'people-test'), 'done' "
        'FROM unnest(%s::bigint[]) p',
        w.project,
        photos,
    )


def _someone(w: PeopleWorld, axis: int, first_photo: int, *, album: int | None, name: str) -> int:
    """A named person of three faces of one look, each a reference face; their photos join ``album``."""
    someone = w.person()
    w.name(someone, name)
    for face in put_faces(w, [(look(axis), first_photo + i) for i in range(3)]):
        w.assign(face, someone)
        w.prototype(face, someone)
    photos = [w.photo(first_photo + i) for i in range(3)]
    _processed(w, photos)
    if album is not None:
        for photo in photos:
            _in_album(w, album, photo)
    return someone


def _entity_id(w: PeopleWorld, key: int) -> uuid.UUID:
    return w.sql('SELECT entity_id FROM entities WHERE entity_key = %s', key)[0][0]


@pytest.fixture
def libraries(pg: Any, bound_async_engine: Any) -> dict[str, Any]:
    """The recipient's library R (Anna, axis 0) and the owner's O (Mum's Anna, axis 0, in the shared album; Bob,
    axis 5, in the shared album; Cara, axis 0, in no shared photo)."""
    mine, theirs = new_people_world(pg), new_people_world(pg)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        user = _owner(conn, mine)
    shared = _share_library(theirs, user)
    anna = _someone(mine, 0, 1, album=None, name='Anna')
    mums_anna = _someone(theirs, 0, 1, album=shared['album'], name="Mum's Anna")
    return {
        'mine': mine,
        'theirs': theirs,
        'user': user,
        'anna': anna,
        'mums_anna': mums_anna,
        **shared,
    }


def _match(lib: dict[str, Any]) -> MatchResult:
    mine: PeopleWorld = lib['mine']
    return asyncio.run(match_person(mine.project, _entity_id(mine, lib['anna']), lib['user']))


def _links(lib: dict[str, Any]) -> list[tuple[Any, ...]]:
    return lib['mine'].sql(
        'SELECT other_project_id, other_person_entity_id, state FROM person_links WHERE project_id = %s',
        lib['mine'].project,
    )


def test_the_same_face_in_a_shared_photo_is_proposed_to_the_recipient_only(
    libraries: dict[str, Any],
) -> None:
    result = _match(libraries)
    assert (result.proposed, result.libraries) == (1, 1)
    assert _links(libraries) == [
        (
            libraries['theirs'].project,
            _entity_id(libraries['theirs'], libraries['mums_anna']),
            'proposed',
        )
    ]
    assert (
        libraries['theirs'].sql(
            'SELECT count(*) FROM person_links WHERE project_id = %s', libraries['theirs'].project
        )[0][0]
        == 0
    )


def test_a_second_run_proposes_nothing_again(libraries: dict[str, Any]) -> None:
    _match(libraries)
    assert _match(libraries).proposed == 0
    assert len(_links(libraries)) == 1


def test_a_person_with_no_face_in_a_shared_photo_is_never_proposed(
    libraries: dict[str, Any],
) -> None:
    theirs: PeopleWorld = libraries['theirs']
    theirs.sql('DELETE FROM membership_state WHERE entity_key = %s', libraries['album'])
    assert _match(libraries).proposed == 0
    assert _links(libraries) == []


def test_the_owners_person_list_is_not_read_beyond_the_shared_photos(
    libraries: dict[str, Any],
) -> None:
    cara = _someone(
        libraries['theirs'], 0, 50, album=None, name='Cara'
    )  # same look, in no shared photo
    _match(libraries)
    assert [r[1] for r in _links(libraries)] == [
        _entity_id(libraries['theirs'], libraries['mums_anna'])
    ]
    assert cara != libraries['mums_anna']


def test_a_never_share_person_a_ruled_person_and_a_forgotten_person_are_never_proposed(
    libraries: dict[str, Any],
) -> None:
    theirs: PeopleWorld = libraries['theirs']
    key = libraries['mums_anna']
    theirs.sql(
        'INSERT INTO person_share_optouts (project_id, person_entity_key) VALUES (%s, %s)',
        theirs.project,
        key,
    )
    assert _match(libraries).proposed == 0
    theirs.sql('DELETE FROM person_share_optouts')
    theirs.sql(
        'INSERT INTO exclusion_rules (project_id, subject_kind, subject, level, enabled, revision) '
        "VALUES (%s, 'person', %s::jsonb, 'block', false, 1)",
        theirs.project, f'{{"entity_key": {key}}}',
    )  # fmt: skip
    assert _match(libraries).proposed == 0
    theirs.sql('DELETE FROM exclusion_rules')
    theirs.forget(key)
    assert _match(libraries).proposed == 0
    assert _links(libraries) == []


def test_a_kept_out_person_of_the_recipient_is_not_proposed(
    libraries: dict[str, Any],
) -> None:
    mine: PeopleWorld = libraries['mine']
    mine.sql(
        'INSERT INTO person_share_optouts (project_id, person_entity_key) VALUES (%s, %s)',
        mine.project,
        libraries['anna'],
    )
    assert _match(libraries).proposed == 0


def test_a_different_person_is_not_proposed_below_the_cosine(
    libraries: dict[str, Any],
) -> None:
    _someone(libraries['theirs'], 5, 80, album=libraries['album'], name='Bob')
    result = _match(libraries)
    assert result.proposed == 1  # Anna goes to Mum's Anna only, never to Bob
    assert [r[1] for r in _links(libraries)] == [
        _entity_id(libraries['theirs'], libraries['mums_anna'])
    ]


def test_a_library_of_another_face_space_is_skipped_with_the_reason(
    libraries: dict[str, Any],
) -> None:
    theirs: PeopleWorld = libraries['theirs']
    theirs.sql(
        "UPDATE embedding_spaces SET model_version_id = (SELECT model_version_id FROM embedding_spaces WHERE target <> 'face' LIMIT 1) WHERE project_id = %s AND target = 'face'",
        theirs.project,
    )
    result = _match(libraries)
    assert result.skipped == {str(theirs.project): SKIP_FACE_SPACE}
    assert (result.proposed, _links(libraries)) == (0, [])


def test_matching_changes_no_face_and_no_person(libraries: dict[str, Any]) -> None:
    def snapshot() -> list[Any]:
        return [
            w.sql(
                'SELECT (SELECT count(*) FROM faces), (SELECT count(*) FROM entities), '
                "(SELECT coalesce(string_agg(person_entity_key::text || person_state, ',' ORDER BY face_key), '') FROM face_state), "
                "(SELECT coalesce(string_agg(name, ',' ORDER BY entity_key), '') FROM entity_state)"
            )
            for w in (libraries['mine'], libraries['theirs'])
        ]

    before = snapshot()
    _match(libraries)
    assert snapshot() == before


def test_a_person_whose_shared_photos_the_share_rule_leaves_out_is_not_proposed(
    libraries: dict[str, Any],
) -> None:
    theirs: PeopleWorld = libraries['theirs']
    theirs.sql('UPDATE photo_state SET hidden = true WHERE project_id = %s', theirs.project)
    assert _match(libraries).proposed == 0
    theirs.sql('UPDATE photo_state SET hidden = false WHERE project_id = %s', theirs.project)
    theirs.sql(
        "DELETE FROM analysis_ledger WHERE kind = 'face_detector' AND project_id = %s",
        theirs.project,
    )
    assert _match(libraries).proposed == 0  # not processed yet
    assert _links(libraries) == []


@pytest.mark.parametrize(('cosine', 'proposed'), [(0.3, 0), (0.6, 1)])
def test_a_pair_is_proposed_from_the_automatic_cosine_and_not_below_it(
    libraries: dict[str, Any], cosine: float, proposed: int
) -> None:
    theirs: PeopleWorld = libraries['theirs']
    theirs.sql('DELETE FROM membership_state WHERE project_id = %s', theirs.project)
    near = theirs.person()
    for face in put_faces(theirs, [(blend(look(0), look(9), cosine), 60 + i) for i in range(3)]):
        theirs.assign(face, near)
        theirs.prototype(face, near)
    photos = [theirs.photo(60 + i) for i in range(3)]
    _processed(theirs, photos)
    for photo in photos:
        _in_album(theirs, libraries['album'], photo)
    assert _match(libraries).proposed == proposed
    assert len(_links(libraries)) == proposed
