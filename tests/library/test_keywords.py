"""The keyword tree, tagging and the import of the keywords files carry (database tier, pending the wave run).

A keyword is an entity and tagging a photo a membership claim through lane GF's act path; the keywords
the capture reader found are machine memberships a person's removal beats.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import psycopg
import pytest
from _metadata_world import Shot, capture_rows, search_doc, world

from src.core.exceptions import RequestRejectedError
from src.db.session import async_session_factory
from src.services.library.metadata import keyword_import, keywords
from src.services.record import human


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


async def _tree(project: uuid.UUID, limit: int = 100) -> list[Any]:
    async with async_session_factory()() as session:
        page, _cursor, _total, _capped = await keywords.keyword_page(session, project, None, limit)
    return page


def _members(pg: Any, key: int) -> dict[str, str]:
    """keyword path to membership source for one photo."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        rows = conn.execute(
            'SELECT es.path, ms.source FROM membership_state ms '
            "JOIN entity_state es ON es.entity_key = ms.entity_key AND es.kind = 'keyword' "
            "WHERE ms.subject_kind = 'photo' AND ms.subject_key = %s",
            (key,),
        ).fetchall()
    return dict(rows)


def test_the_tree_pages_in_index_order_with_counts_and_a_duplicate_name_is_409(pg) -> None:
    async def scenario() -> Any:
        w = await world(pg, 'tree', [Shot(), Shot()])
        travel = await keywords.create_keyword(w.project, 'Travel', None)
        portugal = await keywords.create_keyword(w.project, 'Portugal', travel.keyword_id)
        await keywords.create_keyword(w.project, 'Archive', None)
        await keywords.tag_photos(w.project, w.keys, add=['Travel/Portugal'], remove=[])
        await keywords.tag_photos(w.project, w.keys[:1], add=['Travel'], remove=[])
        with pytest.raises(human.KeywordExistsError):
            await keywords.create_keyword(w.project, 'portugal', travel.keyword_id)
        async with async_session_factory()() as session:
            first = await keywords.keyword_page(session, w.project, None, 2)
            second = await keywords.keyword_page(session, w.project, first[1], 2)
        return portugal, await _tree(w.project), first, second

    portugal, everything, first, second = asyncio.run(scenario())
    # children (a parent key) come before the top level, whose parent is null (NULLS LAST)
    assert [k.path for k in everything] == ['Travel/Portugal', 'Archive', 'Travel']
    assert {k.path: k.count for k in everything} == {
        'Travel/Portugal': 2,
        'Archive': 0,
        'Travel': 2,
    }
    assert [k.path for k in first[0]] == ['Travel/Portugal', 'Archive']
    assert first[1] is not None
    assert [k.path for k in second[0]] == ['Travel']
    assert second[1] is None
    assert (first[2], first[3]) == (3, False)
    assert portugal.source == 'user'


def test_a_rename_moves_the_paths_of_its_children_and_refreshes_the_search_copy(pg) -> None:
    async def scenario() -> Any:
        w = await world(pg, 'rename', [Shot()])
        await keywords.tag_photos(w.project, w.keys, add=['Travel/Portugal/Lisbon'], remove=[])
        travel = next(k for k in await _tree(w.project) if k.path == 'Travel')
        before = search_doc(pg, w.keys[0])
        renamed = await keywords.patch_keyword(
            w.project, travel.keyword_id, name='Trips', parent_id=None, move=False
        )
        tree = await _tree(w.project)
        lisbon = next(k for k in tree if k.path == 'Trips/Portugal/Lisbon')
        await keywords.patch_keyword(
            w.project, lisbon.keyword_id, name='Lisboa', parent_id=None, move=False
        )
        return w, renamed, tree, before

    w, renamed, tree, before = asyncio.run(scenario())
    assert renamed.path == 'Trips'
    assert sorted(k.path for k in tree) == ['Trips', 'Trips/Portugal', 'Trips/Portugal/Lisbon']
    assert before is not None
    assert 'lisbon' in before
    assert _members(pg, w.keys[0]) == {'Trips/Portugal/Lisboa': 'human'}
    after = search_doc(pg, w.keys[0])
    assert after is not None
    assert 'lisboa' in after
    assert 'lisbon' not in after


def test_delete_with_children_is_refused_and_a_delete_is_undone_by_its_operation(pg) -> None:
    async def scenario() -> Any:
        w = await world(pg, 'delete', [Shot(), Shot()])
        await keywords.tag_photos(w.project, w.keys, add=['Food/Pizza'], remove=[])
        food = next(k for k in await _tree(w.project) if k.path == 'Food')
        pizza = next(k for k in await _tree(w.project) if k.path == 'Food/Pizza')
        with pytest.raises(RequestRejectedError) as refused:
            await keywords.delete_keyword(w.project, food.keyword_id)
        gone = await keywords.delete_keyword(w.project, pizza.keyword_id)
        after_delete = [k.path for k in await _tree(w.project)]
        members = [_members(pg, k) for k in w.keys]
        # the same name comes back as the same keyword, not a conflict
        again = await keywords.create_keyword(w.project, 'Pizza', food.keyword_id)
        return refused.value, gone, after_delete, members, pizza, again

    refused, gone, after_delete, members, pizza, again = asyncio.run(scenario())
    assert refused.status_code == 409
    assert gone.count == 2
    assert after_delete == ['Food']
    assert members == [{}, {}]
    assert again.keyword_id == pizza.keyword_id


def test_a_merge_moves_the_photos_to_the_target(pg) -> None:
    async def scenario() -> Any:
        w = await world(pg, 'merge', [Shot(), Shot()])
        await keywords.tag_photos(w.project, w.keys[:1], add=['Pizza'], remove=[])
        await keywords.tag_photos(w.project, w.keys, add=['Food'], remove=[])
        tree = {k.path: k for k in await _tree(w.project)}
        merged = await keywords.merge_keyword(
            w.project, tree['Pizza'].keyword_id, tree['Food'].keyword_id
        )
        return w, merged, [k.path for k in await _tree(w.project)]

    w, merged, paths = asyncio.run(scenario())
    assert merged.path == 'Food'
    assert merged.count == 2
    assert paths == ['Food']
    assert [_members(pg, k) for k in w.keys] == [{'Food': 'human'}, {'Food': 'human'}]


def test_tagging_removes_a_keyword_and_the_search_copy_follows(pg) -> None:
    async def scenario() -> Any:
        w = await world(pg, 'tag', [Shot()])
        first = await keywords.tag_photos(w.project, w.keys, add=['Pastel de nata'], remove=[])
        tagged = search_doc(pg, w.keys[0])
        await keywords.tag_photos(
            w.project, [*w.keys, 10**9], add=[], remove=['Pastel de nata', 'None']
        )
        return w, first, tagged

    w, first, tagged = asyncio.run(scenario())
    assert first.written == 1
    assert tagged is not None
    assert 'nata' in tagged
    assert _members(pg, w.keys[0]) == {}
    after = search_doc(pg, w.keys[0])
    assert after is None or 'nata' not in after


def test_read_keywords_become_machine_memberships_and_a_removal_beats_the_import(pg) -> None:
    async def scenario() -> Any:
        w = await world(
            pg,
            'import',
            [Shot(keywords=('Food/Pizza', 'lisbon')), Shot(keywords=('lisbon',)), Shot()],
        )
        first = await keyword_import.import_read_keywords(w.project)
        before = [_members(pg, k) for k in w.keys]
        again = await keyword_import.import_read_keywords(w.project)
        await keywords.tag_photos(w.project, w.keys[:1], add=[], remove=['Food/Pizza'])
        await keyword_import.import_read_keywords(w.project)
        removed = _members(pg, w.keys[0])
        # a re-read of the files: photo 0 no longer carries 'lisbon'
        await capture_rows(w.project, w.keys[:1], [Shot(keywords=('Food/Pizza',))])
        await keyword_import.import_read_keywords(w.project)
        return w, first, again, before, removed, _members(pg, w.keys[0]), await _tree(w.project)

    _w, first, again, before, removed, reread, tree = asyncio.run(scenario())
    assert (first.photos, first.keywords_created, first.edges) == (2, 3, 3)
    assert again.keywords_created == 0
    assert before == [
        {'Food/Pizza': 'machine', 'lisbon': 'machine'},
        {'lisbon': 'machine'},
        {},
    ]
    assert removed == {'lisbon': 'machine'}
    assert reread == {}
    assert {k.path: k.source for k in tree}['Food/Pizza'] == 'file'
