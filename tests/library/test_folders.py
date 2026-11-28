"""The folder tree and the folder filter (lane L-FT): the offline tier and the database tier."""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from src.db.queries.item_filter.scope import FilterScope
from src.db.queries.library_filter import FAMILIES, PENDING, folders, known_fields
from src.db.repos import library_folders as reads
from src.domain.library_filter import FILTER_FIELDS, LibraryFilterSpec
from src.domain.list_totals import Total
from src.services.library import folders as tree
from src.services.library.query import ListSpec, build


SCOPE = FilterScope(project_id=uuid.uuid4())


@pytest.mark.parametrize(
    ('prefix', 'end'),
    [
        ('a/', 'a0'),
        ('source/nas/Trips/', 'source/nas/Trips0'),
        ('Zoë', 'Zoì'),
        ('x\ud7ff', 'x\ue000'),
        ('x\U0010ffff', 'y'),
    ],
)
def test_prefix_end_is_the_next_string_in_code_point_order(prefix: str, end: str) -> None:
    assert folders.prefix_end(prefix) == end


@pytest.mark.parametrize('prefix', ['', '\U0010ffff'])
def test_a_prefix_with_no_upper_bound_is_refused(prefix: str) -> None:
    with pytest.raises(ValueError, match='folder'):
        folders.prefix_end(prefix)


def test_the_folder_is_a_family_of_its_own_and_no_longer_pending() -> None:
    assert FAMILIES['folders'].fields == frozenset({'folder'})
    assert 'folders' not in PENDING
    assert 'folder' in known_fields()
    assert 'folder_prefix' not in FILTER_FIELDS


def test_a_list_that_sets_folder_builds_one_range_in_byte_order_over_the_projects_photos() -> None:
    built = build(SCOPE, ListSpec(LibraryFilterSpec(folder='source/nas/Trips/')))
    [term] = [w for w in built.where if 'storage_key' in w]
    assert term.startswith('s.photo_key IN (SELECT p.photo_key FROM photos p WHERE p.project_id = ')
    assert 'p.storage_key COLLATE "C" >= ' in term
    assert 'p.storage_key COLLATE "C" < ' in term
    assert 's.project_id' not in term, 'a correlated subquery cannot be a semi-join'
    values = list(built.params.values())
    assert 'source/nas/Trips/' in values
    assert 'source/nas/Trips0' in values
    assert values.count(SCOPE.project_id) == 2


def test_the_old_folder_term_of_the_media_family_is_gone() -> None:
    from src.db.queries.library_filter import media

    assert frozenset({'serial_suffix'}) == media.FIELDS
    assert not hasattr(media, 'prefix_end')


def test_an_empty_folder_is_a_400_not_the_whole_library() -> None:
    with pytest.raises(ValueError, match='folder'):
        build(SCOPE, ListSpec(LibraryFilterSpec(folder='')))


# --- the offline tier of the tree service -----------------------------------------------------------


@pytest.mark.parametrize(
    ('raw', 'clean'),
    [
        ('', ''),
        ('source/nas', 'source/nas/'),
        ('source/nas/', 'source/nas/'),
        ('source/nas/Zoë et Léa', 'source/nas/Zoë et Léa/'),
    ],
)
def test_a_path_is_cleaned_to_a_folder_prefix(raw: str, clean: str) -> None:
    assert tree.clean_path(raw) == clean


@pytest.mark.parametrize('raw', ['/', '//', 'a//b', 'a/../b', './a', 'a\\b', 'a\x00b', '..'])
def test_a_path_no_stored_key_can_have_is_refused(raw: str) -> None:
    assert tree.clean_path(raw) is None


def test_a_folders_range_is_its_prefix_and_the_character_after_the_slash() -> None:
    assert tree.own_range('source/nas/a/') == ('source/nas/a/', 'source/nas/a0')


def test_the_note_says_why_the_numbers_differ_and_is_silent_when_they_do_not() -> None:
    held, shown = Total(1240), Total(1100)
    note = tree.timeline_note(held, shown)
    assert note is not None
    assert '1,240' in note
    assert '1,100' in note
    assert tree.timeline_note(held, Total(1240)) is None
    assert tree.timeline_note(held, Total.not_counted()) is None
    assert tree.timeline_note(Total(10_000, capped=True), Total(10_000, capped=True)) is None
    assert '10,000+' in (tree.timeline_note(Total(10_000, capped=True), Total(40)) or '')


def test_a_cursor_of_another_folder_is_refused() -> None:
    from src.services.curation.list_cursor import CursorError, encode_cursor

    foreign = encode_cursor('folders:source/other/', ['a'])
    with pytest.raises(CursorError):
        tree._after(foreign, 'folders:source/nas/')
    assert tree._after(encode_cursor('folders:source/nas/', ['a']), 'folders:source/nas/') == 'a'
    assert tree._after(None, 'folders:source/nas/') is None


def test_every_folder_statement_compares_in_byte_order_and_never_uses_offset() -> None:
    for statement in (reads.CHILD_NAMES, reads.CHILD_COUNTS):
        sql = str(statement)
        assert 'COLLATE "C"' in sql
        assert 'OFFSET' not in sql.upper()
        assert 'p.storage_key >=' not in sql
        assert 'p.storage_key <' not in sql


# --- the database tier (pending wave run: needs PostgreSQL 18 made like the product's) ---------------

# one photo per key: the tree of the first test (6 levels, siblings around "/")
SIBLINGS = ('a', 'a-b', 'a b', 'a0')


def _tree_keys() -> list[str]:
    keys = [
        f'source/nas/Trips/2019/Lisbon/Day{d}/Morning/img{i}.jpg'
        for d in range(1, 4)
        for i in range(40)
    ]
    keys += [f'source/nas/Trips/2019/Porto/Day1/Evening/img{i}.jpg' for i in range(25)]
    keys += [f'source/nas/Trips/2019/direct{i}.jpg' for i in range(7)]
    keys += [f'source/nas/Trips/2020/Zoë et Léa/Été/img{i}.jpg' for i in range(15)]
    keys += [
        f'source/nas/Sibs/{name}/img{i}.jpg' for name in SIBLINGS for i in range(3 + len(name))
    ]
    keys += [f'store/projects/1/originals/{i % 256:02x}/{i:064x}' for i in range(30)]
    return keys


async def _seed(pg: Any, slug: str, keys: list[str]) -> Any:
    import os

    import psycopg
    from _library_gf_seed import library_project

    from src.db.repos.photos import NewPhoto, insert_photos
    from src.db.session import async_session_factory, project_tx

    project = library_project(pg, slug)
    new = [
        NewPhoto(uuid.uuid4().hex, os.urandom(16), os.urandom(32), k, 10, 4, 3, 1, 'gpu', 'upload')
        for k in keys
    ]
    async with async_session_factory()() as session, project_tx(session, project):
        await insert_photos(session, project, new)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute('SELECT slug FROM projects WHERE id = %s', (project,)).fetchone()
    assert row is not None
    return project, row[0]


def _roots(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake() -> list[tree.Root]:
        return [tree.Root('NAS', 'source/nas/'), tree.Root('Uploads', 'store/')]

    monkeypatch.setattr(tree, '_roots', fake)


async def _list(project: uuid.UUID, slug: str, path: str, cursor: str | None = None) -> Any:
    from dataclasses import replace

    from src.config.curation_accessors import base_curation_config
    from src.config.project_context import bind_project
    from src.config.projects import new_project_record
    from src.db.session import async_session_factory

    record = replace(new_project_record(slug, base_curation_config()), kind='library')
    with bind_project(record):
        async with async_session_factory()() as session:
            return await tree.list_folders(session, project, path, cursor)


def _expected(keys: list[str], path: str) -> dict[str, int]:
    """The photos below each child folder of ``path``: the grouped count over the stored keys."""
    counted: dict[str, int] = {}
    for key in keys:
        if key.startswith(path) and '/' in key[len(path) :]:
            child = key[len(path) :].split('/', 1)[0]
            counted[child] = counted.get(child, 0) + 1
    return counted


async def _walk(project: uuid.UUID, slug: str, path: str, keys: list[str]) -> int:
    """Every folder of the tree: its listed counts equal the grouped count; returns folders visited."""
    answer = await _list(project, slug, path)
    listed = {n.name: n.count for n in answer.folders}
    assert listed == _expected(keys, path), path
    assert all(not n.count_capped and not n.count_unknown for n in answer.folders)
    below = {n.name: n.has_children for n in answer.folders}
    for name, has in below.items():
        assert has == bool(_expected(keys, f'{path}{name}/')), f'{path}{name}'
    visited = 1
    for node in answer.folders:
        if node.path.startswith('store/'):
            continue
        visited += await _walk(project, slug, node.path, keys)
    return visited


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_the_counts_of_a_six_level_tree_equal_the_grouped_count_over_the_stored_keys(
    pg, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    _roots(monkeypatch)
    keys = _tree_keys()

    async def scenario() -> int:
        project, slug = await _seed(pg, 'fttree', keys)
        top = await _list(project, slug, '')
        assert [(n.name, n.count) for n in top.folders] == [
            ('NAS', len(keys) - 30),
            ('Uploads', 30),
        ]
        assert top.total == len(keys)
        return await _walk(project, slug, 'source/nas/', keys)

    assert asyncio.run(scenario()) > 15


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_the_siblings_around_a_slash_are_four_folders_and_each_holds_only_its_own(
    pg, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    from src.db.session import async_session_factory, project_tx
    from src.services.library import query, timeline

    _roots(monkeypatch)
    keys = _tree_keys()

    async def scenario() -> None:
        project, slug = await _seed(pg, 'ftsib', keys)
        listed = await _list(project, slug, 'source/nas/Sibs/')
        assert [n.name for n in listed.folders] == ['a b', 'a-b', 'a', 'a0']  # byte order
        assert [n.count for n in listed.folders] == [3 + len(n.name) for n in listed.folders]
        async with async_session_factory()() as session, project_tx(session, project):
            for node in listed.folders:
                asked = LibraryFilterSpec(folder=node.path)
                scope = await timeline.scope_for(session, project, asked)
                page = await query.page_keys(
                    session, scope, ListSpec(asked), cursor=None, limit=200
                )
                assert len(page.photo_keys) == node.count, node.path

    asyncio.run(scenario())


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_a_folder_with_files_and_subfolders_counts_both_and_lists_only_the_subfolders(
    pg, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    _roots(monkeypatch)
    keys = _tree_keys()

    async def scenario() -> None:
        project, slug = await _seed(pg, 'ftmixed', keys)
        year = await _list(project, slug, 'source/nas/Trips/2019/')
        assert [n.name for n in year.folders] == ['Lisbon', 'Porto']
        assert year.total == 3 * 40 + 25 + 7  # the seven files directly in it are counted too
        assert year.count_in_timeline == year.total
        assert year.timeline_note is None

    asyncio.run(scenario())


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_a_folder_whose_photos_are_all_trashed_keeps_its_count_and_the_timeline_says_zero(
    pg, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    import psycopg

    _roots(monkeypatch)
    keys = _tree_keys()

    async def scenario() -> None:
        project, slug = await _seed(pg, 'fttrash', keys)
        with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
            conn.execute(
                'UPDATE photo_state SET trashed_at = now() WHERE project_id = %s AND photo_key IN '
                "(SELECT photo_key FROM photos WHERE project_id = %s AND storage_key LIKE 'source/nas/Trips/2020/%%')",
                (project, project),
            )
        answer = await _list(project, slug, 'source/nas/Trips/2020/')
        assert answer.total == 15
        assert answer.count_in_timeline == 0
        assert answer.timeline_note is not None

    asyncio.run(scenario())


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_uploads_is_one_node_with_no_subfolders_and_a_path_under_no_root_is_refused(
    pg, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    _roots(monkeypatch)
    keys = _tree_keys()

    async def scenario() -> None:
        project, slug = await _seed(pg, 'ftup', keys)
        top = await _list(project, slug, '')
        [uploads] = [n for n in top.folders if n.name == 'Uploads']
        assert (uploads.path, uploads.count, uploads.has_children) == ('store/', 30, False)
        assert (await _list(project, slug, 'store/')).folders == []
        for outside in ('source/other/', 'projects/', 'source/nas/../x', 'source'):
            with pytest.raises(tree.FolderNotFoundError, match='not under any'):
                await _list(project, slug, outside)

    asyncio.run(scenario())


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_a_folder_of_more_than_five_hundred_children_pages_by_name(
    pg, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    _roots(monkeypatch)
    keys = [f'source/nas/Many/f{i:04d}/img.jpg' for i in range(1_100)]

    async def scenario() -> None:
        project, slug = await _seed(pg, 'ftpage', keys)
        names: list[str] = []
        cursor = None
        pages = 0
        while True:
            answer = await _list(project, slug, 'source/nas/Many/', cursor)
            assert len(answer.folders) <= tree.PAGE
            names += [n.name for n in answer.folders]
            pages += 1
            cursor = answer.next_cursor
            if cursor is None:
                break
        assert pages == 3
        assert names == [f'f{i:04d}' for i in range(1_100)]

    asyncio.run(scenario())
