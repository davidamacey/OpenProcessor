"""A keyword rename or move is one transaction: the name and cycle checks, the subtree lock and the claim.

The offline tests run ``patch_keyword`` against an in-memory tree and a recording stand-in for the
writer, so they prove what the builder decides under the locks (order of the lock and the check, the
name that is taken, the cycle). The database tests (pending the wave run) prove it on rows: a keyword on
10,000 photos is renamed with one claim and no membership row rewritten, one Undo puts it back, and two
concurrent renames to one name give one success and one ``KeywordExistsError``.
"""

from __future__ import annotations

import asyncio
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import psycopg
import pytest
from _metadata_world import Shot, world

from src.core.exceptions import RequestRejectedError
from src.db.repos import library_keywords as repo, library_sidecars
from src.db.session import async_session_factory, project_tx
from src.services.library.metadata import keyword_import, keywords
from src.services.record import human


def _row(key: int, name: str, parent: int | None, path: str) -> repo.KeywordRow:
    return repo.KeywordRow(
        entity_key=key,
        entity_id=str(uuid.UUID(int=key)),
        name=name,
        name_key=name.casefold(),
        parent_key=parent,
        parent_id=None if parent is None else str(uuid.UUID(int=parent)),
        path=path,
        hidden=False,
        state='active',
        merged_into=None,
        machine=False,
    )


@dataclass
class Tree:
    """Keywords 1 Travel, 2 Travel/Portugal, 3 Travel/Portugal/Lisbon, 4 Archive, 5 Holiday."""

    rows: dict[int, repo.KeywordRow] = field(
        default_factory=lambda: {
            1: _row(1, 'Travel', None, 'Travel'),
            2: _row(2, 'Portugal', 1, 'Travel/Portugal'),
            3: _row(3, 'Lisbon', 2, 'Travel/Portugal/Lisbon'),
            4: _row(4, 'Archive', None, 'Archive'),
            5: _row(5, 'Holiday', None, 'Holiday'),
        }
    )
    events: list[str] = field(default_factory=list)
    locked: list[list[int]] = field(default_factory=list)
    grow_once: tuple[int, int] | None = None
    """``(child, parent)``: the first lock call adds this edge, as a concurrent writer's commit would."""
    drafts: list[Any] = field(default_factory=list)

    def below(self, keys: list[int]) -> list[int]:
        found = set(keys)
        while True:
            more = {r.entity_key for r in self.rows.values() if r.parent_key in found} - found
            if not more:
                return sorted(found)
            found |= more


@pytest.fixture
def tree(monkeypatch: pytest.MonkeyPatch) -> Tree:
    t = Tree()
    session = object()

    @asynccontextmanager
    async def a_session() -> Any:
        yield session

    @asynccontextmanager
    async def a_tx(_session: Any, _project: Any) -> Any:
        yield

    async def entity_keys_by_id(_s: Any, _p: Any, ids: list[str]) -> dict[str, int]:
        by_id = {r.entity_id: r.entity_key for r in t.rows.values()}
        return {i: by_id[i] for i in ids if i in by_id}

    async def keyword_rows(_s: Any, keys: list[int]) -> dict[int, repo.KeywordRow]:
        return {k: t.rows[k] for k in keys if k in t.rows}

    async def keyword_subtree(_s: Any, keys: list[int]) -> list[int]:
        t.events.append('subtree')
        return t.below(list(keys))

    async def lock_entities(_s: Any, keys: Any) -> list[int]:
        wanted = sorted(set(keys))
        t.events.append('lock')
        t.locked.append(wanted)
        if t.grow_once is not None:
            child, parent = t.grow_once
            t.grow_once = None
            old = t.rows[child]
            t.rows[child] = _row(child, old.name or '', parent, old.path or '')
        return wanted

    async def lock_keyword_name(_s: Any, _p: Any, _name_key: str, _parent: int | None) -> None:
        t.events.append('name_lock')

    async def keyword_key_by_name(
        _s: Any, _p: Any, name_key: str, parent: int | None
    ) -> int | None:
        t.events.append('name_check')
        for r in t.rows.values():
            if r.parent_key == parent and r.name_key == name_key:
                return r.entity_key
        return None

    async def run_gallery_one(_project: Any, *, build_for: Any, **_kw: Any) -> Any:
        build = await build_for(session, 'op-1')
        t.drafts = list(build(SimpleNamespace()))
        return human.GalleryOneResult(uuid.uuid4(), 'written')

    async def read_keyword(_project: Any, key: int) -> Any:
        return t.rows[key]

    monkeypatch.setattr(keywords, 'async_session_factory', lambda: a_session)
    monkeypatch.setattr(keywords, 'project_tx', a_tx)
    monkeypatch.setattr(keywords, 'entity_keys_by_id', entity_keys_by_id)
    monkeypatch.setattr(keywords.repo, 'keyword_rows', keyword_rows)
    monkeypatch.setattr(keywords, 'keyword_subtree', keyword_subtree)
    monkeypatch.setattr(keywords, 'keyword_key_by_name', keyword_key_by_name)
    monkeypatch.setattr(keywords, 'lock_keyword_name', lock_keyword_name)
    monkeypatch.setattr(keywords, 'lock_entities', lock_entities, raising=False)
    monkeypatch.setattr(keywords.human, 'run_gallery_one', run_gallery_one)
    monkeypatch.setattr(keywords, 'read_keyword', read_keyword)
    return t


def _id(key: int) -> str:
    return str(uuid.UUID(int=key))


def _patch(tree_: Tree, key: int, **kw: Any) -> Any:
    args = {'name': None, 'parent_id': None, 'move': False, **kw}
    return asyncio.run(keywords.patch_keyword(uuid.uuid4(), _id(key), **args))


def test_a_name_taken_under_the_parent_is_refused_inside_the_transaction_with_its_keyword(
    tree: Tree,
) -> None:
    with pytest.raises(human.KeywordExistsError) as refused:
        _patch(tree, 4, name='holiday')
    assert refused.value.entity_id == _id(5)
    assert tree.drafts == []


def test_the_subtree_and_the_new_parent_are_locked_before_the_name_is_checked(tree: Tree) -> None:
    _patch(tree, 2, name='Algarve', parent_id=_id(4), move=True)
    assert tree.locked[0] == [2, 3, 4]
    assert tree.events.index('lock') < tree.events.index('name_check')
    # the name's own lock comes right before its check: a second writer of the name waits there
    assert tree.events.index('name_lock') == tree.events.index('name_check') - 1
    (draft,) = tree.drafts
    assert draft.payload.name == 'Algarve'
    assert str(draft.payload.parent_entity_id) == _id(4)


def test_a_rename_to_its_own_name_in_another_case_is_not_a_clash(tree: Tree) -> None:
    _patch(tree, 5, name='HOLIDAY')
    (draft,) = tree.drafts
    assert draft.payload.name == 'HOLIDAY'


def test_a_move_under_a_descendant_is_refused_after_the_lock(tree: Tree) -> None:
    with pytest.raises(RequestRejectedError) as refused:
        _patch(tree, 1, parent_id=_id(3), move=True)
    assert refused.value.status_code == 422
    assert tree.locked, 'the check reads the subtree the locks hold'


def test_a_child_added_while_waiting_for_the_locks_is_locked_in_the_next_round(
    tree: Tree,
) -> None:
    tree.grow_once = (4, 3)  # a concurrent writer moves Archive under Lisbon
    _patch(tree, 1, name='Trips')
    assert tree.locked == [[1, 2, 3], [1, 2, 3, 4]]


def test_a_missing_keyword_is_404_before_any_write(tree: Tree) -> None:
    with pytest.raises(RequestRejectedError) as refused:
        asyncio.run(
            keywords.patch_keyword(
                uuid.uuid4(), str(uuid.uuid4()), name='x', parent_id=None, move=False
            )
        )
    assert refused.value.status_code == 404


# --- database tier (pending the wave run) -------------------------------------------------------

PHOTOS = 10_000


def _membership(pg: Any, name: str) -> tuple[int, int]:
    """Membership rows of the keyword called ``name`` and the newest xmin among them."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            'SELECT count(*), max(ms.xmin::text::bigint) FROM membership_state ms '
            'JOIN entity_state es ON es.entity_key = ms.entity_key '
            "WHERE es.kind = 'keyword' AND es.name = %s",
            (name,),
        ).fetchone()
    assert row is not None
    return row[0], row[1]


def _claims_of_the_rename(pg: Any, name: str) -> tuple[str, int, int]:
    """The rename's operation, its entity_named claims and all its claims."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        op = conn.execute(
            "SELECT op_id FROM label_operations WHERE kind = 'keyword_edit' "
            "AND params->>'name' = %s",
            (name,),
        ).fetchone()
        assert op is not None
        named = conn.execute(
            "SELECT count(*) FROM claims WHERE op_id = %s AND kind = 'entity_named'", (op[0],)
        ).fetchone()
        every = conn.execute('SELECT count(*) FROM claims WHERE op_id = %s', (op[0],)).fetchone()
    assert named is not None
    assert every is not None
    return str(op[0]), named[0], every[0]


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_a_keyword_on_ten_thousand_photos_is_renamed_by_one_claim_and_one_undo_puts_it_back(
    pg,
) -> None:
    async def scenario() -> Any:
        w = await world(pg, 'bigrename', [Shot()] * PHOTOS)
        await keywords.tag_photos(w.project, w.keys, add=['Trips/Holidy'], remove=[])
        async with keywords.async_session_factory()() as session:
            page = (await keywords.keyword_page(session, w.project, None, 10))[0]
        holidy = next(k for k in page if k.path == 'Trips/Holidy')
        before = _membership(pg, 'Holidy')
        renamed = await keywords.patch_keyword(
            w.project, holidy.keyword_id, name='Holiday', parent_id=None, move=False
        )
        op_id, named, every = _claims_of_the_rename(pg, 'Holiday')
        after = _membership(pg, 'Holiday')
        await human.undo_gallery_operation(w.project, uuid.UUID(op_id))
        async with keywords.async_session_factory()() as session:
            undone = (await keywords.keyword_page(session, w.project, None, 10))[0]
        return renamed, before, after, named, every, [k.path for k in undone]

    renamed, before, after, named, every, undone = asyncio.run(scenario())
    assert renamed.path == 'Trips/Holiday'
    assert (named, every) == (1, 1), 'a rename writes one claim, not one per photo'
    assert after == (PHOTOS, before[1]), 'no membership row was rewritten by the rename'
    assert 'Trips/Holidy' in undone


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_two_concurrent_renames_to_one_name_give_one_success_and_one_keyword_exists(pg) -> None:
    async def scenario() -> Any:
        w = await world(pg, 'racerename', [Shot()])
        await keywords.create_keyword(w.project, 'Alpha', None)
        await keywords.create_keyword(w.project, 'Beta', None)
        async with keywords.async_session_factory()() as session:
            page = (await keywords.keyword_page(session, w.project, None, 10))[0]
        ids = {k.name: k.keyword_id for k in page}

        async def rename(name: str) -> Any:
            try:
                return await keywords.patch_keyword(
                    w.project, ids[name], name='Gamma', parent_id=None, move=False
                )
            except human.KeywordExistsError as exc:
                return exc

        return await asyncio.gather(rename('Alpha'), rename('Beta'))

    results = asyncio.run(scenario())
    refused = [r for r in results if isinstance(r, human.KeywordExistsError)]
    assert len(refused) == 1
    assert refused[0].entity_id is not None, 'the loser is told which keyword holds the name'
    assert sum(not isinstance(r, human.KeywordExistsError) for r in results) == 1


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_the_export_choice_adds_the_photos_of_a_renamed_keyword_whatever_the_edge(pg) -> None:
    async def chosen(project: uuid.UUID) -> list[int]:
        async with async_session_factory()() as session, project_tx(session, project):
            return await library_sidecars.edited_photo_keys(session, project, 0, 100)

    async def scenario() -> Any:
        w = await world(
            pg,
            'renameexport',
            [Shot(keywords=('Trips/Holidy',)), Shot(keywords=('Lisbon',)), Shot()],
        )
        await keyword_import.import_read_keywords(w.project)
        before = await chosen(w.project)
        async with async_session_factory()() as session:
            page = (await keywords.keyword_page(session, w.project, None, 10))[0]
        holidy = next(k for k in page if k.path == 'Trips/Holidy')
        await keywords.patch_keyword(
            w.project, holidy.keyword_id, name='Holiday', parent_id=None, move=False
        )
        by_name = await chosen(w.project)
        trips = next(k for k in page if k.path == 'Trips')
        await keywords.patch_keyword(
            w.project, trips.keyword_id, name='Journeys', parent_id=None, move=False
        )
        return w, before, by_name, await chosen(w.project)

    w, before, by_name, by_ancestor = asyncio.run(scenario())
    assert before == [], 'keywords the import made, and file edges, are not an edit'
    assert by_name == [w.keys[0]], (
        'the file edge of a renamed keyword is chosen; the others are not'
    )
    assert by_ancestor == [w.keys[0]], 'a keyword under a renamed one follows its ancestor'
