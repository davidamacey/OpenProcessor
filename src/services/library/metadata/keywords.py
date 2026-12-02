"""Keywords of a library: the tree a person edits and the tagging of photos.

A keyword is an entity (lane GF); tagging a photo is a ``member_added`` claim and un-tagging a
``member_removed``, so a person's removal beats the machine membership a file's keyword gave. Every
write is one operation of lane GF's act path and undone by withdrawing its claims. A keyword is
created, renamed or moved by one transaction (``run_gallery_one``: ``keyword_exists`` when the name is
taken under that parent); a delete and a tagging touch many photos and are written in chunks. The
word-search copy follows in the act's own transactions: the membership and entity writers of lane GF
refresh the photos whose keywords or keyword names changed.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.db.repos import library_keywords as repo
from src.db.repos.entities import (
    create_entity,
    entity_keys_by_id,
    keyword_key_by_name,
    keyword_subtree,
    lock_entities,
    lock_keyword_name,
)
from src.db.repos.photo_reads import pin_image_ids
from src.db.repos.search_copy import CHUNK
from src.db.session import async_session_factory, project_tx
from src.domain.claim_builders_entity import (
    entity_created,
    entity_hidden,
    entity_named,
    member_added,
    member_removed,
)
from src.domain.fold_entity import entity_name_key
from src.schemas.curation.library_metadata import Keyword
from src.services.library.exclusion_filters import view_filter
from src.services.library.metadata.edits import paged_builder_for
from src.services.record import human
from src.services.rejections import rejection


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.claims import ClaimDraft

SEPARATOR = '/'
TREE_CAP = 10_000
"""Keywords counted exactly in a page's total; above it the total says ``total_capped``."""
SOURCES = {True: 'file', False: 'user'}
"""A keyword a machine made came from a file; a person's came from them."""


def split_path(path: str) -> list[str]:
    """The names of a keyword path such as ``Travel/Portugal``, trimmed, empty parts dropped."""
    parts = [p.strip() for p in path.split(SEPARATOR)]
    names = [p for p in parts if p]
    if not names:
        raise rejection(422, 'validation_failed', f'{path!r} names no keyword')
    return names


def _name(name: str) -> str:
    cleaned = ' '.join(name.split())
    if not cleaned or SEPARATOR in cleaned:
        raise rejection(422, 'validation_failed', f'{name!r} is not a keyword name')
    return cleaned


async def _row(session: AsyncSession, project: uuid.UUID, keyword_id: str) -> repo.KeywordRow:
    try:
        keys = await entity_keys_by_id(session, project, [keyword_id])
    except ValueError:
        keys = {}
    rows = await repo.keyword_rows(session, list(keys.values()))
    found = rows.get(keys.get(keyword_id, -1))
    if found is None or found.state != 'active':
        raise rejection(404, 'not_found', f'no keyword {keyword_id}')
    return found


def _wire(row: repo.KeywordRow, counts: dict[int, int]) -> Keyword:
    return Keyword(
        keyword_id=row.entity_id,
        name=row.name or '',
        parent_id=row.parent_id,
        path=row.path or row.name or '',
        count=counts.get(row.entity_key, 0),
        source=SOURCES[row.machine],
    )


async def _counts(session: AsyncSession, project: uuid.UUID, keys: Sequence[int]) -> dict[int, int]:
    """Each keyword's photo count over the photos the exclusion rules keep in view."""
    view = await view_filter(session, project)
    return await repo.subtree_counts(session, keys, view.where, view.params)


async def read_keyword(project: uuid.UUID, key: int) -> Keyword:
    async with async_session_factory()() as session, project_tx(session, project):
        row = (await repo.keyword_rows(session, [key]))[key]
        return _wire(row, await _counts(session, project, [key]))


async def keyword_page(
    session: AsyncSession, project: uuid.UUID, cursor: str | None, limit: int
) -> tuple[list[Keyword], str | None, int, bool]:
    """One page of the tree in index order, its next cursor, the total and whether it is capped."""
    from src.services.curation.list_cursor import decode_cursor, encode_cursor

    after = None
    if cursor is not None:
        parent, name_key = decode_cursor(cursor, sort_id='keywords')
        after = (parent, name_key)
    async with project_tx(session, project):
        rows = await repo.keyword_page(session, project, after, limit + 1)
        page = rows[:limit]
        counts = await _counts(session, project, [r.entity_key for r in page])
        total = await repo.keyword_total(session, project, TREE_CAP)
    last = page[-1] if len(rows) > limit else None
    next_cursor = (
        None if last is None else encode_cursor('keywords', [last.parent_key, last.name_key])
    )
    return [_wire(r, counts) for r in page], next_cursor, min(total, TREE_CAP), total > TREE_CAP


# --- create, rename, move ---------------------------------------------------------------------


def _create_builder_for(
    project: uuid.UUID, name: str, parent: repo.KeywordRow | None
) -> human.GalleryBuilderFor:
    async def make(session: AsyncSession, op_id: str) -> human.GalleryBuilder:
        ref = await create_entity(session, project, 'keyword', op_id=op_id)
        parent_id = None if parent is None else uuid.UUID(parent.entity_id)
        return lambda _seen: [
            entity_created(ref.entity_key, kind='keyword', name=name, op_id=op_id),
            entity_named(ref.entity_key, name=name, parent_entity_id=parent_id, op_id=op_id),
        ]

    return make


async def _existing(
    project: uuid.UUID, name: str, parent_id: str | None
) -> tuple[repo.KeywordRow | None, repo.KeywordRow | None]:
    """The parent row and the keyword already named ``name`` under it, if any."""
    async with async_session_factory()() as session, project_tx(session, project):
        parent = None if parent_id is None else await _row(session, project, parent_id)
        parent_key = None if parent is None else parent.entity_key
        key = await keyword_key_by_name(session, project, entity_name_key(name), parent_key)
        found = None if key is None else (await repo.keyword_rows(session, [key])).get(key)
    return parent, found


async def _unhide(project: uuid.UUID, row: repo.KeywordRow) -> None:
    async def make(_session: AsyncSession, op_id: str) -> human.GalleryBuilder:
        return lambda _seen: [entity_hidden(row.entity_key, hidden=False, op_id=op_id)]

    await human.run_gallery_one(
        project,
        kind='keyword_edit',
        params={'keyword': row.entity_id, 'restore': True},
        subjects=human.GallerySubjects(entity_keys=(row.entity_key,)),
        build_for=make,
    )


async def create_keyword(project: uuid.UUID, name: str, parent_id: str | None) -> Keyword:
    """A new keyword under ``parent_id`` (``None``: the top level). A name already used under that
    parent is ``KeywordExistsError``, except a deleted keyword of that name, which comes back."""
    name = _name(name)
    parent, found = await _existing(project, name, parent_id)
    if found is not None and found.visible:
        raise human.KeywordExistsError(found.entity_id)
    if found is not None:
        await _unhide(project, found)
        return await read_keyword(project, found.entity_key)
    await human.run_gallery_one(
        project,
        kind='keyword_edit',
        params={'name': name, 'parent_id': parent_id},
        subjects=human.GallerySubjects(entity_keys=() if parent is None else (parent.entity_key,)),
        build_for=_create_builder_for(project, name, parent),
    )
    _, made = await _existing(project, name, parent_id)
    if made is None:
        msg = 'the keyword created by the operation is not there'
        raise RuntimeError(msg)
    return await read_keyword(project, made.entity_key)


async def ensure_path(project: uuid.UUID, path: str) -> repo.KeywordRow:
    """The keyword at ``path`` (``Travel/Portugal``), each missing level created and a deleted one
    restored. Two writers racing on a level both end with the one keyword."""
    parent_id: str | None = None
    row: repo.KeywordRow | None = None
    for raw in split_path(path):
        name = _name(raw)
        _, row = await _existing(project, name, parent_id)
        if row is None:
            try:
                made = await create_keyword(project, name, parent_id)
            except human.KeywordExistsError:
                _, row = await _existing(project, name, parent_id)
            else:
                _, row = await _existing(project, made.name, parent_id)
        elif not row.visible:
            await _unhide(project, row)
        if row is None:
            msg = f'keyword {name!r} is not there after it was created'
            raise RuntimeError(msg)
        parent_id = row.entity_id
    if row is None:
        raise rejection(422, 'validation_failed', f'{path!r} names no keyword')
    return row


LOCK_ROUNDS = 3
"""Times a rename takes its lock set again when the subtree grew while it waited for the locks."""


async def _locked_subtree(
    session: AsyncSession, row: repo.KeywordRow, new_parent: repo.KeywordRow | None
) -> list[int]:
    """The keyword and everything below it, locked with the new parent in one ascending call
    (rank 4, the order every writer takes), then read again under the locks: a child a concurrent
    writer added or moved in while this one waited is locked in the next round, so the subtree this
    returns is the one the claim will refold."""
    for _ in range(LOCK_ROUNDS):
        subtree = await keyword_subtree(session, [row.entity_key])
        wanted = set(subtree) | ({new_parent.entity_key} if new_parent is not None else set())
        held = set(await lock_entities(session, wanted))
        again = await keyword_subtree(session, [row.entity_key])
        if set(again) <= held:
            return again
    raise rejection(
        409, 'revision_conflict', f'keyword {row.path} is being changed, repeat the call'
    )


def _patch_builder_for(
    project: uuid.UUID, keyword_id: str, name: str | None, parent_id: str | None, *, move: bool
) -> human.GalleryBuilderFor:
    """The rename or move, decided inside the writing transaction: the keyword is read, its subtree
    locked, and the cycle and the name checked under those locks, so two renames to one name cannot
    both pass (the loser is ``KeywordExistsError``, naming the keyword that holds the name)."""

    async def make(session: AsyncSession, op_id: str) -> human.GalleryBuilder:
        row = await _row(session, project, keyword_id)
        new_parent = None
        if move and parent_id is not None:
            new_parent = await _row(session, project, parent_id)
        subtree = await _locked_subtree(session, row, new_parent)
        if new_parent is not None and new_parent.entity_key in subtree:
            raise rejection(422, 'validation_failed', 'a keyword cannot move under itself')
        new_name = (row.name or '') if name is None else _name(name)
        if move:
            target_key = None if new_parent is None else new_parent.entity_key
            target_id = None if new_parent is None else new_parent.entity_id
        else:
            target_key, target_id = row.parent_key, row.parent_id
        name_key = entity_name_key(new_name)
        await lock_keyword_name(session, project, name_key, target_key)
        holder = await keyword_key_by_name(session, project, name_key, target_key)
        if holder is not None and holder != row.entity_key:
            found = (await repo.keyword_rows(session, [holder])).get(holder)
            raise human.KeywordExistsError(None if found is None else found.entity_id)
        parent_uuid = None if target_id is None else uuid.UUID(target_id)
        return lambda _seen: [
            entity_named(row.entity_key, name=new_name, parent_entity_id=parent_uuid, op_id=op_id)
        ]

    return make


async def patch_keyword(
    project: uuid.UUID, keyword_id: str, *, name: str | None, parent_id: str | None, move: bool
) -> Keyword:
    """Rename and/or move (``move``: ``parent_id`` is given, ``None`` meaning the top level), in one
    transaction: the keyword and its subtree are locked together (their paths follow), a move under
    itself or a descendant is refused (422), and a name taken under the target parent is
    ``KeywordExistsError``. One claim and the refold of the subtree's rows are written; no photo's
    membership is touched (the search copy of the tagged photos follows, in the same transaction)."""
    try:
        async with async_session_factory()() as session, project_tx(session, project):
            key = (await entity_keys_by_id(session, project, [keyword_id])).get(keyword_id)
    except ValueError:
        key = None
    if key is None:
        raise rejection(404, 'not_found', f'no keyword {keyword_id}')
    done = await human.run_gallery_one(
        project,
        kind='keyword_edit',
        params={'keyword': keyword_id, 'name': name, 'parent_id': parent_id, 'move': move},
        subjects=human.GallerySubjects(entity_keys=(key,)),
        build_for=_patch_builder_for(project, keyword_id, name, parent_id, move=move),
    )
    if done.status == 'missing':
        raise rejection(404, 'not_found', f'no keyword {keyword_id}')
    return await read_keyword(project, key)


async def _all_photos(session: AsyncSession, keys: Sequence[int]) -> list[int]:
    found: list[int] = []
    while page := await repo.photos_of_keywords(session, keys, found[-1] if found else 0, CHUNK):
        found.extend(page)
    return found


# --- delete -------------------------------------------------------------------------


async def _image_ids(session: AsyncSession, page: list[int]) -> dict[int, str]:
    return await pin_image_ids(session, page)


async def delete_keyword(project: uuid.UUID, keyword_id: str) -> Keyword:
    """Remove a keyword from every photo and hide it (undo brings both back); a keyword with
    children is refused (``keyword_has_children``). Answers the keyword as it was."""
    async with async_session_factory()() as session, project_tx(session, project):
        source = await _row(session, project, keyword_id)
        children = await repo.has_active_children(session, project, source.entity_key)
        was = _wire(source, await _counts(session, project, [source.entity_key]))
    if children:
        raise rejection(409, 'keyword_has_children', f'keyword {source.path} has children')
    async with async_session_factory()() as session, project_tx(session, project):
        photos = await _all_photos(session, [source.entity_key])

    def claims(ids: dict[int, str], page: Sequence[int], op_id: str) -> list[ClaimDraft]:
        return [
            entity_hidden(source.entity_key, hidden=True, op_id=op_id),
            *(
                member_removed(source.entity_key, photo_key=key, photo_id=ids[key], op_id=op_id)
                for key in page
                if key in ids
            ),
        ]

    await human.run_gallery_act(
        project,
        kind='keyword_edit',
        params={'keyword': keyword_id, 'delete': True},
        photo_keys=photos,
        entity_keys=[source.entity_key],
        build_for=paged_builder_for(photos, _image_ids, claims),
    )
    return was


# --- tagging ----------------------------------------------------------------------------------


def tag_builder_for(
    keys: Sequence[int], added: Sequence[int], removed: Sequence[int]
) -> human.GalleryBuilderFor:
    """The builder of a tag act: each chunk of ``keys`` gets a ``member_added`` claim for every keyword (entity key) of
    ``added`` and a ``member_removed`` for every one of ``removed``. ``tag_photos`` writes it as its own operation; a
    caller that writes it inside an operation of its own (a rule's run) passes it to ``write_gallery_chunk``."""

    def claims(ids: dict[int, str], page: Sequence[int], op_id: str) -> list[ClaimDraft]:
        drafts: list[ClaimDraft] = []
        for key in page:
            drafts += [
                member_added(entity, photo_key=key, photo_id=ids[key], op_id=op_id)
                for entity in added
            ]
            drafts += [
                member_removed(entity, photo_key=key, photo_id=ids[key], op_id=op_id)
                for entity in removed
            ]
        return drafts

    return paged_builder_for(sorted(set(keys)), _image_ids, claims)


@dataclass(frozen=True)
class TagOutcome:
    op_id: str
    written: int
    missing: int


async def tag_photos(
    project: uuid.UUID,
    photo_keys: Sequence[int],
    *,
    add: Sequence[str],
    remove: Sequence[str],
    op_id: uuid.UUID | None = None,
) -> TagOutcome:
    """Tag the photos with the ``add`` keyword paths (created when missing) and take the ``remove``
    paths off them (a path nobody has is skipped). One operation ``keyword_tag``."""
    added = [await ensure_path(project, path) for path in add]
    removed = []
    for path in remove:
        found = await find_path(project, path)
        if found is not None:
            removed.append(found)
    entity_keys = sorted({r.entity_key for r in (*added, *removed)})

    keys = sorted(set(photo_keys))
    params = {'add': list(add), 'remove': list(remove)}
    build_for = tag_builder_for(
        keys, [r.entity_key for r in added], [r.entity_key for r in removed]
    )
    if op_id is None:
        act = await human.run_gallery_act(
            project,
            kind='keyword_tag',
            params=params,
            photo_keys=keys,
            entity_keys=entity_keys,
            build_for=build_for,
        )
    else:
        act = await human.write_gallery_act(
            project,
            op_id,
            params=params,
            photo_keys=keys,
            entity_keys=entity_keys,
            build_for=build_for,
        )
    return TagOutcome(str(act.op_id), act.written, len(act.missing.photo_keys))


async def find_path(project: uuid.UUID, path: str) -> repo.KeywordRow | None:
    """The visible keyword at ``path``, or ``None`` (nothing is created)."""
    parent_id: str | None = None
    row = None
    for raw in split_path(path):
        _, row = await _existing(project, _name(raw), parent_id)
        if row is None or not row.visible:
            return None
        parent_id = row.entity_id
    return row
