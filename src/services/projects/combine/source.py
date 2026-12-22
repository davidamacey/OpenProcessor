"""A combine's read of one source project, on the record (D2, D3).

:func:`read_page` reads one keyset page of a source in ONE read-only ``REPEATABLE READ``
transaction of the source's scope, so the photos, items, claims, results and vectors of a page come
from one snapshot, and closes it before any target write opens. The transaction opens through
``Session.connection(execution_options=...)`` before any statement, the only point at which
SQLAlchemy lets a transaction choose its isolation and access mode (SQLAlchemy 2.0 PostgreSQL
dialect, "Setting READ ONLY / DEFERRABLE" and "Setting Transaction Isolation Levels"); a write
inside it fails with SQLSTATE 25006 (PostgreSQL 18, SET TRANSACTION). :func:`included` is the pure
rule of which photos and items a source's include setting keeps.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Final

from src.db.repos import combine_reads
from src.db.repos.claims import load_photo_claims, load_subject_claims_of_photos
from src.db.repos.embedding_spaces import get_primary_space
from src.db.repos.fold_load import load_registry
from src.db.repos.photo_provenance import provenance_of_photos_statement
from src.db.repos.vector_stream import read_vector_rows_by_keys
from src.db.session import async_session_factory, project_tx
from src.domain.claim_layers import split_claims
from src.domain.embedding_spaces import Target
from src.domain.wire_ids import to_wire
from src.services.projects.combine.corrections import effective_capture, person_set


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    import numpy as np
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.config.projects import ProjectRecord
    from src.domain.claims import Claim
    from src.services.projects.combine.models import LabelStates
    from src.services.projects.combine.selection import SendSelection

READ_ONLY_SNAPSHOT: Mapping[str, Any] = {
    'isolation_level': 'REPEATABLE READ',
    'postgresql_readonly': True,
}
"""The page's transaction mode: one snapshot, no write."""


LEFT_OUT_BY_RULES: Final = 'images_left_out_by_rules'
"""The report count of a send's photos left out when their page was copied: by the library's rules, or
erased meanwhile."""


class CombineSourceError(ValueError):
    """A source the combine cannot read as it is; ``code`` is the issue code the preview or the
    run reports."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class SourceItem:
    """One source item: its counters, folded state row, class name, live claims and result rows."""

    keys: combine_reads.SourceItemKeys
    state: Any
    class_name: str | None
    claims: tuple[Claim, ...]
    """The live item and box claims of this item in source claim order (withdrawn ones are gone)."""
    results: Mapping[str, Sequence[Mapping[str, Any]]]
    """The raw result rows of the item, by table (``combine_reads.RESULT_TABLES``)."""

    @property
    def validated(self) -> bool:
        return bool(self.state.class_validated)


@dataclass(frozen=True)
class SourcePhoto:
    """One source photo with what it carries into the target."""

    photo_key: int
    image_id: str
    imohash: bytes
    content_sha256: bytes
    storage_key: str
    size_bytes: int
    width: int
    height: int
    frame: int
    decode_route: str
    source: str
    source_identifier: str | None
    source_state: str
    client_metadata: Any
    split: str | None
    negative: bool
    negative_for: tuple[str, ...]
    items: tuple[SourceItem, ...]
    rows: Mapping[str, Sequence[Mapping[str, Any]]] = field(default_factory=dict)
    """Capture, derivative and ledger rows of the photo, by table name."""
    person_set: frozenset[str] = frozenset()
    """The fields of its capture row a person set (:mod:`src.domain.person_capture`)."""


@dataclass(frozen=True)
class SourceVectors:
    """The source's vectors of one kind: its space and the current-revision-tagged rows by key
    (item key, photo key for a frame, box key)."""

    space_key: str
    rows: Mapping[int, tuple[np.ndarray, int]]


@dataclass(frozen=True)
class SourcePage:
    photos: tuple[SourcePhoto, ...]
    last_key: int
    """The last photo key READ (kept or not): the next page's ``after``."""
    exhausted: bool
    vectors: Mapping[Target, SourceVectors] = field(default_factory=dict)
    n_left_out_by_rules: int = 0
    """The keys of a send's page its selection no longer keeps (``SendSelection.keep``)."""


def included(photo: SourcePhoto, include: LabelStates) -> bool:
    """Whether the source photo is copied. Under ``validated_only`` it is kept when it has a
    validated item or a reviewed negative row (today's ``iter_source_pages`` rule)."""
    if include != 'validated_only':
        return True
    return photo.negative or any(item.validated for item in photo.items)


def kept_items(items: Sequence[SourceItem], include: LabelStates) -> tuple[SourceItem, ...]:
    """The items an include setting keeps: every item, or only the validated ones."""
    if include == 'validated_only':
        return tuple(i for i in items if i.validated)
    return tuple(items)


def split_and_negatives(rows: Sequence[Any]) -> tuple[str | None, bool, tuple[str, ...]]:
    """A photo's split, negative flag and negative-for class names from its provenance rows, by
    the item wire's rule: the first non-null split by ``provenance_key`` (the rows arrive in that
    order); negative is any ``label_state = 'negative'``; the class names are the union."""
    split = next((r.dataset_split for r in rows if r.dataset_split), None)
    negative = any(r.label_state == 'negative' for r in rows)
    names: dict[str, None] = {}
    for r in rows:
        for name in r.negative_for or ():
            names[name] = None
    return split, negative, tuple(names)


def _group(rows: Sequence[Any], key: str) -> dict[Any, list[Any]]:
    grouped: dict[Any, list[Any]] = {}
    for row in rows:
        grouped.setdefault(getattr(row, key), []).append(row)
    return grouped


def _by_crop(claims: Sequence[Claim]) -> dict[str, tuple[Claim, ...]]:
    grouped: dict[str, list[Claim]] = {}
    for claim in claims:
        if claim.subject.crop_id is not None:
            grouped.setdefault(claim.subject.crop_id, []).append(claim)
    return {crop: tuple(cs) for crop, cs in grouped.items()}


def _item_results(
    item_key: int, results: Mapping[str, Sequence[Mapping[str, Any]]]
) -> dict[str, list[Mapping[str, Any]]]:
    mine = {t: [r for r in rows if r.get('item_key') == item_key] for t, rows in results.items()}
    boxes = {r['box_key'] for r in mine['region_boxes']}
    mine['box_texts'] = [r for r in results['box_texts'] if r['box_key'] in boxes]
    return mine


def _photo(row: Any, items: tuple[SourceItem, ...], provenance: Sequence[Any]) -> SourcePhoto:
    split, negative, negative_for = split_and_negatives(provenance)
    return SourcePhoto(
        photo_key=row.photo_key,
        image_id=to_wire(row.image_id),
        imohash=bytes(row.imohash),
        content_sha256=bytes(row.content_sha256),
        storage_key=row.storage_key,
        size_bytes=row.size_bytes,
        width=row.width,
        height=row.height,
        frame=row.frame,
        decode_route=row.decode_route,
        source=row.source,
        source_identifier=row.source_identifier,
        source_state=row.source_state,
        client_metadata=row.client_metadata,
        split=split,
        negative=negative,
        negative_for=negative_for,
        items=items,
    )


def _with_side_rows(
    photo: SourcePhoto,
    extra: Mapping[str, Sequence[Mapping[str, Any]]],
    claims: Sequence[Claim],
) -> SourcePhoto:
    """The photo with its side rows by table, its capture row holding what a person set on it."""
    rows = {t: [r for r in rs if r['photo_key'] == photo.photo_key] for t, rs in extra.items()}
    states = rows.pop('photo_state')
    said = person_set(rows['photo_capture'], states, claims)
    rows['photo_capture'] = effective_capture(rows['photo_capture'], states)
    return replace(photo, rows=rows, person_set=said)


async def _vectors(
    session: AsyncSession,
    project_id: uuid.UUID,
    items: Sequence[SourceItem],
    photo_keys: Sequence[int],
) -> dict[Target, SourceVectors]:
    """The page's vectors of each kind the source has a primary space for."""
    box_keys = [r['box_key'] for i in items for r in i.results['region_boxes']]
    wanted = {
        Target.ITEM: [i.keys.item_key for i in items],
        Target.FRAME: list(photo_keys),
        Target.BOX: box_keys,
    }
    found: dict[Target, SourceVectors] = {}
    for target, keys in wanted.items():
        space = await get_primary_space(session, project_id, target)
        if space is None:
            continue
        rows = await read_vector_rows_by_keys(
            session, project_id, table=space.vector_table, dim=space.dim, keys=keys
        )
        found[target] = SourceVectors(space.space_key, rows)
    return found


async def read_page(
    record: ProjectRecord,
    *,
    after: int,
    limit: int,
    include: LabelStates,
    with_vectors: bool,
    selection: SendSelection | None = None,
) -> SourcePage:
    """The next page of the source after photo key ``after``: up to ``limit`` photos in key order,
    with the items, claims, results and (when asked) vectors of the photos the include setting
    keeps. A photo without a content hash refuses the page (the record holds one photo per
    content). Fails closed on a record without a database identity.

    A send passes its ``selection``: only those keys are read (the same ascending walk), and the
    items stay behind when the send does not copy them."""
    if record.id is None:
        raise CombineSourceError(
            'combine_source_unbound', f"project '{record.slug}' has no database identity"
        )
    async with async_session_factory()() as session, project_tx(session, record.id):
        await session.connection(execution_options=dict(READ_ONLY_SNAPSHOT))
        return await _read(
            session, record.id, record.slug, (after, limit), include, with_vectors, selection
        )


async def _read(
    session: AsyncSession,
    project_id: uuid.UUID,
    slug: str,
    window: tuple[int, int],
    include: LabelStates,
    with_vectors: bool,
    selection: SendSelection | None,
) -> SourcePage:
    rows, last, exhausted, left_out = await _photo_rows(session, project_id, window, selection)
    if not rows:
        return SourcePage((), last, exhausted, n_left_out_by_rules=left_out)
    unhashed = next((r for r in rows if r.content_sha256 is None), None)
    if unhashed is not None:
        raise CombineSourceError(
            'combine_source_photo_unhashed',
            f"project '{slug}' photo {to_wire(unhashed.image_id)} has no content hash",
        )
    keys = [r.photo_key for r in rows]
    items_wanted = selection is None or selection.include_items
    item_rows, states = (
        await combine_reads.source_items(session, project_id, keys) if items_wanted else ({}, [])
    )
    claims = await load_subject_claims_of_photos(session, keys) if states else {}
    live = {k: _by_crop(split_claims(cs).live) for k, cs in claims.items()}
    provenance = _group(
        list(
            await session.execute(
                provenance_of_photos_statement(project_id, keys, kinds=('import', 'combine'))
            )
        ),
        'photo_key',
    )
    names = {c.class_id: c.name for c in (await load_registry(session, project_id)).classes}
    bare = [
        SourceItem(
            item_rows[s.item_key],
            s,
            None if s.class_id is None else names.get(s.class_id),
            live.get(s.photo_key, {}).get(to_wire(s.crop_id), ()),
            {},
        )
        for s in states
        if s.item_key in item_rows
    ]
    by_photo = _group_items(bare)
    candidates = [
        _photo(
            r, kept_items(by_photo.get(r.photo_key, ()), include), provenance.get(r.photo_key, ())
        )
        for r in rows
    ]
    photos = [p for p in candidates if included(p, include)]
    if not photos:
        return SourcePage((), last, exhausted, n_left_out_by_rules=left_out)
    photo_keys = [p.photo_key for p in photos]
    kept = [i for p in photos for i in p.items]
    results = await combine_reads.result_rows(session, project_id, [i.keys.item_key for i in kept])
    extra = await combine_reads.photo_rows(session, project_id, photo_keys)
    full = {
        i.keys.item_key: replace(i, results=_item_results(i.keys.item_key, results)) for i in kept
    }
    said = await load_photo_claims(session, [p.photo_key for p in photos]) if photos else {}
    photos = [
        _with_side_rows(
            replace(p, items=tuple(full[i.keys.item_key] for i in p.items)),
            extra,
            said.get(p.photo_key, ()),
        )
        for p in photos
    ]
    vectors: dict[Target, SourceVectors] = {}
    if with_vectors:
        vectors = await _vectors(session, project_id, list(full.values()), photo_keys)
    return SourcePage(tuple(photos), last, exhausted, vectors, left_out)


async def _photo_rows(
    session: AsyncSession,
    project_id: uuid.UUID,
    window: tuple[int, int],
    selection: SendSelection | None,
) -> tuple[list[Any], int, bool, int]:
    """``(the photo rows of the page, the last key READ, no page is left, the keys of a send's
    page its selection no longer keeps)``."""
    after, limit = window
    if selection is None:
        rows = await combine_reads.source_photo_rows(session, project_id, after=after, limit=limit)
        return rows, rows[-1].photo_key if rows else after, len(rows) < limit, 0
    keys, exhausted = selection.page(after, limit)
    if not keys:
        return [], after, True, 0
    kept = list(keys) if selection.keep is None else await selection.keep(session, project_id, keys)
    rows = await combine_reads.source_photo_rows_of(session, project_id, kept) if kept else []
    return rows, keys[-1], exhausted, len(keys) - len(kept)


def _group_items(items: Sequence[SourceItem]) -> dict[int, tuple[SourceItem, ...]]:
    grouped: dict[int, list[SourceItem]] = {}
    for item in items:
        grouped.setdefault(item.keys.photo_key, []).append(item)
    return {k: tuple(v) for k, v in grouped.items()}
