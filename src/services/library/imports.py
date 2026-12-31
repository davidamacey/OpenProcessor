"""Bring in a library: apply one batch of what another service knows about photos and albums.

The import scripts (``scripts/library/import_takeout.py``, ``import_immich.py``) run outside the product,
because those formats change. They put each file in through the product's own ingest routes, then send what
the source knows about it, 500 items at a time, to ``POST {L}/imports/{kind}/batch``. The phone app is the
kind ``phone``: its ``source_ref`` is ``<device id>/<local ref>`` and it sends the capture time and place
PhotoKit has, the favourite flag, the album names and the caption, which fold as any source's do (the actor
is ``import:phone``, below a person's edit). :func:`apply_batch` is
that route's body.

**One transaction per batch, one operation.** The items' rows are inserted first (``INSERT ... ON CONFLICT DO
NOTHING``) and locked ``FOR UPDATE`` in key order, so a concurrent batch of the same item or album waits on the
unique key (no advisory lock, no in-process lock: many API workers run at once). Then the albums, the photos
and the claims. The claims are the import actor's (:mod:`src.domain.claim_builders_library_import`) under
one operation ``library_import`` that is opened only when there is something to write, so a second identical
batch writes nothing and leaves no operation behind.

A source id that names another photo than before is refused, except the phone's: an edited photo is uploaded as a
second photo, so its item moves there and what the phone says is applied to it; the first version keeps what it has.

**A person's edit is never overwritten.** The rule lives in :mod:`src.domain.import_fields`: per field, the
stored hash of the last import's value tells a source change from a person's change. An album is found by
``(source kind, 'album', source_ref)``; its entity has an identity derived from that key, so two batches
that both meet a new album make one.

**What a person asked for stays out.** A position is stored under the project's location policy (dropped,
or rounded to the coarse grid), as every other writer does. A named person is never imported here: only face
regions name a person. An empty description never clears a caption.

Docs: PostgreSQL 18 INSERT ... ON CONFLICT (https://www.postgresql.org/docs/18/sql-insert.html) and explicit
row locking (https://www.postgresql.org/docs/18/explicit-locking.html#LOCKING-ROWS).
"""

from __future__ import annotations

import datetime as dt
import uuid
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from src.db.repos import library_imports as repo
from src.db.repos.claims import load_entity_claims, load_photo_claims
from src.db.repos.entities import create_entity
from src.db.repos.photo_reads import pin_image_ids
from src.db.repos.photos import photo_keys_by_image_id
from src.db.repos.records import new_label_operation_id, save_label_operation
from src.db.session import async_session_factory, project_tx
from src.domain import (
    claim_builders_library_import as build,
    import_fields as fields,
    import_words as words,
)
from src.domain.claim_kinds import ClaimKind
from src.domain.claim_payloads import EntityDescribed, EntityNamed
from src.domain.library_operations import LIBRARY_IMPORT
from src.domain.list_totals import TOTAL_CAP
from src.domain.location_policy import LOCATION_POLICIES
from src.domain.wire_ids import WireIdError, to_uuid, to_wire
from src.schemas.curation.library_tidy import (
    ImportBatchResult,
    ImportedItem,
    ImportItem,
    Imports,
    ImportSource,
)
from src.services.curation.list_cursor import CursorError, decode_cursor, encode_cursor
from src.services.curation.location_policy_store import read_location_policy
from src.services.library.metadata.edits import apply_policy
from src.services.record import human
from src.services.record.apply import apply_gallery, gallery_scope
from src.utils.timeutil import now_iso


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.claims import ClaimDraft

REFUSALS_SHOWN = 50
"""Refused items named in one answer (the count says how many there were)."""
_SORT_ID = 'library_imports'
_PHOTO = 'photo'
_ALBUM = 'album'
PHONE: ImportSource = 'phone'
"""The one source whose id may name another photo later: an edit on the phone keeps the phone's id, and its upload
is a photo of its own."""


@dataclass
class _Tally:
    written: set[repo.Key] = field(default_factory=set)
    kept: set[repo.Key] = field(default_factory=set)
    refusals: dict[repo.Key, str] = field(default_factory=dict)
    no_zone: int = 0


@dataclass
class _Plans:
    """What a batch decided, before any claim is written."""

    drafts: list[ClaimDraft] = field(default_factory=list)
    hashes: dict[repo.Key, dict[str, str]] = field(default_factory=dict)
    """Each item's hashes to store (the stored ones with this run's)."""
    wrote: set[repo.Key] = field(default_factory=set)
    """The items that take the new operation's id."""


def _source_time(value: str | None) -> dt.datetime | None:
    """A source's time, or none for the first and last year a ``datetime`` holds: a source writes those for a photo
    without a date, and no UTC offset can be applied to them. The item's other values are still imported."""
    if value is None:
        return None
    parsed = dt.datetime.fromisoformat(value)
    return parsed if dt.MINYEAR < parsed.year < dt.MAXYEAR else None


def _source_values(item: ImportItem) -> fields.SourceValues:
    taken_local = _source_time(item.taken_local)
    return fields.SourceValues(
        taken_local=taken_local,
        offset_minutes=None if taken_local is None else item.offset_minutes,
        taken_utc=_source_time(item.taken_utc),
        latitude=item.latitude,
        longitude=item.longitude,
        altitude_m=item.altitude_m,
        place_is_estimate=item.place_is_estimate,
        description=item.description,
        favourite=item.favourite,
        archived=item.archived,
    )


def _policy_applied(values: fields.SourceValues, policy: str) -> fields.SourceValues:
    """The position as the project's location policy lets it be stored: none under ``drop``, rounded to
    the coarse grid under ``store_coarse``."""
    if policy not in LOCATION_POLICIES:
        msg = f'location_policy must be one of {LOCATION_POLICIES}, not {policy!r}'
        raise ValueError(msg)
    if values.latitude is None or values.longitude is None:
        return values
    if policy == 'drop':
        return replace(values, latitude=None, longitude=None, altitude_m=None)
    lat, lon, altitude = apply_policy(policy, values.latitude, values.longitude, values.altitude_m)
    return replace(values, latitude=lat, longitude=lon, altitude_m=altitude)


def _entity_identity(source: str, ref: str) -> str:
    """The text an album's entity id derives from: the same for the same source album in every batch."""
    return f'{LIBRARY_IMPORT}:{source}:{ref}'


def _key(item: ImportItem) -> repo.Key:
    return (item.subject_kind, item.source_ref)


# --- the batch ------------------------------------------------------------------------------------


async def apply_batch(
    project: uuid.UUID, source: ImportSource, items: Sequence[ImportItem]
) -> ImportBatchResult:
    """Write what the batch's items change, once, in one transaction and one operation."""
    unique = {_key(i): i for i in items}
    policy, _revision = await read_location_policy(fresh=True)
    values = {
        k: _policy_applied(_source_values(i), policy) for k, i in unique.items() if k[0] == _PHOTO
    }
    tally = _Tally()
    async with async_session_factory()() as session, project_tx(session, project):
        op_id = await _apply(session, project, source, unique, values, tally)
    return _result(len(items), len(unique), tally, op_id)


@dataclass(frozen=True)
class _World:
    """The rows a batch works on, locked."""

    stored: dict[repo.Key, repo.StoredItem]
    new: set[repo.Key]
    photo_keys: dict[repo.Key, int]
    photo_ids: dict[int, str]
    served: dict[int, fields.Served]
    claims: dict[int, list]
    members: set[tuple[int, int]]
    entity_claims: dict[int, list]


async def _apply(
    session: AsyncSession,
    project: uuid.UUID,
    source: ImportSource,
    unique: dict[repo.Key, ImportItem],
    values: dict[repo.Key, fields.SourceValues],
    tally: _Tally,
) -> uuid.UUID | None:
    for key, item in unique.items():
        if item.subject_kind not in (_PHOTO, _ALBUM):
            tally.refusals[key] = words.PERSON_REFUSED
    album_items = {k: i for k, i in unique.items() if k[0] == _ALBUM}
    stored, new = await _lock_albums(session, project, source, unique, album_items)
    photo_keys = await _accept_photos(session, project, unique, stored, tally)
    new |= await repo.ensure_items(
        session,
        project,
        source,
        [repo.NewItem(_PHOTO, k[1], photo_key=v) for k, v in photo_keys.items()],
    )
    stored.update(await repo.lock_items(session, project, source, sorted(photo_keys)))
    moved = {k: p for k, p in photo_keys.items() if stored[k].photo_key != p}
    if source == PHONE:
        stored |= await repo.repoint_items(
            session, project, source, [(stored[k], p) for k, p in sorted(moved.items())]
        )
    else:
        for key in moved:  # fail closed: the source id now names another file
            del photo_keys[key]
            tally.refusals[key] = words.REF_REUSED
    album_entities = sorted({s.entity_key for s in stored.values() if s.entity_key is not None})
    seen = await human.lock_gallery(
        session,
        project,
        human.GallerySubjects(
            photo_keys=tuple(photo_keys.values()), entity_keys=tuple(album_entities)
        ),
    )
    for key, photo in list(photo_keys.items()):
        if photo in seen.missing.photo_keys:
            del photo_keys[key]
            tally.refusals[key] = words.NOT_IN_LIBRARY
    world = await _load(session, album_items, stored, new, photo_keys)
    op = await new_label_operation_id(session)
    plans = _plan(source, str(op), unique, values, world, tally)
    if plans.drafts:
        await _write(session, project, op, source, plans, photo_keys)
    changed = [
        (k, h, op if k in plans.wrote else world.stored[k].op_id)
        for k, h in plans.hashes.items()
        if h != dict(world.stored[k].fields)
    ]
    await repo.save_items(session, project, source, changed)
    return op if plans.drafts else None


async def _lock_albums(
    session: AsyncSession,
    project: uuid.UUID,
    source: ImportSource,
    unique: dict[repo.Key, ImportItem],
    album_items: dict[repo.Key, ImportItem],
) -> tuple[dict[repo.Key, repo.StoredItem], set[repo.Key]]:
    """Make and lock the albums of the batch and the albums its photos name. An album's entity has an
    identity derived from its source key, so two batches that meet a new album make one."""
    made = []
    for key in sorted(album_items):
        ref = await create_entity(session, project, 'album', op_id=_entity_identity(source, key[1]))
        made.append(repo.NewItem(_ALBUM, key[1], entity_key=ref.entity_key))
    new = await repo.ensure_items(session, project, source, made)
    named = {(_ALBUM, ref) for i in unique.values() for ref in (i.albums or ())}
    stored = await repo.lock_items(session, project, source, sorted(album_items.keys() | named))
    return stored, new


async def _accept_photos(
    session: AsyncSession,
    project: uuid.UUID,
    unique: dict[repo.Key, ImportItem],
    stored: dict[repo.Key, repo.StoredItem],
    tally: _Tally,
) -> dict[repo.Key, int]:
    """The photo items that can be applied, with their photo keys; the others are refused with a reason."""
    wanted: dict[repo.Key, str] = {}
    for key, item in unique.items():
        if key[0] != _PHOTO or key in tally.refusals:
            continue
        try:
            wanted[key] = to_wire(to_uuid(item.image_id or ''))
        except WireIdError:
            tally.refusals[key] = words.NOT_IN_LIBRARY
            continue
        unknown = next((ref for ref in item.albums or () if (_ALBUM, ref) not in stored), None)
        if unknown is not None:
            tally.refusals[key] = words.unknown_album(unknown)
            del wanted[key]
    found = await photo_keys_by_image_id(session, project, sorted(set(wanted.values())))
    accepted: dict[repo.Key, int] = {}
    for key, image_id in wanted.items():
        if image_id in found:
            accepted[key] = found[image_id]
        else:
            tally.refusals[key] = words.NOT_IN_LIBRARY
    return accepted


async def _load(
    session: AsyncSession,
    album_items: dict[repo.Key, ImportItem],
    stored: dict[repo.Key, repo.StoredItem],
    new: set[repo.Key],
    photo_keys: dict[repo.Key, int],
) -> _World:
    keys = sorted(photo_keys.values())
    albums = sorted({s.entity_key for k, s in stored.items() if k[0] == _ALBUM and s.entity_key})
    older = [
        s.entity_key
        for k, s in stored.items()
        if k in album_items and k not in new and s.entity_key
    ]
    return _World(
        stored=stored,
        new=new,
        photo_keys=photo_keys,
        photo_ids=await pin_image_ids(session, keys),
        served=await repo.served_of(session, keys),
        claims=await load_photo_claims(session, keys),
        members=await repo.members_of(session, albums, keys),
        entity_claims=await load_entity_claims(session, older),
    )


# --- what the batch decides ------------------------------------------------------------------------


def _plan(
    source: ImportSource,
    op: str,
    unique: dict[repo.Key, ImportItem],
    values: dict[repo.Key, fields.SourceValues],
    world: _World,
    tally: _Tally,
) -> _Plans:
    actor = build.import_actor(source)
    plans = _Plans()
    for key, item in sorted(unique.items()):
        if key in tally.refusals:
            continue
        before = len(plans.drafts)
        if key[0] == _ALBUM:
            plans.hashes[key] = _plan_album(key, item, op, actor, world, plans, tally)
        else:
            plans.hashes[key] = _plan_photo(key, item, values[key], op, actor, world, plans, tally)
        if len(plans.drafts) > before:
            plans.wrote.add(key)
            tally.written.add(key)
    return plans


def _album_field(
    name: str,
    value: str,
    owner: fields.Owner,
    hashes: dict[str, str],
    draft: ClaimDraft,
    plans: _Plans,
) -> bool:
    """One field of an album that exists: write it when the source changed it and the import still decides
    it. ``True`` when a person's claim kept it."""
    source_hash = fields.value_hash(value)
    found = fields.verdict(hashes.get(name), source_hash, served=False, owner=owner)
    if found is fields.Verdict.WRITE:
        plans.drafts.append(draft)
        hashes[name] = source_hash
    return found is fields.Verdict.KEPT


def _plan_album(
    key: repo.Key,
    item: ImportItem,
    op: str,
    actor: str,
    world: _World,
    plans: _Plans,
    tally: _Tally,
) -> dict[str, str]:
    """An album is made when it is new. A title or description the source changed since is written only
    while the import's own claim still decides it."""
    stored = world.stored[key]
    entity = stored.entity_key
    if entity is None:
        msg = f'album item {key} holds no entity'
        raise ValueError(msg)
    title = item.title or ''
    description = item.description or None
    hashes = dict(stored.fields)
    if key in world.new:
        plans.drafts += build.album_created(
            entity, title=title, description=description, actor=actor, op_id=op
        )
        hashes[fields.TITLE] = fields.value_hash(title)
        if description:
            hashes[fields.DESCRIPTION] = fields.value_hash(description)
        return hashes
    claims = world.entity_claims.get(entity, [])
    named = fields.owner_of(
        claims, ClaimKind.ENTITY_NAMED, lambda p: isinstance(p, EntityNamed), actor
    )
    kept = _album_field(
        fields.TITLE,
        title,
        named,
        hashes,
        build.album_named(entity, title=title, actor=actor, op_id=op),
        plans,
    )
    if description:
        described = fields.owner_of(
            claims, ClaimKind.ENTITY_DESCRIBED, lambda p: isinstance(p, EntityDescribed), actor
        )
        kept |= _album_field(
            fields.DESCRIPTION,
            description,
            described,
            hashes,
            build.album_described(entity, description=description, actor=actor, op_id=op),
            plans,
        )
    if kept:
        tally.kept.add(key)
    return hashes


def _plan_photo(
    key: repo.Key,
    item: ImportItem,
    source_values: fields.SourceValues,
    op: str,
    actor: str,
    world: _World,
    plans: _Plans,
    tally: _Tally,
) -> dict[str, str]:
    photo = world.photo_keys[key]
    plan = fields.plan_photo(
        source_values,
        dict(world.stored[key].fields),
        world.served.get(photo, fields.Served()),
        fields.photo_owners(world.claims.get(photo, []), actor),
    )
    hashes = dict(plan.fields or {})
    if plan.time is not None or plan.place is not None:
        plans.drafts.append(
            build.capture(
                photo,
                taken_local=None if plan.time is None else plan.time.taken_local,
                offset_minutes=None if plan.time is None else plan.time.offset_minutes,
                position=plan.place,
                actor=actor,
                op_id=op,
            )
        )
    if plan.caption is not None:
        plans.drafts.append(build.caption(photo, text=plan.caption, actor=actor, op_id=op))
    if plan.favourite is not None:
        plans.drafts.append(build.favourite(photo, value=plan.favourite, actor=actor, op_id=op))
    if plan.archived is not None:
        plans.drafts.append(build.archived(photo, value=plan.archived, actor=actor, op_id=op))
    if item.albums is not None:
        _plan_albums(item.albums, photo, hashes, op, actor, world, plans)
    if plan.kept:
        tally.kept.add(key)
    if plan.floating:
        tally.no_zone += 1
    return hashes


def _plan_albums(
    refs: Sequence[str],
    photo: int,
    hashes: dict[str, str],
    op: str,
    actor: str,
    world: _World,
    plans: _Plans,
) -> None:
    """Put the photo in the albums the source names, unless it is in them already. The source taking it
    out of an album later changes nothing here: only a person takes a photo out. A person's removal beats
    the import's claim in the fold (rank), so it stands."""
    wanted = sorted(set(refs))
    source_hash = fields.value_hash(wanted)
    if hashes.get(fields.ALBUMS) == source_hash:
        return
    for ref in wanted:
        album = world.stored[(_ALBUM, ref)].entity_key
        if album is None or (album, photo) in world.members:
            continue
        plans.drafts.append(
            build.album_member(
                album, photo_key=photo, photo_id=world.photo_ids[photo], actor=actor, op_id=op
            )
        )
    hashes[fields.ALBUMS] = source_hash


async def _write(
    session: AsyncSession,
    project: uuid.UUID,
    op: uuid.UUID,
    source: ImportSource,
    plans: _Plans,
    photo_keys: dict[repo.Key, int],
) -> None:
    """The operation's row, its claims and their folds, in the batch's transaction."""
    n_photos = sum(1 for k in plans.wrote if k in photo_keys)
    params = {'source': source, 'n_photos': n_photos, 'n_albums': len(plans.wrote) - n_photos}
    await human.open_operation(
        session,
        project,
        kind=LIBRARY_IMPORT,
        created_by=build.import_actor(source),
        params=params,
        op_id=op,
    )
    await apply_gallery(session, project, claims=plans.drafts, scope=gallery_scope(plans.drafts))
    await save_label_operation(
        session,
        project,
        op,
        status='written',
        params={**params, 'count': len(plans.drafts), 'finished_at': now_iso()},
    )


def _result(
    n_items: int, n_unique: int, tally: _Tally, op_id: uuid.UUID | None
) -> ImportBatchResult:
    refused = len(tally.refusals)
    touched = len(tally.written | tally.kept)
    unchanged = max(0, n_unique - refused - touched)
    shown = sorted(tally.refusals.items())[:REFUSALS_SHOWN]
    return ImportBatchResult(
        n_items=n_items,
        written=len(tally.written),
        unchanged=unchanged,
        kept_person_change=len(tally.kept),
        refused=refused,
        no_zone=tally.no_zone,
        refusals=[f'{ref}: {sentence}' for (_kind, ref), sentence in shown],
        op_id=None if op_id is None else str(op_id),
        sentence=words.batch_sentence(
            written=len(tally.written),
            unchanged=unchanged,
            kept=len(tally.kept),
            refused=refused,
            no_zone=tally.no_zone,
        ),
    )


# --- the page and the undo -------------------------------------------------------------------------


def _after(cursor: str | None) -> tuple[dt.datetime, str, str, str] | None:
    if cursor is None:
        return None
    values = decode_cursor(cursor, sort_id=_SORT_ID)
    try:
        at, source, subject, ref = values
        return dt.datetime.fromisoformat(at), str(source), str(subject), str(ref)
    except (TypeError, ValueError) as exc:
        msg = 'cursor is not one the imports list served'
        raise CursorError(msg) from exc


async def list_imports(
    session: AsyncSession, project: uuid.UUID, *, cursor: str | None, limit: int
) -> Imports:
    """``GET {L}/imports``: the items earlier imports brought in, newest first.

    Raises:
        CursorError: the cursor is garbage or belongs to another list (400).
    """
    after = _after(cursor)
    async with project_tx(session, project):
        rows = await repo.import_page(session, project, after=after, limit=limit + 1)
        counted = await repo.import_count(session, project, TOTAL_CAP + 1)
    page = rows[:limit]
    return Imports(
        imports=[
            ImportedItem(
                source_kind=r.source_kind,
                source_label=words.SOURCE_LABELS[r.source_kind],
                subject_kind=r.subject_kind,
                subject_label=words.SUBJECT_LABELS[r.subject_kind],
                source_ref=r.source_ref,
                image_id=r.image_id,
                album_id=r.album_id,
                imported_at=r.imported_at.isoformat(),
                op_id=None if r.op_id is None else str(r.op_id),
            )
            for r in page
        ],
        sentence=words.LIST_SENTENCE if counted else words.EMPTY_SENTENCE,
        next_cursor=(
            encode_cursor(
                _SORT_ID,
                [
                    page[-1].imported_at.isoformat(),
                    page[-1].source_kind,
                    page[-1].subject_kind,
                    page[-1].source_ref,
                ],
            )
            if len(rows) > limit
            else None
        ),
        total=min(counted, TOTAL_CAP),
        total_capped=counted > TOTAL_CAP,
        total_unknown=False,
    )


async def forget_batch(project: uuid.UUID, op_id: uuid.UUID) -> int:
    """Forget the items whose last operation is ``op_id``, before its claims are withdrawn: a run of the
    source then brings them in again. Done first so a failure between the two steps leaves claims that
    a later run finds already served, never an item that remembers claims that are gone."""
    async with async_session_factory()() as session, project_tx(session, project):
        return len(await repo.forget_operation(session, project, op_id))
