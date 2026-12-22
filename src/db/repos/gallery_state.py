"""``entity_state``, ``membership_state`` and ``face_state``: their writers.

Every function takes a session inside ``project_tx`` and never commits; the caller holds the
locks in the plan's order (15a section 7): the entities (rank 4), then the photos (rank 5), then
the faces (rank 7). Each writer loads the live claims and machine edges of its subjects by set,
folds them (:mod:`src.domain.fold_entity`, :mod:`src.domain.fold_face`) and writes the rows that
differ (``IS DISTINCT FROM``). Every read is by set: one statement per table however many
subjects.

A keyword rename moves its descendants' paths: their rows are refolded after it. The act passes the
whole subtree (:func:`src.db.repos.entities.keyword_subtree`) as its entity keys, so the
descendants are locked in rank 4 with the keyword before anything is read; the refold locks the
children again before it reads their claims (free when held).

A person's ``member_count`` is the number of distinct photos holding a face ``face_state`` gives it
(``assigned`` or ``confirmed``) that a person sees in their library (not locked, hidden or trashed):
:func:`store_face_states` recounts the persons whose faces moved, an erasure of photos recounts the
persons it takes faces from, :func:`recount_persons_of_photos` those of a photo whose visibility moved,
and :func:`rebuild_person_counts` recounts the project. A person merged into another, or merged back out (a changed ``merged_into``), has its
faces, and those of the persons merged into it, refolded so each face names the end of its chain.
"""

from __future__ import annotations

import dataclasses
import uuid
from collections import Counter, defaultdict
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, get_args

from sqlalchemy import ARRAY, BigInteger, Text, bindparam, insert, select, text

from src.db.models.gallery import Entity, EntityState, FaceState, MembershipState
from src.db.repos.claims import load_entity_claims, load_face_claims, load_member_claims
from src.db.repos.entities import EntityRef, entity_keys_by_id, lock_entities
from src.db.repos.faces import face_refs, lock_faces
from src.db.repos.library_advanced_state import load_generator_covers, store_memory_timelines
from src.db.repos.person_details import store_person_details
from src.db.repos.search_copy import refresh as refresh_search_copy
from src.db.repos.upserts import any_of, upsert_returning
from src.db.rowcount import rows_affected
from src.domain.claim_kinds import ClaimKind
from src.domain.claim_layers import deciding, split_claims
from src.domain.claim_payloads import EntityMerged, EntityNamed, MemoryState
from src.domain.fold_entity import (
    ACTIVE,
    KEYWORD,
    MEMORY,
    SUGGESTED,
    entity_name_key,
    fold_entity,
    fold_membership,
)
from src.domain.fold_face import ASSIGNED, CONFIRMED, fold_face
from src.domain.fold_gallery_state import EdgeView, EntityStateRow, EntityView, MembershipRow


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession
    from sqlalchemy.orm import Session

    from src.domain.claims import Claim

PHOTO = 'photo'
OWNING = (ASSIGNED, CONFIRMED)
"""The ``face_state.person_state`` values that make a face its person's (a ``suggested`` one is a question)."""
REFOLD_CHUNK = 1_000
"""Faces refolded per statement group when a merge changes: each face's claims are loaded by set."""
MERGE_CHAIN_LIMIT = 64
"""Merges followed at most: a longer chain is a writer's bug, refused rather than looped over."""
MACHINE_BODY = frozenset(
    {'analyser_id', 'geonames_id', 'cluster_uid', 'parent_key', 'state', 'cover_photo_key'}
)
MEMORY_BODY = frozenset({'state', 'cover_photo_key'})
"""The body keys only a memory takes: its initial ``state`` and ``cover_photo_key``; not identity columns."""
MEMORY_STATES = frozenset(get_args(MemoryState))
_KEYS = ARRAY(BigInteger())
_STATE_FIELDS = tuple(f.name for f in dataclasses.fields(EntityStateRow))

# The photo edges of a set of entities on a set of photos (ix_entity_edges_subject), every analyser.
_PHOTO_EDGES = text(
    """SELECT entity_key, subject_key, max(weight) AS weight FROM entity_edges
WHERE project_id = :p AND subject_kind = 'photo' AND subject_key = ANY(:photos)
  AND entity_key = ANY(:entities)
GROUP BY entity_key, subject_key"""
).bindparams(bindparam('photos', type_=_KEYS), bindparam('entities', type_=_KEYS))
# The membership rows of the pairs' entities and photos (the primary key).
_MEMBERS = text(
    """SELECT entity_key, subject_key FROM membership_state
WHERE subject_kind = 'photo' AND entity_key = ANY(:entities) AND subject_key = ANY(:photos)"""
).bindparams(bindparam('photos', type_=_KEYS), bindparam('entities', type_=_KEYS))
_DELETE_MEMBERS = text(
    """DELETE FROM membership_state m USING unnest(:entities, :photos) AS u(e, s)
WHERE m.entity_key = u.e AND m.subject_kind = 'photo' AND m.subject_key = u.s
RETURNING m.entity_key, m.subject_key"""
).bindparams(bindparam('photos', type_=_KEYS), bindparam('entities', type_=_KEYS))
# Every membership of the erased photos (ix_membership_state_subject).
_DELETE_PHOTO_MEMBERS = text(
    """DELETE FROM membership_state
WHERE project_id = :p AND subject_kind = 'photo' AND subject_key = ANY(:photos)
RETURNING entity_key"""
).bindparams(bindparam('photos', type_=_KEYS))
_MOVE_COUNTS = text(
    """UPDATE entity_state s SET member_count = s.member_count + u.d
FROM unnest(:entities, :moves) AS u(e, d) WHERE s.entity_key = u.e"""
).bindparams(bindparam('entities', type_=_KEYS), bindparam('moves', type_=_KEYS))
# The keyword children of renamed keywords (the foreign-key index on parent_key).
_CHILDREN = text(
    "SELECT entity_key FROM entity_state WHERE parent_key = ANY(:keys) AND kind = 'keyword'"
).bindparams(bindparam('keys', type_=_KEYS))
# Which of the entities are keywords (the primary key), and the photos tagged with keywords
# (the membership primary key leads with the entity): the word-search copy shows keyword names.
_KEYWORD_KEYS = text(
    "SELECT entity_key FROM entity_state WHERE entity_key = ANY(:keys) AND kind = 'keyword'"
).bindparams(bindparam('keys', type_=_KEYS))
_KEYWORD_PHOTOS = text(
    """SELECT DISTINCT subject_key FROM membership_state
WHERE subject_kind = 'photo' AND entity_key = ANY(:keys)"""
).bindparams(bindparam('keys', type_=_KEYS))
_MERGED_INTO = text(
    'SELECT entity_key, merged_into FROM entity_state '
    'WHERE entity_key = ANY(:keys) AND merged_into IS NOT NULL'
).bindparams(bindparam('keys', type_=_KEYS))
# The face edges with their analyser's name (ix_entity_edges_subject).
_FACE_EDGES = text(
    """SELECT e.subject_key, e.entity_key, e.weight, a.name AS analyser_name
FROM entity_edges e JOIN analysers a ON a.analyser_id = e.analyser_id
WHERE e.project_id = :p AND e.subject_kind = 'face' AND e.subject_key = ANY(:face_keys)"""
).bindparams(bindparam('face_keys', type_=_KEYS))
# A person's photo count: the distinct photos of the faces it holds that a person sees in their library (not
# locked, not hidden, not in the trash; a locked photo is hidden too, the test is spelled out). Over the
# partial face_state index on person_entity_key, the faces by primary key, the photos' state by primary key;
# :excluded are photos an erasure is about to delete.
_SEEN_PHOTO = 'NOT ps.locked AND NOT ps.hidden AND ps.trashed_at IS NULL'
_RECOUNT = text(
    f"""UPDATE entity_state e SET member_count = c.n
FROM (
  SELECT u.k, count(DISTINCT f.photo_key) AS n
  FROM unnest(CAST(:persons AS bigint[])) AS u(k)
  LEFT JOIN face_state fs ON fs.person_entity_key = u.k AND fs.person_state = ANY(:states)
  LEFT JOIN (faces f JOIN photo_state ps ON ps.photo_key = f.photo_key AND {_SEEN_PHOTO})
    ON f.face_key = fs.face_key AND f.photo_key <> ALL(:excluded)
  GROUP BY u.k
) c
WHERE e.entity_key = c.k AND e.kind = 'person' AND e.member_count IS DISTINCT FROM c.n"""  # nosec B608  constant fragments; values are bound
).bindparams(
    bindparam('persons', type_=_KEYS),
    bindparam('states', type_=ARRAY(Text())),
    bindparam('excluded', type_=_KEYS),
)
# The same over every person of the project: the rebuild (face_state by its project foreign-key index).
_RECOUNT_ALL = text(
    f"""WITH c AS (
  SELECT fs.person_entity_key AS k, count(DISTINCT f.photo_key) AS n
  FROM face_state fs JOIN faces f ON f.face_key = fs.face_key
  JOIN photo_state ps ON ps.photo_key = f.photo_key AND {_SEEN_PHOTO}
  WHERE fs.project_id = :p AND fs.person_entity_key IS NOT NULL AND fs.person_state = ANY(:states)
  GROUP BY 1
)
UPDATE entity_state e SET member_count = COALESCE(c.n, 0)
FROM entity_state s LEFT JOIN c ON c.k = s.entity_key
WHERE s.entity_key = e.entity_key AND e.project_id = :p AND e.kind = 'person'
  AND e.member_count IS DISTINCT FROM COALESCE(c.n, 0)"""  # nosec B608  constant fragments; values are bound
).bindparams(bindparam('states', type_=ARRAY(Text())))
# The persons holding a face of some photos (ix_faces_photo_key, then the face_state primary key), recounted by
# the same rule in one statement: what a photo that was locked, hidden, trashed or brought back moves.
_RECOUNT_OF_PHOTOS = text(
    f"""WITH persons AS (
  SELECT DISTINCT fs.person_entity_key AS k FROM faces f
  JOIN face_state fs ON fs.face_key = f.face_key
  WHERE f.photo_key = ANY(:photos) AND fs.person_entity_key IS NOT NULL
)
UPDATE entity_state e SET member_count = c.n
FROM (
  SELECT p.k, count(DISTINCT f.photo_key) AS n
  FROM persons p
  LEFT JOIN face_state fs ON fs.person_entity_key = p.k AND fs.person_state = ANY(:states)
  LEFT JOIN (faces f JOIN photo_state ps ON ps.photo_key = f.photo_key AND {_SEEN_PHOTO})
    ON f.face_key = fs.face_key
  GROUP BY p.k
) c
WHERE e.entity_key = c.k AND e.kind = 'person' AND e.member_count IS DISTINCT FROM c.n"""  # nosec B608  constant fragments; values are bound
).bindparams(bindparam('photos', type_=_KEYS), bindparam('states', type_=ARRAY(Text())))
# The persons that were given to another person (ix_entity_state_list on project and kind).
_PERSON_MERGES = text(
    'SELECT entity_key, merged_into FROM entity_state '
    "WHERE project_id = :p AND kind = 'person' AND merged_into IS NOT NULL"
)
# The faces that name a person: its state (the partial face_state index), its machine edges (the
# primary key of entity_edges leads with the entity) and a person's decisions on it (ix_claims_entity,
# the face by uq_faces_face_id).
_FACES_OF_PERSONS = text(
    """SELECT face_key FROM face_state WHERE person_entity_key = ANY(:persons)
UNION
SELECT subject_key FROM entity_edges WHERE entity_key = ANY(:persons) AND subject_kind = 'face'
UNION
SELECT f.face_key FROM claims c
JOIN faces f ON f.project_id = c.project_id AND f.face_id = c.subject_face_id
WHERE c.subject_entity_key = ANY(:persons) AND c.subject_kind = 'face'
  AND c.kind IN ('face_confirmed', 'face_rejected')"""
).bindparams(bindparam('persons', type_=_KEYS))
# The persons holding a face of the erased photos (ix_faces_photo_key, then the face_state primary key).
_PERSONS_OF_PHOTOS = text(
    """SELECT DISTINCT fs.person_entity_key FROM faces f
JOIN face_state fs ON fs.face_key = f.face_key
WHERE f.photo_key = ANY(:photos) AND fs.person_entity_key IS NOT NULL"""
).bindparams(bindparam('photos', type_=_KEYS))


# --- entity_state ----------------------------------------------------------------------------------


async def _entity_views(session: AsyncSession, keys: Sequence[int]) -> dict[int, EntityView]:
    rows = await session.execute(
        select(
            Entity.entity_key,
            Entity.entity_id,
            Entity.kind,
            Entity.analyser_id,
            Entity.machine_name,
        ).where(any_of(Entity.entity_key, keys))
    )
    return {
        r.entity_key: EntityView(
            r.entity_key, str(r.entity_id), r.kind, r.analyser_id, r.machine_name
        )
        for r in rows
    }


async def _stored_states(session: AsyncSession, keys: Iterable[int]) -> dict[int, EntityStateRow]:
    wanted = sorted(set(keys))
    if not wanted:
        return {}
    columns = [getattr(EntityState, c) for c in _STATE_FIELDS]
    rows = await session.execute(select(*columns).where(any_of(EntityState.entity_key, wanted)))
    return {r.entity_key: EntityStateRow(*(getattr(r, c) for c in _STATE_FIELDS)) for r in rows}


def _newest_payload(claims: Sequence[Claim], kind: ClaimKind) -> Any:
    claim = deciding(c for c in split_claims(claims).live if c.kind is kind)
    return None if claim is None else claim.payload


def _named_ids(claims: Sequence[Claim]) -> set[uuid.UUID]:
    ids: set[uuid.UUID] = set()
    named = _newest_payload(claims, ClaimKind.ENTITY_NAMED)
    if isinstance(named, EntityNamed) and named.parent_entity_id is not None:
        ids.add(named.parent_entity_id)
    merged = _newest_payload(claims, ClaimKind.ENTITY_MERGED)
    if isinstance(merged, EntityMerged):
        ids.add(merged.into_entity_id)
    return ids


async def _keys_of(
    session: AsyncSession, project: uuid.UUID, ids: Iterable[uuid.UUID]
) -> dict[uuid.UUID, int]:
    found = await entity_keys_by_id(session, project, [str(i) for i in sorted(ids)])
    return {uuid.UUID(i): k for i, k in found.items()}


async def _chain_ends(session: AsyncSession, merged: Mapping[int, int]) -> dict[int, int]:
    """Each key of ``merged`` to the end of its merge chain, reading the stored ``merged_into`` of
    the targets one level at a time (one read per level, by set)."""
    known = dict(merged)
    frontier = set(known.values()) - set(known)
    for _ in range(MERGE_CHAIN_LIMIT):
        if not frontier:
            break
        rows = await session.execute(_MERGED_INTO, {'keys': sorted(frontier)})
        found = {r.entity_key: r.merged_into for r in rows}
        known.update(found)
        frontier = set(found.values()) - set(known)
    ends: dict[int, int] = {}
    for start in merged:
        end, steps = known[start], 0
        while end in known and steps < MERGE_CHAIN_LIMIT:
            end, steps = known[end], steps + 1
        if steps >= MERGE_CHAIN_LIMIT:
            msg = f'entity {start}: the merge chain does not end (a cycle)'
            raise ValueError(msg)
        ends[start] = end
    return ends


def _fold_in_order(
    views: Mapping[int, EntityView],
    claims: Mapping[int, Sequence[Claim]],
    parent_of: Mapping[int, int | None],
    stored: Mapping[int, EntityStateRow],
    id_keys: Mapping[uuid.UUID, int],
    covers: Mapping[int, int],
) -> dict[int, EntityStateRow]:
    """Fold parents before their children, so a child's path reads its parent's new one;
    ``covers`` are the generator covers of the machine memories."""
    folded: dict[int, EntityStateRow] = {}
    pending = sorted(views)
    while pending:
        ready = [k for k in pending if parent_of[k] not in views or parent_of[k] in folded]
        if not ready:  # a parent cycle: fold the rest against the stored parents
            ready = pending
        for key in ready:
            above = parent_of[key]
            parent = None if above is None else folded.get(above, stored.get(above))
            folded[key] = fold_entity(
                views[key],
                claims[key],
                parent,
                stored.get(key),
                entity_keys=id_keys,
                generator_cover=covers.get(key),
            )
        pending = [k for k in pending if k not in folded]
    return folded


def _parent_of(
    view: EntityView,
    claims: Sequence[Claim],
    stored: EntityStateRow | None,
    id_keys: Mapping[uuid.UUID, int],
) -> int | None:
    named = _newest_payload(claims, ClaimKind.ENTITY_NAMED)
    if isinstance(named, EntityNamed):
        return None if named.parent_entity_id is None else id_keys.get(named.parent_entity_id)
    if view.analyser_id is not None and stored is not None:
        return stored.parent_key
    return None


async def _refresh_keyword_photos(session: AsyncSession, keywords: Sequence[int]) -> None:
    """Rebuild the search copy of every photo tagged with the keywords (a rename changed the words
    those photos are found by), in the caller's transaction."""
    if keywords:
        rows = await session.execute(_KEYWORD_PHOTOS, {'keys': sorted(set(keywords))})
        await refresh_search_copy(session, [r.subject_key for r in rows])


async def _store_entities(
    session: AsyncSession, project: uuid.UUID, keys: Sequence[int], done: set[int]
) -> int:
    views = await _entity_views(session, keys)
    if not views:
        return 0
    claims = await load_entity_claims(session, list(views))
    id_keys = await _keys_of(session, project, {i for k in views for i in _named_ids(claims[k])})
    stored = await _stored_states(session, list(views))
    parent_of = {k: _parent_of(views[k], claims[k], stored.get(k), id_keys) for k in views}
    stored |= await _stored_states(
        session, {p for p in parent_of.values() if p is not None and p not in stored}
    )
    machine_memories = [
        k for k, v in views.items() if v.kind == MEMORY and v.analyser_id is not None
    ]
    covers = await load_generator_covers(session, machine_memories)
    folded = _fold_in_order(views, claims, parent_of, stored, id_keys, covers)
    ends = await _chain_ends(
        session, {k: r.merged_into for k, r in folded.items() if r.merged_into is not None}
    )
    now = datetime.now(UTC)
    rows = [
        {
            **dataclasses.asdict(row),
            'merged_into': ends.get(key, row.merged_into),
            'project_id': project,
            'updated_at': now,
        }
        for key, row in sorted(folded.items())
    ]
    written = await upsert_returning(
        session,
        EntityState,
        rows,
        key=('entity_key',),
        returning={
            'k': 'new.entity_key',
            'moved': "new.kind = 'keyword' AND old.path IS DISTINCT FROM new.path",
            'renamed': "new.kind = 'keyword' AND old.name IS DISTINCT FROM new.name",
            'merge_changed': "new.kind = 'person' AND old.merged_into IS DISTINCT FROM new.merged_into",
        },
        no_compare=('updated_at',),
    )
    await store_memory_timelines(
        session, project, {k: claims[k] for k, v in views.items() if v.kind == MEMORY}
    )
    merged_persons = {k for k, r in folded.items() if ends.get(k, r.merged_into) is not None}
    await store_person_details(session, project, views, claims, merged_persons)
    done |= set(folded)
    await _refresh_keyword_photos(session, [r.k for r in written if r.renamed])
    await _refold_merged_persons(session, project, [r.k for r in written if r.merge_changed])
    moved = sorted(r.k for r in written if r.moved)
    if not moved:
        return len(written)
    children = [r.entity_key for r in await session.execute(_CHILDREN, {'keys': moved})]
    fresh = await lock_entities(session, set(children) - done)
    return len(written) + (await _store_entities(session, project, fresh, done) if fresh else 0)


async def store_entity_states(
    session: AsyncSession, project: uuid.UUID, entity_keys: Sequence[int]
) -> int:
    """Refold the entities and, after a keyword rename, their descendants; the rows changed. The
    caller holds the entities (rank 4); for a keyword rename or move that is the whole subtree
    (:func:`src.db.repos.entities.keyword_subtree`). A second keyword of one name under one parent
    raises the ``IntegrityError`` of ``uq_entity_state_keyword``."""
    keys = sorted(set(entity_keys))
    return await _store_entities(session, project, keys, set()) if keys else 0


# --- membership_state ------------------------------------------------------------------------------


async def _refresh_tagged(session: AsyncSession, pairs: Sequence[tuple[int, int]]) -> None:
    """Rebuild the search copy of the photos of the (entity, photo) pairs whose entity is a keyword."""
    if not pairs:
        return
    found = await session.execute(_KEYWORD_KEYS, {'keys': sorted({e for e, _p in pairs})})
    keywords = {r.entity_key for r in found}
    await refresh_search_copy(session, [p for e, p in pairs if e in keywords])


async def store_memberships(
    session: AsyncSession, project: uuid.UUID, pairs: Sequence[tuple[int, int]]
) -> int:
    """Refold each (entity, photo) pair: the newest live ``member_added``/``member_removed`` wins,
    else a machine edge of subject ``photo`` gives ``source = 'machine'``; a human removal beats a
    machine edge. ``member_count`` moves by the signed change under the entity lock. The rows
    changed."""
    wanted_pairs = sorted(set(pairs))
    if not wanted_pairs:
        return 0
    sets = {
        'entities': sorted({e for e, _p in wanted_pairs}),
        'photos': sorted({p for _e, p in wanted_pairs}),
    }
    edges = {
        (r.entity_key, r.subject_key): EdgeView(r.entity_key, 'machine', r.weight)
        for r in await session.execute(_PHOTO_EDGES, {'p': project, **sets})
    }
    present = {(r.entity_key, r.subject_key) for r in await session.execute(_MEMBERS, sets)}
    claims = await load_member_claims(session, wanted_pairs)
    keep: list[MembershipRow] = []
    for pair in wanted_pairs:
        row = fold_membership(*pair, claims[pair], edges.get(pair))
        if row is not None:
            keep.append(row)
    kept = {(r.entity_key, r.photo_key) for r in keep}
    drop = sorted((e, p) for e, p in wanted_pairs if (e, p) in present and (e, p) not in kept)
    written = await upsert_returning(
        session,
        MembershipState,
        [
            {
                'entity_key': r.entity_key,
                'project_id': project,
                'subject_kind': PHOTO,
                'subject_key': r.photo_key,
                'source': r.source,
                'position': r.position,
                'weight': r.weight,
            }
            for r in keep
        ],
        key=('entity_key', 'subject_kind', 'subject_key'),
        returning={
            'e': 'new.entity_key',
            'p': 'new.subject_key',
            'inserted': 'old.entity_key IS NULL',
        },
    )
    moves: Counter[int] = Counter(r.e for r in written if r.inserted)
    if drop:
        deleted = await session.execute(
            _DELETE_MEMBERS, {'entities': [e for e, _p in drop], 'photos': [p for _e, p in drop]}
        )
        moves.subtract(r.entity_key for r in deleted)
    counted = sorted((e, n) for e, n in moves.items() if n)
    if counted:
        await session.execute(
            _MOVE_COUNTS,
            {'entities': [e for e, _n in counted], 'moves': [n for _e, n in counted]},
        )
    await _refresh_tagged(session, [*((r.e, r.p) for r in written), *drop])
    return len(written) + len(drop)


async def delete_photo_memberships(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> int:
    """Drop every membership of photos an erasure removes and move each entity's ``member_count``
    down by the rows it lost; the rows deleted. The caller holds the photos (rank 5); the entity
    rows are updated last, after every lock, so no cycle forms with an act."""
    wanted = sorted(set(photo_keys))
    if not wanted:
        return 0
    held = await session.execute(_PERSONS_OF_PHOTOS, {'photos': wanted})
    await recount_persons(session, [r.person_entity_key for r in held], excluded_photos=wanted)
    lost = Counter(
        r.entity_key
        for r in await session.execute(_DELETE_PHOTO_MEMBERS, {'p': project, 'photos': wanted})
    )
    if lost:
        entities = sorted(lost)
        await session.execute(
            _MOVE_COUNTS, {'entities': entities, 'moves': [-lost[e] for e in entities]}
        )
    return sum(lost.values())


def _initial_state(kind: str, body: Mapping[str, Any]) -> str:
    """The ``entity_state.state`` a machine entity starts with: a memory's own, else ``active``."""
    if kind != MEMORY:
        return ACTIVE
    state = body.get('state', SUGGESTED)
    if state not in MEMORY_STATES:
        msg = f'a memory starts {sorted(MEMORY_STATES)}, not {state!r}'
        raise ValueError(msg)
    return str(state)


async def create_machine_entities(
    session: AsyncSession,
    project: uuid.UUID,
    kind: str,
    entities: Sequence[tuple[str | None, Mapping[str, Any]]],
) -> list[EntityRef]:
    """Insert entities a machine made (a keyword read from a file, a place, a person the face grouping
    found), each as ``(name, body)``: one multi-row statement for the identity rows and one for the
    state rows (``insertmanyvalues`` with ``sort_by_parameter_order``, so the refs come back in the
    order given). The ``name`` is kept on the identity row (``machine_name``, the base its human claims
    override) and on the state row. ``body`` holds the identity columns the machine sets:
    ``analyser_id`` (required), ``geonames_id``, ``cluster_uid``, and ``parent_key`` for a keyword
    under another (its path follows the parent's). A person has no ``name`` until a person names it. A
    memory also takes its initial ``state`` (default ``suggested``) and ``cover_photo_key``; every other kind
    starts ``active``."""
    if not entities:
        return []
    for _name, body in entities:
        unknown = sorted(set(body) - MACHINE_BODY)
        if unknown or body.get('analyser_id') is None:
            msg = f'a machine entity needs analyser_id and takes only {sorted(MACHINE_BODY)}: {unknown}'
            raise ValueError(msg)
    if kind != MEMORY and any(MEMORY_BODY & set(body) for _name, body in entities):
        msg = f'only a memory takes {sorted(MEMORY_BODY)}, not a {kind}'
        raise ValueError(msg)
    identity = sorted(MACHINE_BODY - {'parent_key'} - MEMORY_BODY)
    rows = (
        await session.execute(
            insert(Entity).returning(
                Entity.entity_key, Entity.entity_id, sort_by_parameter_order=True
            ),
            [
                {
                    'project_id': project,
                    'kind': kind,
                    'machine_name': name,
                    **{column: body.get(column) for column in identity},
                }
                for name, body in entities
            ],
        )
    ).all()
    wanted_parents = sorted({p for _n, b in entities if (p := b.get('parent_key')) is not None})
    parents = await _stored_states(session, wanted_parents) if wanted_parents else {}
    now = datetime.now(UTC)
    states = []
    for row, (name, body) in zip(rows, entities, strict=True):
        parent = parents.get(body['parent_key']) if body.get('parent_key') else None
        above = None if parent is None else parent.path
        path = (name if above is None else f'{above}/{name}') if kind == KEYWORD and name else None
        states.append(
            {
                'entity_key': row.entity_key,
                'project_id': project,
                'kind': kind,
                'name': name,
                'name_key': None if name is None else entity_name_key(name),
                'parent_key': None if parent is None else parent.entity_key,
                'path': path,
                'state': _initial_state(kind, body),
                'cover_photo_key': body.get('cover_photo_key'),
                'revision': 0,
                'updated_at': now,
            }
        )
    await session.execute(insert(EntityState), states)
    return [EntityRef(row.entity_key, str(row.entity_id)) for row in rows]


async def create_machine_entity(
    session: AsyncSession,
    project: uuid.UUID,
    kind: str,
    name: str | None,
    body: Mapping[str, Any],
) -> EntityRef:
    """:func:`create_machine_entities` for one entity."""
    return (await create_machine_entities(session, project, kind, [(name, body)]))[0]


# --- face_state ------------------------------------------------------------------------------------


async def _merge_ends(session: AsyncSession, persons: Iterable[int]) -> dict[int, int]:
    wanted = sorted(set(persons))
    if not wanted:
        return {}
    first = {
        r.entity_key: r.merged_into for r in await session.execute(_MERGED_INTO, {'keys': wanted})
    }
    return await _chain_ends(session, first)


async def recount_persons(
    session: AsyncSession, persons: Iterable[int], *, excluded_photos: Sequence[int] = ()
) -> None:
    """Recount these persons' photos from ``face_state`` by the one rule (the distinct photos of the faces they hold
    that a person sees); with ``excluded_photos`` those photos do not count (an erasure about to delete them). The
    entity rows are updated last."""
    wanted = sorted(set(persons))
    if wanted:
        await session.execute(
            _RECOUNT,
            {'persons': wanted, 'states': list(OWNING), 'excluded': sorted(set(excluded_photos))},
        )


async def _recount_moved(session: AsyncSession, written: Sequence[Any]) -> None:
    """Recount the persons that gained or lost an owned face in the rows just written (a face that
    only changed its score leaves every count as it was)."""
    moved: set[int] = set()
    for r in written:
        before = r.old_person if r.old_state in OWNING else None
        after = r.new_person if r.new_state in OWNING else None
        if before != after:
            moved.update(p for p in (before, after) if p is not None)
    await recount_persons(session, moved)


async def recount_persons_of_photos(session: AsyncSession, photo_keys: Sequence[int]) -> None:
    """Recount the persons that hold a face on these photos: the photos moved in or out of what a person sees
    (locked, hidden, trashed or brought back). The entity rows are updated last, as an erasure does."""
    wanted = sorted(set(photo_keys))
    if wanted:
        await session.execute(_RECOUNT_OF_PHOTOS, {'photos': wanted, 'states': list(OWNING)})


def recount_persons_of_photos_sync(session: Session, photo_keys: Sequence[int]) -> None:
    """:func:`recount_persons_of_photos` in a blocking session: the restore's carry of photo marks."""
    wanted = sorted(set(photo_keys))
    if wanted:
        session.execute(_RECOUNT_OF_PHOTOS, {'photos': wanted, 'states': list(OWNING)})


async def rebuild_person_counts(session: AsyncSession, project: uuid.UUID) -> int:
    """Recount every person of the project from ``face_state``; the rows changed. What a rebuild of
    the gallery states runs after it has refolded the faces."""
    result = await session.execute(_RECOUNT_ALL, {'p': project, 'states': list(OWNING)})
    return rows_affected(result)


def _chain_through(merged: Mapping[int, int], targets: set[int]) -> set[int]:
    """The persons whose merge chain passes through one of ``targets`` (the targets included)."""
    found = set(targets)
    for person in merged:
        seen, here = {person}, person
        while here in merged and merged[here] not in seen:
            here = merged[here]
            seen.add(here)
            if here in targets:
                found.add(person)
                break
    return found


async def _refold_merged_persons(
    session: AsyncSession, project: uuid.UUID, persons: Sequence[int]
) -> None:
    """After persons were merged or merged back out: refold every face that names them, or a person
    merged into them, so ``face_state`` names the end of each chain and the counts follow. The faces
    are locked in rank 7 after the entities the act holds, in ascending key order, a chunk at a time."""
    if not persons:
        return
    rows = await session.execute(_PERSON_MERGES, {'p': project})
    merged = {r.entity_key: r.merged_into for r in rows}
    affected = _chain_through(merged, set(persons))
    found = await session.execute(_FACES_OF_PERSONS, {'persons': sorted(affected)})
    face_keys = sorted(r.face_key for r in found)
    for start in range(0, len(face_keys), REFOLD_CHUNK):
        locked = await lock_faces(session, face_keys[start : start + REFOLD_CHUNK])
        await store_face_states(session, project, locked)


async def store_face_states(
    session: AsyncSession, project: uuid.UUID, face_keys: Sequence[int]
) -> int:
    """Refold the faces from their claims and edges (with the analyser names); the rows changed. A
    new face folds to ``unassigned``. The caller holds the faces (rank 7): a writer of person edges
    that refolds without them races a person's confirm on the same face."""
    refs = await face_refs(session, face_keys)
    if not refs:
        return 0
    keys = sorted(refs)
    claims = await load_face_claims(
        session, {r.photo_key for r in refs.values()}, [r.face_id for r in refs.values()]
    )
    edges: dict[int, list[EdgeView]] = defaultdict(list)
    for r in await session.execute(_FACE_EDGES, {'p': project, 'face_keys': keys}):
        edges[r.subject_key].append(EdgeView(r.entity_key, r.analyser_name, r.weight))
    persons = {c.subject.entity_key for cs in claims.values() for c in cs if c.subject.entity_key}
    persons |= {e.entity_key for es in edges.values() for e in es}
    merged = await _merge_ends(session, persons)
    rows = []
    for key in keys:
        ref = refs[key]
        row = fold_face(ref, claims.get(ref.face_id, []), edges.get(key, []), merged)
        rows.append({'face_key': key, 'project_id': project, **dataclasses.asdict(row)})
    written = await upsert_returning(
        session,
        FaceState,
        rows,
        key=('face_key',),
        returning={
            'old_person': 'old.person_entity_key',
            'new_person': 'new.person_entity_key',
            'old_state': 'old.person_state',
            'new_state': 'new.person_state',
        },
    )
    await _recount_moved(session, written)
    return len(written)


async def entity_revisions(
    session: AsyncSession, project: uuid.UUID, entity_keys: Iterable[int]
) -> dict[int, int]:
    """``entity_state.revision`` of each entity that has a row (the primary key): what an act's
    ``expected_revision`` is compared with, read under the entity lock."""
    wanted = sorted(set(entity_keys))
    if not wanted:
        return {}
    rows = await session.execute(
        select(EntityState.entity_key, EntityState.revision).where(
            EntityState.project_id == project, any_of(EntityState.entity_key, wanted)
        )
    )
    return {r.entity_key: r.revision for r in rows}
