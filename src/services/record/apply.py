"""The heart of every writer of the record: append, upsert, load, fold, store (15a sections 4.1 and 7).

``apply`` runs inside the caller's transaction (``project_tx``) and never commits. It takes the item
locks in the plan's order, appends the claims, upserts the machine results, loads everything the
fold needs for the locked items, folds them with :func:`src.domain.fold.fold_item`, and writes the
state rows that differ. The state of an item after ``apply`` is therefore always the fold of the
rows the transaction can see: a second writer over the same items waits on the item lock and folds the
first one's committed claims and results, so no claim is lost and no state row differs from a fresh fold.

A batch that writes or moves a box ends with the scrub of sink S5 (``identity_text_scrub``): in ``off``
for a workspace profile that marks text on an object, the photo's whole-photo lines on those boxes are
removed. In a library a batch that can change the text read on a box rebuilds the word-search copy
of its photos, so a plate is found by the library's word search.

``apply_gallery`` is its twin for the gallery's subjects (photos, entities, memberships, faces):
it appends the claims of a library act and refolds the subjects ``gallery_scope`` names. It never
locks or folds an item.

Lock order (15a section 7): rank 6 is ``items``, ``FOR UPDATE`` in ascending ``item_key``. Callers that
need a lower rank (the operation row, the registry row, the imohash locks, the photo) take it before
they call ``apply``; ``apply`` takes none of those.

Scope. The rank of an item among its photo's items is the order of the box areas, so it can only change
when a box, the set of items or an exclusion changes. ``apply`` derives the scope from its input:
- no claim kind in ``RANK_CHANGING_KINDS`` (a drawn item, geometry, exclude, restore, withdraw) and no
  write to a rank-changing result table (a detection), and every named item already has a state row:
  only the named items are locked and folded, and each keeps its stored rank. Two writers labelling
  different items of one photo do not wait for each other.
- otherwise, or when ``photo_scope`` is true (attach creating or removing an item), every item of the
  touched photos is locked, folded and ranked together, as the plan's first reading had it.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from src.db.repos.claims import append_claims
from src.db.repos.fold_load import TextConsensus, load_item_inputs, load_registry
from src.db.repos.gallery_state import store_entity_states, store_face_states, store_memberships
from src.db.repos.items import item_keys_of_photos, lock_items, photo_keys_of_items
from src.db.repos.photo_state import store_photo_states
from src.db.repos.results import RANK_CHANGING_TABLES, ResultWrite, upsert_results
from src.db.repos.search_copy import refresh as refresh_search_copy
from src.db.repos.state import load_ranks, store_states
from src.domain.claim_kinds import MEMBER_KINDS, RANK_CHANGING_KINDS, SubjectKind
from src.domain.fold import fold_item, rank_items
from src.services.curation.identity_text_gate import admit as admit_text, changes_box_text
from src.services.curation.identity_text_mode import project_is_library
from src.services.curation.identity_text_scrub import holds_boxes, scrub_marked_lines


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable, Mapping, Sequence
    from typing import Any

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.claims import OperationClaim
    from src.domain.claims import ClaimDraft
    from src.domain.fold_state import Conflict, FoldSettings, ItemFold


@dataclass(frozen=True)
class FoldContext:
    """What the fold needs that is neither a row nor a claim: deployment values and the reading
    consensus (see :data:`src.db.repos.fold_load.TextConsensus`)."""

    settings: FoldSettings
    text_consensus: TextConsensus


@dataclass(frozen=True)
class ApplyOutcome:
    appended: tuple[int, ...]
    """Ids of the claims inserted now (a replay of an operation chunk appends none)."""
    locked: tuple[int, ...]
    """The items locked and folded: the requested ones that exist and their photos' siblings."""
    missing: tuple[int, ...]
    """Requested items that no longer exist: deleted while the caller decided (skip, or 404)."""
    vanished: tuple[int, ...]
    """Folded items with neither a detection nor a live asserting claim: their state rows are gone
    and the attach step deletes their identity rows."""
    state_rows_written: int
    conflicts: tuple[Conflict, ...] = field(default=())
    """Import or combine claims that lost to a person's (``locked_conflict``, ``combine_conflict``)."""
    ranked_together: bool = False
    """Every item of the touched photos was locked, folded and ranked (a rank-changing input, a photo
    scope asked for, or an item with no state row yet); false: only the named items, ranks kept."""


def changes_rank(claims: Sequence[ClaimDraft], results: Sequence[ResultWrite]) -> bool:
    """Whether any input can change the rank of an item among its photo's items."""
    return any(c.kind in RANK_CHANGING_KINDS for c in claims) or any(
        w.table in RANK_CHANGING_TABLES for w in results
    )


async def apply(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    claims: Sequence[ClaimDraft] = (),
    results: Sequence[ResultWrite] = (),
    capture: Sequence[Mapping[str, Any]] = (),
    item_keys: Iterable[int],
    context: FoldContext,
    photo_scope: bool = False,
) -> ApplyOutcome:
    results, claims = await admit_text(session, project, results, claims)
    requested = sorted(set(item_keys))
    ranked_together = photo_scope or changes_rank(claims, results)
    if not ranked_together:
        # a state row to keep the rank of: an item with none is new to the fold, so rank it with its photo
        ranked_together = set(await load_ranks(session, requested)) != set(requested)
    if ranked_together:
        photos = await photo_keys_of_items(session, requested)
        siblings = await item_keys_of_photos(session, photos)
        locked = await lock_items(session, siblings)
    else:
        locked = await lock_items(session, requested)
    missing = tuple(k for k in requested if k not in set(locked))

    appended = await append_claims(session, project, claims) if claims else []
    if results:
        await upsert_results(session, project, results)

    loaded = await load_item_inputs(session, locked, text_consensus=context.text_consensus)
    registry = await load_registry(session, project)
    folds: dict[int, ItemFold] = {}
    vanished: list[int] = []
    for key in locked:
        fold = fold_item(loaded[key].inputs, registry, context.settings)
        if fold is None:
            vanished.append(key)
        else:
            folds[key] = fold
    # read under the lock: a writer that ranked the photo together holds every sibling's lock, so the
    # ranks read now are the ones it committed
    folds = _ranked(folds) if ranked_together else await _keep_ranks(session, folds)

    stored = await store_states(
        session,
        project,
        folds=folds,
        box_keys={k: loaded[k].box_keys for k in folds},
        delete_items=vanished,
        capture=capture,
    )
    if holds_boxes(results, claims):
        await scrub_marked_lines(session, project, folds)
    if changes_box_text(results, claims) and await project_is_library(session, project):
        await refresh_search_copy(session, {f.state.photo_key for f in folds.values()})
    conflicts = tuple(c for k in sorted(folds) for c in folds[k].conflicts)
    return ApplyOutcome(
        tuple(appended),
        tuple(locked),
        missing,
        tuple(vanished),
        stored.rows_written,
        conflicts,
        ranked_together,
    )


async def _keep_ranks(session: AsyncSession, folds: dict[int, ItemFold]) -> dict[int, ItemFold]:
    """Each named item keeps the rank it has: none of the inputs can have changed it."""
    stored = await load_ranks(session, sorted(folds))
    return {
        key: replace(fold, state=replace(fold.state, rank=stored.get(key, fold.state.rank)))
        for key, fold in folds.items()
    }


def _ranked(folds: dict[int, ItemFold]) -> dict[int, ItemFold]:
    """Rank each photo's items by box area (``rank_items``): the folds of one photo together."""
    by_photo: dict[int, list[int]] = {}
    for key, fold in folds.items():
        by_photo.setdefault(fold.state.photo_key, []).append(key)
    return {
        key: fold
        for keys in by_photo.values()
        for key, fold in zip(keys, rank_items([folds[k] for k in keys]), strict=True)
    }


# --- the gallery ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class GalleryScope:
    """The subjects a gallery write refolds, by key."""

    photos: tuple[int, ...] = ()
    """Refold ``photo_state``."""
    entities: tuple[int, ...] = ()
    """Refold ``entity_state``."""
    members: tuple[tuple[int, int], ...] = ()
    """(entity_key, photo_key) pairs: refold ``membership_state``."""
    faces: tuple[int, ...] = ()
    """Refold ``face_state``."""


@dataclass(frozen=True)
class GalleryOutcome:
    appended: tuple[int, ...]
    """Ids of the claims inserted now (a replayed chunk or a second undo appends none)."""
    photos_changed: int = 0
    entities_changed: int = 0
    members_changed: int = 0
    faces_changed: int = 0


class _Scope:
    def __init__(self, face_keys: Mapping[str, int] | None) -> None:
        self.face_keys = face_keys or {}
        self.photos: set[int] = set()
        self.entities: set[int] = set()
        self.members: set[tuple[int, int]] = set()
        self.faces: set[int] = set()

    def face(self, face_id: str | None) -> None:
        if face_id is None or face_id not in self.face_keys:
            msg = f'the face {face_id!r} of a face claim has no key in this write'
            raise ValueError(msg)
        self.faces.add(self.face_keys[face_id])

    def member(self, entity_key: int | None, photo_key: int | None) -> None:
        if entity_key is None or photo_key is None:
            msg = 'a member claim names its entity and its photo'
            raise ValueError(msg)
        self.members.add((entity_key, photo_key))

    def draft(self, draft: ClaimDraft) -> None:
        s = draft.subject
        if s.kind in (SubjectKind.PHOTO, SubjectKind.MEDIA):
            if s.photo_key is not None:
                self.photos.add(s.photo_key)
        elif s.kind is SubjectKind.ENTITY:
            if draft.kind in MEMBER_KINDS:
                self.member(s.entity_key, s.photo_key)
            elif s.entity_key is not None:
                self.entities.add(s.entity_key)
        elif s.kind is SubjectKind.FACE:
            self.face(s.face_id)
        elif s.kind is not SubjectKind.CLAIM:
            raise _not_gallery(s.kind.value)

    def withdrawn(self, claim: OperationClaim) -> None:
        kind = claim.subject_kind
        if kind in (SubjectKind.PHOTO, SubjectKind.MEDIA):
            if claim.photo_key is not None:
                self.photos.add(claim.photo_key)
        elif kind == SubjectKind.ENTITY and claim.entity_key is not None:
            self.entities.add(claim.entity_key)
            if claim.photo_key is not None:
                self.member(claim.entity_key, claim.photo_key)
        elif kind == SubjectKind.FACE:
            self.face(claim.face_id)
        else:
            raise _not_gallery(str(kind))

    def done(self) -> GalleryScope:
        return GalleryScope(
            tuple(sorted(self.photos)),
            tuple(sorted(self.entities)),
            tuple(sorted(self.members)),
            tuple(sorted(self.faces)),
        )


def _not_gallery(kind: str) -> ValueError:
    return ValueError(f'a {kind} claim is not a gallery claim: the gallery path never folds items')


def gallery_scope(
    drafts: Sequence[ClaimDraft],
    withdrawn: Sequence[OperationClaim] = (),
    *,
    face_keys: Mapping[str, int] | None = None,
) -> GalleryScope:
    """The subjects the drafts, and the claims a withdraw names (``withdrawn``), touch. Pure.

    A photo or media claim on a photo refolds the photo; a member claim its (entity, photo) pair; any
    other entity claim the entity; a face claim the face, keyed through ``face_keys`` (wire id to
    key, from the faces the write locked). A withdrawn entity claim refolds the entity and, when it
    named a photo, the pair too: the row of the undo walk does not say which kind it was, and a
    refold that changes nothing writes nothing. An item, box or pair claim is refused.
    """
    scope = _Scope(face_keys)
    for draft in drafts:
        scope.draft(draft)
    for claim in withdrawn:
        scope.withdrawn(claim)
    return scope.done()


async def apply_gallery(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    claims: Sequence[ClaimDraft],
    scope: GalleryScope,
) -> GalleryOutcome:
    """Append the claims of a gallery write, then refold what ``scope`` names: the photos, the
    entities, the memberships, the faces (the faces after the entities: a face folds to the end of
    its person's merge chain). The photo writer refreshes the word-search copy itself. The caller holds
    the locks in the plan's order, entities (rank 4), photos (5), faces (7), and its own transaction:
    this never commits and takes no lock."""
    appended = await append_claims(session, project, claims) if claims else []
    photos = await store_photo_states(session, project, scope.photos) if scope.photos else 0
    entities = await store_entity_states(session, project, scope.entities) if scope.entities else 0
    members = await store_memberships(session, project, scope.members) if scope.members else 0
    faces = await store_face_states(session, project, scope.faces) if scope.faces else 0
    return GalleryOutcome(tuple(appended), photos, entities, members, faces)
