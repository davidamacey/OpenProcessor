"""The entity fold: an album, keyword or person's field claims, as its ``entity_state``.

Pure. Per field the newest live claim wins: the name (and its ``name_key``: NFKC, casefolded,
spaces collapsed), the parent keyword and the materialised ``path`` (the parent's path, ``/``, the
name), ``merged_into`` (the writer follows the chain to its end), hidden, description, cover (the
cover claim's ``photo_key``) and sort; ``state`` is ``merged`` once merged, else ``active`` (a memory's
is the person's newest live ``memory_state_set``, else its base).
``revision`` is the number of the entity's field claims plus the withdraws naming them. A machine
entity takes the name on its identity row (``machine_name``) and its stored place in the hierarchy
as the base that human claims override. A memory a machine made takes the state ``suggested`` and the cover
its generator chose (``generator_cover``: the ``memory_member_details`` row of role ``cover``) as its base: the
person's ``memory_state_set`` and ``entity_cover_set`` claims win over it and withdrawing them brings it back,
which holds because the base is never read from the folded row itself.
An event, trip or memory's ``note`` is the person's newest live ``entity_note_set`` (null when cleared or
withdrawn with none before it). A person's birth date is no field of ``entity_state``: :func:`fold_birth_date`
folds it to the row the writer keeps in ``person_details``, and so is when a person was pinned
(:func:`fold_pinned_at`, the newest live ``person_pinned_set`` if it says ``pinned``).

A claim names another entity by its wire id (a parent, a merge target); the writer turns the ids
into keys once, by set, and hands them in (``entity_keys``). :func:`fold_membership` is the fold of
one (entity, photo) pair: the newest live member claim, else a machine edge.
"""

from __future__ import annotations

import unicodedata
from dataclasses import replace
from typing import TYPE_CHECKING

from src.domain.claim_kinds import MEMBER_KINDS, ClaimKind
from src.domain.claim_layers import deciding, split_claims
from src.domain.claim_payloads import (
    EntityCreated,
    EntityDescribed,
    EntityHidden,
    EntityMerged,
    EntityNamed,
    EntityNoteSet,
    EntitySortSet,
    MemberChange,
    MemoryStateSet,
    PersonBirthDateSet,
    PersonPinnedSet,
)
from src.domain.fold_gallery_state import BirthDateRow, EntityStateRow, MembershipRow


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence
    from datetime import datetime

    from src.domain.claims import Claim
    from src.domain.fold_gallery_state import EdgeView, EntityView

KEYWORD = 'keyword'
PERSON = 'person'
NOTE_KINDS = ('event', 'trip', 'memory')
ACTIVE, MERGED = 'active', 'merged'
MEMORY, SUGGESTED = 'memory', 'suggested'
HUMAN, MACHINE = 'human', 'machine'


def entity_name_key(name: str) -> str:
    """The comparison form of an entity name (``uq_entity_state_keyword``): NFKC, casefolded,
    runs of white space collapsed to one space, trimmed."""
    return ' '.join(unicodedata.normalize('NFKC', name).casefold().split())


def _newest(live: Sequence[Claim], kind: ClaimKind) -> Claim | None:
    return deciding(c for c in live if c.kind is kind)


def _base(
    entity: EntityView, machine: EntityStateRow | None, generator_cover: int | None
) -> EntityStateRow:
    """A machine entity's base: the name on its identity row (so withdrawing a person's rename
    brings it back) and the parent its writer stored; ``_named`` derives the path. A memory a machine
    made is ``suggested`` and has its generator's cover."""
    row = EntityStateRow(entity.entity_key, entity.kind)
    if entity.kind == MEMORY and entity.analyser_id is not None:
        row = replace(row, state=SUGGESTED, cover_photo_key=generator_cover)
    if entity.analyser_id is None or entity.machine_name is None:
        return row
    return replace(
        row,
        name=entity.machine_name,
        parent_key=None if machine is None else machine.parent_key,
    )


def _named(
    row: EntityStateRow, live: Sequence[Claim], parent: EntityStateRow | None
) -> EntityStateRow:
    """Name, parent and path. A named parent counts only when the writer found its row (``parent``);
    with no naming claim the base's parent stays."""
    created = _newest(live, ClaimKind.ENTITY_CREATED)
    if created is not None and isinstance(created.payload, EntityCreated) and created.payload.name:
        row = replace(row, name=created.payload.name, parent_key=None)
    named = _newest(live, ClaimKind.ENTITY_NAMED)
    if named is not None and isinstance(named.payload, EntityNamed):
        wanted = named.payload.parent_entity_id is not None and parent is not None
        row = replace(
            row,
            name=named.payload.name,
            parent_key=parent.entity_key if wanted and parent else None,
        )
    if row.name is None:
        return replace(row, name_key=None, path=None)
    path = None
    if row.kind == KEYWORD:
        above = parent.path if parent is not None and row.parent_key == parent.entity_key else None
        path = row.name if above is None else f'{above}/{row.name}'
    return replace(row, name_key=entity_name_key(row.name), path=path)


def _memory_state(entity: EntityView, live: Sequence[Claim], base: str) -> str:
    """A memory's state: the person's newest live ``memory_state_set``, else the base."""
    chosen = _newest(live, ClaimKind.MEMORY_STATE_SET) if entity.kind == MEMORY else None
    if chosen is not None and isinstance(chosen.payload, MemoryStateSet):
        return chosen.payload.state
    return base


def _note(entity: EntityView, live: Sequence[Claim]) -> str | None:
    """The newest live ``entity_note_set`` of an event, trip or memory; a cleared note, a withdrawn claim
    with none before it, and any other kind of entity give ``None``."""
    chosen = _newest(live, ClaimKind.ENTITY_NOTE_SET) if entity.kind in NOTE_KINDS else None
    if chosen is not None and isinstance(chosen.payload, EntityNoteSet):
        return chosen.payload.note
    return None


def fold_birth_date(entity: EntityView, claims: Sequence[Claim]) -> BirthDateRow | None:
    """A person's birth date from its claims (withdraws included): the newest live
    ``person_birth_date_set``; a withdrawn claim brings back the one before it. ``None``: no date (no live
    claim, a cleared date, or an entity that is not a person). Whether the person was merged into
    another is the writer's to say: a merged person keeps no row."""
    if entity.kind != PERSON:
        return None
    chosen = _newest(split_claims(claims).live, ClaimKind.PERSON_BIRTH_DATE_SET)
    if chosen is None or not isinstance(chosen.payload, PersonBirthDateSet):
        return None
    p = chosen.payload
    if p.month is None or p.day is None:
        return None
    return BirthDateRow(p.month, p.day, p.year)


def fold_pinned_at(entity: EntityView, claims: Sequence[Claim]) -> datetime | None:
    """When a person was pinned: the time of the newest live ``person_pinned_set`` if it says ``pinned``;
    a later claim that lets the pin go, a withdrawn claim with none before it, and an entity that is not a
    person give ``None``. A withdrawn claim brings back the one before it."""
    if entity.kind != PERSON:
        return None
    chosen = _newest(split_claims(claims).live, ClaimKind.PERSON_PINNED_SET)
    if (
        chosen is None
        or not isinstance(chosen.payload, PersonPinnedSet)
        or not chosen.payload.pinned
    ):
        return None
    return chosen.at


def fold_entity(
    entity: EntityView,
    claims: Sequence[Claim],
    parent: EntityStateRow | None,
    machine: EntityStateRow | None,
    *,
    entity_keys: Mapping[uuid.UUID, int] | None = None,
    generator_cover: int | None = None,
) -> EntityStateRow:
    """The ``entity_state`` values of one entity from its field claims (withdraws included, as
    :func:`src.db.repos.claims.load_entity_claims` loads them), its parent's folded row (a keyword's
    path) and, for a machine entity, the row its writer stored. ``entity_keys`` maps the wire ids
    the claims name (a merge target) to keys; a target no longer there merges nothing. ``generator_cover`` is the ``photo_key`` of the cover row a
    machine memory's generator wrote (read by the writer, never from the stored row)."""
    live = [c for c in split_claims(claims).live if c.kind not in MEMBER_KINDS]
    row = _named(_base(entity, machine, generator_cover), live, parent)
    merged = _newest(live, ClaimKind.ENTITY_MERGED)
    merged_into = None
    if merged is not None and isinstance(merged.payload, EntityMerged):
        merged_into = (entity_keys or {}).get(merged.payload.into_entity_id)
    hidden = _newest(live, ClaimKind.ENTITY_HIDDEN)
    described = _newest(live, ClaimKind.ENTITY_DESCRIBED)
    cover = _newest(live, ClaimKind.ENTITY_COVER_SET)
    sort = _newest(live, ClaimKind.ENTITY_SORT_SET)
    return replace(
        row,
        hidden=isinstance(hidden.payload, EntityHidden) and hidden.payload.hidden
        if hidden is not None
        else False,
        description=(described.payload.description or None)
        if described is not None and isinstance(described.payload, EntityDescribed)
        else None,
        cover_photo_key=row.cover_photo_key if cover is None else cover.subject.photo_key,
        sort=sort.payload.sort
        if sort is not None and isinstance(sort.payload, EntitySortSet)
        else None,
        merged_into=merged_into,
        state=MERGED if merged_into is not None else _memory_state(entity, live, row.state),
        revision=len(claims),
        note=_note(entity, live),
    )


def fold_membership(
    entity_key: int, photo_key: int, claims: Sequence[Claim], edge: EdgeView | None
) -> MembershipRow | None:
    """One (entity, photo) pair from its member claims (withdraws included) and the machine edge of
    the photo, if any: the newest live ``member_added`` is a human member, a newer
    ``member_removed`` is no member whatever the machine says; with no live claim the edge makes a
    machine member. ``None``: the photo is not a member."""
    newest = deciding(c for c in split_claims(claims).live if c.kind in MEMBER_KINDS)
    if newest is not None:
        if newest.kind is ClaimKind.MEMBER_REMOVED or not isinstance(newest.payload, MemberChange):
            return None
        return MembershipRow(entity_key, photo_key, HUMAN, position=newest.payload.position)
    if edge is None:
        return None
    return MembershipRow(entity_key, photo_key, MACHINE, weight=edge.weight)
