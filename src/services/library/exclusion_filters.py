"""The exclusion rules as the other surfaces of a library apply them, beside ``query.build()``.

``query.build()`` applies the view clauses to every list it composes. A surface that reads photos
with its own statement (a cover, a member or person count, a person's faces, a map box, a track's
photos, keyword counts, the suggestions, the Duplicates page, the metadata report, the searches,
clusters and duplicates the inference API answers from the built-in ``core`` library) takes
:func:`view_filter`: the same conjuncts over ``photo_state s`` with their bound values, empty while
no hide-level rule is enabled, so a statement with no rule is the one it was. Created outputs and
send to project take :func:`created_photo_keys` (block and hide, failing closed on photos not yet
checked for faces while any person rule exists). Every read is inside the caller's ``project_tx``.

A locked photo (chapter 13) is left out of every one of these, with or without a rule: :func:`view_filter` adds
``NOT s.locked`` and the locked keys to what the view leaves out while the library holds one (one probe of the
partial index ``ix_photo_state_locked``), so a person who is only in a locked photo is on no list, a count is
over the photos in view and a cover on a locked photo is not served; a library with none reads what it did.
"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import text

from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter.exclusions import (
    PERSON_MERGES_SQL,
    VIEW_REVISIONS_SQL,
    ExclusionSql,
    hidden_keys_sql,
    hidden_photos_sql,
    left_out_fingerprint_sql,
    rules_of,
    subset_sql,
    track_view_clauses,
    video_view_clauses,
)
from src.db.queries.totals import rows_in_budget
from src.domain.library_visibility import (
    PERSON_RULE,
    VIEW_LEVELS,
    created_clauses,
    has_view,
    view_clauses,
)
from src.services.library import query


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter.scope import FilterScope

VIEW_PREFIX = 'xv'
"""The bind prefix of the view conjuncts, apart from the names a surface's own statement binds."""


@dataclass(frozen=True)
class ViewFilter:
    """The view conjuncts of a library's enabled hide-level rules over ``photo_state s``, with their
    bound values (none while no such rule is enabled), the live persons those rules name, the
    conjuncts of the date rules over a video (``library_videos v``), and the statement of the keys
    of the library's photos the view leaves out (empty while no such rule is enabled).

    ``left_out`` reads the photos each rule kind may cover through its own index
    (``exclusions.hidden_keys_sql``), then probes ``photo_state`` once per such photo, so a count
    taken as a stored total less what ``left_out`` holds costs what the rules hide, never a pass over
    the library."""

    where: tuple[str, ...] = ()
    params: dict[str, Any] = field(default_factory=dict)
    hidden_persons: frozenset[int] = frozenset()
    videos: tuple[str, ...] = ()
    left_out: str = ''
    tracks: tuple[str, ...] = ()
    """The conjuncts over ``media_tracks t`` (its video ``library_videos v`` left joined) that drop
    a track card whole (``exclusions.track_view_clauses``)."""
    hidden_albums: frozenset[str] = frozenset()
    """The wire ids of the live albums a hide-level rule names: the album list leaves them out."""
    hidden_classes: frozenset[str] = frozenset()
    """The class names a hide-level rule names: search suggest does not offer them."""
    hidden_texts: frozenset[str] = frozenset()
    """The words of the hide-level text rules, trimmed and case-folded: search suggest does not
    offer them as a text search."""

    @property
    def applies(self) -> bool:
        """Whether a rule leaves photos out: then a count shown to the person is the grouped count
        over the filtered photos."""
        return bool(self.where)

    def on(self, photo_key: str) -> tuple[str, ...]:
        """The view as one conjunct over a photo key of another alias (an item's, a face's photo):
        the key is among the photos the view keeps (``photo_state`` primary key, a hashed subplan);
        none while no rule hides. The left side of ``IN`` reads the outer row, so the conjuncts keep
        their own ``s``."""
        if not self.where:
            return ()
        kept = ' AND '.join(self.where)
        return (f'{photo_key} IN (SELECT s.photo_key FROM photo_state s WHERE {kept})',)  # nosec B608  constant fragments; values are bound


def view_filter_of(scope: FilterScope, prefix: str = VIEW_PREFIX) -> ViewFilter:
    """The :class:`ViewFilter` of a scope ``library_scope()`` read."""
    rules = rules_of(scope)
    if not has_view(rules):
        return ViewFilter()
    b = Binder(prefix=prefix)
    where = tuple(view_clauses(rules, ExclusionSql(scope, b)))
    persons = frozenset(
        r.person_key
        for r in rules
        if r.subject_kind == PERSON_RULE and r.level in VIEW_LEVELS and r.person_key is not None
    )
    hiding = [r for r in rules if r.level in VIEW_LEVELS]
    albums = frozenset(r.album_id for r in hiding if r.album_id is not None)
    classes = frozenset(str(r.subject['class_name']) for r in hiding if r.subject_kind == 'class')
    texts = frozenset(
        str(r.subject['text']).strip().casefold() for r in hiding if r.subject_kind == 'text'
    )
    videos = tuple(video_view_clauses(rules, b))
    tracks = tuple(track_view_clauses(rules, scope, b))
    project = b.bind(scope.project_id, cast='uuid')
    left_out = hidden_photos_sql(
        hidden_keys_sql(rules, scope, b),
        (f's.project_id = {project}', f'NOT ({" AND ".join(where)})'),
    )
    return ViewFilter(where, b.params, persons, videos, left_out, tracks, albums, classes, texts)


LOCKED_PROJECT = 'xlk_project'
"""The bound name of the project in the statement of the locked keys (apart from the rules' ``xv`` names)."""
_ANY_LOCKED = text('SELECT EXISTS (SELECT 1 FROM photo_state WHERE project_id = :p AND locked)')
_LOCKED_KEYS = (
    'SELECT xlk.photo_key FROM photo_state xlk '
    'WHERE xlk.project_id = CAST(:xlk_project AS uuid) AND xlk.locked'
)


def with_locked_out(view: ViewFilter, project: uuid.UUID) -> ViewFilter:
    """``view`` that also leaves the library's locked photos out: the conjunct over ``photo_state s``, the
    statement of their keys among the photos the view leaves out, and the bound project."""
    return replace(
        view,
        where=(*view.where, 'NOT s.locked'),
        params={**view.params, LOCKED_PROJECT: project},
        left_out=f'{view.left_out} UNION {_LOCKED_KEYS}' if view.left_out else _LOCKED_KEYS,
    )


async def view_filter(session: AsyncSession, project: uuid.UUID) -> ViewFilter:
    """The :class:`ViewFilter` of the library's enabled rules, read once, and of its locked photos while it
    holds any."""
    view = view_filter_of(await query.library_scope(session, project, positions=False))
    found = await session.execute(_ANY_LOCKED, {'p': project})
    return with_locked_out(view, project) if found.scalar_one() else view


_ANY_UNLISTED = text(
    'SELECT EXISTS (SELECT 1 FROM photo_state WHERE project_id = :p AND hidden) '
    'OR EXISTS (SELECT 1 FROM photo_state WHERE project_id = :p AND trashed_at IS NOT NULL)'
)
UNLISTED_OUT: Final = ('NOT s.hidden', 's.trashed_at IS NULL')
"""The conjuncts over ``photo_state s`` that leave a hidden photo and one in the trash out."""


async def people_filter(session: AsyncSession, project: uuid.UUID) -> ViewFilter:
    """:func:`view_filter` that also leaves out the photos that are hidden or in the trash, for the people
    surfaces (their stored count already does, :mod:`src.db.repos.gallery_state`): one probe of the two partial
    indexes, and the view as it was for a library with none."""
    view = await view_filter(session, project)
    found = await session.execute(_ANY_UNLISTED, {'p': project})
    if not found.scalar_one():
        return view
    return replace(view, where=(*view.where, *UNLISTED_OUT))


NO_VIEW = ''
"""The digest of a library with no enabled hide-level rule and no locked photo."""
DIGEST_BUDGET_MS: Final = 2_000
"""The budget of the fingerprint of the photos a view leaves out, read on each metadata report
request while a hide rule is enabled."""


async def view_digest(session: AsyncSession, project: uuid.UUID) -> str:
    """The digest of what the library's enabled hide-level rules cover (a stored result computed
    under the view keeps it: a different digest means the view changed since); :data:`NO_VIEW` while
    there is none (and no photo is locked). Per rule its id, revision and last change, which a person's decision under it
    moves (``store_photo_exclusions``); while a person rule hides, the fingerprint of the library's
    person merges, which every merge and every merge undone moves; and the count and largest key of
    the photos the view leaves out (``ViewFilter.left_out``, read at what the rules hide), which a
    face newly given to a hidden person, an album member, new text, a moved capture time or a
    resolved place moves while no rule changes (audit M5); the library's locked photos are among them, so a
    stored report computed before a photo was locked is stale after it. Over :data:`DIGEST_BUDGET_MS` that last
    part is a value no other read gives, so no stored report is served on a guess."""
    found = (
        await session.execute(
            text(VIEW_REVISIONS_SQL), {'project': project, 'levels': sorted(VIEW_LEVELS)}
        )
    ).all()
    view = await view_filter(session, project)
    if not found and not view.left_out:
        return NO_VIEW
    parts = [f'{r.rule_id}:{r.revision}:{r.updated_at.isoformat()}' for r in found]
    if any(r.subject_kind == PERSON_RULE for r in found):
        merges = await session.execute(text(PERSON_MERGES_SQL), {'project': project})
        parts.append(f'merges:{merges.scalar_one()}')
    if view.left_out:
        rows = await rows_in_budget(
            session, text(left_out_fingerprint_sql(view.left_out)), view.params, DIGEST_BUDGET_MS
        )
        parts.append(
            f'left_out:unknown:{uuid.uuid4().hex}'
            if rows is None
            else f'left_out:{rows[0][0]}:{rows[0][1]}'
        )
    return hashlib.sha256(';'.join(parts).encode()).hexdigest()


async def _kept(
    session: AsyncSession, photo_keys: Sequence[int], where: Sequence[str], params: dict[str, Any]
) -> list[int]:
    if not where or not photo_keys:
        return list(photo_keys)
    found = await session.execute(
        text(subset_sql(where)), {**params, 'keys': sorted(set(photo_keys))}
    )
    kept = {int(k) for k in found.scalars()}
    return [k for k in photo_keys if k in kept]


async def keys_kept_by(
    session: AsyncSession, view: ViewFilter, photo_keys: Sequence[int]
) -> list[int]:
    """The keys of ``photo_keys`` ``view`` keeps, in the given order, in one set read (all of them
    while no hide-level rule is enabled)."""
    return await _kept(session, photo_keys, view.where, view.params)


async def visible_photo_keys(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> list[int]:
    """The keys of ``photo_keys`` the view clauses keep, in the given order, in one set read (all of
    them while no hide-level rule is enabled)."""
    return await keys_kept_by(session, await view_filter(session, project), photo_keys)


async def created_photo_keys(
    session: AsyncSession, scope: FilterScope, photo_keys: Sequence[int]
) -> list[int]:
    """The keys of ``photo_keys`` the created clauses keep (eligible for a created output and for
    send to project; never a locked photo), in the given order, in one set read."""
    b = Binder(prefix='xc')
    where = [*created_clauses(rules_of(scope), ExclusionSql(scope, b)), 'NOT s.locked']
    return await _kept(session, photo_keys, where, b.params)


__all__ = [
    'NO_VIEW',
    'VIEW_PREFIX',
    'ViewFilter',
    'created_photo_keys',
    'keys_kept_by',
    'people_filter',
    'view_digest',
    'view_filter',
    'view_filter_of',
    'visible_photo_keys',
    'with_locked_out',
]
