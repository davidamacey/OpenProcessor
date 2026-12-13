"""Plate-text search on a box: exact, fuzzy and fragment match on the folded text.

The query is folded with the active profile's confusable map (``src/domain/region_text.py``), so
it is compared with the stored ``text_fold`` key in the same alphabet. The record resolves it
(``resolve_box_text``, the trigram copy and ``same_text_key``).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from src.db.repos.item_reads import resolve_scope
from src.db.repos.text_search import (
    box_text_fold,
    folds_by_key,
    fragment_item_keys,
    fuzzy_candidate_folds,
    near_folds,
)
from src.db.session import project_tx
from src.domain.region_text import BoxTextQuery, TextMatch, box_text_query, kept_folds
from src.domain.wire_ids import parse_wire
from src.services.curation.plate_text_mode import (
    project_mode,
    region_text_marked,
    require_text_admitted,
)
from src.services.detection.profile_registry import region_profile_or_neutral


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.config.detection_profile import DetectionProfile
    from src.db.queries.item_filter import FilterScope
    from src.domain.item_filter import ItemFilter


async def same_text_key(session: AsyncSession, project_id: uuid.UUID, ref: str) -> str:
    """The folded text of the box ``ref`` (``<item_id>:<box_id>``) names, read server-side.

    Raises ``ValueError`` for a malformed ref and ``LookupError`` when the item or box is
    missing or the box has no text.
    """
    item_id, _, box_id = ref.partition(':')
    if not item_id or not box_id:
        msg = 'same_text_as must be <item_id>:<box_id>'
        raise ValueError(msg)
    found = None
    crop_id = parse_wire(item_id)
    if crop_id is not None:
        async with project_tx(session, project_id):
            found = await box_text_fold(session, crop_id, box_id)
    if not found:
        msg = f'no text on box {ref!r}'
        raise LookupError(msg)
    return found


@dataclass(frozen=True)
class ResolvedBoxText:
    """A box-text search ready for ``box_text_predicate``; ``total_unknown`` when the trigram
    candidates reached their cap, so a total over it would undercount."""

    query: BoxTextQuery
    total_unknown: bool = False
    item_keys: tuple[int, ...] | None = None
    """For a fragment: the items its copy named (``None``: more than the list cap)."""
    keys: tuple[str, ...] = ()
    """The look-alike keys the search matched (the library reads the readings of videos by them)."""


async def scope_with_box_text(
    session: AsyncSession,
    project_id: uuid.UUID,
    f: ItemFilter,
    scope: FilterScope,
    profile: DetectionProfile,
) -> tuple[FilterScope, ResolvedBoxText | None]:
    """``scope`` with the filter's ``region_text`` resolved (no change when it sets none)."""
    if f.region_text is None:
        return scope, None
    resolved = await resolve_box_text(
        session, project_id, f.region_text, f.region_text_match, profile
    )
    return (
        replace(scope, box_text=resolved.query, box_text_keys=resolved.item_keys),
        resolved,
    )


async def resolve_item_scope(
    session: AsyncSession, project_id: uuid.UUID, f: ItemFilter
) -> FilterScope:
    """:func:`~src.db.repos.item_reads.resolve_scope` of ``f`` with its ``region_text`` resolved under
    the active region profile (a neutral one when none is active: no confusables, an open alphabet).
    Runs inside the caller's ``project_tx``; the item lists use it so ``region_text`` never reaches
    the filter unresolved.

    Raises:
        TextTooShortError, FuzzyNotSupportedError, ValueError: as :func:`resolve_box_text`.
    """
    scope = await resolve_scope(session, project_id, f)
    scope, _resolved = await scope_with_box_text(
        session, project_id, f, scope, region_profile_or_neutral()
    )
    return scope


async def resolve_box_text(
    session: AsyncSession,
    project_id: uuid.UUID,
    text: str,
    match: TextMatch,
    profile: DetectionProfile,
) -> ResolvedBoxText:
    """The search under the active profile's confusable map and ``text_charset``. The trigram
    form reads its candidates (X7) and keeps the folds within distance 1, so what reaches the page
    is one equality on X33. Runs inside the caller's ``project_tx``.

    Every search by plate text passes here, so the project's ``off`` mode is checked here
    and not only in one route (the region lists, review tabs, cohorts and POST-body filters too).

    Raises:
        PlateTextOffError: the mode is ``off`` for regions that are plate text (a library's
            always, a workspace's when its profile marks them).
        TextTooShortError, FuzzyNotSupportedError, ValueError: as ``box_text_query``.
    """
    require_text_admitted(
        await project_mode(session, project_id),
        marked=await region_text_marked(session, project_id),
    )
    q = box_text_query(text, match, profile.text_confusables, profile.text_charset)
    return await read_candidates(session, project_id, q)


async def read_candidates(
    session: AsyncSession, project_id: uuid.UUID, q: BoxTextQuery
) -> ResolvedBoxText:
    """``q`` ready for ``box_text_predicate``: a fragment names its items from the copy (which holds look-alike keys),
    the keys form and the near form turn their keys into the stored folds that hold them, the trigram form keeps its
    candidates within distance 1 by key. The mode was checked by the caller. Runs inside the caller's ``project_tx``."""
    if q.fragment is not None:
        keys = await fragment_item_keys(session, q.fragment)
        return ResolvedBoxText(q, item_keys=keys)
    if q.keys is not None:
        folds, capped = await folds_by_key(session, q.keys)
        return ResolvedBoxText(
            BoxTextQuery(folds=tuple(folds)), total_unknown=capped, keys=tuple(q.keys)
        )
    if q.near is not None:
        key, edits = q.near
        tokens, capped = await near_folds(session, key, edits)
        folds, more = await folds_by_key(session, tokens)
        return ResolvedBoxText(
            BoxTextQuery(folds=tuple(folds)), total_unknown=capped or more, keys=tuple(tokens)
        )
    if q.trigram is None:
        return ResolvedBoxText(q)
    key, threshold = q.trigram
    folds, capped = await fuzzy_candidate_folds(session, project_id, key, threshold)
    return ResolvedBoxText(BoxTextQuery(folds=kept_folds(key, folds)), total_unknown=capped)
