"""The reconcile of a rebuild: stored memories whose subject tonight's candidates no longer carry.

The subject of a trip or an event is the key of the entity the event cutting made, so a new cutting reissues
the keys (:data:`~src.domain.memory_catalogue.RE_CUT_KINDS`). Without this step a rebuild would make every
candidate again beside the memory it made before, and a person would see each suggestion twice. The rule is
:func:`~src.domain.memory_catalogue.supersession`; this module reads what it needs (inside ``project_tx``)
and applies the answer to the slice:

* a candidate with no stored memory of its own that holds a stored, untouched memory's photos takes that
  memory over: ``stored`` carries it under the candidate's subject, so the slice rebuilds it and the entity
  key (and the surfaced log that names it) stay;
* when a candidate's own stored memory and an orphan are twins, the one that was shown stays (the older one
  when both or neither were): the orphan takes the subject over, or it is retired; the loser is handed to the
  clean-up (:attr:`Reconciled.superseded`), which deletes it at once, shown or not (a person never sees two
  identical cards, and a card they saw is not the one that goes);
* an untouched memory no candidate takes over but one holds beyond the bar is retired the same way;
* a memory a person touched stays as it is and wins like a memory of an earlier kind: its photos go to the
  slice's twin test (:attr:`Reconciled.kept`).

A candidate's pool is read by :func:`~src.services.library.memories.shots.pool_keys`, the read the plan makes,
for the candidates whose period touches an untouched orphan only: none in a build that has no orphan.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from src.db.repos import library_memory_writes as writes
from src.domain.memory_catalogue import supersession
from src.services.library.memories import shots


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.services.library.memories.candidates import BuildContext, Candidate


@dataclass(frozen=True)
class Reconciled:
    stored: Mapping[str, writes.StoredMemory]
    """The stored memories by subject, a taken-over one under its new subject."""
    kept: Sequence[writes.EarlierSet]
    """The photos of the stored memories a person touched whose subject is gone."""
    superseded: frozenset[int] = frozenset()
    """Entity keys the clean-up deletes whatever their age or whether they were shown."""


async def reconcile(
    session: AsyncSession,
    ctx: BuildContext,
    kind: str,
    candidates: Sequence[Candidate],
    stored: Mapping[str, writes.StoredMemory],
) -> Reconciled:
    """Reconcile the stored memories of ``kind`` with tonight's ``candidates`` (the session is inside
    ``project_tx``)."""
    gone = await writes.orphans(session, ctx.project, kind, sorted({c.subject for c in candidates}))
    by_key = {s.entity_key: s for s in stored.values()}
    kept = [
        writes.EarlierSet(o.entity_key, o.period_start, o.period_end, o.photos)
        for o in gone
        if not o.untouched
    ]
    untouched = {o.entity_key: o for o in gone if o.untouched and o.entity_key in by_key}
    touching = [
        c
        for c in candidates
        if any(
            o.period_start <= c.period_end and o.period_end >= c.period_start
            for o in untouched.values()
        )
    ]
    if not touching:
        return Reconciled(stored, kept)
    suggested = {
        c.subject: stored[c.subject].entity_key
        for c in touching
        if c.subject in stored and stored[c.subject].state == 'suggested'
    }
    marks = await writes.twin_marks(session, ctx.project, sorted({*untouched, *suggested.values()}))
    pools = {
        c.subject: frozenset(await shots.pool_keys(session, ctx.project, c, ctx.eligibility))
        for c in touching
    }
    found = supersession(
        pools,
        {c.subject for c in touching if c.subject not in stored},
        {key: o.photos for key, o in untouched.items()},
        ctx.profile.surfacing.max_overlap,
        own={s: key for s, key in suggested.items() if key in marks and marks[key].untouched},
        surfaced={key for key, mark in marks.items() if mark.surfaced},
    )
    taken = {by_key[key].subject for key in found.rekeyed.values()}
    moved = {s: replace(by_key[key], subject=s) for s, key in found.rekeyed.items()}
    return Reconciled(
        {s: m for s, m in stored.items() if s not in taken} | moved, kept, found.retired
    )
