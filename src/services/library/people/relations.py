"""What the graph says of a person, served on the person's page (``knowledge_graph_plan.md`` section 12): the people
most often photographed with them (G13) and the groups they are in (G14, with each group's members).

A person the library's rules keep out (``block`` or ``hide``, as the rules stand now) is never a fact, and neither is a
group with one among its members (section 11, rule 2); a group left with fewer than two live members is not served.
The session is inside ``project_tx``. A library the graph has not been built for has no relations: both lists are empty.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.db.repos import graph_fact_reads as reads
from src.domain.graph_served import GROUPS_MAX, OFTEN_WITH_MAX
from src.schemas.curation.library_people import GroupFact, GroupMemberFact, PersonRelationFact
from src.services.library.graph.exclusion import excluded_persons_in


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

GROUP_MIN_MEMBERS = 2


async def relations_of(
    session: AsyncSession, project: uuid.UUID, person_key: int
) -> tuple[list[PersonRelationFact], list[GroupFact]]:
    """``(often with, groups)`` of the person with this entity key."""
    excluded = await excluded_persons_in(session, project)
    often = await reads.often_with(session, project, person_key, excluded, OFTEN_WITH_MAX)
    groups = await reads.groups_of_person(session, project, person_key, excluded, GROUPS_MAX)
    members = await reads.group_members(session, project, [g.group_key for g in groups])
    by_group: dict[int, list[GroupMemberFact]] = {}
    for m in members:
        by_group.setdefault(m.group_key, []).append(
            GroupMemberFact(person_id=str(m.person_id), name=m.name)
        )
    return (
        [
            PersonRelationFact(
                person_id=str(o.person_id),
                name=o.name,
                n_days=o.n_days,
                last_date=None if o.last_at is None else o.last_at.date(),
            )
            for o in often
        ],
        [
            GroupFact(group_id=str(g.group_id), members=by_group[g.group_key], n_days=g.n_days)
            for g in groups
            if len(by_group.get(g.group_key, ())) >= GROUP_MIN_MEMBERS
        ],
    )
