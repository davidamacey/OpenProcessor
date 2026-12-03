"""The SQL of shared people: a recipient's links from their own persons to persons of a library shared with them.

Every function takes a session inside ``project_tx`` of the library whose rows it reads and never commits.
Only the recipient's library has ``person_links`` rows (chapter 15 finding B8), so no statement here joins a
row of one library to a row of another: the owner's side and the recipient's side are read in two
transactions and meet in Python, on the owner's person wire id. S17 is the pair of indexes of
``person_links`` (``ix_person_links_person``, ``ix_person_links_other``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import ARRAY, BigInteger, bindparam, text
from sqlalchemy.dialects.postgresql import UUID


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

# The persons among some keys that no one chose to keep out of sharing (the entities unique key
# uq_entities_entity_id leads with the project; pk_person_share_optouts for the opt-out).
_SHAREABLE = text(
    """SELECT e.entity_key, e.entity_id FROM entities e
WHERE e.project_id = :p AND e.kind = 'person' AND e.entity_key = ANY(:keys)
  AND NOT EXISTS (SELECT 1 FROM person_share_optouts o
                  WHERE o.project_id = e.project_id AND o.person_entity_key = e.entity_key)"""
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))

# The recipient's own name for each person of the other library that one of their persons is accepted
# as (ix_person_links_other on the other library and person; the name by the entity_state primary key).
# A person linked twice answers the oldest link, so the answer never flips.
NAMES_OF_LINKED = text(
    """SELECT DISTINCT ON (l.other_person_entity_id) l.other_person_entity_id, s.name
FROM person_links l JOIN entity_state s ON s.entity_key = l.person_entity_key
WHERE l.project_id = :p AND l.other_project_id = :other AND l.state = 'accepted'
  AND l.other_person_entity_id = ANY(:ids) AND s.name IS NOT NULL
ORDER BY l.other_person_entity_id, l.link_key"""
).bindparams(bindparam('ids', type_=ARRAY(UUID(as_uuid=True))))


async def shareable_persons(
    session: AsyncSession, project: uuid.UUID, person_keys: Sequence[int]
) -> dict[int, uuid.UUID]:
    """The wire ids (``entity_id``) of the persons among ``person_keys`` with no opt-out row, by key."""
    if not person_keys:
        return {}
    rows = await session.execute(_SHAREABLE, {'p': project, 'keys': sorted(set(person_keys))})
    return {r.entity_key: r.entity_id for r in rows}


async def linked_person_names(
    session: AsyncSession,
    recipient: uuid.UUID,
    other_project: uuid.UUID,
    other_person_ids: Sequence[uuid.UUID],
) -> dict[uuid.UUID, str]:
    """The recipient's names, by the other library's person wire id, for the persons the recipient accepted."""
    if not other_person_ids:
        return {}
    params = {'p': recipient, 'other': other_project, 'ids': list(set(other_person_ids))}
    rows = await session.execute(NAMES_OF_LINKED, params)
    return {r.other_person_entity_id: r.name for r in rows}
