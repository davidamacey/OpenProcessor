"""Shared people: the names a recipient gives the persons of a library shared with them (chapter 15, lane L-SP).

"Anna" in my library and "Mum's Anna" in my mother's library are one person for sharing once I accepted the
link; no face moves and nobody is renamed. In a photo shared with me, Anna's face carries *my* name for her,
never my mother's.

:func:`linked_names` is what the share read path calls for a signed-in recipient. It reads in two transactions,
never one statement across libraries (the owner's rows in the owner's library, the names in the
recipient's), as the system actor: a share request is bound to the owner's library only, and the recipient's
library id is the guard's (:attr:`ShareScope.recipient_project_id`, the library of the signed-in person), never
a value a request sends.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.db.repos import person_links as links
from src.db.repos.person_faces import persons_named_by_rules
from src.db.session import async_session_factory, project_tx, system_actor


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence


async def linked_names(
    recipient_project_id: uuid.UUID,
    owner_project_id: uuid.UUID,
    person_entity_keys: Sequence[int],
) -> dict[int, str]:
    """The recipient's own names for the owner's persons ``person_entity_keys``, by the owner's key.

    A person answers a name only when the recipient accepted the link and the owner's person is neither
    marked never-share nor named by an exclusion rule of the owner's library; an unnamed person of the
    recipient answers none. A person with no answer is absent: the caller shows no name for them.
    """
    keys = sorted(set(person_entity_keys))
    if not keys:
        return {}
    with system_actor('shared people: names of linked persons'):
        async with async_session_factory()() as session, project_tx(session, owner_project_id):
            shareable = await links.shareable_persons(session, owner_project_id, keys)
            ruled = await persons_named_by_rules(session, owner_project_id)
        offered = {k: i for k, i in shareable.items() if k not in ruled}
        if not offered:
            return {}
        async with async_session_factory()() as session, project_tx(session, recipient_project_id):
            names = await links.linked_person_names(
                session, recipient_project_id, owner_project_id, list(offered.values())
            )
    return {k: names[i] for k, i in offered.items() if i in names}
