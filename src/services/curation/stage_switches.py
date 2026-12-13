"""The switches that keep a stage out of the stored processing choice: faces and plates.

A stage under a switch (:data:`~src.domain.stage_choice.Switch`) is not a field of a stored choice: it runs while the
deployment allows it and the library's own setting has it on, and a read adds it (plan 15 section 4.1). The domain
functions are synchronous and take the two sets this module reads once per request or job, inside the caller's
``project_tx``:

* ``allowed``: the deployment's ceilings (``OP_FACES_ENABLED``; ``OP_PLATE_TEXT_MAX_MODE`` not ``off``);
* ``on``: the library's own settings among them (``faces_enabled`` of its settings; its plate mode not ``off``). Always
  a subset of ``allowed``.

A workspace has no switch: both sets are empty (it reads plates through its region profile, and has no faces).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.config.faces import faces_enabled
from src.config.plate_text import plate_text_ceiling
from src.services.curation.plate_text_mode import project_mode


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.stage_choice import Switch
    from src.services.library.settings import LibraryValues


@dataclass(frozen=True)
class Switches:
    """The switches the deployment allows and the library has on."""

    allowed: frozenset[Switch]
    on: frozenset[Switch]

    def __post_init__(self) -> None:
        if not self.on <= self.allowed:
            msg = 'a switch can be on only while the deployment allows it'
            raise ValueError(msg)


NONE: Switches = Switches(frozenset(), frozenset())
"""A workspace's switches."""


def deployment_allowed() -> frozenset[Switch]:
    """The switches the deployment allows (reads the environment, no database): all a write needs to say whether it
    may name a switched stage."""
    out: set[Switch] = set()
    if faces_enabled():
        out.add('faces')
    if plate_text_ceiling() != 'off':
        out.add('plates')
    return frozenset(out)


async def switches(
    session: AsyncSession, project_id: uuid.UUID, values: LibraryValues | None
) -> Switches:
    """The switches of the project: ``values`` are its library settings (``None``: a workspace, which has none).
    Runs inside the caller's ``project_tx``; one read of the privacy row.

    Raises:
        PrivacyRowError: the stored privacy row does not parse (fail closed: no reader guesses).
    """
    if values is None:
        return NONE
    allowed = deployment_allowed()
    on: set[Switch] = set()
    if 'faces' in allowed and values.faces_enabled:
        on.add('faces')
    if 'plates' in allowed and await project_mode(session, project_id) != 'off':
        on.add('plates')
    return Switches(allowed, frozenset(on))
