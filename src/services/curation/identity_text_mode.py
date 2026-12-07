"""The one hook every stored reading of text on an object passes.

The mode a project gets is the lower of its policy row and the deployment ceiling
(``src.config.identity_text``); a project with no row reads as ``raw`` (read by default). Under
``off`` nothing is stored, shown or searched. The mode applies to the regions :func:`region_text_marked` marks as
identity text: every region of a project of kind ``library`` (each reading there is one by
construction), and in a workspace the regions of an active profile that marks them
(``DetectionProfile.identity_text``); a workspace profile that does not is unaffected. The policy
writes, the purge and the redaction belong to the policy route's lane, which calls this hook. The
whole-photo copy-text lines on a box are held back only in a workspace (:func:`lines_hidden`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.identity_text import effective_mode
from src.config.project_context import try_current_project
from src.db.repos.identity_text_policies import read_policy
from src.db.repos.photo_state import is_library
from src.db.session import project_tx


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.config.detection_profile import DetectionProfile
    from src.config.identity_text import IdentityTextMode


class IdentityTextOffError(ValueError):
    """Text on an object was asked for while the library's effective mode is ``off`` (400
    ``identity_text_off``)."""

    code = 'identity_text_off'

    def __init__(self, action: str = 'searched') -> None:
        super().__init__(
            f'Text on objects is not stored in this project, so it cannot be {action}.'
        )


async def project_mode(session: AsyncSession, project_id: uuid.UUID) -> IdentityTextMode:
    """The library's effective mode. Runs inside the caller's ``project_tx``."""
    row = await read_policy(session, project_id)
    return effective_mode(None if row is None else row.mode)


def marks_identity_text(profile: DetectionProfile | None) -> bool:
    return profile is not None and profile.identity_text


async def project_is_library(session: AsyncSession, project_id: uuid.UUID) -> bool:
    """Whether the project is a library: the kind of the bound record when it is this project (a
    request or a job), else one read of ``projects.kind`` by id (the combine's target)."""
    bound = try_current_project()
    if bound is not None and bound.record.id == project_id:
        return bound.record.kind == 'library'
    return await is_library(session, project_id)


async def region_text_marked(session: AsyncSession, project_id: uuid.UUID) -> bool:
    """Whether the project's region text is identity text, the one marking rule of the gate, the
    hide rules and the purge: always for a library, else :func:`marks_identity_text` of the active
    region profile. Runs inside the caller's ``project_tx``."""
    if await project_is_library(session, project_id):
        return True
    # record.context imports apply, which imports the gate, which imports this module
    from src.services.record.context import active_region_profile

    return marks_identity_text(await active_region_profile(session, project_id))


async def lines_hidden(session: AsyncSession, project_id: uuid.UUID) -> bool:
    """Whether the whole-photo text lines that lie on a region box are held back (the hide read and
    the scrub): only in a workspace whose regions are identity text while the mode is ``off``. Never
    in a library: copy text there is ordinary text of the person's own photos (owner decision,
    6 December 2026); a library's ``off`` stops new readings and the purge removes stored ones.
    Runs inside the caller's ``project_tx``."""
    if await project_is_library(session, project_id):
        return False
    mode = await project_mode(session, project_id)
    return not text_admitted(mode, marked=await region_text_marked(session, project_id))


def text_admitted(mode: IdentityTextMode, *, marked: bool) -> bool:
    """Whether a reading may be read, stored, shown or searched: always for regions that are not
    identity text, and for those only while the mode is not ``off``."""
    return mode != 'off' or not marked


def admitted_readings[Reading](
    mode: IdentityTextMode, readings: Sequence[Reading], *, marked: bool
) -> list[Reading]:
    """The readings to store: all of them, or none while the mode is ``off`` for identity text."""
    return list(readings) if text_admitted(mode, marked=marked) else []


def require_text_admitted(
    mode: IdentityTextMode, *, marked: bool, action: str = 'searched'
) -> None:
    """``action`` is the verb the refusal's sentence ends with (``searched``, ``exported``).

    Raises:
        IdentityTextOffError: the mode is ``off`` for identity text.
    """
    if not text_admitted(mode, marked=marked):
        raise IdentityTextOffError(action)


async def identity_text_searchable(session: AsyncSession, project_id: uuid.UUID) -> bool:
    """Whether the word search may match the text read on objects of the project's photos: the library's
    effective mode is not ``off`` (its policy row and the deployment ceiling both allow it). Readings an earlier
    ``raw`` period left in the search documents stay hidden from the search while this is false, until the purge
    removes them. Runs inside the caller's ``project_tx``."""
    return text_admitted(await project_mode(session, project_id), marked=True)


async def require_search_allowed(session: AsyncSession, project_id: uuid.UUID) -> None:
    """Refuse a search of text on an object while the mode is ``off`` for the project's regions
    (:func:`region_text_marked`).

    Raises:
        IdentityTextOffError: the mode is ``off`` for identity text.
    """
    async with project_tx(session, project_id):
        mode = await project_mode(session, project_id)
        marked = await region_text_marked(session, project_id)
    require_text_admitted(mode, marked=marked)


def active_profile_marks_identity_text() -> bool:
    """:func:`region_text_marked` for the bound project, with no session: always for a library,
    else :func:`marks_identity_text` of its active region profile. For the wire of a record, which has
    no session to read the project with."""
    from src.services.detection.profile_registry import get_active_region_profile

    bound = try_current_project()
    if bound is not None and bound.record.kind == 'library':
        return True
    return marks_identity_text(get_active_region_profile())


__all__ = [
    'IdentityTextOffError',
    'active_profile_marks_identity_text',
    'admitted_readings',
    'identity_text_searchable',
    'lines_hidden',
    'marks_identity_text',
    'project_is_library',
    'project_mode',
    'region_text_marked',
    'require_search_allowed',
    'require_text_admitted',
    'text_admitted',
]
